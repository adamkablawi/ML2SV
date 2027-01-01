"""Quantize the trained model and write it to c/weights_int8.h.

Every scale is fixed here, so inference needs only integers. A real value is
approximately integer * scale. Activation scales come from running the float
model on training text; validation text is never used.
"""
import json, math
from pathlib import Path
import torch
from generate import RESULTS, load

ROOT = Path(__file__).resolve().parent.parent
CALIB_WINDOWS = 1024
EPS = 1e-5          # RMSNorm epsilon, as in model.py
LOGIT_BITS = 16     # fraction bits in the integer logits
EXP_STEPS = 32      # softmax table entries per unit of x
EXP_SIZE = 512      # table covers exp(0) down to exp(-16)

def best_range(v, levels):
    """Pick the clipping point with the smallest mean squared rounding error."""
    v = v[torch.randperm(v.numel(), generator=torch.Generator().manual_seed(0))[:500000]]
    def error(r):
        return ((v / r * levels).round().clamp(max=levels) * r / levels - v).pow(2).mean().item()
    return min((v.max().item() * i / 50 for i in range(10, 51)), key=error)

def calibrate(model, data):
    """Return the range (largest absolute value to represent) of each activation."""
    seen, handles = {}, []

    def see(name, t):
        seen.setdefault(name, []).append(t.abs().flatten(0, 1) if name[:2] in ("n1", "n2") else t.abs().flatten())

    def watch(module, name, inp=None, relu=False):
        def hook(_, args, out):
            if inp:
                see(inp, args[0])
            if name:
                see(name, out.clamp(min=0) if relu else out)
        handles.append(module.register_forward_hook(hook))

    for i, b in enumerate(model.blocks):
        watch(b.norm1, f"n1{i}", inp="x")
        watch(b.norm2, f"n2{i}", inp="x")
        watch(b.attn.q, f"q{i}")
        watch(b.attn.k, f"k{i}")
        watch(b.attn.v, f"v{i}")
        watch(b.attn.out, None, inp=f"y{i}")
        watch(b.ffn.up, f"u{i}", relu=True)
    watch(model.norm, "nf", inp="x")

    g = torch.Generator().manual_seed(0)
    starts = torch.randint(len(data) - model.ctx, (CALIB_WINDOWS,), generator=g)
    with torch.no_grad():
        for batch in starts.split(64):
            model(torch.stack([data[s:s + model.ctx] for s in batch]))
    for h in handles:
        h.remove()
    # the 16-bit residual stream keeps its full range; the rest may clip rare outliers
    peak = {}
    for name, parts in seen.items():
        v = torch.cat(parts)
        if v.dim() == 2:      # one range per channel
            peak[name] = torch.tensor([best_range(c, 127) for c in v.T])
            continue
        peak[name] = v.max().item() if name == "x" else best_range(v, 255 if name[0] == "u" else 127)
    return peak

def fixed(ratio, bits=15):
    """Write ratio as m / 2**s, with m using the given number of bits."""
    s = bits - math.frexp(ratio)[1]
    m = round(ratio * 2 ** s)
    if m == 2 ** bits:
        m, s = m // 2, s - 1
    assert 1 <= s <= 46, f"cannot represent ratio {ratio}"
    return m, s

def quantize(w):
    """Quantize to int8 with one scale per row."""
    scale = w.abs().amax(dim=1, keepdim=True) / 127
    return torch.round(w / scale).int(), scale.flatten().tolist()

def braces(v):
    if isinstance(v, (list, tuple)):
        sep = ", " if not isinstance(v[0], (list, tuple)) else ",\n"
        return "{" + sep.join(map(braces, v)) + "}"
    return str(v)

def main():
    model, stoi, itos = load(RESULTS / "model.pt", RESULTS / "chars.json")
    model.eval()
    text = open(ROOT / "data" / "shakespeare.txt", encoding="utf-8").read()
    data = torch.tensor([stoi[c] for c in text])[:int(0.9 * len(text))]   # training split
    peak = calibrate(model, data)

    vocab, d = model.tok.weight.shape
    L, heads = len(model.blocks), model.blocks[0].attn.n_heads
    s8 = {k: v / 127 for k, v in peak.items() if k != "x"}
    for i in range(L):
        s8[f"u{i}"] = peak[f"u{i}"] / 255   # ReLU output is never negative, so use uint8
    sx = 1.25 * peak["x"] / 32767        # 16-bit residual stream, with 25% headroom

    tok, s_tok = quantize(model.tok.weight.data)
    pos, s_pos = quantize(model.pos.weight.data)
    arrays = {"TOK": ("int8_t", tok.tolist()), "POS": ("int8_t", pos.tolist())}
    rq = {"RQ_TOK": [fixed(s / sx) for s in s_tok], "RQ_POS": [fixed(s / sx) for s in s_pos],
          "RQ_LOGIT": [fixed(s * s8["nf"] * 2 ** LOGIT_BITS) for s in s_tok]}

    def add_layers(name, get, s_in, s_out, col=lambda i: 1.0):
        """Quantize one matrix per layer, plus the rescale for each output row.

        col is an optional scale per input channel, folded into the weights."""
        qs = [quantize(get(b).weight.data * col(i)) for i, b in enumerate(model.blocks)]
        arrays[name] = ("int8_t", [q.tolist() for q, _ in qs])
        rq["RQ_" + name] = [[fixed(s * s_in(i) / s_out(i)) for s in rows]
                             for i, (_, rows) in enumerate(qs)]

    n1, n2 = (lambda i: s8[f"n1{i}"]), (lambda i: s8[f"n2{i}"])
    add_layers("WQ", lambda b: b.attn.q, lambda i: 1.0, lambda i: s8[f"q{i}"], n1)
    add_layers("WK", lambda b: b.attn.k, lambda i: 1.0, lambda i: s8[f"k{i}"], n1)
    add_layers("WV", lambda b: b.attn.v, lambda i: 1.0, lambda i: s8[f"v{i}"], n1)
    add_layers("WO", lambda b: b.attn.out, lambda i: s8[f"y{i}"], lambda i: sx)
    add_layers("UP", lambda b: b.ffn.up, lambda i: 1.0, lambda i: s8[f"u{i}"], n2)
    add_layers("DOWN", lambda b: b.ffn.down, lambda i: s8[f"u{i}"], lambda i: sx)

    # attention score -> softmax table index; Q15 weighted average -> int8
    rq["RQ_SCORE"] = [fixed(s8[f"q{i}"] * s8[f"k{i}"] / math.sqrt(d // heads) * EXP_STEPS)
                      for i in range(L)]
    rq["RQ_AVG"] = [fixed(s8[f"v{i}"] / s8[f"y{i}"] / 2 ** 15) for i in range(L)]

    # RMSNorm gains fold in the per-channel scales of n1 and n2, and sqrt(D) and the output scale
    def gain(g, s_out):
        r = g * math.sqrt(d) / s_out
        _, s = fixed(r.abs().max().item())
        return torch.round(r * 2 ** s).int().tolist(), s

    g1 = [gain(b.norm1.g.data, n1(i)) for i, b in enumerate(model.blocks)]
    g2 = [gain(b.norm2.g.data, n2(i)) for i, b in enumerate(model.blocks)]
    gf = gain(model.norm.g.data, s8["nf"])
    for name, g in (("NORM1", g1), ("NORM2", g2)):
        arrays[name] = ("int16_t", [v for v, _ in g])
        arrays[name + "_SHIFT"] = ("int", [s for _, s in g])
    arrays["NORM_F"] = ("int16_t", gf[0])
    eps = round(d * EPS / sx ** 2)
    assert eps >= 1

    arrays["EXP_TABLE"] = ("uint16_t", [round(32768 * math.exp(-i / EXP_STEPS))
                                        for i in range(EXP_SIZE)])
    arrays["CHARS"] = ("unsigned char", [ord(itos[i]) for i in range(vocab)])

    def dims(v):
        return f"[{len(v)}]" + dims(v[0]) if isinstance(v, list) else ""

    out = ROOT / "c" / "weights_int8.h"
    with open(out, "w") as f:
        f.write("/* Generated by scripts/export_int8.py. Do not edit. */\n"
                "#ifndef WEIGHTS_INT8_H\n#define WEIGHTS_INT8_H\n\n#include <stdint.h>\n\n")
        for k, v in dict(VOCAB=vocab, D=d, CTX=model.ctx, N_HEADS=heads, N_LAYERS=L, D_FF=4 * d,
                         EXP_SIZE=EXP_SIZE, NORM_EPS=eps, NORM_F_SHIFT=gf[1], LOGIT_BITS=LOGIT_BITS).items():
            f.write(f"#define {k} {v}\n")
        f.write("\n/* multiply by m, then shift right by s */\ntypedef struct { int32_t m; int s; } Rescale;\n\n")
        for name, v in rq.items():
            f.write(f"static const Rescale {name}{dims(v)} = {braces(v)};\n")
        f.write("\n")
        for name, (ctype, v) in arrays.items():
            f.write(f"static const {ctype} {name}{dims(v)} = {braces(v)};\n\n")
        f.write("#endif\n")
    print(f"wrote {out}")

if __name__ == "__main__":
    main()
