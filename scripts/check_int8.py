"""Compare the INT8 C model with the float C model on validation text."""
import ctypes, json, subprocess, sys, tempfile
from pathlib import Path
import torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = 10000
MAX_LOSS_INCREASE = 0.02    # nats per character
MIN_AGREEMENT = 0.95        # how often both pick the same top character

def build(source, tmp):
    lib = f"{tmp}/{source}.so"
    subprocess.run(["cc", "-O2", "-std=c99", "-Wall", "-Wextra", "-shared", "-fPIC",
                    str(ROOT / "c" / f"{source}.c"), "-o", lib, "-lm"], check=True)
    return ctypes.CDLL(lib)

def run(lib, windows, vocab):
    out = (ctypes.c_float * vocab)()
    rows = []
    for ids in windows:
        assert lib.tinylm_forward((ctypes.c_int * len(ids))(*ids), len(ids), out) == 0
        rows.append(list(out))
    return torch.tensor(rows)

def main():
    chars = json.load(open(ROOT / "results" / "chars.json", encoding="utf-8"))
    stoi = {c: i for i, c in enumerate(chars)}
    text = open(ROOT / "data" / "shakespeare.txt", encoding="utf-8").read()
    data = [stoi[c] for c in text][int(0.9 * len(text)):]     # validation split

    with tempfile.TemporaryDirectory() as tmp:
        fl, q8 = build("tinylm", tmp), build("tinylm_int8", tmp)
        ctx = fl.tinylm_ctx()
        assert (q8.tinylm_ctx(), q8.tinylm_vocab()) == (ctx, len(chars))
        g = torch.Generator().manual_seed(0)
        starts = torch.randint(len(data) - ctx, (WINDOWS,), generator=g).tolist()
        lengths = [i % ctx + 1 for i in range(WINDOWS)]       # every context length
        windows = [data[s:s + n] for s, n in zip(starts, lengths)]
        target = torch.tensor([data[s + n] for s, n in zip(starts, lengths)])
        a, b = run(fl, windows, len(chars)), run(q8, windows, len(chars))

    la, lb = (F.cross_entropy(x, target, reduction="none") for x in (a, b))
    diff = lb - la
    increase, err = diff.mean().item(), diff.std().item() / WINDOWS ** 0.5
    agree = (a.argmax(1) == b.argmax(1)).float().mean().item()
    acc_a, acc_b = ((x.argmax(1) == target).float().mean().item() for x in (a, b))
    print(f"{WINDOWS} validation windows   float    int8")
    print(f"loss (nats/character)      {la.mean():.4f}   {lb.mean():.4f}")
    print(f"next-character accuracy    {acc_a:.1%}    {acc_b:.1%}")
    print(f"loss increase: {increase:+.4f} +/- {err:.4f} (limit {MAX_LOSS_INCREASE})")
    print(f"same top character: {agree:.1%} (limit {MIN_AGREEMENT:.0%})")
    print(f"logit difference: mean {(a - b).abs().mean():.3f}, max {(a - b).abs().max():.3f}")
    ok = increase <= MAX_LOSS_INCREASE and agree >= MIN_AGREEMENT
    print("PASS" if ok else "FAIL")
    sys.exit(not ok)

if __name__ == "__main__":
    main()
