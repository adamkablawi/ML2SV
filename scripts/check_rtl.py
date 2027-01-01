"""Simulate rtl/ and check that every logit equals the INT8 C model's, bit for bit.

Two models are tested: the trained one, and a stress model with random weights and
oversized scales that drives values into saturation.
"""
import argparse, ctypes, json, random, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from export_rtl import ROOT, export

PARTS = 4           # simulations to run at once
SOURCES = ["tinylm_pkg", "memories", "arith", "mac_engine", "norm_unit", "softmax_mix", "tinylm"]

def stress_header(text, rng):
    """Randomize the weights and raise some scales by 4x."""
    def body(name, edit):
        nonlocal text
        pattern = rf"( {name}(?:\[\d+\])+ = )([^;]+);"
        assert re.search(pattern, text)
        text = re.sub(pattern, lambda m: m[1] + edit(m[2]) + ";", text)
    for name in ("TOK", "POS", "WQ", "WK", "WV", "WO", "UP", "DOWN"):
        body(name, lambda b: re.sub(r"-?\d+", lambda _: str(rng.randint(-127, 127)), b))
    for name in ("RQ_WO", "RQ_DOWN", "RQ_AVG"):
        body(name, lambda b: re.sub(r", (\d+)\}", lambda m: f", {int(m[1]) - 2}}}", b))
    return text

def build_c(folder):
    subprocess.run(["cc", "-O2", "-std=c99", "-shared", "-fPIC", f"-I{ROOT / 'c'}",
                    str(folder / "tinylm_int8.c"), "-o", str(folder / "model.so")], check=True)
    return ctypes.CDLL(str(folder / "model.so"))

def expected(lib, ids, vocab):
    out = (ctypes.c_float * vocab)()
    assert lib.tinylm_forward((ctypes.c_int * len(ids))(*ids), len(ids), out) == 0
    ints = [int(v * 65536) for v in out]
    assert all(abs(v) < 1 << 24 and v / 65536 == f for v, f in zip(ints, out))  # float held it exactly
    return ints

def vectors(lib, sequences, vocab, ctx, rng):
    """One line per token. Also inserts tokens that the core must reject."""
    lines = []
    reject = lambda t, first: lines.append(" ".join(map(str, [first, t, 1, 0] + [0] * vocab)))
    for ids in sequences:
        for n in range(1, len(ids) + 1):
            if rng.random() < 0.02:
                reject(rng.randint(vocab, 127), rng.randint(0, 1))      # not in the vocabulary
            want = expected(lib, ids[:n], vocab)
            lines.append(" ".join(map(str, [int(n == 1), ids[n - 1], 0, want.index(max(want))] + want)))
        if len(ids) == ctx:
            reject(rng.randrange(vocab), 0)                             # context is full
    return "\n".join(lines) + "\n"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", type=int, default=40, help="64-character validation windows")
    args = p.parse_args()
    rng = random.Random(0)
    chars = json.load(open(ROOT / "results" / "chars.json", encoding="utf-8"))
    text = open(ROOT / "data" / "shakespeare.txt", encoding="utf-8").read()
    data = [chars.index(c) for c in text[int(0.9 * len(text)):]]
    header = (ROOT / "c" / "weights_int8.h").read_text()
    vocab, ctx = len(chars), 64

    def window(n):
        s = rng.randrange(len(data) - n)
        return data[s:s + n]
    def noise(n):
        return [rng.randrange(vocab) for _ in range(n)]

    with tempfile.TemporaryDirectory() as tmp:
        jobs, builds = [], []
        for name in ("trained", "stress"):
            d = Path(tmp) / name
            d.mkdir()
            (d / "weights_int8.h").write_text(header if name == "trained" else stress_header(header, rng))
            shutil.copy(ROOT / "c" / "tinylm_int8.c", d)
            export(d / "weights_int8.h", d)
            if name == "trained":       # the checked-in files must be up to date
                for f in ["tinylm_params.sv", *(f"mem/{f.name}" for f in (d / "mem").iterdir())]:
                    assert (d / f).read_bytes() == (ROOT / "rtl" / f).read_bytes(), f"{f} is stale: run export_rtl.py"
            lib = build_c(d)
            src = [str(d / "tinylm_params.sv"), *(str(ROOT / "rtl" / f"{s}.sv") for s in SOURCES),
                   str(ROOT / "sim" / "tb_tinylm.sv")]
            builds.append(["verilator", "--binary", "--timing", "-O3", "-Wno-fatal", "-Wno-WIDTH", "-j", "2",
                           "--top-module", "tb_tinylm", f'-GMEM_DIR="{d}/mem"', "--Mdir", str(d / "obj"),
                           "-CFLAGS", "-O2", *src])
            builds.append(["iverilog", "-g2012", "-s", "tb_tinylm", f'-Ptb_tinylm.MEM_DIR="{d}/mem"',
                           "-o", str(d / "icarus"), *src])

            if name == "trained":
                seqs = [window(ctx) for _ in range(args.windows)]
                seqs += [window(rng.randint(1, 20)) for _ in range(8)] + [noise(ctx) for _ in range(4)]
            else:
                seqs = [noise(ctx) for _ in range(8)]
            for i in range(PARTS):
                (d / f"v{i}.txt").write_text(vectors(lib, seqs[i::PARTS], vocab, ctx, rng))
                jobs.append((f"{name}, Verilator", [str(d / "obj" / "Vtb_tinylm"), f"+vectors={d}/v{i}.txt"]))
            # Icarus is slow, but it tracks unknown values, so it catches missing resets
            (d / "short.txt").write_text(vectors(lib, [window(3), window(20)], vocab, ctx, rng))
            jobs.append((f"{name}, Icarus", ["vvp", "-n", str(d / "icarus"), f"+vectors={d}/short.txt"]))

        def run(cmd):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                sys.exit(f"{' '.join(cmd[:1])} failed:\n{(r.stdout + r.stderr)[-3000:]}")
            return r.stdout
        with ThreadPoolExecutor(PARTS) as pool:
            list(pool.map(run, builds))
            outputs = list(pool.map(run, [cmd for _, cmd in jobs]))

    totals, slowest = {}, 0
    for (name, _), out in zip(jobs, outputs):
        m = re.search(r"RESULT tokens=(\d+) rejected=(\d+) logits=(\d+) mismatches=(\d+) max_cycles=(\d+)", out)
        if not m:
            sys.exit(f"{name}: no result\n{out[-2000:]}")
        *counts, cycles = map(int, m.groups())
        totals[name] = [a + b for a, b in zip(totals.get(name, [0] * 4), counts)]
        slowest = max(slowest, cycles)
        if counts[3]:
            print(out[:1500])
    for name, (tokens, rejected, logits, bad) in totals.items():
        print(f"{name:20s} {tokens - rejected:5d} tokens, {logits:7d} logits, {rejected:3d} rejected inputs, {bad} mismatches")
    print(f"slowest token: {slowest} cycles")
    ok = all(t[2] > 0 and t[3] == 0 for t in totals.values())
    print("PASS" if ok else "FAIL")
    sys.exit(not ok)

if __name__ == "__main__":
    main()
