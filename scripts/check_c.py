"""Compile the C model and compare its output with PyTorch."""
import ctypes, subprocess, sys, tempfile
from pathlib import Path
import torch
from generate import RESULTS, load

ROOT = Path(__file__).resolve().parent.parent
TOL = 1e-3          # largest allowed absolute logit difference
WINDOWS = 1000      # text windows to compare
GREEDY = 500        # characters to generate greedily

@torch.no_grad()
def main():
    model, stoi, itos = load(RESULTS / "model.pt", RESULTS / "chars.json")
    model.eval()
    text = open(ROOT / "data" / "shakespeare.txt", encoding="utf-8").read()
    data = [stoi[c] for c in text]

    with tempfile.TemporaryDirectory() as tmp:
        flags = ["cc", "-O2", "-std=c99", "-Wall", "-Wextra"]
        so, exe = f"{tmp}/tinylm.so", f"{tmp}/tinylm"
        src = str(ROOT / "c" / "tinylm.c")
        subprocess.run([*flags, "-shared", "-fPIC", src, "-o", so, "-lm"], check=True)
        subprocess.run([*flags, src, str(ROOT / "c" / "main.c"), "-o", exe, "-lm"], check=True)
        lib = ctypes.CDLL(so)
        assert lib.tinylm_vocab() == len(stoi) and lib.tinylm_ctx() == model.ctx

        def c_logits(ids):
            out = (ctypes.c_float * len(stoi))()
            assert lib.tinylm_forward((ctypes.c_int * len(ids))(*ids), len(ids), out) == 0
            return torch.tensor(list(out))

        def torch_logits(ids):
            return model(torch.tensor([ids]))[0][0, -1]

        # 1. logits on random text windows, cycling through every context length
        g = torch.Generator().manual_seed(0)
        worst, same = 0.0, 0
        for i in range(WINDOWS):
            n = i % model.ctx + 1
            s = torch.randint(len(data) - n, (1,), generator=g).item()
            a, b = torch_logits(data[s:s + n]), c_logits(data[s:s + n])
            worst = max(worst, (a - b).abs().max().item())
            same += int(a.argmax() == b.argmax())
        print(f"logits: max difference {worst:.2e} over {WINDOWS} windows (limit {TOL:g})")
        print(f"top prediction: {same}/{WINDOWS} match")

        # 2. the command-line program, generating past the context length
        ids = [stoi[c] for c in "ROMEO:"]
        for _ in range(GREEDY):
            ids.append(torch_logits(ids[-model.ctx:]).argmax().item())
        got = subprocess.run([exe, "ROMEO:", str(GREEDY), "0"],
                             capture_output=True, text=True, check=True).stdout
        greedy_ok = got == "".join(itos[i] for i in ids) + "\n"
        print(f"greedy text ({GREEDY} characters): {'identical' if greedy_ok else 'DIFFERENT'}")

    ok = worst <= TOL and same == WINDOWS and greedy_ok
    print("PASS" if ok else "FAIL")
    sys.exit(not ok)

if __name__ == "__main__":
    main()
