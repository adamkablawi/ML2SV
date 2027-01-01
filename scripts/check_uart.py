"""Simulate the serial-terminal design and compare every byte with the INT8 C model.

Three typing sessions run at the real baud rate. They cover greedy and random
sampling, backspace, unsupported characters, prompts longer than the 64-character
window, continuing with Enter and stopping early.
"""
import json, re, subprocess, sys, tempfile, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from check_rtl import ROOT, SOURCES, build_c, expected
from export_rtl import gumbel_table

GEN_CHARS = 75
WAIT = object()     # wait for the "> " prompt

def after(n):       # wait for n bytes since the last prompt
    return 1000 + n

LONG = "Now is the winter of our discontent made glorious summer by this sun of York;"
SESSIONS = {        # temperature switches, actions
    "greedy": (0, [WAIT, "ROMEO:\r", WAIT, "\r", after(8), "x", WAIT]),
    "sampled": (6, [WAIT, "KINX\bG~\xc3:\r\n", WAIT, "~\r", after(4), "x", WAIT, LONG + "\r", after(len(LONG) + 6), "x", WAIT]),
    "empty": (15, [WAIT, "\b\r", after(20), "x", WAIT, "A\r", after(12), "x", WAIT]),
}

def generate(lib, chars, noise, text, seed, sw):
    """The text the hardware should produce, one token at a time."""
    mask, state, ids = 0xFFFFFFFF, seed, [chars.index(c) for c in text]
    for _ in range(GEN_CHARS):
        best, pick = None, 0
        for i, logit in enumerate(expected(lib, ids[-64:], len(chars))):
            score = 8 * logit + ((sw * noise[state >> 21]) << 5)
            if best is None or score > best:
                best, pick = score, i
            state ^= state << 13 & mask
            state ^= state >> 17
            state ^= state << 5 & mask
        ids.append(pick)
    return "".join(chars[i] for i in ids[len(text):])

def check(name, output, lib, chars, noise):
    sw, actions = SESSIONS[name]
    assert "FINISHED" in output and "ERROR" not in output, output[-500:]
    got = bytes(map(int, re.findall(r"BYTE (\d+)", output))).decode("latin-1")
    seeds = list(map(int, re.findall(r"SEED (\d+)", output)))
    pos, text, fresh, checked = 0, "", False, 0

    def take(s, what):
        nonlocal pos
        assert got[pos:pos + len(s)] == s, f"{name}: {what}: got {got[pos:pos + len(s)]!r}, want {s!r}"
        pos += len(s)

    take("\r\n> ", "greeting")
    for i, a in enumerate(actions):
        if not isinstance(a, str) or a == "x":
            continue
        for c in a.rstrip("\r\n"):
            if c == "\b":
                if text and not fresh:
                    text = text[:-1]
                    take("\b \b", "backspace")
            elif c in chars:
                text = c if fresh else text + c
                fresh = False
                take(c, "echo")
        text = text or "\n"
        want = generate(lib, chars, noise, text, seeds.pop(0), sw)
        end = got.index("\r\n> ", pos)
        out = got[pos:end].replace("\r\n", "\n")
        stopped = actions[i + 1] is not WAIT
        assert out == want[:len(out)], f"{name}: got {out!r}, want {want!r}"
        assert 0 < len(out) < GEN_CHARS if stopped else len(out) == GEN_CHARS, f"{name}: length {len(out)}"
        pos = end
        take("\r\n> ", "prompt")
        text, fresh, checked = text + out, True, checked + len(out)
        print(f"  {name}: {text[-len(out) - 20:]!r}")
    assert pos == len(got) and not seeds
    cycles = int(re.search(r"cycles=(\d+)", output)[1])
    print(f"{name:8s} {checked} generated characters match the C model ({cycles / 50e6:.2f} s at 50 MHz)")

def main():
    chars = json.load(open(ROOT / "results" / "chars.json", encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for f in ("tinylm_int8.c", "weights_int8.h"):
            shutil.copy(ROOT / "c" / f, d)
        lib = build_c(d)
        src = [str(ROOT / "rtl" / f"{s}.sv") for s in ["tinylm_params", *SOURCES, "uart", "sampler", "tinylm_uart"]]
        subprocess.run(["verilator", "--binary", "--timing", "-O3", "-Wno-fatal", "-Wno-WIDTH", "-j", "4",
                        "--top-module", "tb_uart", f'-GMEM_DIR="{ROOT}/rtl/mem"', f"-GGEN_CHARS={GEN_CHARS}",
                        "--Mdir", str(d / "obj"), "-CFLAGS", "-O2", *src, str(ROOT / "sim" / "tb_uart.sv")],
                       check=True, capture_output=True)

        def run(name):
            sw, actions = SESSIONS[name]
            ops = []
            for a in actions:
                ops += [256] if a is WAIT else [a] if isinstance(a, int) else list(a.encode("latin-1"))
            (d / f"{name}.txt").write_text("\n".join(map(str, ops)))
            return subprocess.run([str(d / "obj" / "Vtb_uart"), f"+script={d}/{name}.txt", f"+sw={sw}"],
                                  capture_output=True, text=True, timeout=300).stdout
        with ThreadPoolExecutor(3) as pool:
            outputs = dict(zip(SESSIONS, pool.map(run, SESSIONS)))
        try:
            for name, out in outputs.items():
                check(name, out, lib, chars, gumbel_table())
        except (AssertionError, ValueError, IndexError) as e:
            sys.exit(f"FAIL: {e}")
    print("PASS")

if __name__ == "__main__":
    main()
