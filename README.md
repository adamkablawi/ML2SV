# ML2SV

A tiny character-level Transformer language model in PyTorch, trained on Shakespeare.

The design notes mention a 100K parameter budget and INT8 quantization for hardware. The model has an INT8 version in C and a SystemVerilog version that matches it bit for bit.

## Layout

| Path | Contents |
|---|---|
| `scripts/model.py` | `TinyLM` model and design notes |
| `scripts/train.py` | Training: AdamW, cosine learning-rate decay, 5,000 steps, 90/10 train/validation split |
| `scripts/generate.py` | Command-line text generation |
| `scripts/export_c.py` | Writes the trained weights to `c/weights.h` |
| `scripts/export_int8.py` | Quantizes the model to INT8 and writes `c/weights_int8.h` |
| `scripts/check_c.py` | Compiles the C version and compares it with PyTorch |
| `scripts/check_int8.py` | Compares the INT8 C version with the float one |
| `scripts/export_rtl.py` | Converts `c/weights_int8.h` into constants and memory files for `rtl/` |
| `scripts/check_uart.py` | Simulates typing into the board design and compares the replies with the INT8 C version |
| `scripts/check_rtl.py` | Simulates `rtl/` and compares it with the INT8 C version |
| `rtl/` | SystemVerilog inference core (top module `tinylm`) |
| `sim/` | Testbench |
| `fpga/` | Boolean Board top level, pins and Vivado scripts |
| `c/` | Float32 and INT8 inference in plain C |
| `data/shakespeare.txt` | Training text (about 1.1 MB) |
| `results/` | Trained weights (`model.pt`) and 65-character vocabulary (`chars.json`) |
| `requirements.txt` | Pinned dependencies |

## Model

- 2 blocks, 4 attention heads, 64-dimensional embeddings, 64-character context
- RMSNorm before each sublayer, residual connections, causal self-attention
- 4x ReLU feed-forward network, no biases
- Output layer shares weights with the token embedding
- 106,880 parameters

## Usage

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# generate text (omit the prompt for interactive mode)
.venv/bin/python scripts/generate.py "ROMEO:" -n 500

# train (overwrites results/model.pt and results/chars.json)
.venv/bin/python scripts/train.py
```

`generate.py` also accepts `--temperature`, `--top-k` and `--seed`.

## C version

`c/tinylm.c` runs the model in C99 with no dependencies beyond the standard math library. It uses float32, like the PyTorch model. `c/tinylm_int8.c` is an integer-only version with the same interface: 8-bit weights and matrix-multiply inputs, 32-bit sums, and a 16-bit residual stream. Floating point is used only to report the final scores.

```bash
cc -O2 -std=c99 c/tinylm.c c/main.c -o tinylm -lm
./tinylm "ROMEO:" 500 0.8 1   # prompt, characters, temperature, seed

cc -O2 -std=c99 c/tinylm_int8.c c/main.c -o tinylm_int8 -lm
./tinylm_int8 "ROMEO:" 500 0.8 1
```

After retraining, regenerate the weights and check the result:

```bash
.venv/bin/python scripts/export_c.py
.venv/bin/python scripts/check_c.py
.venv/bin/python scripts/export_int8.py
.venv/bin/python scripts/check_int8.py
.venv/bin/python scripts/export_rtl.py
.venv/bin/python scripts/check_rtl.py
.venv/bin/python scripts/check_uart.py
```

## SystemVerilog version

`rtl/tinylm.sv` is an integer-only core that takes one token at a time and returns 65 logits and the most likely next token. It caches keys and values, so each token is computed once, and takes at most about 9,400 clock cycles per token.

| File | Contents |
|---|---|
| `tinylm.sv` | Top level: sequencer, storage and wiring |
| `mac_engine.sv` | 16-multiplier matrix-vector engine with rescaling |
| `norm_unit.sv` | RMSNorm |
| `softmax_mix.sv` | Softmax and weighted average of values |
| `tinylm_uart.sv`, `uart.sv`, `sampler.sv` | Serial terminal interface and random sampling |
| `arith.sv`, `memories.sv`, `tinylm_pkg.sv` | Divider, square root, memories, rounding helpers |
| `tinylm_params.sv`, `mem/` | Generated constants and weights |

Memory files are loaded from `rtl/mem` relative to where the tool runs. Set the `MEM_DIR` parameter to change that. A sequence holds up to 64 tokens; to continue past that, start a new sequence and resend the tokens to keep.

`check_rtl.py` and `check_uart.py` need [Verilator](https://verilator.org) 5 and [Icarus Verilog](https://github.com/steveicarus/iverilog).

### Running on the Boolean Board

The target is the RealDigital Boolean Board (Spartan-7 XC7S50). It can be built with open-source tools on macOS or Linux, or with Vivado.

```bash
# open source
pip install apio && apio packages install     # once, about 3.5 GB
sh fpga/build_open.sh                         # writes fpga/out/tinylm.bit, takes about a minute
openFPGALoader -c ft2232 fpga/out/tinylm.bit  # brew install openfpgaloader

# Vivado
vivado -mode batch -source fpga/build.tcl
vivado -mode batch -source fpga/program.tcl
```

Then open the board's serial port at 115200 baud, 8 data bits, no parity, 1 stop bit. Type a prompt and press Enter to generate 500 characters.

| Control | Action |
|---|---|
| Any key while generating | Stop |
| Enter on an empty line | Continue the last text |
| Switches SW3-SW0 | Sampling temperature in eighths (6 = 0.75, 0 = always the most likely character) |
| BTN0 | Reset |
| LED15 | On while generating |

The core runs at 50 MHz. Past 64 characters it recomputes the whole window for each new one, which gives about 95 characters per second.

## Known issues

- The model has 106,880 parameters, over the 100K budget.
- The notes in `model.py` assume a 96-character vocabulary (108,864 parameters), but the data has 65.
- The FPGA build has not been tested on a real board. The open-source tools estimate a top speed of 96 MHz; it runs at 50 MHz.
