import torch, math
from model import TinyLM
import json
from pathlib import Path

torch.manual_seed(0)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "shakespeare.txt"
RESULTS = ROOT / "results"

# 1. DATA
text = open(DATA, encoding="utf-8").read()
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

# 2. BATCHES
def get_batch(split, B = 64, T = 64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - T - 1, (B,))
    x = torch.stack([d[i : i+T] for i in ix])
    y = torch.stack([d[i+1 : i+T+1] for i in ix])
    return x, y

# 3. MODEL + OPTIMIZER
model = TinyLM(vocab=len(chars), d=64, n_heads=4, n_layers=2, ctx=64)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

# hyperparameters
N = 5000
lr_max, lr_min = 3e-3, 3e-4
print(sum(p.numel() for p in model.parameters()))   # expect ~106,880

# 4. EVALUATION
@torch.no_grad()
def estimate_loss(split, iters=20):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = get_batch(split)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)

# 5. TRAINING LOOP
for step in range(N):
    # cosine lr decay: lr_max -> lr_min
    p = step / N
    lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * p))
    for g in opt.param_groups:
        g["lr"] = lr

    if step % 250 == 0:
        tr, va = estimate_loss("train"), estimate_loss("val")
        print(f"step {step:5d} | train {tr:.3f} ({tr/math.log(2):.2f} bpc) "
              f"| val {va:.3f} ({va/math.log(2):.2f} bpc) | lr {lr:.5f}")

    x, y = get_batch("train")
    _, loss = model(x, y)
    opt.zero_grad()
    loss.backward()
    opt.step()

va = estimate_loss("val")
print(f"final val {va:.3f} ({va/math.log(2):.2f} bpc)")

# 6. SAVE
RESULTS.mkdir(exist_ok=True)
torch.save(model.state_dict(), RESULTS / "model.pt")
json.dump(chars, open(RESULTS / "chars.json", "w"))