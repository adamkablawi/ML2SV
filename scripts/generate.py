import argparse, json, sys
from pathlib import Path
import torch, torch.nn.functional as F
from model import TinyLM

RESULTS = Path(__file__).resolve().parent.parent / "results"

@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.8, top_k=None):
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.ctx:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :] / max(temperature, 1e-8)
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return idx

def load(checkpoint, chars_path):
    chars = json.load(open(chars_path, encoding="utf-8"))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    model = TinyLM(vocab=len(chars), d=64, n_heads=4, n_layers=2, ctx=64)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return model, stoi, itos

def complete(prompt, model, stoi, itos, args):
    # drop characters the model never saw during training
    unknown = sorted(set(c for c in prompt if c not in stoi))
    if unknown:
        print(f"(ignoring unknown characters: {''.join(unknown)!r})", file=sys.stderr)
    ids = [stoi[c] for c in prompt if c in stoi] or [stoi["\n"]]
    start = torch.tensor([ids], dtype=torch.long)
    out = generate(model, start, args.tokens, args.temperature, args.top_k)
    return "".join(itos[i] for i in out[0].tolist())

def main():
    p = argparse.ArgumentParser(description="Generate text with TinyLM.")
    p.add_argument("prompt", nargs="?", help="prompt text; omit for interactive mode")
    p.add_argument("-n", "--tokens", type=int, default=300, help="characters to generate (default 300)")
    p.add_argument("-t", "--temperature", type=float, default=0.8, help="sampling temperature (default 0.8)")
    p.add_argument("-k", "--top-k", type=int, default=None, help="sample only from the top k characters")
    p.add_argument("--seed", type=int, default=None, help="random seed for reproducible output")
    p.add_argument("--checkpoint", default=RESULTS / "model.pt", help="path to model weights")
    p.add_argument("--chars", default=RESULTS / "chars.json", help="path to vocabulary file")
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, stoi, itos = load(args.checkpoint, args.chars)

    if args.prompt is not None:
        print(complete(args.prompt, model, stoi, itos, args))
        return

    print("TinyLM interactive mode. Enter a prompt (empty line = start from scratch, Ctrl-D to quit).")
    while True:
        try:
            prompt = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        print(complete(prompt, model, stoi, itos, args))

if __name__ == "__main__":
    main()
