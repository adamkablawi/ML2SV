'''
- We choose that d = 64, as parameters scale with d^2 and we have a 100K budget.

- There are 64 numbers per character, giving the model 64 dimensions to
adjust as training proceeds.

- The 64 numbers are float-32s, but to convert to hardware we quantize to INT8s.

- RMSNorm normalizes the 64 values per character by rescaling them to make their
RMS = 1.

- FFNs (feed forward networks) essentially scale up vectors to a higher
dimension by multiplying the original token's 64 number list by a 
matrix that scales it up to size 256. The matrix contains weights being learned
by the model during training. The (256,64) weighted matrix is applied to the 64
numbered token vector to output a 256 numbered vector.

weights:  W    shape (256, 64)   fixed until training updates them
input:    x    shape (64,)       one character's list
output:   W @ x  shape (256,)    the 256 values

- For the attention layer, we have 4 learned weight matricies. Q, K, V & out. Q 
is what the character is looking for, K is what the character advertises about 
itself, and V is what the character will hand over when it's picked. Each 
character's Q is dot producted with all other character's Ks, (all characters 
after are set to -∞ so that their weight in softmax = 0) and a big DP means 
a good match. Softmax is then used to then normalize each row of K·Qs with 
scaling for each Q, making the K·Qs sum to 1. The character's next output is 
then such weights multiplied by the V corresponding to each K. It's a weighted 
average of the values of the characters it chose to listen to.

Calculation for Params:

params = vocab·d                        (token embedding, shared with head)
       + ctx·d                          (position embedding)
       + n_layers·(4d² + 2·r·d² + 2d)   (attention + FFN with ratio r + 2 norms)
       + d                              (final norm)

Token embedding:	                    96 × 64	        =   6,144
Position embedding:	                    64 × 64	        =   4,096
2 blocks:       	                    2  × 49,280     =   98,560
Final RMSNorm:	                        64	            =   64
Output head	tied to token embedding:	0               =   0
Total:                                  ∑               =   108,864

'''

import torch, torch.nn as nn, torch.nn.functional as F
import math

# Normalizes 64 values per character by rescaling them to make their RMS = 1
class RMSNorm(nn.Module):
    # Takes in the numbers that represent the text 
    # after the text has been turned into vectors
    # Tensor of shape (B, T, d) goes in:
    #   B = how many sequences processed at once (e.g. 64)
    #   T = characters/sequence (e.g. 128)
    #   d = length of the list of numbers representing each character

    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones(d))

    def forward(self, x):
        ms = x.pow(2).mean(dim=-1, keepdim=True)
        return x * (1/(ms + self.eps).sqrt()) * self.g


class Attention(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        assert (d % n_heads == 0)
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        
    def forward(self, x):
        B, T, d = x.shape
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)

        # split d into heads: (B, T, d) -> (B, n_heads, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / (math.sqrt(self.head_dim))
        mask = torch.tril(torch.ones(T, T, device=x.device))
        scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)  # softmax over the LAST dim
        y = weights @ v       # weights @ v -> (B, n_heads, T, head_dim)

        y = y.transpose(1, 2).reshape(B, T, d)   # merge heads back
        return self.out(y)

# Scales the 64 numbers/char up to 256, 
# uses ReLU to make negatives 0, then scales down
class FFN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.up = nn.Linear(d, 4 * d, bias=False)     # Linear: d -> 4d, no bias
        self.down = nn.Linear(4 * d, d, bias=False)   # Linear: 4d -> d, no bias

    def forward(self, x):  # x: (B, T, d)
        return self.down(F.relu(self.up(x)))

class Block(nn.Module):
    def __init__(self, d, n_heads):
        super().__init__()
        self.norm1 = RMSNorm(d)   # RMSNorm(d): will feed attention later
        self.norm2 = RMSNorm(d)   # RMSNorm(d): feeds the FFN
        self.ffn = FFN(d)         # FFN(d)
        self.attn = Attention(d, n_heads)

    def forward(self, x):  # x: (B, T, d)
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))            # residual around the FFN
        return x

class TinyLM(nn.Module):
    def __init__(self, vocab=96, d=64, n_heads=4, n_layers=2, ctx=64):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        nn.init.normal_(self.tok.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))

        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.norm(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),   # (B, T, vocab) -> (B*T, vocab)
                targets.view(-1)                    # (B, T) -> (B*T,)
            )
        return logits, loss