# %% [markdown]
# # 01 · Tiny GPT from scratch (after Karpathy's "Let's build GPT")
# Bigram baseline → single-head attention → multi-head transformer blocks. Char-level Tiny Shakespeare, T4-sized.

# %%
import torch, torch.nn as nn, torch.nn.functional as F, urllib.request, os
torch.manual_seed(1337)
device = "cuda" if torch.cuda.is_available() else "cpu"
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
if not os.path.exists("input.txt"): urllib.request.urlretrieve(url, "input.txt")
text = open("input.txt").read()
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]; decode = lambda l: "".join(itos[i] for i in l)
data = torch.tensor(encode(text)); n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(len(text), "chars, vocab", V)

# %%
block_size, batch_size = 256, 64
def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix]); y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss(m, iters=100):
    m.eval(); out = {}
    for s in ["train", "val"]:
        out[s] = torch.stack([m(*get_batch(s))[1] for _ in range(iters)]).mean().item()
    m.train(); return out

# %% [markdown]
# ## 1. Bigram model: next char depends only on current char
# The loss is next-token cross-entropy: `-log softmax(logits)[target]`. Random init ≈ ln(V).

# %%
class Bigram(nn.Module):
    def __init__(self):
        super().__init__(); self.table = nn.Embedding(V, V)
    def forward(self, idx, targets=None):
        logits = self.table(idx)
        loss = None if targets is None else F.cross_entropy(logits.view(-1, V), targets.view(-1))
        return logits, loss

def train(m, steps, lr):
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    for i in range(steps):
        if i % (steps // 5) == 0 or i == steps - 1: print(i, estimate_loss(m))
        _, loss = m(*get_batch("train")); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return estimate_loss(m)

bigram = Bigram().to(device)
print("expected init loss ln(V) =", torch.log(torch.tensor(float(V))).item())
bigram_loss = train(bigram, 3000, 1e-2)

# %% [markdown]
# ## 2. The self-attention trick
# Causal averaging via a lower-triangular mask → softmax. Weights become data-dependent with q·k.

# %%
B, T, C = 1, 4, 8; x = torch.randn(B, T, C)
w = torch.zeros(T, T).masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf")).softmax(-1)
print(w)  # row t averages tokens 0..t

# %% [markdown]
# ## 3. GPT: multi-head causal self-attention + MLP, pre-LayerNorm, residuals

# %%
n_embd, n_head, n_layer, dropout = 384, 6, 6, 0.2
class Head(nn.Module):
    def __init__(self, hs):
        super().__init__()
        self.k, self.q, self.v = (nn.Linear(n_embd, hs, bias=False) for _ in range(3))
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size))); self.drop = nn.Dropout(dropout)
    def forward(self, x):
        B, T, C = x.shape; k, q = self.k(x), self.q(x)
        att = (q @ k.transpose(-2, -1)) * k.shape[-1] ** -0.5          # scaled dot product
        att = att.masked_fill(self.tril[:T, :T] == 0, float("-inf")).softmax(-1)
        return self.drop(att) @ self.v(x)

class MHA(nn.Module):
    def __init__(self):
        super().__init__(); hs = n_embd // n_head
        self.heads = nn.ModuleList(Head(hs) for _ in range(n_head)); self.proj = nn.Linear(n_embd, n_embd); self.drop = nn.Dropout(dropout)
    def forward(self, x): return self.drop(self.proj(torch.cat([h(x) for h in self.heads], -1)))

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.sa, self.ln1, self.ln2 = MHA(), nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
        self.ff = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout))
    def forward(self, x):
        x = x + self.sa(self.ln1(x)); return x + self.ff(self.ln2(x))

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok, self.pos = nn.Embedding(V, n_embd), nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)]); self.ln = nn.LayerNorm(n_embd); self.head = nn.Linear(n_embd, V)
    def forward(self, idx, targets=None):
        T = idx.shape[1]
        x = self.blocks(self.tok(idx) + self.pos(torch.arange(T, device=idx.device)))
        logits = self.head(self.ln(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, V), targets.view(-1))
        return logits, loss
    @torch.no_grad()
    def generate(self, idx, n, temperature=1.0):
        for _ in range(n):
            logits, _ = self(idx[:, -block_size:])
            probs = F.softmax(logits[:, -1] / temperature, -1)   # temperature sampling
            idx = torch.cat([idx, torch.multinomial(probs, 1)], 1)
        return idx

gpt = GPT().to(device)
print(sum(p.numel() for p in gpt.parameters()) / 1e6, "M params")
gpt_loss = train(gpt, 3000, 3e-4)   # ~10-15 min on a T4; drop to 1500 steps if short on time

# %% [markdown]
# ## Samples at different temperatures

# %%
ctx = torch.zeros((1, 1), dtype=torch.long, device=device)
for t in [0.5, 1.0, 1.5]:
    print(f"--- temperature {t} ---\n", decode(gpt.generate(ctx, 300, t)[0].tolist()))

# %%
import json; os.makedirs("results", exist_ok=True)
json.dump({"bigram_val_loss": bigram_loss["val"], "gpt_val_loss": gpt_loss["val"]}, open("results/01_tiny_gpt.json", "w"))
print("bigram val", bigram_loss["val"], "| gpt val", gpt_loss["val"])
