# %% [markdown]
# # 00 · PyTorch training loop from scratch (MNIST MLP)
# No `Trainer`, no Lightning: data → model → loss → backward → step, written by hand.

# %%
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train = datasets.MNIST("data", train=True, download=True, transform=tf)
test = datasets.MNIST("data", train=False, download=True, transform=tf)
train_dl = DataLoader(train, batch_size=128, shuffle=True)
test_dl = DataLoader(test, batch_size=1024)

# %% [markdown]
# ## Model: a 2-hidden-layer MLP as an `nn.Module`

# %%
class MLP(nn.Module):
    def __init__(self, d_in=784, d_h=256, n_cls=10):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(d_in, d_h), nn.ReLU(),
                                 nn.Linear(d_h, d_h), nn.ReLU(), nn.Linear(d_h, n_cls))
    def forward(self, x):
        return self.net(x)  # logits

model = MLP().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
print(sum(p.numel() for p in model.parameters()), "params")

# %% [markdown]
# ## The loop
# Each step: forward → cross-entropy on logits → `zero_grad` → `backward` (autograd fills `.grad`) → `step`.

# %%
@torch.no_grad()
def evaluate():
    model.eval(); correct = n = 0; loss = 0.0
    for x, y in test_dl:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(-1) == y).sum().item(); n += len(y)
    model.train(); return loss / n, correct / n

history = []
for epoch in range(3):
    for step, (x, y) in enumerate(train_dl):
        x, y = x.to(device), y.to(device)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0:
            print(f"epoch {epoch} step {step:4d} train_loss {loss.item():.4f}")
    tl, acc = evaluate(); history.append((epoch, tl, acc))
    print(f"== epoch {epoch}: test_loss {tl:.4f} test_acc {acc:.4f}")

# %% [markdown]
# ## Sanity check: autograd vs a manual gradient
# For one linear layer with MSE, d(loss)/dW = 2/N · (Wx − y)ᵀx. Autograd should match.

# %%
W = torch.randn(3, 4, requires_grad=True); x = torch.randn(5, 4); y = torch.randn(5, 3)
loss = ((x @ W.T - y) ** 2).mean(); loss.backward()
manual = 2 / y.numel() * (x @ W.T - y).T @ x
print("autograd == manual:", torch.allclose(W.grad, manual, atol=1e-6))

# %%
import json, os
os.makedirs("results", exist_ok=True)
json.dump({"mnist_mlp_test_acc": history[-1][2]}, open("results/00_mnist.json", "w"))
