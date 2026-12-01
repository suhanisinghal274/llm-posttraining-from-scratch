# %% [markdown]
# # 03b · How far did SFT move the model? Per-token KL(SFT‖base) and KL(base‖SFT)
# One model, two distributions: adapter on = SFT, `disable_adapter()` = base.
# Scored on the 50 held-out prompts + the SFT model's own greedy responses from notebook 03.

# %% Config
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
HF_REPO = ""                       # adapter repo from 03; empty = use LOCAL_ADAPTER
LOCAL_ADAPTER = "outputs/qwen-sft-lora"
GEN_FILE = "results/sft_before_after.jsonl"

# %%
import json, os, torch, numpy as np, torch.nn.functional as F
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
os.makedirs("results", exist_ok=True)

adapter = HF_REPO or LOCAL_ADAPTER
tok = AutoTokenizer.from_pretrained(MODEL_ID)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32).to("cuda")
model = PeftModel.from_pretrained(base, adapter).eval()

if not os.path.exists(GEN_FILE) and HF_REPO:  # fresh Colab session: pull generations saved by 03
    from huggingface_hub import hf_hub_download
    GEN_FILE = hf_hub_download(HF_REPO, "sft_before_after.jsonl")
rows = [json.loads(l) for l in open(GEN_FILE)]

# %% [markdown]
# ## Per-token KL over the full vocabulary
# For each response position t: forward = Σ_v p_sft·(log p_sft − log p_base), reverse = Σ_v p_base·(log p_base − log p_sft).

# %%
@torch.no_grad()
def token_kls(prompt, response):
    p_text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    p_ids = tok(p_text, return_tensors="pt").input_ids
    r_ids = tok(response + tok.eos_token, add_special_tokens=False, return_tensors="pt").input_ids
    ids = torch.cat([p_ids, r_ids], 1).to("cuda")
    lp_sft = F.log_softmax(model(ids).logits[0].float(), -1)
    with model.disable_adapter():
        lp_base = F.log_softmax(model(ids).logits[0].float(), -1)
    sl = slice(p_ids.shape[1] - 1, ids.shape[1] - 1)      # positions that predict response tokens
    a, b = lp_sft[sl], lp_base[sl]
    fwd = (a.exp() * (a - b)).sum(-1)                      # KL(SFT‖base)
    rev = (b.exp() * (b - a)).sum(-1)                      # KL(base‖SFT)
    return fwd.cpu(), rev.cpu(), ids[0].cpu(), p_ids.shape[1]

fwd_all, rev_all, records = [], [], []
for i, r in enumerate(rows):
    fwd, rev, ids, n_p = token_kls(r["prompt"], r["sft"])
    fwd_all.append(fwd); rev_all.append(rev)
    for j in range(len(fwd)):
        pos = n_p + j
        records.append({"ex": i, "token": tok.decode(ids[pos]), "fwd": fwd[j].item(), "rev": rev[j].item(),
                        "context": tok.decode(ids[max(n_p, pos - 12):pos])})
fwd_all, rev_all = torch.cat(fwd_all).numpy(), torch.cat(rev_all).numpy()

# %% Summary + histogram
summary = {"n_tokens": int(len(fwd_all)),
           "forward_kl_mean": float(fwd_all.mean()), "forward_kl_median": float(np.median(fwd_all)),
           "reverse_kl_mean": float(rev_all.mean()), "reverse_kl_median": float(np.median(rev_all))}
print(json.dumps(summary, indent=2))

bins = np.logspace(-6, np.log10(max(fwd_all.max(), rev_all.max()) + 1e-6), 60)
plt.figure(figsize=(8, 4))
plt.hist(np.clip(fwd_all, 1e-6, None), bins=bins, alpha=.6, label="KL(SFT‖base)")
plt.hist(np.clip(rev_all, 1e-6, None), bins=bins, alpha=.6, label="KL(base‖SFT)")
plt.xscale("log"); plt.xlabel("per-token KL (nats)"); plt.ylabel("count"); plt.legend()
plt.title("Most tokens barely move; a few carry most of the shift")
plt.savefig("results/03b_kl_hist.png", dpi=120, bbox_inches="tight"); plt.show()

# %% Top-15 tokens by forward KL, with context
top = sorted(records, key=lambda d: -d["fwd"])[:15]
for d in top:
    print(f"{d['fwd']:7.3f} | rev {d['rev']:7.3f} | …{d['context']!r} → [{d['token']!r}]")

# %%
json.dump({**summary, "top15": top}, open("results/03b_kl.json", "w"), indent=2)
