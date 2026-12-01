# %% [markdown]
# # 02 · Hugging Face inference with Qwen2.5-0.5B-Instruct
# Tokenizer → chat template → generate → inspect next-token probabilities.

# %%
# !pip install -q -U transformers accelerate
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

# %% [markdown]
# ## Tokenization

# %%
s = "Post-training turns a base model into an assistant."
ids = tok(s).input_ids
print(len(ids), "tokens:", [tok.decode([i]) for i in ids])

# %% [markdown]
# ## Chat template: what the model actually sees

# %%
msgs = [{"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Explain LoRA in two sentences."}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print(prompt)

# %%
inputs = tok(prompt, return_tensors="pt").to(device)
out = model.generate(**inputs, max_new_tokens=100, do_sample=False)
print(tok.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))

# %% [markdown]
# ## Token probabilities: top-5 candidates at each generated step

# %%
out = model.generate(**inputs, max_new_tokens=12, do_sample=False, output_scores=True, return_dict_in_generate=True)
for step, scores in enumerate(out.scores):
    p = scores[0].float().softmax(-1); top = p.topk(5)
    cands = ", ".join(f"{tok.decode([i])!r}:{v:.2f}" for v, i in zip(top.values.tolist(), top.indices.tolist()))
    print(f"step {step:2d} | {cands}")

# %% [markdown]
# ## Log-prob of a given answer (teacher forcing) — the quantity SFT, DPO and KL all build on

# %%
@torch.no_grad()
def answer_logprob(prompt, answer):
    p_ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    a_ids = tok(answer, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    ids = torch.cat([p_ids, a_ids], 1)
    logp = model(ids).logits[0, :-1].float().log_softmax(-1)
    tgt = ids[0, 1:]; lp = logp.gather(-1, tgt[:, None]).squeeze(-1)[p_ids.shape[1] - 1:]
    return lp.sum().item(), lp.mean().item()

q = tok.apply_chat_template([{"role": "user", "content": "What is 2+2?"}], tokenize=False, add_generation_prompt=True)
for a in ["2+2 equals 4.", "2+2 equals 5."]:
    print(a, "→ sum/mean logprob = %.2f / %.2f" % answer_logprob(q, a))

# %% [markdown]
# ## Temperature: same prompt, different sampling

# %%
for t in [0.2, 0.7, 1.3]:
    torch.manual_seed(0)
    o = model.generate(**inputs, max_new_tokens=40, do_sample=True, temperature=t)
    print(f"T={t}:", tok.decode(o[0, inputs.input_ids.shape[1]:], skip_special_tokens=True), "\n")
