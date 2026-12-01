# %% [markdown]
# # 03 · SFT with LoRA (Qwen2.5-0.5B-Instruct on Alpaca)
# TRL `SFTTrainer` + PEFT LoRA on a free T4. Model weights in fp32, compute in fp16 autocast
# (T4 has no bf16). Measures held-out loss before/after and saves base-vs-SFT generations.

# %% Config
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
HF_REPO = ""             # e.g. "<HF_USER>/qwen2.5-0.5b-alpaca-lora"; empty = don't push
OUT_DIR = "outputs/qwen-sft-lora"
N_TRAIN, N_EVAL, SEED = 2000, 50, 0

# %%
import json, os, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
torch.manual_seed(SEED)
os.makedirs("results", exist_ok=True)

# %% [markdown]
# ## Data: Alpaca → chat "messages"

# %%
def to_messages(ex):
    user = ex["instruction"] + (f"\n\n{ex['input']}" if ex["input"].strip() else "")
    return {"messages": [{"role": "user", "content": user},
                         {"role": "assistant", "content": ex["output"]}]}

raw = load_dataset("yahma/alpaca-cleaned", split="train").shuffle(seed=SEED)
train_ds = raw.select(range(N_TRAIN)).map(to_messages, remove_columns=raw.column_names)
eval_ds = raw.select(range(N_TRAIN, N_TRAIN + N_EVAL)).map(to_messages, remove_columns=raw.column_names)
print(train_ds[0]["messages"])

# %% [markdown]
# ## Model (fp32 weights) + LoRA on every linear projection

# %%
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to("cuda")

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
cfg = SFTConfig(
    output_dir=OUT_DIR, max_length=512, num_train_epochs=1,
    per_device_train_batch_size=4, gradient_accumulation_steps=4, per_device_eval_batch_size=8,
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=6,          # ~5% of 125 optimizer steps
    fp16=True,                      # autocast fp16; master weights stay fp32
    logging_steps=10, save_strategy="no", report_to="none", seed=SEED,
)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=eval_ds,
                     processing_class=tok, peft_config=lora)
trainer.model.print_trainable_parameters()

# %% [markdown]
# ## Held-out loss before training (adapter disabled = base model)

# %%
with trainer.model.disable_adapter():
    loss_before = trainer.evaluate()["eval_loss"]
print(f"held-out loss, base: {loss_before:.4f}")

# %% Train
trainer.train()
loss_after = trainer.evaluate()["eval_loss"]
print(f"held-out loss: base {loss_before:.4f} → SFT {loss_after:.4f}")

# %% [markdown]
# ## Greedy generations: base vs SFT on all 50 held-out prompts (batched, left padding)

# %%
peft_model = trainer.model.eval()
tok.padding_side = "left"
prompts = [ex["messages"][0]["content"] for ex in eval_ds]
refs = [ex["messages"][1]["content"] for ex in eval_ds]

@torch.no_grad()
def generate(batch_prompts, max_new_tokens=256):
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in batch_prompts]
    enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        out = peft_model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)

def generate_all(bs=10):
    return [o for i in range(0, len(prompts), bs) for o in generate(prompts[i:i + bs])]

with peft_model.disable_adapter():
    base_out = generate_all()
sft_out = generate_all()

rows = [{"prompt": p, "reference": r, "base": b, "sft": s} for p, r, b, s in zip(prompts, refs, base_out, sft_out)]
with open("results/sft_before_after.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")

for r in rows[:5]:
    print("=" * 80, "\nPROMPT:", r["prompt"][:300], "\n--- BASE:\n", r["base"][:500], "\n--- SFT:\n", r["sft"][:500])

# %% [markdown]
# ## Save adapter + metrics (optionally push to the Hub)

# %%
peft_model.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
metrics = {"heldout_loss_base": loss_before, "heldout_loss_sft": loss_after,
           "n_train": N_TRAIN, "n_eval": N_EVAL, "lora_r": 16, "lora_alpha": 32}
json.dump(metrics, open("results/03_sft.json", "w"), indent=2)
print(metrics)

if HF_REPO:  # needs `huggingface_hub.login()` or HF_TOKEN
    peft_model.push_to_hub(HF_REPO); tok.push_to_hub(HF_REPO)
    from huggingface_hub import upload_file  # 03b can fetch the generations from here
    upload_file(path_or_fileobj="results/sft_before_after.jsonl", path_in_repo="sft_before_after.jsonl", repo_id=HF_REPO)
