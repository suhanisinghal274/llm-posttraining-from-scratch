# %% [markdown]
# # 05 · GRPO on GSM8K (reinforcement learning with a correctness reward)
# Instead of showing the model good answers (SFT) or good-vs-bad pairs (DPO), we let it
# answer maths word problems itself, check each answer automatically, and reward correct ones.
# GRPO samples a group of answers per question and pushes up the ones that beat the group average.
# We measure GSM8K accuracy before and after on 100 held-out questions.

# %% Config
# Every number we might want to change lives here.
import os
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"        # same base model as notebooks 03 and 04
N_TRAIN = int(os.environ.get("N_TRAIN", 250))   # training questions; set N_TRAIN=40 for a quick test run
N_EVAL = 100      # held-out test questions, scored before and after training
GROUP = int(os.environ.get("GROUP", 4))   # GRPO "group size": answers sampled per question (more = better advantage estimate, slower)
MAX_NEW = 256     # max tokens per answer; enough for a short worked solution
LR = float(os.environ.get("LR", 5e-6))    # learning rate; run 1 used 5e-6 and barely moved, LoRA usually needs 1e-5 or more
TAG = os.environ.get("TAG", "")           # suffix for result files, e.g. TAG=_run2 keeps run 1's results
SEED = 0

# %% Imports and setup
import json, re                         # json saves results; re finds the final number in an answer
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
torch.manual_seed(SEED)
os.makedirs("results", exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)

# %% [markdown]
# ## 1. Data
# GSM8K: grade-school maths word problems. Each "answer" ends with "#### <number>", which is the gold answer.

# %%
SYSTEM = "Solve the maths problem step by step. End with the final answer on its own line as: #### <number>"

def gold(answer_text):
    # The gold answer is whatever comes after "####", without commas (e.g. "1,200" -> "1200").
    return answer_text.split("####")[-1].strip().replace(",", "")

def to_prompt(ex):
    return {"prompt": [{"role": "system", "content": SYSTEM},           # instructions, same for every question
                       {"role": "user", "content": ex["question"]}],     # the word problem
            "gold": gold(ex["answer"])}                                   # correct final number, used by the reward

ds = load_dataset("openai/gsm8k", "main")
train = ds["train"].shuffle(seed=SEED).select(range(N_TRAIN)).map(to_prompt, remove_columns=ds["train"].column_names)
test = ds["test"].shuffle(seed=SEED).select(range(N_EVAL)).map(to_prompt, remove_columns=ds["test"].column_names)
print(train[0]["prompt"][1]["content"][:200], "->", train[0]["gold"])

# %% [markdown]
# ## 2. The reward: 1 if the final number is right, else 0
# This is a "verifiable reward": no reward model needed, we just check the answer.

# %%
NUM = re.compile(r"-?\d+(?:\.\d+)?")

def extract(text):
    # Prefer the number after "####"; if the model forgot the format, fall back to the last number it wrote.
    after = text.split("####")[-1] if "####" in text else text
    nums = NUM.findall(after.replace(",", ""))
    return nums[-1] if nums else None

def same(pred, g):
    # Compare as numbers so "18" and "18.0" both count as correct.
    try:
        return pred is not None and abs(float(pred) - float(g)) < 1e-6
    except ValueError:
        return False

def correctness_reward(completions, gold, **kwargs):
    # TRL calls this with one completion per sampled answer, plus the dataset's "gold" column lined up with them.
    # For chat prompts, each completion is a list of messages; the answer text is in the last one.
    texts = [c[-1]["content"] if isinstance(c, list) else c for c in completions]
    return [1.0 if same(extract(t), g) else 0.0 for t, g in zip(texts, gold)]

print(correctness_reward([[{"content": "So 3+4=7.\n#### 7"}], [{"content": "#### 8"}]], ["7", "7"]))  # expect [1.0, 0.0]

# %% [markdown]
# ## 3. Accuracy before training (greedy decoding, batched)

# %%
@torch.no_grad()
def gsm8k_accuracy(model, rows, bs=16):
    tok.padding_side = "left"           # left padding so every answer starts right after its prompt
    model.eval(); correct = 0
    for i in range(0, len(rows), bs):
        batch = rows.select(range(i, min(i + bs, len(rows))))
        texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in batch["prompt"]]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        answers = tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        correct += sum(same(extract(a), g) for a, g in zip(answers, batch["gold"]))
    return correct / len(rows)

model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to("cuda")
acc_before = gsm8k_accuracy(model, test)
print(f"GSM8K accuracy before GRPO: {acc_before:.3f}")

# %% [markdown]
# ## 4. Train with TRL's GRPOTrainer
# For each question: sample GROUP answers, score them, advantage = (reward - group mean) / group std.
# Answers better than their group's average get pushed up, worse ones pushed down. No value model needed.

# %%
from trl import GRPOConfig, GRPOTrainer
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
cfg = GRPOConfig(
    output_dir="outputs/grpo",
    learning_rate=LR,
    num_generations=GROUP,                 # answers sampled per question
    per_device_train_batch_size=GROUP * 2, # 8 answers per step = 2 questions x 4 answers (must divide by GROUP)
    gradient_accumulation_steps=2,         # update every 2 steps = 4 questions per update
    max_completion_length=MAX_NEW,
    temperature=0.9,                       # sampling needs randomness, or all 4 answers are the same and nothing is learned
    num_train_epochs=1,
    fp16=True,                             # float16 autocast on the T4
    logging_steps=2, save_strategy="no", report_to="none", seed=SEED,
)
trainer = GRPOTrainer(model=model, reward_funcs=[correctness_reward], args=cfg,
                      train_dataset=train, processing_class=tok, peft_config=lora)
trainer.train()

# %% [markdown]
# ## 5. Accuracy after training, the reward curve, and results

# %%
acc_after = gsm8k_accuracy(trainer.model, test)
print(f"GSM8K accuracy: before {acc_before:.3f} -> after {acc_after:.3f}")

# Mean reward per logged step = fraction of sampled answers that were correct. It should trend upward.
curve = [(h["step"], h["reward"]) for h in trainer.state.log_history if "reward" in h]
# Share of questions where all GROUP answers got the same reward (all right or all wrong).
# Those give zero advantage, so GRPO learns nothing from them. High values mean little learning signal.
zero_std = [(h["step"], h["frac_reward_zero_std"]) for h in trainer.state.log_history if "frac_reward_zero_std" in h]
print("share of questions with no learning signal:", [(s, round(z, 2)) for s, z in zero_std])
print("reward curve (step, mean reward):", [(s, round(r, 3)) for s, r in curve])

json.dump({"gsm8k_acc_before": acc_before, "gsm8k_acc_after": acc_after, "n_train": N_TRAIN, "n_eval": N_EVAL,
           "group_size": GROUP, "lr": LR, "reward_curve": curve, "frac_reward_zero_std": zero_std},
          open(f"results/05_grpo{TAG}.json", "w"), indent=2)

try:  # save a plot too (the JSON keeps the numbers if the plot can't be made)
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 3.5))
    plt.plot([s for s, _ in curve], [r for _, r in curve], marker="o")
    plt.xlabel("training step"); plt.ylabel("mean reward (fraction correct)"); plt.title("GRPO on GSM8K: reward curve")
    plt.savefig(f"results/05_grpo_reward{TAG}.png", dpi=120, bbox_inches="tight")
except Exception as e:
    print("plot skipped:", e)

print("| | GSM8K accuracy (100 q) |\n|---|---|")
print(f"| base | {acc_before:.3f} |\n| after GRPO | {acc_after:.3f} |")
