# %% [markdown]
# # 04 · DPO from scratch vs TRL's DPOTrainer
# We teach Qwen2.5-0.5B-Instruct to prefer "good" answers over "bad" ones using ~2,000
# human preference pairs (UltraFeedback), with LoRA so it fits a free T4 GPU.
# We do it twice: once with our own hand-written DPO loss, once with TRL's DPOTrainer,
# then score both models the same way to check our version is correct.

# %% Config
# Every number we might want to change lives here, so the rest of the file never needs editing.
import os
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"   # the base model we fine-tune (same one as notebook 03)
N_TRAIN = int(os.environ.get("N_TRAIN", 2000))  # how many preference pairs to train on; set N_TRAIN=200 for a quick test run
N_EVAL = 200      # held-out pairs we never train on, used only to score the models
MAX_LEN = 512     # max tokens for prompt + answer; longer pairs are dropped so nothing gets cut off
BETA = 0.1        # DPO's beta: how strongly the model is kept close to the original (bigger = stays closer)
SEED = 0          # fixed random seed so every run picks the same data and gives comparable numbers
LR = 5e-5         # learning rate for the LoRA weights
ACC = 16          # gradient accumulation: we update the weights once every 16 pairs (an "effective batch" of 16)

# %% Imports and setup
import json, math                       # json: save results to a file; math: we need log(2) for the sanity check
import torch                            # PyTorch: tensors, GPU, autograd
import torch.nn.functional as F         # F.log_softmax and F.logsigmoid live here
from datasets import load_dataset       # downloads the preference dataset from Hugging Face
from transformers import AutoTokenizer, AutoModelForCausalLM   # loads Qwen's tokenizer and model
from peft import LoraConfig, get_peft_model                    # adds small trainable LoRA layers to the model
torch.manual_seed(SEED)                 # same seed = same LoRA initialisation every run
os.makedirs("results", exist_ok=True)   # folder where results/04_dpo.json will be saved
tok = AutoTokenizer.from_pretrained(MODEL_ID)  # turns text into token ids and back

# %% [markdown]
# ## 1. Data
# Each row has a "chosen" conversation (the better answer) and a "rejected" one (the worse answer).
# Both start with the same user message; only the final assistant answer differs.

# %% Load and look at one example
raw = load_dataset("trl-lib/ultrafeedback_binarized", split="train").shuffle(seed=SEED)  # shuffle so we get a random mix
print(raw[0].keys())          # shows the column names, so we know the format
print(raw[0]["chosen"])       # one full "chosen" conversation: a list of {"role", "content"} messages

# %% Split each row into (prompt, chosen answer, rejected answer)
def split(ex):
    return {
        "prompt": ex["chosen"][:-1],                       # every message except the last one = the question
        "chosen_text": ex["chosen"][-1]["content"],        # the last message of "chosen" = the good answer
        "rejected_text": ex["rejected"][-1]["content"],    # the last message of "rejected" = the bad answer
    }

def fits(ex):
    # Count tokens of the prompt (formatted the way Qwen expects) plus the longer of the two answers.
    p = tok.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True)
    n = len(tok(p).input_ids)
    longest = max(len(tok(ex["chosen_text"]).input_ids), len(tok(ex["rejected_text"]).input_ids))
    return n + longest + 1 <= MAX_LEN   # +1 for the end-of-answer token; keep only pairs that fit

data = raw.select(range(6000)).map(split).filter(fits)   # take 6,000 rows, reshape them, drop the too-long ones
train = data.select(range(N_TRAIN))                       # first N_TRAIN pairs for training
test = data.select(range(N_TRAIN, N_TRAIN + N_EVAL))      # the next 200 pairs for scoring (never trained on)
print("train pairs:", len(train), "| test pairs:", len(test))

# %% [markdown]
# ## 2. Model with LoRA
# LoRA freezes the original weights and trains small extra matrices next to them.
# Switching LoRA off gives back the original model, which DPO uses as its "reference".

# %%
lora = LoraConfig(
    r=16,                         # size of the LoRA matrices (bigger = more capacity, more memory)
    lora_alpha=32,                # scaling factor for LoRA's output (usually 2 × r)
    lora_dropout=0.05,            # a little dropout to reduce overfitting
    target_modules="all-linear",  # add LoRA to every linear layer (attention and MLP)
    task_type="CAUSAL_LM",        # we are training a next-token-prediction language model
)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to("cuda")  # load Qwen in float32 onto the GPU
policy = get_peft_model(base, lora)    # "policy" = the model we train (Qwen + LoRA)
policy.print_trainable_parameters()   # should show well under 2% of weights are trainable

# %% [markdown]
# ## 3. The two core functions
# `completion_logp` scores how likely the model thinks an answer is, given the prompt.
# `dpo_loss` turns four such scores into the DPO loss.

# %%
def completion_logp(model, prompt_msgs, answer):
    """Sum of log p(answer token | everything before it). Prompt tokens are NOT counted."""
    # 1. Format the prompt exactly as Qwen saw chats during its training, ending with "assistant:" so the answer follows.
    p = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    # 2. Turn prompt and answer into token ids separately, so we know where the answer starts.
    #    The answer gets an end-of-text token added, because finishing the answer is part of the answer.
    p_ids = tok(p, add_special_tokens=False, return_tensors="pt").input_ids
    a_ids = tok(answer + tok.eos_token, add_special_tokens=False, return_tensors="pt").input_ids
    # 3. Glue them into one sequence [prompt tokens, answer tokens] and move it to the GPU.
    ids = torch.cat([p_ids, a_ids], dim=1).to("cuda")
    # 4. Run the model. logits has shape [sequence length, vocabulary size].
    #    log_softmax turns them into log-probabilities. .float() does this in float32,
    #    because in float16 tiny probabilities round to zero and break the loss.
    logp = F.log_softmax(model(ids).logits[0].float(), dim=-1)
    # 5. The output at position i is the model's guess for token i+1.
    #    So the answer tokens (positions n..end) are predicted by positions n-1..end-1.
    n = p_ids.shape[1]                      # number of prompt tokens
    sl = slice(n - 1, ids.shape[1] - 1)     # the positions whose next token is an answer token
    answer_tokens = ids[0, n:]              # the actual answer token ids
    # 6. For each of those positions, look up the log-probability of the real answer token, then add them up.
    return logp[sl].gather(-1, answer_tokens.unsqueeze(-1)).squeeze(-1).sum()

def dpo_loss(pc, pr, rc, rr, beta=BETA):
    """pc/pr: policy log-p of chosen/rejected answer. rc/rr: the same from the reference (LoRA off)."""
    # Implicit reward: how much MORE likely the trained model makes an answer than the original model did.
    chosen_r = beta * (pc - rc)
    rejected_r = beta * (pr - rr)
    # DPO loss: push the chosen reward above the rejected one. logsigmoid is a numerically safe log(sigmoid(x)).
    loss = -F.logsigmoid(chosen_r - rejected_r).mean()
    # Return the rewards too (detached = not part of the gradient) so we can print and score them.
    return loss, chosen_r.detach(), rejected_r.detach()

# %% [markdown]
# ## 4. Sanity check: the loss must be exactly ln 2 before training
# LoRA starts with one matrix all zeros, so the policy equals the reference: both rewards are 0,
# sigmoid(0) = 0.5, and -log(0.5) = ln 2 ≈ 0.6931. Anything else means a bug above.

# %%
ex = train[0]
with torch.no_grad():                              # no gradients needed, we are only measuring
    pc = completion_logp(policy, ex["prompt"], ex["chosen_text"])
    pr = completion_logp(policy, ex["prompt"], ex["rejected_text"])
    with policy.disable_adapter():                 # temporarily switch LoRA off = the reference model
        rc = completion_logp(policy, ex["prompt"], ex["chosen_text"])
        rr = completion_logp(policy, ex["prompt"], ex["rejected_text"])
loss, cr, rj = dpo_loss(pc, pr, rc, rr)
print(f"sanity check: loss {loss.item():.4f} (should be {math.log(2):.4f}), rewards {cr.item():.4f} / {rj.item():.4f} (should be 0)")
assert abs(loss.item() - math.log(2)) < 1e-4, "Loss at step 0 is not ln 2: check completion_logp and dpo_loss"

# %% [markdown]
# ## 5. Train with our own DPO loop

# %% Precompute reference scores once
# The reference model never changes, so we score every training pair with it once, up front.
# This halves the work inside the training loop. (TRL calls this precompute_ref_log_probs.)
policy.eval()                                      # eval mode: turns dropout off for stable scores
with torch.no_grad(), policy.disable_adapter():
    ref = [(completion_logp(policy, e["prompt"], e["chosen_text"]).item(),
            completion_logp(policy, e["prompt"], e["rejected_text"]).item()) for e in train]

# %% Training loop
policy.train()                                     # training mode: dropout back on
opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=LR)  # optimise only the LoRA weights
scaler = torch.amp.GradScaler("cuda")              # scales the loss so float16 gradients don't underflow to zero
for i, e in enumerate(train):                      # one preference pair at a time
    with torch.autocast("cuda", dtype=torch.float16):   # run the model in float16 for speed (T4 has no bfloat16)
        pc = completion_logp(policy, e["prompt"], e["chosen_text"])
        pr = completion_logp(policy, e["prompt"], e["rejected_text"])
    rc, rr = (torch.tensor(v, device="cuda") for v in ref[i])   # the precomputed reference scores for this pair
    loss, cr, rj = dpo_loss(pc, pr, rc, rr)
    scaler.scale(loss / ACC).backward()            # divide by ACC so 16 small steps add up to one average gradient
    if (i + 1) % ACC == 0:                         # every 16 pairs: apply the update, then clear the gradients
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
    if i % 200 == 0:                               # progress print: loss should fall from 0.693, margin should turn positive
        print(f"pair {i}: loss {loss.item():.3f}  margin {(cr - rj).item():+.3f}")

# %% [markdown]
# ## 6. One scoring function for both models
# For each held-out pair: does the model give the chosen answer a higher reward than the rejected one?

# %%
@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    correct, margins, losses = 0, [], []
    for e in rows:
        pc = completion_logp(model, e["prompt"], e["chosen_text"])
        pr = completion_logp(model, e["prompt"], e["rejected_text"])
        with model.disable_adapter():
            rc = completion_logp(model, e["prompt"], e["chosen_text"])
            rr = completion_logp(model, e["prompt"], e["rejected_text"])
        l, cr, rj = dpo_loss(pc, pr, rc, rr)
        correct += int(cr > rj)                    # 1 if the model prefers the human-preferred answer
        margins.append((cr - rj).item())           # how strongly it prefers it
        losses.append(l.item())
    return {"pref_acc": correct / len(rows),               # 0.5 = coin flip, higher = learned the preference
            "mean_margin": sum(margins) / len(margins),
            "loss": sum(losses) / len(losses)}

scratch = evaluate(policy, test)
print("from scratch:", scratch)

# %% [markdown]
# ## 7. Same training with TRL's DPOTrainer

# %%
from trl import DPOConfig, DPOTrainer
del policy, base                                  # free the GPU memory used by our model
torch.cuda.empty_cache()
model2 = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to("cuda")  # a fresh copy of Qwen
cfg = DPOConfig(
    output_dir="outputs/dpo-trl",                 # where TRL would save checkpoints (we turn saving off below)
    beta=BETA, learning_rate=LR,                  # same beta and learning rate as our run
    per_device_train_batch_size=1, gradient_accumulation_steps=ACC,   # same effective batch of 16
    num_train_epochs=1,                           # one pass over the 2,000 pairs, like our loop
    max_length=MAX_LEN,
    fp16=True,                                    # float16 autocast, like our loop
    logging_steps=10, save_strategy="no", report_to="none", seed=SEED,
)
trainer = DPOTrainer(
    model=model2, args=cfg, processing_class=tok,
    peft_config=lora,                             # TRL adds the same LoRA and uses LoRA-off as the reference
    train_dataset=train.select_columns(["chosen", "rejected"]),   # TRL reads the original conversation columns
    eval_dataset=test.select_columns(["chosen", "rejected"]),
)
trainer.train()
trl_res = evaluate(trainer.model, test)           # score TRL's model with OUR function, so the comparison is fair
print("TRL:", trl_res)

# %% [markdown]
# ## 8. Save and compare

# %%
json.dump({"from_scratch": scratch, "trl": trl_res, "n_train": len(train), "n_eval": len(test),
           "beta": BETA, "lr": LR}, open("results/04_dpo.json", "w"), indent=2)
print("| | pref acc | mean margin | loss |\n|---|---|---|---|")
for name, r in [("from scratch", scratch), ("TRL DPOTrainer", trl_res)]:
    print(f"| {name} | {r['pref_acc']:.3f} | {r['mean_margin']:+.3f} | {r['loss']:.3f} |")
