# %% [markdown]
# # 03c · Did SFT cost general ability? lm-evaluation-harness, base vs SFT
# gsm8k (100 examples) and MMLU (5 per subject × 57 subjects), both through the chat template.
# Small limits keep this inside a T4 session, so treat deltas of a few points as noise.

# %% Config
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
HF_REPO = ""                       # adapter repo from 03; empty = local path
ADAPTER = HF_REPO or "outputs/qwen-sft-lora"

# %%
import json, os, lm_eval
os.makedirs("results", exist_ok=True)

TASKS = {  # task -> (limit, metric key in results)
    "gsm8k": (100, "exact_match,flexible-extract"),
    "mmlu": (5, "acc,none"),       # limit applies per subtask = per subject
}

def run(model_args):
    scores = {}
    for task, (limit, metric) in TASKS.items():
        out = lm_eval.simple_evaluate(
            model="hf", model_args=model_args, tasks=[task], limit=limit, batch_size=8,
            apply_chat_template=True, fewshot_as_multiturn=True, random_seed=0)
        scores[task] = out["results"][task][metric]
        print(task, scores[task])
    return scores

base_args = f"pretrained={MODEL_ID},dtype=float16"
results = {"base": run(base_args), "sft": run(f"{base_args},peft={ADAPTER}")}

# %% Save + markdown table
json.dump(results, open("results/03c_eval.json", "w"), indent=2)
print("| task | base | SFT | Δ |\n|---|---|---|---|")
for t in TASKS:
    b, s = results["base"][t], results["sft"][t]
    print(f"| {t} | {b:.3f} | {s:.3f} | {s - b:+.3f} |")
