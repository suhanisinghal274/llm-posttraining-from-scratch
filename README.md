# llm-posttraining-from-scratch

A 28-day sprint through LLM post-training: from a hand-written PyTorch loop to SFT, preference tuning and RL.
Everything runs on a free Colab/Kaggle **T4 (16 GB, fp16 only, no bf16)**.

**Write-up:** [LLM Post-Training From Scratch on a Free GPU: SFT, DPO, GRPO and Self-Distillation](https://medium.com/@singhal.suhani274/llm-post-training-from-scratch-on-a-free-gpu-sft-dpo-grpo-and-self-distillation-791550ffb17f) (Medium): the theory behind each method, worked examples, and what these results mean.

## Notebooks

| # | Notebook | What it does | T4 runtime (approx.) |
|---|---|---|---|
| 00 | [00_pytorch_loop](notebooks/00_pytorch_loop.ipynb) | MNIST MLP with a hand-written train/eval loop | ~3 min |
| 01 | [01_tiny_gpt](notebooks/01_tiny_gpt.ipynb) | Bigram baseline → tiny decoder-only GPT on a character dataset | ~10 min |
| 02 | [02_hf_inference](notebooks/02_hf_inference.ipynb) | HF inference: chat templates, log-probs, sampling temperature | ~3 min |
| 03 | [03_sft_lora](notebooks/03_sft_lora.ipynb) | LoRA SFT of Qwen2.5-0.5B-Instruct on 2k Alpaca examples; held-out loss + base vs SFT generations | ~15 min |
| 03b | [03b_kl_divergence](notebooks/03b_kl_divergence.ipynb) | Per-token forward/reverse KL between SFT and base | ~3 min |
| 03c | [03c_eval_harness](notebooks/03c_eval_harness.ipynb) | lm-evaluation-harness: gsm8k + MMLU, base vs SFT | ~25 min |
| 04 | [04_dpo_from_scratch](notebooks/04_dpo_from_scratch.ipynb) | Hand-written DPO loss vs TRL's `DPOTrainer` on 2k UltraFeedback pairs, scored the same way | not recorded |
| 05 | [05_grpo_gsm8k](notebooks/05_grpo_gsm8k.ipynb) | GRPO on GSM8K with a correctness reward; two runs, before vs after accuracy | not recorded |

## How to run

**Colab/Kaggle:** open a notebook via its "Open in Colab" badge, set the runtime to T4 GPU, run all.
Each notebook starts with its own `pip install` cell. For 03 → 03b/03c in separate sessions, set
`HF_REPO` in the config cell of all three (03 pushes the adapter and generations; 03b/03c pull them).

**All GPU notebooks in one go (Colab or Kaggle, T4, internet on):**
```bash
!git clone -q https://github.com/suhanisinghal274/llm-posttraining-from-scratch repo
!cd repo && bash scripts/run_all.sh
```
Runs 01 → 03 → 03b → 03c, checks for a GPU first, keeps the platform's CUDA build of torch, and prints each result as it finishes.

**Locally:**
```bash
pip install -r requirements.txt
python src/03_sft_lora.py          # src/*.py are jupytext percent scripts
python scripts/fill_results.py     # writes results/*.json into the table below
```
Notebooks are generated from `src/` with `python scripts/build_notebooks.py`.

## Results

<!-- RESULTS:START -->
| Metric | Value |
|---|---|
| MNIST MLP test accuracy (00) | 0.9761 |
| Tiny-GPT val loss (01) | 1.4830 |
| SFT held-out loss, base → SFT (03) | 2.1473 → 1.2625 (-0.8848) |
| Mean per-token KL(SFT‖base) / KL(base‖SFT) (03b) | 0.0611 / 0.0539 |
| gsm8k, base → SFT (03c) | 0.350 → 0.280 (-0.070) |
| MMLU, base → SFT (03c) | 0.470 → 0.456 (-0.014) |
| DPO held-out preference accuracy, from scratch / TRL (04) | 0.570 / 0.560 |
| GRPO on GSM8K, accuracy base → GRPO (05, run 1) | 0.320 → 0.350 (+0.030) |
| GRPO on GSM8K, accuracy base → GRPO (05, run 2) | 0.320 → 0.360 (+0.040) |
<!-- RESULTS:END -->

**SFT vs DPO vs GRPO at a glance**

| Method | What it learns from | Data it needs | Notebook | Result here |
|---|---|---|---|---|
| SFT | Copies demonstration answers (next-token cross-entropy) | Prompt → good answer | 03 | Held-out loss 2.15 → 1.26; cost GSM8K 0.35 → 0.28 |
| DPO | Prefers the chosen answer over the rejected one, relative to a frozen reference | Prompt → chosen + rejected answer | 04 | Preference accuracy 0.570 (from scratch) vs 0.560 (TRL) |
| GRPO | Rewards its own sampled answers; each answer is compared with its group's average | Prompts + an automatic checker | 05 | GSM8K 0.32 → 0.36 (run 2), within noise |

**What the numbers say (Week 1).** LoRA SFT on 2k Alpaca examples cut held-out loss by ~41%. The model moved little overall (median per-token KL ≈ 0.02 nats), and the shift sits in a few tokens: how answers start ("Here", "There", "1") and when to stop (`<|im_end|>`). It cost some general ability: GSM8K 35% → 28% and MMLU 47.0% → 45.6%. With 100 GSM8K questions the 95% interval is roughly ±9 points, so the GSM8K drop is suggestive rather than conclusive; the MMLU change is within noise. Runs: MNIST on Colab T4, the rest on Kaggle T4 (1 Dec 2026). Tiny-GPT bigram baseline val loss: 2.4828.

**DPO from scratch (04).** A hand-written DPO loss gives exactly ln 2 ≈ 0.6931 before training (policy = reference), and after one epoch on 2,000 UltraFeedback pairs it matches TRL's `DPOTrainer`: held-out preference accuracy 0.570 vs 0.560 on the same 200 pairs, scored by one shared function. The effect is small (200 pairs give about ±7 points), which is expected for a 0.5B model with LoRA and one epoch. Training margins reached +1.5 while held-out margins stayed near +0.27, a sign the model fits training pairs faster than it generalises. TRL's lower held-out loss (0.656 vs 0.691) likely comes from differences in learning-rate schedule and how it formats the end of each answer. Kaggle T4, 9 Dec 2026.

**GRPO on GSM8K (05), run 1: a null result.** TRL's `GRPOTrainer` with a correctness reward (1 if the final number matches), 250 training questions, 4 sampled answers per question, LoRA, learning rate 5e-6. GSM8K accuracy went 0.32 → 0.35 on 100 held-out questions, but the 95% interval on that difference is about ±13 points, and the reward curve stayed flat (first half 0.37, second half 0.35). The likely causes: a learning rate too small for LoRA, only 62 steps, and groups of 4 where all answers are right or all wrong give zero advantage, so no learning signal. Run 2 raises the learning rate and group size and logs how often groups have no signal. Plot: [results/05_grpo_reward.png](results/05_grpo_reward.png). Kaggle T4, 10 Dec 2026.

**GRPO run 2: a small step in the right direction.** Learning rate 3e-5 and 8 answers per question. Mean training reward rose to 0.43 (run 1: 0.36) and now trends slightly up (+0.03 over the run), and GSM8K went 0.32 → 0.36, still inside the ±13-point noise. Even with 8 answers, about a third of questions (33% on average) gave no learning signal because every answer scored the same. A clearer result needs many more steps than one epoch over 250 questions. Plot: [results/05_grpo_reward_compare.png](results/05_grpo_reward_compare.png).

Notes: [SFT](notes/sft.md) · [KL](notes/kl.md) · [DPO](notes/dpo.md) · [GRPO](notes/grpo.md) · [RLHF](notes/rlhf.md) · Progress: [learning-log.md](learning-log.md)

Built with Claude (Anthropic) as an AI pair-programmer.
