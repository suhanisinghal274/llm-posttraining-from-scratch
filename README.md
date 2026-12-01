# llm-posttraining-from-scratch

A 28-day sprint through LLM post-training: from a hand-written PyTorch loop to SFT, preference tuning and RL.
Everything runs on a free Colab/Kaggle **T4 (16 GB, fp16 only, no bf16)**.

## Notebooks

| # | Notebook | What it does | T4 runtime (approx.) |
|---|---|---|---|
| 00 | [00_pytorch_loop](notebooks/00_pytorch_loop.ipynb) | MNIST MLP with a hand-written train/eval loop | ~3 min |
| 01 | [01_tiny_gpt](notebooks/01_tiny_gpt.ipynb) | Bigram baseline → tiny decoder-only GPT on a character dataset | ~10 min |
| 02 | [02_hf_inference](notebooks/02_hf_inference.ipynb) | HF inference: chat templates, log-probs, sampling temperature | ~3 min |
| 03 | [03_sft_lora](notebooks/03_sft_lora.ipynb) | LoRA SFT of Qwen2.5-0.5B-Instruct on 2k Alpaca examples; held-out loss + base vs SFT generations | ~15 min |
| 03b | [03b_kl_divergence](notebooks/03b_kl_divergence.ipynb) | Per-token forward/reverse KL between SFT and base | ~3 min |
| 03c | [03c_eval_harness](notebooks/03c_eval_harness.ipynb) | lm-evaluation-harness: gsm8k + MMLU, base vs SFT | ~25 min |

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
| MNIST MLP test accuracy (00) | TODO |
| Tiny-GPT val loss (01) | TODO |
| SFT held-out loss, base → SFT (03) | TODO |
| Mean per-token KL(SFT‖base) / KL(base‖SFT) (03b) | TODO |
| gsm8k, base → SFT (03c) | TODO |
| MMLU, base → SFT (03c) | TODO |
<!-- RESULTS:END -->

Notes: [notes/kl.md](notes/kl.md) · Progress: [learning-log.md](learning-log.md)
