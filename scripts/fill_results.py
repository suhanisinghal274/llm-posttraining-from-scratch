"""Read results/*.json and rewrite the Results table in README.md (between the RESULTS markers)."""
import json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"

def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else {}

m00, m01, m03, m03b, m03c, m04, m05 = (load(f) for f in
    ["00_mnist.json", "01_tiny_gpt.json", "03_sft.json", "03b_kl.json", "03c_eval.json", "04_dpo.json", "05_grpo.json"])
m05b = load("05_grpo_run2.json")

def fmt(x, spec=".4f"):
    return "TODO" if x is None else format(x, spec)

def arrow(a, b, spec=".4f"):
    if a is None or b is None: return "TODO"
    return f"{a:{spec}} → {b:{spec}} ({b - a:+{spec}})"

ev = lambda who, t: m03c.get(who, {}).get(t)
rows = [
    ("MNIST MLP test accuracy (00)", fmt(m00.get("mnist_mlp_test_acc"))),
    ("Tiny-GPT val loss (01)", fmt(m01.get("gpt_val_loss"))),
    ("SFT held-out loss, base → SFT (03)", arrow(m03.get("heldout_loss_base"), m03.get("heldout_loss_sft"))),
    ("Mean per-token KL(SFT‖base) / KL(base‖SFT) (03b)",
     "TODO" if not m03b else f"{m03b['forward_kl_mean']:.4f} / {m03b['reverse_kl_mean']:.4f}"),
    ("gsm8k, base → SFT (03c)", arrow(ev("base", "gsm8k"), ev("sft", "gsm8k"), ".3f")),
    ("MMLU, base → SFT (03c)", arrow(ev("base", "mmlu"), ev("sft", "mmlu"), ".3f")),
    ("DPO held-out preference accuracy, from scratch / TRL (04)",
     "TODO" if not m04 else f"{m04['from_scratch']['pref_acc']:.3f} / {m04['trl']['pref_acc']:.3f}"),
    ("GRPO on GSM8K, accuracy base → GRPO (05, run 1)", arrow(m05.get("gsm8k_acc_before"), m05.get("gsm8k_acc_after"), ".3f")),
    ("GRPO on GSM8K, accuracy base → GRPO (05, run 2)", arrow(m05b.get("gsm8k_acc_before"), m05b.get("gsm8k_acc_after"), ".3f")),
]
table = "| Metric | Value |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in rows)

readme = ROOT / "README.md"
text = readme.read_text(encoding="utf-8")
text = re.sub(r"(<!-- RESULTS:START -->\n).*?(\n<!-- RESULTS:END -->)",
              lambda m: m.group(1) + table + m.group(2), text, flags=re.S)
readme.write_text(text, encoding="utf-8")
print(table)
