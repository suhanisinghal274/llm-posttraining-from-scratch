"""Convert src/*.py (jupytext percent) → notebooks/*.ipynb, prepending a Colab badge and a pip cell."""
from pathlib import Path
import jupytext
from nbformat.v4 import new_code_cell, new_markdown_cell

MY_USER = "suhanisinghal274"  # your GitHub username
ROOT = Path(__file__).resolve().parents[1]
BASE = "transformers accelerate datasets"
PIP = {  # extra packages per notebook (Colab already has torch/torchvision/matplotlib)
    "00": "torch torchvision",
    "01": "torch",
    "02": f"-U {BASE}",
    "03": f"-U {BASE} peft trl",
    "03b": f"-U {BASE} peft",
    "03c": f"-U {BASE} peft lm-eval",
    "04": f"-U {BASE} peft trl",
    "05": f"-U {BASE} peft trl",
}

(ROOT / "notebooks").mkdir(exist_ok=True)
for src in sorted((ROOT / "src").glob("*.py")):
    nb = jupytext.read(src)
    name = src.stem + ".ipynb"
    url = f"https://colab.research.google.com/github/{MY_USER}/llm-posttraining-from-scratch/blob/main/notebooks/{name}"
    badge = f'[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})'
    nb.cells[:0] = [new_markdown_cell(badge), new_code_cell(f"!pip install -q {PIP[src.stem.split('_')[0]]}")]
    jupytext.write(nb, ROOT / "notebooks" / name, fmt="ipynb")
    print("wrote", name)
