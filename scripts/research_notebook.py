"""Build portable Kaggle entry points backed by Project-DL's research API."""

import json
from pathlib import Path


def make_notebook(preset: str, target: Path) -> Path:
    """Write a notebook that runs the repository's tested five-fold pipeline.

    Args:
        preset: b1, v5, c2 or deit research recipe.
        target: Notebook destination.

    Returns:
        Written notebook path.
    """
    code = f"""from pathlib import Path
import sys

# Attach/upload Project-DL, DATA-03 manifest and the image dataset to Kaggle.
PROJECT_ROOT = Path("/kaggle/working/Project-DL")
DATA_ROOT = Path("/kaggle/input/chest-xray-pneumonia/chest_xray")
MANIFEST = PROJECT_ROOT / "artifacts/data/splits_protocol_b.csv"
OUTPUT = Path("/kaggle/working/results_{preset}")
SMOKE = False
if not PROJECT_ROOT.is_dir():
    raise FileNotFoundError("Set PROJECT_ROOT to your Project-DL checkout")
sys.path.insert(0, str(PROJECT_ROOT))
from src.research import PRESETS, run_five_fold

run_five_fold(PRESETS["{preset}"], MANIFEST, DATA_ROOT, OUTPUT, smoke=SMOKE)
"""
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                f"# RES-02 — {preset}\n",
                "Use Tesla T4 and enable Internet for pretrained weights.\n",
                "Install requirements-research.txt using the runtime's CUDA PyTorch.\n",
                "Training locks OOF before benchmark access.\n",
            ],
        },
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": code.splitlines(keepends=True),
        },
    ]
    if preset == "c2":
        next_code = """from src.research import select_c2_from_oof

# Frozen inputs must share the DATA-03 fold assignments of this run.
B1_OOF = Path("/kaggle/input/frozen-oof/predictions_oof_stretch_manh_groups.csv")
DENSE_OOF = (Path("/kaggle/input/frozen-oof")
             / "predictions_oof_densenet121_robust_groups.csv")
if not SMOKE:
    decision = select_c2_from_oof(OUTPUT, B1_OOF, DENSE_OOF)
    print(decision)
    # E0 winner: stop. This notebook contains no benchmark loader or scorer.
"""
    else:
        next_code = """from src.research import score_benchmark

# Run this cell only after reviewing the complete full-run OOF lock.
EVALUATE_BENCHMARK = False
if EVALUATE_BENCHMARK:
    print(score_benchmark(OUTPUT, DATA_ROOT))
"""
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": next_code.splitlines(keepends=True),
        }
    )
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
                "language": "python",
            }
        },
    }
    for index, cell in enumerate(cells):
        cell["id"] = f"res02-{preset}-{index}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return target
