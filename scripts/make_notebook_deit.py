"""Build the DeiT-Small Kaggle entry point using Project-DL's research API."""

from pathlib import Path

from research_notebook import make_notebook

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "notebooks" / "research_deit.ipynb"
    print(make_notebook("deit", target))
