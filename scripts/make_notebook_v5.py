"""Build the DenseNet121 Kaggle entry point using Project-DL's research API."""

from pathlib import Path

from research_notebook import make_notebook

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "notebooks" / "research_v5.ipynb"
    print(make_notebook("v5", target))
