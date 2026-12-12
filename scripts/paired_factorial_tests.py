"""Paired factorial inference at archived OOF locks on the known benchmark.

Run from any directory. Importing this module performs no I/O.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.ensemble import paired_specificity  # noqa: E402
from src.evaluation.research import align_oof_members  # noqa: E402

NAMES = ["resnet18", "stretch_nhe", "augment_manh", "stretch_manh"]
PAIRS = [
    ("resnet18", "stretch_nhe"),
    ("augment_manh", "stretch_manh"),
    ("resnet18", "augment_manh"),
    ("stretch_nhe", "stretch_manh"),
    ("resnet18", "stretch_manh"),
]


def boot_auc(
    labels: np.ndarray,
    baseline: np.ndarray,
    variant: np.ndarray,
    reps: int = 10000,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap AUC differences with shared group resampling indices.

    Args:
        labels: Aligned binary group labels.
        baseline: Baseline probabilities.
        variant: Variant probabilities.
        reps: Number of draws.
        seed: RNG seed.

    Returns:
        Percentile 95% interval for variant minus baseline AUC.
    """
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(reps):
        index = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[index])) == 2:
            differences.append(
                roc_auc_score(labels[index], variant[index])
                - roc_auc_score(labels[index], baseline[index])
            )
    low, high = np.percentile(differences, [2.5, 97.5])
    return float(low), float(high)


def main() -> None:
    """Load aligned groups and export factorial tests without retuning locks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "notebooks/results_v4",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "artifacts/research/res04/factorial_paired_tests.csv",
    )
    parser.add_argument("--reps", type=int, default=10000)
    args = parser.parse_args()
    members = {
        name: pd.read_csv(args.root / f"predictions_known_benchmark_{name}_groups.csv")
        for name in NAMES
    }
    aligned = align_oof_members(members)
    summary = pd.read_csv(args.root / "results_factorial_resize.csv")
    locks = summary[summary.unit == "filename_group"].set_index("experiment").threshold
    labels = aligned.label.to_numpy()
    rows = []
    for baseline, variant in PAIRS:
        a, b = aligned[baseline].to_numpy(), aligned[variant].to_numpy()
        stats = paired_specificity(
            labels, a >= locks[baseline], b >= locks[variant], reps=args.reps
        )
        lo, hi = boot_auc(labels, a, b, reps=args.reps)
        rows.append(
            {
                "baseline": baseline,
                "variant": variant,
                "scope": "known benchmark; NORMAL-only McNemar; unadjusted",
                **stats,
                "auc_ci_low": lo,
                "auc_ci_high": hi,
            }
        )
    table = pd.DataFrame(rows)
    destination = args.output or args.root / "results_paired_tests.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
