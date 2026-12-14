"""Class-conditional score shift measured with one fold model on both sides.

Compares fold ``k``'s held-out validation predictions against fold ``k``'s own
benchmark predictions without ensembling, eliminating scoring-function mismatch
when testing whether domain shift concentrates inside ``NORMAL``.

Usage:
    python scripts/fold_matched_score_shift.py
    python scripts/fold_matched_score_shift.py --verify-frozen
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESULTS = Path("notebooks/results_v4")
CONFIGS = ["resnet18", "stretch_nhe", "augment_manh", "stretch_manh"]
LABEL = {
    "resnet18": "letterbox+nhẹ",
    "stretch_nhe": "stretch+nhẹ",
    "augment_manh": "letterbox+mạnh",
    "stretch_manh": "stretch+mạnh",
}
CLIPS = (1e-4, 1e-6, 1e-8)


def to_group(
    frame: pd.DataFrame, prob_column: str = "p_pneumonia"
) -> Tuple[np.ndarray, np.ndarray]:
    """Collapse image scores to one mean score per filename-derived group.

    Args:
        frame: Predictions with ``group_id``, ``class_id`` and ``prob_column``.
        prob_column: Name of the probability column.

    Returns:
        Tuple of ``(labels, probabilities)`` ordered by group id.
    """
    rolled = (
        frame.groupby("group_id")
        .agg(y=("class_id", "first"), p=(prob_column, "mean"))
        .sort_index()
    )
    return rolled["y"].to_numpy(), rolled["p"].to_numpy()


def logit(p: Sequence[float] | np.ndarray, clip: float) -> np.ndarray:
    """Compute log-odds at an explicit probability clip.

    Args:
        p: Probabilities.
        clip: Distance from 0 and 1 to clamp to.

    Returns:
        Log-odds array.
    """
    arr = np.clip(np.asarray(p, dtype=float), clip, 1.0 - clip)
    return np.log(arr / (1.0 - arr))


def summarize_shift_frame(frame: pd.DataFrame) -> None:
    """Print median 5-fold NORMAL vs PNEUMONIA shift ratios from ``frame``.

    Args:
        frame: Table produced by ``fold_matched_score_shift.py``.
    """
    reference = frame[np.isclose(frame["clip"], 1e-6)]
    print("TỈ SỐ shift NORMAL / shift PNEUMONIA (clip 1e-6, trung vị 5 fold)\n")
    for name in CONFIGS:
        block = reference[reference["experiment"] == name]
        ks_ratio = float(block["ks_normal"].median() / block["ks_pneumonia"].median())
        w_ratio = float(
            block["wasserstein_normal"].median()
            / max(float(block["wasserstein_pneumonia"].median()), 1e-9)
        )
        print(f"  {LABEL[name]:<16} KS ×{ks_ratio:>5.1f}   W1 ×{w_ratio:>6.1f}")


def main(argv: Sequence[str] | None = None) -> None:
    """Compute fold-matched class-conditional score shift or verify frozen CSV.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--verify-frozen", action="store_true")
    args = parser.parse_args(argv)

    output_path = args.results_dir / "results_fold_matched_score_shift.csv"
    if args.verify_frozen:
        summarize_shift_frame(pd.read_csv(output_path))
        return

    bench_all = pd.read_csv(args.results_dir / "predictions_benchmark_per_fold.csv")
    rows = []
    for name in CONFIGS:
        for fold in range(5):
            source = pd.read_csv(
                args.results_dir / f"validation_predictions_{name}_fold{fold}.csv",
                usecols=["group_id", "class_id", "p_pneumonia"],
            )
            target = bench_all[
                (bench_all["experiment"] == name) & (bench_all["fold"] == fold)
            ]
            y_s, p_s = to_group(source)
            y_t, p_t = to_group(target)

            for clip in CLIPS:
                z_s, z_t = logit(p_s, clip), logit(p_t, clip)
                entry: dict[str, float | int | str] = {
                    "experiment": name,
                    "fold": fold,
                    "clip": clip,
                    "n_source": int(len(y_s)),
                    "n_target": int(len(y_t)),
                }
                for label, cls in ((0, "normal"), (1, "pneumonia")):
                    a, b = z_s[y_s == label], z_t[y_t == label]
                    statistic, pvalue = ks_2samp(a, b)
                    entry.update(
                        {
                            f"ks_{cls}": float(statistic),
                            f"ks_p_{cls}": float(pvalue),
                            f"wasserstein_{cls}": float(wasserstein_distance(a, b)),
                            f"median_gap_{cls}": float(np.median(b) - np.median(a)),
                            f"n_source_{cls}": int((y_s == label).sum()),
                            f"n_target_{cls}": int((y_t == label).sum()),
                        }
                    )
                rows.append(entry)

    frame = pd.DataFrame(rows)
    frame.to_csv(output_path, index=False)
    summarize_shift_frame(frame)
    print(f"\n→ {output_path.name}")


if __name__ == "__main__":
    main()
