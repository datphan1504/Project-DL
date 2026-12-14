"""Phase 2A.0 — test pure label/prior shift against class-conditional shift.

Tests whether the specificity collapse on the benchmark can be explained by a
pure change in class prevalence ``P(Y)`` with stable ``P(score | Y)``, or
whether ``P(score | Y=NORMAL)`` itself shifts across splits.

Usage:
    python scripts/prior_shift_audit.py
    python scripts/prior_shift_audit.py --verify-frozen
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.calibration import (  # noqa: E402
    brier,
    calibration_curve_fit,
    ece_adaptive,
    log_loss,
    threshold_at_sensitivity,
)
from src.evaluation.label_shift import (  # noqa: E402
    bbse_prior,
    class_conditional_shift,
    em_prior,
    prior_correct,
)

RESULTS = Path("notebooks/results_v4")
CANONICAL_MANIFEST = Path("artifacts/data/manifest.csv")
REPORTS = Path("reports")
CONFIGS = ["resnet18", "stretch_nhe", "augment_manh", "stretch_manh"]
LABEL = {
    "resnet18": "letterbox+nhẹ",
    "stretch_nhe": "stretch+nhẹ",
    "augment_manh": "letterbox+mạnh",
    "stretch_manh": "stretch+mạnh",
}
TARGET_SENSITIVITY = 0.97


def to_group(
    group_ids: Sequence[str] | pd.Series,
    labels: Sequence[int] | pd.Series,
    probs: Sequence[float] | pd.Series,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collapse image scores to one mean score per filename-derived group.

    Args:
        group_ids: Group key per image.
        labels: Binary label per image.
        probs: Probability per image.

    Returns:
        Tuple of ``(labels, probabilities)`` ordered by group id.
    """
    frame = pd.DataFrame({"g": group_ids, "y": labels, "p": probs})
    rolled = frame.groupby("g").agg(y=("y", "first"), p=("p", "mean")).sort_index()
    return rolled["y"].to_numpy(), rolled["p"].to_numpy()


def operating_metrics(
    labels: np.ndarray, probs: np.ndarray, threshold: float
) -> Dict[str, float]:
    """Compute operating-point and calibration metrics at ``threshold``.

    Args:
        labels: Binary labels.
        probs: Probabilities.
        threshold: Decision threshold.

    Returns:
        Mapping of metric name to value.
    """
    preds = (probs >= threshold).astype(int)
    negative, positive = labels == 0, labels == 1
    return {
        "threshold": float(threshold),
        "specificity": float((preds[negative] == 0).mean()),
        "sensitivity": float((preds[positive] == 1).mean()),
        "brier": brier(labels, probs),
        "log_loss": log_loss(labels, probs),
        "ece_adaptive": ece_adaptive(labels, probs),
        **calibration_curve_fit(labels, probs),
    }


def load_manifest_splits(results_dir: Path = RESULTS) -> pd.DataFrame:
    """Load manifest with normalized ``split_original`` and ``class_id`` columns.

    Args:
        results_dir: Directory checked for ``manifest_fold0.csv`` first.

    Returns:
        Normalized manifest DataFrame.
    """
    path = (
        results_dir / "manifest_fold0.csv"
        if (results_dir / "manifest_fold0.csv").is_file()
        else CANONICAL_MANIFEST
    )
    frame = pd.read_csv(path)
    if "original_split" in frame.columns and "split_original" not in frame.columns:
        frame = frame.rename(
            columns={"original_split": "split_original", "label": "class_id"}
        )
    return frame


def load(name: str, results_dir: Path = RESULTS) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Read out-of-fold and ensemble benchmark predictions for one config.

    Args:
        name: Experiment name.
        results_dir: Directory containing frozen v4 predictions.

    Returns:
        Tuple of ``(oof_frame, benchmark_frame)``.
    """
    oof = pd.concat(
        [
            pd.read_csv(
                results_dir / f"validation_predictions_{name}_fold{k}.csv",
                usecols=["group_id", "class_id", "p_pneumonia"],
            )
            for k in range(5)
        ],
        ignore_index=True,
    )
    bench = pd.read_csv(results_dir / f"predictions_known_benchmark_{name}_groups.csv")
    return oof, bench


def print_frozen_summary(results_dir: Path = RESULTS) -> None:
    """Print prior-shift and label-shift assumption summary from saved CSVs.

    Args:
        results_dir: Directory containing ``results_prior_shift.csv`` and
            ``results_label_shift_assumptions.csv``.
    """
    assumptions = pd.read_csv(results_dir / "results_label_shift_assumptions.csv")
    priors = pd.read_csv(results_dir / "results_prior_shift.csv")
    print("GIẢ ĐỊNH LABEL SHIFT: p(score|class) có ổn định không?")
    print(
        f"{'cấu hình':<16} {'KS NORMAL':>10} {'KS PNEU':>9} "
        f"{'W1 NORMAL':>11} {'W1 PNEU':>9}"
    )
    print("-" * 60)
    for _, row in assumptions.iterrows():
        exp = str(row["experiment"])
        print(
            f"{LABEL.get(exp, exp):<16} {row['ks_normal']:>10.3f} "
            f"{row['ks_pneumonia']:>9.3f} {row['wasserstein_logit_normal']:>11.2f} "
            f"{row['wasserstein_logit_pneumonia']:>9.2f}"
        )
    print(f"\nSố dòng results_prior_shift.csv: {len(priors)}")


def main(argv: Sequence[str] | None = None) -> None:
    """Run prior-shift audit or summarize frozen results.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--verify-frozen", action="store_true")
    args = parser.parse_args(argv)

    if args.verify_frozen:
        print_frozen_summary(args.results_dir)
        return

    manifest = load_manifest_splits(args.results_dir)
    development = manifest[manifest["split_original"].isin(["train", "val"])]
    benchmark = manifest[manifest["split_original"] == "test"]

    prevalence = {}
    for level, dev, ben in (
        ("image", development["class_id"], benchmark["class_id"]),
        (
            "filename_group",
            development.groupby("group_id")["class_id"].first(),
            benchmark.groupby("group_id")["class_id"].first(),
        ),
    ):
        prevalence[level] = {
            "source_prior": float((dev == 1).mean()),
            "source_n": int(len(dev)),
            "target_prior": float((ben == 1).mean()),
            "target_n": int(len(ben)),
        }

    prior_rows, assumption_rows = [], []
    source_prior = prevalence["filename_group"]["source_prior"]
    true_target = prevalence["filename_group"]["target_prior"]

    for name in CONFIGS:
        oof, bench = load(name, args.results_dir)
        y_oof, p_oof = to_group(oof["group_id"], oof["class_id"], oof["p_pneumonia"])
        y_ben = bench["label"].to_numpy()
        p_ben = bench["p_pneumonia"].to_numpy()
        locked = threshold_at_sensitivity(y_oof, p_oof, TARGET_SENSITIVITY)

        assumption_rows.append(
            {
                "experiment": name,
                **class_conditional_shift(y_oof, p_oof, y_ben, p_ben),
            }
        )

        estimates = {
            "none": source_prior,
            "oracle_true_target": true_target,
            "em": float(em_prior(p_ben, source_prior)["em_target_prior"]),
            "bbse": float(bbse_prior(y_oof, p_oof, p_ben, locked)["bbse_target_prior"]),
        }
        for method, estimate in estimates.items():
            if not np.isfinite(estimate):
                continue
            corrected = (
                p_ben
                if method == "none"
                else prior_correct(p_ben, source_prior, estimate)
            )
            block = operating_metrics(y_ben, corrected, locked)
            prior_rows.append(
                {
                    "experiment": name,
                    "correction": method,
                    "estimated_target_prior": float(estimate),
                    "true_target_prior": true_target,
                    "prior_error": float(estimate - true_target),
                    "oracle_only": method == "oracle_true_target",
                    **block,
                }
            )

    pd.DataFrame(prior_rows).to_csv(
        args.results_dir / "results_prior_shift.csv", index=False
    )
    pd.DataFrame(assumption_rows).to_csv(
        args.results_dir / "results_label_shift_assumptions.csv", index=False
    )
    REPORTS.mkdir(exist_ok=True)
    print_frozen_summary(args.results_dir)
    print("\n→ results_prior_shift.csv")
    print("→ results_label_shift_assumptions.csv")


if __name__ == "__main__":
    main()
