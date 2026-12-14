"""Calibration audit on frozen predictions without retraining any network.

Splits the specificity gap into discrimination lost under shift, operating-point
transfer failure, and probability miscalibration, comparing pre-ensemble vs
post-ensemble calibration and verifying monotonic threshold-reselection
invariance. Also audits the locked RES-04 final ensemble (ResNet18+DenseNet121)
when ``--verify-frozen`` is passed.

Usage:
    python scripts/calibration_audit.py
    python scripts/calibration_audit.py --verify-frozen
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.calibration import (  # noqa: E402
    CALIBRATORS,
    PRIMARY_CALIBRATORS,
    brier,
    calibration_curve_fit,
    ece_adaptive,
    ece_fixed,
    log_loss,
    monotonic_invariance_check,
    threshold_at_sensitivity,
)

RESULTS = Path("notebooks/results_v4")
FINAL_ENSEMBLE_DIR = Path("artifacts/research/res04/reference/predictions")
FIGURES = RESULTS / "figures"
CONFIGS = ["resnet18", "stretch_nhe", "augment_manh", "stretch_manh"]
LABEL = {
    "resnet18": "letterbox+nhẹ",
    "stretch_nhe": "stretch+nhẹ",
    "augment_manh": "letterbox+mạnh",
    "stretch_manh": "stretch+mạnh",
}
TARGET_SENSITIVITY = 0.97
BOOTSTRAP_REPS = 2000
SEED = 42


def to_group(
    group_ids: Sequence[str] | pd.Series,
    labels: Sequence[int] | pd.Series,
    probs: Sequence[float] | pd.Series,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collapse image scores to one mean score per filename-derived group.

    Args:
        group_ids: Group key per image.
        labels: Binary label per image.
        probs: Probability per image.

    Returns:
        Tuple of ``(group_ids, group_labels, group_probabilities)``.
    """
    frame = pd.DataFrame({"g": group_ids, "y": labels, "p": probs})
    rolled = frame.groupby("g").agg(y=("y", "first"), p=("p", "mean")).sort_index()
    return rolled.index.to_numpy(), rolled["y"].to_numpy(), rolled["p"].to_numpy()


def score_block(
    labels: np.ndarray, probs: np.ndarray, threshold: float
) -> Dict[str, float | int]:
    """Compute discrimination, calibration and operating-point metrics.

    Args:
        labels: Binary labels.
        probs: Predicted probabilities.
        threshold: Decision threshold.

    Returns:
        Mapping of metric name to value.
    """
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "auc": float(roc_auc_score(labels, probs)),
        "pr_auc": float(average_precision_score(labels, probs)),
        "brier": brier(labels, probs),
        "log_loss": log_loss(labels, probs),
        "ece_fixed": ece_fixed(labels, probs),
        "ece_adaptive": ece_adaptive(labels, probs),
        **calibration_curve_fit(labels, probs),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def load_predictions(
    results_dir: Path = RESULTS,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Read frozen out-of-fold and per-fold benchmark predictions.

    Args:
        results_dir: Directory containing frozen v4 predictions.

    Returns:
        Tuple of ``(oof_frame, benchmark_per_fold_frame)``.
    """
    oof = []
    for name in CONFIGS:
        for fold in range(5):
            path = results_dir / f"validation_predictions_{name}_fold{fold}.csv"
            frame = pd.read_csv(path, usecols=["group_id", "class_id", "p_pneumonia"])
            oof.append(frame.assign(experiment=name, fold=fold))
    benchmark = pd.read_csv(results_dir / "predictions_benchmark_per_fold.csv")
    return pd.concat(oof, ignore_index=True), benchmark


def cross_fitted_oof(frame: pd.DataFrame, method: str) -> pd.DataFrame:
    """Calibrate each fold using calibrators fitted on the other four folds.

    Args:
        frame: Out-of-fold predictions for one configuration.
        method: Key into ``CALIBRATORS``.

    Returns:
        Copy of ``frame`` with a ``p_cal`` column added.
    """
    out = frame.copy()
    out["p_cal"] = np.nan
    for fold in sorted(out["fold"].unique()):
        held_out = out["fold"] == fold
        fitted = CALIBRATORS[method](
            out.loc[~held_out, "class_id"].to_numpy(),
            out.loc[~held_out, "p_pneumonia"].to_numpy(),
        )
        out.loc[held_out, "p_cal"] = fitted(out.loc[held_out, "p_pneumonia"].to_numpy())
    return out


def benchmark_post_ensemble(
    oof: pd.DataFrame, bench: pd.DataFrame, method: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average fold probabilities first, then apply one pooled calibrator.

    Args:
        oof: Out-of-fold predictions for one configuration.
        bench: Per-fold benchmark predictions for one configuration.
        method: Key into ``CALIBRATORS``.

    Returns:
        Tuple of ``(group_ids, group_labels, group_probabilities)``.
    """
    fitted = CALIBRATORS[method](
        oof["class_id"].to_numpy(), oof["p_pneumonia"].to_numpy()
    )
    ensemble = bench.groupby(["group_id", "class_id"], as_index=False).agg(
        p=("p_pneumonia", "mean")
    )
    return to_group(
        ensemble["group_id"], ensemble["class_id"], fitted(ensemble["p"].to_numpy())
    )


def benchmark_pre_ensemble(
    oof: pd.DataFrame, bench: pd.DataFrame, method: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibrate each fold member individually, then average across folds.

    Args:
        oof: Out-of-fold predictions for one configuration.
        bench: Per-fold benchmark predictions for one configuration.
        method: Key into ``CALIBRATORS``.

    Returns:
        Tuple of ``(group_ids, group_labels, group_probabilities)``.
    """
    parts = []
    for fold in sorted(bench["fold"].unique()):
        source = oof[oof["fold"] == fold]
        fitted = CALIBRATORS[method](
            source["class_id"].to_numpy(), source["p_pneumonia"].to_numpy()
        )
        rows = bench[bench["fold"] == fold]
        parts.append(rows.assign(p_cal=fitted(rows["p_pneumonia"].to_numpy())))
    stacked = pd.concat(parts, ignore_index=True)
    averaged = stacked.groupby(["group_id", "class_id"], as_index=False).agg(
        p=("p_cal", "mean")
    )
    return to_group(
        averaged["group_id"], averaged["class_id"], averaged["p"].to_numpy()
    )


def paired_bootstrap(
    labels: np.ndarray,
    baseline: np.ndarray,
    variant: np.ndarray,
    threshold_a: float,
    threshold_b: float,
    reps: int = BOOTSTRAP_REPS,
    seed: int = SEED,
) -> Dict[str, Tuple[float, float]]:
    """Compute paired bootstrap 95% intervals for metric differences.

    Args:
        labels: Binary group labels.
        baseline: Baseline group probabilities.
        variant: Calibrated group probabilities.
        threshold_a: Threshold applied to baseline.
        threshold_b: Threshold applied to variant.
        reps: Bootstrap replicates.
        seed: Random seed.

    Returns:
        Mapping of metric name to ``(ci_low, ci_high)``.
    """
    rng = np.random.default_rng(seed)
    negative, positive = np.where(labels == 0)[0], np.where(labels == 1)[0]
    gathered: dict[str, list[float]] = {
        "specificity": [],
        "sensitivity": [],
        "brier": [],
        "log_loss": [],
    }
    for _ in range(reps):
        index = np.concatenate(
            [
                rng.choice(negative, len(negative), True),
                rng.choice(positive, len(positive), True),
            ]
        )
        y = labels[index]
        a, b = baseline[index], variant[index]
        gathered["specificity"].append(
            float((b[y == 0] < threshold_b).mean() - (a[y == 0] < threshold_a).mean())
        )
        gathered["sensitivity"].append(
            float((b[y == 1] >= threshold_b).mean() - (a[y == 1] >= threshold_a).mean())
        )
        gathered["brier"].append(brier(y, b) - brier(y, a))
        gathered["log_loss"].append(log_loss(y, b) - log_loss(y, a))
    return {
        k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
        for k, v in gathered.items()
    }


def oracle_specificity(
    labels: np.ndarray, probs: np.ndarray, target: float = TARGET_SENSITIVITY
) -> float:
    """Return diagnostic ceiling specificity at ``target`` sensitivity.

    Args:
        labels: Binary labels.
        probs: Predicted probabilities.
        target: Sensitivity constraint.

    Returns:
        Ceiling specificity (diagnostic only; never used for selection).
    """
    threshold = threshold_at_sensitivity(labels, probs, target)
    return float((probs[labels == 0] < threshold).mean())


def audit_final_ensemble_frozen(
    ensemble_dir: Path = FINAL_ENSEMBLE_DIR,
) -> pd.DataFrame:
    """Audit post-hoc calibration and operating stability on final R+D ensemble.

    Args:
        ensemble_dir: Directory holding frozen RES-04 OOF and benchmark CSVs.

    Returns:
        DataFrame summarizing raw vs post-hoc calibrators on the final ensemble.
    """
    oof_path = ensemble_dir / "predictions_oof_final_ensemble_groups.csv"
    bench_path = ensemble_dir / "predictions_benchmark_final_ensemble_groups.csv"
    if not (oof_path.is_file() and bench_path.is_file()):
        return pd.DataFrame()

    oof = pd.read_csv(oof_path)
    bench = pd.read_csv(bench_path)
    y_oof = oof["label"].to_numpy(dtype=int)
    p_oof = oof["p_pneumonia"].to_numpy(dtype=float)
    y_ben = bench["label"].to_numpy(dtype=int)
    p_ben = bench["p_pneumonia"].to_numpy(dtype=float)

    rows = []
    for method in PRIMARY_CALIBRATORS:
        calibrator = CALIBRATORS[method](y_oof, p_oof)
        invariant = monotonic_invariance_check(
            y_oof, p_oof, calibrator, TARGET_SENSITIVITY
        )
        cal_oof = calibrator(p_oof)
        cal_ben = calibrator(p_ben)
        locked = threshold_at_sensitivity(y_oof, cal_oof, TARGET_SENSITIVITY)
        rows.append(
            {
                "calibrator": method,
                "monotonic_invariant": invariant,
                **score_block(y_ben, cal_ben, locked),
            }
        )
    return pd.DataFrame(rows)


def verify_frozen(results_dir: Path = RESULTS) -> None:
    """Summarize committed calibration CSVs and audit final R+D ensemble.

    Args:
        results_dir: Directory containing frozen v4 calibration CSV outputs.
    """
    pre_post = pd.read_csv(results_dir / "results_pre_vs_post_ensemble_calibration.csv")
    print("PRE- vs POST-ENSEMBLE CALIBRATION (Baseline v4):")
    print(pre_post.head(10).to_string(index=False))

    final_summary = audit_final_ensemble_frozen()
    if not final_summary.empty:
        print("\nFINAL ENSEMBLE (ResNet18 + DenseNet121) POST-HOC CALIBRATION CHECK:")
        cols = [
            "calibrator",
            "monotonic_invariant",
            "threshold",
            "specificity",
            "sensitivity",
            "brier",
            "ece_adaptive",
        ]
        print(final_summary[cols].to_string(index=False))


def main(argv: Sequence[str] | None = None) -> None:
    """Run full calibration audit or verify frozen outputs.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--verify-frozen", action="store_true")
    args = parser.parse_args(argv)

    if args.verify_frozen:
        verify_frozen(args.results_dir)
        return

    oof_all, bench_all = load_predictions(args.results_dir)
    (args.results_dir / "figures").mkdir(parents=True, exist_ok=True)

    metric_rows, operating_rows, decomposition_rows, comparison_rows = [], [], [], []
    for name in CONFIGS:
        oof = oof_all[oof_all["experiment"] == name].reset_index(drop=True)
        bench = bench_all[bench_all["experiment"] == name].reset_index(drop=True)

        raw_oof = cross_fitted_oof(oof, "raw")
        _, y_oof, p_oof_raw = to_group(
            raw_oof["group_id"], raw_oof["class_id"], raw_oof["p_pneumonia"]
        )
        locked = threshold_at_sensitivity(y_oof, p_oof_raw, TARGET_SENSITIVITY)

        _, y_bench, p_bench_raw = benchmark_post_ensemble(oof, bench, "raw")
        raw_block = score_block(y_bench, p_bench_raw, locked)
        ceiling = oracle_specificity(y_bench, p_bench_raw)

        for method in CALIBRATORS:
            cal_oof = cross_fitted_oof(oof, method)
            _, _, p_oof_cal = to_group(
                cal_oof["group_id"], cal_oof["class_id"], cal_oof["p_cal"]
            )
            oof_thresh = threshold_at_sensitivity(y_oof, p_oof_cal, TARGET_SENSITIVITY)
            metric_rows.append(
                {
                    "experiment": name,
                    "calibrator": method,
                    "split": "oof_cross_fitted",
                    "position": "n/a",
                    **score_block(y_oof, p_oof_cal, oof_thresh),
                }
            )

            for position, builder in (
                ("post_ensemble", benchmark_post_ensemble),
                ("pre_ensemble", benchmark_pre_ensemble),
            ):
                _, y_b, p_b = builder(oof, bench, method)
                selected = threshold_at_sensitivity(
                    y_oof, p_oof_cal, TARGET_SENSITIVITY
                )
                metric_rows.append(
                    {
                        "experiment": name,
                        "calibrator": method,
                        "split": "known_benchmark",
                        "position": position,
                        **score_block(y_b, p_b, selected),
                    }
                )

                points = {
                    "A_raw_oof_threshold": locked,
                    "B_calibrated_oof_threshold": selected,
                    "C_calibrated_half": 0.5,
                }
                for point, threshold in points.items():
                    block = score_block(y_b, p_b, threshold)
                    operating_rows.append(
                        {
                            "experiment": name,
                            "calibrator": method,
                            "position": position,
                            "operating_point": point,
                            **block,
                        }
                    )
                    if point == "B_calibrated_oof_threshold":
                        gap = ceiling - float(raw_block["specificity"])
                        recovered = float(block["specificity"]) - float(
                            raw_block["specificity"]
                        )
                        ci = paired_bootstrap(
                            y_bench, p_bench_raw, p_b, locked, threshold
                        )
                        decomposition_rows.append(
                            {
                                "experiment": name,
                                "calibrator": method,
                                "position": position,
                                "oracle_specificity": ceiling,
                                "raw_locked_specificity": raw_block["specificity"],
                                "calibrated_specificity": block["specificity"],
                                "threshold_recovery": recovered,
                                "remaining_oracle_gap": ceiling
                                - float(block["specificity"]),
                                "recovery_ratio": (
                                    recovered / gap if abs(gap) > 1e-12 else np.nan
                                ),
                                "sensitivity": block["sensitivity"],
                                "spec_ci_low": ci["specificity"][0],
                                "spec_ci_high": ci["specificity"][1],
                                "sens_ci_low": ci["sensitivity"][0],
                                "sens_ci_high": ci["sensitivity"][1],
                                "brier_ci_low": ci["brier"][0],
                                "brier_ci_high": ci["brier"][1],
                            }
                        )

        for method in PRIMARY_CALIBRATORS:
            _, _, post = benchmark_post_ensemble(oof, bench, method)
            _, _, pre = benchmark_pre_ensemble(oof, bench, method)
            cal_oof = cross_fitted_oof(oof, method)
            _, _, p_oof_cal = to_group(
                cal_oof["group_id"], cal_oof["class_id"], cal_oof["p_cal"]
            )
            selected = threshold_at_sensitivity(y_oof, p_oof_cal, TARGET_SENSITIVITY)
            comparison_rows.append(
                {
                    "experiment": name,
                    "calibrator": method,
                    "post_specificity": float((post[y_bench == 0] < selected).mean()),
                    "pre_specificity": float((pre[y_bench == 0] < selected).mean()),
                    "post_auc": float(roc_auc_score(y_bench, post)),
                    "pre_auc": float(roc_auc_score(y_bench, pre)),
                    "post_brier": brier(y_bench, post),
                    "pre_brier": brier(y_bench, pre),
                    "rank_correlation": float(
                        pd.Series(post).corr(pd.Series(pre), method="spearman")
                    ),
                }
            )

    for rows, filename in (
        (metric_rows, "results_calibration_metrics.csv"),
        (operating_rows, "results_calibration_operating_points.csv"),
        (decomposition_rows, "results_calibration_gap_decomposition.csv"),
        (comparison_rows, "results_pre_vs_post_ensemble_calibration.csv"),
    ):
        pd.DataFrame(rows).to_csv(args.results_dir / filename, index=False)
        print(f"→ {filename}")


if __name__ == "__main__":
    main()
