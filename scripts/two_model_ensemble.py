"""Combine the two frozen models without training anything.

ResNet18 and DenseNet121 disagree on sixteen normal groups: twelve the second
gets right and the first does not, four the other way. That disagreement is
what an ensemble can exploit, and it costs no GPU time to find out.

Rank averaging is computed and reported but excluded from selection, and the
reason is knowable without looking at any benchmark result. A percentile rank
is defined relative to the sample it was computed in. Under label shift its
mapping changes even with identical class-conditional score distributions.
Development runs at 66.8% pneumonia and benchmark at 47.4%. An average of two
ranks is not itself uniformly distributed, so a fixed flagged fraction cannot
be assumed for the ensemble. Matching class balance alone is not sufficient
to guarantee transfer either.

Probability averaging carries its own risk, that the more confident model
dominates for reasons unrelated to being more correct, but a probability
threshold at least means the same thing in both samples.

The threshold is chosen on pooled out-of-fold predictions. The benchmark sees
one locked configuration.

    python3 scripts/two_model_ensemble.py
    python3 scripts/two_model_ensemble.py --audit  # archived evidence replay
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.ensemble import paired_specificity, percentile_rank  # noqa: E402
from src.evaluation.research import (  # noqa: E402
    pool_oof_runs,
    validate_group_predictions,
)

ROOT = Path(__file__).resolve().parents[1]
V4, V5 = ROOT / "notebooks/results_v4", ROOT / "notebooks/results_v5"
MEMBERS = {
    "resnet18_b1": (V4, "stretch_manh"),
    "densenet121": (V5, "densenet121_robust"),
}
TARGET_SENSITIVITY = 0.97
BOOTSTRAP = 10000
SEED = 42


def oof_groups(root: Path, name: str) -> pd.DataFrame:
    """Pooled out-of-fold predictions, one row per filename-derived group.

    Args:
        root: Directory holding the per-fold validation files.
        name: Experiment name used in the filenames.

    Returns:
        Frame indexed by group with label and probability.
    """
    pooled_path = root / f"predictions_oof_{name}_groups.csv"
    if pooled_path.exists():
        frame = pd.read_csv(pooled_path)
        if "fold" not in frame or set(frame["fold"]) != set(range(5)):
            raise ValueError("Expected complete five-fold group OOF")
        return validate_group_predictions(frame).rename(columns={"p_pneumonia": "p"})
    runs = []
    for fold in range(5):
        frame = pd.read_csv(root / f"validation_predictions_{name}_fold{fold}.csv")
        runs.append(
            {
                "fold": fold,
                "experiment": name,
                "val_groups": frame["group_id"],
                "val_labels": frame["class_id"],
                "val_probs": frame["p_pneumonia"],
            }
        )
    return (
        pool_oof_runs(runs, range(5))
        .set_index("group_id")
        .rename(columns={"p_pneumonia": "p"})
        .sort_index()
    )


def benchmark_groups(root: Path, name: str) -> pd.DataFrame:
    """Benchmark predictions for one model, indexed by group.

    Args:
        root: Directory holding the benchmark file.
        name: Experiment name used in the filename.

    Returns:
        Frame indexed by group with label and probability.
    """
    frame = pd.read_csv(root / f"predictions_known_benchmark_{name}_groups.csv")
    return validate_group_predictions(frame).rename(columns={"p_pneumonia": "p"})


def to_rank(values: np.ndarray) -> np.ndarray:
    """Within-model percentile rank, so two scales become comparable.

    Args:
        values: Probabilities from one model.

    Returns:
        Ranks scaled to (0, 1).
    """
    return percentile_rank(values)


def threshold_at_sensitivity(
    labels: np.ndarray, scores: np.ndarray, target: float = TARGET_SENSITIVITY
) -> float:
    """Highest threshold still meeting a minimum sensitivity.

    Args:
        labels: Binary labels.
        scores: Model scores.
        target: Minimum sensitivity to hold.

    Returns:
        The selected threshold.
    """
    positive = scores[labels == 1]
    feasible = [c for c in np.unique(scores) if (positive >= c).mean() >= target]
    return float(max(feasible)) if feasible else 0.0


def partial_auc(
    labels: np.ndarray, scores: np.ndarray, min_sensitivity: float = TARGET_SENSITIVITY
) -> float:
    """Area under the ROC restricted to the high-sensitivity region, normalised.

    Global AUC integrates over the whole curve and barely moves when a few
    dozen normals are reordered near the operating point. This looks only where
    the model is actually used.

    Args:
        labels: Binary labels.
        scores: Model scores.
        min_sensitivity: Lower bound of the region of interest.

    Returns:
        Partial AUC rescaled so 1.0 is perfect within the region.
    """
    fpr, tpr, _ = roc_curve(labels, scores)
    mask = tpr >= min_sensitivity
    if mask.sum() < 2:
        return float("nan")
    x, y = fpr[mask], tpr[mask]
    width = x.max() - x.min()
    if width < 1e-12:
        return float("nan")
    area = np.trapezoid(y - min_sensitivity, x)
    return float(area / (width * (1.0 - min_sensitivity)))


def score_block(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, float | int]:
    """Metrics reported for every candidate.

    Args:
        labels: Binary labels.
        scores: Model scores.
        threshold: Decision threshold.

    Returns:
        Mapping of metric name to value.
    """
    tn, fp, fn, tp = confusion_matrix(
        labels, (scores >= threshold).astype(int), labels=[0, 1]
    ).ravel()
    return {
        "auc": roc_auc_score(labels, scores),
        "partial_auc_sens97": partial_auc(labels, scores),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": float(threshold),
    }


def main() -> None:
    """Select using complete raw OOF, or explicitly replay archived evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", help="Replay saved RES-04 evidence"
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/research/res04"
    )
    args = parser.parse_args()
    if args.audit:
        from scripts.audit_res04 import audit

        audit(Path(__file__).resolve().parents[1], args.output)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    oof = {name: oof_groups(*spec) for name, spec in MEMBERS.items()}
    bench = {name: benchmark_groups(*spec) for name, spec in MEMBERS.items()}
    names = list(MEMBERS)

    index = oof[names[0]].index
    assert all(oof[n].index.equals(index) for n in names), "OOF group không khớp"
    bench_index = bench[names[0]].index
    assert all(bench[n].index.equals(bench_index) for n in names)
    assert all(bench[n]["label"].equals(bench[names[0]]["label"]) for n in names)
    y_oof = oof[names[0]]["label"].to_numpy()
    y_bench = bench[names[0]]["label"].to_numpy()
    assert all((oof[n]["label"].to_numpy() == y_oof).all() for n in names)

    print(f"OOF {len(y_oof):,} group | benchmark {len(y_bench):,} group\n")

    candidates = {}
    for name in names:
        candidates[name] = (oof[name]["p"].to_numpy(), bench[name]["p"].to_numpy())
    candidates["ens_probability"] = (
        np.mean([oof[n]["p"].to_numpy() for n in names], axis=0),
        np.mean([bench[n]["p"].to_numpy() for n in names], axis=0),
    )
    candidates["ens_rank"] = (
        np.mean([to_rank(oof[n]["p"].to_numpy()) for n in names], axis=0),
        np.mean([to_rank(bench[n]["p"].to_numpy()) for n in names], axis=0),
    )

    print("CHỌN TRÊN OOF — benchmark chưa được nhìn\n")
    print(
        f"{'ứng viên':<18} {'OOF AUC':>9} {'pAUC≥97':>9} "
        f"{'OOF đặc hiệu':>13} {'ngưỡng':>9}"
    )
    print("-" * 62)
    rows, oof_scores = [], {}
    for name, (scores_oof, _) in candidates.items():
        threshold = threshold_at_sensitivity(y_oof, scores_oof)
        block = score_block(y_oof, scores_oof, threshold)
        oof_scores[name] = block["specificity"]
        rows.append({"candidate": name, "split": "oof", **block})
        print(
            f"{name:<18} {block['auc']:>9.4f} {block['partial_auc_sens97']:>9.4f} "
            f"{block['specificity']:>13.4f} {threshold:>9.4f}"
        )

    # Rank averaging is reported for completeness and excluded from selection.
    # See the module docstring: a rank threshold cannot cross a prevalence
    # change, and this one crosses 66.8% to 47.4%.
    eligible = ["ens_probability"]
    excluded = {"ens_rank": "ngưỡng rank không chuyển được qua thay đổi tỉ lệ lớp"}
    for name, reason in excluded.items():
        print(f"\n   loại {name}: {reason}")
        print(
            f"   (OOF của nó là {oof_scores[name]:.4f}, cao hơn — nhưng lý do loại"
            f" là phương pháp, không phải hiệu năng)"
        )
    chosen = max(eligible, key=lambda n: oof_scores[n])
    locked_threshold = threshold_at_sensitivity(y_oof, candidates[chosen][0])
    print(f"\n=> khóa: {chosen}, ngưỡng {locked_threshold:.4f}")

    print("\n\nÁP LÊN KNOWN BENCHMARK\n")
    print(
        f"{'ứng viên':<18} {'AUC':>8} {'pAUC≥97':>9} {'độ nhạy':>9} "
        f"{'đặc hiệu':>10} {'FP':>4}"
    )
    print("-" * 64)
    for name, (scores_oof, scores_bench) in candidates.items():
        threshold = (
            locked_threshold
            if name == chosen
            else threshold_at_sensitivity(y_oof, scores_oof)
        )
        block = score_block(y_bench, scores_bench, threshold)
        rows.append({"candidate": name, "split": "known_benchmark", **block})
        mark = "  <- đã khóa" if name == chosen else ""
        print(
            f"{name:<18} {block['auc']:>8.4f} "
            f"{block['partial_auc_sens97']:>9.4f} {block['sensitivity']:>9.4f} "
            f"{block['specificity']:>10.4f} {block['fp']:>4}{mark}"
        )

    frame = pd.DataFrame(rows)
    frame["locked"] = frame["candidate"] == chosen
    frame.to_csv(args.output / "results_two_model_ensemble.csv", index=False)

    # Report both prespecified single-model comparisons, including a null result.
    paired_rows = []
    for reference in names:
        ref_threshold = threshold_at_sensitivity(y_oof, candidates[reference][0])
        result = paired_specificity(
            y_bench,
            candidates[reference][1] >= ref_threshold,
            candidates[chosen][1] >= locked_threshold,
            reps=BOOTSTRAP,
            seed=SEED,
        )
        paired_rows.append({"baseline": reference, "variant": chosen, **result})
        print(
            f"{reference}: McNemar exact p={result['mcnemar_exact_p']:.4f}; "
            f"delta specificity CI [{result['spec_ci_low']:+.4f}, "
            f"{result['spec_ci_high']:+.4f}]"
        )
    pd.DataFrame(paired_rows).to_csv(
        args.output / "results_ensemble_paired_tests.csv", index=False
    )

    final = frame[
        (frame["candidate"] == chosen) & (frame["split"] == "known_benchmark")
    ].iloc[0]
    print(f"\n{'=' * 58}")
    print(
        f"  độ đặc hiệu {final['specificity']:.4f}   "
        f"độ nhạy {final['sensitivity']:.4f}   FP {int(final['fp'])}"
    )
    passes = final["specificity"] >= 0.82 and final["sensitivity"] >= 0.97
    print(
        f"  mục tiêu tối thiểu 0.82 tại độ nhạy ≥0.97: "
        f"{'ĐẠT' if passes else 'CHƯA ĐẠT'}"
    )
    print("=" * 58)
    print("\n→ results_two_model_ensemble.csv")


if __name__ == "__main__":
    main()
