"""Phase 2A.1 — screen which acquisition features shift inside NORMAL.

The score shift is concentrated in the negative class: benchmark normals score
very differently from development normals, while pneumonia cases barely move.
This script tests whether that asymmetry is visible directly in pathology-blind
acquisition descriptors.

Usage:
    python scripts/nuisance_domain_screen.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.nuisance_features import ALL_FEATURES, FAMILIES  # noqa: E402

RESULTS = Path("notebooks/results_v4")
CONFIGS = ["resnet18", "stretch_nhe", "augment_manh", "stretch_manh"]
LABEL = {
    "resnet18": "letterbox+nhẹ",
    "stretch_nhe": "stretch+nhẹ",
    "augment_manh": "letterbox+mạnh",
    "stretch_manh": "stretch+mạnh",
}
BOOTSTRAP_REPS = 2000
SEED = 42
#: Pre-registered screening gate: |SMD| >= 0.5 or AUC >= 0.70 with Holm p < 0.05.
GATE_SMD, GATE_AUC = 0.5, 0.70


def holm(pvalues: Sequence[float] | np.ndarray) -> np.ndarray:
    """Compute Holm-Bonferroni adjusted p-values with input order preserved.

    Args:
        pvalues: Raw p-values.

    Returns:
        Adjusted p-values in the input order.
    """
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    m = len(values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * values[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def benjamini_hochberg(pvalues: Sequence[float] | np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg adjusted p-values with input order preserved.

    Args:
        pvalues: Raw p-values.

    Returns:
        Adjusted p-values in the input order.
    """
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    m = len(values)
    adjusted = np.empty(m)
    running = 1.0
    for rank in range(m - 1, -1, -1):
        index = order[rank]
        running = min(running, m * values[index] / (rank + 1))
        adjusted[index] = running
    return adjusted


def smd(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Compute the standardized mean difference between two samples.

    Args:
        a: First sample.
        b: Second sample.

    Returns:
        Difference in means divided by the pooled standard deviation.
    """
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    pooled = np.sqrt((np.var(arr_a, ddof=1) + np.var(arr_b, ddof=1)) / 2.0)
    return float((np.mean(arr_a) - np.mean(arr_b)) / pooled) if pooled > 1e-12 else 0.0


def contrast(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    reps: int = BOOTSTRAP_REPS,
    seed: int = SEED,
) -> Dict[str, float | int]:
    """Compute SMD, KS, ROC-AUC and standardized Wasserstein distance.

    Args:
        a: Values from the first group.
        b: Values from the second group.
        reps: Bootstrap replicates for the SMD confidence interval.
        seed: Random seed.

    Returns:
        Mapping of statistic name to value.
    """
    arr_a, arr_b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    statistic, pvalue = ks_2samp(arr_a, arr_b)
    labels = np.concatenate([np.zeros(len(arr_a)), np.ones(len(arr_b))])
    values = np.concatenate([arr_a, arr_b])
    auc = float(roc_auc_score(labels, values))

    rng = np.random.default_rng(seed)
    draws = [
        smd(rng.choice(arr_a, len(arr_a), True), rng.choice(arr_b, len(arr_b), True))
        for _ in range(reps)
    ]
    low, high = np.percentile(draws, [2.5, 97.5])

    spread = float(np.std(values, ddof=1))
    return {
        "smd": smd(arr_b, arr_a),
        "smd_ci_low": float(min(-low, -high)),
        "smd_ci_high": float(max(-low, -high)),
        "ks": float(statistic),
        "ks_p": float(pvalue),
        "auc": float(max(auc, 1.0 - auc)),
        "wasserstein_standardised": (
            float(wasserstein_distance(arr_a, arr_b) / spread)
            if spread > 1e-12
            else 0.0
        ),
        "n_a": int(len(arr_a)),
        "n_b": int(len(arr_b)),
    }


def group_level(features: pd.DataFrame) -> pd.DataFrame:
    """Reduce image features to one median row per filename-derived group.

    Args:
        features: Image-level feature table.

    Returns:
        Group-level table with the median of each feature.
    """
    keys = ["group_id", "class_id", "split_original"]
    return features.groupby(keys, as_index=False)[ALL_FEATURES].median()


def main() -> None:
    """Screen domain contrasts across all 41 pre-registered nuisance features."""
    features = pd.read_csv(RESULTS / "nuisance_feature_manifest.csv")
    grouped = group_level(features)
    grouped["domain"] = np.where(
        grouped["split_original"] == "test", "benchmark", "development"
    )

    development = grouped[grouped["domain"] == "development"]
    benchmark = grouped[grouped["domain"] == "benchmark"]
    dev_normal = development[development["class_id"] == 0]
    ben_normal = benchmark[benchmark["class_id"] == 0]
    dev_pneu = development[development["class_id"] == 1]
    ben_pneu = benchmark[benchmark["class_id"] == 1]

    print(
        f"group: development {len(development):,} "
        f"({len(dev_normal):,} NORMAL) | benchmark {len(benchmark):,} "
        f"({len(ben_normal):,} NORMAL)\n"
    )

    rows = []
    for feature in ALL_FEATURES:
        family = next(k for k, v in FAMILIES.items() if feature in v)
        primary = contrast(dev_normal[feature], ben_normal[feature])
        control = contrast(dev_pneu[feature], ben_pneu[feature])
        class_dev = contrast(
            development[development["class_id"] == 0][feature],
            development[development["class_id"] == 1][feature],
        )
        class_ben = contrast(
            benchmark[benchmark["class_id"] == 0][feature],
            benchmark[benchmark["class_id"] == 1][feature],
        )
        rows.append(
            {
                "feature": feature,
                "family": family,
                **{f"normal_domain_{k}": v for k, v in primary.items()},
                **{f"pneumonia_domain_{k}": v for k, v in control.items()},
                "class_auc_development": class_dev["auc"],
                "class_auc_benchmark": class_ben["auc"],
                "differential_smd": abs(float(primary["smd"]))
                - abs(float(control["smd"])),
                "differential_auc": float(primary["auc"]) - float(control["auc"]),
            }
        )

    frame = pd.DataFrame(rows)
    frame["normal_domain_ks_p_holm"] = holm(frame["normal_domain_ks_p"])
    frame["normal_domain_ks_p_bh"] = benjamini_hochberg(frame["normal_domain_ks_p"])
    frame["pneumonia_domain_ks_p_bh"] = benjamini_hochberg(
        frame["pneumonia_domain_ks_p"]
    )
    frame["passes_gate"] = (
        (frame["normal_domain_smd"].abs() >= GATE_SMD)
        | (frame["normal_domain_auc"] >= GATE_AUC)
    ) & (frame["normal_domain_ks_p_holm"] < 0.05)

    frame = frame.sort_values("normal_domain_auc", ascending=False)
    frame.to_csv(RESULTS / "results_normal_domain_shift.csv", index=False)

    passed = frame[frame["passes_gate"]]
    print(
        f"{len(passed)}/{len(frame)} feature qua cổng "
        f"(|SMD| >= {GATE_SMD} hoặc AUC >= {GATE_AUC}, kèm Holm p < 0.05)"
    )

    error_rows = []
    lookup = grouped.set_index("group_id")
    for name in CONFIGS:
        predictions = pd.read_csv(
            RESULTS / f"predictions_known_benchmark_{name}_groups.csv"
        )
        predictions = predictions[predictions["label"] == 0].copy()
        joined = predictions.join(lookup[ALL_FEATURES], on="group_id")
        clipped = np.clip(joined["p_pneumonia"], 1e-6, 1.0 - 1e-6)
        logit = np.log(clipped / (1.0 - clipped))
        false_positive = joined["pred"].to_numpy() == 1

        for feature in ALL_FEATURES:
            values = joined[feature].to_numpy()
            rho, p_rho = spearmanr(values, logit)
            fp_values, tn_values = values[false_positive], values[~false_positive]
            if len(fp_values) >= 5 and len(tn_values) >= 5:
                pairwise = fp_values[:, None] - tn_values[None, :]
                delta = float((pairwise > 0).mean() - (pairwise < 0).mean())
            else:
                delta = float("nan")
            error_rows.append(
                {
                    "experiment": name,
                    "feature": feature,
                    "family": next(k for k, v in FAMILIES.items() if feature in v),
                    "spearman_rho": float(rho),
                    "spearman_p": float(p_rho),
                    "cliffs_delta_fp_vs_tn": delta,
                    "median_shift_fp_vs_tn": (
                        float(np.median(fp_values) - np.median(tn_values))
                        if len(fp_values) and len(tn_values)
                        else float("nan")
                    ),
                    "n_fp": int(false_positive.sum()),
                    "n_tn": int((~false_positive).sum()),
                }
            )

    errors = pd.DataFrame(error_rows)
    errors["spearman_p_bh"] = np.concatenate(
        [
            benjamini_hochberg(errors[errors["experiment"] == name]["spearman_p"])
            for name in CONFIGS
        ]
    )
    errors.to_csv(RESULTS / "results_nuisance_error_association.csv", index=False)
    print("→ results_normal_domain_shift.csv")
    print("→ results_nuisance_error_association.csv")


if __name__ == "__main__":
    main()
