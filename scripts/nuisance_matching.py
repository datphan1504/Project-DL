"""Phase 2A.1 tier 3 — propensity/caliper matching on nuisance descriptors.

Pairs development normals with benchmark normals using only the acquisition
descriptor and domain label (never consulting model scores or predictions),
then compares score-distance attenuation against size-matched random subsets.

Usage:
    python scripts/nuisance_matching.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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
CALIPER_SD = 0.2
RANDOM_CONTROLS = 5000
BALANCE_LIMIT = 0.1
SEED = 42
CLIP = 1e-6


def logit(p: Sequence[float] | np.ndarray) -> np.ndarray:
    """Compute clipped log-odds.

    Args:
        p: Probabilities in ``[0, 1]``.

    Returns:
        Finite log-odds array.
    """
    arr = np.clip(np.asarray(p, dtype=float), CLIP, 1.0 - CLIP)
    return np.log(arr / (1.0 - arr))


def smd(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Compute standardized mean difference ``(mean(b) - mean(a)) / s_pooled``.

    Args:
        a: First sample.
        b: Second sample.

    Returns:
        Standardized mean difference.
    """
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    pooled = np.sqrt((np.var(arr_a, ddof=1) + np.var(arr_b, ddof=1)) / 2.0)
    return float((np.mean(arr_b) - np.mean(arr_a)) / pooled) if pooled > 1e-12 else 0.0


def match(
    source_values: np.ndarray, target_values: np.ndarray, caliper: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Perform optimal one-to-one pairing within a maximum caliper.

    Args:
        source_values: Descriptor values for development normals.
        target_values: Descriptor values for benchmark normals.
        caliper: Largest acceptable absolute difference within a pair.

    Returns:
        Tuple ``(source_indices, target_indices)`` of matched pairs.
    """
    cost = np.abs(target_values[:, None] - source_values[None, :])
    rows, cols = linear_sum_assignment(cost)
    keep = cost[rows, cols] <= caliper
    return cols[keep], rows[keep]


def distances(source_scores: np.ndarray, target_scores: np.ndarray) -> Dict[str, float]:
    """Measure distributional gaps between two log-odds samples.

    Args:
        source_scores: Log-odds from development.
        target_scores: Log-odds from benchmark.

    Returns:
        Mapping of distance metric name to value.
    """
    return {
        "wasserstein": float(wasserstein_distance(source_scores, target_scores)),
        "ks": float(ks_2samp(source_scores, target_scores).statistic),
        "mean_gap": float(np.mean(target_scores) - np.mean(source_scores)),
        "median_gap": float(np.median(target_scores) - np.median(source_scores)),
    }


def random_controls(
    source_scores: np.ndarray,
    target_scores: np.ndarray,
    n_source: int,
    n_target: int,
    reps: int = RANDOM_CONTROLS,
    seed: int = SEED,
) -> Dict[str, np.ndarray]:
    """Sample random subsets of identical size to form a non-confounded null.

    Args:
        source_scores: All development log-odds.
        target_scores: All benchmark log-odds.
        n_source: Matched development sample size.
        n_target: Matched benchmark sample size.
        reps: Number of random subsets.
        seed: Random seed.

    Returns:
        Mapping of distance metric name to null array.
    """
    rng = np.random.default_rng(seed)
    gathered: dict[str, list[float]] = {
        "wasserstein": [],
        "ks": [],
        "mean_gap": [],
        "median_gap": [],
    }
    for _ in range(reps):
        sub_a = rng.choice(source_scores, n_source, replace=False)
        sub_b = rng.choice(target_scores, n_target, replace=False)
        for key, value in distances(sub_a, sub_b).items():
            gathered[key].append(value)
    return {k: np.asarray(v, dtype=float) for k, v in gathered.items()}


def main() -> None:
    """Run caliper matching on candidate nuisance descriptors and propensity."""
    features = pd.read_csv(RESULTS / "nuisance_feature_manifest.csv")
    grouped = features.groupby(
        ["group_id", "class_id", "split_original"], as_index=False
    )[ALL_FEATURES].median()
    normals = grouped[grouped["class_id"] == 0].copy()
    normals["is_benchmark"] = (normals["split_original"] == "test").astype(int)

    screen = pd.read_csv(RESULTS / "results_normal_domain_shift.csv")
    candidates = screen[screen["passes_gate"]]["feature"].tolist()
    for members in FAMILIES.values():
        block = screen[screen["feature"].isin(members)]
        if len(block) and block.iloc[0]["feature"] not in candidates:
            candidates.append(str(block.iloc[0]["feature"]))

    source = normals[normals["is_benchmark"] == 0].reset_index(drop=True)
    target = normals[normals["is_benchmark"] == 1].reset_index(drop=True)
    print(f"NORMAL: development {len(source)}, benchmark {len(target)}\n")

    scaler = StandardScaler().fit(normals[ALL_FEATURES])
    model = LogisticRegression(C=1.0, max_iter=5000)
    model.fit(scaler.transform(normals[ALL_FEATURES]), normals["is_benchmark"])
    normals["propensity_logit"] = model.decision_function(
        scaler.transform(normals[ALL_FEATURES])
    )
    source["propensity_logit"] = normals.loc[
        normals["is_benchmark"] == 0, "propensity_logit"
    ].to_numpy()
    target["propensity_logit"] = normals.loc[
        normals["is_benchmark"] == 1, "propensity_logit"
    ].to_numpy()

    scores = {}
    for name in CONFIGS:
        bench = pd.read_csv(RESULTS / f"predictions_known_benchmark_{name}_groups.csv")
        oof = pd.concat(
            [
                pd.read_csv(
                    RESULTS / f"validation_predictions_{name}_fold{k}.csv",
                    usecols=["group_id", "class_id", "p_pneumonia"],
                )
                for k in range(5)
            ],
            ignore_index=True,
        )
        oof_group = oof.groupby("group_id").agg(
            y=("class_id", "first"), p=("p_pneumonia", "mean")
        )
        scores[name] = {
            "source": oof_group.loc[source["group_id"], "p"].to_numpy(),
            "target": bench.set_index("group_id")
            .loc[target["group_id"], "p_pneumonia"]
            .to_numpy(),
        }

    rows = []
    for feature in candidates + ["propensity_logit"]:
        a = source[feature].to_numpy(dtype=float)
        b = target[feature].to_numpy(dtype=float)
        caliper = CALIPER_SD * float(np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0))
        source_index, target_index = match(a, b, caliper)
        n_pairs = len(source_index)
        balance = (
            smd(a[source_index], b[target_index]) if n_pairs >= 10 else float("nan")
        )
        feasible = bool(n_pairs >= 30 and abs(balance) < BALANCE_LIMIT)

        entry: dict[str, object] = {
            "feature": feature,
            "n_pairs": int(n_pairs),
            "smd_before": smd(a, b),
            "smd_after": balance,
            "balanced": bool(np.isfinite(balance) and abs(balance) < BALANCE_LIMIT),
            "feasible": feasible,
            "match_rate": float(n_pairs / min(len(a), len(b))),
        }

        for name in CONFIGS:
            src = logit(scores[name]["source"])
            tgt = logit(scores[name]["target"])
            before = distances(src, tgt)
            if feasible:
                after = distances(src[source_index], tgt[target_index])
                null = random_controls(src, tgt, n_pairs, n_pairs)
                for key in ("wasserstein", "ks"):
                    attenuation = 1.0 - after[key] / max(before[key], 1e-12)
                    null_attenuation = 1.0 - null[key] / max(before[key], 1e-12)
                    entry[f"{name}_{key}_before"] = before[key]
                    entry[f"{name}_{key}_after"] = after[key]
                    entry[f"{name}_{key}_attenuation"] = attenuation
                    entry[f"{name}_{key}_null_attenuation"] = float(
                        null_attenuation.mean()
                    )
                    entry[f"{name}_{key}_p"] = float((null[key] <= after[key]).mean())
            else:
                for key in ("wasserstein", "ks"):
                    entry[f"{name}_{key}_before"] = before[key]
                    entry[f"{name}_{key}_attenuation"] = float("nan")
                    entry[f"{name}_{key}_p"] = float("nan")
        rows.append(entry)

    frame = pd.DataFrame(rows)
    frame.to_csv(RESULTS / "results_nuisance_matching.csv", index=False)
    print("→ results_nuisance_matching.csv")


if __name__ == "__main__":
    main()
