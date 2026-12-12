"""Paired group inference and diagnostic bounds for frozen ensembles."""

import numpy as np
from scipy.stats import binomtest, rankdata


def percentile_rank(scores: np.ndarray) -> np.ndarray:
    """Compute cohort-dependent ranks, unsuitable for a transferable threshold.

    Args:
        scores: Finite one-dimensional score vector.

    Returns:
        Average ranks divided by cohort size plus one.

    Raises:
        ValueError: If scores are empty, non-finite or not a vector.
    """
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty finite score vector")
    return rankdata(values) / (len(values) + 1.0)


def paired_specificity(
    labels: np.ndarray,
    baseline: np.ndarray,
    variant: np.ndarray,
    reps: int = 10000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compare binary predictions using the same sampled NORMAL groups.

    Args:
        labels: Aligned binary group labels.
        baseline: Baseline binary predictions at its frozen OOF threshold.
        variant: Variant binary predictions at its frozen OOF threshold.
        reps: Number of paired bootstrap replicates.
        seed: Bootstrap RNG seed.

    Returns:
        Discordances, two-sided exact McNemar p and percentile 95% CI for
        variant minus baseline specificity. McNemar is conditional on NORMAL.

    Raises:
        ValueError: If inputs are invalid or contain no NORMAL groups.
    """
    y, a, b = (np.asarray(v) for v in (labels, baseline, variant))
    if (
        y.ndim != 1
        or a.shape != y.shape
        or b.shape != y.shape
        or not all(np.isin(v, [0, 1]).all() for v in (y, a, b))
        or not (y == 0).any()
        or reps < 1
    ):
        raise ValueError("Expected aligned binary vectors and NORMAL groups")
    a, b = a[y == 0], b[y == 0]
    fixed = int(((a == 1) & (b == 0)).sum())
    broken = int(((a == 0) & (b == 1)).sum())
    rng = np.random.default_rng(seed)
    # Preserve shared resampling indices and the historical RNG sequence.
    draws = rng.integers(0, len(a), (reps, len(a)))
    delta = (b[draws] == 0).mean(1) - (a[draws] == 0).mean(1)
    low, high = np.percentile(delta, [2.5, 97.5])
    return {
        "n_normal_groups": len(a),
        "fp_baseline": int(a.sum()),
        "fp_variant": int(b.sum()),
        "fixed_by_variant": fixed,
        "broken_by_variant": broken,
        "net_fp_reduction": fixed - broken,
        "mcnemar_exact_p": (
            float(binomtest(fixed, fixed + broken, 0.5).pvalue)
            if fixed + broken
            else 1.0
        ),
        "spec_delta": float((b == 0).mean() - (a == 0).mean()),
        "spec_ci_low": float(low),
        "spec_ci_high": float(high),
    }


def oracle_frontier(labels: np.ndarray, scores: np.ndarray) -> list[dict]:
    """Enumerate the best FP count at each FN budget, diagnostic only.

    Args:
        labels: Binary benchmark labels, used ONLY for this oracle analysis.
        scores: Frozen ensemble probabilities, with larger meaning positive.

    Returns:
        Frontier for all FN budgets; thresholds must never replace OOF lock.

    Raises:
        ValueError: If vectors are invalid or either class is absent.
    """
    y, p = np.asarray(labels), np.asarray(scores, dtype=float)
    if (
        y.ndim != 1
        or p.shape != y.shape
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(p).all()
        or not all((y == cls).any() for cls in (0, 1))
    ):
        raise ValueError("Expected aligned finite scores and both binary classes")
    thresholds = np.r_[-np.inf, np.unique(p), np.inf]
    counts = [
        (float(t), int(((y == 0) & (p >= t)).sum()), int(((y == 1) & (p < t)).sum()))
        for t in thresholds
    ]
    rows = []
    positives, negatives = int(y.sum()), int((y == 0).sum())
    for budget in range(positives + 1):
        t, fp, fn = min(
            (row for row in counts if row[2] <= budget),
            key=lambda row: (row[1], row[2], row[0]),
        )
        rows.append(
            {
                "fn_budget": budget,
                "fp": fp,
                "fn": fn,
                "sensitivity": 1 - fn / positives,
                "specificity": 1 - fp / negatives,
                "oracle_threshold": t,
                "diagnostic_only": True,
            }
        )
    return rows
