"""Locked final evaluation of the frozen ensemble (APP-01).

The operating threshold is re-derived from pooled out-of-fold group scores and
must equal the threshold already published by RES-04 before any benchmark row
is scored. Benchmark labels are then used only to count outcomes at that fixed
threshold; nothing is selected, tuned or refitted on them.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.evaluation.research import validate_group_predictions
from src.evaluation.selection import LockedThreshold, exact_threshold_at_sensitivity

#: Tolerance when comparing a re-derived threshold to the published one.
THRESHOLD_ATOL = 1e-12


def load_groups(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate group predictions and keep only the scoring columns.

    Args:
        frame: Rows with ``group_id``, ``label`` and ``p_pneumonia``. An
            archived ``pred`` column is ignored here and checked separately.

    Returns:
        Frame indexed by sorted ``group_id`` with integer labels.

    Raises:
        ValueError: Invalid, duplicate or out-of-range rows.
    """
    groups = validate_group_predictions(frame)
    groups["label"] = groups["label"].astype(int)
    return groups


def derive_locked_threshold(
    oof: pd.DataFrame, published: float, oof_sha256: str, target: float = 0.97
) -> LockedThreshold:
    """Re-derive the OOF operating point and require it to match publication.

    Args:
        oof: Validated pooled out-of-fold group predictions.
        published: Threshold recorded in the frozen final configuration.
        oof_sha256: SHA-256 of the group OOF file the threshold came from.
            Unlike RES-01 locks, this hashes archived group scores, because
            the image-level member OOF is not available to re-hash.
        target: Minimum group sensitivity used by RES-01.

    Returns:
        Locked threshold used for prediction only.

    Raises:
        ValueError: The re-derived threshold differs from the published one.
    """
    threshold = exact_threshold_at_sensitivity(oof["label"], oof["p_pneumonia"], target)
    if not math.isclose(threshold, published, rel_tol=0, abs_tol=THRESHOLD_ATOL):
        raise ValueError(
            f"OOF threshold {threshold!r} differs from published {published!r}."
        )
    return LockedThreshold(threshold, target, len(oof), oof_sha256)


def confusion_counts(labels: np.ndarray, predicted: np.ndarray) -> dict[str, int]:
    """Count outcomes with PNEUMONIA (1) as the positive class.

    Args:
        labels: Binary labels.
        predicted: Binary decisions aligned with labels.

    Returns:
        ``tn``, ``fp``, ``fn`` and ``tp``.
    """
    y = np.asarray(labels).astype(bool)
    p = np.asarray(predicted).astype(bool)
    return {
        "tn": int((~y & ~p).sum()),
        "fp": int((~y & p).sum()),
        "fn": int((y & ~p).sum()),
        "tp": int((y & p).sum()),
    }


def operating_metrics(
    labels: np.ndarray, scores: np.ndarray, lock: LockedThreshold
) -> dict[str, Any]:
    """Summarize discrimination, calibration and decisions at the lock.

    Args:
        labels: Binary group labels containing both classes.
        scores: Group probabilities.
        lock: Fixed operating point.

    Returns:
        Counts, rates, ROC-AUC, PR-AUC, Brier score and log loss.
    """
    y = np.asarray(labels).astype(int)
    p = np.asarray(scores, dtype=float)
    counts = confusion_counts(y, lock.predict(p))
    tn, fp, fn, tp = (counts[k] for k in ("tn", "fp", "fn", "tp"))
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        "n_groups": int(len(y)),
        "n_normal": int((y == 0).sum()),
        "n_pneumonia": int((y == 1).sum()),
        "prevalence": float(y.mean()),
        **counts,
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "ppv": tp / (tp + fp) if tp + fp else float("nan"),
        "npv": tn / (tn + fn) if tn + fn else float("nan"),
        "accuracy": (tp + tn) / len(y),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(
            -np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
        ),
    }


def stratified_bootstrap(
    labels: np.ndarray,
    scores: np.ndarray,
    lock: LockedThreshold,
    reps: int = 10000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Percentile 95% intervals by resampling groups within each class.

    Class sizes are held fixed, so intervals describe case-sampling variation
    at the given prevalence. The threshold never moves; training and threshold
    selection variability are not represented.

    Args:
        labels: Binary group labels.
        scores: Group probabilities.
        lock: Fixed operating point.
        reps: Bootstrap replicates.
        seed: RNG seed.

    Returns:
        For sensitivity, specificity and ROC-AUC: ``low`` and ``high``.

    Raises:
        ValueError: Fewer than one replicate or a class is absent.
    """
    y = np.asarray(labels).astype(int)
    p = np.asarray(scores, dtype=float)
    if reps < 1 or not ((y == 0).any() and (y == 1).any()):
        raise ValueError("Need at least one replicate and both classes.")
    normal, pneumonia = p[y == 0], p[y == 1]
    rng = np.random.default_rng(seed)
    neg = normal[rng.integers(0, len(normal), (reps, len(normal)))]
    pos = pneumonia[rng.integers(0, len(pneumonia), (reps, len(pneumonia)))]
    specificity = (neg < lock.threshold).mean(axis=1)
    sensitivity = (pos >= lock.threshold).mean(axis=1)
    # Mann-Whitney form of ROC-AUC, counting ties as one half.
    order = np.sort(neg, axis=1)
    below = np.stack([np.searchsorted(row, q, "left") for row, q in zip(order, pos)])
    upto = np.stack([np.searchsorted(row, q, "right") for row, q in zip(order, pos)])
    auc = ((below + upto) / 2).mean(axis=1) / len(normal)
    return {
        name: {
            "low": float(np.percentile(values, 2.5)),
            "high": float(np.percentile(values, 97.5)),
        }
        for name, values in (
            ("sensitivity", sensitivity),
            ("specificity", specificity),
            ("roc_auc", auc),
        )
    }


def group_decisions(groups: pd.DataFrame, lock: LockedThreshold) -> pd.DataFrame:
    """Tabulate each group's decision and confusion cell at the lock.

    Args:
        groups: Validated group predictions indexed by ``group_id``.
        lock: Fixed operating point.

    Returns:
        ``group_id``, ``label``, ``p_pneumonia``, ``prediction`` and ``cell``.
    """
    predicted = lock.predict(groups["p_pneumonia"].to_numpy())
    labels = groups["label"].to_numpy()
    cells = np.select(
        [
            (labels == 0) & (predicted == 0),
            (labels == 0) & (predicted == 1),
            (labels == 1) & (predicted == 0),
        ],
        ["TN", "FP", "FN"],
        "TP",
    )
    return pd.DataFrame(
        {
            "group_id": groups.index,
            "label": labels,
            "p_pneumonia": groups["p_pneumonia"].to_numpy(),
            "prediction": predicted,
            "cell": cells,
        }
    )
