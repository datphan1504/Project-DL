"""RES-01 selection, adapted from the reference project's v6 implementation.

PNEUMONIA (1) is positive; a score equal to the threshold is positive.
Metrics consume group predictions. Use ``aggregate_group_predictions`` first.
HSAS follows the reference's lower ROC envelope and 512-point integration.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import roc_curve

from src.dataset import parse_group_id

SPECIFICITY_TIE = 0.005
HSAS_TIE = 0.002
NLL_TIE = 1e-9


def _scores(probs: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(probs, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Scores must be a finite one-dimensional array.")
    return values


def _arrays(
    labels: ArrayLike, probs: ArrayLike, *, require_both: bool = True
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    y, p = np.asarray(labels), _scores(probs)
    if y.ndim != 1 or y.size == 0 or y.shape != p.shape:
        raise ValueError("Labels and scores must be nonempty aligned 1-D arrays.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary: NORMAL=0, PNEUMONIA=1.")
    if require_both and np.unique(y).size != 2:
        raise ValueError("Both classes are required for screening selection.")
    return y.astype(np.int64), p


def _target(value: float, *, hsas: bool = False) -> None:
    if not math.isfinite(value) or not 0 < value <= 1 or (hsas and value == 1):
        interval = "(0, 1)" if hsas else "(0, 1]"
        raise ValueError(f"Sensitivity target must be in {interval}.")


def aggregate_group_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Average image probabilities within each filename-derived group.

    Args:
        predictions: Image rows with group_id, label (or class_id) and
            p_pneumonia. A filename column can supply group IDs when absent;
            when present it is checked against supplied IDs. Optional fold
            metadata must be constant within each group.

    Returns:
        Sorted group_id, label, p_pneumonia, n_images and optional fold columns.
        Every group contributes one observation, regardless of image count.

    Raises:
        ValueError: Missing/invalid data, conflicting labels, folds or IDs.
    """
    frame = predictions.copy()
    if "label" not in frame and "class_id" in frame:
        frame["label"] = frame["class_id"]
    if "filename" in frame:
        if not frame["filename"].map(lambda s: isinstance(s, str)).all():
            raise ValueError("Filenames must be strings.")
        derived = frame["filename"].map(parse_group_id)
        if "group_id" in frame and not frame["group_id"].eq(derived).all():
            raise ValueError("group_id disagrees with filename-derived group.")
        frame["group_id"] = derived
    required = {"group_id", "label", "p_pneumonia"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    _arrays(frame["label"], frame["p_pneumonia"], require_both=False)
    if "class_id" in frame and not frame["label"].eq(frame["class_id"]).all():
        raise ValueError("label disagrees with class_id.")
    if not frame["p_pneumonia"].between(0, 1).all():
        raise ValueError("Probabilities must be in [0, 1].")
    valid_ids = frame["group_id"].map(lambda s: isinstance(s, str) and bool(s.strip()))
    if not valid_ids.all():
        raise ValueError("group_id must contain nonempty strings.")
    grouped = frame.groupby("group_id", sort=True)
    if grouped["label"].nunique().gt(1).any():
        raise ValueError("Conflicting labels within a group.")
    if "fold" in frame and (
        frame["fold"].isna().any() or grouped["fold"].nunique().gt(1).any()
    ):
        raise ValueError("Each group must belong to exactly one OOF fold.")
    result = grouped.agg(
        label=("label", "first"),
        p_pneumonia=("p_pneumonia", lambda p: math.fsum(p) / len(p)),
        n_images=("label", "size"),
    )
    if "fold" in frame:
        result["fold"] = grouped["fold"].first()
    return result.reset_index()


def exact_threshold_at_sensitivity(
    labels: ArrayLike, probs: ArrayLike, target: float = 0.97
) -> float:
    """Find the highest observed score satisfying the sensitivity constraint.

    Args:
        labels: Group labels, NORMAL=0 and PNEUMONIA=1; both are required.
        probs: Aligned group scores. Equality is classified positive.
        target: Minimum sensitivity in (0, 1].

    Returns:
        Highest feasible observed score, considering every distinct score.

    Raises:
        ValueError: Invalid labels, scores or target; no silent fallback.
    """
    _target(target)
    y, p = _arrays(labels, probs)
    positive = np.sort(p[y == 1])
    candidates = np.unique(p)
    true_positives = positive.size - np.searchsorted(positive, candidates)
    feasible = true_positives / positive.size >= target
    return float(candidates[feasible][-1])


def specificity_at_sensitivity(
    labels: ArrayLike, probs: ArrayLike, target: float = 0.97
) -> tuple[float, float]:
    """Return maximal specificity and its highest feasible threshold.

    Args:
        labels: Binary group labels containing both classes.
        probs: Aligned group scores.
        target: Minimum sensitivity in (0, 1].

    Returns:
        Pair (specificity, threshold), with a negative prediction iff p < t.

    Raises:
        ValueError: Invalid metric inputs.
    """
    y, p = _arrays(labels, probs)
    threshold = exact_threshold_at_sensitivity(y, p, target)
    return float((p[y == 0] < threshold).mean()), threshold


def high_sensitivity_average_specificity(
    labels: ArrayLike, probs: ArrayLike, min_sensitivity: float = 0.97
) -> float:
    """Compute HSAS: average specificity over sensitivity [target, 1].

    Follow reference v6: keep minimum FPR at each TPR, interpolate linearly,
    integrate on 512 equally spaced sensitivities and divide by 1 - target.
    This is an approximation of the report's integral, not McClish scaling.

    Args:
        labels: Binary group labels containing both classes.
        probs: Aligned finite group scores (only their ordering matters).
        min_sensitivity: Lower bound in (0, 1), normally 0.97.

    Returns:
        HSAS in [0, 1], higher is better.

    Raises:
        ValueError: Invalid inputs or a zero-width integration interval.
    """
    _target(min_sensitivity, hsas=True)
    y, p = _arrays(labels, probs)
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    order = np.lexsort((fpr, tpr))
    tpr, fpr = tpr[order], fpr[order]
    keep = np.r_[True, np.diff(tpr) > 0]
    tpr, fpr = tpr[keep], fpr[keep]
    grid = np.linspace(min_sensitivity, 1.0, 512)
    specificity = 1.0 - np.interp(grid, tpr, fpr)
    area = np.sum(np.diff(grid) * (specificity[:-1] + specificity[1:]) * 0.5)
    return float(area / (1.0 - min_sensitivity))


def better_checkpoint(
    candidate: Mapping[str, float],
    incumbent: Mapping[str, float] | None,
    specificity_tie: float = SPECIFICITY_TIE,
    hsas_tie: float = HSAS_TIE,
) -> tuple[bool, str]:
    """Compare successive epochs using the preregistered reference hierarchy.

    Args:
        candidate: Finite specificity, hsas and nll group validation metrics.
        incumbent: Held metrics, or None. Submit candidates chronologically;
            retaining the incumbent on a complete tie keeps the earlier epoch.
        specificity_tie: Inclusive specificity tie band (default 0.005).
        hsas_tie: Inclusive HSAS tie band (default 0.002).

    Returns:
        Replacement decision and reason: first, specificity, hsas, nll or
        earlier_epoch. NLL improvements must exceed 1e-9.

    Raises:
        ValueError: Missing/nonfinite metrics or invalid tie tolerances.
    """
    for tolerance in (specificity_tie, hsas_tie):
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Tie tolerances must be finite and nonnegative.")
    for metrics in (candidate, incumbent):
        if metrics is not None:
            if any(
                key not in metrics or not math.isfinite(metrics[key])
                for key in ("specificity", "hsas", "nll")
            ):
                raise ValueError("Finite specificity, hsas and nll are required.")
    if incumbent is None:
        return True, "first"
    for key, tolerance in (("specificity", specificity_tie), ("hsas", hsas_tie)):
        gap = candidate[key] - incumbent[key]
        if abs(gap) > tolerance and not math.isclose(
            abs(gap), tolerance, rel_tol=0, abs_tol=1e-12
        ):
            return bool(gap > 0), key
    if candidate["nll"] < incumbent["nll"] - NLL_TIE:
        return True, "nll"
    return False, "earlier_epoch"


@dataclass(frozen=True)
class LockedThreshold:
    """Immutable OOF operating point; benchmark prediction accepts no labels."""

    threshold: float
    target: float
    n_groups: int
    oof_sha256: str

    def __post_init__(self) -> None:
        _target(self.target)
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError("Locked threshold must be a probability in [0, 1].")
        if self.n_groups < 2:
            raise ValueError("A lock requires at least two groups.")

    def predict(self, probs: ArrayLike) -> NDArray[np.int64]:
        """Apply the locked threshold without selection or fitting.

        Args:
            probs: Group probabilities from any evaluation dataset.

        Returns:
            Binary predictions; equality to the threshold is positive.

        Raises:
            ValueError: Nonfinite, multidimensional or out-of-range inputs.
        """
        p = _scores(probs)
        if not ((0 <= p) & (p <= 1)).all():
            raise ValueError("Probabilities must be in [0, 1].")
        return (p >= self.threshold).astype(np.int64)

    @classmethod
    def load(cls, path: str | Path) -> LockedThreshold:
        """Load the saved operating point without reading labels or refitting.

        Args:
            path: JSON artifact produced by lock_threshold_from_oof.

        Returns:
            Frozen threshold and provenance.

        Raises:
            OSError: The artifact cannot be read.
            ValueError: Invalid JSON or invalid operating point.
        """
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def lock_threshold_from_oof(
    predictions: pd.DataFrame, path: str | Path, target: float = 0.97
) -> LockedThreshold:
    """Fit once on pooled image OOF, aggregate groups and save exclusively.

    Args:
        predictions: OOF-only rows accepted by aggregate_group_predictions,
            plus unique nonempty image_id and nonnegative integer fold.
            Each image must occur exactly once and each group in one fold.
            Optional split must be val/validation/oof; optional original_split
            must be train/val. Caller must supply genuinely held-out predictions;
            table metadata alone cannot prove how a model was trained.
        path: New JSON artifact path. An existing lock is never overwritten.
        target: Minimum group sensitivity, normally 0.97.

    Returns:
        Frozen operating point with a SHA-256 of canonical image OOF inputs.

    Raises:
        FileExistsError: A lock already exists at path.
        ValueError: Invalid OOF data or benchmark/test rows in metadata.
    """
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"Threshold already locked: {destination}")
    if not {"image_id", "fold"}.issubset(predictions.columns):
        raise ValueError("OOF requires image_id and fold columns.")
    ids = predictions["image_id"]
    if not ids.map(lambda s: isinstance(s, str) and bool(s.strip())).all():
        raise ValueError("OOF image_id must contain nonempty strings.")
    if not ids.is_unique:
        raise ValueError("Each image must have exactly one OOF prediction.")
    folds = predictions["fold"]
    if not pd.api.types.is_integer_dtype(folds) or folds.isna().any():
        raise ValueError("OOF fold must be a nonnegative integer.")
    if (folds < 0).any():
        raise ValueError("OOF fold must be a nonnegative integer.")
    for column, allowed in (
        ("split", {"val", "validation", "oof"}),
        ("original_split", {"train", "val"}),
        ("split_original", {"train", "val"}),
    ):
        if column in predictions and not predictions[column].isin(allowed).all():
            raise ValueError(f"OOF-only input required; invalid {column}.")
    groups = aggregate_group_predictions(predictions)
    threshold = exact_threshold_at_sensitivity(
        groups["label"], groups["p_pneumonia"], target
    )
    canonical = predictions.copy()
    if "label" not in canonical:
        canonical["label"] = canonical["class_id"]
    if "group_id" not in canonical:
        canonical["group_id"] = canonical["filename"].map(parse_group_id)
    columns = ["image_id", "group_id", "label", "p_pneumonia", "fold"]
    canonical["label"] = canonical["label"].astype(int)
    canonical["p_pneumonia"] = canonical["p_pneumonia"].map(lambda p: float(p).hex())
    payload = canonical.sort_values("image_id")[columns].to_json(orient="records")
    lock = LockedThreshold(
        threshold, target, len(groups), hashlib.sha256(payload.encode()).hexdigest()
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(asdict(lock), stream, indent=2, allow_nan=False)
        stream.write("\n")
    return lock


# Reference compatibility; output/reporting should use the explicit HSAS name.
normalized_partial_auc = high_sensitivity_average_specificity
