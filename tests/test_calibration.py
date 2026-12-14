"""Tests for post-hoc probability calibration and invariance guarantees."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pytest

from src.evaluation.calibration import (
    CALIBRATORS,
    brier,
    calibration_curve_fit,
    ece_adaptive,
    ece_fixed,
    log_loss,
    monotonic_invariance_check,
    reliability_curve,
    threshold_at_sensitivity,
)


@pytest.fixture
def scores() -> Tuple[np.ndarray, np.ndarray]:
    """Generate miscalibrated but informative synthetic binary scores.

    Returns:
        Tuple of ``(labels, probabilities)``.
    """
    rng = np.random.default_rng(0)
    labels = rng.binomial(1, 0.4, 2000)
    latent = rng.normal(labels * 2.0 - 1.0, 1.0)
    # Divide by a temperature below 1 to make the scores over-confident.
    probs = 1.0 / (1.0 + np.exp(-latent / 0.5))
    return labels, probs


@pytest.mark.parametrize("name", sorted(CALIBRATORS))
def test_calibrators_return_valid_probabilities(
    name: str, scores: Tuple[np.ndarray, np.ndarray]
) -> None:
    """Every calibrator maps into the open unit interval without NaN/Inf."""
    labels, probs = scores
    out = CALIBRATORS[name](labels, probs)(probs)
    assert out.shape == probs.shape
    assert np.isfinite(out).all()
    assert (out > 0.0).all() and (out < 1.0).all()


@pytest.mark.parametrize("name", ["temperature", "intercept", "platt", "beta"])
def test_parametric_calibrators_preserve_ranking(
    name: str, scores: Tuple[np.ndarray, np.ndarray]
) -> None:
    """Parametric calibrators are strictly monotone and preserve score order."""
    labels, probs = scores
    out = CALIBRATORS[name](labels, probs)(probs)
    order_before = np.argsort(probs, kind="stable")
    order_after = np.argsort(out, kind="stable")
    assert np.array_equal(order_before, order_after)


@pytest.mark.parametrize("name", ["temperature", "intercept", "platt", "beta"])
def test_reselected_threshold_leaves_decisions_unchanged(
    name: str, scores: Tuple[np.ndarray, np.ndarray]
) -> None:
    """Monotone calibration plus threshold reselection leaves labels invariant."""
    labels, probs = scores
    calibrator = CALIBRATORS[name](labels, probs)
    assert monotonic_invariance_check(labels, probs, calibrator)


def test_calibration_improves_proper_scores(
    scores: Tuple[np.ndarray, np.ndarray],
) -> None:
    """In-sample fitting does not degrade proper scoring rules (Brier/log loss)."""
    labels, probs = scores
    for name in ("temperature", "platt", "beta"):
        out = CALIBRATORS[name](labels, probs)(probs)
        assert brier(labels, out) <= brier(labels, probs) + 1e-9
        assert log_loss(labels, out) <= log_loss(labels, probs) + 1e-9


def test_perfectly_calibrated_scores_have_near_zero_ece() -> None:
    """ECE approaches zero when predicted probabilities match true rates."""
    rng = np.random.default_rng(1)
    probs = rng.uniform(0.02, 0.98, 60000)
    labels = rng.binomial(1, probs)
    assert ece_fixed(labels, probs) < 0.02
    assert ece_adaptive(labels, probs) < 0.02


def test_reliability_curve_bin_counts_sum_to_sample_size(
    scores: Tuple[np.ndarray, np.ndarray],
) -> None:
    """Fixed and adaptive reliability curves partition every observation."""
    labels, probs = scores
    for adaptive in (False, True):
        curve = reliability_curve(labels, probs, bins=10, adaptive=adaptive)
        assert int(curve["counts"].sum()) == len(labels)
        assert len(curve["mean_confidence"]) == len(curve["empirical_frequency"])
        assert np.all(
            (curve["mean_confidence"] >= 0.0) & (curve["mean_confidence"] <= 1.0)
        )


def test_calibration_slope_is_one_when_already_calibrated() -> None:
    """A well-calibrated generator shows slope ~1 and intercept ~0."""
    rng = np.random.default_rng(2)
    probs = rng.uniform(0.02, 0.98, 40000)
    labels = rng.binomial(1, probs)
    fit = calibration_curve_fit(labels, probs)
    assert fit["calibration_slope"] == pytest.approx(1.0, abs=0.12)
    assert fit["calibration_intercept"] == pytest.approx(0.0, abs=0.12)


def test_threshold_meets_the_sensitivity_target(
    scores: Tuple[np.ndarray, np.ndarray],
) -> None:
    """Selected threshold delivers at least the requested sensitivity."""
    labels, probs = scores
    threshold = threshold_at_sensitivity(labels, probs, 0.97)
    assert float((probs[labels == 1] >= threshold).mean()) >= 0.97


def test_threshold_is_the_highest_one_that_qualifies(
    scores: Tuple[np.ndarray, np.ndarray],
) -> None:
    """Any strictly higher observed score breaks the sensitivity constraint."""
    labels, probs = scores
    threshold = threshold_at_sensitivity(labels, probs, 0.97)
    higher = [c for c in np.unique(probs) if c > threshold]
    if higher:
        assert float((probs[labels == 1] >= min(higher)).mean()) < 0.97


def test_unreachable_sensitivity_target_returns_floor() -> None:
    """Unreachable sensitivity target (>1) returns 0.0; no positives returns 0.5."""
    labels = np.array([0, 1, 1])
    probs = np.array([0.9, 0.1, 0.2])
    assert threshold_at_sensitivity(labels, probs, 1.01) == 0.0
    assert threshold_at_sensitivity(np.array([0, 0]), np.array([0.2, 0.8]), 0.97) == 0.5
