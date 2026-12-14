"""Post-hoc calibration fitted on source predictions only.

Every calibrator here is fitted on out-of-fold development predictions and
applied unchanged to the benchmark. None of them ever sees a benchmark label.

Temperature, intercept-only, Platt and beta calibration are strictly monotonic
in the score. If such a calibrator is applied after the folds are averaged and
the operating threshold is reselected on the same out-of-fold ranking under the
same sensitivity constraint, the resulting classifications cannot change:
``f(p) >= f(t)`` holds if and only if ``p >= t``. :func:`monotonic_invariance_check`
guards that mathematical invariant.
"""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.isotonic import IsotonicRegression

EPS = 1e-7
CalibratorFn = Callable[[np.ndarray], np.ndarray]
CalibratorFitter = Callable[[np.ndarray, np.ndarray], CalibratorFn]


def _logit(p: np.ndarray) -> np.ndarray:
    """Log-odds of a probability, clipped away from the asymptotes.

    Args:
        p: Probabilities in [0, 1].

    Returns:
        Log-odds, finite everywhere.
    """
    clipped = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function.

    Args:
        z: Real-valued scores.

    Returns:
        Probabilities in (0, 1).
    """
    arr = np.asarray(z, dtype=float)
    out = np.empty_like(arr)
    positive = arr >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-arr[positive]))
    exp_z = np.exp(arr[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def _nll(labels: np.ndarray, probs: np.ndarray) -> float:
    """Mean negative log-likelihood.

    Args:
        labels: Binary labels.
        probs: Predicted probabilities of the positive class.

    Returns:
        Mean NLL in nats.
    """
    clipped = np.clip(probs, EPS, 1.0 - EPS)
    return float(
        -np.mean(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped))
    )


def fit_identity(labels: np.ndarray, probs: np.ndarray) -> CalibratorFn:
    """Return the uncalibrated scores unchanged as the control condition.

    Args:
        labels: Unused; present so every fitter shares one signature.
        probs: Unused.

    Returns:
        The identity transform.
    """
    del labels, probs
    return lambda p: np.asarray(p, dtype=float)


def fit_temperature(labels: np.ndarray, probs: np.ndarray) -> CalibratorFn:
    """Fit a single temperature dividing the log-odds.

    Args:
        labels: Binary labels.
        probs: Uncalibrated probabilities.

    Returns:
        Calibrator mapping probabilities to probabilities.
    """
    y = np.asarray(labels, dtype=float)
    z = _logit(probs)
    result = minimize_scalar(
        lambda t: _nll(y, _sigmoid(z / t)),
        bounds=(0.02, 100.0),
        method="bounded",
    )
    temperature = float(result.x)
    return lambda p: _sigmoid(_logit(p) / temperature)


def fit_intercept(labels: np.ndarray, probs: np.ndarray) -> CalibratorFn:
    """Fit an additive shift on the log-odds, holding the slope at one.

    Args:
        labels: Binary labels.
        probs: Uncalibrated probabilities.

    Returns:
        Calibrator mapping probabilities to probabilities.
    """
    y = np.asarray(labels, dtype=float)
    z = _logit(probs)
    result = minimize_scalar(
        lambda b: _nll(y, _sigmoid(z + b)),
        bounds=(-25.0, 25.0),
        method="bounded",
    )
    bias = float(result.x)
    return lambda p: _sigmoid(_logit(p) + bias)


def fit_platt(labels: np.ndarray, probs: np.ndarray) -> CalibratorFn:
    """Fit slope and intercept on the log-odds (Platt scaling).

    Args:
        labels: Binary labels.
        probs: Uncalibrated probabilities.

    Returns:
        Calibrator mapping probabilities to probabilities.
    """
    y = np.asarray(labels, dtype=float)
    z = _logit(probs)
    result = minimize(
        lambda w: _nll(y, _sigmoid(w[0] * z + w[1])),
        x0=np.array([1.0, 0.0]),
        bounds=[(1e-4, None), (None, None)],
        method="L-BFGS-B",
    )
    slope, bias = float(result.x[0]), float(result.x[1])
    return lambda p: _sigmoid(slope * _logit(p) + bias)


def fit_beta(labels: np.ndarray, probs: np.ndarray) -> CalibratorFn:
    """Fit beta calibration allowing the two tails to move independently.

    Args:
        labels: Binary labels.
        probs: Uncalibrated probabilities.

    Returns:
        Calibrator mapping probabilities to probabilities.
    """
    y = np.asarray(labels, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), EPS, 1.0 - EPS)
    features = np.column_stack([np.log(p), -np.log(1.0 - p)])

    def objective(w: np.ndarray) -> float:
        return _nll(y, _sigmoid(features @ w[:2] + w[2]))

    result = minimize(
        objective,
        x0=np.array([1.0, 1.0, 0.0]),
        bounds=[(1e-4, None), (1e-4, None), (None, None)],
        method="L-BFGS-B",
    )
    a, b, c = (float(v) for v in result.x)

    def calibrate(q: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(q, dtype=float), EPS, 1.0 - EPS)
        return _sigmoid(a * np.log(clipped) - b * np.log(1.0 - clipped) + c)

    return calibrate


def fit_isotonic(labels: np.ndarray, probs: np.ndarray) -> CalibratorFn:
    """Fit a non-parametric monotone map as a sensitivity analysis only.

    Args:
        labels: Binary labels.
        probs: Uncalibrated probabilities.

    Returns:
        Calibrator mapping probabilities to probabilities.
    """
    model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    model.fit(np.asarray(probs, dtype=float), np.asarray(labels, dtype=float))
    return lambda p: np.clip(model.predict(np.asarray(p, dtype=float)), EPS, 1.0 - EPS)


CALIBRATORS: Dict[str, CalibratorFitter] = {
    "raw": fit_identity,
    "temperature": fit_temperature,
    "intercept": fit_intercept,
    "platt": fit_platt,
    "beta": fit_beta,
    "isotonic": fit_isotonic,
}

#: Isotonic is reported but excluded from the primary parametric family.
PRIMARY_CALIBRATORS = ("raw", "temperature", "intercept", "platt", "beta")


def brier(labels: np.ndarray, probs: np.ndarray) -> float:
    """Compute mean squared error between probability and binary outcome.

    Args:
        labels: Binary labels.
        probs: Predicted probabilities.

    Returns:
        Brier score; lower is better.
    """
    return float(
        np.mean((np.asarray(probs, dtype=float) - np.asarray(labels, dtype=float)) ** 2)
    )


def log_loss(labels: np.ndarray, probs: np.ndarray) -> float:
    """Compute mean negative log-likelihood in nats.

    Args:
        labels: Binary labels.
        probs: Predicted probabilities.

    Returns:
        Log loss in nats; lower is better.
    """
    return _nll(np.asarray(labels, dtype=float), np.asarray(probs, dtype=float))


def ece_fixed(labels: np.ndarray, probs: np.ndarray, bins: int = 15) -> float:
    """Compute Expected Calibration Error over equal-width probability bins.

    Args:
        labels: Binary labels.
        probs: Predicted probabilities.
        bins: Number of equal-width bins across [0, 1].

    Returns:
        Weighted mean gap between confidence and empirical frequency.
    """
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probs, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if mask.sum():
            total += float(mask.mean() * abs(p[mask].mean() - y[mask].mean()))
    return float(total)


def ece_adaptive(labels: np.ndarray, probs: np.ndarray, bins: int = 15) -> float:
    """Compute Expected Calibration Error over equal-count quantile bins.

    Args:
        labels: Binary labels.
        probs: Predicted probabilities.
        bins: Number of quantile bins.

    Returns:
        Weighted mean gap between confidence and empirical frequency.
    """
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probs, dtype=float)
    if len(p) == 0:
        return 0.0
    order = np.argsort(p)
    total = 0.0
    for chunk in np.array_split(order, min(bins, len(order))):
        if len(chunk):
            total += float(
                (len(chunk) / len(p)) * abs(p[chunk].mean() - y[chunk].mean())
            )
    return float(total)


def reliability_curve(
    labels: np.ndarray,
    probs: np.ndarray,
    bins: int = 10,
    adaptive: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute reliability diagram bin statistics.

    Args:
        labels: Binary labels shaped ``(n,)``.
        probs: Predicted probabilities shaped ``(n,)``.
        bins: Number of bins.
        adaptive: When ``True``, use equal-count bins instead of equal-width.

    Returns:
        Mapping with ``mean_confidence``, ``empirical_frequency`` and ``counts``
        for non-empty bins.
    """
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probs, dtype=float)
    confidences, frequencies, counts = [], [], []
    if adaptive:
        order = np.argsort(p)
        for chunk in np.array_split(order, min(bins, max(len(order), 1))):
            if len(chunk):
                confidences.append(float(p[chunk].mean()))
                frequencies.append(float(y[chunk].mean()))
                counts.append(int(len(chunk)))
    else:
        edges = np.linspace(0.0, 1.0, bins + 1)
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
            if mask.sum():
                confidences.append(float(p[mask].mean()))
                frequencies.append(float(y[mask].mean()))
                counts.append(int(mask.sum()))
    return {
        "mean_confidence": np.asarray(confidences, dtype=float),
        "empirical_frequency": np.asarray(frequencies, dtype=float),
        "counts": np.asarray(counts, dtype=int),
    }


def calibration_curve_fit(labels: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Regress outcomes on log-odds to get calibration intercept and slope.

    Args:
        labels: Binary labels.
        probs: Predicted probabilities.

    Returns:
        Mapping with ``calibration_intercept`` and ``calibration_slope``.
    """
    z = _logit(probs)
    y = np.asarray(labels, dtype=float)
    result = minimize(
        lambda w: _nll(y, _sigmoid(w[0] * z + w[1])),
        x0=np.array([1.0, 0.0]),
        method="Nelder-Mead",
        options={"maxiter": 4000},
    )
    return {
        "calibration_slope": float(result.x[0]),
        "calibration_intercept": float(result.x[1]),
    }


def threshold_at_sensitivity(
    labels: np.ndarray, probs: np.ndarray, target: float = 0.97
) -> float:
    """Return the highest observed threshold meeting a minimum sensitivity.

    Args:
        labels: Binary labels.
        probs: Predicted probabilities.
        target: Minimum sensitivity to hold.

    Returns:
        The selected threshold, or ``0.0`` if the target is unreachable.
    """
    y = np.asarray(labels)
    p = np.asarray(probs, dtype=float)
    positive = p[y == 1]
    if not len(positive):
        return 0.5
    feasible = [c for c in np.unique(p) if (positive >= c).mean() >= target]
    return float(max(feasible)) if feasible else 0.0


def monotonic_invariance_check(
    labels: np.ndarray,
    probs: np.ndarray,
    calibrator: CalibratorFn,
    target: float = 0.97,
) -> bool:
    """Verify a monotonic calibrator leaves reselected decisions untouched.

    Args:
        labels: Binary labels used to reselect the threshold.
        probs: Uncalibrated probabilities.
        calibrator: Fitted probability-to-probability map.
        target: Sensitivity constraint used for both selections.

    Returns:
        ``True`` when both threshold choices induce identical predictions.
    """
    p = np.asarray(probs, dtype=float)
    raw_threshold = threshold_at_sensitivity(labels, p, target)
    calibrated = calibrator(p)
    cal_threshold = threshold_at_sensitivity(labels, calibrated, target)
    return bool(np.array_equal(p >= raw_threshold, calibrated >= cal_threshold))
