"""Acquisition and image-quality descriptors computed from raw radiographs.

Every feature here is deliberately blind to pathology. They describe how an
image was captured, cropped, exposed and stored, not what is inside the lungs.
That is the point: if these alone separate development normals from benchmark
normals, the split differs in ways that have nothing to do with disease.

Features are read from the decoded original: before resize, before
normalisation, without augmentation, through one fixed grayscale conversion.
Anything computed after the pipeline's resize would measure the pipeline.

Two features are computed on a fixed-size copy rather than natively, and are
named to say so. Frequency content and blockiness scale with pixel count, so
measuring them natively would re-encode resolution, which is already its own
feature and would otherwise be counted twice.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Union

import numpy as np
from PIL import Image
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

#: Side length for features that must not inherit the native resolution.
NORMALISED_SIDE = 256
#: Otsu is computed on this many bins; radiographs are 8-bit.
HISTOGRAM_BINS = 256
#: Annex K luminance quantization table used by the IJG JPEG quality formula.
STANDARD_LUMINANCE = np.array(
    [
        16,
        11,
        10,
        16,
        24,
        40,
        51,
        61,
        12,
        12,
        14,
        19,
        26,
        58,
        60,
        55,
        14,
        13,
        16,
        24,
        40,
        57,
        69,
        56,
        14,
        17,
        22,
        29,
        51,
        87,
        80,
        62,
        18,
        22,
        37,
        56,
        68,
        109,
        103,
        77,
        24,
        35,
        55,
        64,
        81,
        104,
        113,
        92,
        49,
        64,
        78,
        87,
        103,
        121,
        120,
        101,
        72,
        92,
        95,
        98,
        112,
        100,
        103,
        99,
    ],
    dtype=float,
)


def estimated_jpeg_quality(table: Sequence[float] | np.ndarray) -> float:
    """Recover the IJG quality setting a 64-entry luminance table came from.

    Args:
        table: Flattened 64-entry JPEG luminance quantization table.

    Returns:
        Estimated quality in ``[1.0, 100.0]``, or ``NaN`` if ``table`` does not
        contain 64 entries.
    """
    arr = np.asarray(table, dtype=float)
    if arr.size != 64:
        return float("nan")
    scale = float(np.median(arr / STANDARD_LUMINANCE)) * 100.0
    if scale <= 0.0:
        return 100.0
    quality = (200.0 - scale) / 2.0 if scale <= 100.0 else 5000.0 / scale
    return float(np.clip(quality, 1.0, 100.0))


def qtable_digest(tables: Mapping[int, Sequence[int]]) -> str:
    """Compute a stable 12-hex-character SHA-256 digest of JPEG qtables.

    Args:
        tables: Mapping from JPEG table index to its 64 integer coefficients.

    Returns:
        First 12 hexadecimal characters of the canonical JSON SHA-256 digest.
    """
    serialised = {str(k): list(v) for k, v in tables.items()}
    payload = json.dumps(serialised, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def audit_jpeg_header(path: Union[str, Path]) -> Dict[str, Any]:
    """Read JPEG quantization settings and container metadata for one image.

    Args:
        path: Path to an image file on disk.

    Returns:
        Mapping describing container dimensions, quantization table hash,
        estimated IJG JPEG quality and file size.
    """
    location = Path(path)
    with Image.open(location) as handle:
        raw_tables = getattr(handle, "quantization", None) or {}
        luminance = raw_tables.get(0)
        file_size = location.stat().st_size
        megapixels = handle.width * handle.height / 1e6
        return {
            "filename": location.name,
            "format": handle.format,
            "mode": handle.mode,
            "width": int(handle.width),
            "height": int(handle.height),
            "progressive": bool(
                handle.info.get("progressive") or handle.info.get("progression")
            ),
            "n_qtables": int(len(raw_tables)),
            "qtable_hash": qtable_digest(raw_tables),
            "estimated_quality": (
                estimated_jpeg_quality(luminance)
                if luminance is not None
                else float("nan")
            ),
            "file_size": int(file_size),
            "megapixels": float(megapixels),
        }


def _otsu_threshold(gray: np.ndarray) -> float:
    """Intensity that best separates an image into two classes.

    Args:
        gray: Grayscale image as uint8.

    Returns:
        Threshold in [0, 255].
    """
    counts = np.bincount(gray.ravel(), minlength=HISTOGRAM_BINS).astype(float)
    weights = counts / counts.sum()
    levels = np.arange(HISTOGRAM_BINS)
    omega = np.cumsum(weights)
    mu = np.cumsum(weights * levels)
    total = mu[-1]
    denominator = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (total * omega - mu) ** 2 / denominator
    between[~np.isfinite(between)] = 0.0
    return float(np.argmax(between))


def _geometry(gray: np.ndarray) -> Dict[str, float]:
    """Crop, framing and how much of the canvas the body occupies.

    Args:
        gray: Grayscale image as uint8.

    Returns:
        Mapping of geometry feature names to values.
    """
    height, width = gray.shape
    threshold = _otsu_threshold(gray)
    foreground = gray > threshold

    rows = np.flatnonzero(foreground.any(axis=1))
    cols = np.flatnonzero(foreground.any(axis=0))
    if len(rows) and len(cols):
        top, bottom = int(rows[0]), int(rows[-1])
        left, right = int(cols[0]), int(cols[-1])
    else:
        top, bottom, left, right = 0, height - 1, 0, width - 1

    box_height, box_width = bottom - top + 1, right - left + 1
    quarter_h, quarter_w = max(height // 4, 1), max(width // 4, 1)
    centre = gray[quarter_h : height - quarter_h, quarter_w : width - quarter_w]
    border = np.concatenate(
        [
            gray[:quarter_h].ravel(),
            gray[-quarter_h:].ravel(),
            gray[:, :quarter_w].ravel(),
            gray[:, -quarter_w:].ravel(),
        ]
    )
    corner = max(min(height, width) // 10, 4)
    corners = np.array(
        [
            gray[:corner, :corner].mean(),
            gray[:corner, -corner:].mean(),
            gray[-corner:, :corner].mean(),
            gray[-corner:, -corner:].mean(),
        ]
    )

    return {
        "width": float(width),
        "height": float(height),
        "log_area": float(np.log(width * height)),
        "aspect": float(width / height),
        "fg_box_width_frac": float(box_width / width),
        "fg_box_height_frac": float(box_height / height),
        "fg_occupancy": float(foreground.mean()),
        "fg_box_occupancy": float((box_width * box_height) / (width * height)),
        "margin_top_frac": float(top / height),
        "margin_bottom_frac": float((height - 1 - bottom) / height),
        "margin_left_frac": float(left / width),
        "margin_right_frac": float((width - 1 - right) / width),
        "background_frac": float((~foreground).mean()),
        "centre_border_contrast": float(centre.mean() - border.mean()),
        "corner_uniformity": float(corners.std()),
        "corner_mean": float(corners.mean()),
    }


def _photometry(gray: np.ndarray) -> Dict[str, float]:
    """Exposure, contrast and the shape of the intensity histogram.

    Args:
        gray: Grayscale image as uint8.

    Returns:
        Mapping of photometric feature names to values.
    """
    values = gray.ravel().astype(np.float64)
    mean, std = float(values.mean()), float(values.std())
    percentiles = np.percentile(values, [1, 5, 25, 50, 75, 95, 99])
    counts = np.bincount(gray.ravel(), minlength=HISTOGRAM_BINS).astype(float)
    probabilities = counts[counts > 0] / counts.sum()
    centred = values - mean
    scale = std if std > 1e-9 else 1.0

    return {
        "intensity_mean": mean,
        "intensity_std": std,
        **{
            f"intensity_p{int(q)}": float(v)
            for q, v in zip([1, 5, 25, 50, 75, 95, 99], percentiles)
        },
        "dynamic_range": float(percentiles[6] - percentiles[0]),
        "iqr": float(percentiles[4] - percentiles[2]),
        "histogram_entropy": float(-(probabilities * np.log2(probabilities)).sum()),
        "skewness": float(np.mean((centred / scale) ** 3)),
        "kurtosis": float(np.mean((centred / scale) ** 4) - 3.0),
        "near_black_frac": float((gray <= 10).mean()),
        "near_white_frac": float((gray >= 245).mean()),
    }


def _quality(gray: np.ndarray, file_size: int) -> Dict[str, float]:
    """Sharpness, noise and compression traces.

    Args:
        gray: Grayscale image as uint8.
        file_size: Size of the source file in bytes.

    Returns:
        Mapping of quality feature names to values.
    """
    image = gray.astype(np.float64)
    laplacian = ndimage.laplace(image)
    gx = ndimage.sobel(image, axis=1)
    gy = ndimage.sobel(image, axis=0)
    gradient = np.hypot(gx, gy)

    # Immerkaer noise estimate: a kernel that annihilates smooth content, so
    # what survives is dominated by pixel noise rather than anatomy.
    kernel = np.array([[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]])
    residual = ndimage.convolve(image, kernel, mode="reflect")
    noise = (
        np.abs(residual).mean()
        * np.sqrt(np.pi / 2.0)
        / (6.0 * max(np.prod(gray.shape) ** 0.0, 1.0))
    )

    small = np.asarray(
        Image.fromarray(gray).resize(
            (NORMALISED_SIDE, NORMALISED_SIDE), Image.Resampling.BILINEAR
        ),
        dtype=np.float64,
    )
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(small - small.mean())))
    grid = np.arange(NORMALISED_SIDE) - NORMALISED_SIDE / 2
    radius = np.hypot(*np.meshgrid(grid, grid, indexing="ij"))
    high = radius > NORMALISED_SIDE / 8.0
    total_energy = spectrum.sum()

    # JPEG stores 8x8 blocks; a compressed image has larger steps across block
    # boundaries than inside them. The ratio is near 1 when uncompressed.
    def step(left_start: int, right_start: int) -> float:
        left, right = small[:, left_start::8], small[:, right_start::8]
        width = min(left.shape[1], right.shape[1])
        return float(np.abs(left[:, :width] - right[:, :width]).mean())

    blockiness = step(7, 8) / max(step(3, 4), 1e-9)

    pixels = float(gray.size)
    return {
        "laplacian_variance": float(laplacian.var()),
        "tenengrad": float((gradient**2).mean()),
        "edge_density": float((gradient > gradient.mean() + gradient.std()).mean()),
        "noise_estimate": float(noise),
        "unique_gray_levels": float(len(np.unique(gray))),
        "file_size_bytes": float(file_size),
        "file_size_per_pixel": float(file_size / pixels),
        "hf_energy_frac_norm256": float(spectrum[high].sum() / max(total_energy, 1e-9)),
        "blockiness_norm256": float(blockiness),
    }


def extract(path: Union[str, Path]) -> Dict[str, Any]:
    """Compute every nuisance descriptor for one radiograph.

    Args:
        path: Path to the image file.

    Returns:
        Mapping of feature name to value, including the source path.
    """
    location = Path(path)
    with Image.open(location) as handle:
        gray = np.asarray(handle.convert("L"), dtype=np.uint8)
    return {
        "path": str(location),
        **_geometry(gray),
        **_photometry(gray),
        **_quality(gray, location.stat().st_size),
    }


def extract_bytes(data: bytes) -> Dict[str, Any]:
    """Compute every nuisance descriptor for one in-memory image.

    Same features as :func:`extract`, for uploads that are never written to
    disk, plus the IJG quality estimated from the JPEG luminance table
    (``NaN`` for formats without one).

    Args:
        data: Raw bytes of an encoded image.

    Returns:
        Mapping of feature name to value, plus ``format`` and
        ``estimated_jpeg_quality``.
    """
    with Image.open(io.BytesIO(data)) as handle:
        image_format = handle.format
        luminance = (getattr(handle, "quantization", None) or {}).get(0)
        gray = np.asarray(handle.convert("L"), dtype=np.uint8)
    return {
        "format": image_format,
        "estimated_jpeg_quality": (
            estimated_jpeg_quality(luminance) if luminance is not None else np.nan
        ),
        **_geometry(gray),
        **_photometry(gray),
        **_quality(gray, len(data)),
    }


def propensity_overlap(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray | None = None,
    splits: int = 5,
    band: tuple[float, float] = (0.1, 0.9),
    seed: int = 42,
) -> Dict[str, float]:
    """Measure common-support overlap along a nuisance propensity vector.

    Fits grouped out-of-fold L2 logistic regression on standardized nuisance
    features and measures how many observations fall inside the region where
    both binary groups are represented.

    Args:
        features: Nuisance feature matrix shaped ``(n_samples, n_features)``.
        labels: Binary class or domain indicator shaped ``(n_samples,)``.
        groups: Optional group identifiers preventing cross-fold leakage.
        splits: Number of grouped cross-validation folds.
        band: Interior propensity probability band ``(low, high)`` defining
            non-deterministic common support.
        seed: Random seed for grouped fold splitting.

    Returns:
        Mapping containing ``common_range_fraction`` (samples inside the shared
        min-max log-odds interval), ``band_overlap_fraction`` (samples with
        propensity inside ``band``), and ``median_logit_gap``.
    """
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=int)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("features and labels must have compatible shapes")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("labels must contain both binary classes 0 and 1")

    group_keys = np.arange(len(y)) if groups is None else np.asarray(groups)
    logits = np.zeros(len(y), dtype=float)
    splitter = StratifiedGroupKFold(n_splits=splits, shuffle=True, random_state=seed)
    for train_idx, val_idx in splitter.split(x, y, group_keys):
        estimator = make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)
        )
        estimator.fit(x[train_idx], y[train_idx])
        logits[val_idx] = estimator.decision_function(x[val_idx])

    neg_logits = logits[y == 0]
    pos_logits = logits[y == 1]
    lower = float(max(neg_logits.min(), pos_logits.min()))
    upper = float(min(neg_logits.max(), pos_logits.max()))
    if lower <= upper:
        common_range = float(((logits >= lower) & (logits <= upper)).mean())
    else:
        common_range = 0.0

    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    in_band = float(((probs >= band[0]) & (probs <= band[1])).mean())
    median_gap = float(abs(np.median(pos_logits) - np.median(neg_logits)))
    return {
        "common_range_fraction": common_range,
        "band_overlap_fraction": in_band,
        "median_logit_gap": median_gap,
    }


#: Pre-registered families. Declared here so the audit cannot quietly regroup
#: features after seeing which ones separate the domains.
FAMILIES: Dict[str, list[str]] = {
    "geometry": [
        "width",
        "height",
        "log_area",
        "aspect",
        "fg_box_width_frac",
        "fg_box_height_frac",
        "fg_occupancy",
        "fg_box_occupancy",
        "margin_top_frac",
        "margin_bottom_frac",
        "margin_left_frac",
        "margin_right_frac",
        "background_frac",
        "centre_border_contrast",
        "corner_uniformity",
        "corner_mean",
    ],
    "photometry": [
        "intensity_mean",
        "intensity_std",
        "intensity_p1",
        "intensity_p5",
        "intensity_p25",
        "intensity_p50",
        "intensity_p75",
        "intensity_p95",
        "intensity_p99",
        "dynamic_range",
        "iqr",
        "histogram_entropy",
        "skewness",
        "kurtosis",
        "near_black_frac",
        "near_white_frac",
    ],
    "quality": [
        "laplacian_variance",
        "tenengrad",
        "edge_density",
        "noise_estimate",
        "unique_gray_levels",
        "file_size_bytes",
        "file_size_per_pixel",
        "hf_energy_frac_norm256",
        "blockiness_norm256",
    ],
}

ALL_FEATURES: list[str] = [name for names in FAMILIES.values() for name in names]
