"""Unit tests for acquisition nuisance features and JPEG header auditing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.evaluation.nuisance_features import (
    ALL_FEATURES,
    FAMILIES,
    audit_jpeg_header,
    estimated_jpeg_quality,
    extract,
    propensity_overlap,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_V4 = ROOT / "notebooks" / "results_v4"


def _write_synthetic_jpeg(path: Path, quality: int, seed: int) -> None:
    """Create a deterministic synthetic grayscale JPEG radiograph fixture."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((96, 128), dtype=np.uint8)
    interior = rng.integers(80, 210, size=(64, 96), dtype=np.uint8)
    canvas[16:80, 16:112] = interior
    Image.fromarray(canvas, mode="L").save(
        path,
        format="JPEG",
        quality=quality,
        optimize=False,
        progressive=False,
    )


def test_extract_returns_all_registered_nuisance_features(tmp_path: Path) -> None:
    """Every pre-registered geometry, photometry and quality descriptor exists."""
    image_path = tmp_path / "sample.jpeg"
    _write_synthetic_jpeg(image_path, quality=85, seed=1)

    features = extract(image_path)
    assert features["path"] == str(image_path)
    assert len(ALL_FEATURES) == 41
    assert set(FAMILIES) == {"geometry", "photometry", "quality"}
    for name in ALL_FEATURES:
        assert name in features
        assert np.isfinite(float(features[name]))
    assert features["width"] == 128.0
    assert features["height"] == 96.0
    assert features["aspect"] == pytest.approx(128.0 / 96.0)


def test_jpeg_header_audit_recovers_encoder_quality_settings(tmp_path: Path) -> None:
    """Quantization tables distinguish Q95 from Q75 encodings directly."""
    high_path = tmp_path / "high_q95.jpeg"
    low_path = tmp_path / "low_q75.jpeg"
    _write_synthetic_jpeg(high_path, quality=95, seed=2)
    _write_synthetic_jpeg(low_path, quality=75, seed=2)

    high_meta = audit_jpeg_header(high_path)
    low_meta = audit_jpeg_header(low_path)

    assert high_meta["qtable_hash"] != low_meta["qtable_hash"]
    assert high_meta["estimated_quality"] == pytest.approx(95.0, abs=1.5)
    assert low_meta["estimated_quality"] == pytest.approx(75.0, abs=1.5)
    assert np.isnan(estimated_jpeg_quality([1.0, 2.0, 3.0]))


def test_propensity_overlap_detects_disjoint_vs_overlapping_features() -> None:
    """Positivity overlap approaches 0 under clean separation and >0.5 under noise."""
    rng = np.random.default_rng(11)
    labels = np.repeat([0, 1], 100)
    groups = np.arange(200)

    separated = np.column_stack(
        [labels * 20.0 + rng.normal(0.0, 0.2, 200), rng.normal(0.0, 1.0, 200)]
    )
    disjoint = propensity_overlap(separated, labels, groups)
    assert disjoint["band_overlap_fraction"] < 0.05
    assert disjoint["common_range_fraction"] == pytest.approx(0.0, abs=0.02)

    mixed = rng.normal(0.0, 1.0, size=(200, 3))
    overlapping = propensity_overlap(mixed, labels, groups)
    assert overlapping["band_overlap_fraction"] > 0.5


def test_frozen_jpeg_audit_confirms_96_6_percent_development_separation() -> None:
    """Frozen JPEG header audit reproduces the 96.6% class-exclusive qtable finding."""
    audit_csv = RESULTS_V4 / "jpeg_encoding_audit.csv"
    matching_csv = RESULTS_V4 / "results_nuisance_matching.csv"
    assert audit_csv.is_file()
    assert matching_csv.is_file()

    frame = pd.read_csv(audit_csv)
    assert len(frame) == 5856

    train_normal_q = frame[(frame["split"] == "train") & (frame["class"] == "NORMAL")][
        "estimated_quality"
    ].median()
    train_pneu_q = frame[(frame["split"] == "train") & (frame["class"] == "PNEUMONIA")][
        "estimated_quality"
    ].median()
    test_q = frame[frame["split"] == "test"]["estimated_quality"].median()

    assert train_normal_q == pytest.approx(95.5, abs=0.1)
    assert train_pneu_q == pytest.approx(75.0, abs=0.1)
    assert test_q == pytest.approx(75.0, abs=0.1)

    development = frame[frame["split"].isin(["train", "val"])]
    shared = set(development[development["class"] == "NORMAL"]["qtable_hash"]) & set(
        development[development["class"] == "PNEUMONIA"]["qtable_hash"]
    )
    exclusive_fraction = 1.0 - float(development["qtable_hash"].isin(shared).mean())
    assert exclusive_fraction == pytest.approx(0.966, abs=0.001)

    matching = pd.read_csv(matching_csv).set_index("feature")
    assert int(matching.loc["propensity_logit", "n_pairs"]) == 0
    assert not bool(matching.loc["file_size_per_pixel", "feasible"])
