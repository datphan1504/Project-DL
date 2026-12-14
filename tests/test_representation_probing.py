"""Unit tests for representation probing, direction residualisation, and CSVs."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision import models

from src.data.compression import resize_for_cache

ROOT = Path(__file__).resolve().parents[1]
RESULTS_V4 = ROOT / "notebooks" / "results_v4"


def test_resize_for_cache_supports_stretch_and_letterbox() -> None:
    """Cache resizer produces uint8 square arrays under both geometry modes."""
    source = Image.fromarray(np.full((40, 80), 200, dtype=np.uint8), mode="L")
    stretched = resize_for_cache(source, 32, "stretch")
    letterboxed = resize_for_cache(source, 32, "letterbox")

    assert stretched.shape == (32, 32)
    assert stretched.dtype == np.uint8
    assert letterboxed.shape == (32, 32)
    assert letterboxed.dtype == np.uint8
    with pytest.raises(ValueError):
        resize_for_cache(source, 32, "unknown")


def test_embed_releases_forward_hooks_and_returns_expected_depths() -> None:
    """Intermediate layer extractor captures all 5 depths and leaves zero hooks."""
    module = runpy.run_path(str(ROOT / "scripts" / "representation_audit.py"))
    embed_fn = module["embed"]

    torch.manual_seed(0)
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)
    model.eval()
    cache = np.random.default_rng(0).integers(0, 255, size=(3, 64, 64), dtype=np.uint8)

    embeddings = embed_fn(model, cache, batch=2)
    assert set(embeddings) == {"layer1", "layer2", "layer3", "layer4", "penultimate"}
    assert embeddings["layer1"].shape == (3, 64)
    assert embeddings["penultimate"].shape == (3, 512)
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        assert len(getattr(model, layer_name)._forward_hooks) == 0


def test_residualise_removes_disease_direction_component() -> None:
    """Projecting out a vector yields features strictly orthogonal to it."""
    module = runpy.run_path(str(ROOT / "scripts" / "error_probe_checks.py"))
    residualise_fn = module["residualise"]

    rng = np.random.default_rng(3)
    x = rng.normal(size=(25, 16))
    direction = rng.normal(size=(16,))
    stripped = residualise_fn(x, direction)
    assert np.allclose(stripped @ direction, 0.0, atol=1e-10)


def test_frozen_representation_probe_csvs_match_acceptance_criteria() -> None:
    """Committed probing CSVs document AUC 0.94-0.98 from layer1 and null checks."""
    probes = pd.read_csv(RESULTS_V4 / "results_representation_probes.csv")
    alignment = pd.read_csv(RESULTS_V4 / "results_direction_alignment.csv")
    null_table = pd.read_csv(RESULTS_V4 / "results_direction_alignment_null.csv")
    error_checks = pd.read_csv(RESULTS_V4 / "results_error_probe_checks.csv")

    normal_probes = probes[probes["probe"] == "domain_in_NORMAL"]
    assert normal_probes["score"].min() >= 0.935
    assert normal_probes["score"].max() <= 0.985

    layer1_b0 = float(
        normal_probes[
            (normal_probes["experiment"] == "resnet18")
            & (normal_probes["layer"] == "layer1")
        ]["score"].iloc[0]
    )
    assert layer1_b0 == pytest.approx(0.941, abs=0.005)
    assert set(alignment["experiment"]) == {"resnet18", "stretch_manh"}
    assert set(null_table["experiment"]) == {"resnet18", "stretch_manh"}
    assert (error_checks["auc_residualised"] > 0.93).all()
