"""Unit tests for multi-architecture Grad-CAM, hook cleanup, and consensus."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from torchvision import models

from src.explainability import (
    GradCAM,
    border_activation_mass,
    compute_member_gradcam,
    resolve_target_layer,
    summarize_architecture_consensus,
)
from src.models import build_model


class TinyClassifier(nn.Module):
    """Small deterministic CNN used to test hook and shape behaviour."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(4, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return binary logits for a batch.

        Args:
            inputs: Image tensor shaped ``(B, 3, H, W)``.

        Returns:
            Logits shaped ``(B, 2)``.
        """
        features = self.features(inputs)
        return self.classifier(self.pool(features).flatten(1))


def test_grad_cam_returns_finite_normalized_maps_and_removes_hooks() -> None:
    """Grad-CAM preserves spatial shape in [0, 1] and cleans up all hooks."""
    torch.manual_seed(7)
    model = TinyClassifier()
    inputs = torch.randn(2, 3, 16, 20)

    with GradCAM(model, model.features) as explainer:
        assert len(model.features._forward_hooks) == 1
        maps, logits = explainer(inputs, target_class=1)
        assert explainer.activations is None
        assert explainer.gradients is None
        assert explainer._grad_handle is None

    assert len(model.features._forward_hooks) == 0
    assert maps.shape == (2, 16, 20)
    assert logits.shape == (2, 2)
    assert torch.isfinite(maps).all()
    assert float(maps.min()) >= 0.0
    assert float(maps.max()) <= 1.0


def test_grad_cam_cleans_up_hooks_and_training_mode_on_exception() -> None:
    """Exceptions during explanation restore training state and release hooks."""
    model = TinyClassifier()
    model.train()
    inputs = torch.randn(2, 3, 12, 12)

    with pytest.raises(ValueError):
        with GradCAM(model, model.features) as explainer:
            explainer(inputs, target_class=torch.tensor([0, 1, 0]))

    assert model.training is True
    assert len(model.features._forward_hooks) == 0


def test_grad_cam_accepts_per_sample_targets() -> None:
    """A batch may request a different explained class for each sample."""
    model = TinyClassifier()
    inputs = torch.randn(2, 3, 10, 10)

    with GradCAM(model, model.features) as explainer:
        maps, _ = explainer(inputs, target_class=torch.tensor([0, 1]))

    assert maps.shape == (2, 10, 10)


@pytest.mark.parametrize("architecture", ["resnet18", "densenet121", "simple_cnn"])
def test_grad_cam_supports_resnet18_densenet121_and_simple_cnn_on_cpu(
    architecture: str,
) -> None:
    """All supported project backbones produce normalized maps and clean hooks."""
    torch.manual_seed(13)
    if architecture == "densenet121":
        model: nn.Module = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 2)
    else:
        model = build_model(architecture)

    target_layer = resolve_target_layer(model, architecture)
    hooks_before = len(target_layer._forward_hooks)
    inputs = torch.randn(2, 3, 32, 32)

    cams, probs = compute_member_gradcam(model, architecture, inputs, target_class=1)

    assert len(target_layer._forward_hooks) == hooks_before
    assert cams.shape == (2, 32, 32)
    assert probs.shape == (2,)
    assert np.isfinite(cams).all()
    assert float(cams.min()) >= 0.0
    assert float(cams.max()) <= 1.0
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_consensus_and_border_activation_mass_quantify_fold_agreement() -> None:
    """Per-architecture consensus reports median maps, IQR and border mass."""
    base = np.zeros((20, 20), dtype=float)
    base[8:12, 8:12] = 1.0
    assert border_activation_mass(base, fraction=0.15) == pytest.approx(0.0)

    border_only = np.zeros((20, 20), dtype=float)
    border_only[0, :] = 1.0
    assert border_activation_mass(border_only, fraction=0.15) == pytest.approx(1.0)

    folds = np.stack([np.stack([base, border_only]) for _ in range(5)], axis=0)
    consensus = summarize_architecture_consensus("resnet18", folds)
    assert consensus.architecture == "resnet18"
    assert consensus.median_maps.shape == (2, 20, 20)
    assert np.allclose(consensus.mean_pixelwise_iqr, 0.0)
    assert consensus.consensus_border_mass[0] == pytest.approx(0.0)
    assert consensus.consensus_border_mass[1] == pytest.approx(1.0)
