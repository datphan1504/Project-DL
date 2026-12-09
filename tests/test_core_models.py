from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.config import load_config
from src.models import SimpleCNN, build_model
from src.utils import load_checkpoint, save_checkpoint


def test_simple_cnn_from_config_and_checkpoint(tmp_path: Path) -> None:
    name = load_config().model
    model = build_model(name)
    assert isinstance(model, SimpleCNN)

    images = torch.randn(2, 3, 224, 224)
    logits = model(images)
    assert logits.shape == (2, 2)
    nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert all(parameter.grad is not None for parameter in model.parameters())

    path = tmp_path / "simple_cnn.pt"
    save_checkpoint(model, path)
    restored = build_model(name)
    load_checkpoint(restored, path)
    with torch.inference_mode():
        torch.testing.assert_close(restored(images), logits)


def test_resnet18_frozen_backbone_updates_only_fc_gradients() -> None:
    model = build_model("resnet18", pretrained=False, freeze_backbone=True)
    logits = model(torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, 2)
    nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()

    trainable = [
        name for name, param in model.named_parameters() if param.requires_grad
    ]
    with_grad = [
        name for name, param in model.named_parameters() if param.grad is not None
    ]
    assert trainable == with_grad == ["fc.weight", "fc.bias"]


def test_resnet18_pretrained_selects_imagenet_weights() -> None:
    backbone = resnet18(weights=None)
    with patch(
        "src.models.resnet18.torchvision_resnet18", return_value=backbone
    ) as factory:
        model = build_model(
            "resnet18", num_classes=4, pretrained=True, freeze_backbone=False
        )

    factory.assert_called_once_with(weights=ResNet18_Weights.IMAGENET1K_V1)
    assert all(parameter.requires_grad for parameter in model.parameters())
    with torch.inference_mode():
        assert model.eval()(torch.randn(1, 3, 224, 224)).shape == (1, 4)


def test_unknown_model_lists_valid_choices() -> None:
    with pytest.raises(ValueError, match="missing.*resnet18, simple_cnn"):
        build_model("missing")
