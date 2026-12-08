import csv
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import SequentialSampler, WeightedRandomSampler

from src.data import DataConfig, build_training_loaders, training_class_weights
from src.data.imbalance import (
    FocalLoss,
    compute_class_weights,
    effective_number_weights,
)


def test_weight_formulas_and_focal_backward() -> None:
    labels = [0, 1, 1, 1]
    torch.testing.assert_close(
        compute_class_weights(labels), torch.tensor([2, 2 / 3])
    )
    torch.testing.assert_close(
        effective_number_weights(labels, beta=0.5),
        torch.tensor([14 / 11, 8 / 11]),
    )
    logits = torch.tensor([[0.8, -0.4], [-0.3, 0.6]], requires_grad=True)
    targets = torch.tensor([0, 1])
    alpha = torch.tensor([1.5, 0.75])
    probability = logits.softmax(dim=1)[torch.arange(2), targets]
    expected = (
        -alpha[targets] * (1 - probability).square() * probability.log()
    ).mean()
    loss = FocalLoss(alpha=alpha)(logits, targets)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="both training classes"):
        compute_class_weights([0])


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    path = tmp_path / "holdout.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("image_id", "relative_path", "label", "group_id", "split")
        )
        for index, (label, split) in enumerate(
            (
                (0, "train"),
                (1, "train"),
                (1, "train"),
                (0, "val"),
                ("?", "test"),
            )
        ):
            writer.writerow(
                (index, f"{index}.jpeg", label, f"g{index}", split)
            )
    return path


@pytest.mark.parametrize(
    "strategy",
    [
        "none",
        "sampler",
        "weighted_ce",
        "focal",
        "effective_ce",
        "effective_focal",
    ],
)
def test_loader_pairs_only_one_strategy(manifest: Path, strategy: str) -> None:
    config = DataConfig(imbalance=strategy)
    bundle = build_training_loaders(manifest, manifest.parent, config)
    assert isinstance(bundle.val.sampler, SequentialSampler)
    assert isinstance(bundle.train.sampler, WeightedRandomSampler) == (
        strategy == "sampler"
    )
    if strategy in ("none", "sampler"):
        assert isinstance(bundle.criterion, nn.CrossEntropyLoss)
        assert bundle.criterion.weight is None
    elif "focal" in strategy:
        assert isinstance(bundle.criterion, FocalLoss)
        torch.testing.assert_close(
            bundle.criterion.alpha, training_class_weights(manifest, config)
        )
    else:
        torch.testing.assert_close(
            bundle.criterion.weight, training_class_weights(manifest, config)
        )


def test_weight_calculation_ignores_val_and_test_labels(
    manifest: Path,
) -> None:
    text = manifest.read_text().replace(",0,g3,val", ",?,g3,val")
    manifest.write_text(text)
    config = DataConfig(imbalance="weighted_ce")
    torch.testing.assert_close(
        training_class_weights(manifest, config), torch.tensor([1.5, 0.75])
    )
