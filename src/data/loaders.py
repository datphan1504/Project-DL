"""Build canonical DataLoaders from original, holdout, or CV manifests."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.config import DataConfig
from src.data.cxr_dataset import CXRDataset, Sample
from src.data.imbalance import (
    build_classification_loss,
    class_weights_for_strategy,
    make_weighted_sampler,
)
from src.data.transforms import build_transform

_LABELS = {"NORMAL": 0, "PNEUMONIA": 1}
_REQUIRED = {"image_id", "relative_path", "label", "group_id"}
_SPLITS = ("train", "val", "test")


def _selection(row: dict[str, str], fold: int, split_column: str | None) -> str:
    if split_column:
        value = row[split_column]
        if value in _SPLITS:
            return value
        raise ValueError("invalid split.")
    fold_id = row["fold"]
    partition = row["partition"]
    if partition == "test" and fold_id == "":
        return "test"
    if (
        partition == "development"
        and fold_id
        and fold_id.isascii()
        and fold_id.isdecimal()
    ):
        return "val" if int(fold_id) == fold else "train"
    raise ValueError("invalid partition or fold.")


def _validate_row(row: dict[str, str]) -> None:
    if not all(row.get(column) for column in _REQUIRED):
        raise ValueError("missing required value.")
    label = row["label"]
    if label not in ("0", "1"):
        raise ValueError("invalid binary label.")
    if "class_name" in row and _LABELS.get(row["class_name"]) != int(label):
        raise ValueError("inconsistent class_name.")
    path = Path(row["relative_path"])
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError("expected a path relative to the dataset root.")


def _read_split(
    split_csv: Path, fold: int, *requested: str
) -> dict[str, list[dict[str, str]]]:
    selected: dict[str, list[dict[str, str]]] = {name: [] for name in requested}
    image_ids = set()
    with Path(split_csv).open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fields = set(reader.fieldnames or [])
        split_column = None
        if "split" in fields:
            split_column = "split"
        elif "original_split" in fields and not ({"partition", "fold"} & fields):
            split_column = "original_split"
        split_fields = {split_column} if split_column else {"partition", "fold"}
        if missing := (_REQUIRED | split_fields).difference(fields):
            names = ", ".join(sorted(missing))
            raise ValueError(f"{split_csv}: missing columns {names}")
        if split_column and fold != 0:
            raise ValueError("A holdout manifest must be used with fold 0.")
        for line, row in enumerate(reader, start=2):
            try:
                selection = _selection(row, fold, split_column)
                if selection not in selected:
                    continue
                _validate_row(row)
                image_id = row["image_id"]
                if image_id in image_ids:
                    raise ValueError(f"duplicate image_id {image_id}.")
                image_ids.add(image_id)
                selected[selection].append(row)
            except ValueError as error:
                raise ValueError(f"{split_csv}:{line}: {error}") from error
    for name, rows in selected.items():
        if not rows:
            raise ValueError(f"No {name} images for fold {fold}.")
    return selected


def _make_loader(
    dataset: CXRDataset, config: DataConfig, *, training: bool = False
) -> DataLoader[Sample]:
    sampler = (
        make_weighted_sampler(dataset.labels, config.seed)
        if training and config.imbalance == "sampler"
        else None
    )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=training and sampler is None,
        sampler=sampler,
        generator=torch.Generator().manual_seed(config.seed),
    )


@dataclass(frozen=True)
class TrainingLoaders:
    """Training and validation loaders together with their matching loss."""

    train: DataLoader[Sample]
    val: DataLoader[Sample]
    criterion: nn.Module


def build_training_loaders(
    split_csv: Path,
    data_root: Path,
    config: DataConfig = DataConfig(),
    *,
    verify_paths: bool = False,
) -> TrainingLoaders:
    """Build the shared train/validation pipeline and balancing criterion.

    Args:
        split_csv: An original, single-holdout, or 5-fold manifest.
        data_root: Directory that relative image paths resolve against.
        config: Preprocessing and balance settings for the selected fold.
        verify_paths: Check all train and validation paths before use.

    Returns:
        Train loader, validation loader and training loss.
    """
    rows = _read_split(split_csv, config.fold, "train", "val")
    root = Path(data_root)
    train = CXRDataset(root, rows["train"], build_transform(config, training=True))
    val = CXRDataset(root, rows["val"], build_transform(config))
    if verify_paths:
        train.verify_paths()
        val.verify_paths()
    criterion = build_classification_loss(
        config.imbalance,
        train.labels,
        gamma=config.focal_gamma,
        beta=config.effective_beta,
    )
    return TrainingLoaders(
        _make_loader(train, config, training=True),
        _make_loader(val, config),
        criterion,
    )


def build_dataloaders(
    split_csv: Path,
    data_root: Path,
    config: DataConfig = DataConfig(),
    *,
    verify_paths: bool = False,
) -> tuple[DataLoader[Sample], DataLoader[Sample]]:
    """Return the existing train/validation loader tuple.

    Args:
        split_csv: An original, single-holdout, or 5-fold manifest.
        data_root: Dataset root.
        config: Active fold and preprocessing settings.
        verify_paths: Check image paths in train and validation.

    Returns:
        Train and validation loaders. Use build_training_loaders to get loss.
    """
    bundle = build_training_loaders(
        split_csv, data_root, config, verify_paths=verify_paths
    )
    return bundle.train, bundle.val


def training_class_counts(split_csv: Path, config: DataConfig) -> tuple[int, int]:
    """Count only training labels in NORMAL, PNEUMONIA order."""
    counts = Counter(
        row["label"] for row in _read_split(split_csv, config.fold, "train")["train"]
    )
    return counts["0"], counts["1"]


def training_class_weights(split_csv: Path, config: DataConfig) -> torch.Tensor | None:
    """Return train-only class weights for the configured loss, if weighted."""
    if config.imbalance in ("none", "sampler"):
        return None
    train = _read_split(split_csv, config.fold, "train")["train"]
    labels = (int(row["label"]) for row in train)
    return class_weights_for_strategy(config.imbalance, labels, config.effective_beta)


def build_test_dataloader(
    split_csv: Path, data_root: Path, config: DataConfig = DataConfig()
) -> DataLoader[Sample]:
    """Load held-out images with deterministic transforms and no sampler."""
    rows = _read_split(split_csv, config.fold, "test")["test"]
    dataset = CXRDataset(Path(data_root), rows, build_transform(config))
    return _make_loader(dataset, config)
