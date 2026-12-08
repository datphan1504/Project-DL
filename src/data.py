"""Manifest-backed image datasets and shared preprocessing for Project-DL."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data_interventions import LimitResolution, ReencodeJPEG


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LABELS = {"NORMAL": 0, "PNEUMONIA": 1}
REQUIRED_COLUMNS = {"image_id", "relative_path", "label", "group_id", "partition", "fold"}


@dataclass(frozen=True)
class DataConfig:
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 0
    seed: int = 42
    fold: int = 0
    horizontal_flip_probability: float = 0.5
    rotation_degrees: float = 10.0
    imbalance: str = "none"
    jpeg_quality: int | None = None
    source_max_side: int | None = None

    def __post_init__(self):
        if self.image_size < 1 or self.batch_size < 1:
            raise ValueError("image_size and batch_size must be positive.")
        if self.num_workers < 0 or self.fold < 0:
            raise ValueError("num_workers and fold must be nonnegative.")
        if not 0 <= self.horizontal_flip_probability <= 1:
            raise ValueError("horizontal_flip_probability must be between 0 and 1.")
        if not 0 <= self.rotation_degrees <= 180:
            raise ValueError("rotation_degrees must be between 0 and 180.")
        if self.imbalance not in ("none", "weighted_ce"):
            raise ValueError("imbalance must be 'none' or 'weighted_ce'.")
        if self.jpeg_quality is not None and (
            type(self.jpeg_quality) is not int or not 1 <= self.jpeg_quality <= 100
        ):
            raise ValueError("jpeg_quality must be an integer between 1 and 100.")
        if self.source_max_side is not None and (
            type(self.source_max_side) is not int or self.source_max_side < 1
        ):
            raise ValueError("source_max_side must be a positive integer.")


def load_data_config(path: Path, **overrides) -> DataConfig:
    with Path(path).open(encoding="utf-8") as source:
        options = json.load(source)
    if not isinstance(options, dict):
        raise ValueError(f"{path}: expected a JSON object with DataConfig options.")
    return DataConfig(**{**options, **overrides})


def build_transform(config: DataConfig, *, training: bool = False) -> transforms.Compose:
    """Return the deterministic inference transform unless training is requested."""
    steps = [transforms.Grayscale(num_output_channels=1)]
    if config.source_max_side is not None:
        steps.append(LimitResolution(config.source_max_side))
    if config.jpeg_quality is not None:
        steps.append(ReencodeJPEG(config.jpeg_quality))
    steps.extend(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((config.image_size, config.image_size), antialias=True),
        ]
    )
    if training:
        steps.extend(
            [
                transforms.RandomHorizontalFlip(config.horizontal_flip_probability),
                transforms.RandomRotation(config.rotation_degrees),
            ]
        )
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(steps)


class CXRDataset(Dataset):
    """Return each decoded image, its binary label and prediction identifiers."""

    def __init__(self, data_root: Path, rows: list[dict[str, str]], transform):
        self.data_root = data_root
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        path = self.data_root / row["relative_path"]
        try:
            with Image.open(path) as source:
                image = source.convert("L")
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Could not decode image {row['image_id']}: {path}") from exc

        metadata = {
            "image_id": row["image_id"],
            "group_id": row["group_id"],
            "relative_path": row["relative_path"],
        }
        return self.transform(image), int(row["label"]), metadata


def _read_split(split_csv: Path, fold: int) -> dict[str, list[dict[str, str]]]:
    selections = {"train": [], "val": [], "test": []}
    image_ids = set()
    with split_csv.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{split_csv}: missing columns {', '.join(sorted(missing))}")

        for line, row in enumerate(reader, start=2):
            context = f"{split_csv}:{line}"
            if not all(row.get(column) for column in REQUIRED_COLUMNS - {"fold"}):
                raise ValueError(f"{context}: missing required value.")
            if row["image_id"] in image_ids:
                raise ValueError(f"{context}: duplicate image_id {row['image_id']}.")
            image_ids.add(row["image_id"])
            label = int(row["label"]) if row["label"] in {"0", "1"} else None
            if label is None or ("class_name" in row and LABELS.get(row["class_name"]) != label):
                raise ValueError(f"{context}: invalid binary label or inconsistent class_name.")
            path = Path(row["relative_path"])
            if not path.parts or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"{context}: expected a path relative to the dataset root.")

            fold_id = row["fold"]
            if row["partition"] == "test" and fold_id == "":
                selection = "test"
            elif row["partition"] == "development" and fold_id and fold_id.isascii() and fold_id.isdecimal():
                selection = "val" if int(fold_id) == fold else "train"
            else:
                raise ValueError(f"{context}: invalid partition or fold.")
            selections[selection].append(row)
    return selections


def _make_loader(data_root: Path, rows, config: DataConfig, *, training=False):
    dataset = CXRDataset(data_root, rows, build_transform(config, training=training))
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=training,
        generator=torch.Generator().manual_seed(config.seed),
    )


def build_dataloaders(split_csv: Path, data_root: Path, config: DataConfig = DataConfig()):
    """Build train and validation loaders for one fold. Seed torch in the caller."""
    train, val = _development_fold(split_csv, config)
    root = Path(data_root)
    return (
        _make_loader(root, train, config, training=True),
        _make_loader(root, val, config),
    )


def _development_fold(split_csv: Path, config: DataConfig):
    selections = _read_split(Path(split_csv), config.fold)
    if not selections["train"] or not selections["val"]:
        raise ValueError(f"Fold {config.fold} must have both training and validation images.")
    return selections["train"], selections["val"]


def training_class_counts(split_csv: Path, config: DataConfig) -> tuple[int, int]:
    """Count training labels for the selected fold in NORMAL, PNEUMONIA order."""
    train, _ = _development_fold(split_csv, config)
    counts = Counter(row["label"] for row in train)
    return counts["0"], counts["1"]


def training_class_weights(split_csv: Path, config: DataConfig) -> torch.Tensor | None:
    """Return weights for CrossEntropyLoss, or None for the unweighted baseline."""
    if config.imbalance == "none":
        return None
    counts = training_class_counts(split_csv, config)
    if min(counts) == 0:
        raise ValueError(f"Fold {config.fold} needs both training classes for weighted_ce.")
    total = sum(counts)
    return torch.tensor([total / (2 * count) for count in counts], dtype=torch.float32)


def build_test_dataloader(split_csv: Path, data_root: Path, config: DataConfig = DataConfig()):
    """Build the held-out test loader for final evaluation."""
    rows = _read_split(Path(split_csv), config.fold)["test"]
    if not rows:
        raise ValueError("The split manifest contains no held-out test images.")
    return _make_loader(Path(data_root), rows, config)


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Inspect one train and validation batch.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=project / "artifacts" / "data" / "splits_protocol_b.csv",
    )
    parser.add_argument("--data-root", type=Path, default=project.parent / "chest_xray")
    parser.add_argument("--data-config", type=Path, default=None)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--horizontal-flip-probability", type=float)
    parser.add_argument("--rotation-degrees", type=float)
    options = vars(parser.parse_args())
    split_csv = options.pop("split_csv")
    data_root = options.pop("data_root")
    preset = options.pop("data_config")
    config = load_data_config(preset, **options) if preset else DataConfig(**options)
    torch.manual_seed(config.seed)

    train, validation = build_dataloaders(split_csv, data_root, config)
    normal, pneumonia = training_class_counts(split_csv, config)
    weights = training_class_weights(split_csv, config)
    print(f"Train class counts: NORMAL={normal}, PNEUMONIA={pneumonia}")
    print(f"Cross-entropy class weights: {weights.tolist() if weights is not None else 'none'}")
    print(f"Preprocessing: jpeg_quality={config.jpeg_quality}, source_max_side={config.source_max_side}")
    for name, loader in (("train", train), ("validation", validation)):
        images, labels, _ = next(iter(loader))
        print(
            f"{name}: {len(loader.dataset)} images; "
            f"batch={tuple(images.shape)} {images.dtype}, "
            f"labels={tuple(labels.shape)} {labels.dtype}"
        )


if __name__ == "__main__":
    main()
