"""Configuration shared by the data API and smoke-test CLI."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.data.imbalance import STRATEGIES

RESIZE_MODES = ("stretch", "letterbox")
AUGMENTATIONS = ("legacy", "none", "paper", "advanced")


@dataclass(frozen=True)
class DataConfig:
    """Select preprocessing, split, loader and train-only balance settings."""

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
    resize: str = "stretch"
    augmentation: str = "legacy"
    focal_gamma: float = 2.0
    effective_beta: float = 0.999

    def __post_init__(self) -> None:
        if self.image_size < 1 or self.batch_size < 1:
            raise ValueError("image_size and batch_size must be positive.")
        if self.num_workers < 0 or self.fold < 0:
            raise ValueError("num_workers and fold must be nonnegative.")
        if not 0 <= self.horizontal_flip_probability <= 1:
            raise ValueError("Flip probability must be between 0 and 1.")
        if not 0 <= self.rotation_degrees <= 180:
            raise ValueError("Rotation must be between 0 and 180 degrees.")
        if self.imbalance not in STRATEGIES:
            raise ValueError(f"Choose one imbalance strategy in {STRATEGIES}.")
        if self.resize not in RESIZE_MODES:
            raise ValueError(f"resize must be one of {RESIZE_MODES}.")
        if self.augmentation not in AUGMENTATIONS:
            raise ValueError(f"augmentation must be one of {AUGMENTATIONS}.")
        if not math.isfinite(self.focal_gamma) or self.focal_gamma < 0:
            raise ValueError("focal_gamma must be finite and nonnegative.")
        if not 0 <= self.effective_beta < 1:
            raise ValueError("effective_beta must be in [0, 1).")
        quality = self.jpeg_quality
        if quality is not None and (
            type(quality) is not int or not 1 <= quality <= 100
        ):
            raise ValueError("jpeg_quality must be an integer in [1, 100].")
        max_side = self.source_max_side
        if max_side is not None and (
            type(max_side) is not int or max_side < 1
        ):
            raise ValueError("source_max_side must be a positive integer.")


def load_data_config(path: Path, **overrides: Any) -> DataConfig:
    """Read a JSON preset with caller options taking precedence.

    Args:
        path: JSON file containing DataConfig fields.
        **overrides: Explicit field values that override the file.

    Returns:
        Validated configuration.
    """
    with Path(path).open(encoding="utf-8") as source:
        options = json.load(source)
    if not isinstance(options, dict):
        raise ValueError(f"{path}: expected a JSON object.")
    return DataConfig(**{**options, **overrides})
