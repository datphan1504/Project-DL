"""Shared setup for the baseline training and evaluation entry points."""

import argparse
from pathlib import Path

import torch
from torch import nn

from src.config import Config
from src.data.config import DataConfig
from src.dataset import find_data_root
from src.models import build_model


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the config, dataset and device options to a baseline parser."""
    parser.add_argument("--config", type=Path, help="Training YAML preset.")
    parser.add_argument("--root-dir", type=Path, help="Dataset or mount root.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")


def resolve_root(path: str | Path) -> Path:
    """Resolve a dataset path, looking inside a mount for the dataset."""
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    try:
        return find_data_root(root)
    except FileNotFoundError:
        # A custom manifest can point to an arbitrary directory layout.
        return root


def resolve_device(name: str) -> torch.device:
    """Select the requested device or auto-detect CUDA."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    return torch.device(name)


def data_config(config: Config) -> DataConfig:
    """Map the baseline YAML settings to the data pipeline."""
    return DataConfig(
        seed=config.seed,
        fold=config.fold,
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )


def build_baseline_model(config: Config, *, training: bool) -> nn.Module:
    """Build the model, loading ImageNet weights only for training."""
    if config.model == "resnet18":
        return build_model(
            config.model,
            pretrained=training and config.pretrained,
            freeze_backbone=config.freeze_backbone,
        )
    model = build_model(config.model)
    if config.pretrained or config.freeze_backbone:
        raise ValueError("pretrained and freeze_backbone require resnet18.")
    return model
