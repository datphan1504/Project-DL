"""Smoke-test CLI for both Project-DL manifest formats."""

import argparse
from pathlib import Path

import torch

from src.data.config import (
    AUGMENTATIONS,
    RESIZE_MODES,
    DataConfig,
    load_data_config,
)
from src.data.imbalance import STRATEGIES
from src.data.loaders import (
    build_dataloaders,
    build_training_loaders,
    training_class_counts,
    training_class_weights,
)
from src.dataset import find_data_root

__all__ = ["build_dataloaders", "build_training_loaders", "main"]


def main() -> None:
    """Print active preprocessing, class balance and batch contracts."""
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description=__doc__, argument_default=argparse.SUPPRESS
    )
    parser.add_argument(
        "--split-csv",
        "--csv",
        type=Path,
        default=project / "artifacts/data/splits_protocol_b.csv",
    )
    parser.add_argument("--data-root", "--root-dir", type=Path, default=None)
    parser.add_argument("--data-config", type=Path, default=None)
    parser.add_argument("--verify-paths", action="store_true", default=False)
    parser.add_argument("--channels", type=int, choices=(3,), default=3)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--image-size", "--img-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--horizontal-flip-probability", type=float)
    parser.add_argument("--rotation-degrees", type=float)
    parser.add_argument("--resize", choices=RESIZE_MODES)
    parser.add_argument("--augmentation", choices=AUGMENTATIONS)
    parser.add_argument("--imbalance", "--balance", choices=STRATEGIES)
    parser.add_argument("--jpeg-quality", type=int)
    parser.add_argument("--source-max-side", type=int)
    parser.add_argument("--focal-gamma", type=float)
    parser.add_argument("--effective-beta", type=float)
    options = vars(parser.parse_args())
    split_csv = options.pop("split_csv")
    data_root = options.pop("data_root")
    preset = options.pop("data_config")
    verify_paths = options.pop("verify_paths")
    options.pop("channels")
    config = (
        load_data_config(preset, **options)
        if preset
        else DataConfig(**options)
    )
    torch.manual_seed(config.seed)
    try:
        root = find_data_root(data_root)
    except FileNotFoundError:
        if data_root is None or not data_root.is_dir():
            raise
        root = data_root
    bundle = build_training_loaders(
        split_csv, root, config, verify_paths=verify_paths
    )
    normal, pneumonia = training_class_counts(split_csv, config)
    weights = training_class_weights(split_csv, config)
    sampler = type(bundle.train.sampler).__name__
    criterion = type(bundle.criterion).__name__
    print(f"Train class counts: NORMAL={normal}, PNEUMONIA={pneumonia}")
    print(f"Balance: {config.imbalance}, sampler={sampler}, loss={criterion}")
    print(
        f"Loss weights: {weights.tolist() if weights is not None else 'none'}"
    )
    print(f"Resize={config.resize}, augmentation={config.augmentation}")
    print(f"JPEG={config.jpeg_quality}, source cap={config.source_max_side}")
    for name, loader in (("train", bundle.train), ("validation", bundle.val)):
        images, labels, _ = next(iter(loader))
        print(
            f"{name}: {len(loader.dataset)} images; "
            f"batch={tuple(images.shape)} {images.dtype}, "
            f"labels={tuple(labels.shape)} {labels.dtype}"
        )


if __name__ == "__main__":
    main()
