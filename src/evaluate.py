"""Evaluate a baseline checkpoint on the held-out test set."""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import TypedDict

import pandas as pd
import torch
from torch import Tensor, nn

from src.baseline import (
    add_common_arguments,
    build_baseline_model,
    data_config,
    resolve_device,
    resolve_root,
)
from src.config import load_config
from src.data.loaders import build_test_dataloader
from src.splits import save_manifest
from src.utils import load_checkpoint

_Batch = tuple[Tensor, Tensor] | tuple[Tensor, Tensor, dict[str, list[str]]]


class Metrics(TypedDict):
    """Binary metrics with confusion matrix ordered NORMAL, PNEUMONIA."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion_matrix: list[list[int]]


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: Iterable[_Batch],
    device: torch.device | str = "cpu",
    *,
    predictions_path: Path | None = None,
) -> Metrics:
    """Compute metrics across all samples, with PNEUMONIA (1) as positive.

    Args:
        model: Binary classifier returning two logits for each image.
        loader: Batches of images, labels and optional per-image metadata.
        device: Device of the model.
        predictions_path: Optionally export predictions with image metadata.

    Returns:
        Metrics and confusion matrix with true rows and predicted columns.

    Raises:
        ValueError: No samples were seen or a batch violates the contract.
    """
    model.eval()
    counts = torch.zeros(4, dtype=torch.long)
    predictions: list[dict[str, str | int | float]] = []
    for images, labels, *metadata in loader:
        logits = model(images.to(device))
        labels = labels.cpu()
        if labels.ndim != 1 or logits.shape != (labels.numel(), 2):
            raise ValueError("Expected labels (B,) and model logits (B, 2).")
        if not ((labels == 0) | (labels == 1)).all():
            raise ValueError("Evaluation labels must be 0 or 1.")
        predicted = logits.argmax(dim=1).cpu()
        counts += torch.bincount(2 * labels.long() + predicted, minlength=4)
        if predictions_path is not None:
            if not metadata:
                raise ValueError("Prediction export requires image metadata.")
            probabilities = logits.softmax(dim=1)[:, 1].tolist()
            for index, (label, prediction, probability) in enumerate(
                zip(labels.tolist(), predicted.tolist(), probabilities)
            ):
                predictions.append(
                    {
                        **{key: values[index] for key, values in metadata[0].items()},
                        "label": label,
                        "prediction": prediction,
                        "p_pneumonia": probability,
                    }
                )
    tn, fp, fn, tp = counts.tolist()
    total = tn + fp + fn + tp
    if total == 0:
        raise ValueError("Cannot evaluate an empty DataLoader.")
    if predictions_path is not None:
        save_manifest(pd.DataFrame(predictions), predictions_path)
    return {
        "accuracy": (tn + tp) / total,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def main() -> None:
    """Load model weights and print metrics for the selected test split."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument(
        "--checkpoint", type=Path, help="Override the YAML checkpoint path."
    )
    parser.add_argument("--split-csv", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    try:
        config = load_config(args.config) if args.config else load_config()
        device = resolve_device(args.device)
        loader = build_test_dataloader(
            args.split_csv or Path(config.split_csv),
            resolve_root(args.root_dir or config.data_root),
            data_config(config),
        )
        model = build_baseline_model(config, training=False).to(device)
        checkpoint = args.checkpoint or Path(config.checkpoint_path)
        load_checkpoint(model, checkpoint, map_location=device)
        print(
            json.dumps(
                evaluate(model, loader, device, predictions_path=args.predictions),
                indent=2,
            )
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
