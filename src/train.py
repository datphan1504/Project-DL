"""Train and test a model on a single holdout split."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from uuid import uuid4

import pandas as pd
import torch
import yaml
from torch import nn
from torch.optim import SGD, Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler, StepLR
from torch.utils.data import DataLoader

from src.baseline import (
    add_common_arguments,
    build_baseline_model,
    data_config,
    resolve_device,
    resolve_root,
)
from src.config import Config, load_config
from src.data.build_loaders import build_training_loaders
from src.data.cxr_dataset import Sample
from src.data.loaders import build_test_dataloader
from src.evaluate import evaluate
from src.splits import PROTOCOL_A, PROTOCOL_B, make_splits, save_manifest
from src.utils import EarlyStopping, load_checkpoint, set_seed


def _optimizer(config: Config, model: nn.Module) -> Optimizer:
    parameters = (param for param in model.parameters() if param.requires_grad)
    if config.optimizer == "sgd":
        return SGD(
            parameters,
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    constructor = AdamW if config.optimizer == "adamw" else Adam
    return constructor(
        parameters, lr=config.learning_rate, weight_decay=config.weight_decay
    )


def _scheduler(config: Config, optimizer: Optimizer) -> LRScheduler | None:
    if config.scheduler == "step":
        return StepLR(
            optimizer,
            step_size=config.scheduler_step_size,
            gamma=config.scheduler_gamma,
        )
    if config.scheduler == "cosine":
        return CosineAnnealingLR(optimizer, T_max=config.epochs)
    return None


def _train_epoch(
    model: nn.Module,
    loader: DataLoader[Sample],
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
) -> float:
    model.train()
    loss_sum, samples = 0.0, 0
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * labels.numel()
        samples += labels.numel()
    return loss_sum / samples


def _snapshot(
    config: Config, source: Path, destination: Path, regenerate: bool
) -> Path:
    manifest = pd.read_csv(source, dtype=str, keep_default_na=False)
    if regenerate:
        if config.protocol == "historical":
            raise ValueError("--manifest requires Protocol A or B.")
        protocol = PROTOCOL_A if config.protocol == "a" else PROTOCOL_B
        manifest = make_splits(manifest, protocol, config.val_fraction, config.seed)
    elif "split" not in manifest:
        if config.protocol != "historical" or "original_split" not in manifest:
            raise ValueError("Expected a single-holdout manifest with split.")
        if {"partition", "fold"}.intersection(manifest):
            raise ValueError("Expected the original dataset manifest.")
    return save_manifest(manifest, destination)


def train(
    config: Config,
    output_dir: Path,
    device: torch.device,
    *,
    manifest: Path | None = None,
) -> Path:
    """Run baseline training, restore the best weights, and evaluate test.

    Args:
        config: Validated model, data, and optimizer settings.
        output_dir: Directory for manifests, metrics, and predictions.
        device: Training and evaluation device.
        manifest: Optional original dataset CSV to regenerate the holdout.

    Returns:
        Path to the run summary JSON.
    """
    if config.fold != 0:
        raise ValueError("Single-holdout training requires fold 0.")
    set_seed(config.seed)
    root = resolve_root(config.data_root)
    run = f"{config.protocol}-{uuid4().hex}"
    output_dir = output_dir.resolve()
    source = (manifest or Path(config.split_csv)).resolve()
    split_csv = _snapshot(
        config,
        source,
        output_dir / f"{run}_manifest.csv",
        manifest is not None,
    )
    checkpoint = Path(config.checkpoint_path).resolve()
    checkpoint = checkpoint.parent / run / checkpoint.name
    resolved = replace(
        config,
        data_root=str(root),
        split_csv=str(split_csv),
        checkpoint_path=str(checkpoint),
    )
    resolved_path = output_dir / f"{run}_config.yaml"
    resolved_path.write_text(
        yaml.safe_dump(asdict(resolved), sort_keys=False), encoding="utf-8"
    )
    settings = data_config(resolved)
    loaders = build_training_loaders(split_csv, root, settings, verify_paths=True)
    model = build_baseline_model(resolved, training=True).to(device)
    criterion = loaders.criterion.to(device)
    optimizer = _optimizer(resolved, model)
    scheduler = _scheduler(resolved, optimizer)
    stop = EarlyStopping(resolved.patience, checkpoint)

    history = []
    best_epoch = 0
    for epoch in range(1, resolved.epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss = _train_epoch(model, loaders.train, criterion, optimizer, device)
        validation = evaluate(model, loaders.val, device)
        stopped = stop(validation["f1"], model)
        if stop.bad_epochs == 0:
            best_epoch = epoch
        history.append(
            {
                "epoch": epoch,
                "learning_rate": lr,
                "train_loss": loss,
                "val_accuracy": validation["accuracy"],
                "val_precision": validation["precision"],
                "val_recall": validation["recall"],
                "val_f1": validation["f1"],
            }
        )
        print(
            f"Epoch {epoch}/{resolved.epochs} "
            f"loss={loss:.4f} val_f1={validation['f1']:.4f}",
            flush=True,
        )
        if stopped:
            break
        if scheduler is not None:
            scheduler.step()

    history_path = save_manifest(
        pd.DataFrame(history), output_dir / f"{run}_epochs.csv"
    )
    load_checkpoint(model, checkpoint, map_location=device)
    test_loader = build_test_dataloader(split_csv, root, settings)
    predictions_path = output_dir / f"{run}_predictions.csv"
    test = evaluate(model, test_loader, device, predictions_path=predictions_path)
    summary_path = output_dir / f"{run}_summary.json"
    summary = {
        "run": run,
        "protocol": config.protocol,
        "model": config.model,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "source_manifest": str(source),
        "manifest": str(split_csv),
        "manifest_sha256": hashlib.sha256(split_csv.read_bytes()).hexdigest(),
        "config": str(resolved_path),
        "checkpoint": str(checkpoint),
        "epochs": str(history_path),
        "predictions": str(predictions_path),
        "best_epoch": best_epoch,
        "best_val_f1": stop.best_score,
        "test": test,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary_path


def main() -> None:
    """Run single-holdout training and report the output summary path."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--manifest", type=Path, help="Regenerate the holdout.")
    parser.add_argument("--epochs", type=int, help="Override the YAML epochs.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/logs"))
    args = parser.parse_args()
    try:
        config = load_config(args.config) if args.config else load_config()
        if args.root_dir is not None:
            config = replace(config, data_root=str(args.root_dir))
        if args.epochs is not None:
            config = replace(config, epochs=args.epochs)
        summary = train(
            config,
            args.output_dir,
            resolve_device(args.device),
            manifest=args.manifest,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Training failed: {error}\n")
    print(f"Run summary: {summary}")


if __name__ == "__main__":
    main()
