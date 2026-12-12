"""RES-02 five-fold training on the DATA-03 manifests and RES-01 metrics.

Training never constructs a test loader. Benchmark scoring is an explicit
second operation after a complete OOF lock; C2 must pass its upstream gate.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import platform
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms

from src.data.config import DataConfig
from src.data.loaders import build_test_dataloader, build_training_loaders
from src.evaluation.research import align_oof_members, c2_upstream_gate
from src.evaluation.selection import (
    LockedThreshold,
    aggregate_group_predictions,
    better_checkpoint,
    high_sensitivity_average_specificity,
    lock_threshold_from_oof,
    specificity_at_sensitivity,
)
from src.models import build_model
from src.transforms import get_research_train_transforms
from src.utils import load_checkpoint, save_checkpoint, set_seed


@dataclass(frozen=True)
class ResearchConfig:
    """Preregistered architecture recipe; use full CUDA runs for reported data."""

    experiment: str
    architecture: str
    checkpoint_rule: str
    epochs: int
    patience: int
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    seed: int = 42
    num_workers: int = 2
    pretrained: bool = True
    model_id: str = "deit_small_patch16_224.fb_in1k"

    def __post_init__(self) -> None:
        if self.architecture not in {"resnet18", "densenet121", "deit_small"}:
            raise ValueError("Unknown research architecture")
        if self.checkpoint_rule not in {"auc", "v5", "v6"}:
            raise ValueError("Unknown checkpoint rule")
        if min(self.epochs, self.patience, self.batch_size) < 1:
            raise ValueError("Training budgets must be positive")
        if self.num_workers < 0 or not 0 <= self.seed < 2**32 - 5:
            raise ValueError("Invalid workers or fold seed")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative")


PRESETS = {
    "b1": ResearchConfig("stretch_manh", "resnet18", "auc", 15, 5),
    "v5": ResearchConfig("densenet121_robust", "densenet121", "v5", 12, 3),
    "c2": ResearchConfig("resnet18_v6", "resnet18", "v6", 15, 5),
    "deit": ResearchConfig("deit_small", "deit_small", "v6", 12, 4, 16, 5e-5, 0.05),
}


def validate_cv_manifest(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate DATA-03 five-fold assignments without opening image files.

    Args:
        frame: Canonical Protocol B manifest, including development/test rows.

    Returns:
        Copy with numeric fold IDs on development rows.

    Raises:
        ValueError: Missing columns, invalid folds, identifiers or leakage.
    """
    required = {"image_id", "relative_path", "label", "group_id", "partition", "fold"}
    if not required.issubset(frame) or frame.empty:
        raise ValueError("Expected a DATA-03 CV manifest")
    result = frame.copy()
    if result[list(required - {"fold"})].isna().any().any():
        raise ValueError("Null manifest identifiers or metadata")
    if not result["image_id"].is_unique or not result["label"].isin([0, 1]).all():
        raise ValueError("Unique images and binary labels are required")
    if not result["partition"].isin(["development", "test"]).all():
        raise ValueError("Unexpected partition")
    dev = result["partition"] == "development"
    numeric = pd.to_numeric(result.loc[dev, "fold"], errors="raise")
    if numeric.isna().any() or not numeric.isin(range(5)).all():
        raise ValueError("Expected five nonempty integer development folds")
    if set(numeric) != set(range(5)):
        raise ValueError("Expected exactly folds 0..4")
    held = result.loc[~dev, "fold"]
    if held.notna().any() and not held.fillna("").eq("").all():
        raise ValueError("Test rows must not have fold assignments")
    result["fold"] = ""
    result.loc[dev, "fold"] = numeric.astype(int).map(str)
    for column in ["group_id", "sha256"]:
        if column not in result:
            continue
        if result.groupby(column)["partition"].nunique().gt(1).any():
            raise ValueError(f"Development/test overlap by {column}")
        if result.loc[dev].groupby(column)["fold"].nunique().gt(1).any():
            raise ValueError(f"Cross-fold leakage by {column}")
    if result.groupby("group_id")["label"].nunique().gt(1).any():
        raise ValueError("Conflicting group labels")
    for fold in range(5):
        if result.loc[dev & result["fold"].eq(str(fold)), "label"].nunique() != 2:
            raise ValueError("Every validation fold must contain both classes")
    return result


def build_research_model(config: ResearchConfig) -> nn.Module:
    """Construct a pretrained backbone, failing if weights cannot be fetched.

    Args:
        config: Architecture and pretrained policy.

    Returns:
        Binary classifier with two logits.

    Raises:
        ImportError: DeiT was requested without the optional timm dependency.
    """
    if config.architecture == "resnet18":
        return build_model("resnet18", pretrained=config.pretrained)
    if config.architecture == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if config.pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, 2)
        return model
    import timm

    return timm.create_model(
        config.model_id, pretrained=config.pretrained, num_classes=2
    )


def _strong_transform() -> transforms.Compose:
    return get_research_train_transforms()


@torch.inference_mode()
def _predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> pd.DataFrame:
    model.eval()
    rows = []
    for images, labels, metadata in loader:
        with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
            probs = model(images.to(device)).float().softmax(1)[:, 1].cpu().tolist()
        for i, probability in enumerate(probs):
            rows.append(
                {
                    **{key: values[i] for key, values in metadata.items()},
                    "label": int(labels[i]),
                    "p_pneumonia": probability,
                }
            )
    return pd.DataFrame(rows)


def _metrics(groups: pd.DataFrame, threshold: float | None = None) -> dict[str, Any]:
    y, p = groups["label"].to_numpy(), groups["p_pneumonia"].to_numpy()
    spec, chosen = specificity_at_sensitivity(y, p)
    threshold = chosen if threshold is None else threshold
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    return {
        "auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "specificity": float(tn / (tn + fp)),
        "spec_at_sens97": spec,
        "sensitivity": float(tp / (tp + fn)),
        "hsas": high_sensitivity_average_specificity(y, p),
        "nll": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
        "brier": float(np.mean((p - y) ** 2)),
        "threshold": threshold,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _better(current: dict, best: dict | None, rule: str) -> tuple[bool, str]:
    if best is None:
        return True, "first"
    if rule == "auc":
        return current["image_auc"] > best["image_auc"] + 1e-8, "image_auc"
    if rule == "v6":
        return better_checkpoint(current, best)
    gap = current["specificity"] - best["specificity"]
    if abs(gap) > 0.005:
        return gap > 0, "specificity"
    return current["nll"] < best["nll"] - 1e-9, "nll"


def _train_fold(
    config: ResearchConfig,
    manifest: Path,
    root: Path,
    output: Path,
    fold: int,
    device: torch.device,
    smoke: bool,
) -> pd.DataFrame:
    set_seed(config.seed + fold)
    data = DataConfig(
        fold=fold,
        seed=config.seed + fold,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        imbalance="weighted_ce",
    )
    bundle = build_training_loaders(manifest, root, data)
    bundle.train.dataset.transform = _strong_transform()
    model = build_research_model(config).to(device)
    criterion = bundle.criterion.to(device)
    deit = config.architecture == "deit_small"
    constructor = torch.optim.AdamW if deit else torch.optim.Adam
    optimizer = constructor(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    epochs = 1 if smoke else config.epochs
    if deit:
        steps = len(bundle.train)

        def scale(step: int) -> float:
            if step < steps:
                return (step + 1) / steps
            progress = (step - steps) / max((epochs - 1) * steps, 1)
            return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min" if config.checkpoint_rule == "v5" else "max",
            factor=0.3,
            patience=2,
        )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint = output / f"{config.experiment}_fold{fold}.pth"
    best, stale, history = None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for images, labels, _ in bundle.train:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=device.type == "cuda"):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            if deit:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            if deit:
                scheduler.step()
            total += loss.item() * len(labels)
            count += len(labels)
        validation = _predict(model, bundle.val, device)
        groups = aggregate_group_predictions(validation)
        current = _metrics(groups)
        current["image_auc"] = float(
            roc_auc_score(validation["label"], validation["p_pneumonia"])
        )
        selected, reason = _better(current, best, config.checkpoint_rule)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / count,
                **current,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "selected": selected,
                "selection_reason": reason,
            }
        )
        pd.DataFrame(history).to_csv(
            output / f"epoch_history_{config.experiment}_fold{fold}.csv", index=False
        )
        if not deit:
            scheduler.step(
                current["nll"]
                if config.checkpoint_rule == "v5"
                else current["image_auc"]
            )
        if selected:
            best, stale = current, 0
            save_checkpoint(model, checkpoint)
        else:
            stale += 1
        print(
            f"{config.experiment} fold={fold} epoch={epoch} "
            f"auc={current['auc']:.4f} spec={current['specificity']:.4f} {reason}"
        )
        if stale >= config.patience:
            break
    load_checkpoint(model, checkpoint, map_location=device)
    predictions = _predict(model, bundle.val, device).assign(fold=fold, split="oof")
    predictions.to_csv(
        output / f"validation_predictions_{config.experiment}_fold{fold}.csv",
        index=False,
    )
    del model, optimizer, bundle
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return predictions


def run_five_fold(
    config: ResearchConfig,
    manifest: Path,
    data_root: Path,
    output: Path,
    *,
    smoke: bool = False,
) -> Path:
    """Train five folds, export predictions and lock OOF without opening test.

    Args:
        config: Frozen backbone recipe.
        manifest: DATA-03 Protocol B CV CSV.
        data_root: Root to resolve relative image paths.
        output: New directory; existing runs are never overwritten.
        smoke: One epoch/fold on CPU or CUDA, never authorized for benchmark.

    Returns:
        Run directory containing config, environment and per-fold artifacts.

    Raises:
        RuntimeError: Full training was requested without CUDA.
        FileExistsError: Output already exists.
        ValueError: Invalid or leaking CV manifest.
    """
    frame = validate_cv_manifest(pd.read_csv(manifest))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not smoke and device.type != "cuda":
        raise RuntimeError(
            "Full research training requires a CUDA GPU; use --smoke locally"
        )
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "cv_manifest.csv"
    frame.to_csv(snapshot, index=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    resolved = {
        **asdict(config),
        "n_folds": 5,
        "run_mode": "smoke" if smoke else "full",
        "folds_trained": [0] if smoke else list(range(5)),
        "image_size": 224,
        "resize": "stretch",
        "augmentation": "strong",
        "loss": "weighted_cross_entropy",
        "amp_enabled": device.type == "cuda",
        "manifest_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "splitter": "DATA-03 StratifiedGroupKFold protocol B",
    }
    (output / "resolved_config.json").write_text(json.dumps(resolved, indent=2))
    environment = {
        "python": platform.python_version(),
        "device": device.type,
        "device_name": (
            torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        ),
        "packages": {},
    }
    for package in ["torch", "torchvision", "numpy", "pandas", "scikit-learn", "timm"]:
        try:
            environment["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            environment["packages"][package] = None
    (output / "environment.json").write_text(json.dumps(environment, indent=2))
    predictions = pd.concat(
        [
            _train_fold(config, snapshot, data_root, output, fold, device, smoke)
            for fold in resolved["folds_trained"]
        ],
        ignore_index=True,
    )
    predictions.to_csv(output / "predictions_oof_images.csv", index=False)
    groups = aggregate_group_predictions(predictions)
    groups.to_csv(
        output / f"predictions_oof_{config.experiment}_groups.csv", index=False
    )
    if not smoke:
        if set(predictions["image_id"]) != set(
            frame.loc[frame["partition"].eq("development"), "image_id"]
        ):
            raise ValueError("OOF coverage does not match the development manifest")
        lock = lock_threshold_from_oof(predictions, output / "oof_threshold_lock.json")
        pd.DataFrame([_metrics(groups, lock.threshold)]).to_csv(
            output / "results_oof.csv", index=False
        )
    return output


def select_c2_from_oof(c2: Path, b1: Path, dense: Path) -> dict[str, Any]:
    """Apply the upstream gate to matching, complete five-fold group exports.

    Args:
        c2: C2 run directory.
        b1: Frozen B1 group OOF CSV.
        dense: Frozen DenseNet v5 group OOF CSV.

    Returns:
        Saved decision; E0 or smoke closes benchmark access.

    Raises:
        ValueError: Missing folds, mismatched coverage or labels.
    """
    if (c2 / "c2_gate_decision.json").exists():
        raise FileExistsError("C2 decision already frozen")
    members = {
        "resnet_v4": pd.read_csv(b1),
        "densenet_v5": pd.read_csv(dense),
        "resnet_v6": pd.read_csv(c2 / "predictions_oof_resnet18_v6_groups.csv"),
    }
    for name, frame in members.items():
        if "fold" not in frame or set(frame["fold"]) != set(range(5)):
            raise ValueError(f"Incomplete OOF for {name}")
    table = align_oof_members(members)
    fold_tables = [
        f.set_index("group_id")["fold"].sort_index() for f in members.values()
    ]
    if any(not fold_tables[0].equals(folds) for folds in fold_tables[1:]):
        raise ValueError("Ensemble members must share fold assignments")
    recipes = {
        "E0 R_v4+D": {"resnet_v4": 0.5, "densenet_v5": 0.5},
        "E1 R_v6+D": {"resnet_v6": 0.5, "densenet_v5": 0.5},
        "E2 R_v4+R_v6+D": {"resnet_v4": 0.25, "resnet_v6": 0.25, "densenet_v5": 0.5},
    }
    rows = []
    for name, weights in recipes.items():
        scores = sum(weight * table[member] for member, weight in weights.items())
        metrics = _metrics(
            pd.DataFrame({"label": table["label"], "p_pneumonia": scores})
        )
        rows.append(
            {
                "ensemble": name,
                "n_members": len(weights),
                **metrics,
                "hsas_97": metrics["hsas"],
            }
        )
    candidates = pd.DataFrame(rows)
    candidates.to_csv(c2 / "results_c2_ensembles.csv", index=False)
    config = json.loads((c2 / "resolved_config.json").read_text())
    decision = c2_upstream_gate(candidates, config["run_mode"] == "full")
    (c2 / "c2_gate_decision.json").write_text(json.dumps(decision, indent=2))
    return decision


def score_benchmark(run: Path, data_root: Path) -> pd.DataFrame:
    """Score a complete CNN/DeiT run using its immutable OOF lock.

    Args:
        run: Completed run directory with five checkpoints and threshold lock.
        data_root: Dataset root; first test-image access occurs inside this call.

    Returns:
        Group benchmark metrics saved beside image and group predictions.

    Raises:
        ValueError: Smoke, incomplete folds or C2; C2 needs ensemble evaluation.
    """
    resolved = json.loads((run / "resolved_config.json").read_text())
    if resolved["run_mode"] != "full" or resolved["folds_trained"] != list(range(5)):
        raise ValueError("Benchmark requires all five full folds")
    if resolved["experiment"] == "resnet18_v6":
        raise ValueError(
            "C2 is upstream-only; use its ensemble gate, not a single model test"
        )
    lock = LockedThreshold.load(run / "oof_threshold_lock.json")
    raw = pd.read_csv(run / "predictions_oof_images.csv")
    cv = validate_cv_manifest(pd.read_csv(run / "cv_manifest.csv"))
    if set(raw["fold"]) != set(range(5)) or set(raw["image_id"]) != set(
        cv.loc[cv["partition"].eq("development"), "image_id"]
    ):
        raise ValueError("Incomplete OOF coverage")
    with TemporaryDirectory() as temporary:
        verified = lock_threshold_from_oof(
            raw, Path(temporary) / "lock.json", lock.target
        )
    if lock != verified:
        raise ValueError("OOF lock no longer matches saved predictions")
    options = {name: resolved[name] for name in ResearchConfig.__dataclass_fields__}
    config = ResearchConfig(**options)
    paths = [run / f"{config.experiment}_fold{fold}.pth" for fold in range(5)]
    if not all(path.is_file() for path in paths):
        raise ValueError("Five checkpoints required before benchmark")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = build_test_dataloader(
        run / "cv_manifest.csv", data_root, DataConfig(batch_size=config.batch_size)
    )
    stack, reference = [], None
    for checkpoint in paths:
        model = build_research_model(replace(config, pretrained=False)).to(device)
        load_checkpoint(model, checkpoint, map_location=device)
        frame = (
            _predict(model, loader, device)
            .sort_values("image_id")
            .reset_index(drop=True)
        )
        if reference is not None and not frame[["image_id", "label"]].equals(
            reference[["image_id", "label"]]
        ):
            raise ValueError("Benchmark order or labels changed between checkpoints")
        reference = frame
        stack.append(frame["p_pneumonia"].to_numpy())
        del model
    reference["p_pneumonia"] = np.mean(stack, axis=0)
    reference.to_csv(run / "predictions_known_benchmark_images.csv", index=False)
    groups = aggregate_group_predictions(reference)
    groups["pred"] = lock.predict(groups["p_pneumonia"])
    groups.to_csv(run / "predictions_known_benchmark_groups.csv", index=False)
    metrics = pd.DataFrame([_metrics(groups, lock.threshold)])
    metrics.to_csv(run / "results_known_benchmark.csv", index=False)
    return metrics


def main() -> None:
    """Run a preset from the CLI, optionally scoring after the full OOF lock."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, required=True)
    parser.add_argument(
        "--manifest", type=Path, default=Path("artifacts/data/splits_protocol_b.csv")
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--b1-oof", type=Path)
    parser.add_argument("--dense-oof", type=Path)
    args = parser.parse_args()
    if args.benchmark and (args.smoke or args.preset == "c2"):
        parser.error("Smoke and C2 cannot request single-model benchmark scoring")
    run_five_fold(
        PRESETS[args.preset],
        args.manifest,
        args.data_root,
        args.output,
        smoke=args.smoke,
    )
    if args.preset == "c2" and not args.smoke:
        if not args.b1_oof or not args.dense_oof:
            parser.error("C2 trained; supply --b1-oof and --dense-oof for its gate")
        print(select_c2_from_oof(args.output, args.b1_oof, args.dense_oof))
    elif args.benchmark:
        print(score_benchmark(args.output, args.data_root))


if __name__ == "__main__":
    main()
