"""Versioned model registry with SHA-256 verification of the frozen ensemble.

The registry knows the ten frozen checkpoints of the current release (``v2``:
the RES-06 retraining of the ResNet18 + DenseNet121 ensemble) and their
published checksums. A checkpoint is only
deserialized after its bytes match the registry, so a damaged download or a
checkpoint from another training run fails loudly instead of silently
changing predictions.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn

from src.provenance import sha256_file
from src.research import PRESETS, build_research_model
from src.utils import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
#: Frozen release served by the app; see scripts/final_evaluation.RELEASES.
RELEASE = "v2"
CONFIG_PATH = Path("artifacts/final/configs/final_model_config_v2.json")
FROZEN_INPUTS = Path("artifacts/final/provenance/frozen_input_manifest_v2.csv")
EXPLAINABILITY_DIR = Path("artifacts/final/explainability_v2")
MODEL_DIR_ENV = "CXR_MODEL_DIR"
ARCHITECTURES = {
    "resnet18_checkpoint": "resnet18",
    "densenet121_checkpoint": "densenet121",
}
RESEARCH_PRESET = {"resnet18": "b1", "densenet121": "v5"}


class CheckpointError(RuntimeError):
    """A checkpoint is missing, damaged or belongs to another model version."""


@dataclass(frozen=True)
class CheckpointSpec:
    """One registered ensemble member.

    Attributes:
        architecture: ``"resnet18"`` or ``"densenet121"``.
        fold: Cross-validation fold that produced the checkpoint.
        filename: Checkpoint file name, looked up in the model directories.
        sha256: Published lowercase SHA-256 of the checkpoint bytes.
        size_bytes: Published file size, checked before hashing.
    """

    architecture: str
    fold: int
    filename: str
    sha256: str
    size_bytes: int | None = None


@dataclass(frozen=True)
class FrozenModelConfig:
    """Frozen ensemble description and its locked operating threshold.

    Attributes:
        threshold: Pooled-OOF threshold; group probability ``>=`` is PNEUMONIA.
        aggregation: Member aggregation rule (equal probability mean).
        members: Registered checkpoints in a fixed order.
    """

    threshold: float
    aggregation: str
    members: tuple[CheckpointSpec, ...]


def load_registry(
    root: str | Path = ROOT,
    config_path: str | Path = CONFIG_PATH,
    manifest_path: str | Path = FROZEN_INPUTS,
) -> FrozenModelConfig:
    """Read the frozen config and the published checkpoint checksums.

    Args:
        root: Repository root that relative paths resolve against.
        config_path: ``final_model_config.json``.
        manifest_path: Frozen-input manifest listing checkpoint SHA-256 values.

    Returns:
        Frozen configuration with the ten registered ensemble members.

    Raises:
        ValueError: The config or manifest is malformed or incomplete.
    """
    root = Path(root)
    with (root / config_path).open(encoding="utf-8") as handle:
        config = json.load(handle)
    threshold = float(config["threshold"])
    if not 0 < threshold < 1:
        raise ValueError(f"{config_path}: threshold must lie in (0, 1).")
    if config.get("aggregation") != "equal probability mean":
        raise ValueError(f"{config_path}: unsupported aggregation.")

    members = []
    with (root / manifest_path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            architecture = ARCHITECTURES.get(row["role"])
            if architecture is None:
                continue
            name = Path(row["path"]).name
            members.append(
                CheckpointSpec(
                    architecture=architecture,
                    fold=int(name.rsplit("fold", 1)[1].split(".")[0]),
                    filename=name,
                    sha256=row["sha256"].lower(),
                    size_bytes=(
                        int(row["size_bytes"]) if row.get("size_bytes") else None
                    ),
                )
            )
    counts = {
        arch: sum(m.architecture == arch for m in members) for arch in RESEARCH_PRESET
    }
    if counts != {"resnet18": 5, "densenet121": 5}:
        raise ValueError(f"{manifest_path}: expected 5+5 checkpoints, got {counts}.")
    members.sort(key=lambda m: (m.architecture != "resnet18", m.fold))
    return FrozenModelConfig(threshold, config["aggregation"], tuple(members))


def model_directories(
    root: str | Path = ROOT, model_dir: str | Path | None = None
) -> list[Path]:
    """List checkpoint directories in lookup order.

    Args:
        root: Repository root holding the git-ignored ``models/`` directory.
        model_dir: Explicit directory; defaults to ``$CXR_MODEL_DIR``.

    Returns:
        Explicit/environment directory first, then ``models/`` and the
        historical ``notebooks/results_v4|v5`` locations. A file found there
        is still rejected unless its SHA-256 matches the current release.
    """
    explicit = model_dir or os.environ.get(MODEL_DIR_ENV)
    dirs = [Path(explicit)] if explicit else []
    return dirs + [
        Path(root) / "models",
        Path(root) / "notebooks/results_v4",
        Path(root) / "notebooks/results_v5",
    ]


def find_checkpoint(spec: CheckpointSpec, directories: list[Path]) -> Path | None:
    """Return the first existing file named like the spec, if any."""
    for directory in directories:
        candidate = directory / spec.filename
        if candidate.is_file():
            return candidate
    return None


def verify_checkpoint(spec: CheckpointSpec, path: str | Path) -> None:
    """Check a checkpoint's size and SHA-256 against the registry.

    Args:
        spec: Registered member.
        path: Checkpoint file on disk.

    Raises:
        CheckpointError: The file is absent, truncated, damaged or a
            different version than the registered one.
    """
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"{spec.filename}: checkpoint not found at {path}.")
    size = path.stat().st_size
    if spec.size_bytes is not None and size != spec.size_bytes:
        raise CheckpointError(
            f"{spec.filename}: size {size} bytes, registry expects "
            f"{spec.size_bytes}; the file is truncated or a different version."
        )
    actual = sha256_file(path)
    if actual != spec.sha256:
        raise CheckpointError(
            f"{spec.filename}: SHA-256 mismatch (expected {spec.sha256}, "
            f"got {actual}); the file is damaged or a different model version."
        )


def build_member(architecture: str) -> nn.Module:
    """Build the research architecture of a member without downloading weights."""
    preset = replace(PRESETS[RESEARCH_PRESET[architecture]], pretrained=False)
    return build_research_model(preset)


def load_member(
    spec: CheckpointSpec, path: str | Path, device: torch.device | str = "cpu"
) -> nn.Module:
    """Verify, then restore one ensemble member in evaluation mode.

    Args:
        spec: Registered member.
        path: Checkpoint file.
        device: Target device.

    Returns:
        Restored model on ``device`` in eval mode.

    Raises:
        CheckpointError: Verification failed or the weights do not fit the
            registered architecture.
    """
    verify_checkpoint(spec, path)
    model = build_member(spec.architecture)
    try:
        load_checkpoint(model, path)
    except (RuntimeError, OSError, ValueError) as error:
        raise CheckpointError(
            f"{spec.filename}: cannot restore {spec.architecture} weights: {error}"
        ) from error
    return model.to(device).eval()
