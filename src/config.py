"""Typed YAML configuration for training runs."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import get_type_hints

import yaml

_DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "protocol_b.yaml"


@dataclass(frozen=True)
class Config:
    """Settings for data selection, model training, and evaluation."""

    protocol: str = "b"
    split_csv: str = "artifacts/data/holdout_protocol_b.csv"
    data_root: str = "../chest_xray"
    seed: int = 42
    fold: int = 0
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 0
    model: str = "simple_cnn"
    pretrained: bool = False
    freeze_backbone: bool = False
    epochs: int = 30
    learning_rate: float = 0.001
    optimizer: str = "adam"
    weight_decay: float = 0.0
    momentum: float = 0.9
    scheduler: str = "none"
    scheduler_step_size: int = 10
    scheduler_gamma: float = 0.1
    val_fraction: float = 0.15
    patience: int = 5
    checkpoint_path: str = "artifacts/baseline/protocol_b/best.pt"

    def __post_init__(self) -> None:
        for name, expected in get_type_hints(type(self)).items():
            value = getattr(self, name)
            if expected is float and type(value) is int:
                object.__setattr__(self, name, float(value))
            elif type(value) is not expected:
                raise ValueError(f"{name}: expected {expected.__name__}.")
            elif expected is str and not value.strip():
                raise ValueError(f"{name}: expected a nonempty string.")

        if self.protocol not in ("historical", "a", "b"):
            raise ValueError("protocol must be historical, a, or b.")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32).")
        for name in ("image_size", "batch_size", "epochs", "patience"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive.")
        for name in ("fold", "num_workers"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if self.optimizer not in ("adam", "sgd", "adamw"):
            raise ValueError("optimizer must be adam, sgd, or adamw.")
        if self.scheduler not in ("none", "step", "cosine"):
            raise ValueError("scheduler must be none, step, or cosine.")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative.")
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum must be in [0, 1).")
        if self.scheduler_step_size < 1:
            raise ValueError("scheduler_step_size must be positive.")
        if not 0 < self.scheduler_gamma <= 1:
            raise ValueError("scheduler_gamma must be in (0, 1].")
        if not 0 < self.val_fraction <= 0.5:
            raise ValueError("val_fraction must be in (0, 0.5].")


def load_config(path: str | Path = _DEFAULT_CONFIG) -> Config:
    """Load a training preset, defaulting to patient-level Protocol B.

    Args:
        path: YAML file containing a mapping of Config fields.

    Returns:
        Validated configuration.

    Raises:
        OSError: The file cannot be read.
        ValueError: The YAML is invalid, empty, or contains invalid settings.
    """
    path = Path(path)
    try:
        options = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error
    if options is None or options == {}:
        raise ValueError(f"{path}: configuration is empty.")
    if not isinstance(options, dict):
        raise ValueError(f"{path}: expected a YAML mapping.")
    try:
        return Config(**options)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{path}: {error}") from error
