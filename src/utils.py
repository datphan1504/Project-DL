"""Shared random seed and model checkpoint utilities."""

import math
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch on CPU and available CUDA devices.

    Args:
        seed: Integer in the range supported by NumPy's global RNG.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    random.seed(seed)
    np.random.seed(seed)
    # PyTorch's manual_seed seeds the CPU and all CUDA devices.
    torch.manual_seed(seed)


def save_checkpoint(model: nn.Module, path: str | Path) -> None:
    """Save model weights, replacing any previous checkpoint atomically.

    Args:
        model: Model whose state dict will be saved.
        path: Destination checkpoint file.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        torch.save(model.state_dict(), pending)
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def load_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> None:
    """Restore checkpoint weights into an existing model.

    Args:
        model: Model with the same architecture as the saved state.
        path: Checkpoint written by save_checkpoint.
        map_location: Device on which to deserialize the weights.
    """
    state = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(state)


class EarlyStopping:
    """Track validation F1 and checkpoint each strictly better epoch."""

    def __init__(self, patience: int, checkpoint_path: str | Path) -> None:
        """Initialize independent state for one training run.

        Args:
            patience: Consecutive epochs without improvement before stopping.
            checkpoint_path: Destination for the best model weights.
        """
        if type(patience) is not int or patience < 1:
            raise ValueError("patience must be a positive integer.")
        self.patience = patience
        self.checkpoint_path = Path(checkpoint_path)
        self.best_score: float | None = None
        self.bad_epochs = 0

    def __call__(self, val_f1: float, model: nn.Module) -> bool:
        """Process one epoch and report whether training should stop.

        Args:
            val_f1: Finite validation F1 score for the current epoch.
            model: Model at the end of the current epoch.

        Returns:
            True once patience is exhausted.
        """
        if not math.isfinite(val_f1) or not 0 <= val_f1 <= 1:
            raise ValueError("val_f1 must be finite and in [0, 1].")
        if self.best_score is None or val_f1 > self.best_score:
            save_checkpoint(model, self.checkpoint_path)
            self.best_score = val_f1
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience
