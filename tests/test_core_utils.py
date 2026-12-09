import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.utils import EarlyStopping, load_checkpoint, set_seed


def test_seed_repeats_cpu_random_streams() -> None:
    set_seed(42)
    expected = (random.random(), np.random.random(), torch.rand(3))
    set_seed(42)
    assert random.random() == expected[0]
    assert np.random.random() == expected[1]
    assert torch.equal(torch.rand(3), expected[2])


def test_zero_f1_saves_first_epoch_and_ties_stop(tmp_path: Path) -> None:
    model = nn.Linear(2, 1)
    path = tmp_path / "checkpoints" / "best.pt"
    stop = EarlyStopping(patience=2, checkpoint_path=path)
    original = model.weight.detach().clone()

    assert not stop(0.0, model)
    with torch.no_grad():
        model.weight.add_(1)
    assert not stop(0.0, model)
    assert stop(0.0, model)

    restored = nn.Linear(2, 1)
    load_checkpoint(restored, path)
    assert torch.equal(restored.weight, original)

    assert not stop(0.5, model)
    load_checkpoint(restored, path)
    assert torch.equal(restored.weight, model.weight)
