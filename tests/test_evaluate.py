import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import evaluate


@pytest.mark.parametrize(
    ("predicted", "accuracy", "precision", "recall", "f1", "matrix"),
    [
        pytest.param(
            [0, 1, 0, 0, 1],
            1.0,
            1.0,
            1.0,
            1.0,
            [[3, 0], [0, 2]],
            id="perfect",
        ),
        pytest.param(
            [0, 0, 0, 0, 0],
            0.6,
            0.0,
            0.0,
            0.0,
            [[3, 0], [2, 0]],
            id="all-normal",
        ),
        pytest.param(
            [1, 1, 1, 1, 1],
            0.4,
            0.4,
            1.0,
            4 / 7,
            [[0, 3], [0, 2]],
            id="all-pneumonia",
        ),
        pytest.param(
            [0, 0, 1, 1, 1],
            0.4,
            1 / 3,
            0.5,
            0.4,
            [[1, 2], [1, 1]],
            id="mixed-errors",
        ),
    ],
)
def test_metrics_use_all_batches_and_positive_class(
    predicted: list[int],
    accuracy: float,
    precision: float,
    recall: float,
    f1: float,
    matrix: list[list[int]],
) -> None:
    logits = nn.functional.one_hot(torch.tensor(predicted), num_classes=2).float()
    labels = torch.tensor([0, 1, 0, 0, 1])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)

    metrics = evaluate(nn.Identity(), loader)

    assert metrics["accuracy"] == pytest.approx(accuracy)
    assert metrics["precision"] == pytest.approx(precision)
    assert metrics["recall"] == pytest.approx(recall)
    assert metrics["f1"] == pytest.approx(f1)
    assert metrics["confusion_matrix"] == matrix


def test_empty_loader_reports_clear_error() -> None:
    empty = DataLoader(
        TensorDataset(torch.empty(0, 2), torch.empty(0, dtype=torch.long))
    )
    with pytest.raises(ValueError, match="empty DataLoader"):
        evaluate(nn.Identity(), empty)
