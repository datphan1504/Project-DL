import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from src import train
from src.config import load_config
from src.data.cxr_dataset import Sample
from src.evaluate import Metrics, evaluate
from src.evaluate import main as evaluate_main


def _images_and_manifest(root: Path) -> Path:
    root.mkdir()
    rows = []
    for label in (0, 1):
        for index in range(10):
            image_id = f"{label}-{index}"
            image_path = f"{image_id}.png"
            Image.new("L", (8, 8), 110 * label + index).save(root / image_path)
            rows.append(
                {
                    "image_id": image_id,
                    "relative_path": image_path,
                    "label": label,
                    "group_id": f"{label}-{index // 2}",
                    "original_split": "test" if index >= 8 else "train",
                }
            )
    path = root / "original.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.mark.parametrize(
    ("protocol", "optimizer", "scheduler"),
    [("a", "sgd", "step"), ("b", "adamw", "cosine")],
)
def test_training_and_standalone_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    protocol: str,
    optimizer: str,
    scheduler: str,
) -> None:
    root = tmp_path / "images"
    source = _images_and_manifest(root)
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "protocol": protocol,
                "optimizer": optimizer,
                "scheduler": scheduler,
                "scheduler_step_size": 1,
                "checkpoint_path": "checkpoints/best.pt",
                "batch_size": 16,
                "image_size": 8,
                "epochs": 2,
                "val_fraction": 0.25,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "src.train",
            "--config",
            str(config),
            "--root-dir",
            str(root),
            "--manifest",
            str(source),
            "--device",
            "cpu",
        ],
    )

    epoch_weights: list[torch.Tensor] = []

    def controlled_validation(
        model: nn.Module,
        loader: DataLoader[Sample],
        device: torch.device,
        *,
        predictions_path: Path | None = None,
    ) -> Metrics:
        weight = next(model.parameters()).detach().clone()
        if predictions_path is not None:
            assert not torch.equal(epoch_weights[0], epoch_weights[1])
            torch.testing.assert_close(weight, epoch_weights[0])
            return evaluate(model, loader, device, predictions_path=predictions_path)
        epoch_weights.append(weight)
        metrics = evaluate(model, loader, device)
        metrics["f1"] = 1.0 if len(epoch_weights) == 1 else 0.0
        return metrics

    monkeypatch.setattr(train, "evaluate", controlled_validation)
    train.main()
    (summary_path,) = Path("outputs/logs").glob("*_summary.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["best_epoch"] == 1
    assert summary["best_val_f1"] == 1
    assert summary["protocol"] == protocol
    assert Path(summary["checkpoint"]).is_file()
    split = pd.read_csv(summary["manifest"])
    if protocol == "b":
        assert split.groupby("group_id")["split"].nunique().max() == 1
    predictions = pd.read_csv(summary["predictions"])
    assert set(predictions["image_id"]) == set(
        split.loc[split["split"] == "test", "image_id"]
    )
    history = pd.read_csv(summary["epochs"])
    assert history["learning_rate"].iloc[1] < history["learning_rate"].iloc[0]

    capsys.readouterr()
    monkeypatch.setattr(
        sys,
        "argv",
        ["src.evaluate", "--config", summary["config"], "--device", "cpu"],
    )
    evaluate_main()
    assert json.loads(capsys.readouterr().out) == summary["test"]


@pytest.mark.parametrize("epochs", [1, 2])
def test_train_end_to_end_on_cpu(tmp_path: Path, epochs: int) -> None:
    root = tmp_path / "images"
    source = _images_and_manifest(root)
    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "data_root": str(root),
                "model": "simple_cnn",
                "checkpoint_path": str(tmp_path / "checkpoints" / "best.pt"),
                "batch_size": 4,
                "image_size": 8,
                "epochs": epochs,
                "val_fraction": 0.25,
            }
        ),
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert (config.model, config.epochs) == ("simple_cnn", epochs)

    summary_path = train.train(
        config, tmp_path / "logs", torch.device("cpu"), manifest=source
    )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    history = pd.read_csv(summary["epochs"], float_precision="round_trip")
    assert history["epoch"].tolist() == list(range(1, epochs + 1))
    best = history.loc[history["val_f1"].idxmax()]
    assert summary["best_epoch"] == best["epoch"]
    assert summary["best_val_f1"] == best["val_f1"]
    assert Path(summary["checkpoint"]).is_file()
    test = summary["test"]
    assert sum(map(sum, test["confusion_matrix"])) == 4
    assert len(pd.read_csv(summary["predictions"])) == 4
