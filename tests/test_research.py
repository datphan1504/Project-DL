"""Five-fold exports and the benchmark boundary in the Project-DL pipeline."""

import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

from src import research
from src.evaluation.research import c2_upstream_gate
from src.research import PRESETS, run_five_fold, score_benchmark, validate_cv_manifest


def _manifest(root: Path) -> pd.DataFrame:
    rows = []
    for fold in range(5):
        for label in [0, 1]:
            relative = f"train/{fold}_{label}.jpeg"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (12, 8), 40 + label * 150).save(path)
            rows.append(
                {
                    "image_id": f"image{fold}_{label}",
                    "relative_path": relative,
                    "label": label,
                    "group_id": f"group{fold}_{label}",
                    "partition": "development",
                    "fold": fold,
                }
            )
    rows.append(
        {
            "image_id": "never_open",
            "relative_path": "test/missing.jpeg",
            "label": 0,
            "group_id": "held_out",
            "partition": "test",
            "fold": np.nan,
        }
    )
    return pd.DataFrame(rows)


def test_cv_snapshot_is_compatible_with_canonical_data_api(tmp_path: Path) -> None:
    """Round-trip CV folds without turning integer IDs into strings like 0.0.

    Args:
        tmp_path: Temporary image root.
    """
    frame = validate_cv_manifest(_manifest(tmp_path))
    path = tmp_path / "cv.csv"
    frame.to_csv(path, index=False)
    assert ",development,0\n" in path.read_text()
    validate_cv_manifest(pd.read_csv(path))


@pytest.mark.parametrize("failure", ["missing_fold", "leak", "duplicate", "test_fold"])
def test_invalid_cv_fails_before_images(tmp_path: Path, failure: str) -> None:
    """Reject incomplete assignments and leakage in metadata.

    Args:
        tmp_path: Temporary fixture root.
        failure: Invalid manifest variant.
    """
    frame = _manifest(tmp_path)
    if failure == "missing_fold":
        frame = frame[frame["fold"] != 4]
    elif failure == "leak":
        frame.loc[2, "group_id"] = frame.loc[0, "group_id"]
    elif failure == "duplicate":
        frame.loc[2, "image_id"] = frame.loc[0, "image_id"]
    else:
        frame.loc[frame["partition"].eq("test"), "fold"] = 0
    with pytest.raises(ValueError):
        validate_cv_manifest(frame)


def test_smoke_trains_and_exports_without_test_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the real loop with a tiny model; the test path deliberately is absent.

    Args:
        tmp_path: Isolated images and output directory.
        monkeypatch: Replace pretrained construction with an offline classifier.
    """
    torch.set_num_threads(1)
    frame = _manifest(tmp_path)
    path = tmp_path / "manifest.csv"
    frame.to_csv(path, index=False)
    monkeypatch.setattr(
        research,
        "build_research_model",
        lambda config: nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2)
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Test loader constructed before full OOF lock")

    monkeypatch.setattr(research, "build_test_dataloader", forbidden)
    output = tmp_path / "smoke"
    config = replace(PRESETS["v5"], num_workers=0, pretrained=False, batch_size=4)
    run_five_fold(config, path, tmp_path, output, smoke=True)
    assert (output / "epoch_history_densenet121_robust_fold0.csv").exists()
    pooled = pd.read_csv(output / "predictions_oof_densenet121_robust_groups.csv")
    assert len(pooled) == 2
    assert set(pooled["fold"]) == {0}
    assert not (output / "oof_threshold_lock.json").exists()
    with pytest.raises(ValueError, match="five full folds"):
        score_benchmark(output, tmp_path)


def test_archived_c2_gate_keeps_e0_and_smoke_cannot_open() -> None:
    """Reproduce the real archived upstream decision with the new gate."""
    root = Path(__file__).resolve().parents[1]
    candidates = pd.read_csv(root / "notebooks/results_c2_v6/results_c2_ensembles.csv")
    decision = c2_upstream_gate(candidates, True)
    assert decision["winner"] == "E0 R_v4+D"
    assert not decision["open_benchmark"]
    candidates.loc[1, "specificity"] = 1.0
    assert c2_upstream_gate(candidates, True)["open_benchmark"]
    assert not c2_upstream_gate(candidates, False)["open_benchmark"]


def test_imported_predictions_reproduce_deit_finding(tmp_path: Path) -> None:
    """Compute the requested results from imported immutable reference CSVs.

    Args:
        tmp_path: Audit destination.
    """
    from scripts.audit_res02 import audit

    root = Path(__file__).resolve().parents[1]
    assert audit(root, tmp_path) is False
    comparison = pd.read_csv(tmp_path / "benchmark_comparison.csv").set_index("model")
    for model, auc in [
        ("resnet18_b1", 0.9779),
        ("densenet121", 0.9801),
        ("deit_small", 0.9789),
    ]:
        assert comparison.loc[model, "auc"] == pytest.approx(auc, abs=0.00005)
    assert comparison.loc["deit_small", "specificity"] == pytest.approx(148 / 225)
    assert comparison.loc["deit_small", "fp"] == 77
    assert comparison.loc["densenet121", "fp"] == 44


def test_notebook_entry_points_are_local_and_c2_has_no_benchmark(
    tmp_path: Path,
) -> None:
    """Notebook code imports Project-DL and parses without the reference repo.

    Args:
        tmp_path: Notebook destination.
    """
    from scripts.research_notebook import make_notebook

    for preset in PRESETS:
        path = make_notebook(preset, tmp_path / f"{preset}.ipynb")
        notebook = json.loads(path.read_text())
        sources = [
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
        ]
        for source in sources:
            ast.parse(source)
        assert "Project-DL" in sources[0]
        assert "chest-xray-pneumonia-detection" not in "".join(sources)
        if preset == "c2":
            assert "score_benchmark" not in "".join(sources)
