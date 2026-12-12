"""Exercise the generated research notebook and provenance failure paths."""

import ast
import json
import runpy
from pathlib import Path

import matplotlib
import pandas as pd
import pytest
import torch

from src.splits import make_research_folds

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("mode", "expected_error"),
    [("invalid", ValueError), ("reproduce", FileNotFoundError), ("full", RuntimeError)],
)
def test_notebook_mode_guards(
    mode: str,
    expected_error: type[Exception],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit modes cannot silently fall back or train a full run on CPU.

    Args:
        mode: Requested execution mode.
        expected_error: Failure expected for an unsupported environment.
        tmp_path: Empty checkout fixture without frozen artifacts.
        monkeypatch: Environment and device override fixture.
    """
    matplotlib.use("Agg", force=True)
    monkeypatch.setenv("CXR_RUN_MODE", mode)
    monkeypatch.setenv("CXR_OUTPUT_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    (tmp_path / "src").mkdir()
    (tmp_path / "notebooks").mkdir()
    monkeypatch.chdir(tmp_path)
    generator = runpy.run_path(str(ROOT / "scripts/make_notebook_research_complete.py"))
    cells = [
        cell for cell in generator["build_notebook"]().cells if cell.cell_type == "code"
    ]
    namespace = {"__name__": "__main__"}
    exec(cells[0].source, namespace)
    with pytest.raises(expected_error):
        exec(cells[1].source, namespace)
    # Auto must still choose the safe CPU smoke branch with the missing bundle.
    namespace["RUN_MODE"] = "auto"
    exec(cells[1].source, namespace)
    assert namespace["MODE"] == "smoke"


def test_group_folds_cover_pool_and_reject_hash_leakage() -> None:
    """Every development image is held out once; duplicate hashes fail closed."""
    frame = pd.DataFrame(
        [
            {
                "split_original": "train" if index < 20 else "test",
                "class_id": index % 2,
                "group_id": f"g{index}",
                "sha256": f"hash{index}",
            }
            for index in range(24)
        ]
    )
    folds = make_research_folds(frame)
    held_out = [index for fold in folds for index in fold.index[fold["split"] == "val"]]
    assert sorted(held_out) == list(range(20))
    assert all(fold.loc[20:, "split"].eq("test").all() for fold in folds)
    frame.loc[20, "sha256"] = frame.loc[0, "sha256"]
    with pytest.raises(ValueError, match="leaks sha256"):
        make_research_folds(frame)


def test_generated_notebook_smoke_and_hash_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run every code cell through training, checkpoint reload and Grad-CAM.

    Args:
        tmp_path: Isolated destination for synthetic images and run outputs.
        monkeypatch: Environment and working-directory restoration fixture.
    """
    matplotlib.use("Agg", force=True)
    monkeypatch.setenv("CXR_RUN_MODE", "smoke")
    monkeypatch.setenv("CXR_OUTPUT_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.delenv("CXR_DATA_ROOT", raising=False)
    monkeypatch.chdir(ROOT)
    generator = runpy.run_path(str(ROOT / "scripts/make_notebook_research_complete.py"))
    notebook = generator["build_notebook"]()
    saved = json.loads(
        (ROOT / "notebooks/chest_xray_research_complete.ipynb").read_text("utf-8")
    )
    assert [cell["source"] for cell in notebook.cells] == [
        "".join(cell["source"]) for cell in saved["cells"]
    ]
    namespace = {"__name__": "__main__"}
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            # Check public notebook helpers retain complete type annotations.
            tree = ast.parse(cell.source)
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    assert node.returns is not None, node.name
                    assert all(arg.annotation for arg in node.args.args), node.name
            exec(compile(cell.source, f"research-cell-{index}", "exec"), namespace)
    output = tmp_path / "run"
    assert (output / "fig_gradcam_consensus.png").stat().st_size > 0
    assert len(pd.read_csv(output / "gradcam_member_predictions.csv")) >= 4
    assert len(list(output.rglob("*_fold0.pth"))) == 2
    assert (
        namespace["FINAL_THRESHOLD"] == namespace["LOCKED_THRESHOLD_BEFORE_BENCHMARK"]
    )

    # Verify the real validator with a complete synthetic bundle, then tamper it.
    prediction = output / "frozen.csv"
    pd.DataFrame(
        {"filename": ["a"], "class_id": [0], "group_id": ["a"], "p_pneumonia": [0.1]}
    ).to_csv(prediction, index=False)
    config = output / "config.json"
    config.write_text(
        json.dumps(
            {
                "model": "resnet18+densenet121",
                "threshold": 0.5,
                "primary_unit": "filename-derived group",
            }
        ),
        encoding="utf-8",
    )
    manifest = output / "frozen_input_manifest.csv"
    namespace.update(
        PROJECT_ROOT=output,
        FROZEN_REQUIRED=[prediction, config],
        FROZEN_RESNET_OOF=[prediction],
        FROZEN_DENSENET_OOF=[],
        FROZEN_RESNET_TEST=prediction,
        FROZEN_DENSENET_TEST=prediction,
        FROZEN_CONFIG=config,
        FROZEN_INPUT_MANIFEST=manifest,
    )
    pd.DataFrame(
        [
            {
                "path": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": namespace["file_sha256"](path),
            }
            for path in (prediction, config)
        ]
    ).to_csv(manifest, index=False)
    assert namespace["validate_frozen_bundle"]() == (True, [])
    prediction.write_text(prediction.read_text().replace("0.1", "0.2"))
    valid, issues = namespace["validate_frozen_bundle"]()
    assert not valid
    assert any("SHA-256" in issue for issue in issues)
    prediction.unlink()
    assert not namespace["validate_frozen_bundle"]()[0]
