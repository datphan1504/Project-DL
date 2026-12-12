"""Exercise source-only intervention gates and archived RES-03 evidence."""

import ast
import json
import runpy
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.audit_res03 import audit
from scripts.c3_xrv_verifier import load_development_manifest
from src.evaluation.ablations import (
    c3_source_gate,
    development_rows,
    heldout_cascade,
    stage_b_epoch,
)

ROOT = Path(__file__).resolve().parents[1]


def test_c3_consumes_project_data03_manifest() -> None:
    """Native string folds become integers and benchmark rows stay excluded."""
    frame = load_development_manifest(ROOT / "artifacts/data/splits_protocol_b.csv")
    assert set(frame["fold"]) == set(range(5))
    assert frame["partition"].eq("development").all()
    assert not frame["path"].str.startswith("test/").any()


def test_stage_b_generator_runs_without_reference_repository(tmp_path: Path) -> None:
    """Generate from local imported evidence without relying on a sibling checkout.

    Args:
        tmp_path: Independent Project-DL copy for generation.
    """
    for relative in [
        "scripts/make_notebook_stage_b.py",
        "notebooks/legacy/model-improvement-pneumonia.ipynb",
    ]:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    runpy.run_path(str(tmp_path / "scripts/make_notebook_stage_b.py"))
    notebook = json.loads(
        (tmp_path / "notebooks/stage_b_hard_negative.ipynb").read_text(encoding="utf-8")
    )
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), feature_version=(3, 10))


def test_development_filter_before_image_access() -> None:
    """Exclude benchmark paths and reject groups shared with development."""
    manifest = pd.DataFrame(
        {
            "group_id": ["a", "b", "test"],
            "split": ["train", "val", "test"],
            "path": ["train/a.jpeg", "val/b.jpeg", "test/secret.jpeg"],
        }
    )
    assert development_rows(manifest)["group_id"].tolist() == ["a", "b"]
    manifest.loc[2, "group_id"] = "a"
    with pytest.raises(ValueError):
        development_rows(manifest)


def test_cascade_uses_each_fold_gate_and_requires_scores() -> None:
    """A group below its fold gate must not be promoted by a pooled gate."""
    stage_one = np.array([0.3, 0.3, 0.8, 0.8])
    verifier = np.array([np.nan, 0.9, 0.2, 0.4])
    folds = np.array([0, 1, 0, 1])
    scores, gates = heldout_cascade(stage_one, verifier, folds, {0: 0.4, 1: 0.2})
    assert scores == pytest.approx([0.375, 0.95, 0.6, 0.7])
    assert gates.tolist() == [0.4, 0.2, 0.4, 0.2]
    verifier[1] = np.nan
    with pytest.raises(ValueError, match="verifier score"):
        heldout_cascade(stage_one, verifier, folds, {0: 0.4, 1: 0.2})


def candidates() -> pd.DataFrame:
    """Return a source baseline, two single encoders and a dual encoder.

    Returns:
        Complete synthetic OOF candidate summary.
    """
    return pd.DataFrame(
        {
            "verifier": ["R+D (Stage 1)", "V1_all", "V2_rsna", "V3_dual"],
            "specificity": [0.90, 0.902, 0.899, 0.99],
            "sensitivity": [0.971] * 4,
            "hsas_97": [0.85, 0.851, 0.852, 0.99],
            "threshold": [0.5] * 4,
        }
    )


def test_dual_gain_does_not_open_source_gate() -> None:
    """A dual encoder gain cannot substitute for preregistered V1/V2 evidence."""
    decision = c3_source_gate(candidates(), full_oof=True)
    assert decision["reason"] == "insufficient_source_gain"
    assert not decision["open_benchmark"]


@pytest.mark.parametrize("full_oof", [False, True])
def test_source_gain_requires_complete_oof(full_oof: bool) -> None:
    """Passing source gain proposes fine-tuning only with complete source OOF.

    Args:
        full_oof: Whether five-fold predictions have been verified.
    """
    table = candidates()
    table.loc[1, "specificity"] = 0.91
    decision = c3_source_gate(table, full_oof)
    assert decision["go_partial_finetune"] is full_oof
    assert not decision["open_benchmark"]
    table.loc[1, "sensitivity"] = 0.96
    assert not c3_source_gate(table, True)["go_partial_finetune"]


@pytest.mark.parametrize("invalid", ["nan", "duplicate", "missing"])
def test_invalid_gate_evidence_raises(invalid: str) -> None:
    """Incomplete or non-finite gate evidence must not silently pass.

    Args:
        invalid: Invalid source summary variant.
    """
    table = candidates()
    if invalid == "nan":
        table.loc[1, "hsas_97"] = float("nan")
    elif invalid == "duplicate":
        table.loc[1, "verifier"] = "V2_rsna"
    else:
        table = table.iloc[:-1]
    with pytest.raises(ValueError):
        c3_source_gate(table, True)


def test_stage_b_preserves_historical_nll_tie_break() -> None:
    """A single-FP specificity gain within .005 cannot override worse NLL."""
    table = pd.DataFrame(
        {
            "epoch": [0, 1, 2],
            "specificity": [0.99, 0.994, 0.994],
            "nll": [0.05, 0.1, 0.05],
        }
    )
    assert stage_b_epoch(table) == 0
    table.loc[2, "nll"] = 0.04
    assert stage_b_epoch(table) == 2
    with pytest.raises(ValueError):
        stage_b_epoch(table.iloc[1:])


def test_archived_res03_evidence(tmp_path: Path) -> None:
    """Recompute 2x2 counts and Stage B selection without reading C3 benchmark.

    Args:
        tmp_path: Isolated audit output directory.
    """
    assert not audit(ROOT, tmp_path)
    effects = json.loads((tmp_path / "factorial_effects.json").read_text())
    assert effects["joint_fp_delta"] == -22
    assert effects["resize_at_light_fp_delta"] == -15
    assert effects["resize_at_strong_fp_delta"] == -21
    selected = pd.read_csv(tmp_path / "stage_b_selection.csv")
    assert selected["selected_epoch"].tolist() == [0] * 5
    assert selected["max_abs_oof_difference"].max() < 1e-12
    decision = json.loads((tmp_path / "c3_gate_decision.json").read_text())
    assert not decision["historical_summary_passes_gain"]
    assert not decision["open_benchmark"]
    status = json.loads((tmp_path / "artifact_status.json").read_text())
    assert not any(
        "benchmark" in path for path in status["input_sha256"] if "c3" in path
    )
