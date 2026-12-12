"""Protect paired inference, cohort rank instability and frozen RES-04 replay."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.audit_res04 import audit
from src.evaluation.ensemble import (
    oracle_frontier,
    paired_specificity,
    percentile_rank,
)

ROOT = Path(__file__).resolve().parents[1]


def test_rank_threshold_changes_under_pure_prevalence_shift() -> None:
    """Fixed class-conditional scores acquire different ranks as priors shift."""
    development = np.r_[np.full(30, 0.1), np.full(70, 0.9)]
    benchmark = np.r_[np.full(70, 0.1), np.full(30, 0.9)]
    assert not (percentile_rank(development)[:30] >= 0.3).any()
    assert (percentile_rank(benchmark)[:70] >= 0.3).all()
    assert np.all(development[:30] < 0.5)
    assert np.all(benchmark[:70] < 0.5)


def test_identical_predictions_have_no_paired_gain() -> None:
    """No discordances yield p=1 and an interval collapsed at zero."""
    result = paired_specificity(
        np.array([0, 0, 1]), np.array([0, 1, 1]), np.array([0, 1, 1])
    )
    assert result["mcnemar_exact_p"] == 1
    assert result["spec_ci_low"] == result["spec_ci_high"] == 0


def test_oracle_respects_ties_and_endpoints() -> None:
    """A tied NORMAL/positive pair cannot be separated by a threshold."""
    rows = oracle_frontier(np.array([0, 1]), np.array([0.5, 0.5]))
    assert rows[0]["fp"] == 1
    assert rows[1]["fp"] == 0
    assert rows[1]["fn"] == 1


@pytest.mark.parametrize("invalid", [np.array([]), np.array([np.nan])])
def test_rank_rejects_invalid_scores(invalid: np.ndarray) -> None:
    """Invalid scores must not become silent NaN ranks.

    Args:
        invalid: Invalid score vector.
    """
    with pytest.raises(ValueError):
        percentile_rank(invalid)


def test_paired_rejects_misalignment() -> None:
    """A missing group must fail before paired resampling."""
    with pytest.raises(ValueError):
        paired_specificity(np.array([0, 1]), np.array([0]), np.array([0, 1]))


def test_res04_replays_archived_predictions(tmp_path: Path) -> None:
    """Verify actual discordances, lock and diagnostic bound from saved scores.

    Args:
        tmp_path: Isolated directory for audit outputs.
    """
    assert not audit(ROOT, tmp_path)
    metrics = pd.read_csv(tmp_path / "ensemble_comparison.csv").set_index("candidate")
    assert metrics.loc["R+D", ["tn", "fp", "fn", "tp"]].tolist() == [185, 40, 1, 202]
    tests = pd.read_csv(tmp_path / "paired_tests.csv").set_index("baseline")
    assert tests.loc["R", "mcnemar_exact_p"] == pytest.approx(0.00048828125)
    assert tests.loc["D", "mcnemar_exact_p"] == pytest.approx(0.2890625)
    assert tests.loc["D", "spec_ci_low"] == pytest.approx(-1 / 225)
    assert tests.loc["D", "spec_ci_high"] == pytest.approx(10 / 225)
    added = tests.loc["R+D"].set_index("variant")
    assert added.loc["R+D+T", "broken_by_variant"] == 9
    assert added.loc["R+D rank", "broken_by_variant"] == 37
    frontier = pd.read_csv(tmp_path / "oracle_frontier.csv").set_index("fn_budget")
    assert frontier.loc[6, "fp"] == 22
    status = json.loads((tmp_path / "artifact_status.json").read_text())
    assert status["locked_threshold"] == pytest.approx(0.5872680097818375)
    assert not status["complete"]
    assert not status["oracle_used_for_selection"]
