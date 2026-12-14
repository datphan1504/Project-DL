"""Tests verifying Phase 2A-2C audit reports and CSV/link consistency."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
RESULTS_V4 = ROOT / "notebooks" / "results_v4"
FINAL_XAI = ROOT / "artifacts" / "final" / "explainability"

EXPECTED_REPORTS = (
    "README.md",
    "prior_shift_report.md",
    "phase2a_revised_report.md",
    "phase2c_representation_audit.md",
    "calibration_audit_report.md",
)


@pytest.mark.parametrize("filename", EXPECTED_REPORTS)
def test_audit_reports_exist_and_have_valid_relative_links(filename: str) -> None:
    """Every XAI-05 report exists, is non-empty, and has no broken local links."""
    report_path = REPORTS / filename
    assert report_path.is_file()
    content = report_path.read_text(encoding="utf-8")
    assert len(content.strip()) > 100

    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", content):
        target = match.group(1).split("#", 1)[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        resolved = (report_path.parent / target).resolve()
        assert resolved.exists(), f"Broken link {target!r} in {report_path}"


def test_audit_reports_align_with_experimental_csv_artifacts() -> None:
    """Key numbers cited in Phase 2A-2C reports match committed CSV tables."""
    readme_text = (REPORTS / "README.md").read_text(encoding="utf-8")
    for linked in EXPECTED_REPORTS[1:]:
        assert linked in readme_text

    assumptions = pd.read_csv(
        RESULTS_V4 / "results_label_shift_assumptions.csv"
    ).set_index("experiment")
    assert float(assumptions.loc["stretch_manh", "ks_normal"]) == pytest.approx(
        0.604, abs=0.002
    )
    assert float(assumptions.loc["stretch_manh", "ks_pneumonia"]) == pytest.approx(
        0.200, abs=0.002
    )

    domain_models = pd.read_csv(RESULTS_V4 / "results_multivariable_domain_models.csv")
    normal_logistic = domain_models[
        (domain_models["target"] == "domain")
        & (domain_models["class"] == "NORMAL")
        & (domain_models["model"] == "logistic")
    ]
    assert float(normal_logistic["auc_oof"].iloc[0]) == pytest.approx(1.0000, abs=1e-4)

    gradcam_cases = pd.read_csv(FINAL_XAI / "gradcam_case_manifest.csv")
    assert set(gradcam_cases["category"]) == {"TN", "FP", "FN", "TP"}
    assert float(gradcam_cases["threshold"].iloc[0]) == pytest.approx(
        0.587268, abs=1e-6
    )
