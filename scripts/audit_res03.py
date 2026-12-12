"""Recompute RES-03 factorial and null-study evidence without opening C3 benchmark."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.ablations import c3_source_gate, stage_b_epoch  # noqa: E402
from src.evaluation.research import align_oof_members  # noqa: E402


def audit(root: Path, output: Path) -> bool:
    """Export hashed evidence and distinguish summaries from raw OOF verification.

    Args:
        root: Repository containing archived notebook results.
        output: Destination for derived audit artifacts.

    Returns:
        Whether all raw evidence needed for full verification is available.
    """
    output.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}

    def read(relative: str) -> pd.DataFrame:
        path = root / relative
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path)

    factorial = read("notebooks/results_v4/results_factorial_resize.csv")
    cells = factorial[factorial["unit"] == "filename_group"].copy()
    expected = {
        "resnet18": ("letterbox", "nhe"),
        "stretch_nhe": ("stretch", "nhe"),
        "augment_manh": ("letterbox", "manh"),
        "stretch_manh": ("stretch", "manh"),
    }
    if len(cells) != 4 or set(cells["experiment"]) != set(expected):
        raise ValueError("Expected exactly four group-level factorial cells")
    members = {}
    for row in cells.itertuples():
        if (row.resize, row.aug) != expected[row.experiment]:
            raise ValueError("Factorial cell mislabeled")
        members[row.experiment] = read(
            "notebooks/results_v4/"
            f"predictions_known_benchmark_{row.experiment}_groups.csv"
        )
    aligned = align_oof_members(members)
    for row in cells.itertuples():
        predicted = aligned[row.experiment] >= row.threshold
        normal = aligned["label"] == 0
        counts = [
            int((~predicted & normal).sum()),
            int((predicted & normal).sum()),
            int((~predicted & ~normal).sum()),
            int((predicted & ~normal).sum()),
        ]
        if counts != [row.test_tn, row.test_fp, row.test_fn, row.test_tp]:
            raise ValueError("Factorial counts disagree with frozen predictions")
    cells.to_csv(output / "factorial_cells.csv", index=False)
    fp = cells.set_index("experiment")["test_fp"]
    effects = {
        "resize_at_light_fp_delta": int(fp.stretch_nhe - fp.resnet18),
        "resize_at_strong_fp_delta": int(fp.stretch_manh - fp.augment_manh),
        "augmentation_at_letterbox_fp_delta": int(fp.augment_manh - fp.resnet18),
        "augmentation_at_stretch_fp_delta": int(fp.stretch_manh - fp.stretch_nhe),
        "joint_fp_delta": int(fp.stretch_manh - fp.resnet18),
        "interaction_fp_delta": int(
            fp.stretch_manh - fp.augment_manh - fp.stretch_nhe + fp.resnet18
        ),
        "architecture": "ResNet18 in all four cells",
        "scope": "exploratory known benchmark; cell-specific frozen OOF thresholds",
    }
    (output / "factorial_effects.json").write_text(
        json.dumps(effects, indent=2), encoding="utf-8"
    )
    source = read("notebooks/results_v5/predictions_oof_densenet121_robust_groups.csv")
    hn = read("notebooks/results_stage_b/predictions_oof_densenet_hn2_groups.csv")
    paired = align_oof_members({"source": source, "stage_b": hn})
    if set(hn["fold"]) != set(range(5)):
        raise ValueError("Stage B requires all five held-out folds")
    source_folds = source.set_index("group_id")["fold"].sort_index()
    hn_folds = hn.set_index("group_id")["fold"].sort_index()
    if not source_folds.equals(hn_folds):
        raise ValueError("Stage B and source fold assignments differ")
    delta = float(np.abs(paired["source"] - paired["stage_b"]).max())
    selections = []
    for fold in range(5):
        history = read(
            f"notebooks/results_stage_b/epoch_history_densenet_hn2_fold{fold}.csv"
        )
        if history["epoch"].tolist() != [0, 1, 2, 3]:
            raise ValueError("Incomplete Stage B fine-tuning history")
        hard = read(f"notebooks/results_stage_b/hard_negative_groups_fold{fold}.csv")
        training = set(hn.loc[(hn["fold"] != fold) & (hn["label"] == 0), "group_id"])
        if (
            hard["group_id"].duplicated().any()
            or set(hard["group_id"]) != training
            or not (hard["label"] == 0).all()
            or not hard["hard_normal"].isin([True, False]).all()
        ):
            raise ValueError(
                "Hard negatives must cover only this fold's training normals"
            )
        selected = stage_b_epoch(history)
        selections.append(
            {
                "fold": fold,
                "selected_epoch": selected,
                "kept_original": selected == 0,
                "training_normals": len(hard),
                "hard_normals": int(hard["hard_normal"].sum()),
                "max_abs_oof_difference": delta,
            }
        )
    pd.DataFrame(selections).to_csv(output / "stage_b_selection.csv", index=False)
    table = read("notebooks/results_c3/results_c3_frozen_verifiers.csv")
    read("notebooks/results_c3/results_c3_gates.csv")
    manifest_path = root / "notebooks/results_c3/feature_manifest.json"
    hashes[str(manifest_path.relative_to(root))] = hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()
    provenance = json.loads(manifest_path.read_text(encoding="utf-8"))
    if provenance.get("benchmark_loaded") is not False:
        raise ValueError("Archived C3 run does not attest benchmark isolation")
    decision = c3_source_gate(table, full_oof=False)
    historical = c3_source_gate(table, full_oof=True)
    decision["historical_summary_passes_gain"] = historical["go_partial_finetune"]
    decision["historical_summary_reason"] = historical["reason"]
    decision["evidence"] = "archived_summary_only; no raw C3 verifier OOF provided"
    (output / "c3_gate_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    issues = [
        "C3 raw fold-level verifier predictions unavailable; summary gate only",
        "ResNet18 factorial raw five-fold OOF unavailable; "
        "thresholds checked from archived summary",
    ]
    status = {
        "complete": False,
        "issues": issues,
        "input_sha256": hashes,
        "stage_b_kept_original_folds": sum(r["kept_original"] for r in selections),
        "stage_b_max_abs_oof_difference": delta,
        "c3_benchmark_opened_by_audit": False,
        "historical_c3_metrics": "pre-fix cascade; not recomputed by this audit",
    }
    (output / "artifact_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(json.dumps(effects, indent=2))
    print(f"Stage B: {status['stage_b_kept_original_folds']}/5 kept epoch zero")
    print(f"C3 archived gain gate: {historical['reason']}; benchmark stays closed")
    return False


def main() -> None:
    """Parse audit arguments and optionally enforce raw evidence completeness."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/research/res03"))
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if not audit(args.root.resolve(), args.output) and args.strict:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
