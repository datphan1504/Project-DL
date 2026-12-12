"""Audit saved RES-02 evidence without training or reading C2 benchmark data.

Run ``python scripts/audit_res02.py`` from the repository root. Use ``--strict``
to fail when historical raw OOF or epoch histories have not been restored.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.research import (  # noqa: E402
    c2_upstream_gate,
    pool_oof_runs,
    validate_group_predictions,
)

RUNS = {
    "resnet18_b1": ("results_v4", "stretch_manh"),
    "densenet121": ("results_v5", "densenet121_robust"),
    "deit_small": ("results_v6", "deit_small"),
    "resnet18_c2": ("results_c2_v6", "resnet18_v6"),
}


def audit(root: Path, output: Path) -> bool:
    """Write artifact inventory, benchmark comparison and archived gate evidence.

    Args:
        root: Repository root containing notebooks/results_*.
        output: Destination for the audit artifacts.

    Returns:
        Whether all required historical artifacts are available and valid.
    """
    output.mkdir(parents=True, exist_ok=True)
    issues, inventory, comparison, provenance = [], [], [], {}

    def record(path: Path) -> None:
        provenance[str(path.relative_to(root))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

    for model, (directory, experiment) in RUNS.items():
        folder = root / "notebooks" / directory
        for name in ["environment.json", "resolved_config.json"]:
            path = folder / name
            if not path.exists():
                issues.append(f"{model}: missing {name}")
                continue
            record(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            if name == "environment.json":
                if data.get("device_name") != "Tesla T4":
                    issues.append(f"{model}: expected recorded Tesla T4 environment")
            elif data.get("n_folds") != 5 or data.get("run_mode") != "full":
                issues.append(f"{model}: expected full five-fold config")
        histories = []
        for fold in range(5):
            path = folder / f"epoch_history_{experiment}_fold{fold}.csv"
            if path.exists():
                frame = pd.read_csv(path)
                if (
                    frame.empty
                    or "epoch" not in frame
                    or frame["epoch"].duplicated().any()
                ):
                    issues.append(f"{model}: invalid history fold {fold}")
                else:
                    histories.append(fold)
                record(path)
            else:
                issues.append(f"{model}: missing epoch history fold {fold}")
        pooled_path = folder / f"predictions_oof_{experiment}_groups.csv"
        oof_available = False
        if pooled_path.exists():
            pooled = pd.read_csv(pooled_path)
            record(pooled_path)
            validate_group_predictions(pooled)
            oof_available = "fold" in pooled and set(pooled["fold"]) == set(range(5))
        else:
            parts = []
            for fold in range(5):
                path = folder / f"validation_predictions_{experiment}_fold{fold}.csv"
                if not path.exists():
                    break
                record(path)
                frame = pd.read_csv(path)
                parts.append(
                    {
                        "fold": fold,
                        "experiment": experiment,
                        "val_groups": frame["group_id"],
                        "val_labels": frame["class_id"],
                        "val_probs": frame["p_pneumonia"],
                    }
                )
            if len(parts) == 5:
                pooled = pool_oof_runs(parts, range(5))
                pooled.to_csv(output / pooled_path.name, index=False)
                oof_available = True
        if not oof_available:
            issues.append(f"{model}: missing verifiable five-fold group OOF")
        inventory.append(
            {
                "model": model,
                "history_folds": histories,
                "group_oof_available": bool(oof_available),
            }
        )
        if model == "resnet18_c2":
            # Never inspect benchmark predictions for this rejected challenger.
            continue
        prediction = folder / f"predictions_known_benchmark_{experiment}_groups.csv"
        record(prediction)
        frame = pd.read_csv(prediction)
        validate_group_predictions(frame)
        if model == "deit_small":
            threshold_source = folder / "results_deit_oof.csv"
            threshold = float(pd.read_csv(threshold_source).iloc[0]["threshold"])
        else:
            threshold_source = folder / "results_oof_validation.csv"
            results = pd.read_csv(threshold_source)
            row = results[
                (results["experiment"] == experiment)
                & (results["unit"] == "filename_group")
                & (results["mode"] == "validation_tuned")
            ]
            if len(row) != 1:
                raise ValueError(f"Expected one locked OOF threshold for {model}")
            threshold = float(row.iloc[0]["threshold"])
        record(threshold_source)
        pred = (frame["p_pneumonia"] >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(frame["label"], pred, labels=[0, 1]).ravel()
        comparison.append(
            {
                "model": model,
                "unit": "filename_group",
                "threshold": threshold,
                "auc": roc_auc_score(frame["label"], frame["p_pneumonia"]),
                "sensitivity": tp / (tp + fn),
                "specificity": tn / (tn + fp),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "raw_oof_available": bool(oof_available),
            }
        )
    source = root / "notebooks/results_c2_v6/results_c2_ensembles.csv"
    record(source)
    # Historical summary can reproduce the selection, but cannot authorize access.
    decision = c2_upstream_gate(pd.read_csv(source), full_run=False)
    decision["evidence"] = "archived_OOF_summary_only"
    decision["historical_selection_reason"] = (
        "E0_wins_oof" if decision["winner"].startswith("E0 ") else "unverified"
    )
    (output / "c2_gate_decision.json").write_text(
        json.dumps(decision, indent=2), encoding="utf-8"
    )
    pd.DataFrame(comparison).to_csv(output / "benchmark_comparison.csv", index=False)
    status = {
        "complete": not issues,
        "runs": inventory,
        "issues": issues,
        "input_sha256": provenance,
        "benchmark_scope": "known benchmark; C2 not opened",
    }
    (output / "artifact_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(pd.DataFrame(comparison).to_string(index=False))
    print(f"Artifact completeness: {not issues}; {len(issues)} issue(s)")
    return not issues


def main() -> None:
    """Parse audit arguments and optionally enforce artifact completeness."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/research/res02"))
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    complete = audit(args.root.resolve(), args.output)
    if args.strict and not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
