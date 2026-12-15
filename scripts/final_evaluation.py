"""APP-01 locked final evaluation of the frozen ResNet18 + DenseNet121 ensemble.

Re-derives the operating threshold from pooled OOF group scores, requires it to
equal the published lock, then scores the known benchmark at that fixed
threshold. Writes into a new directory and never overwrites earlier results.

Usage:
    python scripts/final_evaluation.py --output artifacts/final/v1/metrics
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.final_release import (  # noqa: E402
    confusion_counts,
    derive_locked_threshold,
    group_decisions,
    load_groups,
    operating_metrics,
    stratified_bootstrap,
)
from src.provenance import sha256_file  # noqa: E402

CONFIG = "artifacts/final/configs/final_model_config.json"
PREDICTIONS = "artifacts/research/res04/reference/predictions"
OOF = f"{PREDICTIONS}/predictions_oof_final_ensemble_groups.csv"
BENCHMARK = f"{PREDICTIONS}/predictions_benchmark_final_ensemble_groups.csv"
#: Outcome counts published by RES-04; a different replay stops the release.
EXPECTED_BENCHMARK = {"tn": 185, "fp": 40, "fn": 1, "tp": 202}
LIMITATIONS = [
    "Benchmark is the original Kaggle test split, inspected repeatedly during "
    "research; these numbers are a locked replay, not an untouched holdout.",
    "Scores come from archived ensemble group predictions; the ten member "
    "checkpoints and image-level member OOF are not in the repository.",
    "Unit of analysis is the filename-derived group, not a verified patient.",
    "Bootstrap intervals hold the threshold and class sizes fixed and do not "
    "include training or threshold-selection variability.",
    "Probabilities are not calibrated clinical risks; see "
    "reports/calibration_audit_report.md.",
]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON once with LF line endings so its checksum is OS-independent.

    Args:
        path: New file path.
        payload: JSON-serializable mapping without NaN values.
    """
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    """Write a CSV once with LF line endings.

    Args:
        path: New file path.
        frame: Table to export without its index.
    """
    with path.open("x", encoding="utf-8", newline="") as handle:
        frame.to_csv(handle, index=False, lineterminator="\n")


def _check_archived_decisions(name: str, raw: pd.DataFrame, lock) -> None:
    if "pred" not in raw:
        return
    archived = raw.set_index("group_id").sort_index()["pred"].to_numpy()
    replay = lock.predict(raw.set_index("group_id").sort_index()["p_pneumonia"])
    if not np.array_equal(archived, replay):
        raise ValueError(f"Archived {name} decisions disagree with the lock.")


def run_final_evaluation(
    root: Path, output: Path, reps: int = 10000, seed: int = 42
) -> dict[str, Any]:
    """Replay the frozen ensemble at its locked threshold and save results.

    Args:
        root: Repository root.
        output: New directory for metrics; must not exist.
        reps: Bootstrap replicates for confidence intervals.
        seed: Bootstrap seed.

    Returns:
        The saved final metrics document.

    Raises:
        FileExistsError: The output directory already exists.
        ValueError: The lock, archived decisions or published counts differ.
    """
    config = json.loads((root / CONFIG).read_text(encoding="utf-8"))
    oof_raw = pd.read_csv(root / OOF)
    benchmark_raw = pd.read_csv(root / BENCHMARK)
    oof, benchmark = load_groups(oof_raw), load_groups(benchmark_raw)
    if not oof.index.intersection(benchmark.index).empty:
        raise ValueError("OOF and benchmark share group identifiers.")

    inputs = {path: sha256_file(root / path) for path in (CONFIG, OOF, BENCHMARK)}
    lock = derive_locked_threshold(oof, float(config["threshold"]), inputs[OOF])
    _check_archived_decisions("OOF", oof_raw, lock)
    _check_archived_decisions("benchmark", benchmark_raw, lock)

    y, p = benchmark["label"].to_numpy(), benchmark["p_pneumonia"].to_numpy()
    counts = confusion_counts(y, lock.predict(p))
    if counts != EXPECTED_BENCHMARK:
        raise ValueError(f"Benchmark replay {counts} != RES-04 {EXPECTED_BENCHMARK}")

    output.mkdir(parents=True, exist_ok=False)
    document = {
        "release_scope": "APP-01 locked replay of the RES-04 frozen ensemble",
        "model": config["model"],
        "aggregation": config["aggregation"],
        "primary_unit": config["primary_unit"],
        "positive_class": "PNEUMONIA (1); p >= threshold is positive",
        "threshold": lock.threshold,
        "threshold_target_sensitivity": lock.target,
        "threshold_rule": config["threshold_objective"],
        "threshold_derived_from": OOF,
        "benchmark_status": config["benchmark_status"],
        "benchmark": {
            **operating_metrics(y, p, lock),
            "ci95": stratified_bootstrap(y, p, lock, reps, seed),
        },
        "oof_at_lock": operating_metrics(
            oof["label"].to_numpy(), oof["p_pneumonia"].to_numpy(), lock
        ),
        "bootstrap": {
            "reps": reps,
            "seed": seed,
            "scheme": "percentile; groups resampled within class; fixed threshold",
        },
        "input_sha256": inputs,
        "limitations": LIMITATIONS,
    }
    write_json(output / "final_metrics.json", document)
    write_json(
        output / "locked_threshold.json",
        {
            "threshold": lock.threshold,
            "target": lock.target,
            "n_groups": lock.n_groups,
            "source": OOF,
            "source_sha256": lock.oof_sha256,
            "rule": "highest observed pooled-OOF group score with sensitivity >= 0.97",
        },
    )
    matrix = pd.DataFrame(
        {
            "true_class": ["NORMAL", "PNEUMONIA"],
            "predicted_NORMAL": [counts["tn"], counts["fn"]],
            "predicted_PNEUMONIA": [counts["fp"], counts["tp"]],
        }
    )
    write_csv(output / "confusion_matrix.csv", matrix)
    write_csv(
        output / "benchmark_group_decisions.csv", group_decisions(benchmark, lock)
    )
    return document


def main() -> None:
    """Run the locked replay from the command line."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_final_evaluation(
        args.root.resolve(), args.output, args.reps, args.seed
    )
    bench = result["benchmark"]
    print(
        f"threshold={result['threshold']!r} "
        f"TN={bench['tn']} FP={bench['fp']} FN={bench['fn']} TP={bench['tp']} "
        f"sens={bench['sensitivity']:.4f} spec={bench['specificity']:.4f}"
    )


if __name__ == "__main__":
    main()
