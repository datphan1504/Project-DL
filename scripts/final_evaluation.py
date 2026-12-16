"""Locked final evaluation of a frozen ResNet18 + DenseNet121 release.

Re-derives the operating threshold from pooled OOF group scores, requires it to
equal the published lock, then scores the known benchmark at that fixed
threshold. Writes into a new directory and never overwrites earlier results.
Each release declares its own frozen inputs in ``RELEASES``; ``v1`` stays
reproducible after ``v2`` supersedes it.

Usage:
    python scripts/final_evaluation.py --release v2 --output artifacts/final/v2/metrics
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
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

COMMON_LIMITATIONS = [
    "Benchmark is the original Kaggle test split, inspected repeatedly during "
    "research; these numbers are a locked replay, not an untouched holdout.",
    "Unit of analysis is the filename-derived group, not a verified patient.",
    "Bootstrap intervals hold the threshold and class sizes fixed and do not "
    "include training or threshold-selection variability.",
    "Probabilities are not calibrated clinical risks; see "
    "reports/calibration_audit_report.md.",
]


@dataclass(frozen=True)
class Release:
    """Frozen inputs and published outcome of one release.

    Attributes:
        config: Final model configuration JSON.
        research: Research directory holding ``reference/predictions``,
            ``ensemble_comparison.csv`` and ``oracle_frontier.csv``.
        frozen_inputs: Manifest of checkpoints and inputs with published SHA-256.
        explainability: Grad-CAM and showcase directory used by the app.
        expected: Benchmark counts published by the research audit.
        scope: Human-readable provenance of the release.
        limitations: Release-specific caveats added to the common ones.
    """

    config: str
    research: str
    frozen_inputs: str
    explainability: str
    expected: dict[str, int]
    scope: str
    limitations: tuple[str, ...] = ()

    @property
    def oof(self) -> str:
        """Pooled OOF ensemble group predictions."""
        return (
            f"{self.research}/reference/predictions/"
            "predictions_oof_final_ensemble_groups.csv"
        )

    @property
    def benchmark(self) -> str:
        """Known-benchmark ensemble group predictions."""
        return (
            f"{self.research}/reference/predictions/"
            "predictions_benchmark_final_ensemble_groups.csv"
        )


RELEASES = {
    "v1": Release(
        config="artifacts/final/configs/final_model_config.json",
        research="artifacts/research/res04",
        frozen_inputs="artifacts/final/provenance/frozen_input_manifest.csv",
        explainability="artifacts/final/explainability",
        expected={"tn": 185, "fp": 40, "fn": 1, "tp": 202},
        scope="APP-01 locked replay of the RES-04 frozen ensemble",
        limitations=(
            "Scores come from archived ensemble group predictions; the ten "
            "member checkpoints and image-level member OOF are not in the "
            "repository.",
        ),
    ),
    "v2": Release(
        config="artifacts/final/configs/final_model_config_v2.json",
        research="artifacts/research/res06",
        frozen_inputs="artifacts/final/provenance/frozen_input_manifest_v2.csv",
        explainability="artifacts/final/explainability_v2",
        expected={"tn": 186, "fp": 39, "fn": 1, "tp": 202},
        scope="Locked replay of the RES-06 retrained ensemble",
        limitations=(
            "RES-06 retrained both members with the same recipes on its own "
            "five-fold assignment; numbers are not comparable fold-by-fold "
            "with RES-04 or the DATA-02 Protocol B file.",
            "The ten checkpoints are stored outside Git and verified by SHA-256 "
            "against the frozen-input manifest.",
        ),
    ),
}
LATEST = "v2"
#: Kept for callers of the v1 API.
CONFIG = RELEASES["v1"].config
OOF = RELEASES["v1"].oof
BENCHMARK = RELEASES["v1"].benchmark
EXPECTED_BENCHMARK = RELEASES["v1"].expected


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
    root: Path,
    output: Path,
    reps: int = 10000,
    seed: int = 42,
    release: str = LATEST,
) -> dict[str, Any]:
    """Replay a frozen ensemble at its locked threshold and save results.

    Args:
        root: Repository root.
        output: New directory for metrics; must not exist.
        reps: Bootstrap replicates for confidence intervals.
        seed: Bootstrap seed.
        release: Key of ``RELEASES`` whose inputs are replayed.

    Returns:
        The saved final metrics document.

    Raises:
        FileExistsError: The output directory already exists.
        ValueError: The lock, archived decisions or published counts differ.
    """
    spec = RELEASES[release]
    config = json.loads((root / spec.config).read_text(encoding="utf-8"))
    oof_raw = pd.read_csv(root / spec.oof)
    benchmark_raw = pd.read_csv(root / spec.benchmark)
    oof, benchmark = load_groups(oof_raw), load_groups(benchmark_raw)
    if not oof.index.intersection(benchmark.index).empty:
        raise ValueError("OOF and benchmark share group identifiers.")

    paths = (spec.config, spec.oof, spec.benchmark)
    inputs = {path: sha256_file(root / path) for path in paths}
    lock = derive_locked_threshold(oof, float(config["threshold"]), inputs[spec.oof])
    _check_archived_decisions("OOF", oof_raw, lock)
    _check_archived_decisions("benchmark", benchmark_raw, lock)

    y, p = benchmark["label"].to_numpy(), benchmark["p_pneumonia"].to_numpy()
    counts = confusion_counts(y, lock.predict(p))
    if counts != spec.expected:
        raise ValueError(f"Benchmark replay {counts} != published {spec.expected}")

    output.mkdir(parents=True, exist_ok=False)
    document = {
        "release_scope": spec.scope,
        "model": config["model"],
        "aggregation": config["aggregation"],
        "primary_unit": config["primary_unit"],
        "positive_class": "PNEUMONIA (1); p >= threshold is positive",
        "threshold": lock.threshold,
        "threshold_target_sensitivity": lock.target,
        "threshold_rule": config["threshold_objective"],
        "threshold_derived_from": spec.oof,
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
        "limitations": [*COMMON_LIMITATIONS[:1], *spec.limitations]
        + COMMON_LIMITATIONS[1:],
    }
    write_json(output / "final_metrics.json", document)
    write_json(
        output / "locked_threshold.json",
        {
            "threshold": lock.threshold,
            "target": lock.target,
            "n_groups": lock.n_groups,
            "source": spec.oof,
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
    parser.add_argument("--release", choices=sorted(RELEASES), default=LATEST)
    args = parser.parse_args()
    result = run_final_evaluation(
        args.root.resolve(), args.output, args.reps, args.seed, args.release
    )
    bench = result["benchmark"]
    print(
        f"threshold={result['threshold']!r} "
        f"TN={bench['tn']} FP={bench['fp']} FN={bench['fn']} TP={bench['tp']} "
        f"sens={bench['sensitivity']:.4f} spec={bench['specificity']:.4f}"
    )


if __name__ == "__main__":
    main()
