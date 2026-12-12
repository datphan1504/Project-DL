"""Replay frozen RES-04 evidence; never select a threshold on benchmark labels."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.ensemble import (  # noqa: E402
    oracle_frontier,
    paired_specificity,
    percentile_rank,
)
from src.evaluation.research import align_oof_members  # noqa: E402
from src.evaluation.selection import exact_threshold_at_sensitivity  # noqa: E402


def audit(root: Path, output: Path) -> bool:
    """Recompute ensembles, paired inference, rank failure and oracle frontier.

    Args:
        root: Repository containing archived predictions and OOF summaries.
        output: Directory for derived evidence and input SHA-256 hashes.

    Returns:
        False until original five-fold member OOF evidence is restored.

    Raises:
        ValueError: If archived lock, group alignment or reproduced counts fail.
    """
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}

    def read(relative: str) -> pd.DataFrame:
        path = root / relative
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path)

    specs = {
        "R": "v4/predictions_known_benchmark_stretch_manh_groups.csv",
        "D": "v5/predictions_known_benchmark_densenet121_robust_groups.csv",
        "T": "v6/predictions_known_benchmark_deit_small_groups.csv",
    }
    aligned = align_oof_members(
        {name: read(f"notebooks/results_{path}") for name, path in specs.items()}
    )
    frozen = read(
        "artifacts/research/res04/reference/predictions/"
        "predictions_oof_final_ensemble_groups.csv"
    )
    oof = align_oof_members({"R+D": frozen})
    if not oof.index.intersection(aligned.index).empty:
        raise ValueError("OOF and benchmark group identifiers overlap")
    threshold = exact_threshold_at_sensitivity(
        oof.label.to_numpy(), oof["R+D"].to_numpy(), 0.97
    )
    if not np.isclose(threshold, 0.5872680097818375, rtol=0, atol=1e-12):
        raise ValueError("Frozen pooled OOF threshold differs from RES-04 lock")
    summary = read("notebooks/results_v6/results_final_ensembles.csv")
    rank_summary = read("notebooks/results_v5/results_two_model_ensemble.csv")
    y = aligned.label.to_numpy()
    normal = y == 0
    rows, predictions = [], {}
    for row in summary.itertuples():
        names = row.ens.split("+")
        scores = aligned[names].mean(axis=1).to_numpy()
        lock = threshold if row.ens == "R+D" else float(row.thr)
        pred = scores >= lock
        predictions[row.ens] = pred
        counts = {
            "tn": int((~pred & normal).sum()),
            "fp": int((pred & normal).sum()),
            "fn": int((~pred & ~normal).sum()),
            "tp": int((pred & ~normal).sum()),
        }
        if (
            counts["fp"] != row.fp
            or not np.isclose(counts["tn"] / normal.sum(), row.ben_spec)
            or not np.isclose(counts["tp"] / (~normal).sum(), row.ben_sens)
        ):
            raise ValueError(f"Benchmark metric mismatch: {row.ens}")
        rows.append(
            {
                "candidate": row.ens,
                "threshold": lock,
                **counts,
                "specificity": counts["tn"] / normal.sum(),
                "sensitivity": counts["tp"] / (~normal).sum(),
                "threshold_evidence": (
                    "frozen_ensemble_oof" if row.ens == "R+D" else "archived_summary"
                ),
            }
        )
    rank_lock = float(
        rank_summary.loc[
            (rank_summary.candidate == "ens_rank") & (rank_summary.split == "oof"),
            "threshold",
        ].item()
    )
    ranks = np.mean([percentile_rank(aligned[n].to_numpy()) for n in "RD"], axis=0)
    rank_pred = ranks >= rank_lock
    predictions["R+D rank"] = rank_pred
    rows.append(
        {
            "candidate": "R+D rank",
            "threshold": rank_lock,
            "tn": int((~rank_pred & normal).sum()),
            "fp": int((rank_pred & normal).sum()),
            "fn": int((~rank_pred & ~normal).sum()),
            "tp": int((rank_pred & ~normal).sum()),
            "specificity": float((~rank_pred[normal]).mean()),
            "sensitivity": float(rank_pred[~normal].mean()),
            "threshold_evidence": "archived_summary",
        }
    )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "ensemble_comparison.csv", index=False)
    paired = []
    for baseline, variant in [
        ("R", "R+D"),
        ("D", "R+D"),
        ("T", "R+D"),
        ("R+D", "R+D+T"),
        ("R+D", "R+D rank"),
    ]:
        paired.append(
            {
                "baseline": baseline,
                "variant": variant,
                "scope": "NORMAL-only; unadjusted exploratory exact test",
                **paired_specificity(y, predictions[baseline], predictions[variant]),
            }
        )
    pd.DataFrame(paired).to_csv(output / "paired_tests.csv", index=False)
    rd_scores = aligned[["R", "D"]].mean(axis=1).to_numpy()
    archived_final = align_oof_members(
        {
            "final": read(
                "artifacts/research/res04/reference/predictions/"
                "predictions_benchmark_final_ensemble_groups.csv"
            ),
            "reconstructed": aligned.reset_index().assign(p_pneumonia=rd_scores),
        }
    )
    if not np.allclose(
        archived_final["final"], archived_final["reconstructed"], rtol=0, atol=1e-12
    ):
        raise ValueError("Frozen final predictions differ from equal probability mean")
    pd.DataFrame(oracle_frontier(y, rd_scores)).to_csv(
        output / "oracle_frontier.csv", index=False
    )
    transitions = aligned.copy()
    for name, pred in predictions.items():
        transitions[f"pred_{name}"] = pred.astype(int)
    transitions["pred_rank"] = rank_pred.astype(int)
    transitions.to_csv(output / "group_transitions.csv")
    status = {
        "complete": False,
        "issues": [
            "Original ResNet18 and DeiT five-fold OOF unavailable; "
            "member thresholds and selection remain archived-summary evidence",
            "Ten original checkpoints not verified by this prediction-only audit",
        ],
        "frozen_model": "equal probability mean: ResNet18 + DenseNet121",
        "checkpoint_weights": [0.1] * 10,
        "locked_threshold": threshold,
        "oof_prevalence": float(oof.label.mean()),
        "benchmark_prevalence": float(y.mean()),
        "oracle_used_for_selection": False,
        "benchmark_scope": "previously seen benchmark; exploratory inference",
        "input_sha256": hashes,
    }
    (output / "artifact_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(metrics.to_string(index=False))
    print(pd.DataFrame(paired).to_string(index=False))
    return False


def main() -> None:
    """Parse output location and optional strict completeness enforcement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts/research/res04",
    )
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    if not audit(args.root.resolve(), args.output) and args.strict:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
