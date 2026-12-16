"""RES-06 import of the ResNet18 + DenseNet121 retraining run used by release v2.

The run directory (``kq/<run_id>`` locally, never committed) is checked against
its own ``SHA256SUMS.csv``, then the predictions and run metadata are copied
into ``artifacts/research/res06`` with local absolute paths removed. Ensemble
group scores are rebuilt from the member scores, the pooled-OOF threshold is
re-derived and the benchmark is scored once at that threshold. Checkpoints are
not copied; ``import_record.json`` lists their checksums.

Usage:
    python scripts/import_res06.py --run kq/20261215_222609
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.ensemble import oracle_frontier, paired_specificity  # noqa: E402
from src.evaluation.selection import (  # noqa: E402
    exact_threshold_at_sensitivity,
    high_sensitivity_average_specificity,
)
from src.provenance import sha256_file  # noqa: E402
from src.research import validate_cv_manifest  # noqa: E402

OUTPUT = Path("artifacts/research/res06")
MEMBERS = {
    "R": ("resnet18", "stretch_manh"),
    "D": ("densenet121", "densenet121_robust"),
}
#: Run files copied verbatim (relative to the run directory).
VERBATIM = [
    "run_config.json",
    "runtime.json",
    "environment.json",
    "results_group_level.csv",
    *[
        f"{arch}/{name}"
        for arch, _ in MEMBERS.values()
        for name in (
            "environment.json",
            "resolved_config.json",
            "oof_threshold_lock.json",
            "results_oof.csv",
            "predictions_oof_images.csv",
        )
    ],
    *[
        f"{arch}/epoch_history_{stem}_fold{fold}.csv"
        for arch, stem in MEMBERS.values()
        for fold in range(5)
    ],
]
#: Run files that embed local absolute paths; the ``path`` column is dropped.
STRIPPED = [
    "cv_manifest.csv",
    "predictions_benchmark_resnet18_images.csv",
    "predictions_benchmark_densenet121_images.csv",
]


def read_sums(run: Path) -> dict[str, dict[str, str]]:
    """Check every file listed in the run's SHA256SUMS.csv.

    Args:
        run: Run directory.

    Returns:
        Mapping of relative path to its recorded ``sha256`` and ``size_bytes``.

    Raises:
        ValueError: A listed file is missing or differs from its checksum.
    """
    with (run / "SHA256SUMS.csv").open(encoding="utf-8", newline="") as handle:
        sums = {row["path"]: row for row in csv.DictReader(handle)}
    for rel, row in sums.items():
        path = run / rel
        if not path.is_file() or sha256_file(path) != row["sha256"]:
            raise ValueError(f"{rel}: missing or differs from SHA256SUMS.csv")
    return sums


def member_groups(run: Path, split: str) -> pd.DataFrame:
    """Return aligned member group scores for ``oof`` or ``benchmark``.

    Args:
        run: Run directory.
        split: ``"oof"`` or ``"benchmark"``.

    Returns:
        Frame indexed by ``group_id`` with ``label``, ``R`` and ``D`` columns.

    Raises:
        ValueError: Members disagree on groups or labels.
    """
    frames = {}
    for key, (arch, stem) in MEMBERS.items():
        if split == "oof":
            frame = pd.read_csv(run / arch / f"predictions_oof_{stem}_groups.csv")
        else:
            images = pd.read_csv(run / f"predictions_benchmark_{arch}_images.csv")
            frame = (
                images.groupby("group_id")
                .agg(label=("class_id", "first"), p_pneumonia=("p_pneumonia", "mean"))
                .reset_index()
            )
        frames[key] = frame.set_index("group_id").sort_index()
    r, d = frames["R"], frames["D"]
    if not r.index.equals(d.index) or not r["label"].equals(d["label"]):
        raise ValueError(f"{split}: members disagree on groups or labels")
    return pd.DataFrame(
        {"label": r["label"], "R": r["p_pneumonia"], "D": d["p_pneumonia"]}
    )


def counts(y: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    """Confusion counts with PNEUMONIA as the positive class."""
    return {
        "tn": int(((y == 0) & (pred == 0)).sum()),
        "fp": int(((y == 0) & (pred == 1)).sum()),
        "fn": int(((y == 1) & (pred == 0)).sum()),
        "tp": int(((y == 1) & (pred == 1)).sum()),
    }


def import_run(root: Path, run: Path, output: Path) -> dict:
    """Validate the run and write the RES-06 research artifacts.

    Args:
        root: Repository root.
        run: Retraining run directory.
        output: New directory under ``artifacts/research``.

    Returns:
        The import record written to ``import_record.json``.

    Raises:
        FileExistsError: The output directory already exists.
        ValueError: Any integrity or consistency check fails.
    """
    sums = read_sums(run)
    target = root / output
    if target.exists():
        raise FileExistsError(f"{output} exists; import into a new directory.")

    cv = validate_cv_manifest(pd.read_csv(run / "cv_manifest.csv"))
    canonical = pd.read_csv(root / "artifacts/data/manifest.csv")
    keyed = canonical.set_index("image_id")[["group_id", "label", "original_split"]]
    joined = cv.set_index("image_id")[["group_id", "label", "partition"]].join(
        keyed, rsuffix="_canonical", how="outer"
    )
    if joined.isna().any().any() or not (
        joined["group_id"].eq(joined["group_id_canonical"]).all()
        and joined["label"].eq(joined["label_canonical"]).all()
        and joined["partition"].eq("test").eq(joined["original_split"].eq("test")).all()
    ):
        raise ValueError("CV manifest disagrees with artifacts/data/manifest.csv")

    oof, bench = member_groups(run, "oof"), member_groups(run, "benchmark")
    if not oof.index.intersection(bench.index).empty:
        raise ValueError("OOF and benchmark share groups")
    archived = {
        name: pd.read_csv(run / f"predictions_{name}_final_groups.csv")
        .set_index("group_id")
        .sort_index()
        for name in ("oof", "benchmark")
    }
    locks = {}
    for key, frame in (("R", oof), ("D", oof), ("R+D", oof)):
        scores = frame[["R", "D"]].mean(axis=1) if key == "R+D" else frame[key]
        locks[key] = exact_threshold_at_sensitivity(frame["label"], scores)
    # The run summed group means in another order; allow last-bit differences.
    for key, (arch, _) in MEMBERS.items():
        recorded = json.loads((run / arch / "oof_threshold_lock.json").read_text())
        if not math.isclose(locks[key], recorded["threshold"], abs_tol=1e-12):
            raise ValueError(f"{arch}: OOF threshold does not reproduce")
    recorded = json.loads((run / "run_config.json").read_text())["threshold"]
    if not math.isclose(locks["R+D"], recorded, abs_tol=1e-12):
        raise ValueError("Ensemble OOF threshold does not reproduce")

    target.mkdir(parents=True)
    predictions = target / "reference/predictions"
    predictions.mkdir(parents=True)
    for name, frame in (("oof", oof), ("benchmark", bench)):
        score = frame[["R", "D"]].mean(axis=1)
        if not np.allclose(score, archived[name]["p_ensemble"], rtol=0, atol=1e-12):
            raise ValueError(f"{name}: archived ensemble is not the member mean")
        out = pd.DataFrame(
            {
                "label": frame["label"],
                "p_pneumonia": score,
                "pred": (score >= locks["R+D"]).astype(int),
            }
        )
        if not out["pred"].equals(archived[name]["pred"]):
            raise ValueError(f"{name}: archived decisions disagree with the lock")
        out.reset_index().to_csv(
            predictions / f"predictions_{name}_final_ensemble_groups.csv",
            index=False,
            lineterminator="\n",
        )
        for key, (arch, _) in MEMBERS.items():
            frame[["label", key]].rename(
                columns={key: "p_pneumonia"}
            ).reset_index().to_csv(
                predictions / f"predictions_{name}_{arch}_groups.csv",
                index=False,
                lineterminator="\n",
            )

    y = bench["label"].to_numpy()
    decided, rows = {}, []
    for key in ("R", "D", "R+D"):
        scores = bench[["R", "D"]].mean(axis=1) if key == "R+D" else bench[key]
        decided[key] = (scores >= locks[key]).astype(int).to_numpy()
        c = counts(y, decided[key])
        rows.append(
            {
                "candidate": key,
                "threshold": locks[key],
                **c,
                "specificity": c["tn"] / (c["tn"] + c["fp"]),
                "sensitivity": c["tp"] / (c["tp"] + c["fn"]),
                "hsas_97": high_sensitivity_average_specificity(y, scores),
                "threshold_evidence": "pooled_oof_reproduced",
            }
        )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(
        target / "ensemble_comparison.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(
        [
            {
                "baseline": base,
                "variant": "R+D",
                "scope": "NORMAL-only; unadjusted exploratory exact test",
                **paired_specificity(y, decided[base], decided["R+D"]),
            }
            for base in ("R", "D")
        ]
    ).to_csv(target / "paired_tests.csv", index=False, lineterminator="\n")
    pd.DataFrame(oracle_frontier(y, bench[["R", "D"]].mean(axis=1))).to_csv(
        target / "oracle_frontier.csv", index=False, lineterminator="\n"
    )

    run_dir = target / "run"
    for rel in VERBATIM:
        destination = run_dir / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run / rel, destination)
    for rel in STRIPPED:
        frame = pd.read_csv(run / rel).drop(columns=["path"])
        frame.to_csv(run_dir / rel, index=False, lineterminator="\n")

    checkpoints = {
        rel: {"sha256": row["sha256"], "size_bytes": int(row["size_bytes"])}
        for rel, row in sums.items()
        if rel.endswith(".pth")
    }
    record = {
        "run_id": run.name,
        "source_commit": json.loads((run / "runtime.json").read_text())["git_commit"],
        "cv_manifest_sha256_at_training": sums["cv_manifest.csv"]["sha256"],
        "checkpoints": checkpoints,
        "locked_threshold": locks["R+D"],
        "benchmark_counts": counts(y, decided["R+D"]),
        "checks": [
            "every file matches the run's SHA256SUMS.csv",
            "CV manifest passes DATA-03 validation and matches the dataset manifest",
            "OOF thresholds of both members and the ensemble reproduce exactly",
            "archived ensemble scores equal the member probability mean",
            "archived OOF and benchmark decisions equal the reproduced lock",
        ],
        "transformations": {
            rel: "dropped local absolute 'path' column" for rel in STRIPPED
        },
        "source_sha256": {
            rel: sums[rel]["sha256"] for rel in VERBATIM + STRIPPED if rel in sums
        },
    }
    (target / "import_record.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(comparison.to_string(index=False))
    return record


def main() -> None:
    """Import a retraining run from the command line."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    import_run(root, args.run.resolve(), args.output)


if __name__ == "__main__":
    main()
