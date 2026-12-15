"""APP-01 frozen release: create once, verify any time.

``--create v1`` replays the locked evaluation, draws report figures and writes
``artifacts/final/v1/release_manifest.csv`` plus ``release_info.json``. A
release directory is never overwritten; a change after freezing needs ``v2``.

``--verify v1`` re-hashes every artifact. It exits 1 if anything recorded at
freeze changed or disappeared, or if a restored file contradicts its published
checksum. With ``--strict`` it also exits 1 while any artifact is still missing.

Usage:
    python scripts/freeze_release.py --create v1
    python scripts/freeze_release.py --verify v1 [--strict]
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.final_evaluation import run_final_evaluation, write_json  # noqa: E402
from scripts.make_final_figures import make_figures  # noqa: E402
from src.provenance import (  # noqa: E402
    FAILURES,
    ArtifactSpec,
    build_release_manifest,
    git_state,
    load_frozen_inputs,
    read_manifest,
    sha256_file,
    verify_release_manifest,
    write_manifest,
)

FINAL = "artifacts/final"
FROZEN_INPUTS = f"{FINAL}/provenance/frozen_input_manifest.csv"
#: Checksums for these come from the DATA-01/02 audit reports.
REPOSITORY_ARTIFACTS = [
    (
        "dataset_manifest",
        "artifacts/data/manifest.csv",
        "3496eb50a47e9a500796fa98133dec1c3936bd2f9c40baf42838eb101d4e3c80",
        "reports/data/data01_dataset_audit.md",
    ),
    (
        "cv_split_protocol_b",
        "artifacts/data/splits_protocol_b.csv",
        "2e2c3d8ad962a84bc6da1756c85c02c52a765453e727b889a8f2d56915a7c531",
        "reports/data/data02_split_audit.md",
    ),
    (
        "cv_split_protocol_a",
        "artifacts/data/splits_protocol_a.csv",
        "e203fb89ab8201d209f9bf5f366ac952353342b967a306d125ae919cae527a2d",
        "reports/data/data02_split_audit.md",
    ),
    ("frozen_input_manifest", FROZEN_INPUTS, None, "RES-05"),
    (
        "ensemble_oof_group_predictions",
        "artifacts/research/res04/reference/predictions/"
        "predictions_oof_final_ensemble_groups.csv",
        None,
        "RES-04",
    ),
    (
        "ensemble_benchmark_group_predictions",
        "artifacts/research/res04/reference/predictions/"
        "predictions_benchmark_final_ensemble_groups.csv",
        None,
        "RES-04",
    ),
    (
        "res04_ensemble_comparison",
        "artifacts/research/res04/ensemble_comparison.csv",
        None,
        "RES-04",
    ),
    ("res04_paired_tests", "artifacts/research/res04/paired_tests.csv", None, "RES-04"),
    (
        "res04_oracle_frontier",
        "artifacts/research/res04/oracle_frontier.csv",
        None,
        "RES-04",
    ),
    (
        "gradcam_case_manifest",
        f"{FINAL}/explainability/gradcam_case_manifest.csv",
        None,
        "XAI-04",
    ),
    (
        "gradcam_consensus_metrics",
        f"{FINAL}/explainability/gradcam_consensus_metrics.csv",
        None,
        "XAI-04",
    ),
    (
        "gradcam_member_metrics",
        f"{FINAL}/explainability/gradcam_member_metrics.csv",
        None,
        "XAI-04",
    ),
    ("gradcam_figure", f"{FINAL}/explainability/fig_gradcam_final.pdf", None, "XAI-04"),
]
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "torch")


def release_dir(root: Path, release: str) -> Path:
    """Map a version label like ``v1`` to its directory.

    Args:
        root: Repository root.
        release: Version label ``v<positive integer>``.

    Returns:
        ``artifacts/final/<release>`` under root.

    Raises:
        ValueError: The label is not of the form ``v1``, ``v2``, ...
    """
    if not re.fullmatch(r"v[1-9]\d*", release):
        raise ValueError("Release must look like v1, v2, ...")
    return root / FINAL / release


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def create_release(root: Path, release: str, reps: int = 10000) -> Path:
    """Freeze a new release directory and its checksum manifest.

    Args:
        root: Repository root.
        release: New version label.
        reps: Bootstrap replicates for the final metrics.

    Returns:
        Path to the written release manifest.

    Raises:
        FileExistsError: The release already exists.
        ValueError: Locked replay or provenance checks fail.
    """
    target = release_dir(root, release)
    if target.exists():
        raise FileExistsError(f"{_rel(root, target)} exists; freeze a new version.")
    specs = load_frozen_inputs(root / FROZEN_INPUTS, root)
    listed = {spec.path for spec in specs}
    for role, path, expected, source in REPOSITORY_ARTIFACTS:
        if path not in listed:
            specs.append(ArtifactSpec(role, path, "repository", expected, source))
    # Fail on contradicted provenance before generating anything.
    build_release_manifest(root, specs)

    run_final_evaluation(root, target / "metrics", reps=reps)
    make_figures(root, target / "metrics", target / "figures")
    for path in sorted(p for p in target.rglob("*") if p.is_file()):
        specs.append(ArtifactSpec(f"release_{path.stem}", _rel(root, path), "release"))

    rows = build_release_manifest(root, specs)
    manifest = write_manifest(rows, target / "release_manifest.csv")
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    write_json(
        target / "release_info.json",
        {
            "release": release,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git": git_state(root),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": packages,
            "release_manifest": _rel(root, manifest),
            "release_manifest_sha256": sha256_file(manifest),
            "status_counts": dict(Counter(row["status"] for row in rows)),
            "tier_counts": dict(Counter(row["tier"] for row in rows)),
            "policy": [
                "Files in this directory are written once; changes need a new "
                "release version.",
                "Missing artifacts are listed with their published checksum and "
                "were not regenerated or substituted.",
                "No threshold, model or calibration was selected on benchmark "
                "labels in this release.",
            ],
        },
    )
    return manifest


def verify_release(root: Path, release: str) -> list[dict[str, str]]:
    """Re-hash a frozen release, including its manifest checksum.

    Args:
        root: Repository root.
        release: Existing version label.

    Returns:
        Verification rows from verify_release_manifest.

    Raises:
        ValueError: The manifest no longer matches release_info.json.
    """
    target = release_dir(root, release)
    info = json.loads((target / "release_info.json").read_text(encoding="utf-8"))
    manifest = target / "release_manifest.csv"
    if sha256_file(manifest) != info["release_manifest_sha256"]:
        raise ValueError("release_manifest.csv changed after freezing.")
    return verify_release_manifest(root, read_manifest(manifest))


def main() -> None:
    """Create or verify a release from the command line."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--create", metavar="VERSION")
    action.add_argument("--verify", metavar="VERSION")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--reps", type=int, default=10000)
    args = parser.parse_args()
    if args.create:
        manifest = create_release(root, args.create, args.reps)
        print(f"Frozen {_rel(root, manifest)}")
        rows = read_manifest(manifest)
        print(dict(Counter((row["tier"], row["status"]) for row in rows)))
        return
    results = verify_release(root, args.verify)
    counts = Counter(row["result"] for row in results)
    print(dict(counts))
    for row in results:
        if row["result"] in FAILURES:
            print(f"{row['result']}: {row['path']}")
    failed = any(row["result"] in FAILURES for row in results)
    if failed or (args.strict and counts["still_missing"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
