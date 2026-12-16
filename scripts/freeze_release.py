"""APP-01 frozen release: create once, verify any time.

``--create v2`` replays the locked evaluation of release ``v2`` (inputs in
``scripts.final_evaluation.RELEASES``), draws report figures and writes
``artifacts/final/v2/release_manifest.csv`` plus ``release_info.json``. A
release directory is never overwritten; a change after freezing needs a new
version.

``--verify v1`` re-hashes every artifact. It exits 1 if anything recorded at
freeze changed or disappeared, or if a restored file contradicts its published
checksum. With ``--strict`` it also exits 1 while any artifact is still missing.

Usage:
    python scripts/freeze_release.py --create v2
    python scripts/freeze_release.py --verify v2 [--strict]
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

from scripts.final_evaluation import (  # noqa: E402
    RELEASES,
    run_final_evaluation,
    write_json,
)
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
FROZEN_INPUTS = RELEASES["v1"].frozen_inputs
#: Checksums for these come from the DATA-01/02 audit reports.
DATA_ARTIFACTS = [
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
]
XAI_FILES = [
    ("gradcam_case_manifest", "gradcam_case_manifest.csv"),
    ("gradcam_consensus_metrics", "gradcam_consensus_metrics.csv"),
    ("gradcam_member_metrics", "gradcam_member_metrics.csv"),
    ("gradcam_figure", "fig_gradcam_final.pdf"),
]
RESEARCH_TAG = {"v1": "RES-04", "v2": "RES-06"}


def repository_artifacts(release: str) -> list[tuple[str, str, str | None, str]]:
    """List committed artifacts a release depends on.

    Args:
        release: Key of ``RELEASES``.

    Returns:
        ``(role, path, published_sha256, source)`` rows; v1 keeps its
        original roles so its frozen manifest still verifies.
    """
    spec = RELEASES[release]
    tag = RESEARCH_TAG[release]
    prefix = tag.lower().replace("-", "")
    rows = list(DATA_ARTIFACTS)
    if release == "v1":
        rows.append(("frozen_input_manifest", spec.frozen_inputs, None, "RES-05"))
    else:
        rows += [
            ("frozen_input_manifest", spec.frozen_inputs, None, tag),
            (
                f"{prefix}_cv_manifest",
                f"{spec.research}/run/cv_manifest.csv",
                None,
                tag,
            ),
            (
                f"{prefix}_import_record",
                f"{spec.research}/import_record.json",
                None,
                tag,
            ),
        ]
    rows += [
        ("ensemble_oof_group_predictions", spec.oof, None, tag),
        ("ensemble_benchmark_group_predictions", spec.benchmark, None, tag),
        (
            f"{prefix}_ensemble_comparison",
            f"{spec.research}/ensemble_comparison.csv",
            None,
            tag,
        ),
        (f"{prefix}_paired_tests", f"{spec.research}/paired_tests.csv", None, tag),
        (
            f"{prefix}_oracle_frontier",
            f"{spec.research}/oracle_frontier.csv",
            None,
            tag,
        ),
    ]
    rows += [
        (role, f"{spec.explainability}/{name}", None, "XAI-04")
        for role, name in XAI_FILES
    ]
    return rows


#: Repository artifacts of release v1, kept for callers of the v1 API.
REPOSITORY_ARTIFACTS = repository_artifacts("v1")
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
        KeyError: The release has no inputs in ``RELEASES``.
        ValueError: Locked replay or provenance checks fail.
    """
    if release not in RELEASES:
        raise KeyError(f"No frozen inputs declared for {release}.")
    target = release_dir(root, release)
    if target.exists():
        raise FileExistsError(f"{_rel(root, target)} exists; freeze a new version.")
    inputs = RELEASES[release]
    specs = load_frozen_inputs(root / inputs.frozen_inputs, root)
    listed = {spec.path for spec in specs}
    for role, path, expected, source in repository_artifacts(release):
        if path not in listed:
            specs.append(ArtifactSpec(role, path, "repository", expected, source))
    # Fail on contradicted provenance before generating anything.
    build_release_manifest(root, specs)

    run_final_evaluation(root, target / "metrics", reps=reps, release=release)
    make_figures(root, target / "metrics", target / "figures", release=release)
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
