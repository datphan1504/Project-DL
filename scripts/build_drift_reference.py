"""Build the training reference used by the web demo's drift checks.

Reads every ``original_split == train`` image of ``artifacts/data/manifest.csv``
from a local dataset copy, computes the monitored acquisition features with
``src/evaluation/nuisance_features.extract_bytes`` and writes their quantiles
to ``artifacts/final/monitoring/drift_reference.json``.

Usage:
    python scripts/build_drift_reference.py --root-dir ../chest_xray
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.monitoring import (  # noqa: E402
    MONITORED,
    REFERENCE_PATH,
    build_reference,
    image_profile,
)
from src.provenance import sha256_file  # noqa: E402

MANIFEST = Path("artifacts/data/manifest.csv")


def profile_file(path: str) -> dict[str, Any]:
    """Profile one image file (worker entry point)."""
    return {
        key: value
        for key, value in image_profile(Path(path).read_bytes()).items()
        if key in MONITORED
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Compute and save the training reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, default=Path("../chest_xray"))
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=REFERENCE_PATH)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)

    manifest = pd.read_csv(args.manifest)
    train = manifest[manifest["original_split"] == "train"]
    paths = [str(args.root_dir / rel) for rel in train["relative_path"]]
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} training images not found, e.g. {missing[0]}")

    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(profile_file, paths, chunksize=32))
    reference = build_reference(
        pd.DataFrame(rows),
        source=f"{args.manifest.as_posix()} original_split=train "
        f"(sha256 {sha256_file(args.manifest)})",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} images -> {args.output}")


if __name__ == "__main__":
    main()
