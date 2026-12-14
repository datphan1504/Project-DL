"""Extract acquisition descriptors for every image in the frozen manifest.

Paths in the manifest are remapped onto whatever local copy of the dataset
exists. Supports both ``notebooks/results_v4/manifest_fold0.csv`` and the
canonical ``artifacts/data/manifest.csv`` of Project-DL.

Usage:
    python scripts/extract_nuisance_features.py
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Sequence

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.nuisance_features import extract  # noqa: E402

RESULTS = Path("notebooks/results_v4")
CANONICAL_MANIFEST = Path("artifacts/data/manifest.csv")
CANDIDATE_ROOTS = [Path("../chest_xray"), Path("data/raw/chest_xray")]


def local_path(recorded_path: str, root: Path) -> Path:
    """Map a manifest path onto the local dataset copy.

    Args:
        recorded_path: Relative or Kaggle path recorded in the manifest.
        root: Local directory containing ``train/``, ``val/`` and ``test/``.

    Returns:
        The corresponding local path.
    """
    suffix = recorded_path.split("chest_xray/")[-1]
    return root / suffix


def load_manifest(manifest_path: Path | None = None) -> pd.DataFrame:
    """Load and normalize manifest columns across reference and Project-DL schemas.

    Args:
        manifest_path: Optional explicit manifest CSV path.

    Returns:
        DataFrame with ``path``, ``filename``, ``split_original``, ``class_id``
        and ``group_id`` columns.
    """
    if manifest_path is not None:
        source = manifest_path
    elif (RESULTS / "manifest_fold0.csv").is_file():
        source = RESULTS / "manifest_fold0.csv"
    else:
        source = CANONICAL_MANIFEST

    frame = pd.read_csv(source)
    if "relative_path" in frame.columns and "path" not in frame.columns:
        frame = frame.copy()
        frame["path"] = frame["relative_path"]
        frame["filename"] = frame["relative_path"].map(lambda p: Path(str(p)).name)
        frame["class_id"] = frame["label"].astype(int)
        frame["split_original"] = frame["original_split"]
    return frame


def main(argv: Sequence[str] | None = None) -> None:
    """Extract all 41 nuisance features for every radiograph in the manifest.

    Args:
        argv: Optional command-line arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS / "nuisance_feature_manifest.csv",
    )
    args = parser.parse_args(argv)

    roots = [args.root_dir] if args.root_dir is not None else CANDIDATE_ROOTS
    root = next((p for p in roots if p is not None and p.is_dir()), None)
    if root is None:
        raise SystemExit(f"Không tìm thấy dataset trong {roots}")

    manifest = load_manifest(args.manifest)
    paths = [str(local_path(str(p), root)) for p in manifest["path"]]
    missing = [p for p in paths[:50] if not Path(p).exists()]
    if missing:
        raise SystemExit(f"Đường dẫn không tồn tại, ví dụ: {missing[0]}")

    print(f"Trích {len(paths):,} ảnh từ {root} ...", flush=True)
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(extract, paths, chunksize=64))

    features = pd.DataFrame(rows).drop(columns="path")
    features.insert(0, "group_id", manifest["group_id"].to_numpy())
    features.insert(0, "class_id", manifest["class_id"].to_numpy())
    features.insert(0, "split_original", manifest["split_original"].to_numpy())
    features.insert(0, "filename", manifest["filename"].to_numpy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=False)
    print(
        f"→ {args.output.name}  " f"({len(features):,} hàng × {features.shape[1]} cột)"
    )


if __name__ == "__main__":
    main()
