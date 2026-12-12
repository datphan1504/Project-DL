"""Single-holdout Protocol A/B splits for baseline training."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src import dataset
from src.dataset import parse_group_id

PROTOCOL_A = "a_paper_compatible"
PROTOCOL_B = "b_patient_grouped"

__all__ = [
    "build_manifest",
    "count_leaked_groups",
    "make_splits",
    "make_research_folds",
    "parse_group_id",
    "save_manifest",
]


def build_manifest(root_dir: str | Path | None = None) -> pd.DataFrame:
    """Index the original JPEGs and their exact-content hashes.

    Args:
        root_dir: Dataset root or mount parent. Uses discovery by default.

    Returns:
        One row per image, with paths relative to the dataset root.

    Raises:
        ValueError: No images, or a filename contradicts its class folder.
    """
    root = dataset.find_data_root(root_dir)
    rows = []
    for split, label, path in dataset.iter_dataset_images(root):
        group = parse_group_id(path.name)
        if not group.startswith(f"{label.lower()}:"):
            raise ValueError(f"Image filename conflicts with label: {path}")
        relative = path.relative_to(root).as_posix()
        class_id = dataset.CLASSES.index(label)
        rows.append(
            {
                "image_id": path.stem,
                "relative_path": relative,
                "path": relative,
                "filename": path.name,
                "label": class_id,
                "class_id": class_id,
                "class_name": label,
                "group_id": group,
                "original_split": split,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    if not rows:
        raise ValueError(f"No JPEG images found in {root}")
    return pd.DataFrame(rows)


def _normalize(manifest: pd.DataFrame) -> pd.DataFrame:
    frame = manifest.reset_index(drop=True).copy()
    aliases = {
        "relative_path": "path",
        "label": "class_id",
        "original_split": "split_original",
    }
    for target, alias in aliases.items():
        if target not in frame and alias in frame:
            frame[target] = frame[alias]
    required = {"relative_path", "label", "group_id", "original_split"}
    if "sha256" in frame:
        required.add("sha256")
    if missing := required.difference(frame.columns):
        names = ", ".join(sorted(missing))
        raise ValueError(f"Missing manifest columns: {names}")
    for column in required:
        values = frame[column].astype("string").str.strip().fillna("")
        if values.eq("").any():
            raise ValueError(f"Manifest contains an empty {column}.")
    if not frame["original_split"].isin(dataset.SPLITS).all():
        raise ValueError("Unexpected original_split in manifest.")
    labels = pd.to_numeric(frame["label"], errors="raise")
    if not labels.isin((0, 1)).all():
        raise ValueError("Manifest labels must be 0 or 1.")
    if "class_id" in frame:
        class_ids = pd.to_numeric(frame["class_id"], errors="raise")
        if not class_ids.eq(labels).all():
            raise ValueError("Manifest class_id disagrees with label.")
    frame["label"] = frame["class_id"] = labels.astype(int)
    if "path" not in frame:
        frame["path"] = frame["relative_path"]
    if "image_id" not in frame:
        frame["image_id"] = frame["relative_path"].map(lambda p: Path(p).stem)
    image_ids = frame["image_id"].astype("string").str.strip().fillna("")
    if image_ids.eq("").any() or not image_ids.is_unique:
        raise ValueError("Manifest needs nonempty, unique image_id values.")
    if not frame["relative_path"].is_unique:
        raise ValueError("Manifest image paths must be unique.")
    return frame


def _grouped_indices(
    pool: pd.DataFrame, val_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    if "sha256" in pool:
        keys = pool[["group_id", "sha256"]].to_dict("records")
        groups = dataset.duplicate_linked_groups(keys)
    else:
        groups = pool["group_id"].tolist()
    by_class = [
        {group for group, label in zip(groups, pool["label"]) if label == cls}
        for cls in (0, 1)
    ]
    n_splits = min(max(2, round(1 / val_fraction)), min(map(len, by_class)))
    if n_splits < 2:
        raise ValueError("Each class needs at least two independent groups.")
    splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    labels = pool["label"]
    for train, val in splitter.split(pool, labels, groups):
        if labels.iloc[train].nunique() == labels.iloc[val].nunique() == 2:
            return train.tolist(), val.tolist()
    raise ValueError("Cannot split groups with both classes on each side.")


def make_splits(
    manifest: pd.DataFrame,
    protocol: str = PROTOCOL_B,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Split original train and val while retaining the original test holdout.

    Args:
        manifest: Dataset manifest with labels, groups and original splits.
        protocol: Image-level Protocol A or group-aware Protocol B.
        val_fraction: Desired development validation fraction. Grouped
            validation is approximately this size.
        seed: Split random seed.

    Returns:
        A new manifest with a split column containing train, val or test.

    Raises:
        ValueError: The protocol or manifest cannot yield valid splits.
    """
    if protocol not in (PROTOCOL_A, PROTOCOL_B):
        raise ValueError(f"Unknown protocol: {protocol}")
    if not 0 < val_fraction <= 0.5:
        raise ValueError("val_fraction must be in (0, 0.5].")
    frame = _normalize(manifest)
    is_test = frame["original_split"].eq("test")
    pool, test = frame.loc[~is_test], frame.loc[is_test]
    if test.empty or pool["label"].nunique() != 2:
        raise ValueError("Need both development classes and an original test.")
    leakage_keys = ["group_id"]
    if "sha256" in frame:
        leakage_keys.append("sha256")
    for key in leakage_keys:
        if set(pool[key]).intersection(test[key]):
            raise ValueError(f"Original test overlaps development by {key}.")

    if protocol == PROTOCOL_A:
        train, val = train_test_split(
            list(range(len(pool))),
            test_size=val_fraction,
            stratify=pool["label"],
            random_state=seed,
        )
    else:
        train, val = _grouped_indices(pool, val_fraction, seed)
        for key in leakage_keys:
            if set(pool.iloc[train][key]).intersection(pool.iloc[val][key]):
                raise ValueError(f"Protocol B splits a shared {key}.")
    for indices in (train, val):
        if pool.iloc[indices]["label"].nunique() != 2:
            raise ValueError("Train and validation must contain both classes.")
    frame["split"] = "test"
    frame.loc[pool.index[train], "split"] = "train"
    frame.loc[pool.index[val], "split"] = "val"
    return frame


def count_leaked_groups(manifest: pd.DataFrame) -> int:
    """Count groups that appear in more than one assigned split.

    Args:
        manifest: Manifest with group_id and split columns.

    Returns:
        Number of distinct group keys found in multiple splits.
    """
    splits_per_group = manifest.groupby("group_id")["split"].nunique()
    return int(splits_per_group.gt(1).sum())


def save_manifest(manifest: pd.DataFrame, path: str | Path) -> Path:
    """Write a manifest CSV atomically.

    Args:
        manifest: Per-image table to export.
        path: CSV destination.

    Returns:
        Destination path.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        manifest.to_csv(staged, index=False, lineterminator="\n")
        staged.replace(destination)
    finally:
        staged.unlink(missing_ok=True)
    return destination


def main() -> None:
    """Export a holdout manifest and print split counts on the command line."""
    artifacts = Path(__file__).resolve().parents[1] / "artifacts/data"
    parser = argparse.ArgumentParser(description=__doc__)
    default_manifest = artifacts / "manifest.csv"
    parser.add_argument("--manifest", type=Path, default=default_manifest)
    parser.add_argument(
        "--protocol", choices=(PROTOCOL_A, PROTOCOL_B), default=PROTOCOL_B
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    suffix = "a" if args.protocol == PROTOCOL_A else "b"
    output = args.output or artifacts / f"holdout_protocol_{suffix}.csv"
    manifest = pd.read_csv(args.manifest)
    split = make_splits(manifest, args.protocol, args.val_fraction, args.seed)
    print(
        pd.crosstab(split["split"], split["label"]).rename(
            columns=dict(enumerate(dataset.CLASSES))
        )
    )
    print(f"Groups spanning splits: {count_leaked_groups(split)}")
    print(f"Saved {save_manifest(split, output)}")


def make_research_folds(
    manifest: pd.DataFrame, n_folds: int = 5, seed: int = 42
) -> list[pd.DataFrame]:
    """Create grouped research folds and preserve the original benchmark.

    Args:
        manifest: Original image manifest, optionally containing sha256 hashes.
        n_folds: Number of development folds.
        seed: Random seed for StratifiedGroupKFold.

    Returns:
        Manifests with train, val and test assignments for each fold.

    Raises:
        ValueError: If a group or image hash crosses a split boundary.
    """
    frame = manifest.reset_index(drop=True).copy()
    if "split_original" not in frame:
        frame["split_original"] = frame["original_split"]
    if "class_id" not in frame:
        frame["class_id"] = frame["label"]
    pool = frame[frame["split_original"].isin(["train", "val"])].copy()
    groups = (
        dataset.duplicate_linked_groups(pool[["group_id", "sha256"]].to_dict("records"))
        if "sha256" in pool
        else pool["group_id"]
    )
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for train_index, val_index in splitter.split(pool, pool["class_id"], groups=groups):
        split = frame.copy()
        split["split"] = "test"
        split.loc[pool.iloc[train_index].index, "split"] = "train"
        split.loc[pool.iloc[val_index].index, "split"] = "val"
        for key in ("group_id", "sha256"):
            if key in split and (split.groupby(key)["split"].nunique() > 1).any():
                raise ValueError(f"Research split leaks {key} across partitions")
        folds.append(split)
    return folds


if __name__ == "__main__":
    main()
