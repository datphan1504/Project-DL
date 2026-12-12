"""Discovery and filename metadata for the Chest X-Ray dataset."""

from __future__ import annotations

import os
import re
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

from src.data.cxr_dataset import CXRDataset

__all__ = [
    "CXRDataset",
    "find_data_root",
    "iter_dataset_images",
    "parse_group_id",
    "duplicate_linked_groups",
]

SPLITS = ("train", "val", "test")
CLASSES = ("NORMAL", "PNEUMONIA")
_CLASS_PATHS = tuple(Path(s) / c for s in SPLITS for c in CLASSES)
_IMAGE_SUFFIXES = {".jpeg", ".jpg"}
_PNEUMONIA = re.compile(r"^person(\d+)_(bacteria|virus)_", re.IGNORECASE)
_NORMAL = re.compile(r"^(?:(NORMAL\d+)-)?IM-(\d+)-", re.IGNORECASE)


def _visible_name(name: str) -> bool:
    return not name.startswith(".") and name != "__MACOSX"


def _search_root(base: Path) -> Path | None:
    queue = deque([(base, 0)])
    matches = []
    while queue:
        path, depth = queue.popleft()
        if matches and depth > matches[0][1]:
            break
        if all((path / folder).is_dir() for folder in _CLASS_PATHS):
            matches.append((path, depth))
            continue
        if depth == 5 or not path.is_dir():
            continue
        try:
            children = sorted(path.iterdir())
        except PermissionError:
            continue
        for child in children:
            if not _visible_name(child.name) or child.is_symlink():
                continue
            if child.is_dir():
                queue.append((child, depth + 1))

    if len(matches) > 1:
        roots = ", ".join(str(path) for path, _ in matches)
        raise ValueError(f"Choose one of these dataset roots: {roots}")
    return matches[0][0] if matches else None


def find_data_root(
    search_paths: str | Path | Iterable[str | Path] | None = None,
) -> Path:
    """Find the shallowest complete dataset under the first matching location.

    Args:
        search_paths: Directory or ordered directories to search up to five
            levels deep. Defaults to CXR_DATA_ROOT when set, then probes
            local, Colab and Kaggle mount locations.

    Returns:
        Directory with train, val and test, each containing both class folders.

    Raises:
        FileNotFoundError: No candidate has the expected layout.
        ValueError: Multiple roots at the same depth need an explicit path.
    """
    if search_paths is None:
        project = Path(__file__).resolve().parents[1]
        override = os.environ.get("CXR_DATA_ROOT")
        search_paths = (
            [override]
            if override
            else [
                project.parent / "chest_xray",
                Path.cwd(),
                "/kaggle/input",
                "/content",
            ]
        )
    if isinstance(search_paths, (str, Path)):
        search_paths = [search_paths]

    candidates = [Path(path).expanduser() for path in search_paths]
    for candidate in candidates:
        base = candidate.resolve()
        if "__MACOSX" in base.parts or base.name.startswith("."):
            continue
        root = _search_root(base)
        if root is not None:
            return root
    searched = ", ".join(map(str, candidates))
    raise FileNotFoundError(f"No train/val/test dataset under: {searched}")


def iter_dataset_images(root: Path) -> Iterator[tuple[str, str, Path]]:
    """Yield canonical image paths by original split and class.

    Args:
        root: Dataset root as returned by find_data_root.

    Yields:
        Tuples of split, class label and JPEG path. Only direct files in the
        six class directories are considered.
    """
    for split in SPLITS:
        for label in CLASSES:
            for path in sorted((root / split / label).iterdir()):
                if (
                    _visible_name(path.name)
                    and path.suffix.lower() in _IMAGE_SUFFIXES
                    and not path.is_symlink()
                    and path.is_file()
                ):
                    yield split, label, path


def parse_group_id(filename: str) -> str:
    """Derive a group key from an original filename.

    Args:
        filename: Bare filename in the dataset.

    Returns:
        Group key including pneumonia subtype or the normal-series prefix.

    Raises:
        ValueError: The name does not follow a known dataset filename format.
    """
    match = _PNEUMONIA.match(filename)
    if match:
        number, subtype = match.groups()
        return f"pneumonia:{subtype.lower()}:{int(number)}"

    match = _NORMAL.match(filename)
    if match:
        prefix, number = match.groups()
        return f"normal:{(prefix or 'IM').lower()}:{int(number)}"
    raise ValueError(f"Unrecognized Chest X-Ray filename: {filename}")


def duplicate_linked_groups(rows: Iterable[Mapping[str, str]]) -> list[str]:
    """Merge groups connected by exact copies of an image.

    Args:
        rows: Records with group_id and sha256 fields.

    Returns:
        One canonical group key for each input record, in input order.
    """
    groups = []
    parents: dict[str, str] = {}
    first_group_by_hash: dict[str, str] = {}

    def root(group: str) -> str:
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    for row in rows:
        group = row["group_id"]
        groups.append(group)
        parents.setdefault(group, group)
        first = first_group_by_hash.setdefault(row["sha256"], group)
        left, right = sorted((root(group), root(first)))
        parents[right] = left

    return [root(group) for group in groups]
