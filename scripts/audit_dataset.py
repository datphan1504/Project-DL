"""Audit the original Chest X-Ray splits and optionally export a manifest."""

import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from io import BytesIO
from pathlib import Path

from PIL import Image

from src import dataset


@dataclass(frozen=True)
class _ManifestRow:
    image_id: str
    relative_path: str
    label: int
    class_name: str
    group_id: str
    original_split: str
    sha256: str
    width: int
    height: int


def _audit(root: Path) -> tuple[list[_ManifestRow], list[str], int]:
    rows = []
    issues = []
    parse_errors = 0
    for split, label, path in dataset.iter_dataset_images(root):
        relative = path.relative_to(root).as_posix()
        try:
            group = dataset.parse_group_id(path.name)
            if not group.startswith(f"{label.lower()}:"):
                raise ValueError("filename conflicts with class directory")
        except ValueError as error:
            parse_errors += 1
            issues.append(f"{relative}: {error}")
            continue
        try:
            content = path.read_bytes()
            with Image.open(BytesIO(content), formats=["JPEG"]) as image:
                image.load()
                width, height = image.size
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            issues.append(f"{relative}: could not decode JPEG: {error}")
            continue
        rows.append(
            _ManifestRow(
                path.stem,
                relative,
                dataset.CLASSES.index(label),
                label,
                group,
                split,
                hashlib.sha256(content).hexdigest(),
                width,
                height,
            )
        )
    return rows, issues, parse_errors


def _print_summary(rows: list[_ManifestRow]) -> None:
    counts = Counter((row.original_split, row.class_name) for row in rows)
    print("split,NORMAL,PNEUMONIA,total")
    for split in dataset.SPLITS:
        normal, pneumonia = [counts[split, label] for label in dataset.CLASSES]
        print(f"{split},{normal},{pneumonia},{normal + pneumonia}")

    split_groups = defaultdict(set)
    split_hashes = defaultdict(set)
    subtype_ids = defaultdict(set)
    naive_ids = defaultdict(set)
    for row in rows:
        split_groups[row.group_id].add(row.original_split)
        split_hashes[row.sha256].add(row.original_split)
        if row.class_name == "PNEUMONIA":
            _, subtype, number = row.group_id.split(":")
            subtype_ids[subtype].add(number)
            naive_ids[row.original_split].add(number)

    naive_overlap = len(naive_ids["train"] & naive_ids["test"])
    corrected_train_test = sum(
        {"train", "test"} <= splits for splits in split_groups.values()
    )
    corrected_all = sum(len(splits) > 1 for splits in split_groups.values())
    group_count = len(split_groups)
    reused = len(subtype_ids["bacteria"] & subtype_ids["virus"])
    crossing_hashes = sum(len(splits) > 1 for splits in split_hashes.values())
    table = csv.writer(sys.stdout, lineterminator="\n")
    table.writerow(("group_key", "comparison", "unique_groups", "overlap"))
    table.writerow(("person_number", "train_vs_test", "", naive_overlap))
    table.writerow(
        ("corrected_group", "train_vs_test", group_count, corrected_train_test)
    )
    table.writerow(
        ("corrected_group", "all_original_splits", group_count, corrected_all)
    )
    print(f"Bacteria person numbers: {len(subtype_ids['bacteria'])}")
    print(f"Virus person numbers: {len(subtype_ids['virus'])}")
    print(f"Numbers reused by both subtypes: {reused}")
    print(f"Unique image hashes: {len(split_hashes)}")
    print(f"Hashes spanning original splits: {crossing_hashes}")


def _export_manifest(path: Path, rows: list[_ManifestRow]) -> None:
    if len({row.image_id for row in rows}) != len(rows):
        raise ValueError("Manifest image_id values would not be unique.")
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=[field.name for field in fields(_ManifestRow)],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)


def main() -> int:
    """Run the dataset audit and return a shell-compatible status code.

    Returns:
        Zero after a clean audit, or one if the audit or export fails.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, help="Dataset or mount path.")
    parser.add_argument("--manifest-out", type=Path, help="New CSV path.")
    args = parser.parse_args()
    try:
        root = dataset.find_data_root(args.root_dir)
        rows, issues, parse_errors = _audit(root)
        inspected = len(rows) + len(issues)
        parsed = inspected - parse_errors
        print(f"Dataset root: {root}")
        print(f"Valid JPEG images: {len(rows)}")
        status = f"{parsed}/{inspected} (errors: {parse_errors})"
        print(f"Parsed filenames: {status}")
        print(f"JPEG decoding errors: {len(issues) - parse_errors}")
        _print_summary(rows)
        for issue in issues:
            print(f"ERROR: {issue}")
        if issues or not rows:
            return 1
        if args.manifest_out is not None:
            _export_manifest(args.manifest_out, rows)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
