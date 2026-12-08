"""Create image-level and group-aware validation folds from manifest.csv."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


N_FOLDS = 5
SEED = 42
REQUIRED_FIELDS = {"image_id", "label", "group_id", "original_split", "sha256"}


def duplicate_linked_groups(rows):
    """Keep filename groups connected by an exact image duplicate together."""
    parents = {row["group_id"]: row["group_id"] for row in rows}
    first_group_by_hash = {}

    def root(group):
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    for row in rows:
        group = row["group_id"]
        first_group = first_group_by_hash.setdefault(row["sha256"], group)
        left, right = sorted((root(group), root(first_group)))
        parents[right] = left

    return [root(row["group_id"]) for row in rows]


def overlap(left, right, column):
    return len({row[column] for row in left} & {row[column] for row in right})


def make_assignments(development, validation_splits, *, grouped):
    assignments = {}
    stats = []
    for fold, (train_indices, val_indices) in enumerate(validation_splits):
        train = [development[index] for index in train_indices]
        val = [development[index] for index in val_indices]
        labels = Counter(row["label"] for row in val)
        if set(labels) != {"0", "1"} or {row["label"] for row in train} != {"0", "1"}:
            raise ValueError(f"Fold {fold} needs both classes in train and validation.")

        group_overlap = overlap(train, val, "group_id")
        hash_overlap = overlap(train, val, "sha256")
        if grouped and (group_overlap or hash_overlap):
            raise ValueError(f"Protocol B has group or image leakage in fold {fold}.")

        for row in val:
            image_id = row["image_id"]
            if image_id in assignments:
                raise ValueError(f"Image assigned to multiple validation folds: {image_id}")
            assignments[image_id] = fold
        stats.append((fold, len(val), labels["0"], labels["1"], group_overlap, hash_overlap))

    if len(assignments) != len(development):
        raise ValueError("Every development image must have one validation fold.")
    return assignments, stats


def main():
    data_artifacts = Path(__file__).resolve().parents[2] / "artifacts" / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=data_artifacts / "manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=data_artifacts)
    args = parser.parse_args()

    with args.manifest.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = REQUIRED_FIELDS.difference(fields)
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(sorted(missing))}")
        rows = sorted(reader, key=lambda row: row["image_id"])

    if any(not row.get(field) for row in rows for field in REQUIRED_FIELDS):
        raise ValueError("Manifest contains an empty required value.")
    if len(rows) != len({row["image_id"] for row in rows}):
        raise ValueError("Manifest image_id values must be unique.")
    if {row["label"] for row in rows} != {"0", "1"}:
        raise ValueError("Manifest must use both binary labels, 0 and 1.")
    if {row["original_split"] for row in rows} - {"train", "val", "test"}:
        raise ValueError("Manifest has an unexpected original_split.")

    development = [row for row in rows if row["original_split"] != "test"]
    test = [row for row in rows if row["original_split"] == "test"]
    if not development or not test:
        raise ValueError("Both the development pool and the original test split are required.")
    if overlap(development, test, "group_id") or overlap(development, test, "sha256"):
        raise ValueError("Original test overlaps development by group_id or SHA-256.")

    labels = [int(row["label"]) for row in development]
    options = {"n_splits": N_FOLDS, "shuffle": True, "random_state": SEED}
    protocol_a = StratifiedKFold(**options).split(development, labels)
    protocol_b = StratifiedGroupKFold(**options).split(
        development, labels, groups=duplicate_linked_groups(development)
    )
    results = {
        "a": make_assignments(development, protocol_a, grouped=False),
        "b": make_assignments(development, protocol_b, grouped=True),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for protocol, (assignments, stats) in results.items():
        output = args.output_dir / f"splits_protocol_{protocol}.csv"
        with output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[*fields, "partition", "fold"], lineterminator="\n")
            writer.writeheader()
            for row in rows:
                fold = assignments.get(row["image_id"])
                partition = "test" if fold is None else "development"
                writer.writerow({**row, "partition": partition, "fold": fold})

        print(f"Protocol {protocol.upper()} · {len(development)} development · {len(test)} test · seed {SEED}")
        print("fold,val_images,normal,pneumonia,shared_groups,shared_hashes")
        for result in stats:
            print(",".join(map(str, result)))


if __name__ == "__main__":
    main()
