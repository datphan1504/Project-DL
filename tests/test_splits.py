import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.data.build_splits import (
    duplicate_linked_groups,
    make_assignments,
    overlap,
)
from src.splits import parse_group_id


def sample(image_id, label, group, digest, split="train"):
    return dict(
        image_id=image_id,
        label=label,
        group_id=group,
        sha256=digest,
        original_split=split,
    )


class SplitTests(unittest.TestCase):
    def test_group_parser_distinguishes_subtypes(self):
        self.assertEqual(
            parse_group_id("person003_virus_1.jpeg"), "pneumonia:virus:3"
        )
        self.assertEqual(
            parse_group_id("person3_bacteria_1.jpeg"), "pneumonia:bacteria:3"
        )
        self.assertEqual(parse_group_id("IM-003-0001.jpeg"), "normal:im:3")
        self.assertEqual(
            parse_group_id("NORMAL2-IM-0003-0001.jpeg"), "normal:normal2:3"
        )
        with self.assertRaises(ValueError):
            parse_group_id("unknown.jpeg")

    def test_duplicate_hashes_connect_groups_transitively(self):
        rows = [
            sample("a", "0", "g0", "left"),
            sample("b", "0", "g1", "left"),
            sample("c", "0", "g1", "right"),
            sample("d", "0", "g2", "right"),
            sample("e", "1", "independent", "other"),
        ]
        groups = duplicate_linked_groups(rows)
        self.assertEqual(len(set(groups[:4])), 1)
        self.assertNotEqual(groups[0], groups[4])

    def test_protocol_b_rejects_group_or_hash_leakage(self):
        for column in ("group_id", "sha256"):
            with self.subTest(column=column):
                rows = [
                    sample("a", "0", "g0", "a"),
                    sample("b", "1", "g1", "b"),
                    sample("c", "0", "g2", "c"),
                    sample("d", "1", "g3", "d"),
                ]
                rows[2][column] = rows[0][column]
                with self.assertRaisesRegex(ValueError, "leakage"):
                    make_assignments(
                        rows,
                        [([0, 1], [2, 3]), ([2, 3], [0, 1])],
                        grouped=True,
                    )

    def test_split_cli_validates_manifest_and_repeats_assignments(self):
        script = (
            Path(__file__).resolve().parents[1]
            / "scripts/data/build_splits.py"
        )
        rows = [
            sample(
                f"{label}-{index}",
                label,
                f"group-{label}-{index}",
                f"hash-{label}-{index}",
            )
            for label in ("0", "1")
            for index in range(20)
        ]
        rows[1]["sha256"] = rows[0]["sha256"]
        rows.append(sample("heldout", "0", "heldout", "heldout", split="test"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.csv"

            def run(output):
                return subprocess.run(
                    [
                        sys.executable,
                        str(script),
                        "--manifest",
                        str(manifest),
                        "--output-dir",
                        str(output),
                    ],
                    capture_output=True,
                    text=True,
                )

            def write_manifest():
                with manifest.open(
                    "w", newline="", encoding="utf-8"
                ) as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)

            write_manifest()
            for name in ("first", "second"):
                result = run(root / name)
                self.assertEqual(result.returncode, 0, result.stderr)
            for protocol in ("a", "b"):
                name = f"splits_protocol_{protocol}.csv"
                first = root / "first" / name
                self.assertEqual(
                    first.read_bytes(), (root / "second" / name).read_bytes()
                )
                with first.open(newline="", encoding="utf-8") as handle:
                    output = list(csv.DictReader(handle))
                self.assertEqual(len(output), len(rows))
                self.assertEqual(
                    {row["image_id"] for row in output},
                    {row["image_id"] for row in rows},
                )
                test = [row for row in output if row["partition"] == "test"]
                self.assertEqual(
                    [(row["image_id"], row["fold"]) for row in test],
                    [("heldout", "")],
                )
                if protocol == "b":
                    development = [
                        row
                        for row in output
                        if row["partition"] == "development"
                    ]
                    for fold in map(str, range(5)):
                        train = [
                            row for row in development if row["fold"] != fold
                        ]
                        val = [
                            row for row in development if row["fold"] == fold
                        ]
                        self.assertTrue(val)
                        self.assertEqual(overlap(train, val, "group_id"), 0)
                        self.assertEqual(overlap(train, val, "sha256"), 0)

            rows[-1]["label"] = ""
            write_manifest()
            result = run(root / "invalid")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("empty required value", result.stderr)


if __name__ == "__main__":
    unittest.main()
