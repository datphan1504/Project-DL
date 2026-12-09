import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from src.dataset import CLASSES, SPLITS, iter_dataset_images

PROJECT = Path(__file__).resolve().parents[2]


def _make_dataset(root: Path) -> None:
    for index, split in enumerate(SPLITS, start=1):
        for label in CLASSES:
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            filename = f"IM-{index}-0001.jpeg"
            if label == "PNEUMONIA":
                subtype = "virus" if split == "test" else "bacteria"
                person = 1 if split in ("train", "test") else 2
                filename = f"person{person}_{subtype}_{index}.jpeg"
            Image.new("L", (8, 8), index * 40).save(folder / filename)


class IngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name).resolve()

    def test_audit_explains_false_overlap_and_can_export(self) -> None:
        root = self.work / "chest_xray"
        _make_dataset(root)
        output = self.work / "manifest.csv"
        command = [
            sys.executable,
            "-m",
            "scripts.audit_dataset",
            "--root-dir",
            str(root),
            "--manifest-out",
            str(output),
        ]
        result = subprocess.run(
            command, cwd=PROJECT, check=True, capture_output=True, text=True
        )
        self.assertIn("Parsed filenames: 6/6 (errors: 0)", result.stdout)
        self.assertIn("person_number,train_vs_test,,1", result.stdout)
        self.assertIn("corrected_group,all_original_splits,6,0", result.stdout)
        self.assertEqual(len(output.read_text().splitlines()), 7)

    def test_archive_excludes_nested_and_resource_fork_entries(self) -> None:
        root = self.work / "chest_xray"
        _make_dataset(root)
        archive = self.work / "sample.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            for _, _, image in iter_dataset_images(root):
                relative = image.relative_to(root).as_posix()
                bundle.write(image, f"chest_xray/{relative}")
                bundle.write(image, f"chest_xray/chest_xray/{relative}")
            bundle.writestr("chest_xray/train/NORMAL/._ignored.jpeg", b"junk")
            bundle.writestr("chest_xray/__MACOSX/._ignored.jpeg", b"junk")
        target = self.work / "download"
        args = [
            os.environ.get("BASH") or "bash",
            "scripts/download_data.sh",
            "--output-dir",
            str(target),
            "--archive",
            str(archive),
        ]
        env = {**os.environ, "PYTHON": sys.executable}
        result = subprocess.run(
            args,
            cwd=PROJECT,
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertIn("Extracted 6 JPEG files", result.stdout)
        self.assertEqual(len(list((target / "chest_xray").rglob("*.jpeg"))), 6)
        repeat = subprocess.run(
            args,
            cwd=PROJECT,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(repeat.returncode, 1)
        self.assertIn("already exists", repeat.stderr)


if __name__ == "__main__":
    unittest.main()
