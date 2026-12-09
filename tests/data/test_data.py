import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from PIL import Image

from src.data import (
    DataConfig,
    build_dataloaders,
    build_test_dataloader,
    build_transform,
    load_data_config,
    training_class_counts,
    training_class_weights,
)
from src.data_interventions import LimitResolution, ReencodeJPEG


class DataTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.csv = self.root / "splits.csv"
        self.fields = [
            "image_id",
            "relative_path",
            "label",
            "group_id",
            "partition",
            "fold",
        ]
        self.rows = [
            ("normal", "normal.png", 0, "g0", "development", 1),
            ("positive1", "positive1.png", 1, "g1", "development", 1),
            ("positive2", "positive2.png", 1, "g2", "development", 1),
            ("validation", "validation.png", 0, "g3", "development", 0),
            ("heldout", "heldout.png", 1, "g4", "test", ""),
        ]
        self.image = Image.frombytes(
            "RGB",
            (180, 120),
            bytes((index * 47 + index // 17) % 256 for index in range(180 * 120 * 3)),
        )
        for _, filename, *_ in self.rows:
            self.image.save(self.root / filename)
        self.write_split()
        self.config = DataConfig(image_size=24, batch_size=4)

    def write_split(self):
        with self.csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(self.fields)
            writer.writerows(self.rows)

    def test_weights_use_only_training_rows(self):
        self.assertEqual(training_class_counts(self.csv, self.config), (1, 2))
        self.assertIsNone(training_class_weights(self.csv, self.config))
        weighted = replace(self.config, imbalance="weighted_ce")
        torch.testing.assert_close(
            training_class_weights(self.csv, weighted),
            torch.tensor([1.5, 0.75]),
        )
        with self.assertRaisesRegex(ValueError, "both training classes"):
            training_class_weights(self.csv, replace(weighted, fold=1))

    def test_loaders_return_expected_tensors_and_keep_test_separate(self):
        train, validation = build_dataloaders(self.csv, self.root, self.config)
        images, labels, metadata = next(iter(train))
        self.assertEqual(images.shape, (3, 3, 24, 24))
        self.assertEqual(images.dtype, torch.float32)
        self.assertEqual(labels.dtype, torch.int64)
        self.assertEqual(sorted(labels.tolist()), [0, 1, 1])
        self.assertEqual(
            set(metadata["image_id"]), {"normal", "positive1", "positive2"}
        )
        self.assertEqual(next(iter(validation))[2]["image_id"], ["validation"])
        test = build_test_dataloader(self.csv, self.root, self.config)
        self.assertEqual(next(iter(test))[2]["image_id"], ["heldout"])

    def test_eval_and_inference_match_for_every_preset(self):
        root = Path(__file__).resolve().parents[2]
        baseline = build_transform(self.config)(self.image)
        for path in sorted((root / "configs/data").glob("*.json")):
            with self.subTest(preset=path.name):
                config = load_data_config(path, image_size=24, batch_size=4)
                _, val = build_dataloaders(self.csv, self.root, config)
                images, labels, _ = next(iter(val))
                torch.testing.assert_close(images, next(iter(val))[0], rtol=0, atol=0)
                torch.testing.assert_close(
                    images[0],
                    build_transform(config)(self.image),
                    rtol=0,
                    atol=0,
                )
                self.assertEqual(labels.tolist(), [0])
                if (
                    config.jpeg_quality is not None
                    or config.source_max_side is not None
                ):
                    self.assertFalse(torch.equal(images[0], baseline))

    def test_original_dataset_manifest_uses_historical_split(self) -> None:
        self.fields = [*self.fields[:4], "original_split"]
        self.rows = [
            (*row[:4], split)
            for row, split in zip(self.rows, ("train", "train", "train", "val", "test"))
        ]
        self.write_split()
        train, val = build_dataloaders(self.csv, self.root, self.config)
        test = build_test_dataloader(self.csv, self.root, self.config)
        self.assertEqual(len(train.dataset), 3)
        self.assertEqual(next(iter(val))[2]["image_id"], ["validation"])
        self.assertEqual(next(iter(test))[2]["image_id"], ["heldout"])

    def test_jpeg_reencoding_and_resolution_are_deterministic(self):
        jpeg = ReencodeJPEG(85)
        encoded = jpeg(self.image)
        self.assertEqual((encoded.mode, encoded.size), ("L", self.image.size))
        self.assertEqual(encoded.tobytes(), jpeg(self.image).tobytes())
        self.assertNotEqual(encoded.tobytes(), self.image.convert("L").tobytes())
        self.assertEqual(LimitResolution(30)(self.image).size, (30, 20))
        self.assertEqual(LimitResolution(30)(Image.new("L", (1, 300))).size, (1, 30))
        self.assertEqual(LimitResolution(240)(self.image).size, self.image.size)

    def test_missing_label_and_corrupted_image_fail_with_context(self):
        _, val = build_dataloaders(self.csv, self.root, self.config)
        (self.root / "validation.png").write_bytes(b"not an image")
        with self.assertRaisesRegex(RuntimeError, "validation.*validation.png"):
            next(iter(val))
        image_id, path, _, group_id, partition, fold = self.rows[0]
        self.rows[0] = (image_id, path, "", group_id, partition, fold)
        self.write_split()
        with self.assertRaisesRegex(ValueError, "missing required value"):
            build_dataloaders(self.csv, self.root, self.config)


if __name__ == "__main__":
    unittest.main()
