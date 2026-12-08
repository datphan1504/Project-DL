import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from src import splits
from src.data import DataConfig, build_dataloaders, build_test_dataloader


class HoldoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for split in ("train", "val", "test"):
            for label in ("NORMAL", "PNEUMONIA"):
                (self.root / split / label).mkdir(parents=True)
        for index in range(1, 23):
            split = {21: "val", 22: "test"}.get(index, "train")
            names = ("NORMAL", f"IM-{index}-0001.jpeg"), (
                "PNEUMONIA",
                f"person{index}_bacteria_0001.jpeg",
            )
            for label_id, (label, filename) in enumerate(names):
                brightness = 3 * (2 * index + label_id)
                image = Image.new("L", (8, 8), brightness)
                image.save(self.root / split / label / filename)
        self.manifest = splits.build_manifest(self.root)

    def test_both_protocols_retain_test_and_b_prevents_leakage(self) -> None:
        original_train = self.manifest.original_split.eq("train")
        mark = original_train & self.manifest.label.eq(0)
        first_two = self.manifest.index[mark][:2]
        self.manifest.loc[first_two, "sha256"] = "repeated"
        for protocol in (splits.PROTOCOL_A, splits.PROTOCOL_B):
            with self.subTest(protocol=protocol):
                assigned = splits.make_splits(self.manifest, protocol)
                pd.testing.assert_frame_equal(
                    assigned, splits.make_splits(self.manifest, protocol)
                )
                self.assertEqual(len(assigned), len(self.manifest))
                self.assertEqual(
                    assigned["split"].eq("test").tolist(),
                    self.manifest["original_split"].eq("test").tolist(),
                )
                if protocol == splits.PROTOCOL_B:
                    self.assertEqual(splits.count_leaked_groups(assigned), 0)
                    groups = assigned.loc[first_two, "split"]
                    self.assertEqual(groups.nunique(), 1)

    def test_manifest_rejects_bad_groups_classes_and_test_leak(self) -> None:
        with self.assertRaisesRegex(ValueError, "group_id"):
            splits.make_splits(self.manifest.drop(columns="group_id"))
        with self.assertRaisesRegex(ValueError, "both development classes"):
            splits.make_splits(self.manifest.loc[self.manifest["label"].eq(0)])
        invalid = self.manifest.copy()
        test = invalid["original_split"].eq("test")
        invalid.loc[test, "group_id"] = invalid.iloc[0]["group_id"]
        with self.assertRaisesRegex(ValueError, "overlaps development"):
            splits.make_splits(invalid)

    def test_holdout_csv_can_feed_current_dataloaders(self) -> None:
        config = DataConfig(image_size=16, batch_size=4)
        assigned = splits.make_splits(self.manifest)
        output = splits.save_manifest(assigned, self.root / "out/holdout.csv")
        with output.open(encoding="utf-8") as handle:
            header = set(handle.readline().strip().split(","))
        self.assertTrue({"path", "label", "group_id", "split"} <= header)
        train, val = build_dataloaders(output, self.root, config)
        for name, loader in (("train", train), ("val", val)):
            count = assigned["split"].eq(name).sum()
            self.assertEqual(len(loader.dataset), int(count))
        images, labels, _ = next(iter(val))
        self.assertEqual(images.shape, (4, 3, 16, 16))
        self.assertEqual(labels.dtype, torch.int64)
        test = build_test_dataloader(output, self.root, config)
        self.assertEqual(len(test.dataset), 2)
        with self.assertRaisesRegex(ValueError, "fold 0"):
            build_dataloaders(output, self.root, DataConfig(fold=1))
