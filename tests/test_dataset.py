import csv
from pathlib import Path

import pytest
import torch
from PIL import Image
from torchvision import transforms

from src.data import DataConfig, build_training_loaders, build_transform
from src.dataset import find_data_root, iter_dataset_images


@pytest.mark.parametrize(
    "layout",
    [
        "owner-dataset/chest_xray",
        "datasets/owner/owner-dataset/chest_xray",
        "drive/MyDrive/group/chest_xray",
    ],
)
def test_mount_skips_junk_and_nested_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    root = tmp_path / layout
    for tree in (root, root / "chest_xray", tmp_path / "__MACOSX"):
        for split in ("train", "val", "test"):
            for label in ("NORMAL", "PNEUMONIA"):
                path = tree / split / label
                path.mkdir(parents=True)
                Image.new("L", (12, 8)).save(path / "IM-1-0001.jpeg")
                (path / "._ignored.jpeg").write_bytes(b"macOS metadata")
    found = find_data_root(tmp_path)
    assert found == root.resolve()
    assert len(list(iter_dataset_images(found))) == 6
    monkeypatch.setenv("CXR_DATA_ROOT", str(tmp_path))
    assert find_data_root() == found


@pytest.mark.parametrize("resize", ["letterbox", "stretch"])
@pytest.mark.parametrize("policy", ["none", "paper", "advanced"])
def test_transform_contract_and_eval_determinism(
    resize: str, policy: str
) -> None:
    image = Image.frombytes(
        "RGB", (32, 16), bytes(index % 251 for index in range(32 * 16 * 3))
    )
    config = DataConfig(image_size=24, resize=resize, augmentation=policy)
    evaluation = build_transform(config)
    tensor = evaluation(image)
    assert tensor.shape == (3, 24, 24)
    assert tensor.dtype == torch.float32
    torch.testing.assert_close(tensor, evaluation(image.convert("L")))
    torch.testing.assert_close(tensor, evaluation(image), rtol=0, atol=0)
    training = build_transform(config, training=True)
    assert not any(
        isinstance(op, transforms.RandomVerticalFlip)
        for op in training.transforms
    )
    if policy == "none":
        torch.testing.assert_close(training(image), tensor, rtol=0, atol=0)
    else:
        assert training(image).shape == tensor.shape
    means = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    raw = ((tensor * std + means) * 255).round().to(torch.uint8)
    assert torch.equal(raw[0], raw[1]) and torch.equal(raw[0], raw[2])


def test_verify_paths_uses_only_train_and_validation(tmp_path: Path) -> None:
    manifest = tmp_path / "holdout.csv"
    with manifest.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            ("image_id", "relative_path", "label", "group_id", "split")
        )
        writer.writerows(
            [
                ("gray", "gray.png", 0, "g0", "train"),
                ("rgb", "rgb.png", 1, "g1", "train"),
                ("val", "gray.png", 0, "g2", "val"),
                ("heldout", "missing.png", 1, "g3", "test"),
            ]
        )
    Image.new("L", (12, 8), 120).save(tmp_path / "gray.png")
    Image.new("RGB", (12, 8), (120, 120, 120)).save(tmp_path / "rgb.png")
    config = DataConfig(image_size=20, augmentation="none")
    bundle = build_training_loaders(
        manifest, tmp_path, config, verify_paths=True
    )
    images, labels, _ = next(iter(bundle.train))
    assert images.shape == (2, 3, 20, 20)
    assert images.dtype == torch.float32 and labels.dtype == torch.int64
    assert torch.equal(images[0], images[1])
    (tmp_path / "rgb.png").unlink()
    with pytest.raises(FileNotFoundError, match="Missing image rgb"):
        build_training_loaders(manifest, tmp_path, config, verify_paths=True)
