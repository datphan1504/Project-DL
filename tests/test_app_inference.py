"""APP-01 acceptance tests for the model registry and inference engine."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from app.inference import LIVE, SHOWCASE, InferenceEngine, ShowcaseError, preprocess
from app.registry import (
    EXPLAINABILITY_DIR,
    ROOT,
    CheckpointError,
    CheckpointSpec,
    FrozenModelConfig,
    build_member,
    load_member,
    load_registry,
    verify_checkpoint,
)
from src.data.config import DataConfig
from src.data.cxr_dataset import CXRDataset
from src.data.transforms import build_transform
from src.provenance import sha256_file
from src.research import _predict

NAMES = ["person1_bacteria_1.jpeg", "person1_bacteria_2.jpeg", "IM-0001-0001.jpeg"]


@pytest.fixture(scope="module")
def images(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    """Three non-square grayscale JPEGs; the first two share a group."""
    folder = tmp_path_factory.mktemp("images")
    rng = np.random.default_rng(0)
    paths = []
    for name, shape in zip(NAMES, [(300, 260), (280, 310), (256, 256)]):
        pixels = rng.integers(0, 256, shape, dtype=np.uint8)
        Image.fromarray(pixels, "L").save(folder / name, quality=90)
        paths.append(folder / name)
    return paths


@pytest.fixture(scope="module")
def checkpoints(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, FrozenModelConfig]:
    """One random-weight member per architecture, saved and registered."""
    folder = tmp_path_factory.mktemp("models")
    torch.manual_seed(0)
    members = []
    for architecture in ("resnet18", "densenet121"):
        path = folder / f"{architecture}_fold0.pth"
        torch.save(build_member(architecture).state_dict(), path)
        members.append(
            CheckpointSpec(
                architecture, 0, path.name, sha256_file(path), path.stat().st_size
            )
        )
    return folder, FrozenModelConfig(0.5, "equal probability mean", tuple(members))


def _rows(paths: list[Path]) -> list[dict[str, str]]:
    return [
        {"image_id": p.name, "group_id": p.name, "relative_path": p.name, "label": "0"}
        for p in paths
    ]


def test_registry_reads_frozen_config_and_ten_checksums() -> None:
    registry = load_registry()
    assert registry.threshold == 0.5022352002561092
    assert [m.architecture for m in registry.members] == ["resnet18"] * 5 + [
        "densenet121"
    ] * 5
    assert all(len(m.sha256) == 64 for m in registry.members)


def test_preprocessing_is_identical_to_research_dataset(images: list[Path]) -> None:
    dataset = CXRDataset(images[0].parent, _rows(images), build_transform(DataConfig()))
    expected = torch.stack([dataset[i][0] for i in range(len(images))])
    from_paths = preprocess(images)
    from_pil = preprocess([Image.open(p) for p in images])
    assert from_paths.shape == (3, 3, 224, 224)
    assert torch.equal(from_paths, expected)
    assert torch.equal(from_pil, expected)


def test_live_ensemble_matches_offline_pipeline_on_cpu(
    images: list[Path], checkpoints: tuple[Path, FrozenModelConfig]
) -> None:
    folder = images[0].parent
    model_dir, registry = checkpoints
    engine = InferenceEngine.create(
        LIVE, model_dir=model_dir, device="cpu", registry=registry
    )
    assert engine.mode == LIVE and engine.device.type == "cpu"
    result = engine.predict(images, explain=True)

    dataset = CXRDataset(folder, _rows(images), build_transform(DataConfig()))
    loader = DataLoader(dataset, batch_size=len(images))
    offline = [
        _predict(model, loader, torch.device("cpu"))["p_pneumonia"].to_numpy()
        for _, model in engine.members
    ]
    expected = np.mean(offline, axis=0)
    np.testing.assert_allclose(
        result.images["p_pneumonia"], expected, rtol=0, atol=1e-7
    )
    assert result.images["group_id"].tolist() == [
        "pneumonia:bacteria:1",
        "pneumonia:bacteria:1",
        "normal:im:1",
    ]
    groups = result.groups.set_index("group_id")
    assert groups.loc["pneumonia:bacteria:1", "n_images"] == 2
    assert groups.loc["pneumonia:bacteria:1", "p_pneumonia"] == pytest.approx(
        expected[:2].mean()
    )
    assert groups["prediction"].eq((groups["p_pneumonia"] >= 0.5).astype(int)).all()
    assert set(result.heatmaps) == {"resnet18", "densenet121"}
    for consensus in result.heatmaps.values():
        assert consensus.median_maps.shape == (3, 224, 224)


def test_damaged_or_wrong_version_checkpoint_fails_clearly(
    tmp_path: Path, checkpoints: tuple[Path, FrozenModelConfig]
) -> None:
    source, registry = checkpoints
    resnet, densenet = registry.members
    damaged = tmp_path / resnet.filename
    shutil.copyfile(source / resnet.filename, damaged)
    with damaged.open("r+b") as handle:
        handle.seek(1000)
        byte = handle.read(1)
        handle.seek(1000)
        handle.write(bytes([byte[0] ^ 0xFF]))
    with pytest.raises(CheckpointError, match="SHA-256 mismatch"):
        verify_checkpoint(resnet, damaged)

    truncated = tmp_path / "truncated.pth"
    truncated.write_bytes((source / resnet.filename).read_bytes()[:-10])
    with pytest.raises(CheckpointError, match="truncated or a different version"):
        verify_checkpoint(resnet, truncated)

    with pytest.raises(CheckpointError, match="not found"):
        verify_checkpoint(resnet, tmp_path / "absent.pth")

    # Correct bytes for DenseNet registered as ResNet18: architecture mismatch.
    mislabeled = CheckpointSpec(
        "resnet18", 0, densenet.filename, densenet.sha256, densenet.size_bytes
    )
    with pytest.raises(CheckpointError, match="cannot restore resnet18"):
        load_member(mislabeled, source / densenet.filename)

    shutil.copyfile(source / densenet.filename, tmp_path / densenet.filename)
    with pytest.raises(CheckpointError, match="SHA-256 mismatch"):
        InferenceEngine.create(
            LIVE, model_dir=tmp_path, device="cpu", registry=registry
        )


def test_missing_checkpoints_fall_back_to_frozen_showcase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Hide any real checkpoints in models/ or notebooks/ from the lookup.
    monkeypatch.setattr(
        "app.inference.model_directories", lambda root, model_dir: [tmp_path]
    )
    registry = load_registry()
    with pytest.raises(CheckpointError, match="missing: .*fold"):
        InferenceEngine.create(LIVE, model_dir=tmp_path, registry=registry)
    engine = InferenceEngine.create("auto", model_dir=tmp_path, device="cpu")
    assert engine.mode == SHOWCASE and not engine.members


def test_frozen_showcase_serves_locked_cases_on_cpu() -> None:
    engine = InferenceEngine.create(SHOWCASE, device="cpu")
    cases = pd.read_csv(ROOT / EXPLAINABILITY_DIR / "gradcam_case_manifest.csv")
    result = engine.predict(cases["filename"].tolist(), filenames=cases["filename"])
    assert result.mode == SHOWCASE
    assert result.images["category"].tolist() == ["TN", "FP", "FN", "TP"]
    assert result.images["prediction"].tolist() == cases["prediction"].tolist()
    assert result.groups["prediction"].sum() == 2
    with pytest.raises(ShowcaseError, match="no stored result"):
        engine.predict(["unknown.jpeg"])
