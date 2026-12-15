"""APP-03 acceptance tests for the Streamlit web demo."""

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from streamlit.testing.v1 import AppTest

from app.api import create_app
from app.inference import LIVE, SHOWCASE, InferenceEngine
from app.registry import CheckpointSpec, FrozenModelConfig, build_member
from app.streamlit_app import (
    DISCLAIMER,
    ApiBackend,
    DemoError,
    LocalBackend,
    image_table,
    load_samples,
    overlay,
    probability_chart,
)
from src.provenance import sha256_file

APP = str(Path(__file__).resolve().parents[1] / "app/streamlit_app.py")
THRESHOLD = "0.587268"


def encode(seed: int, size: tuple[int, int] = (64, 48)) -> bytes:
    """Random grayscale JPEG bytes."""
    pixels = np.random.default_rng(seed).integers(0, 256, size[::-1], dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, "L").save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def live_engine(tmp_path_factory: pytest.TempPathFactory) -> InferenceEngine:
    """Live ensemble of one random-weight member per architecture."""
    folder = tmp_path_factory.mktemp("models")
    torch.manual_seed(0)
    members = []
    for architecture in ("resnet18", "densenet121"):
        path = folder / f"{architecture}_fold0.pth"
        torch.save(build_member(architecture).state_dict(), path)
        size = path.stat().st_size
        members.append(
            CheckpointSpec(architecture, 0, path.name, sha256_file(path), size)
        )
    registry = FrozenModelConfig(0.5, "equal probability mean", tuple(members))
    return InferenceEngine.create(
        LIVE, model_dir=folder, device="cpu", registry=registry
    )


def page_text(app: AppTest) -> str:
    """All visible text elements of a rendered page."""
    parts = [element.value for element in app.markdown]
    parts += [element.value for element in app.caption]
    parts += [element.value for element in app.warning]
    parts += [element.value for element in app.info]
    parts += [element.value for element in app.subheader]
    parts += [f"{m.label} {m.value}" for m in app.metric]
    return "\n".join(map(str, parts))


def test_showcase_samples_are_verified_and_complete() -> None:
    samples = load_samples()
    assert [s.category for s in samples] == ["TN", "FP", "FN", "TP"]
    assert [s.class_name for s in samples] == [
        "NORMAL",
        "NORMAL",
        "PNEUMONIA",
        "PNEUMONIA",
    ]
    assert all(s.path.is_file() for s in samples)


def test_ui_shows_threshold_and_disclaimer_on_result_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("API_URL", raising=False)
    monkeypatch.setenv("CXR_INFERENCE_MODE", SHOWCASE)
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert THRESHOLD in page_text(app) and DISCLAIMER in page_text(app)

    for index, (category, label) in enumerate(
        [("TN", "NORMAL"), ("FP", "PNEUMONIA"), ("FN", "NORMAL"), ("TP", "PNEUMONIA")]
    ):
        app.selectbox[0].select_index(index).run()
        app.button[0].click().run()
        assert not app.exception and not app.error
        text = page_text(app)
        assert f"Kết quả ca {category}" in text and f"{label}</div>" in text
        assert f"Ngưỡng khóa OOF {THRESHOLD}" in text
        assert DISCLAIMER in [w.value for w in app.warning]
        assert "Thời gian suy luận" in text and "ms" in text
        table = app.dataframe[0].value
        assert table[["ResNet18", "DenseNet121"]].notna().all().all()


def test_local_backend_scores_many_images_as_one_case(
    live_engine: InferenceEngine,
) -> None:
    files = [(f"person1_bacteria_{i}.jpeg", encode(i)) for i in range(4)]
    result = LocalBackend(live_engine).predict(files, "ca-7", gradcam=True)
    assert result["group_id"] == "ca-7" and len(result["images"]) == 4
    probs = [image["p_pneumonia"] for image in result["images"]]
    assert result["p_group"] == pytest.approx(np.mean(probs))
    table = image_table(result)
    assert list(table.columns) == [
        "Ảnh",
        "ResNet18",
        "DenseNet121",
        "Ensemble",
        "Drift",
    ]
    encoded = result["images"][0]["gradcam_png_base64"]["resnet18"]
    blended = overlay(files[0][1], encoded, 0.4)
    assert blended.size == (224, 224) and blended.mode == "RGB"
    probability_chart(result["p_group"], 0.5).to_dict()


def test_api_backend_matches_local_backend(live_engine: InferenceEngine) -> None:
    files = [("person2_virus_1.jpeg", encode(9)), ("person2_virus_2.jpeg", encode(8))]
    local = LocalBackend(live_engine).predict(files, "case", gradcam=False)
    with TestClient(create_app(live_engine)) as client:
        remote = ApiBackend("http://testserver", client=client)
        assert remote.info()["mode"] == LIVE
        result = remote.predict(files, "case", gradcam=False)
    assert result["p_group"] == pytest.approx(local["p_group"])
    assert result["prediction"] == local["prediction"]


def test_backends_report_bad_input_as_demo_error(live_engine: InferenceEngine) -> None:
    with pytest.raises(DemoError, match="empty file"):
        LocalBackend(live_engine).predict([("a.jpeg", b"")], "case", False)
    with TestClient(create_app(live_engine)) as client:
        remote = ApiBackend("http://testserver", client=client)
        with pytest.raises(DemoError, match="API 400: .*not a valid"):
            remote.predict([("a.jpeg", b"text")], "case", False)
