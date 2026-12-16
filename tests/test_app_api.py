"""APP-02 acceptance tests for the FastAPI model-serving backend."""

import base64
import io
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.api import MAX_FILE_BYTES, MAX_FILES, create_app
from app.inference import LIVE, SHOWCASE, InferenceEngine
from app.registry import CheckpointSpec, FrozenModelConfig, build_member
from src.provenance import sha256_file

TN = "NORMAL2-IM-0277-0001.jpeg"  # p = 0.5017 < locked threshold
FP = "NORMAL2-IM-0364-0001.jpeg"  # p = 0.5131
TP = "person1655_virus_2861.jpeg"  # p = 0.5996


def encode(size: tuple[int, int] = (64, 48), fmt: str = "JPEG", seed: int = 0) -> bytes:
    """Random grayscale image bytes."""
    pixels = np.random.default_rng(seed).integers(0, 256, size[::-1], dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, "L").save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def showcase() -> TestClient:
    """API over the frozen showcase, as on a CPU machine without checkpoints."""
    engine = InferenceEngine.create(SHOWCASE, device="cpu")
    with TestClient(create_app(engine), raise_server_exceptions=False) as client:
        yield client


@pytest.fixture(scope="module")
def live(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    """API over a live ensemble of one random-weight member per architecture."""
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
    engine = InferenceEngine.create(
        LIVE, model_dir=folder, device="cpu", registry=registry
    )
    with TestClient(create_app(engine), raise_server_exceptions=False) as client:
        yield client


def test_openapi_docs_and_info_endpoints(showcase: TestClient) -> None:
    assert showcase.get("/docs").status_code == 200
    paths = showcase.get("/openapi.json").json()["paths"]
    assert {"/health", "/model-info", "/predict", "/metrics"} <= set(paths)
    assert showcase.get("/health").json() == {"status": "ok", "mode": SHOWCASE}
    info = showcase.get("/model-info").json()
    assert info["threshold"] == 0.5022352002561092
    assert info["checkpoints_registered"] == 10
    assert info["artifact_status"] == "showcase_only"
    assert len(info["members"]) == 10


def test_showcase_predicts_one_case_from_several_images(showcase: TestClient) -> None:
    files = [
        ("files", (TN, encode(), "image/jpeg")),
        ("files", (TP, encode(fmt="PNG"), "image/png")),
    ]
    response = showcase.post("/predict", files=files, data={"group_id": "patient-7"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == SHOWCASE and body["group_id"] == "patient-7"
    p = [image["p_pneumonia"] for image in body["images"]]
    assert body["p_group"] == pytest.approx(np.mean(p))
    assert body["prediction"] == 1 and body["label"] == "PNEUMONIA"
    assert (
        body["latency_ms"] >= 0 and "not a medical device" in body["disclaimer"].lower()
    )

    single = showcase.post("/predict", files=[("files", (TN, encode(), "image/jpeg"))])
    assert single.json()["label"] == "NORMAL"


@pytest.mark.parametrize(
    ("files", "status", "message"),
    [
        ([], 422, "files"),
        ([("files", (TN, b"", "image/jpeg"))], 400, "empty file"),
        ([("files", (TN, b"not an image", "image/jpeg"))], 400, "not a valid"),
        ([("files", (TN, encode()[:200], "image/jpeg"))], 400, "not a valid"),
        ([("files", (TN, encode(fmt="GIF"), "image/gif"))], 400, "not JPEG or PNG"),
        ([("files", (TN, b"\0" * (MAX_FILE_BYTES + 1), "image/jpeg"))], 400, "exceeds"),
        ([("files", (TN, encode(), "image/jpeg"))] * (MAX_FILES + 1), 400, "At most"),
        ([("files", ("unknown.jpeg", encode(), "image/jpeg"))], 422, "no stored"),
    ],
)
def test_bad_input_returns_4xx_not_500(
    showcase: TestClient, files: list, status: int, message: str
) -> None:
    before = showcase.get("/metrics").json()
    response = showcase.post("/predict", files=files or None, data={"gradcam": "0"})
    assert response.status_code == status, response.text
    assert message in response.json()["detail"]
    after = showcase.get("/metrics").json()
    assert after["input_errors"] == before["input_errors"] + 1
    assert after["server_errors"] == 0


def test_oversized_body_is_rejected_before_parsing() -> None:
    engine = InferenceEngine.create(SHOWCASE, device="cpu")
    with TestClient(create_app(engine, max_body_bytes=10_000)) as client:
        files = [("files", (TN, encode((200, 200)), "image/png"))]
        response = client.post("/predict", files=files)
    assert response.status_code == 400
    assert "exceeds" in response.json()["detail"]


def test_uploads_stay_in_memory(
    showcase: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_disk(self: tempfile.SpooledTemporaryFile) -> None:
        raise AssertionError("upload spooled to disk")

    monkeypatch.setattr(tempfile.SpooledTemporaryFile, "rollover", no_disk)
    monkeypatch.chdir(tmp_path)
    temp_before = set(os.listdir(tempfile.gettempdir()))
    large = encode((1800, 1500), fmt="PNG")  # ~2.7 MB, above Starlette's 1 MB spool
    assert len(large) > 2 * 1024 * 1024
    response = showcase.post("/predict", files=[("files", (FP, large, "image/png"))])
    assert response.status_code == 200, response.text
    assert list(tmp_path.iterdir()) == []
    new = set(os.listdir(tempfile.gettempdir())) - temp_before
    assert not [name for name in new if name.startswith("tmp")]


def test_live_predict_with_gradcam_and_metrics(live: TestClient) -> None:
    files = [
        ("files", ("person1_bacteria_1.jpeg", encode(seed=1), "image/jpeg")),
        ("files", ("person1_bacteria_2.jpeg", encode((50, 70), seed=2), "image/jpeg")),
    ]
    response = live.post("/predict", files=files, data={"gradcam": "true"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["mode"] == LIVE and body["threshold"] == 0.5
    for image in body["images"]:
        family = (image["p_resnet18"] + image["p_densenet121"]) / 2
        assert image["p_pneumonia"] == pytest.approx(family)
        for encoded in image["gradcam_png_base64"].values():
            heatmap = Image.open(io.BytesIO(base64.b64decode(encoded)))
            assert heatmap.size == (224, 224)
    assert body["prediction"] == int(body["p_group"] >= 0.5)
    assert live.get("/model-info").json()["artifact_status"] == "verified"

    metrics = live.get("/metrics").json()
    assert metrics["predict_requests"] == 1 and metrics["images_scored"] == 2
    assert metrics["latency_mean_ms"] > 0 and metrics["latency_p95_ms"] > 0
    assert metrics["positive_rate"] == body["prediction"]
