"""APP-04 acceptance tests for drift warnings and inference telemetry."""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from streamlit.testing.v1 import AppTest

from app.api import create_app
from app.inference import SHOWCASE, InferenceEngine
from app.monitoring import (
    MONITORED,
    DriftReference,
    Monitor,
    TelemetryLog,
    check_drift,
    image_profile,
)
from app.registry import EXPLAINABILITY_DIR, ROOT
from src.evaluation.nuisance_features import extract, extract_bytes

SHOWCASE_DIR = ROOT / EXPLAINABILITY_DIR / "showcase"
TN = "NORMAL2-IM-0277-0001.jpeg"
APP = str(ROOT / "app/streamlit_app.py")


def variant(kind: str) -> bytes:
    """Re-encode the TN showcase radiograph with one abnormal property."""
    with Image.open(SHOWCASE_DIR / TN) as source:
        image = source.convert("L")
        buffer = io.BytesIO()
        if kind == "compressed":
            image.save(buffer, "JPEG", quality=5)
        elif kind == "tiny":
            image.resize((120, 100)).save(buffer, "JPEG", quality=95)
        elif kind == "flat":
            pixels = np.asarray(image, dtype=float) * 0.08 + 110
            Image.fromarray(pixels.astype(np.uint8), "L").save(
                buffer, "JPEG", quality=95
            )
        else:
            raise ValueError(kind)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def reference() -> DriftReference:
    """Committed training reference."""
    return DriftReference.load()


@pytest.fixture
def log(tmp_path: Path) -> TelemetryLog:
    """Empty telemetry log in a temporary folder."""
    return TelemetryLog(tmp_path / "logs" / "inference_telemetry.jsonl")


@pytest.fixture
def client(log: TelemetryLog) -> TestClient:
    """Showcase API writing telemetry to ``log``."""
    engine = InferenceEngine.create(SHOWCASE, device="cpu")
    with TestClient(create_app(engine, monitor=Monitor(log=log))) as test_client:
        yield test_client


def test_bytes_features_match_file_features() -> None:
    """In-memory extraction reuses the research nuisance features unchanged."""
    path = SHOWCASE_DIR / TN
    from_file = extract(path)
    from_bytes = extract_bytes(path.read_bytes())
    for name, value in from_file.items():
        if name != "path":
            assert from_bytes[name] == pytest.approx(value), name
    assert from_bytes["format"] == "JPEG"
    assert 1 <= from_bytes["estimated_jpeg_quality"] <= 100


def test_reference_covers_training_split(reference: DriftReference) -> None:
    """The reference was built from all 5,216 training images."""
    assert reference.n_images == 5216
    assert "original_split=train" in reference.source
    for name in MONITORED:
        low, high = reference.bounds(name)
        assert low <= high, name


@pytest.mark.parametrize(
    ("kind", "feature"),
    [
        ("compressed", "estimated_jpeg_quality"),
        ("tiny", "width"),
        ("tiny", "height"),
        ("flat", "intensity_std"),
    ],
)
def test_abnormal_inputs_are_flagged(
    reference: DriftReference, kind: str, feature: str
) -> None:
    """Heavy JPEG compression, small size and low contrast raise a flag."""
    flags = check_drift(image_profile(variant(kind)), reference)
    flagged = {flag.feature: flag for flag in flags}
    assert feature in flagged
    flag = flagged[feature]
    assert not flag.low <= flag.value <= flag.high
    assert "training range" in flag.message


def test_png_skips_jpeg_quality(reference: DriftReference) -> None:
    """A lossless PNG has no JPEG table and is not flagged for compression."""
    with Image.open(SHOWCASE_DIR / TN) as source:
        buffer = io.BytesIO()
        source.save(buffer, "PNG")
    profile = image_profile(buffer.getvalue())
    assert np.isnan(profile["estimated_jpeg_quality"])
    features = {flag.feature for flag in check_drift(profile, reference)}
    assert "estimated_jpeg_quality" not in features


def test_api_returns_drift_warning(client: TestClient) -> None:
    """``/predict`` reports drift per image and for the case."""
    normal = (SHOWCASE_DIR / TN).read_bytes()
    clean = client.post("/predict", files=[("files", (TN, normal, "image/jpeg"))])
    assert clean.status_code == 200
    assert clean.json()["drift_warning"] is False

    response = client.post(
        "/predict", files=[("files", (TN, variant("compressed"), "image/jpeg"))]
    )
    assert response.status_code == 200
    body = response.json()
    assert body["drift_warning"] is True
    image = body["images"][0]
    assert image["drift_warning"] is True
    assert "estimated_jpeg_quality" in {f["feature"] for f in image["drift_flags"]}


def test_telemetry_has_no_image_data(client: TestClient, log: TelemetryLog) -> None:
    """One JSON line per image with hashes and statistics, never pixels."""
    data = (SHOWCASE_DIR / TN).read_bytes()
    files = [("files", (TN, data, "image/jpeg")), ("files", (TN, data, "image/jpeg"))]
    body = client.post("/predict", files=files, data={"group_id": "patient-42"}).json()

    lines = log.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    for record in records:
        assert set(record) >= {
            "timestamp",
            "sha256",
            "file_size_bytes",
            "width",
            "height",
            "jpeg_quality",
            "p_pneumonia",
            "latency_ms",
            "drift_warning",
        }
        assert record["file_size_bytes"] == len(data)
        assert record["p_pneumonia"] == pytest.approx(body["images"][0]["p_pneumonia"])
        assert len(record["sha256"]) == 64
    assert records[0]["request_id"] == records[1]["request_id"]

    text = log.path.read_text(encoding="utf-8")
    assert TN not in text and "patient-42" not in text
    assert max(len(line) for line in lines) < 1024  # statistics only, no pixels


def test_log_reader_and_failed_writes(log: TelemetryLog, tmp_path: Path) -> None:
    """Malformed lines are skipped; an unwritable log only warns."""
    assert log.read().empty
    log.append([{"timestamp": "2026-01-01T00:00:00+00:00", "value": float("nan")}])
    with log.path.open("a", encoding="utf-8") as handle:
        handle.write("not json\n")
    frame = log.read()
    assert len(frame) == 1 and frame["value"].isna().all()

    blocked = tmp_path / "file"
    blocked.write_text("x")
    with pytest.warns(UserWarning, match="telemetry not written"):
        TelemetryLog(blocked / "sub" / "log.jsonl").append([{"a": 1}])


def test_monitoring_tab_reads_log(
    telemetry_log: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A UI prediction is logged and summarised in the Monitoring tab."""
    monkeypatch.setenv("CXR_INFERENCE_MODE", SHOWCASE)
    monkeypatch.delenv("API_URL", raising=False)
    telemetry_log.unlink(missing_ok=True)

    app = AppTest.from_file(APP, default_timeout=120).run()
    assert any("Chưa có lượt suy luận" in info.value for info in app.info)
    app.button[0].click().run()
    assert not app.exception

    records = TelemetryLog(telemetry_log).read()
    assert len(records) == 1
    tab = app.tabs[1]
    assert tab.label == "Monitoring"
    labels = [metric.label for metric in tab.metric]
    assert labels == [
        "Ảnh đã chấm",
        "Số ca",
        "Ảnh bị cảnh báo drift",
        "Độ trễ trung vị",
    ]
    assert tab.metric[0].value == "1"
    assert records["sha256"].iloc[0][:12] in tab.dataframe[-1].value["sha256"].tolist()


def test_ui_shows_drift_warning(log: TelemetryLog) -> None:
    """The result view lists the drifted feature in Vietnamese."""
    from app.streamlit_app import LocalBackend, drift_text

    backend = LocalBackend(
        InferenceEngine.create(SHOWCASE, device="cpu"), Monitor(log=log)
    )
    result = backend.predict([(TN, variant("compressed"))], "ca-1", False)
    assert result["drift_warning"] is True
    text = drift_text(result)
    assert "Cảnh báo lệch phân phối" in text
    assert "Chất lượng nén JPEG" in text
