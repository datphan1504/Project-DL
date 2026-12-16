"""Streamlit web demo for the frozen chest X-ray ensemble.

Run with ``streamlit run app/streamlit_app.py``. When ``API_URL`` is set the
demo calls the FastAPI backend (full-stack deployment); otherwise it calls
``app/inference.py`` in process (standalone deployment). Both paths return
the same ``PredictResponse`` payload, including ``drift_warning``. The
Monitoring tab reads the telemetry JSONL written by ``app/monitoring.py``.
"""

from __future__ import annotations

import base64
import csv
import io
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from fastapi import HTTPException
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api import MAX_FILES, describe_engine, serve_case  # noqa: E402
from app.inference import LIVE, InferenceEngine  # noqa: E402
from app.monitoring import Monitor, TelemetryLog  # noqa: E402
from app.registry import EXPLAINABILITY_DIR, ROOT  # noqa: E402
from src.provenance import sha256_file  # noqa: E402

API_URL_ENV = "API_URL"
MODE_ENV = "CXR_INFERENCE_MODE"
SHOWCASE_DIR = ROOT / EXPLAINABILITY_DIR
DISCLAIMER = (
    "Nguyên mẫu nghiên cứu phục vụ học tập. KHÔNG phải thiết bị y tế và "
    "KHÔNG thay thế chẩn đoán lâm sàng của bác sĩ."
)
LIMITATIONS = [
    "Benchmark là tập test đã được xem nhiều lần, không phải holdout chưa chạm.",
    "Dữ liệu có đường tắt JPEG: ảnh NORMAL tập train được lưu ở chất lượng "
    "nén khác các ảnh còn lại.",
    "Lệch miền tập trung ở lớp NORMAL; ảnh từ máy chụp hoặc bệnh viện khác "
    "có thể cho kết quả kém tin cậy.",
    "Grad-CAM giải thích logit của model, không phải vị trí tổn thương đã "
    "được kiểm chứng lâm sàng.",
]
CATEGORY_TEXT = {
    "TN": "TN: NORMAL, model đoán đúng (điểm sát ngưỡng)",
    "FP": "FP khó: NORMAL bị đoán PNEUMONIA",
    "FN": "FN duy nhất: PNEUMONIA bị bỏ sót",
    "TP": "TP: PNEUMONIA, model đoán đúng",
}
FEATURE_TEXT = {
    "width": "Chiều rộng ảnh (px)",
    "height": "Chiều cao ảnh (px)",
    "aspect": "Tỉ lệ khung (rộng/cao)",
    "estimated_jpeg_quality": "Chất lượng nén JPEG",
    "file_size_per_pixel": "Dung lượng trên mỗi pixel (byte)",
    "noise_estimate": "Mức nhiễu",
    "intensity_std": "Độ tương phản (độ lệch chuẩn cường độ)",
}
# Single-hue sequential ramp (light to dark blue) for heatmap overlays.
HEAT = LinearSegmentedColormap.from_list(
    "heat", ["#cce3fd", "#84b9f3", "#2370cd", "#0e3d7e"]
)
BLUE, ORANGE, INK, TRACK = "#257de0", "#f47230", "#191919", "#e7e7e7"


class DemoError(RuntimeError):
    """A prediction request was rejected; the message is user-facing."""


class Backend(Protocol):
    """Prediction source used by the UI."""

    name: str

    def info(self) -> dict[str, Any]:
        """Return the ``/model-info`` payload."""

    def predict(
        self, files: list[tuple[str, bytes]], group_id: str, gradcam: bool
    ) -> dict[str, Any]:
        """Return the ``/predict`` payload for one case."""


class ApiBackend:
    """Call the FastAPI service over HTTP.

    Args:
        url: Base URL such as ``http://api:8000``.
        client: Object with ``get``/``post`` like ``requests.Session``.
        timeout: Seconds per request.
    """

    def __init__(self, url: str, client: Any = None, timeout: float = 120) -> None:
        self.url = url.rstrip("/")
        self.client = client or requests.Session()
        self.timeout = timeout
        self.name = f"FastAPI ({self.url})"

    def _json(self, response: Any) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError:
            body = {"detail": response.text}
        if response.status_code != 200:
            raise DemoError(f"API {response.status_code}: {body.get('detail')}")
        return body

    def info(self) -> dict[str, Any]:
        """Return the ``/model-info`` payload."""
        try:
            response = self.client.get(f"{self.url}/model-info", timeout=self.timeout)
        except requests.RequestException as error:
            raise DemoError(f"Không kết nối được API {self.url}: {error}") from error
        return self._json(response)

    def predict(
        self, files: list[tuple[str, bytes]], group_id: str, gradcam: bool
    ) -> dict[str, Any]:
        """Return the ``/predict`` payload for one case."""
        parts = [
            ("files", (name, data, "application/octet-stream")) for name, data in files
        ]
        try:
            response = self.client.post(
                f"{self.url}/predict",
                files=parts,
                data={"group_id": group_id, "gradcam": str(gradcam).lower()},
                timeout=self.timeout,
            )
        except requests.RequestException as error:
            raise DemoError(f"Không kết nối được API {self.url}: {error}") from error
        return self._json(response)


class LocalBackend:
    """Call ``app/inference.py`` in the Streamlit process.

    Args:
        engine: Ready inference engine.
        monitor: Drift checks and telemetry; the default ones if omitted.
    """

    def __init__(self, engine: InferenceEngine, monitor: Monitor | None = None) -> None:
        self.engine = engine
        self.monitor = monitor or Monitor()
        self.name = "app/inference.py (standalone)"

    def info(self) -> dict[str, Any]:
        """Return the ``/model-info`` payload."""
        return describe_engine(self.engine).model_dump()

    def predict(
        self, files: list[tuple[str, bytes]], group_id: str, gradcam: bool
    ) -> dict[str, Any]:
        """Return the ``/predict`` payload for one case."""
        if not files:
            raise DemoError("Chưa có ảnh nào.")
        if len(files) > MAX_FILES:
            raise DemoError(f"Tối đa {MAX_FILES} ảnh mỗi lần.")
        try:
            response = serve_case(self.engine, self.monitor, files, group_id, gradcam)
        except HTTPException as error:
            raise DemoError(str(error.detail)) from error
        return response.model_dump()


def make_backend() -> Backend:
    """Choose the API backend when ``API_URL`` is set, else run in process."""
    url = os.environ.get(API_URL_ENV, "").strip()
    if url:
        return ApiBackend(url)
    return LocalBackend(InferenceEngine.create(os.environ.get(MODE_ENV, "auto")))


@dataclass(frozen=True)
class Sample:
    """One frozen showcase case shipped with the repository."""

    category: str
    filename: str
    path: Path
    class_name: str

    @property
    def title(self) -> str:
        """Human-readable selector label."""
        return CATEGORY_TEXT.get(self.category, self.category)


def load_samples(directory: Path = SHOWCASE_DIR) -> list[Sample]:
    """Load the showcase images after checking their SHA-256.

    Args:
        directory: Grad-CAM directory of the current release.

    Returns:
        Samples in TN, FP, FN, TP order.

    Raises:
        ValueError: A shipped image does not match its recorded checksum.
    """
    cases = pd.read_csv(directory / "gradcam_case_manifest.csv")
    classes = dict(zip(cases["filename"], cases["class_name"]))
    samples = []
    with (directory / "showcase/showcase_images.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            path = directory / "showcase" / row["filename"]
            if sha256_file(path) != row["sha256"]:
                raise ValueError(f"{path}: SHA-256 differs from showcase_images.csv")
            samples.append(
                Sample(row["category"], row["filename"], path, classes[row["filename"]])
            )
    return samples


def probability_chart(p_group: float, threshold: float) -> alt.LayerChart:
    """Horizontal ``p_group`` bar on a ``[0, 1]`` track with the locked threshold.

    Args:
        p_group: Case probability of PNEUMONIA.
        threshold: Locked decision threshold.

    Returns:
        Altair chart; every layer shares one ``[0, 1]`` x scale.
    """
    scale = alt.Scale(domain=[0, 1], nice=False)
    axis = alt.Axis(
        title=None,
        values=[0, 0.25, 0.5, 0.75, 1],
        format=".2f",
        grid=False,
        domain=False,
        tickColor="#c2c2c2",
        labelColor="#666666",
    )
    x = alt.X("start:Q", scale=scale, axis=axis)
    bars = pd.DataFrame(
        {"start": [0.0, 0.0], "end": [1.0, p_group], "kind": ["track", "value"]}
    )
    color = ORANGE if p_group >= threshold else BLUE
    bar = (
        alt.Chart(bars)
        .mark_bar(size=20, cornerRadius=4)
        .encode(
            x=x,
            x2="end:Q",
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=["track", "value"], range=[TRACK, color]),
                legend=None,
            ),
        )
    )
    mark = pd.DataFrame({"start": [threshold], "text": [f"ngưỡng {threshold:.6f}"]})
    rule = (
        alt.Chart(mark)
        .mark_rule(color=INK, strokeWidth=2)
        .encode(x=x, y=alt.value(10), y2=alt.value(54))
    )
    label = (
        alt.Chart(mark)
        .mark_text(align="center", baseline="bottom", color=INK, fontSize=12)
        .encode(x=x, y=alt.value(8), text="text:N")
    )
    return (
        alt.layer(bar, rule, label)
        .properties(height=64)
        .configure_view(stroke=None)
        .configure_axis(labelFontSize=11)
    )


def overlay(image_bytes: bytes, heatmap_b64: str, alpha: float) -> Image.Image:
    """Blend a Grad-CAM heatmap over the stretched 224x224 radiograph.

    Args:
        image_bytes: Original upload.
        heatmap_b64: Base64 PNG heatmap from the API.
        alpha: Heatmap opacity in ``[0, 1]``.

    Returns:
        RGB overlay image.
    """
    heat = Image.open(io.BytesIO(base64.b64decode(heatmap_b64))).convert("L")
    with Image.open(io.BytesIO(image_bytes)) as source:
        base = source.convert("L").resize(heat.size).convert("RGB")
    colored = HEAT(np.asarray(heat, dtype=float) / 255.0)[..., :3]
    colored = Image.fromarray((colored * 255).astype(np.uint8), "RGB")
    return Image.blend(base, colored, float(np.clip(alpha, 0, 1)))


def image_table(result: dict[str, Any]) -> pd.DataFrame:
    """Per-image probabilities with one column per architecture family."""
    rows = [
        {
            "Ảnh": image["filename"],
            "ResNet18": image["p_resnet18"],
            "DenseNet121": image["p_densenet121"],
            "Ensemble": image["p_pneumonia"],
            "Drift": ", ".join(flag["feature"] for flag in image["drift_flags"]),
        }
        for image in result["images"]
    ]
    return pd.DataFrame(rows)


def drift_text(result: dict[str, Any]) -> str:
    """Vietnamese warning listing every out-of-range feature, per image."""
    lines = [
        "**Cảnh báo lệch phân phối (drift):** ảnh đầu vào khác dữ liệu huấn "
        "luyện, kết quả có thể không đáng tin cậy."
    ]
    for image in result["images"]:
        for flag in image["drift_flags"]:
            side = "thấp hơn" if flag["value"] < flag["low"] else "cao hơn"
            lines.append(
                f"- `{image['filename']}`: "
                f"{FEATURE_TEXT.get(flag['feature'], flag['feature'])} = "
                f"{flag['value']:.4g}, {side} khoảng tập train "
                f"[{flag['low']:.4g}, {flag['high']:.4g}]"
            )
    return "\n".join(lines)


def verdict_markdown(result: dict[str, Any]) -> str:
    """Case verdict line with a colored marker and plain ink text."""
    color = ORANGE if result["prediction"] else BLUE
    return (
        f"<div style='font-size:1.6rem;font-weight:700;color:{INK};"
        f"display:flex;align-items:center;gap:.6rem'>"
        f"<span style='width:.9rem;height:.9rem;border-radius:50%;"
        f"background:{color};display:inline-block'></span>"
        f"{result['label']}</div>"
    )


def render_result(
    result: dict[str, Any], files: list[tuple[str, bytes]], truth: str | None
) -> None:
    """Draw the case decision next to its images.

    Args:
        result: ``/predict`` payload.
        files: Uploaded ``(name, bytes)`` pairs, in request order.
        truth: Ground-truth text for showcase cases, else ``None``.
    """
    threshold = result["threshold"]
    data = dict(files)
    has_cam = any(image["gradcam_png_base64"] for image in result["images"])
    with st.container(border=True):
        st.markdown(f"#### Kết quả ca {result['group_id']}")
        images, summary = st.columns([2, 3], gap="large")
        with summary:
            st.markdown(verdict_markdown(result), unsafe_allow_html=True)
            st.caption("Không thay thế chẩn đoán lâm sàng của bác sĩ.")
            if result.get("drift_warning"):
                st.warning(drift_text(result), icon="📉")
            left, mid, right = st.columns(3)
            left.metric("Xác suất ca (p_group)", f"{result['p_group']:.4f}")
            mid.metric("Ngưỡng khóa OOF", f"{threshold:.6f}")
            right.metric("Thời gian suy luận", f"{result['latency_ms']:.0f} ms")
            st.altair_chart(
                probability_chart(result["p_group"], threshold), width="stretch"
            )
            st.caption(
                f"p_group ≥ {threshold:.6f} → PNEUMONIA, ngược lại NORMAL. "
                f"p_group là trung bình xác suất của {len(result['images'])} ảnh."
            )
            if truth:
                st.markdown(f"Nhãn thật của ca mẫu: **{truth}**")
            st.markdown("**Xác suất PNEUMONIA theo từng nhánh**")
            st.dataframe(
                image_table(result),
                hide_index=True,
                width="stretch",
                column_config={
                    name: st.column_config.NumberColumn(format="%.4f")
                    for name in ("ResNet18", "DenseNet121", "Ensemble")
                },
            )
        with images:
            alpha = 0.45
            if has_cam:
                alpha = st.slider("Độ trong suốt Grad-CAM", 0.0, 1.0, 0.45, 0.05)
            for image in result["images"]:
                original = data[image["filename"]]
                maps = image["gradcam_png_base64"] or {}
                columns = st.columns(1 + len(maps))
                columns[0].image(original, caption=image["filename"])
                for column, (arch, encoded) in zip(columns[1:], maps.items()):
                    column.image(
                        overlay(original, encoded, alpha), caption=f"Grad-CAM {arch}"
                    )
            if not has_cam:
                st.caption(
                    "Grad-CAM đồng thuận chỉ có ở chế độ live_ensemble "
                    "(cần 10 checkpoint)."
                )

    with st.expander("Giới hạn nghiên cứu"):
        for item in LIMITATIONS:
            st.markdown(f"- {item}")


def render_monitoring(log: TelemetryLog, limit: int = 500) -> None:
    """Summarise the telemetry JSONL: volume, drift rate, latency, recent rows.

    Args:
        log: Telemetry log to read.
        limit: Most recent records shown.
    """
    st.caption(
        f"Nhật ký: `{log.path}`. Mỗi dòng là một ảnh đã chấm điểm, chỉ gồm "
        "SHA-256 và thống kê ảnh; không lưu ảnh, tên file hay mã ca."
    )
    frame = log.read(limit)
    if frame.empty:
        st.info("Chưa có lượt suy luận nào được ghi.")
        return
    images, cases, drift, latency = st.columns(4)
    images.metric("Ảnh đã chấm", len(frame))
    cases.metric("Số ca", frame["request_id"].nunique())
    drift.metric("Ảnh bị cảnh báo drift", f"{frame['drift_warning'].mean():.0%}")
    latency.metric("Độ trễ trung vị", f"{frame['latency_ms'].median():.0f} ms")

    counts = frame["drift_features"].explode().dropna().value_counts()
    if not counts.empty:
        st.markdown("**Đặc trưng bị lệch so với tập train**")
        st.dataframe(
            pd.DataFrame(
                {
                    "Đặc trưng": [
                        FEATURE_TEXT.get(name, name) for name in counts.index
                    ],
                    "Số ảnh": counts.to_numpy(),
                }
            ),
            hide_index=True,
        )
    st.markdown(f"**{len(frame)} bản ghi gần nhất**")
    recent = frame.iloc[::-1].assign(
        sha256=frame["sha256"].str[:12],
        drift_features=frame["drift_features"].map(", ".join),
    )
    st.dataframe(
        recent[
            [
                "timestamp",
                "sha256",
                "format",
                "width",
                "height",
                "jpeg_quality",
                "p_pneumonia",
                "prediction",
                "latency_ms",
                "drift_warning",
                "drift_features",
            ]
        ],
        hide_index=True,
        width="stretch",
        column_config={
            "p_pneumonia": st.column_config.NumberColumn(format="%.4f"),
            "jpeg_quality": st.column_config.NumberColumn(format="%.1f"),
            "latency_ms": st.column_config.NumberColumn(format="%.0f"),
        },
    )


@st.cache_resource(show_spinner="Đang nạp mô hình…")
def cached_backend() -> Backend:
    """One backend per Streamlit server process."""
    return make_backend()


def main() -> None:
    """Render the demo page."""
    st.set_page_config(page_title="Demo X-quang viêm phổi", layout="wide")
    try:
        backend = cached_backend()
        info = backend.info()
    except (DemoError, OSError, ValueError) as error:
        st.error(f"Không khởi động được tầng suy luận: {error}")
        st.stop()
    threshold = info["threshold"]
    live = info["mode"] == LIVE
    samples = load_samples()

    with st.sidebar:
        st.header("Đầu vào")
        source = st.radio("Nguồn ảnh", ["Ca mẫu đóng băng", "Tải ảnh lên"])
        truth = None
        if source == "Ca mẫu đóng băng":
            by_category = {s.category: s for s in samples}
            category = st.selectbox(
                "Ca mẫu (chạy tức thì, không cần GPU)",
                list(by_category),
                format_func=lambda key: by_category[key].title,
            )
            sample = by_category[category]
            files = [(sample.filename, sample.path.read_bytes())]
            group_id = sample.category
            truth = f"{sample.class_name} ({sample.category})"
        else:
            uploads = st.file_uploader(
                "Ảnh X-quang của cùng một ca (JPEG/PNG)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )
            files = [(upload.name, upload.getvalue()) for upload in uploads or []]
            group_id = st.text_input("Mã ca", value="ca-1", max_chars=128)
            if not live:
                st.caption(
                    "Chế độ frozen_showcase chỉ có kết quả cho 4 ảnh mẫu: "
                    + ", ".join(s.filename for s in samples)
                )
        gradcam = st.checkbox("Tính Grad-CAM", value=live, disabled=not live)
        run = st.button(
            "Chạy suy luận", type="primary", disabled=not files, width="stretch"
        )
        st.divider()
        st.subheader("Mô hình")
        st.markdown(
            f"- Ensemble ResNet18 + DenseNet121\n"
            f"- Chế độ: `{info['mode']}`\n"
            f"- Ngưỡng khóa OOF: **{threshold:.6f}**\n"
            f"- Checkpoint đã xác thực: {info['checkpoints_verified']}"
            f"/{info['checkpoints_registered']}\n"
            f"- Nguồn: {backend.name}"
        )

    st.title("Phát hiện viêm phổi trên X-quang ngực")
    st.warning(DISCLAIMER, icon="⚠️")
    predict_tab, monitoring_tab = st.tabs(["Dự đoán", "Monitoring"])
    with predict_tab:
        if run:
            try:
                with st.spinner("Đang suy luận…"):
                    result = backend.predict(files, group_id or "case", gradcam)
            except DemoError as error:
                st.error(str(error))
            else:
                st.session_state["result"] = (result, files, truth)
        stored = st.session_state.get("result")
        if stored and stored[1] == files:
            render_result(*stored)
        else:
            st.info(
                "Chọn ca mẫu hoặc tải ảnh ở thanh bên trái, rồi bấm **Chạy suy luận**."
            )
    with monitoring_tab:
        render_monitoring(TelemetryLog())


if __name__ == "__main__":
    main()
