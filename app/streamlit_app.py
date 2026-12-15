"""Streamlit web demo for the frozen chest X-ray ensemble.

Run with ``streamlit run app/streamlit_app.py``. When ``API_URL`` is set the
demo calls the FastAPI backend (full-stack deployment); otherwise it calls
``app/inference.py`` in process (standalone deployment). Both paths return
the same ``PredictResponse`` payload.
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

from app.api import (  # noqa: E402
    MAX_FILES,
    decode_upload,
    describe_engine,
    predict_case,
)
from app.inference import LIVE, InferenceEngine  # noqa: E402
from app.registry import ROOT  # noqa: E402
from src.provenance import sha256_file  # noqa: E402

API_URL_ENV = "API_URL"
MODE_ENV = "CXR_INFERENCE_MODE"
SHOWCASE_DIR = ROOT / "artifacts/final/explainability"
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
    """

    def __init__(self, engine: InferenceEngine) -> None:
        self.engine = engine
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
            images = [decode_upload(data, name) for name, data in files]
            names = [name for name, _ in files]
            response = predict_case(self.engine, images, names, group_id, gradcam)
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
        directory: ``artifacts/final/explainability``.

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
    """Horizontal ``p_group`` bar on a ``[0, 1]`` track with the locked threshold."""
    track = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_bar(
        color=TRACK, size=26, cornerRadius=4
    )
    bar = alt.Chart(pd.DataFrame({"x": [p_group]})).mark_bar(
        color=ORANGE if p_group >= threshold else BLUE, size=26, cornerRadius=4
    )
    axis = alt.X(
        "x:Q",
        scale=alt.Scale(domain=[0, 1]),
        axis=alt.Axis(title="p_group (xác suất PNEUMONIA của ca)", format=".1f"),
    )
    rule = alt.Chart(pd.DataFrame({"x": [threshold]})).mark_rule(
        color=INK, strokeWidth=2
    )
    label = (
        alt.Chart(
            pd.DataFrame({"x": [threshold], "t": [f"ngưỡng khóa {threshold:.6f}"]})
        )
        .mark_text(align="left", dx=5, dy=-20, color=INK, fontSize=12)
        .encode(x="x:Q", text="t:N")
    )
    return (
        alt.layer(track.encode(x=axis), bar.encode(x=axis), rule.encode(x="x:Q"), label)
        .properties(height=80)
        .configure_view(stroke=None)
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
        }
        for image in result["images"]
    ]
    return pd.DataFrame(rows)


def render_result(
    result: dict[str, Any], files: list[tuple[str, bytes]], truth: str | None
) -> None:
    """Draw the decision, threshold, disclaimer, table and images."""
    threshold = result["threshold"]
    st.subheader(f"Kết quả ca `{result['group_id']}`: {result['label']}")
    st.warning(DISCLAIMER, icon="⚠️")
    left, mid, right = st.columns(3)
    left.metric("p_group", f"{result['p_group']:.4f}")
    mid.metric("Ngưỡng khóa OOF", f"{threshold:.6f}")
    right.metric("Thời gian suy luận", f"{result['latency_ms']:.0f} ms")
    st.altair_chart(probability_chart(result["p_group"], threshold), width="stretch")
    st.caption(
        f"Quy tắc: p_group ≥ {threshold:.6f} → PNEUMONIA, ngược lại NORMAL. "
        f"p_group là trung bình xác suất của {len(result['images'])} ảnh trong ca."
    )
    if truth:
        st.info(f"Nhãn thật của ca mẫu: **{truth}**")

    st.markdown("**Xác suất PNEUMONIA theo từng nhánh**")
    st.dataframe(image_table(result), hide_index=True, width="stretch")

    has_cam = any(image["gradcam_png_base64"] for image in result["images"])
    alpha = 0.45
    if has_cam:
        alpha = st.slider("Độ trong suốt Grad-CAM", 0.0, 1.0, 0.45, 0.05)
    else:
        st.info(
            "Grad-CAM đồng thuận chỉ có ở chế độ live_ensemble (cần 10 "
            "checkpoint). Đang hiển thị ảnh gốc."
        )
    data = dict(files)
    for image in result["images"]:
        columns = st.columns(3 if has_cam else 1)
        columns[0].image(data[image["filename"]], caption=image["filename"])
        for column, (arch, encoded) in zip(
            columns[1:], (image["gradcam_png_base64"] or {}).items()
        ):
            column.image(
                overlay(data[image["filename"]], encoded, alpha),
                caption=f"Grad-CAM đồng thuận {arch}",
            )

    with st.expander("Giới hạn nghiên cứu"):
        for item in LIMITATIONS:
            st.markdown(f"- {item}")


@st.cache_resource(show_spinner="Đang nạp mô hình…")
def cached_backend() -> Backend:
    """One backend per Streamlit server process."""
    return make_backend()


def main() -> None:
    """Render the demo page."""
    st.set_page_config(page_title="Demo X-quang viêm phổi", layout="wide")
    st.title("Phát hiện viêm phổi trên X-quang ngực")
    try:
        backend = cached_backend()
        info = backend.info()
    except (DemoError, OSError, ValueError) as error:
        st.error(f"Không khởi động được tầng suy luận: {error}")
        st.stop()
    threshold = info["threshold"]
    st.caption(
        f"Ensemble ResNet18 + DenseNet121 · chế độ `{info['mode']}` · "
        f"ngưỡng khóa OOF **{threshold:.6f}** · nguồn: {backend.name}"
    )
    st.warning(DISCLAIMER, icon="⚠️")

    samples = load_samples()
    source = st.radio("Nguồn ảnh", ["Ca mẫu đóng băng", "Tải ảnh lên"], horizontal=True)
    truth = None
    if source == "Ca mẫu đóng băng":
        by_category = {s.category: s for s in samples}
        category = st.selectbox(
            "Chọn ca mẫu (chạy tức thì, không cần GPU)",
            list(by_category),
            format_func=lambda key: by_category[key].title,
        )
        sample = by_category[category]
        files = [(sample.filename, sample.path.read_bytes())]
        group_id = sample.category
        truth = f"{sample.class_name} ({sample.category})"
    else:
        uploads = st.file_uploader(
            "Một hoặc nhiều ảnh X-quang của cùng một ca chụp (JPEG/PNG)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        files = [(upload.name, upload.getvalue()) for upload in uploads or []]
        group_id = st.text_input("Mã ca", value="ca-1", max_chars=128)
        if info["mode"] != LIVE:
            st.info(
                "Chế độ frozen_showcase chỉ có kết quả đóng băng cho 4 ca mẫu: "
                + ", ".join(s.filename for s in samples)
            )

    gradcam = st.checkbox(
        "Tính Grad-CAM", value=info["mode"] == LIVE, disabled=info["mode"] != LIVE
    )
    if st.button("Chạy suy luận", type="primary", disabled=not files):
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


if __name__ == "__main__":
    main()
