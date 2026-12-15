"""FastAPI model-serving backend for the frozen chest X-ray ensemble.

Run locally with ``uvicorn app.api:app``; OpenAPI docs are served at
``/docs``. Uploaded radiographs are decoded in memory and never written to
disk: the request body is capped before multipart parsing, and Starlette's
upload spool is sized so that it never rolls over to a temporary file.
"""

from __future__ import annotations

import base64
import io
import os
import threading
import time
import warnings
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
from starlette.formparsers import MultiPartParser
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.inference import LIVE, InferenceEngine, ShowcaseError, decide_groups
from app.monitoring import Monitor
from app.registry import ROOT
from app.schemas import (
    ErrorResponse,
    HealthResponse,
    ImagePrediction,
    MemberInfo,
    MetricsResponse,
    ModelInfoResponse,
    PredictResponse,
)
from src.provenance import git_state

MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_FILES = 8
MAX_PIXELS = 40_000_000
ALLOWED_FORMATS = {"JPEG", "PNG"}
# Whole multipart body: every file at its limit plus form overhead.
MAX_BODY_BYTES = MAX_FILES * MAX_FILE_BYTES + 64 * 1024
MODE_ENV = "CXR_INFERENCE_MODE"
# Set by the Docker build, where no .git directory is available.
COMMIT_ENV = "CXR_GIT_COMMIT"
LABELS = {0: "NORMAL", 1: "PNEUMONIA"}

# Keep every accepted upload in RAM: a spool never rolls over to disk while
# its size stays below this bound, and BodyLimit rejects anything larger.
MultiPartParser.spool_max_size = MAX_BODY_BYTES
ERRORS = {400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}}


class RuntimeMetrics:
    """Thread-safe request counters and a rolling latency window."""

    def __init__(self, window: int = 1000) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.predict_requests = 0
        self.images_scored = 0
        self.input_errors = 0
        self.server_errors = 0
        self.positive_cases = 0
        self.latencies: deque[float] = deque(maxlen=window)

    def count(self, field: str, amount: int = 1) -> None:
        """Increment one counter."""
        with self._lock:
            setattr(self, field, getattr(self, field) + amount)

    def record_case(self, images: int, prediction: int, latency_ms: float) -> None:
        """Record one successful prediction."""
        with self._lock:
            self.images_scored += images
            self.positive_cases += prediction
            self.latencies.append(latency_ms)

    def snapshot(self) -> MetricsResponse:
        """Return the current counters."""
        with self._lock:
            latencies = np.asarray(self.latencies, dtype=float)
            cases = len(latencies)
            return MetricsResponse(
                requests_total=self.requests_total,
                predict_requests=self.predict_requests,
                images_scored=self.images_scored,
                input_errors=self.input_errors,
                server_errors=self.server_errors,
                latency_mean_ms=float(latencies.mean()) if cases else None,
                latency_p95_ms=float(np.percentile(latencies, 95)) if cases else None,
                positive_rate=self.positive_cases / cases if cases else None,
            )


class BodyLimit:
    """Reject oversized request bodies before they are parsed or spooled."""

    def __init__(self, app: ASGIApp, limit: int, metrics: RuntimeMetrics) -> None:
        self.app = app
        self.limit = limit
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Buffer the body up to the limit, then replay it to the app."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        self.metrics.count("requests_total")
        messages: list[Message] = []
        size = 0
        while True:
            message = await receive()
            messages.append(message)
            size += len(message.get("body", b""))
            if size > self.limit:
                self.metrics.count("input_errors")
                response = JSONResponse(
                    {"detail": f"Request body exceeds {self.limit} bytes."}, 400
                )
                await response(scope, receive, send)
                return
            if message["type"] != "http.request" or not message.get("more_body"):
                break

        async def replay() -> Message:
            return messages.pop(0) if messages else await receive()

        await self.app(scope, replay, send)


def decode_upload(data: bytes, filename: str) -> Image.Image:
    """Decode one upload in memory after safety checks.

    Args:
        data: Raw file bytes.
        filename: Client-supplied name, used in error messages.

    Returns:
        Fully loaded PIL image.

    Raises:
        HTTPException: 400 for empty, oversized, undecodable, unsupported or
            excessively large images.
    """
    if not data:
        raise HTTPException(400, f"{filename}: empty file.")
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(400, f"{filename}: exceeds {MAX_FILE_BYTES} bytes.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                image_format = probe.format
                width, height = probe.size
                probe.verify()
            if image_format not in ALLOWED_FORMATS:
                raise HTTPException(
                    400, f"{filename}: format {image_format} is not JPEG or PNG."
                )
            if width * height > MAX_PIXELS:
                raise HTTPException(400, f"{filename}: image dimensions too large.")
            image = Image.open(io.BytesIO(data))
            image.load()
    except HTTPException:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:
        raise HTTPException(
            400, f"{filename}: not a valid JPEG/PNG image ({error})."
        ) from error
    return image


def heatmap_png(heatmap: np.ndarray) -> str:
    """Encode a ``[0, 1]`` heatmap as a base64 grayscale PNG."""
    pixels = np.clip(heatmap * 255, 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, "L").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def describe_engine(engine: InferenceEngine) -> ModelInfoResponse:
    """Describe the frozen model, threshold and checkpoint verification.

    Args:
        engine: Active inference engine.

    Returns:
        Model information shared by ``/model-info`` and the web UI.
    """
    registry = engine.registry
    live = engine.mode == LIVE
    return ModelInfoResponse(
        mode=engine.mode,
        threshold=registry.threshold,
        aggregation=registry.aggregation,
        git_commit=git_state(ROOT)["commit"] or os.environ.get(COMMIT_ENV) or None,
        checkpoints_registered=len(registry.members),
        checkpoints_verified=len(engine.members) if live else 0,
        artifact_status="verified" if live else "showcase_only",
        members=[
            MemberInfo(
                architecture=m.architecture,
                fold=m.fold,
                filename=m.filename,
                sha256=m.sha256,
            )
            for m in registry.members
        ],
    )


def predict_case(
    engine: InferenceEngine,
    images: list[Image.Image],
    names: list[str],
    group_id: str = "case",
    gradcam: bool = False,
    started: float | None = None,
) -> PredictResponse:
    """Score decoded images of one study as a single case.

    Args:
        engine: Active inference engine.
        images: Decoded images, see :func:`decode_upload`.
        names: File names, one per image.
        group_id: Case identifier returned to the caller.
        gradcam: Include fold-consensus Grad-CAM PNGs (live mode).
        started: ``time.perf_counter()`` at request start; defaults to now.

    Returns:
        Case-level response shared by ``/predict`` and the web UI.

    Raises:
        HTTPException: 422 when the frozen showcase has no stored result.
    """
    started = time.perf_counter() if started is None else started
    try:
        result = engine.predict(images, filenames=names, explain=gradcam)
    except ShowcaseError as error:
        raise HTTPException(422, str(error)) from error

    frame = result.images.assign(group_id=group_id).reset_index(drop=True)
    case = decide_groups(frame, result.threshold).iloc[0]
    predictions = []
    for row_index, row in frame.iterrows():
        maps = None
        if result.heatmaps:
            maps = {
                arch: heatmap_png(consensus.median_maps[row_index])
                for arch, consensus in result.heatmaps.items()
            }
        predictions.append(
            ImagePrediction(
                filename=row["filename"],
                p_pneumonia=float(row["p_pneumonia"]),
                p_resnet18=row.get("p_resnet18"),
                p_densenet121=row.get("p_densenet121"),
                gradcam_png_base64=maps,
            )
        )
    prediction = int(case["prediction"])
    return PredictResponse(
        mode=result.mode,
        threshold=result.threshold,
        group_id=group_id,
        p_group=float(case["p_pneumonia"]),
        prediction=prediction,
        label=LABELS[prediction],
        latency_ms=(time.perf_counter() - started) * 1000,
        images=predictions,
    )


def serve_case(
    engine: InferenceEngine,
    monitor: Monitor,
    files: list[tuple[str, bytes]],
    group_id: str = "case",
    gradcam: bool = False,
    started: float | None = None,
) -> PredictResponse:
    """Decode, score, drift-check and log one case.

    Args:
        engine: Active inference engine.
        monitor: Drift reference and telemetry sink.
        files: ``(filename, bytes)`` pairs of one study.
        group_id: Case identifier returned to the caller.
        gradcam: Include fold-consensus Grad-CAM PNGs (live mode).
        started: ``time.perf_counter()`` at request start; defaults to now.

    Returns:
        Case-level response with ``drift_warning`` set.

    Raises:
        HTTPException: 400 for invalid images, 422 for showcase misses.
    """
    started = time.perf_counter() if started is None else started
    images = [decode_upload(data, name) for name, data in files]
    names = [name for name, _ in files]
    response = predict_case(engine, images, names, group_id, gradcam, started)
    checks = [monitor.inspect(data) for _, data in files]
    monitor.annotate(response, checks)
    monitor.record(response, checks)
    return response


def create_app(
    engine: InferenceEngine | None = None,
    max_body_bytes: int = MAX_BODY_BYTES,
    monitor: Monitor | None = None,
) -> FastAPI:
    """Build the API around an inference engine.

    Args:
        engine: Ready engine; when omitted one is created at startup with the
            mode from ``$CXR_INFERENCE_MODE`` (default ``auto``).
        max_body_bytes: Request body cap, at most ``MAX_BODY_BYTES`` so that
            uploads never spool to disk.
        monitor: Drift checks and telemetry; the default reference and log
            when omitted.

    Returns:
        Configured FastAPI application.
    """
    if not 0 < max_body_bytes <= MAX_BODY_BYTES:
        raise ValueError(f"max_body_bytes must lie in (0, {MAX_BODY_BYTES}].")
    metrics = RuntimeMetrics()
    monitor = monitor or Monitor()
    state: dict[str, InferenceEngine] = {}
    if engine is not None:
        state["engine"] = engine

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if "engine" not in state:
            state["engine"] = InferenceEngine.create(os.environ.get(MODE_ENV, "auto"))
        yield

    api = FastAPI(
        title="Chest X-ray Pneumonia Ensemble API",
        version="1.0.0",
        description="Frozen ResNet18 + DenseNet121 ensemble with a locked "
        "pooled-OOF threshold. Research prototype, not a medical device.",
        lifespan=lifespan,
    )
    api.state.metrics = metrics

    def current() -> InferenceEngine:
        if "engine" not in state:
            raise HTTPException(503, "Inference engine is not ready.")
        return state["engine"]

    @api.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        if 400 <= error.status_code < 500:
            metrics.count("input_errors")
        return JSONResponse({"detail": error.detail}, error.status_code)

    @api.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        metrics.count("input_errors")
        message = "; ".join(
            f"{'.'.join(map(str, item['loc']))}: {item['msg']}"
            for item in error.errors()
        )
        return JSONResponse({"detail": message}, 422)

    @api.exception_handler(Exception)
    async def crashed(request: Request, error: Exception) -> JSONResponse:
        metrics.count("server_errors")
        return JSONResponse({"detail": "Internal server error."}, 500)

    @api.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Report readiness and the active inference mode."""
        return HealthResponse(status="ok", mode=current().mode)

    @api.get("/model-info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        """Describe the frozen model, threshold and checkpoint verification."""
        return describe_engine(current())

    @api.post("/predict", response_model=PredictResponse, responses=ERRORS)
    async def predict(
        files: Annotated[
            list[UploadFile], File(description="One or more JPEG/PNG images.")
        ],
        group_id: Annotated[str, Form(max_length=128)] = "case",
        gradcam: Annotated[bool, Form()] = False,
    ) -> PredictResponse:
        """Score all images of one study and return the case-level decision."""
        metrics.count("predict_requests")
        active = current()
        if len(files) > MAX_FILES:
            raise HTTPException(400, f"At most {MAX_FILES} images per request.")
        started = time.perf_counter()
        payloads = []
        for index, upload in enumerate(files):
            try:
                data = await upload.read(MAX_FILE_BYTES + 1)
            finally:
                await upload.close()
            payloads.append((upload.filename or f"image_{index}", data))
        response = serve_case(active, monitor, payloads, group_id, gradcam, started)
        metrics.record_case(len(payloads), response.prediction, response.latency_ms)
        return response

    @api.get("/metrics", response_model=MetricsResponse)
    def runtime_metrics() -> MetricsResponse:
        """Report request counts, input errors, latency and positive rate."""
        return metrics.snapshot()

    api.add_middleware(BodyLimit, limit=max_body_bytes, metrics=metrics)
    return api


app = create_app()
