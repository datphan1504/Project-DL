"""Pydantic response models of the model-serving API."""

from __future__ import annotations

from pydantic import BaseModel, Field

DISCLAIMER = (
    "Research prototype for education only. Not a medical device and not a "
    "substitute for clinical diagnosis by a qualified professional."
)


class HealthResponse(BaseModel):
    """Liveness/readiness probe."""

    status: str = Field(examples=["ok"])
    mode: str = Field(examples=["frozen_showcase"])


class MemberInfo(BaseModel):
    """One registered ensemble checkpoint."""

    architecture: str
    fold: int
    filename: str
    sha256: str


class ModelInfoResponse(BaseModel):
    """Frozen model configuration and artifact verification state."""

    mode: str
    threshold: float = Field(description="Locked pooled-OOF threshold.")
    aggregation: str
    git_commit: str | None
    checkpoints_registered: int
    checkpoints_verified: int = Field(
        description="Checkpoints whose SHA-256 was verified and loaded."
    )
    artifact_status: str = Field(examples=["verified", "showcase_only"])
    members: list[MemberInfo]


class DriftFlag(BaseModel):
    """One acquisition feature outside its training range."""

    feature: str = Field(examples=["estimated_jpeg_quality"])
    value: float
    low: float = Field(description="Training p0.5.")
    high: float = Field(description="Training p99.5.")
    message: str


class ImagePrediction(BaseModel):
    """Ensemble output for one uploaded image."""

    filename: str
    p_pneumonia: float = Field(ge=0, le=1)
    p_resnet18: float | None = Field(default=None, ge=0, le=1)
    p_densenet121: float | None = Field(default=None, ge=0, le=1)
    gradcam_png_base64: dict[str, str] | None = Field(
        default=None,
        description="Fold-consensus Grad-CAM per architecture (live mode only).",
    )
    drift_warning: bool = False
    drift_flags: list[DriftFlag] = Field(default_factory=list)


class PredictResponse(BaseModel):
    """Case-level decision for all images uploaded in one request."""

    mode: str
    threshold: float
    group_id: str
    p_group: float = Field(ge=0, le=1, description="Mean image probability.")
    prediction: int = Field(ge=0, le=1)
    label: str = Field(examples=["NORMAL", "PNEUMONIA"])
    latency_ms: float
    images: list[ImagePrediction]
    drift_warning: bool = Field(
        default=False,
        description="Any image's size, compression, noise or contrast lies "
        "outside the training range; the score may be unreliable.",
    )
    disclaimer: str = DISCLAIMER


class MetricsResponse(BaseModel):
    """Runtime counters since process start."""

    requests_total: int
    predict_requests: int
    images_scored: int
    input_errors: int
    server_errors: int
    latency_mean_ms: float | None
    latency_p95_ms: float | None
    positive_rate: float | None = Field(
        description="Share of successful /predict cases labelled PNEUMONIA."
    )


class ErrorResponse(BaseModel):
    """Client or server error."""

    detail: str
