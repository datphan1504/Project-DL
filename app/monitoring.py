"""Input-drift checks and privacy-preserving inference telemetry.

Each upload is described with the acquisition features of
``src/evaluation/nuisance_features.py`` and compared with the training-set
reference ranges stored in ``artifacts/final/monitoring/drift_reference.json``
(built by ``scripts/build_drift_reference.py``). A value outside the
``[p0.5, p99.5]`` training range raises ``drift_warning``.

Every scored image appends one JSON line to
``outputs/logs/inference_telemetry.jsonl`` (override with
``$CXR_TELEMETRY_LOG``). A line holds the image SHA-256 and acquisition
statistics, never pixels, file names or case identifiers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import uuid
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from app.registry import ROOT
from app.schemas import DriftFlag, PredictResponse
from src.evaluation.nuisance_features import extract_bytes

REFERENCE_PATH = ROOT / "artifacts/final/monitoring/drift_reference.json"
LOG_ENV = "CXR_TELEMETRY_LOG"
DEFAULT_LOG = ROOT / "outputs/logs/inference_telemetry.jsonl"
#: Monitored acquisition features and their human-readable names.
MONITORED = {
    "width": "image width (px)",
    "height": "image height (px)",
    "aspect": "aspect ratio (width/height)",
    "estimated_jpeg_quality": "JPEG compression quality",
    "file_size_per_pixel": "file size per pixel (bytes)",
    "noise_estimate": "noise level",
    "intensity_std": "contrast (intensity std)",
}
LOW_QUANTILE, HIGH_QUANTILE = 0.005, 0.995
QUANTILES = (0.005, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.995)


@dataclass(frozen=True)
class DriftReference:
    """Training-set ranges of the monitored features."""

    source: str
    n_images: int
    quantiles: dict[str, dict[str, float]]

    def bounds(self, feature: str) -> tuple[float, float]:
        """Return the accepted ``[p0.5, p99.5]`` interval of one feature."""
        table = self.quantiles[feature]
        return table[f"{LOW_QUANTILE:g}"], table[f"{HIGH_QUANTILE:g}"]

    @classmethod
    def load(cls, path: Path = REFERENCE_PATH) -> "DriftReference":
        """Read a reference written by :func:`build_reference`.

        Raises:
            ValueError: A monitored feature is missing from the file.
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        missing = set(MONITORED) - set(payload["quantiles"])
        if missing:
            raise ValueError(f"{path}: missing reference features {sorted(missing)}")
        return cls(payload["source"], int(payload["n_images"]), payload["quantiles"])


def build_reference(features: pd.DataFrame, source: str) -> dict[str, Any]:
    """Summarise training features into the JSON stored as the reference.

    Args:
        features: One row per training image with the ``MONITORED`` columns.
        source: Description of the images, recorded for provenance.

    Returns:
        JSON-serialisable mapping with per-feature quantiles.
    """
    quantiles = {}
    for name in MONITORED:
        values = features[name].dropna().astype(float)
        quantiles[name] = {f"{q:g}": float(values.quantile(q)) for q in QUANTILES} | {
            "n": int(len(values))
        }
    return {
        "source": source,
        "n_images": int(len(features)),
        "rule": f"flag outside [p{LOW_QUANTILE * 100:g}, p{HIGH_QUANTILE * 100:g}]",
        "quantiles": quantiles,
    }


def image_profile(data: bytes) -> dict[str, Any]:
    """Describe one encoded image without keeping any pixel data.

    Args:
        data: Raw upload bytes.

    Returns:
        SHA-256, format, file size and the monitored features.
    """
    features = extract_bytes(data)
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "format": features["format"],
        "file_size_bytes": len(data),
        **{name: float(features[name]) for name in MONITORED},
    }


def check_drift(profile: dict[str, Any], reference: DriftReference) -> list[DriftFlag]:
    """Compare one image profile with the training ranges.

    Features without a value (JPEG quality of a PNG) are skipped.

    Args:
        profile: Output of :func:`image_profile`.
        reference: Training reference.

    Returns:
        One flag per feature outside its training range.
    """
    flags = []
    for name, label in MONITORED.items():
        value = profile[name]
        if value is None or math.isnan(value):
            continue
        low, high = reference.bounds(name)
        if not low <= value <= high:
            side = "below" if value < low else "above"
            flags.append(
                DriftFlag(
                    feature=name,
                    value=value,
                    low=low,
                    high=high,
                    message=f"{label} {value:.4g} is {side} the training range "
                    f"[{low:.4g}, {high:.4g}].",
                )
            )
    return flags


@dataclass
class ImageCheck:
    """Drift result for one upload."""

    profile: dict[str, Any]
    flags: list[DriftFlag] = field(default_factory=list)


class TelemetryLog:
    """Append-only JSONL log of scored images.

    Args:
        path: Log file; when omitted ``$CXR_TELEMETRY_LOG`` or
            ``outputs/logs/inference_telemetry.jsonl`` is read at each call.
    """

    def __init__(self, path: Path | str | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        """Resolved log location."""
        if self._path is not None:
            return self._path
        return Path(os.environ.get(LOG_ENV) or DEFAULT_LOG)

    def append(self, records: list[dict[str, Any]]) -> None:
        """Append records; a failing write warns instead of failing the request."""
        lines = "".join(
            json.dumps(_finite(record), ensure_ascii=False) + "\n" for record in records
        )
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(lines)
        except OSError as error:
            warnings.warn(f"telemetry not written to {self.path}: {error}")

    def read(self, limit: int | None = None) -> pd.DataFrame:
        """Load the most recent records, skipping malformed lines.

        Args:
            limit: Keep only the last ``limit`` records.

        Returns:
            One row per scored image; empty when no log exists.
        """
        if not self.path.is_file():
            return pd.DataFrame()
        rows = []
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        frame = pd.DataFrame(rows[-limit:] if limit else rows)
        if "timestamp" in frame:
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        return frame


def _finite(record: dict[str, Any]) -> dict[str, Any]:
    """Replace NaN with ``None`` so every line is strict JSON."""
    return {
        key: None if isinstance(value, float) and math.isnan(value) else value
        for key, value in record.items()
    }


class Monitor:
    """Drift checks plus telemetry shared by the API and the web UI.

    Args:
        reference: Training reference; loaded from ``REFERENCE_PATH`` if omitted.
        log: Telemetry sink; the default log if omitted.
    """

    def __init__(
        self, reference: DriftReference | None = None, log: TelemetryLog | None = None
    ) -> None:
        self.reference = reference or DriftReference.load()
        self.log = log or TelemetryLog()

    def inspect(self, data: bytes) -> ImageCheck:
        """Profile one upload and compare it with the reference."""
        profile = image_profile(data)
        return ImageCheck(profile, check_drift(profile, self.reference))

    def annotate(self, response: PredictResponse, checks: list[ImageCheck]) -> None:
        """Attach per-image flags and the case-level ``drift_warning``."""
        for image, check in zip(response.images, checks):
            image.drift_flags = check.flags
            image.drift_warning = bool(check.flags)
        response.drift_warning = any(check.flags for check in checks)

    def record(self, response: PredictResponse, checks: list[ImageCheck]) -> None:
        """Append one telemetry line per image of a scored case."""
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        request_id = uuid.uuid4().hex
        self.log.append(
            [
                {
                    "timestamp": timestamp,
                    "request_id": request_id,
                    "mode": response.mode,
                    "sha256": check.profile["sha256"],
                    "format": check.profile["format"],
                    "file_size_bytes": check.profile["file_size_bytes"],
                    "width": int(check.profile["width"]),
                    "height": int(check.profile["height"]),
                    "jpeg_quality": check.profile["estimated_jpeg_quality"],
                    "noise_estimate": check.profile["noise_estimate"],
                    "intensity_std": check.profile["intensity_std"],
                    "p_pneumonia": image.p_pneumonia,
                    "p_group": response.p_group,
                    "prediction": response.prediction,
                    "latency_ms": response.latency_ms,
                    "drift_warning": bool(check.flags),
                    "drift_features": [flag.feature for flag in check.flags],
                }
                for image, check in zip(response.images, checks)
            ]
        )
