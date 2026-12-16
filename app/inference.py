"""Inference engine shared by the REST API and the web UI.

Two modes are supported:

* ``live_ensemble``: the ten verified checkpoints score new images with the
  research evaluation transform, an equal probability mean, the locked
  pooled-OOF threshold and fold-consensus Grad-CAM.
* ``frozen_showcase``: no weights are loaded; the engine serves the frozen
  Grad-CAM cases of the current release (``EXPLAINABILITY_DIR``). This is the
  fallback for CPU-only machines or when the ten checkpoints are absent.

Preprocessing is not reimplemented here: images are decoded exactly as
``src.data.cxr_dataset.CXRDataset`` does and transformed by
``src.data.transforms.get_eval_transforms``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from app.registry import (
    EXPLAINABILITY_DIR,
    ROOT,
    CheckpointError,
    FrozenModelConfig,
    find_checkpoint,
    load_member,
    load_registry,
    model_directories,
)
from src.data.config import DataConfig
from src.data.transforms import get_eval_transforms
from src.dataset import parse_group_id
from src.explainability import (
    ArchitectureConsensus,
    compute_member_gradcam,
    summarize_architecture_consensus,
)

LIVE = "live_ensemble"
SHOWCASE = "frozen_showcase"
MODES = (LIVE, SHOWCASE)
SHOWCASE_DIR = EXPLAINABILITY_DIR
#: Family probabilities are recomputed during Grad-CAM, on another device than
#: the archived ensemble scores; they agree only up to float/AMP noise.
FAMILY_ATOL = 1e-3
EVAL_TRANSFORM = get_eval_transforms(DataConfig())

ImageInput = Image.Image | str | Path


class ShowcaseError(LookupError):
    """The frozen showcase has no stored result for the requested image."""


def load_image(source: ImageInput) -> Image.Image:
    """Decode an image to grayscale exactly as the research dataset does.

    Args:
        source: PIL image or path to an image file.

    Returns:
        Grayscale (mode ``"L"``) image.
    """
    if isinstance(source, Image.Image):
        return source.convert("L")
    with Image.open(source) as image:
        return image.convert("L")


def preprocess(images: Sequence[ImageInput]) -> torch.Tensor:
    """Apply the canonical evaluation transform to a batch of images.

    Args:
        images: PIL images or image paths.

    Returns:
        Normalized tensor shaped ``(B, 3, 224, 224)``.
    """
    return torch.stack([EVAL_TRANSFORM(load_image(image)) for image in images])


def group_for(filename: str) -> str:
    """Return the dataset group of a filename, or the filename itself."""
    try:
        return parse_group_id(Path(filename).name)
    except ValueError:
        return Path(filename).name


@dataclass
class InferenceResult:
    """Image- and group-level ensemble output.

    Attributes:
        mode: Mode that produced the result.
        threshold: Locked threshold applied to group probabilities.
        images: One row per image with member-family and ensemble probabilities.
        groups: One row per group with the mean probability and decision.
        heatmaps: Fold-consensus Grad-CAM per architecture (live mode only).
    """

    mode: str
    threshold: float
    images: pd.DataFrame
    groups: pd.DataFrame
    heatmaps: dict[str, ArchitectureConsensus] = field(default_factory=dict)


def decide_groups(images: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Average image probabilities per group and apply the locked threshold."""
    groups = (
        images.groupby("group_id", sort=True)
        .agg(n_images=("p_pneumonia", "size"), p_pneumonia=("p_pneumonia", "mean"))
        .reset_index()
    )
    groups["prediction"] = (groups["p_pneumonia"] >= threshold).astype(int)
    return groups


class InferenceEngine:
    """Score chest X-rays with the frozen ensemble or the frozen showcase."""

    def __init__(
        self,
        registry: FrozenModelConfig,
        mode: str,
        members: Sequence[tuple[str, nn.Module]] = (),
        showcase: pd.DataFrame | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}.")
        self.registry = registry
        self.mode = mode
        self.members = list(members)
        self.showcase = showcase
        self.device = torch.device(device)

    @property
    def threshold(self) -> float:
        """Locked pooled-OOF threshold."""
        return self.registry.threshold

    @classmethod
    def create(
        cls,
        mode: str = "auto",
        root: str | Path = ROOT,
        model_dir: str | Path | None = None,
        device: torch.device | str | None = None,
        registry: FrozenModelConfig | None = None,
    ) -> InferenceEngine:
        """Load the registry and pick the inference mode.

        ``auto`` selects ``live_ensemble`` only when a GPU is available and all
        registered checkpoints are found; otherwise it falls back to
        ``frozen_showcase``. Requesting ``live_ensemble`` explicitly also works
        on CPU. Found checkpoints are always verified, so a damaged or wrong
        version file raises instead of falling back silently.

        Args:
            mode: ``"auto"``, ``"live_ensemble"`` or ``"frozen_showcase"``.
            root: Repository root.
            model_dir: Checkpoint directory; defaults to ``$CXR_MODEL_DIR``.
            device: Torch device; defaults to CUDA when available.
            registry: Override of the frozen registry (used by tests).

        Returns:
            Ready inference engine.

        Raises:
            CheckpointError: Live mode lacks checkpoints, or one fails
                verification.
        """
        root = Path(root)
        registry = registry or load_registry(root)
        device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        directories = model_directories(root, model_dir)
        paths = [find_checkpoint(spec, directories) for spec in registry.members]
        missing = [s.filename for s, p in zip(registry.members, paths) if p is None]
        if mode == "auto":
            live = not missing and device.type == "cuda"
            mode = LIVE if live else SHOWCASE
        if mode == LIVE:
            if missing:
                raise CheckpointError(
                    f"live_ensemble needs {len(registry.members)} checkpoints; "
                    f"missing: {', '.join(missing)}. Set CXR_MODEL_DIR."
                )
            members = [
                (spec.architecture, load_member(spec, path, device))
                for spec, path in zip(registry.members, paths)
            ]
            return cls(registry, LIVE, members=members, device=device)
        if mode != SHOWCASE:
            raise ValueError(f"mode must be 'auto' or one of {MODES}.")
        return cls(registry, SHOWCASE, showcase=load_showcase(root, registry))

    def predict(
        self,
        images: Sequence[ImageInput],
        filenames: Sequence[str] | None = None,
        explain: bool = False,
    ) -> InferenceResult:
        """Score images and return image, group and optional Grad-CAM output.

        Args:
            images: PIL images or paths. In showcase mode only the file names
                matter.
            filenames: Names used for grouping; defaults to the path names.
            explain: Also compute fold-consensus Grad-CAM (live mode).

        Returns:
            Inference result with the locked decision per group.

        Raises:
            ShowcaseError: Showcase mode was asked about an unknown image.
        """
        names = (
            list(filenames)
            if filenames is not None
            else [
                Path(image).name if not isinstance(image, Image.Image) else f"image_{i}"
                for i, image in enumerate(images)
            ]
        )
        if len(names) != len(images):
            raise ValueError("filenames must match images one-to-one.")
        if self.mode == SHOWCASE:
            return self._showcase(names)

        batch = preprocess(images).to(self.device)
        family: dict[str, list[np.ndarray]] = {}
        with torch.inference_mode():
            for architecture, model in self.members:
                probs = model(batch).float().softmax(1)[:, 1].cpu().numpy()
                family.setdefault(architecture, []).append(probs)
        frame = pd.DataFrame({"filename": names})
        frame["group_id"] = [group_for(name) for name in names]
        for architecture, probs in family.items():
            frame[f"p_{architecture}"] = np.mean(probs, axis=0)
        frame["p_pneumonia"] = np.mean(np.concatenate(list(family.values())), axis=0)
        frame["prediction"] = (frame["p_pneumonia"] >= self.threshold).astype(int)
        result = InferenceResult(
            LIVE, self.threshold, frame, decide_groups(frame, self.threshold)
        )
        if explain:
            result.heatmaps = self.gradcam(batch)
        return result

    def gradcam(self, batch: torch.Tensor) -> dict[str, ArchitectureConsensus]:
        """Fold-consensus Grad-CAM for the PNEUMONIA logit per architecture."""
        stacks: dict[str, list[np.ndarray]] = {}
        for architecture, model in self.members:
            maps, _ = compute_member_gradcam(model, architecture, batch, 1)
            stacks.setdefault(architecture, []).append(maps)
        return {
            architecture: summarize_architecture_consensus(architecture, np.stack(maps))
            for architecture, maps in stacks.items()
        }

    def _showcase(self, names: list[str]) -> InferenceResult:
        cases = self.showcase.set_index("filename")
        unknown = [name for name in names if name not in cases.index]
        if unknown:
            raise ShowcaseError(
                f"frozen_showcase only serves {sorted(cases.index)}; "
                f"no stored result for {unknown}."
            )
        rows = cases.loc[names].reset_index()
        frame = pd.DataFrame(
            {
                "filename": rows["filename"],
                "group_id": rows["group_id"],
                "category": rows["category"],
                "p_resnet18": rows["p_resnet18"],
                "p_densenet121": rows["p_densenet121"],
                "p_pneumonia": rows["p_ensemble_image"],
            }
        )
        frame["prediction"] = (frame["p_pneumonia"] >= self.threshold).astype(int)
        return InferenceResult(
            SHOWCASE, self.threshold, frame, decide_groups(frame, self.threshold)
        )


def load_showcase(root: Path, registry: FrozenModelConfig) -> pd.DataFrame:
    """Load the frozen Grad-CAM cases and check them against the lock.

    Args:
        root: Repository root.
        registry: Frozen configuration supplying the threshold.

    Returns:
        Case manifest with one row per showcased image, plus the five-fold
        mean probability of each architecture family.

    Raises:
        ValueError: The stored cases disagree with the locked threshold or
            the family means do not reproduce the ensemble probability.
    """
    cases = pd.read_csv(root / SHOWCASE_DIR / "gradcam_case_manifest.csv")
    if not np.allclose(cases["threshold"], registry.threshold, rtol=0, atol=1e-12):
        raise ValueError("Showcase cases were produced with another threshold.")
    decided = (cases["p_ensemble_group"] >= registry.threshold).astype(int)
    if not decided.eq(cases["prediction"]).all():
        raise ValueError("Showcase predictions disagree with the locked threshold.")
    members = pd.read_csv(root / SHOWCASE_DIR / "gradcam_member_metrics.csv")
    family = members.pivot_table(
        index="filename", columns="architecture", values="p_pneumonia", aggfunc="mean"
    ).add_prefix("p_")
    cases = cases.join(family, on="filename")
    ensemble = cases[["p_resnet18", "p_densenet121"]].mean(axis=1)
    if not np.allclose(ensemble, cases["p_ensemble_image"], rtol=0, atol=FAMILY_ATOL):
        raise ValueError("Showcase family probabilities do not match the ensemble.")
    return cases
