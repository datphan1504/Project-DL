"""Post-hoc Grad-CAM explainability for single and multi-architecture ensembles.

The implementation uses PyTorch module and tensor hooks directly with strict
``try...finally`` cleanup so looping over many images and 10-checkpoint
ensembles never leaks hooks or computation graphs.

Methodological note:
    Grad-CAM in this project is strictly *post-hoc*: it runs only after model
    selection and pooled-OOF threshold locking are frozen, and heatmaps explain
    a class logit rather than providing validated clinical lesion localization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ArchitectureConsensus:
    """Fold-consensus Grad-CAM summary for one backbone family.

    Attributes:
        architecture: Backbone identifier (e.g. ``"resnet18"`` or ``"densenet121"``).
        median_maps: Fold-wise median heatmaps shaped ``(n_cases, height, width)``.
        iqr_maps: Pixelwise interquartile range ``p75 - p25`` across folds,
            shaped ``(n_cases, height, width)``.
        mean_pixelwise_iqr: Mean spatial IQR per case shaped ``(n_cases,)``.
        consensus_border_mass: Outer-border activation fraction of each median
            map shaped ``(n_cases,)``.
    """

    architecture: str
    median_maps: np.ndarray
    iqr_maps: np.ndarray
    mean_pixelwise_iqr: np.ndarray
    consensus_border_mass: np.ndarray


class GradCAM:
    """Generate Grad-CAM maps from a named convolutional feature block.

    A single instance may be reused across batches. Call :meth:`close` when
    finished, or prefer using the instance as a context manager (``with
    GradCAM(...) as cam:``) so the forward hook is always removed.

    Args:
        model: Classifier returning logits shaped ``(batch, classes)``.
        target_layer: Spatial feature block outputting a 4-D tensor shaped
            ``(batch, channels, height, width)``.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._grad_handle: Any = None
        self._handle: Any = target_layer.register_forward_hook(self._capture_activation)

    def _remove_grad_hook(self) -> None:
        """Release any tensor-level backward hook attached during forward."""
        if self._grad_handle is not None:
            self._grad_handle.remove()
            self._grad_handle = None

    def _capture_activation(
        self,
        _module: nn.Module,
        _inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        """Store forward activations and attach a removable gradient hook."""
        if not isinstance(output, torch.Tensor) or output.ndim != 4:
            raise ValueError(
                "Grad-CAM target layer must return a 4-D tensor shaped "
                "(batch, channels, height, width)"
            )
        self._remove_grad_hook()
        self.activations = output
        if output.requires_grad:
            self._grad_handle = output.register_hook(self._capture_gradient)

    def _capture_gradient(self, gradient: torch.Tensor) -> None:
        """Store detached gradient of the explained logit wrt feature maps."""
        self.gradients = gradient.detach()

    def __call__(
        self,
        inputs: torch.Tensor,
        target_class: Union[int, torch.Tensor] = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute min-max normalized Grad-CAM maps for a batch of images.

        Args:
            inputs: Normalized model input shaped ``(B, C, H, W)``.
            target_class: Either one integer class index for the full batch or
                a 1-D tensor of length ``B`` giving per-sample class indices.

        Returns:
            Tuple ``(maps, logits)`` where ``maps`` has shape ``(B, H, W)``
            with values in ``[0, 1]`` and ``logits`` has shape ``(B, classes)``;
            both tensors are detached from the autograd graph.

        Raises:
            ValueError: If input or target shapes are invalid.
            RuntimeError: If the hook is closed or no activations/gradients
                were captured.
        """
        if self._handle is None:
            raise RuntimeError("GradCAM hook has already been closed")
        if inputs.ndim != 4:
            raise ValueError("inputs must have shape (batch, channels, height, width)")

        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        try:
            with torch.enable_grad():
                working = (
                    inputs
                    if inputs.requires_grad
                    else inputs.detach().requires_grad_(True)
                )
                logits = self.model(working)
                if logits.ndim != 2:
                    raise ValueError("model must return logits shaped (batch, classes)")

                batch_size, num_classes = logits.shape
                if isinstance(target_class, int):
                    if not 0 <= target_class < num_classes:
                        raise ValueError(
                            f"target_class {target_class} out of range for "
                            f"{num_classes} classes"
                        )
                    targets = torch.full(
                        (batch_size,),
                        target_class,
                        dtype=torch.long,
                        device=logits.device,
                    )
                else:
                    targets = target_class.to(device=logits.device, dtype=torch.long)
                    if targets.shape != (batch_size,):
                        raise ValueError("target_class tensor must have shape (batch,)")
                    if bool((targets < 0).any() or (targets >= num_classes).any()):
                        raise ValueError("target_class entries out of class range")

                selected_logits = logits.gather(1, targets[:, None]).sum()
                selected_logits.backward()

            if self.activations is None or self.gradients is None:
                raise RuntimeError(
                    "No Grad-CAM tensors were captured; verify the target layer "
                    "participates in the selected class logit"
                )

            activations = self.activations.detach()
            gradients = self.gradients.detach()
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            maps = torch.relu((weights * activations).sum(dim=1, keepdim=True))
            maps = F.interpolate(
                maps,
                size=inputs.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)

            flat = maps.flatten(1)
            minimum = flat.min(dim=1).values[:, None, None]
            maximum = flat.max(dim=1).values[:, None, None]
            denom = (maximum - minimum).clamp_min(1e-12)
            normalized = ((maps - minimum) / denom).clamp(0.0, 1.0)
            return normalized.detach(), logits.detach()
        finally:
            self._remove_grad_hook()
            self.activations = None
            self.gradients = None
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()

    def close(self) -> None:
        """Remove all registered forward and gradient hooks."""
        self._remove_grad_hook()
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self.activations = None
        self.gradients = None

    def __enter__(self) -> "GradCAM":
        """Enter context manager."""
        return self

    def __exit__(self, *_args: object) -> None:
        """Guarantee hook removal when leaving a ``with`` block."""
        self.close()


def resolve_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    """Return the last spatial convolutional block for a supported backbone.

    Args:
        model: Instantiated project classifier.
        architecture: ``"resnet18"``, ``"densenet121"`` or ``"simple_cnn"``
            (alias ``"small_cnn"``).

    Returns:
        The spatial feature module used as the Grad-CAM target layer.

    Raises:
        ValueError: If ``architecture`` is unsupported.
    """
    if architecture == "resnet18":
        return model.layer4[-1]
    if architecture == "densenet121":
        return model.features.denseblock4
    if architecture in {"simple_cnn", "small_cnn"}:
        features = model.features
        if len(features) >= 2 and isinstance(
            features[-1], (nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d)
        ):
            return features[-2]
        return features[-1]
    raise ValueError(
        f"Unsupported Grad-CAM architecture: {architecture!r}. "
        "Choose resnet18, densenet121 or simple_cnn."
    )


def compute_member_gradcam(
    model: nn.Module,
    architecture: str,
    inputs: torch.Tensor,
    target_class: Union[int, torch.Tensor] = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run Grad-CAM for one checkpoint member with guaranteed hook cleanup.

    Args:
        model: Instantiated backbone member.
        architecture: Supported architecture name for :func:`resolve_target_layer`.
        inputs: Normalized input batch shaped ``(B, C, H, W)``.
        target_class: Class index (default ``1`` for ``PNEUMONIA``) to explain.

    Returns:
        Tuple ``(heatmaps, positive_probs)`` as float numpy arrays on CPU,
        shaped ``(B, H, W)`` and ``(B,)`` respectively.
    """
    target_layer = resolve_target_layer(model, architecture)
    with GradCAM(model, target_layer) as explainer:
        maps, logits = explainer(inputs, target_class=target_class)
    probs = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
    return maps.cpu().numpy(), probs


def border_activation_mass(cam: np.ndarray, fraction: float = 0.15) -> float:
    """Compute the fraction of Grad-CAM mass falling inside the outer border.

    Args:
        cam: 2-D heatmap array shaped ``(height, width)`` with non-negative values.
        fraction: Border thickness as a fraction of height and width in ``(0, 0.5)``.

    Returns:
        Fraction of total heatmap mass located in the outer border frame, in
        ``[0.0, 1.0]`` (returns ``0.0`` if total activation mass is zero).

    Raises:
        ValueError: If ``cam`` is not 2-D or ``fraction`` is outside ``(0, 0.5)``.
    """
    arr = np.asarray(cam, dtype=float)
    if arr.ndim != 2:
        raise ValueError("cam must be a 2-D heatmap shaped (height, width)")
    if not 0.0 < fraction < 0.5:
        raise ValueError("fraction must lie strictly between 0 and 0.5")

    total = float(arr.sum())
    if total <= 1e-12:
        return 0.0

    height, width = arr.shape
    vertical = max(1, round(height * fraction))
    horizontal = max(1, round(width * fraction))
    border = np.zeros_like(arr, dtype=bool)
    border[:vertical, :] = True
    border[-vertical:, :] = True
    border[:, :horizontal] = True
    border[:, -horizontal:] = True
    return float(arr[border].sum() / total)


def summarize_architecture_consensus(
    architecture: str,
    member_maps: np.ndarray,
    border_fraction: float = 0.15,
) -> ArchitectureConsensus:
    """Aggregate per-fold Grad-CAM maps within a single backbone architecture.

    Because ResNet18 and DenseNet121 produce distinct feature spaces, consensus
    is summarized per architecture family using the pixelwise median across its
    folds and the pixelwise interquartile range (IQR) to quantify fold agreement.

    Args:
        architecture: Backbone identifier (e.g. ``"resnet18"`` or ``"densenet121"``).
        member_maps: Array of per-fold heatmaps shaped ``(n_folds, n_cases, H, W)``.
        border_fraction: Outer border fraction passed to
            :func:`border_activation_mass`.

    Returns:
        :class:`ArchitectureConsensus` holding median maps, pixelwise IQR maps,
        mean spatial IQR per case, and consensus border activation mass.

    Raises:
        ValueError: If ``member_maps`` is not a 4-D non-empty array.
    """
    stack = np.asarray(member_maps, dtype=float)
    if stack.ndim != 4 or stack.shape[0] < 1 or stack.shape[1] < 1:
        raise ValueError(
            "member_maps must be a non-empty 4-D array shaped "
            "(n_folds, n_cases, height, width)"
        )

    median_maps = np.median(stack, axis=0)
    iqr_maps = np.percentile(stack, 75, axis=0) - np.percentile(stack, 25, axis=0)
    mean_iqr = iqr_maps.mean(axis=(1, 2))
    border_masses = np.asarray(
        [border_activation_mass(cam, border_fraction) for cam in median_maps],
        dtype=float,
    )
    return ArchitectureConsensus(
        architecture=architecture,
        median_maps=median_maps,
        iqr_maps=iqr_maps,
        mean_pixelwise_iqr=mean_iqr,
        consensus_border_mass=border_masses,
    )
