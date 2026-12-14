"""Post-hoc explainability utilities for chest X-ray classifiers."""

from src.explainability.grad_cam import (
    ArchitectureConsensus,
    GradCAM,
    border_activation_mass,
    compute_member_gradcam,
    resolve_target_layer,
    summarize_architecture_consensus,
)

__all__ = [
    "ArchitectureConsensus",
    "GradCAM",
    "border_activation_mass",
    "compute_member_gradcam",
    "resolve_target_layer",
    "summarize_architecture_consensus",
]
