"""Train-label-only balancing strategies for chest X-ray classification."""

from collections.abc import Iterable
from math import isfinite, log

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import WeightedRandomSampler

STRATEGIES = (
    "none",
    "weighted_ce",
    "sampler",
    "focal",
    "effective_ce",
    "effective_focal",
)
Labels = Iterable[int] | torch.Tensor


def _labels_tensor(labels: Labels) -> torch.Tensor:
    values = (
        labels.detach().cpu()
        if isinstance(labels, torch.Tensor)
        else list(labels)
    )
    tensor = torch.as_tensor(values).flatten()
    if tensor.numel() == 0 or not ((tensor == 0) | (tensor == 1)).all():
        raise ValueError("Training labels must be binary and nonempty.")
    return tensor.long()


def _counts(labels: torch.Tensor) -> torch.Tensor:
    counts = torch.bincount(labels, minlength=2)
    if (counts == 0).any():
        raise ValueError("Balancing requires both training classes.")
    return counts


def compute_class_weights(labels: Labels) -> torch.Tensor:
    """Compute inverse-frequency weights in NORMAL, PNEUMONIA order.

    Args:
        labels: Training labels for the active split only.

    Returns:
        CPU float32 tensor with values N/(2*n_class).
    """
    counts = _counts(_labels_tensor(labels)).float()
    return counts.sum() / (2 * counts)


def effective_number_weights(
    labels: Labels, beta: float = 0.999
) -> torch.Tensor:
    """Compute class-balanced weights using effective sample counts.

    Args:
        labels: Training labels for the active split only.
        beta: Discount in the half-open interval [0, 1).

    Returns:
        CPU float32 weights normalized to arithmetic mean one.
    """
    if not 0 <= beta < 1:
        raise ValueError("beta must be in [0, 1).")
    counts = _counts(_labels_tensor(labels)).double()
    if beta == 0:
        return torch.ones(2, dtype=torch.float32)
    weights = (1 - beta) / -(counts * log(beta)).expm1()
    return (weights / weights.mean()).float()


class FocalLoss(nn.Module):
    """Cross-entropy scaled by (1 - p_t)**gamma and optional class alpha."""

    def __init__(
        self,
        alpha: Iterable[float] | torch.Tensor | None = None,
        gamma: float = 2,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if not isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be finite and nonnegative.")
        if reduction not in ("none", "mean", "sum"):
            raise ValueError("Unknown focal reduction.")
        if alpha is not None:
            values = (
                list(alpha)
                if not isinstance(alpha, torch.Tensor)
                else alpha.detach()
            )
            alpha = torch.as_tensor(values, dtype=torch.float32).flatten()
            if not torch.isfinite(alpha).all() or (alpha < 0).any():
                raise ValueError(
                    "alpha weights must be finite and nonnegative."
                )
        self.register_buffer("alpha", alpha)
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate focal loss using unweighted probabilities for p_t.

        Args:
            logits: Unnormalized classifier outputs of shape (B, C).
            targets: Integer class indices of shape (B,).

        Returns:
            Per-image losses or their requested reduction.
        """
        log_pt = F.log_softmax(logits, dim=1).gather(1, targets[:, None])[:, 0]
        complement = (-log_pt.expm1()).clamp_min(
            torch.finfo(log_pt.dtype).tiny
        )
        loss = -log_pt * complement.pow(self.gamma)
        if self.alpha is not None:
            if self.alpha.numel() != logits.shape[1]:
                raise ValueError(
                    "alpha length must equal the number of classes."
                )
            loss = loss * self.alpha[targets]
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def class_weights_for_strategy(
    strategy: str, labels: Labels, beta: float = 0.999
) -> torch.Tensor | None:
    """Select the loss weights for a single configured strategy.

    Args:
        strategy: Imbalance setting from STRATEGIES.
        labels: Training labels only.
        beta: Discount used by effective-number strategies.

    Returns:
        Class weights, or None if the loss remains unweighted.
    """
    if strategy in ("none", "sampler"):
        return None
    if strategy in ("weighted_ce", "focal"):
        return compute_class_weights(labels)
    if strategy in ("effective_ce", "effective_focal"):
        return effective_number_weights(labels, beta)
    raise ValueError(f"Unknown imbalance strategy: {strategy}")


def build_classification_loss(
    strategy: str, labels: Labels, *, gamma: float = 2, beta: float = 0.999
) -> nn.Module:
    """Build the loss paired with the selected sampling strategy.

    Args:
        strategy: Imbalance setting from STRATEGIES.
        labels: Training labels only.
        gamma: Focal exponent.
        beta: Effective-number discount.

    Returns:
        Focal loss or cross-entropy. The sampler option uses unweighted CE.
    """
    weights = class_weights_for_strategy(strategy, labels, beta)
    if strategy in ("focal", "effective_focal"):
        return FocalLoss(alpha=weights, gamma=gamma)
    return nn.CrossEntropyLoss(weight=weights)


def make_weighted_sampler(
    labels: Labels, seed: int = 42
) -> WeightedRandomSampler:
    """Sample both classes equally in expectation using train labels.

    Args:
        labels: Training labels in dataset order.
        seed: Initial generator seed.

    Returns:
        A replacement sampler with one epoch of training-set length.
    """
    values = _labels_tensor(labels)
    weights = compute_class_weights(values)[values].double()
    return WeightedRandomSampler(
        weights,
        len(values),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
