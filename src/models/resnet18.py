"""Torchvision ResNet18 baseline for transfer learning."""

from torch import nn
from torchvision.models import ResNet, ResNet18_Weights
from torchvision.models import resnet18 as torchvision_resnet18

from src.models.registry import register_model


@register_model("resnet18")
def build_resnet18(
    num_classes: int = 2,
    *,
    pretrained: bool = False,
    freeze_backbone: bool = False,
) -> ResNet:
    """Build a ResNet18 with a randomly initialized classification head.

    Args:
        num_classes: Number of output logits per image.
        pretrained: Load torchvision's ImageNet-1K V1 weights.
        freeze_backbone: Disable gradients for all parameters outside fc.

    Returns:
        Torchvision ResNet18 configured for the target task.
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = torchvision_resnet18(weights=weights)
    if freeze_backbone:
        model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
