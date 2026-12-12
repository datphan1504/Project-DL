"""Shared transform entry points for canonical callers."""

from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.data.transforms import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_transform,
    get_eval_transforms,
    get_train_transforms,
)

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "build_transform",
    "get_eval_transforms",
    "get_train_transforms",
    "get_research_train_transforms",
]


def get_research_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Build the shared strong augmentation of the RES-02 research recipes.

    Args:
        image_size: Target square size in pixels.

    Returns:
        Grayscale stretch, affine augmentation and ImageNet-normalized tensors.
    """
    return transforms.Compose(
        [
            transforms.Grayscale(3),
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(
                30,
                translate=(0.1, 0.1),
                scale=(0.8, 1.2),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
