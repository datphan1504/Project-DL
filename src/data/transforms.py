"""Canonical image transforms for training, evaluation and inference."""

from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.data.compression import ReencodeJPEG
from src.data.config import DataConfig
from src.data.resolution import Letterbox, LimitResolution

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(
    config: DataConfig, *, training: bool = False
) -> transforms.Compose:
    """Build a grayscale-to-ImageNet tensor pipeline.

    Args:
        config: Resize, augmentation and intervention settings.
        training: Apply the configured stochastic policy during training.

    Returns:
        Transform from a PIL image to a normalized three-channel tensor.
    """
    steps = [transforms.Grayscale(num_output_channels=1)]
    if config.source_max_side is not None:
        steps.append(LimitResolution(config.source_max_side))
    if config.jpeg_quality is not None:
        steps.append(ReencodeJPEG(config.jpeg_quality))

    policy = config.augmentation if training else "none"
    flip = transforms.RandomHorizontalFlip(config.horizontal_flip_probability)
    if policy in ("paper", "advanced"):
        steps.append(flip)
    if policy == "advanced":
        steps.append(
            transforms.RandomRotation(
                min(config.rotation_degrees, 7),
                interpolation=InterpolationMode.BILINEAR,
                expand=True,
            )
        )
    steps.append(transforms.Grayscale(num_output_channels=3))
    size = config.image_size
    if config.resize == "letterbox":
        steps.append(Letterbox(size))
    else:
        steps.append(transforms.Resize((size, size), antialias=True))

    if policy == "legacy":
        steps.extend(
            [flip, transforms.RandomRotation(config.rotation_degrees)]
        )
    if policy in ("paper", "advanced"):
        contrast = 0.15 if policy == "advanced" else 0
        steps.extend(
            [
                transforms.RandomAffine(
                    degrees=0,
                    scale=(0.9, 1.0),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.ColorJitter(brightness=0.2, contrast=contrast),
            ]
        )
    if policy == "advanced" and size > 1:
        blur = transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))
        steps.append(transforms.RandomApply([blur], p=0.1))
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(steps)


def get_train_transforms(config: DataConfig) -> transforms.Compose:
    """Return training transforms for the supplied configuration."""
    return build_transform(config, training=True)


def get_eval_transforms(config: DataConfig) -> transforms.Compose:
    """Return deterministic transforms shared by evaluation and inference."""
    return build_transform(config)
