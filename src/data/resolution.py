"""Aspect-preserving source caps and final input sizing."""

from dataclasses import dataclass

from PIL import Image


def _scale_image(image: Image.Image, max_side: int) -> Image.Image:
    scale = max_side / max(image.size)
    width, height = (max(1, round(side * scale)) for side in image.size)
    return image.resize((width, height), resample=Image.Resampling.BILINEAR)


@dataclass(frozen=True)
class LimitResolution:
    """Cap the longest source edge and retain aspect ratio."""

    max_side: int

    def __post_init__(self) -> None:
        if self.max_side < 1:
            raise ValueError("max_side must be positive.")

    def __call__(self, image: Image.Image) -> Image.Image:
        if max(image.size) <= self.max_side:
            return image
        return _scale_image(image, self.max_side)


@dataclass(frozen=True)
class Letterbox:
    """Fit the full image in a square with centered zero padding."""

    size: int

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("Letterbox size must be positive.")

    def __call__(self, image: Image.Image) -> Image.Image:
        scaled = _scale_image(image, self.size)
        width, height = scaled.size
        padded = Image.new(image.mode, (self.size, self.size))
        offset = (self.size - width) // 2, (self.size - height) // 2
        padded.paste(scaled, offset)
        return padded
