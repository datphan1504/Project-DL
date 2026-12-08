"""Deterministic preprocessing variants for the data ablations."""

from dataclasses import dataclass
from io import BytesIO

from PIL import Image


@dataclass(frozen=True)
class ReencodeJPEG:
    quality: int

    def __call__(self, image: Image.Image) -> Image.Image:
        with BytesIO() as encoded:
            image.convert("L").save(
                encoded, format="JPEG", quality=self.quality, optimize=False, progressive=False
            )
            encoded.seek(0)
            with Image.open(encoded) as decoded:
                return decoded.copy()


@dataclass(frozen=True)
class LimitResolution:
    max_side: int

    def __call__(self, image: Image.Image) -> Image.Image:
        longest = max(image.size)
        if longest <= self.max_side:
            return image
        scale = self.max_side / longest
        width, height = (max(1, round(side * scale)) for side in image.size)
        return image.resize((width, height), resample=Image.Resampling.BILINEAR)
