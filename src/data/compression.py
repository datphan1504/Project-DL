"""Deterministic JPEG encoding for manipulation checks."""

from dataclasses import dataclass
from io import BytesIO

from PIL import Image


def encode_jpeg(image: Image.Image, quality: int) -> bytes:
    """Encode a grayscale image at fixed non-progressive JPEG quality.

    Args:
        image: Source image.
        quality: Pillow JPEG quality from 1 to 100.

    Returns:
        Encoded JPEG bytes with unchanged dimensions.
    """
    if type(quality) is not int or not 1 <= quality <= 100:
        raise ValueError("JPEG quality must be an integer in [1, 100].")
    with BytesIO() as encoded:
        image.convert("L").save(
            encoded,
            format="JPEG",
            quality=quality,
            optimize=False,
            progressive=False,
        )
        return encoded.getvalue()


@dataclass(frozen=True)
class ReencodeJPEG:
    """Round-trip a grayscale image through a fixed-quality encoder."""

    quality: int

    def __call__(self, image: Image.Image) -> Image.Image:
        with Image.open(BytesIO(encode_jpeg(image, self.quality))) as decoded:
            return decoded.copy()
