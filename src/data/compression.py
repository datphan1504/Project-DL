"""Deterministic JPEG encoding and cache resizing for manipulation checks."""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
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


def resize_for_cache(image: Image.Image, size: int, mode: str) -> np.ndarray:
    """Resize a radiograph to the 8-bit cache grid used by Baseline v4 audits.

    Args:
        image: Source PIL image.
        size: Output square side length in pixels.
        mode: Either ``"stretch"`` or ``"letterbox"``.

    Returns:
        Grayscale ``uint8`` array shaped ``(size, size)``.

    Raises:
        ValueError: If ``mode`` is not ``"stretch"`` or ``"letterbox"``, or if
            ``size`` is not positive.
    """
    if size < 1:
        raise ValueError("Cache size must be positive.")
    gray = image.convert("L")
    if mode == "stretch":
        return np.asarray(
            gray.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8
        )
    if mode != "letterbox":
        raise ValueError(f"Unsupported resize mode: {mode!r}")
    gray.thumbnail((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(gray, dtype=np.uint8)
    canvas = Image.new("L", (size, size), color=int(np.median(array)))
    canvas.paste(gray, ((size - gray.width) // 2, (size - gray.height) // 2))
    return np.asarray(canvas, dtype=np.uint8)


@dataclass(frozen=True)
class ReencodeJPEG:
    """Round-trip a grayscale image through a fixed-quality encoder."""

    quality: int

    def __call__(self, image: Image.Image) -> Image.Image:
        with Image.open(BytesIO(encode_jpeg(image, self.quality))) as decoded:
            return decoded.copy()
