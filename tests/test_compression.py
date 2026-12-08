from io import BytesIO

from PIL import Image

from src.data.compression import ReencodeJPEG, encode_jpeg
from src.data.resolution import Letterbox, LimitResolution


def test_quality_fixes_jpeg_quantization_across_images() -> None:
    a = Image.new("RGB", (20, 12), color="red")
    b = Image.new("L", (20, 12), color=184)
    original = a.tobytes()
    with (
        Image.open(BytesIO(encode_jpeg(a, 85))) as first,
        Image.open(BytesIO(encode_jpeg(b, 85))) as second,
        Image.open(BytesIO(encode_jpeg(a, 75))) as other_quality,
    ):
        assert first.quantization == second.quantization
        assert first.quantization != other_quality.quantization
        assert (first.mode, first.size) == ("L", a.size)
    assert encode_jpeg(a, 85) == encode_jpeg(a, 85)
    assert ReencodeJPEG(85)(a).size == a.size
    assert a.tobytes() == original


def test_letterbox_and_resolution_preserve_whole_frame() -> None:
    source = Image.new("L", (40, 20), color=255)
    assert LimitResolution(10)(source).size == (10, 5)
    assert LimitResolution(80)(source).size == source.size
    fitted = Letterbox(20)(source)
    assert fitted.size == (20, 20)
    assert fitted.getbbox() == (0, 5, 20, 15)
