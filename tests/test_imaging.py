from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from conftest import MakeImage
from drishti.errors import ImageReadError
from drishti.imaging import class_colour, draw_detections, load_image
from drishti.records import BBox, Detection


def test_load_image_returns_rgb(tmp_path: Path) -> None:
    p = tmp_path / "grey.png"
    Image.new("L", (10, 5), 128).save(p)
    img = load_image(p)
    assert img.mode == "RGB"
    assert img.size == (10, 5)


def test_exif_orientation_is_applied(make_image: MakeImage) -> None:
    # Orientation 6 = rotate 90 degrees; a 64x48 sensor image displays as 48x64.
    p = make_image("rot.jpg", size=(64, 48), exif_orientation=6)
    assert load_image(p).size == (48, 64)


@pytest.mark.parametrize(
    "content", [b"", b"definitely not an image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20]
)
def test_unreadable_files_raise_image_read_error(tmp_path: Path, content: bytes) -> None:
    p = tmp_path / "bad.png"
    p.write_bytes(content)
    with pytest.raises(ImageReadError, match=r"bad\.png"):
        load_image(p)


def test_truncated_jpeg_raises(tmp_path: Path) -> None:
    good = tmp_path / "good.jpg"
    Image.new("RGB", (200, 200), (10, 200, 10)).save(good, quality=95)
    cut = tmp_path / "cut.jpg"
    cut.write_bytes(good.read_bytes()[:300])
    with pytest.raises(ImageReadError):
        load_image(cut)


def test_draw_detections_keeps_rgb_channel_order() -> None:
    """Regression: the old script saved ultralytics' BGR plot() array via
    Image.fromarray, which swapped red and blue in every preview image."""
    img = Image.new("RGB", (100, 100), (255, 0, 0))
    out = draw_detections(img, [Detection(0, "person", 0.9, BBox(40, 40, 60, 60))])
    assert out.getpixel((5, 95)) == (255, 0, 0)  # untouched pixel is still red
    assert out.getpixel((40, 50)) == class_colour(0)  # box edge uses the class colour
    assert img.getpixel((40, 50)) == (255, 0, 0)  # input not mutated


def test_draw_detections_label_at_top_edge() -> None:
    img = Image.new("RGB", (50, 50))
    out = draw_detections(img, [Detection(1, "car", 0.5, BBox(0, 0, 49, 49))])
    assert out.size == (50, 50)


def test_bounded_source_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from drishti.imaging import load_image_with_digest, read_image_bytes

    p = tmp_path / "nested" / "image.png"
    p.parent.mkdir()
    Image.new("RGB", (20, 10)).save(p)
    monkeypatch.setattr("drishti.imaging.MAX_IMAGE_PIXELS", 100)
    with pytest.raises(ImageReadError, match="megapixels"):
        load_image_with_digest(p, tmp_path)
    monkeypatch.setattr("drishti.imaging.MAX_IMAGE_BYTES", 10)
    with pytest.raises(ImageReadError, match="bounded"):
        read_image_bytes(p, tmp_path)
    with pytest.raises(ImageReadError):
        read_image_bytes(tmp_path.parent / "outside.png", tmp_path)
