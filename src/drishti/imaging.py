"""Image decoding and box rendering (Pillow only, always RGB)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from drishti.errors import ImageReadError
from drishti.records import Detection

# Distinct, colour-blind-friendly-ish palette (Okabe-Ito + extras), indexed by class id.
_PALETTE: tuple[tuple[int, int, int], ...] = (
    (230, 159, 0),
    (86, 180, 233),
    (0, 158, 115),
    (240, 228, 66),
    (0, 114, 178),
    (213, 94, 0),
    (204, 121, 167),
    (153, 153, 153),
)


def load_image(path: Path) -> Image.Image:
    """Decode ``path`` to an RGB image with EXIF orientation applied.

    Raises :class:`ImageReadError` for empty, truncated, non-image or oversized
    (decompression-bomb) files instead of leaking Pillow's exception zoo.
    """
    try:
        with Image.open(path) as raw:
            raw.load()
            oriented = ImageOps.exif_transpose(raw)
            return oriented.convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ImageReadError(f"cannot decode {path.name}: {exc}") from exc


def class_colour(class_id: int) -> tuple[int, int, int]:
    return _PALETTE[class_id % len(_PALETTE)]


def draw_detections(image: Image.Image, detections: Sequence[Detection]) -> Image.Image:
    """Return a copy of ``image`` with labelled boxes drawn on it."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    stroke = max(2, round(min(canvas.size) / 300))
    for det in detections:
        colour = class_colour(det.class_id)
        b = det.box.clip(*canvas.size)
        draw.rectangle((b.x1, b.y1, b.x2, b.y2), outline=colour, width=stroke)
        caption = f"{det.label} {det.confidence:.2f}"
        left, top, right, bottom = draw.textbbox((b.x1, b.y1), caption)
        text_h = bottom - top
        y = b.y1 - text_h - 2 if b.y1 - text_h - 2 >= 0 else b.y1
        draw.rectangle((b.x1, y, b.x1 + (right - left) + 4, y + text_h + 2), fill=colour)
        draw.text((b.x1 + 2, y), caption, fill=(0, 0, 0))
    return canvas
