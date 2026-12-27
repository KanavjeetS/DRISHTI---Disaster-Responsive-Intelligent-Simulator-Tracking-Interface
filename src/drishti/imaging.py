"""Image decoding and box rendering (Pillow only, always RGB)."""

from __future__ import annotations

import hashlib
import io
import os
import stat
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from drishti.errors import ImageReadError
from drishti.fsutil import safe_relative_path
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


MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000


def read_image_bytes(path: Path, source_root: Path | None = None) -> bytes:
    """Bounded read from an explicit root, rejecting symlink components on POSIX."""
    root = (source_root or path.parent).resolve()
    try:
        relative = path.absolute().relative_to(root).as_posix() if source_root else path.name
        parts = safe_relative_path(relative).parts
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        if os.name == "posix":
            directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                for part in parts[:-1]:
                    child = os.open(
                        part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory
                    )
                    os.close(directory)
                    directory = child
                fd = os.open(parts[-1], flags, dir_fd=directory)
            finally:
                os.close(directory)
        else:
            # Windows callers must use a trusted non-mutating source tree.
            target = root
            for part in parts:
                target = target / part
                if target.is_symlink():
                    raise OSError("symlinked image path rejected")
            if not target.resolve().is_relative_to(root):
                raise OSError("source image escapes root")
            fd = os.open(target, flags)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_IMAGE_BYTES:
                raise OSError("source is not a bounded regular image file")
            content = stream.read(MAX_IMAGE_BYTES + 1)
            if len(content) > MAX_IMAGE_BYTES:
                raise OSError("image exceeds byte budget")
            return content
    except (OSError, ValueError) as exc:
        raise ImageReadError(f"cannot decode {path.name}: {exc}") from exc


def load_image_with_digest(path: Path, source_root: Path | None = None) -> tuple[Image.Image, str]:
    """Hash the exact bytes decoded, avoiding a separate check/read race."""
    content = read_image_bytes(path, source_root)
    try:
        with Image.open(io.BytesIO(content)) as raw:
            if raw.width * raw.height > MAX_IMAGE_PIXELS:
                raise OSError("decoded image exceeds 40 megapixels")
            raw.load()
            oriented = ImageOps.exif_transpose(raw)
            return oriented.convert("RGB"), hashlib.sha256(content).hexdigest()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise ImageReadError(f"cannot decode {path.name}: {exc}") from exc


def load_image(path: Path) -> Image.Image:
    """Decode one bounded RGB image with EXIF orientation applied."""
    return load_image_with_digest(path)[0]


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
