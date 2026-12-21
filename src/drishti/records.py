"""Core value types shared by inference, filtering, export and review.

Boxes are stored in absolute pixel coordinates (x1, y1, x2, y2) of the image *as
decoded* (after EXIF orientation is applied). Conversions to and from the YOLO
(normalised centre/size) and COCO (absolute top-left/size) conventions live here so
every exporter and reader shares one implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        values = (self.x1, self.y1, self.x2, self.y2)
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f"box coordinates must be finite, got {values}")
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(f"box corners out of order: {values}")

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    def clip(self, image_width: int, image_height: int) -> BBox:
        """Clamp the box to the image bounds."""

        def clamp(v: float, hi: int) -> float:
            return min(max(v, 0.0), float(hi))

        return BBox(
            clamp(self.x1, image_width),
            clamp(self.y1, image_height),
            clamp(self.x2, image_width),
            clamp(self.y2, image_height),
        )

    # --- YOLO: class cx cy w h, all normalised to [0, 1] -------------------------
    def to_yolo(self, image_width: int, image_height: int) -> tuple[float, float, float, float]:
        _require_positive_size(image_width, image_height)
        b = self.clip(image_width, image_height)
        return (
            (b.x1 + b.x2) / 2.0 / image_width,
            (b.y1 + b.y2) / 2.0 / image_height,
            b.width / image_width,
            b.height / image_height,
        )

    @classmethod
    def from_yolo(
        cls, cx: float, cy: float, w: float, h: float, image_width: int, image_height: int
    ) -> BBox:
        _require_positive_size(image_width, image_height)
        if w < 0 or h < 0:
            raise ValueError("YOLO box width/height must be non-negative")
        return cls(
            (cx - w / 2.0) * image_width,
            (cy - h / 2.0) * image_height,
            (cx + w / 2.0) * image_width,
            (cy + h / 2.0) * image_height,
        )

    # --- COCO: [x, y, w, h] in pixels, (x, y) is the top-left corner -------------
    def to_coco(self) -> list[float]:
        return [self.x1, self.y1, self.width, self.height]

    @classmethod
    def from_coco(cls, bbox: list[float] | tuple[float, ...]) -> BBox:
        if len(bbox) != 4:
            raise ValueError(f"COCO bbox needs 4 numbers, got {len(bbox)}")
        x, y, w, h = (float(v) for v in bbox)
        return cls(x, y, x + w, y + h)


def _require_positive_size(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError(f"image size must be positive, got {width}x{height}")


@dataclass(frozen=True, slots=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    box: BBox

    def __post_init__(self) -> None:
        if self.class_id < 0:
            raise ValueError(f"class_id must be >= 0, got {self.class_id}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")


@dataclass(frozen=True, slots=True)
class ImageResult:
    """Outcome for one image. Exactly one of ``detections`` (possibly empty) or ``error``."""

    relpath: str  # POSIX path relative to the input root
    width: int = 0
    height: int = 0
    detections: tuple[Detection, ...] = field(default_factory=tuple)
    error: str | None = None
    elapsed_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None
