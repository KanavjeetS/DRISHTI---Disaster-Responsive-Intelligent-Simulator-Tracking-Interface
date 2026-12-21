"""Shared fixtures. ``FakeDetector`` stands in for YOLO so no weights or torch are needed."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from PIL import Image

from drishti.records import BBox, Detection

NAMES: dict[int, str] = {0: "person", 1: "car", 2: "boat"}


class FakeDetector:
    """Returns scripted detections, keyed by image size, scaled to the image.

    ``script`` maps (width, height) -> list of (class_id, confidence, (x1, y1, x2, y2)).
    Images of an unscripted size get the ``default`` script. Detections below
    ``min_confidence`` are dropped, mimicking how YOLO's ``conf=`` argument behaves.
    """

    def __init__(
        self,
        script: Mapping[tuple[int, int], list[tuple[int, float, tuple[float, float, float, float]]]]
        | None = None,
        default: list[tuple[int, float, tuple[float, float, float, float]]] | None = None,
        names: Mapping[int, str] = NAMES,
        fail_on_size: tuple[int, int] | None = None,
    ) -> None:
        self.script = dict(script or {})
        self.default = default if default is not None else []
        self._names = dict(names)
        self.fail_on_size = fail_on_size
        self.calls: list[tuple[tuple[int, int], float]] = []

    @property
    def class_names(self) -> Mapping[int, str]:
        return self._names

    def detect(self, image: Image.Image, *, min_confidence: float) -> list[Detection]:
        self.calls.append((image.size, min_confidence))
        if self.fail_on_size == image.size:
            raise RuntimeError("simulated backend failure")
        rows = self.script.get(image.size, self.default)
        return [
            Detection(cid, self._names[cid], conf, BBox(*box))
            for cid, conf, box in rows
            if conf >= min_confidence
        ]


MakeImage = Callable[..., Path]


@pytest.fixture
def make_image(tmp_path: Path) -> MakeImage:
    """Create an RGB image file under ``tmp_path/images``; returns its path."""

    def _make(
        rel: str,
        size: tuple[int, int] = (64, 48),
        colour: tuple[int, int, int] = (200, 30, 30),
        exif_orientation: int | None = None,
    ) -> Path:
        path = tmp_path / "images" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", size, colour)
        if exif_orientation is not None:
            exif = img.getexif()
            exif[0x0112] = exif_orientation
            img.save(path, exif=exif)
        else:
            img.save(path)
        return path

    return _make


@pytest.fixture
def image_root(tmp_path: Path) -> Path:
    root = tmp_path / "images"
    root.mkdir(exist_ok=True)
    return root
