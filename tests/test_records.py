from __future__ import annotations

import math

import pytest

from drishti.records import BBox, Detection, ImageResult


def test_yolo_round_trip() -> None:
    box = BBox(10, 20, 50, 60)
    cx, cy, w, h = box.to_yolo(100, 200)
    assert (cx, cy, w, h) == pytest.approx((0.3, 0.2, 0.4, 0.2))
    back = BBox.from_yolo(cx, cy, w, h, 100, 200)
    assert (back.x1, back.y1, back.x2, back.y2) == pytest.approx((10, 20, 50, 60))


def test_coco_round_trip() -> None:
    box = BBox(1.5, 2.5, 11.5, 22.5)
    assert box.to_coco() == [1.5, 2.5, 10.0, 20.0]
    assert BBox.from_coco(box.to_coco()) == box


def test_to_yolo_clips_out_of_frame_boxes() -> None:
    cx, cy, w, h = BBox(-10, -10, 60, 40).to_yolo(50, 50)
    assert all(0.0 <= v <= 1.0 for v in (cx, cy, w, h))
    assert w == pytest.approx(1.0)
    assert h == pytest.approx(0.8)


@pytest.mark.parametrize(
    "coords",
    [(5, 0, 1, 1), (0, 5, 1, 1), (math.nan, 0, 1, 1), (0, 0, math.inf, 1)],
)
def test_invalid_boxes_rejected(coords: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError, match="box"):
        BBox(*coords)


def test_zero_image_size_rejected() -> None:
    with pytest.raises(ValueError, match="image size"):
        BBox(0, 0, 1, 1).to_yolo(0, 10)


def test_from_coco_needs_four_numbers() -> None:
    with pytest.raises(ValueError, match="4 numbers"):
        BBox.from_coco([1, 2, 3])


@pytest.mark.parametrize(("cid", "conf"), [(-1, 0.5), (0, 1.5), (0, -0.1)])
def test_detection_validation(cid: int, conf: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        Detection(cid, "x", conf, BBox(0, 0, 1, 1))


def test_image_result_ok_flag() -> None:
    assert ImageResult("a.jpg", 1, 1).ok
    assert not ImageResult("a.jpg", error="boom").ok
