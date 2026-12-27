"""Tests for the UltralyticsDetector adapter using a stand-in ``ultralytics`` module.

This checks our conversion code (tensor -> Detection, clipping, label lookup, argument
passing) without installing PyTorch or downloading weights.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import pytest
from PIL import Image

from drishti.errors import DetectorUnavailableError


class _Arr:
    def __init__(self, data: list[Any]) -> None:
        self.data = data

    def cpu(self) -> _Arr:
        return self

    def numpy(self) -> _Arr:
        return self

    def astype(self, kind: type) -> _Arr:
        return _Arr([kind(v) for v in self.data])

    def tolist(self) -> list[Any]:
        return list(self.data)


class _Boxes:
    def __init__(self, rows: list[tuple[float, float, float, float, int, float]]) -> None:
        self.xyxy = _Arr([list(r[:4]) for r in rows])
        self.cls = _Arr([float(r[4]) for r in rows])
        self.conf = _Arr([r[5] for r in rows])
        self._n = len(rows)

    def __len__(self) -> int:
        return self._n


class _FakeYOLO:
    instances: ClassVar[list[_FakeYOLO]] = []
    rows: ClassVar[list[tuple[float, float, float, float, int, float]]] = []

    def __init__(self, weights: str) -> None:
        if weights == "broken.pt":
            raise RuntimeError("bad checkpoint")
        self.weights = weights
        self.names = {0: "person", 1: "car"}
        self.predict_kwargs: dict[str, Any] = {}
        _FakeYOLO.instances.append(self)

    def predict(self, **kwargs: Any) -> list[Any]:
        self.predict_kwargs = kwargs
        boxes = _Boxes(self.rows) if self.rows else None
        return [types.SimpleNamespace(boxes=boxes)]


@pytest.fixture(autouse=True)
def fake_ultralytics(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("ultralytics")
    module.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", module)
    _FakeYOLO.instances.clear()
    _FakeYOLO.rows = []


def test_converts_boxes_and_clips() -> None:
    from drishti.detector import UltralyticsDetector

    _FakeYOLO.rows = [(-5.0, 2.0, 30.0, 70.0, 1, 0.8), (1.0, 1.0, 5.0, 5.0, 7, 1.0000001)]
    det = UltralyticsDetector("yolo11n.pt", imgsz=320, device="cpu", iou=0.5)
    out = det.detect(Image.new("RGB", (40, 60)), min_confidence=0.2)

    kwargs = _FakeYOLO.instances[0].predict_kwargs
    assert kwargs["conf"] == 0.2
    assert kwargs["imgsz"] == 320
    assert kwargs["device"] == "cpu"
    assert kwargs["iou"] == 0.5
    assert isinstance(kwargs["source"], Image.Image)
    first = out[0]
    assert (first.label, first.class_id) == ("car", 1)
    assert (first.box.x1, first.box.y2) == (0.0, 60.0)  # clipped to image
    assert out[1].label == "7"  # unknown id falls back to its number
    assert out[1].confidence == 1.0  # float noise above 1 is clamped


def test_no_boxes() -> None:
    from drishti.detector import UltralyticsDetector

    det = UltralyticsDetector("yolo11n.pt")
    assert det.detect(Image.new("RGB", (8, 8)), min_confidence=0.5) == []
    assert det.class_names == {0: "person", 1: "car"}


def test_missing_weights_path(tmp_path: Path) -> None:
    from drishti.detector import UltralyticsDetector

    with pytest.raises(DetectorUnavailableError, match="not found"):
        UltralyticsDetector(str(tmp_path / "missing.pt"))


def test_load_failure_and_bad_imgsz() -> None:
    from drishti.detector import UltralyticsDetector

    with pytest.raises(DetectorUnavailableError, match="could not load"):
        UltralyticsDetector("broken.pt")
    with pytest.raises(DetectorUnavailableError, match="multiple of 32"):
        UltralyticsDetector("yolo11n.pt", imgsz=100)


def test_supply_mode_filters_model_classes() -> None:
    from drishti.detector import UltralyticsDetector

    detector = UltralyticsDetector("yolo11n.pt")
    detector._names[2] = "bottle"  # controlled stand-in model label
    _FakeYOLO.rows = [(1.0, 1.0, 5.0, 5.0, 2, 0.8), (1.0, 1.0, 5.0, 5.0, 0, 0.8)]
    result = detector.detect_supplies(
        Image.new("RGB", (10, 10)), min_confidence=0.1, labels=["bottle"]
    )
    assert _FakeYOLO.instances[0].predict_kwargs["classes"] == [2]
    assert [d.label for d in result] == ["bottle"]
    with pytest.raises(DetectorUnavailableError, match="unsupported civilian"):
        detector.detect_supplies(Image.new("RGB", (10, 10)), min_confidence=0.1, labels=["person"])
