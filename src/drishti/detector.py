"""Detector interface and the Ultralytics YOLO implementation.

Anything with a ``class_names`` mapping and a ``detect(image, min_confidence)``
method is a detector. Tests use a scripted fake, so neither PyTorch nor model
weights are needed to exercise the pipeline, exporters or review server.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from PIL import Image

from drishti.errors import DetectorUnavailableError
from drishti.evaluation import SAFE_CLASSES
from drishti.records import BBox, Detection


@runtime_checkable
class Detector(Protocol):
    @property
    def class_names(self) -> Mapping[int, str]:
        """Class id -> human-readable label, for every class the model can emit."""
        ...

    def detect(self, image: Image.Image, *, min_confidence: float) -> list[Detection]:
        """Return detections with confidence >= ``min_confidence`` for an RGB image."""
        ...


class UltralyticsDetector:
    """Wraps ``ultralytics.YOLO``. Imports ultralytics lazily (it pulls in PyTorch)."""

    def __init__(
        self,
        weights: str | Path,
        *,
        imgsz: int = 640,
        device: str | None = None,
        iou: float = 0.7,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise DetectorUnavailableError(
                "the YOLO backend is not installed; run: pip install 'drishti[yolo]'"
            ) from exc

        weights_str = str(weights)
        looks_like_path = Path(weights_str).suffix == ".pt" and (
            "/" in weights_str or "\\" in weights_str
        )
        if looks_like_path and not Path(weights_str).is_file():
            raise DetectorUnavailableError(f"weights file not found: {weights_str}")
        try:
            self._model: Any = YOLO(weights_str)
        except Exception as exc:  # ultralytics raises a wide range of errors here
            raise DetectorUnavailableError(
                f"could not load weights {weights_str!r}: {exc}"
            ) from exc
        if imgsz <= 0 or imgsz % 32:
            raise DetectorUnavailableError(f"imgsz must be a positive multiple of 32, got {imgsz}")
        self._imgsz = imgsz
        self._device = device
        self._iou = iou
        self._names: dict[int, str] = {int(k): str(v) for k, v in self._model.names.items()}

    @property
    def class_names(self) -> Mapping[int, str]:
        return self._names

    def detect(self, image: Image.Image, *, min_confidence: float) -> list[Detection]:
        return self._predict(image, min_confidence=min_confidence)

    def detect_supplies(
        self, image: Image.Image, *, min_confidence: float, labels: Collection[str]
    ) -> list[Detection]:
        """Restrict the existing backend to explicit civilian supply classes."""
        if (
            not labels
            or not set(labels) <= SAFE_CLASSES
            or not set(labels) <= set(self._names.values())
        ):
            raise DetectorUnavailableError("unknown or unsupported civilian supply labels")
        ids = [cid for cid, name in self._names.items() if name in labels]
        return [
            d
            for d in self._predict(image, min_confidence=min_confidence, classes=ids)
            if d.class_id in ids
        ]

    def _predict(
        self, image: Image.Image, *, min_confidence: float, classes: list[int] | None = None
    ) -> list[Detection]:
        results = self._model.predict(
            source=image,  # PIL RGB in, so ultralytics never re-decodes from disk
            conf=min_confidence,
            iou=self._iou,
            imgsz=self._imgsz,
            device=self._device,
            verbose=False,
            **({"classes": classes} if classes is not None else {}),
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy().tolist()
        cls_ids = boxes.cls.cpu().numpy().astype(int).tolist()
        confs = boxes.conf.cpu().numpy().tolist()
        out: list[Detection] = []
        for (x1, y1, x2, y2), cid, conf in zip(xyxy, cls_ids, confs, strict=True):
            out.append(
                Detection(
                    class_id=int(cid),
                    label=self._names.get(int(cid), str(cid)),
                    confidence=min(max(float(conf), 0.0), 1.0),
                    box=BBox(float(x1), float(y1), float(x2), float(y2)).clip(*image.size),
                )
            )
        return out
