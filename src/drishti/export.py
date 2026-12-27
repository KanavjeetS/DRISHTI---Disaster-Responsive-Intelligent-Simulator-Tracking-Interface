"""Writers and readers for YOLO-txt and COCO-json annotations.

Output layout produced by ``drishti annotate`` (all paths relative to the output dir)::

    classes.txt               YOLO class list, line N is the name of class id N
    labels/<sub>/<stem>.txt   one YOLO label file per successfully read image
    annotations.coco.json     COCO "instances" file (+ a non-standard "score")
    run_summary.json          counts, thresholds and every failed image with its error

Conventions:
* COCO ``category_id`` is ``class_id + 1`` (COCO ids start at 1); YOLO ids are 0-based.
* An image that was read but produced no detections gets an *empty* label file and a
  COCO image entry with no annotations: the model emitted no retained boxes;
  this is not human-confirmed absence.
* An image that could not be read gets neither; it is listed in ``run_summary.json``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from drishti import __version__
from drishti.errors import AnnotationFormatError
from drishti.fsutil import (
    atomic_write_json,
    atomic_write_text,
    safe_output_path,
    safe_relative_path,
)
from drishti.records import BBox, Detection, ImageResult

LABELS_DIR = "labels"
CLASSES_FILE = "classes.txt"
COCO_FILE = "annotations.coco.json"
SUMMARY_FILE = "run_summary.json"


# --------------------------------------------------------------------------- YOLO
def _ordered_names(class_names: Mapping[int, str]) -> list[str]:
    ids = sorted(class_names)
    if ids != list(range(len(ids))):
        raise AnnotationFormatError(f"YOLO class ids must be contiguous from 0, got {ids[:10]}")
    names = [class_names[i] for i in ids]
    if any(
        not isinstance(n, str) or not n.strip() or n.strip() != n or "\n" in n or "\r" in n
        for n in names
    ) or len(set(names)) != len(names):
        raise AnnotationFormatError("class names must be unique nonblank single lines")
    return names


def label_relpath(image_relpath: str) -> str:
    return safe_relative_path(image_relpath).with_suffix(".txt").as_posix()


def write_yolo(
    results: Iterable[ImageResult],
    class_names: Mapping[int, str],
    out_dir: Path,
    *,
    include_confidence: bool = False,
) -> int:
    """Write ``classes.txt`` and one label file per readable image. Returns files written.

    ``include_confidence`` appends the score as a 6th column (the format Ultralytics
    produces with ``save_conf=True``); leave it off for training labels.
    """
    ok = [r for r in results if r.ok]
    targets: dict[str, str] = {}
    writes: list[tuple[Path, str]] = []
    names = _ordered_names(class_names)
    for r in ok:
        target = label_relpath(r.relpath)
        key = target.casefold()
        if key in targets:
            raise AnnotationFormatError(
                f"{targets[key]!r} and {r.relpath!r} would both write {target!r}; "
                "rename one of them"
            )
        targets[key] = r.relpath
        _validate_result(r, class_names)
        lines = []
        for d in r.detections:
            cx, cy, w, h = d.box.to_yolo(r.width, r.height)
            row = f"{d.class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
            if include_confidence:
                row += f" {d.confidence:.6f}"
            lines.append(row)
        writes.append(
            (
                safe_output_path(out_dir, f"{LABELS_DIR}/{target}"),
                "\n".join(lines) + ("\n" if lines else ""),
            )
        )

    classes = safe_output_path(out_dir, CLASSES_FILE)
    labels = safe_output_path(out_dir, LABELS_DIR)
    if classes.exists() or (labels.exists() and any(labels.iterdir())):
        raise AnnotationFormatError(
            "refusing to overwrite an existing YOLO export; use a fresh destination"
        )
    atomic_write_text(classes, "\n".join(names) + "\n")
    for path, text in writes:
        atomic_write_text(path, text)

    return len(ok)


@dataclass(frozen=True, slots=True)
class YoloRow:
    class_id: int
    cx: float
    cy: float
    w: float
    h: float
    confidence: float | None = None

    def to_detection(self, width: int, height: int, names: Sequence[str]) -> Detection:
        if self.class_id >= len(names):
            raise AnnotationFormatError(f"class id {self.class_id} not in classes.txt")
        return Detection(
            class_id=self.class_id,
            label=names[self.class_id],
            confidence=1.0 if self.confidence is None else self.confidence,
            box=BBox.from_yolo(self.cx, self.cy, self.w, self.h, width, height),
        )


def parse_yolo_line(line: str, *, where: str = "") -> YoloRow:
    parts = line.split()
    if len(parts) not in (5, 6):
        raise AnnotationFormatError(f"{where}: expected 5 or 6 columns, got {len(parts)}")
    try:
        class_id = int(parts[0])
        values = [float(p) for p in parts[1:]]
    except ValueError as exc:
        raise AnnotationFormatError(f"{where}: non-numeric value in {line!r}") from exc
    if class_id < 0:
        raise AnnotationFormatError(f"{where}: negative class id")
    cx, cy, w, h = values[:4]
    if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
        raise AnnotationFormatError(f"{where}: coordinates must be normalised to [0, 1]")
    conf = values[4] if len(values) == 5 else None
    if conf is not None and not 0.0 <= conf <= 1.0:
        raise AnnotationFormatError(f"{where}: confidence must be in [0, 1]")
    if w <= 0 or h <= 0:
        raise AnnotationFormatError(f"{where}: box size must be positive")
    return YoloRow(class_id, cx, cy, w, h, conf)


def read_yolo(out_dir: Path) -> tuple[list[str], dict[str, list[YoloRow]]]:
    """Read ``classes.txt`` and every label file. Keys are label paths without ``.txt``."""
    classes_path = safe_output_path(out_dir, CLASSES_FILE)
    if not classes_path.is_file():
        raise AnnotationFormatError(f"missing {classes_path}")
    names = [n.strip() for n in classes_path.read_text(encoding="utf-8").splitlines() if n.strip()]
    labels_root = safe_output_path(out_dir, LABELS_DIR)
    rows: dict[str, list[YoloRow]] = {}
    for path in sorted(labels_root.rglob("*.txt")):
        path = safe_output_path(labels_root, path.relative_to(labels_root).as_posix())
        key = path.relative_to(labels_root.resolve()).with_suffix("").as_posix()
        rows[key] = [
            parse_yolo_line(line, where=f"{path.name}:{n}")
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
            if line.strip()
        ]
    return names, rows


# --------------------------------------------------------------------------- COCO
def _validate_result(result: ImageResult, class_names: Mapping[int, str]) -> None:
    safe_relative_path(result.relpath)
    if result.width <= 0 or result.height <= 0:
        raise AnnotationFormatError("image dimensions must be positive")
    for det in result.detections:
        if class_names.get(det.class_id) != det.label:
            raise AnnotationFormatError("detection class does not match class mapping")
        if det.box.clip(result.width, result.height).area <= 0:
            raise AnnotationFormatError("bounding box must have positive area inside image")


def to_coco(results: Iterable[ImageResult], class_names: Mapping[int, str]) -> dict[str, Any]:
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    ann_id = 1
    paths: set[str] = set()
    _ordered_names(class_names)
    for image_id, r in enumerate((r for r in results if r.ok), start=1):
        _validate_result(r, class_names)
        key = r.relpath.casefold()
        if key in paths:
            raise AnnotationFormatError("duplicate image file path")
        paths.add(key)
        images.append(
            {"id": image_id, "file_name": r.relpath, "width": r.width, "height": r.height}
        )
        for d in r.detections:
            box = d.box.clip(r.width, r.height)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": d.class_id + 1,
                    "bbox": [round(v, 3) for v in box.to_coco()],
                    "area": round(box.area, 3),
                    "iscrowd": 0,
                    "score": round(d.confidence, 6),
                }
            )
            ann_id += 1
    return {
        "info": {
            "description": "DRISHTI auto-labels (model output, not ground truth)",
            "version": __version__,
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": cid + 1, "name": name, "supercategory": "object"}
            for cid, name in sorted(class_names.items())
        ],
    }


def write_coco(
    results: Iterable[ImageResult], class_names: Mapping[int, str], path: Path
) -> dict[str, Any]:
    doc = to_coco(results, class_names)
    atomic_write_json(safe_output_path(path.parent, path.name), doc)
    return doc


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, val in pairs:
        if key in result:
            raise AnnotationFormatError("duplicate JSON object key")
        result[key] = val
    return result


def _require(obj: Mapping[str, Any], key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if not isinstance(obj, Mapping):
        raise AnnotationFormatError(f"{where}: expected an object")
    if key not in obj:
        raise AnnotationFormatError(f"{where}: missing key {key!r}")
    value = obj[key]
    if not isinstance(value, kind) or isinstance(value, bool):
        raise AnnotationFormatError(f"{where}: {key!r} has wrong type {type(value).__name__}")
    return value


def read_coco(path: Path) -> tuple[dict[int, str], list[ImageResult]]:
    """Parse and validate a COCO file written by :func:`write_coco` (or a compatible tool)."""
    try:
        if path.is_symlink() or not path.is_file():
            raise AnnotationFormatError("COCO file must be regular and non-symlinked")
        with path.open("rb") as stream:
            raw = stream.read(64 * 1024 * 1024 + 1)
        if len(raw) > 64 * 1024 * 1024:
            raise AnnotationFormatError("COCO file exceeds 64 MiB")
        doc = json.loads(raw, object_pairs_hook=_unique_json_pairs)
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise AnnotationFormatError(f"cannot read COCO file {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise AnnotationFormatError("COCO root must be an object")

    names: dict[int, str] = {}
    for cat in _require(doc, "categories", list, "root"):
        cid = _require(cat, "id", int, "category")
        if cid < 1 or cid - 1 in names:
            raise AnnotationFormatError(f"category id {cid} is invalid or duplicated")
        names[cid - 1] = str(_require(cat, "name", str, "category"))

    if len(set(names.values())) != len(names) or any(not name.strip() for name in names.values()):
        raise AnnotationFormatError("duplicate or blank class name")
    images: dict[int, dict[str, Any]] = {}
    paths: set[str] = set()
    for img in _require(doc, "images", list, "root"):
        iid = _require(img, "id", int, "image")
        if iid in images:
            raise AnnotationFormatError(f"duplicate image id {iid}")
        filename = _require(img, "file_name", str, f"image {iid}")
        safe_relative_path(filename)
        if filename.casefold() in paths:
            raise AnnotationFormatError("duplicate image file path")
        paths.add(filename.casefold())
        width = _require(img, "width", int, f"image {iid}")
        height = _require(img, "height", int, f"image {iid}")
        if width <= 0 or height <= 0:
            raise AnnotationFormatError("image dimensions must be positive")
        images[iid] = {"file_name": filename, "width": width, "height": height, "dets": []}

    seen_ann: set[int] = set()
    for ann in _require(doc, "annotations", list, "root"):
        aid = _require(ann, "id", int, "annotation")
        if aid in seen_ann:
            raise AnnotationFormatError(f"duplicate annotation id {aid}")
        seen_ann.add(aid)
        iid = _require(ann, "image_id", int, f"annotation {aid}")
        if iid not in images:
            raise AnnotationFormatError(f"annotation {aid} references unknown image {iid}")
        class_id = _require(ann, "category_id", int, f"annotation {aid}") - 1
        if class_id not in names:
            raise AnnotationFormatError(f"annotation {aid} references unknown category")
        bbox = _require(ann, "bbox", list, f"annotation {aid}")
        try:
            if any(
                not isinstance(value, (int, float)) or isinstance(value, bool) for value in bbox
            ):
                raise ValueError("bbox must contain numbers")
            box = BBox.from_coco(bbox)
            if box.area <= 0 or box.clip(images[iid]["width"], images[iid]["height"]).area <= 0:
                raise ValueError("bbox must have positive area inside image")
        except (TypeError, ValueError) as exc:
            raise AnnotationFormatError(f"annotation {aid}: bad bbox {bbox!r}") from exc
        try:
            raw_score = ann.get("score", 1.0)
            if not isinstance(raw_score, (float, int)) or isinstance(raw_score, bool):
                raise ValueError("confidence must be numeric")
            score = float(raw_score)
            det = Detection(class_id, names[class_id], score, box)
        except (TypeError, ValueError) as exc:
            raise AnnotationFormatError(f"annotation {aid}: {exc}") from exc
        images[iid]["dets"].append(det)

    results = [
        ImageResult(
            relpath=v["file_name"],
            width=v["width"],
            height=v["height"],
            detections=tuple(v["dets"]),
        )
        for _, v in sorted(images.items())
    ]
    return names, results


# ------------------------------------------------------------------------- Summary
def write_summary(summary: Mapping[str, Any], out_dir: Path) -> Path:
    path = out_dir / SUMMARY_FILE
    atomic_write_json(safe_output_path(out_dir, SUMMARY_FILE), dict(summary))
    return path
