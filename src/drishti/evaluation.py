"""Offline evaluation of explicitly selected civilian supply labels (not COCO mAP)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from drishti.errors import AnnotationFormatError
from drishti.fsutil import safe_relative_path
from drishti.records import BBox

SAFE_CLASSES = frozenset(
    {
        "bottle",
        "backpack",
        "suitcase",
        "cup",
        "bowl",
        "umbrella",
        "first aid kit",
        "water bottle",
        "food package",
        "blanket",
        "medical kit",
        "supply box",
        "handbag",
        "bench",
        "chair",
        "dining table",
        "book",
        "scissors",
    }
)
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_IMAGES = 100_000
MAX_SELECTED_PER_IMAGE = 1_000


@dataclass(frozen=True)
class BoxRecord:
    image: str
    label: str
    box: BBox
    score: float


def _fail(message: str) -> AnnotationFormatError:
    return AnnotationFormatError(message)


def _load(path: Path) -> tuple[dict[str, Any], str]:
    try:
        with path.open("rb") as stream:
            raw = stream.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise _fail("evaluation input exceeds byte limit")

        def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise _fail("duplicate evaluation JSON key")
                result[key] = value
            return result

        doc = json.loads(raw, object_pairs_hook=no_duplicate_keys)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        raise _fail("invalid evaluation JSON input") from exc
    if not isinstance(doc, dict):
        raise _fail("evaluation JSON root must be an object")
    return doc, hashlib.sha256(raw).hexdigest()


def _number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(f"{where}: expected finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise _fail(f"{where}: numeric overflow") from exc
    if not math.isfinite(result):
        raise _fail(f"{where}: expected finite number")
    return result


def _integer(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _fail("expected nonnegative integer ID or size")
    return value


def _rows(doc: dict[str, Any], name: str) -> list[dict[str, Any]]:
    rows = doc.get(name)
    if not isinstance(rows, list) or not all(isinstance(x, dict) for x in rows):
        raise _fail(f"missing or invalid {name} array")
    return rows


def _relpath(value: object) -> str:
    if not isinstance(value, str):
        raise _fail("invalid image path")
    return safe_relative_path(value).as_posix()


def _parse(
    doc: dict[str, Any], selected: set[str], *, prediction: bool
) -> tuple[dict[str, tuple[int, int]], list[BoxRecord], int]:
    categories: dict[int, str] = {}
    names: set[str] = set()
    for category in _rows(doc, "categories"):
        cid = _integer(category.get("id"))
        label = category.get("name")
        if not isinstance(label, str) or not label.strip() or cid in categories or label in names:
            raise _fail("duplicate or invalid category")
        categories[cid] = label
        names.add(label)
    if not selected <= names:
        raise _fail("selected classes must be declared in both annotation files")
    images: dict[str, tuple[int, int]] = {}
    paths: dict[int, str] = {}
    folded_paths: set[str] = set()
    for image in _rows(doc, "images"):
        iid = _integer(image.get("id"))
        name = _relpath(image.get("file_name"))
        w, h = _integer(image.get("width")), _integer(image.get("height"))
        if iid in paths or name.casefold() in folded_paths or min(w, h) == 0 or max(w, h) > 100_000:
            raise _fail("duplicate image ID/path or invalid dimensions")
        paths[iid] = name
        folded_paths.add(name.casefold())
        images[name] = (w, h)
        if len(images) > MAX_IMAGES:
            raise _fail("too many evaluation images")
    records: list[BoxRecord] = []
    ignored = 0
    seen_ids: set[int] = set()
    selected_counts: dict[str, int] = {}
    for entry in _rows(doc, "annotations"):
        aid = _integer(entry.get("id"))
        iid = _integer(entry.get("image_id"))
        cid = _integer(entry.get("category_id"))
        if aid in seen_ids or iid not in paths or cid not in categories:
            raise _fail("duplicate annotation ID or dangling reference")
        seen_ids.add(aid)
        label = categories[cid]
        if label not in selected:
            ignored += 1
            continue
        if entry.get("iscrowd", 0) != 0 or entry.get("ignore", 0) != 0:
            raise _fail("crowd/ignore annotations unsupported for selected labels")
        name = paths[iid]
        selected_counts[name] = selected_counts.get(name, 0) + 1
        if selected_counts[name] > MAX_SELECTED_PER_IMAGE:
            raise _fail("too many selected boxes in one image")
        bbox = entry.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise _fail("bbox must contain four finite coordinates")
        x, y, bw, bh = [_number(v, "bbox") for v in bbox]
        w, h = images[name]
        # DRISHTI serializes COCO coordinates to three decimal places.
        # Permit at most one rounding unit but clip only that tiny overflow.
        if min(x, y) < 0 or min(bw, bh) <= 0 or x + bw > w + 0.001001 or y + bh > h + 0.001001:
            raise _fail("degenerate or out-of-bounds bbox")
        box = BBox(x, y, min(x + bw, w), min(y + bh, h))
        if box.area <= 0:
            raise _fail("degenerate bbox after rounding")
        score = _number(entry.get("score"), "prediction score") if prediction else 1.0
        if not 0 <= score <= 1:
            raise _fail("prediction score outside [0, 1]")
        records.append(BoxRecord(name, label, box, score))
    return images, records, ignored


def _iou(a: BBox, b: BBox) -> float:
    overlap = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(
        0.0, min(a.y2, b.y2) - max(a.y1, b.y1)
    )
    return overlap / (a.area + b.area - overlap)


def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def evaluate_coco(
    truth_path: Path,
    prediction_path: Path,
    manifest_path: Path,
    *,
    iou_threshold: float = 0.5,
    confidence_threshold: float = 0.0,
) -> dict[str, Any]:
    """Compare two COCO documents on manifest-selected supply classes.

    Rank AP is the mean precision at each matched positive, divided by all truths;
    unmatched truths contribute zero. It is not COCO's interpolated mAP. Ties have
    deterministic image/box/coordinate order; no threshold tuning is performed.
    """
    iou = _number(iou_threshold, "IoU threshold")
    confidence = _number(confidence_threshold, "confidence threshold")
    if not 0 < iou <= 1 or not 0 <= confidence <= 1:
        raise _fail("threshold outside allowed range")
    manifest, manifest_sha = _load(manifest_path)
    for field in ("dataset", "source", "license", "split"):
        if not isinstance(manifest.get(field), str) or not manifest[field].strip():
            raise _fail(f"manifest requires {field}")
    if manifest.get("evaluation_kind") not in ("synthetic-developer", "independent-annotated"):
        raise _fail("manifest evaluation_kind must be explicit")
    classes = manifest.get("classes")
    if (
        not isinstance(classes, list)
        or not classes
        or not all(isinstance(x, str) and x in SAFE_CLASSES for x in classes)
        or len(set(classes)) != len(classes)
    ):
        raise _fail("manifest classes must be distinct supported civilian supply labels")
    selected = set(classes)
    truth_doc, truth_sha = _load(truth_path)
    prediction_doc, prediction_sha = _load(prediction_path)
    if manifest.get("truth_sha256") != truth_sha:
        raise _fail("ground-truth digest differs from manifest")
    truths, gt_boxes, ignored_truth = _parse(truth_doc, selected, prediction=False)
    predicted, pred_boxes, ignored_pred = _parse(prediction_doc, selected, prediction=True)
    if not truths:
        raise _fail("ground truth contains no evaluation images")
    if not predicted.keys() <= truths.keys():
        raise _fail("prediction contains images outside evaluation population")
    if any(truths[name] != dims for name, dims in predicted.items()):
        raise _fail("image dimensions differ")
    metrics: dict[str, Any] = {}
    total_tp = total_fp = total_fn = 0
    for label in sorted(selected):
        gt: dict[str, list[BBox]] = {}
        for box in gt_boxes:
            if box.label == label:
                gt.setdefault(box.image, []).append(box.box)
        for boxes in gt.values():
            boxes.sort(key=lambda b: (b.x1, b.y1, b.x2, b.y2))
        ranked = sorted(
            (p for p in pred_boxes if p.label == label),
            key=lambda p: (-p.score, p.image, p.box.x1, p.box.y1, p.box.x2, p.box.y2),
        )
        positives = sum(len(b) for b in gt.values())
        used: dict[str, set[int]] = {}
        rank_tp = tp = fp = 0
        accumulated_precision = 0.0
        for rank, prediction in enumerate(ranked, 1):
            matched = used.setdefault(prediction.image, set())
            candidates = [
                (_iou(prediction.box, box), index)
                for index, box in enumerate(gt.get(prediction.image, []))
                if index not in matched
            ]
            best = max(candidates, default=(0.0, -1), key=lambda pair: (pair[0], -pair[1]))
            is_tp = best[0] >= iou
            if is_tp:
                matched.add(best[1])
                rank_tp += 1
                accumulated_precision += rank_tp / rank
            if prediction.score >= confidence:
                tp += int(is_tp)
                fp += int(not is_tp)
        fn = positives - tp
        metrics[label] = {
            "ground_truth": positives,
            "predictions": len(ranked),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, positives),
            "rank_ap": accumulated_precision / positives if positives else None,
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn
    missing = sorted(truths.keys() - predicted.keys())
    return {
        "method": "greedy-score-ranked-iou-v1",
        "iou_threshold": iou,
        "confidence_threshold": confidence,
        "provenance": {
            "dataset": manifest["dataset"],
            "source": manifest["source"],
            "license": manifest["license"],
            "split": manifest["split"],
            "evaluation_kind": manifest["evaluation_kind"],
            "truth_sha256": truth_sha,
            "prediction_sha256": prediction_sha,
            "manifest_sha256": manifest_sha,
        },
        "coverage": {
            "expected_images": len(truths),
            "predicted_images": len(predicted),
            "missing_images": missing,
            "complete": not missing,
        },
        "ignored_unselected_annotations": {"truth": ignored_truth, "prediction": ignored_pred},
        "per_class": metrics,
        "micro": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": _ratio(total_tp, total_tp + total_fp),
            "recall": _ratio(total_tp, total_tp + total_fn),
        },
        "limitations": [
            "Provenance fields are caller assertions; annotation digests bind input files, "
            "not image bytes or license authenticity.",
            "Missing images count as missed positives; "
            "incomplete coverage is not a full benchmark.",
            "Rank AP is not COCO mAP and covers only supplied scores; "
            "upstream thresholding may omit candidates.",
            "Only selected static civilian supply classes are evaluated; "
            "no disaster, person or vehicle detection claims.",
        ],
    }
