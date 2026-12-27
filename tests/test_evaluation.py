"""Developer-authored fixtures: these are not independent model metrics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from drishti.errors import AnnotationFormatError
from drishti.evaluation import evaluate_coco


def _doc(*, truth: bool) -> dict[str, Any]:
    return {
        "categories": [{"id": 7 if truth else 2, "name": "bottle"}],
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 40, "height": 40},
            {"id": 2, "file_name": "b.jpg", "width": 40, "height": 40},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 7 if truth else 2,
                "bbox": [0, 0, 10, 10],
                **({} if truth else {"score": 0.9}),
            },
            {
                "id": 2,
                "image_id": 2 if truth else 1,
                "category_id": 7 if truth else 2,
                "bbox": [0, 0, 10, 10],
                **({} if truth else {"score": 0.8}),
            },
        ],
    }


def _files(
    tmp_path: Path, truth: dict[str, Any], pred: dict[str, Any], classes: list[str] | None = None
) -> tuple[Path, Path, Path]:
    a, b, c = (tmp_path / x for x in ("truth.json", "pred.json", "manifest.json"))
    a.write_text(json.dumps(truth))
    b.write_text(json.dumps(pred))
    c.write_text(
        json.dumps(
            {
                "dataset": "developer fixtures",
                "source": "local synthetic",
                "license": "MIT",
                "split": "developer",
                "classes": classes or ["bottle"],
                "evaluation_kind": "synthetic-developer",
                "truth_sha256": hashlib.sha256(a.read_bytes()).hexdigest(),
            }
        )
    )
    return a, b, c


def test_duplicate_and_missing_positive(tmp_path: Path) -> None:
    report = evaluate_coco(*_files(tmp_path, _doc(truth=True), _doc(truth=False)))
    stats = report["per_class"]["bottle"]
    assert (stats["tp"], stats["fp"], stats["fn"]) == (1, 1, 1)
    assert (stats["precision"], stats["recall"], stats["rank_ap"]) == (0.5, 0.5, 0.5)
    assert report["coverage"]["complete"] is True


def test_missing_image_and_confidence_cutoff(tmp_path: Path) -> None:
    pred = _doc(truth=False)
    pred["images"].pop()
    result = evaluate_coco(*_files(tmp_path, _doc(truth=True), pred), confidence_threshold=0.85)
    assert result["micro"] == {"tp": 1, "fp": 0, "fn": 1, "precision": 1.0, "recall": 0.5}
    assert result["coverage"]["missing_images"] == ["b.jpg"]
    assert not result["coverage"]["complete"]


@pytest.mark.parametrize("defect", ["score", "crowd", "size", "id", "extra", "box"])
def test_refuses_invalid_selected_annotations(tmp_path: Path, defect: str) -> None:
    pred = _doc(truth=False)
    if defect == "score":
        del pred["annotations"][0]["score"]
    elif defect == "crowd":
        pred["annotations"][0]["iscrowd"] = 1
    elif defect == "size":
        pred["images"][0]["width"] = 41
    elif defect == "id":
        pred["annotations"][1]["id"] = 1
    elif defect == "extra":
        pred["images"][1]["file_name"] = "c.jpg"
    else:
        pred["annotations"][0]["bbox"] = [0, 0, 0, 1]
    with pytest.raises(AnnotationFormatError):
        evaluate_coco(*_files(tmp_path, _doc(truth=True), pred))


def test_requires_safe_labels_and_truth_digest(tmp_path: Path) -> None:
    a, b, c = _files(tmp_path, _doc(truth=True), _doc(truth=False), ["person"])
    with pytest.raises(AnnotationFormatError):
        evaluate_coco(a, b, c)
    a, b, c = _files(tmp_path, _doc(truth=True), _doc(truth=False))
    a.write_text(a.read_text() + " ")
    with pytest.raises(AnnotationFormatError, match="digest"):
        evaluate_coco(a, b, c)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("category-duplicate", "category"),
        ("class-undeclared", "selected classes"),
        ("case-alias", "duplicate image"),
        ("nonfinite", "finite"),
        ("negative-score", "outside"),
        ("malformed-bbox", "four finite"),
        ("wrong-shape", "array"),
        ("invalid-id", "integer"),
        ("empty-truth", "no evaluation images"),
    ],
)
def test_evaluation_fails_closed_on_malformed_inputs(
    tmp_path: Path, mutation: str, message: str
) -> None:
    truth, pred = _doc(truth=True), _doc(truth=False)
    if mutation == "category-duplicate":
        pred["categories"].append(pred["categories"][0])
    elif mutation == "class-undeclared":
        pred["categories"][0]["name"] = "backpack"
    elif mutation == "case-alias":
        pred["images"][1]["file_name"] = "A.JPG"
    elif mutation == "nonfinite":
        pred["annotations"][0]["score"] = float("nan")
    elif mutation == "negative-score":
        pred["annotations"][0]["score"] = -0.2
    elif mutation == "malformed-bbox":
        pred["annotations"][0]["bbox"] = [0, 0, 1]
    elif mutation == "wrong-shape":
        pred["annotations"] = {}
    elif mutation == "invalid-id":
        pred["images"][0]["id"] = True
    else:
        truth["images"] = truth["annotations"] = []
    with pytest.raises(AnnotationFormatError, match=message):
        evaluate_coco(*_files(tmp_path, truth, pred))


def test_evaluation_rejects_ambiguous_and_invalid_manifest(tmp_path: Path) -> None:
    a, b, c = _files(tmp_path, _doc(truth=True), _doc(truth=False))
    with pytest.raises(AnnotationFormatError, match="threshold"):
        evaluate_coco(a, b, c, iou_threshold=0)
    doc = json.loads(c.read_text())
    del doc["license"]
    c.write_text(json.dumps(doc))
    with pytest.raises(AnnotationFormatError, match="license"):
        evaluate_coco(a, b, c)
    c.write_text('{"dataset":"first","dataset":"second"}')
    with pytest.raises(AnnotationFormatError, match="duplicate"):
        evaluate_coco(a, b, c)
