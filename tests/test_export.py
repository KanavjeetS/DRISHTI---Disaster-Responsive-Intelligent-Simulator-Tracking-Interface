from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import NAMES
from drishti.errors import AnnotationFormatError
from drishti.export import (
    CLASSES_FILE,
    COCO_FILE,
    LABELS_DIR,
    parse_yolo_line,
    read_coco,
    read_yolo,
    to_coco,
    write_coco,
    write_yolo,
)
from drishti.records import BBox, Detection, ImageResult


@pytest.fixture
def results() -> list[ImageResult]:
    return [
        ImageResult(
            "a.jpg",
            200,
            100,
            (
                Detection(0, "person", 0.91, BBox(10, 20, 50, 80)),
                Detection(2, "boat", 0.33, BBox(100.5, 0, 199.5, 99)),
            ),
        ),
        ImageResult("sub/b.png", 64, 64, ()),  # read OK, nothing detected
        ImageResult("broken.jpg", error="cannot decode"),  # failed read
    ]


def boxes(r: ImageResult) -> list[tuple[int, float, float, float, float]]:
    return [(d.class_id, d.box.x1, d.box.y1, d.box.x2, d.box.y2) for d in r.detections]


def test_yolo_round_trip(results: list[ImageResult], tmp_path: Path) -> None:
    written = write_yolo(results, NAMES, tmp_path)
    assert written == 2
    assert (tmp_path / CLASSES_FILE).read_text() == "person\ncar\nboat\n"
    assert (tmp_path / LABELS_DIR / "sub/b.txt").read_text() == ""  # no retained model detections
    assert not (tmp_path / LABELS_DIR / "broken.txt").exists()  # failure is not a negative

    names, rows = read_yolo(tmp_path)
    assert names == ["person", "car", "boat"]
    assert set(rows) == {"a", "sub/b"}
    restored = [r.to_detection(200, 100, names) for r in rows["a"]]
    for got, want in zip(restored, results[0].detections, strict=True):
        assert got.label == want.label
        assert (got.box.x1, got.box.y1, got.box.x2, got.box.y2) == pytest.approx(
            (want.box.x1, want.box.y1, want.box.x2, want.box.y2), abs=1e-3
        )
        assert got.confidence == 1.0  # YOLO training labels carry no score


def test_yolo_confidence_column(results: list[ImageResult], tmp_path: Path) -> None:
    write_yolo(results, NAMES, tmp_path, include_confidence=True)
    first = (tmp_path / LABELS_DIR / "a.txt").read_text().splitlines()[0]
    assert first.split()[-1] == "0.910000"
    _, rows = read_yolo(tmp_path)
    assert rows["a"][0].confidence == pytest.approx(0.91)


def test_yolo_stem_collision_is_an_error(tmp_path: Path) -> None:
    clash = [ImageResult("a.jpg", 10, 10), ImageResult("a.png", 10, 10)]
    with pytest.raises(AnnotationFormatError, match="both write"):
        write_yolo(clash, NAMES, tmp_path)
    assert not (tmp_path / CLASSES_FILE).exists()  # nothing half-written


def test_yolo_requires_contiguous_ids(tmp_path: Path) -> None:
    with pytest.raises(AnnotationFormatError, match="contiguous"):
        write_yolo([], {0: "a", 2: "c"}, tmp_path)


@pytest.mark.parametrize(
    ("line", "msg"),
    [
        ("0 0.5 0.5 0.1", "columns"),
        ("x 0.5 0.5 0.1 0.1", "non-numeric"),
        ("-1 0.5 0.5 0.1 0.1", "negative"),
        ("0 1.5 0.5 0.1 0.1", "normalised"),
    ],
)
def test_parse_yolo_line_errors(line: str, msg: str) -> None:
    with pytest.raises(AnnotationFormatError, match=msg):
        parse_yolo_line(line, where="t")


def test_read_yolo_unknown_class_and_missing_classes(tmp_path: Path) -> None:
    with pytest.raises(AnnotationFormatError, match="missing"):
        read_yolo(tmp_path)
    write_yolo([], {0: "person"}, tmp_path)
    (tmp_path / LABELS_DIR).mkdir()
    (tmp_path / LABELS_DIR / "x.txt").write_text("3 0.5 0.5 0.1 0.1\n")
    names, rows = read_yolo(tmp_path)
    with pytest.raises(AnnotationFormatError, match="class id 3"):
        rows["x"][0].to_detection(10, 10, names)


def test_coco_round_trip(results: list[ImageResult], tmp_path: Path) -> None:
    path = tmp_path / COCO_FILE
    doc = write_coco(results, NAMES, path)
    assert [c["id"] for c in doc["categories"]] == [1, 2, 3]  # COCO ids start at 1
    assert [i["file_name"] for i in doc["images"]] == ["a.jpg", "sub/b.png"]
    assert [a["category_id"] for a in doc["annotations"]] == [1, 3]
    assert doc["annotations"][0]["bbox"] == [10, 20, 40, 60]
    assert doc["annotations"][0]["area"] == 2400

    names, restored = read_coco(path)
    assert names == NAMES
    assert [r.relpath for r in restored] == ["a.jpg", "sub/b.png"]
    for got, want in zip(boxes(restored[0]), boxes(results[0]), strict=True):
        assert got == pytest.approx(want)
    assert [d.confidence for d in restored[0].detections] == [0.91, 0.33]
    assert restored[1].detections == ()


def test_coco_ids_are_unique_and_consistent(results: list[ImageResult]) -> None:
    doc = to_coco(results, NAMES)
    with pytest.raises(AnnotationFormatError, match="duplicate image"):
        to_coco(results * 2, NAMES)
    ann_ids = [a["id"] for a in doc["annotations"]]
    img_ids = {i["id"] for i in doc["images"]}
    assert len(set(ann_ids)) == len(ann_ids)
    assert {a["image_id"] for a in doc["annotations"]} <= img_ids


def _coco(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "categories": [{"id": 1, "name": "person"}],
        "images": [{"id": 1, "file_name": "a.jpg", "width": 10, "height": 10}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5]}],
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    ("doc", "msg"),
    [
        ([], "root must be an object"),
        (
            _coco(images=[{"id": 1, "file_name": "a.jpg", "width": "10", "height": 10}]),
            "wrong type",
        ),
        (
            _coco(annotations=[{"id": 1, "image_id": 9, "category_id": 1, "bbox": [0, 0, 1, 1]}]),
            "unknown image",
        ),
        (
            _coco(annotations=[{"id": 1, "image_id": 1, "category_id": 7, "bbox": [0, 0, 1, 1]}]),
            "unknown category",
        ),
        (
            _coco(annotations=[{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, -1, 1]}]),
            "bad bbox",
        ),
        (
            _coco(
                annotations=[
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "score": 3}
                ]
            ),
            "confidence",
        ),
        (_coco(categories=[{"id": 0, "name": "x"}]), "invalid or duplicated"),
        (
            _coco(images=[{"id": 1, "file_name": "a", "width": 1, "height": 1}] * 2),
            "duplicate image",
        ),
        (
            _coco(
                annotations=[{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1]}] * 2
            ),
            "duplicate annotation",
        ),
        ({"images": []}, "missing key"),
    ],
)
def test_read_coco_validation(tmp_path: Path, doc: object, msg: str) -> None:
    path = tmp_path / "c.json"
    path.write_text(json.dumps(doc))
    with pytest.raises(AnnotationFormatError, match=msg):
        read_coco(path)


def test_read_coco_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "c.json"
    path.write_text("{not json")
    with pytest.raises(AnnotationFormatError, match="cannot read"):
        read_coco(path)


@pytest.mark.parametrize(
    "name",
    [
        "../outside.jpg",
        "/outside.jpg",
        "folder/../../escape.png",
        "C:/escape.png",
        "folder\\escape.png",
    ],
)
def test_traversal_paths_rejected(tmp_path: Path, name: str) -> None:
    path = tmp_path / "test.json"
    path.write_text(
        json.dumps(_coco(images=[{"id": 1, "file_name": name, "width": 10, "height": 10}]))
    )
    with pytest.raises(AnnotationFormatError, match="unsafe relative"):
        read_coco(path)
    with pytest.raises(AnnotationFormatError, match="unsafe relative"):
        write_yolo([ImageResult(name, 10, 10)], NAMES, tmp_path / "out")


def test_nonpositive_dimensions_rejected(tmp_path: Path) -> None:
    path = tmp_path / "test.json"
    path.write_text(
        json.dumps(_coco(images=[{"id": 1, "file_name": "a.jpg", "width": 0, "height": 10}]))
    )
    with pytest.raises(AnnotationFormatError, match="dimensions"):
        read_coco(path)


def test_symlinked_output_parent_rejected(tmp_path: Path) -> None:
    out = tmp_path / "out"
    outside = tmp_path / "outside"
    out.mkdir()
    outside.mkdir()
    (out / LABELS_DIR).symlink_to(outside, target_is_directory=True)
    with pytest.raises(AnnotationFormatError, match="symlink"):
        write_yolo([ImageResult("a.jpg", 10, 10)], NAMES, out)
    assert list(outside.iterdir()) == []
