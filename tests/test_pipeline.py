from __future__ import annotations

import io
import json
import logging
from pathlib import Path

from conftest import NAMES, FakeDetector, MakeImage
from drishti.filtering import FilterConfig
from drishti.logging_setup import configure_logging
from drishti.pipeline import run_batch


def test_batch_filters_and_reports(make_image: MakeImage, image_root: Path) -> None:
    make_image("a.png", size=(100, 50))
    make_image("sub/b.png", size=(80, 80))
    fake = FakeDetector(
        script={
            (100, 50): [(0, 0.9, (0, 0, 10, 10)), (1, 0.2, (5, 5, 20, 20))],
            (80, 80): [(2, 0.6, (1, 1, 30, 30))],
        }
    )
    cfg = FilterConfig(min_confidence=0.5, class_thresholds={"car": 0.1})
    report = run_batch(image_root, fake, cfg)

    assert [c[1] for c in fake.calls] == [0.1, 0.1]  # asked for the lowest threshold
    by_path = {r.relpath: r for r in report.results}
    assert [d.label for d in by_path["a.png"].detections] == ["person", "car"]
    assert by_path["a.png"].width == 100
    assert [d.label for d in by_path["sub/b.png"].detections] == ["boat"]
    s = report.summary()
    assert s["images_total"] == 2
    assert s["images_failed"] == 0
    assert s["detections_total"] == 3
    assert s["detections_per_class"] == {"boat": 1, "car": 1, "person": 1}


def test_unreadable_and_failing_images_do_not_abort(
    make_image: MakeImage, image_root: Path
) -> None:
    make_image("good.png", size=(10, 10))
    make_image("explodes.png", size=(11, 11))
    (image_root / "corrupt.jpg").write_bytes(b"garbage")
    (image_root / "empty.png").write_bytes(b"")
    fake = FakeDetector(default=[(0, 0.9, (0, 0, 5, 5))], fail_on_size=(11, 11))

    report = run_batch(image_root, fake, FilterConfig())

    assert [r.relpath for r in report.succeeded] == ["good.png"]
    errors = {r.relpath: r.error for r in report.failed}
    assert set(errors) == {"corrupt.jpg", "empty.png", "explodes.png"}
    assert "RuntimeError" in str(errors["explodes.png"])
    assert "cannot decode" in str(errors["corrupt.jpg"])
    assert report.summary()["failures"][0]["image"] == "corrupt.jpg"


def test_annotated_previews_mirror_input_tree(
    make_image: MakeImage, image_root: Path, tmp_path: Path
) -> None:
    make_image("x/y/a.png", size=(32, 32))
    out = tmp_path / "prev"
    run_batch(
        image_root,
        FakeDetector(default=[(0, 0.9, (1, 1, 20, 20))]),
        FilterConfig(),
        annotated_dir=out,
    )
    assert (out / "x/y/a.png").is_file()


def test_empty_folder(image_root: Path) -> None:
    report = run_batch(image_root, FakeDetector(), FilterConfig())
    assert report.results == []
    assert report.summary()["images_total"] == 0


def test_json_logs_are_one_object_per_line(make_image: MakeImage, image_root: Path) -> None:
    make_image("a.png")
    (image_root / "bad.png").write_bytes(b"x")
    stream = io.StringIO()
    configure_logging("json", "INFO", stream)
    try:
        run_batch(image_root, FakeDetector(names=NAMES), FilterConfig())
    finally:
        logging.getLogger("drishti").handlers.clear()
    records = [json.loads(line) for line in stream.getvalue().splitlines()]
    events = [r["event"] for r in records]
    assert events[0] == "batch_started"
    assert "image_unreadable" in events
    assert events[-1] == "batch_finished"
    finished = records[-1]
    assert finished["images_total"] == 2
    assert finished["images_failed"] == 1
    assert {"ts", "level", "logger"} <= set(finished)


def test_text_logs_include_fields(make_image: MakeImage, image_root: Path) -> None:
    make_image("a.png")
    stream = io.StringIO()
    configure_logging("text", "DEBUG", stream)
    try:
        run_batch(image_root, FakeDetector(), FilterConfig())
    finally:
        logging.getLogger("drishti").handlers.clear()
    assert "image_processed image=a.png" in stream.getvalue()
