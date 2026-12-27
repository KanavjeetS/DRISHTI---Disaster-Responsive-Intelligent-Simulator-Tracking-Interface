from __future__ import annotations

import json
import logging
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from conftest import FakeDetector, MakeImage
from drishti.cli import main
from drishti.config import ModelSettings
from drishti.detector import Detector
from drishti.export import CLASSES_FILE, COCO_FILE, LABELS_DIR, SUMMARY_FILE, read_coco


@pytest.fixture(autouse=True)
def _reset_logging() -> Iterator[None]:
    yield
    logging.getLogger("drishti").handlers.clear()


class Factory:
    def __init__(self, detector: FakeDetector) -> None:
        self.detector = detector
        self.seen: list[ModelSettings] = []

    def __call__(self, model: ModelSettings) -> Detector:
        self.seen.append(model)
        return self.detector


@pytest.fixture
def factory() -> Factory:
    return Factory(FakeDetector(default=[(0, 0.9, (1, 1, 20, 20)), (1, 0.3, (2, 2, 10, 10))]))


def test_annotate_end_to_end(
    make_image: MakeImage,
    image_root: Path,
    tmp_path: Path,
    factory: Factory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    make_image("a.png", size=(40, 30))
    make_image("sub/b.jpg", size=(30, 40))
    out = tmp_path / "out"
    code = main(
        ["annotate", str(image_root), "-o", str(out), "--conf", "0.5"], detector_factory=factory
    )
    assert code == 0
    assert (out / CLASSES_FILE).is_file()
    assert (out / LABELS_DIR / "sub/b.txt").read_text().startswith("0 ")
    assert (out / "annotated/a.png").is_file()
    _, results = read_coco(out / COCO_FILE)
    assert [len(r.detections) for r in results] == [1, 1]  # the 0.3 'car' was filtered
    summary = json.loads((out / SUMMARY_FILE).read_text())
    assert summary["model"]["weights"] == "yolo11n.pt"
    printed = json.loads(capsys.readouterr().out)
    assert printed["detections_total"] == 2


def test_annotate_flags_override_config(
    make_image: MakeImage, image_root: Path, tmp_path: Path, factory: Factory
) -> None:
    make_image("a.png")
    make_image("sub/b.png")
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        '[model]\nweights="from-config.pt"\n[filter]\nmin_confidence=0.95\n'
        '[output]\nformats=["yolo"]\n'
    )
    out = tmp_path / "out"
    code = main(
        [
            "annotate",
            str(image_root),
            "-o",
            str(out),
            "-c",
            str(cfg),
            "--weights",
            "flag.pt",
            "--class-threshold",
            "car=0.1",
            "--classes",
            "car",
            "--no-recursive",
            "--no-annotated",
        ],
        detector_factory=factory,
    )
    assert code == 0
    assert factory.seen[0].weights == "flag.pt"
    assert not (out / COCO_FILE).exists()
    assert not (out / "annotated").exists()
    assert sorted(p.name for p in (out / LABELS_DIR).rglob("*.txt")) == ["a.txt"]
    assert (out / LABELS_DIR / "a.txt").read_text().startswith("1 ")  # only 'car' kept


def test_output_inside_input_is_not_reingested(
    make_image: MakeImage, image_root: Path, factory: Factory
) -> None:
    make_image("a.png")
    out = image_root / "out"
    assert main(["annotate", str(image_root), "-o", str(out)], detector_factory=factory) == 0
    assert main(["annotate", str(image_root), "-o", str(out)], detector_factory=factory) == 2
    summary = json.loads((out / SUMMARY_FILE).read_text())
    assert summary["images_total"] == 1


def test_partial_failure_exit_code(
    make_image: MakeImage, image_root: Path, tmp_path: Path, factory: Factory
) -> None:
    make_image("a.png")
    (image_root / "bad.jpg").write_bytes(b"nope")
    out = tmp_path / "out"
    assert main(["annotate", str(image_root), "-o", str(out)], detector_factory=factory) == 1
    summary = json.loads((out / SUMMARY_FILE).read_text())
    assert summary["failures"] == [{"image": "bad.jpg", "error": summary["failures"][0]["error"]}]


@pytest.mark.parametrize(
    "extra",
    [["--conf", "1.5"], ["--classes", "survivor"], ["--class-threshold", "oops"]],
)
def test_config_errors_exit_2(
    make_image: MakeImage,
    image_root: Path,
    tmp_path: Path,
    factory: Factory,
    extra: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    make_image("a.png")
    code = main(
        ["annotate", str(image_root), "-o", str(tmp_path / "o"), *extra], detector_factory=factory
    )
    assert code == 2
    assert "error:" in capsys.readouterr().err


def test_missing_source_exit_2(tmp_path: Path, factory: Factory) -> None:
    assert (
        main(
            ["annotate", str(tmp_path / "none"), "-o", str(tmp_path / "o")],
            detector_factory=factory,
        )
        == 2
    )


def test_classes_command(factory: Factory, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["classes"], detector_factory=factory) == 0
    assert capsys.readouterr().out.splitlines() == ["0\tperson", "1\tcar", "2\tboat"]


def test_export_reviewed_command(
    make_image: MakeImage,
    image_root: Path,
    tmp_path: Path,
    factory: Factory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    make_image("a.png")
    make_image("b.png")
    out = tmp_path / "out"
    main(["annotate", str(image_root), "-o", str(out)], detector_factory=factory)
    from drishti.review_store import record_review

    record_review(out, "b.png", "accepted")
    capsys.readouterr()
    assert main(["export-reviewed", str(out), "-d", str(tmp_path / "acc")]) == 0
    assert json.loads(capsys.readouterr().out) == {"images": 1, "detections": 2}
    assert main(["export-reviewed", str(tmp_path / "empty"), "-d", str(tmp_path / "x")]) == 2


def test_console_entry_point_runs() -> None:
    """Regression: the old script defined its GUI entry function but never called it,
    so `python src/drishti_annotator.py` loaded the model and exited without doing anything."""
    proc = subprocess.run(
        [sys.executable, "-m", "drishti", "--help"], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0
    assert "annotate" in proc.stdout
