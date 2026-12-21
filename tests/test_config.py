from __future__ import annotations

from pathlib import Path

import pytest

from drishti.config import Settings, load_settings, parse_class_threshold
from drishti.errors import ConfigError

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "drishti.toml"


def write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "c.toml"
    p.write_text(text)
    return p


def test_defaults() -> None:
    s = load_settings(None)
    assert s == Settings()
    assert s.filter.min_confidence == 0.25
    assert s.formats == frozenset({"yolo", "coco"})


def test_example_config_loads() -> None:
    s = load_settings(EXAMPLE)
    assert s.model.weights == "yolo11n.pt"
    assert s.filter.class_thresholds["person"] == 0.35


def test_full_config(tmp_path: Path) -> None:
    s = load_settings(
        write(
            tmp_path,
            """
[model]
weights = "w/best.pt"
imgsz = 320
device = "cpu"
iou = 0.5
[filter]
min_confidence = 0.4
include_classes = ["person", "boat"]
min_box_area = 16
[filter.class_thresholds]
person = 0.3
[input]
recursive = false
extensions = [".jpg"]
[output]
formats = ["coco"]
save_annotated = false
yolo_confidence_column = true
""",
        )
    )
    assert s.model.imgsz == 320
    assert s.model.device == "cpu"
    assert s.filter.include_classes == frozenset({"person", "boat"})
    assert s.filter.class_thresholds == {"person": 0.3}
    assert not s.recursive
    assert s.extensions == frozenset({".jpg"})
    assert s.formats == frozenset({"coco"})
    assert not s.save_annotated


@pytest.mark.parametrize(
    ("text", "msg"),
    [
        ("[bogus]\nx=1", "unknown section"),
        ("[model]\nwieghts='x'", "unknown key"),
        ("[model]\nimgsz=100", "multiple of 32"),
        ("[model]\nimgsz='640'", "wrong type"),
        ("[filter]\nmin_confidence=true", "wrong type"),
        ("[filter]\nmin_confidence=2", "between 0 and 1"),
        ("[output]\nformats=['voc']", "formats"),
        ("[output]\nformats=[]", "formats"),
        ("[filter]\ninclude_classes=[1]", "non-empty strings"),
        ("model = 3", "must be a table"),
        ("not toml [", "invalid TOML"),
        ("[model]\niou=1.5", "iou"),
    ],
)
def test_invalid_configs(tmp_path: Path, text: str, msg: str) -> None:
    with pytest.raises(ConfigError, match=msg):
        load_settings(write(tmp_path, text))


def test_missing_config(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.toml")


def test_parse_class_threshold() -> None:
    assert parse_class_threshold("traffic light=0.4") == ("traffic light", 0.4)
    for bad in ("person", "=0.4", "person=high"):
        with pytest.raises(ConfigError):
            parse_class_threshold(bad)
