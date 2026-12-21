from __future__ import annotations

import pytest

from drishti.errors import ConfigError
from drishti.filtering import FilterConfig, apply_filter
from drishti.records import BBox, Detection


def det(label: str, conf: float, cid: int = 0, size: float = 10) -> Detection:
    return Detection(cid, label, conf, BBox(0, 0, size, size))


def test_global_threshold_is_inclusive() -> None:
    cfg = FilterConfig(min_confidence=0.5)
    kept = apply_filter([det("person", 0.5), det("person", 0.49), det("car", 0.9)], cfg)
    assert [d.confidence for d in kept] == [0.9, 0.5]  # sorted by confidence, desc


def test_per_class_threshold_overrides_global() -> None:
    cfg = FilterConfig(min_confidence=0.5, class_thresholds={"person": 0.2, "car": 0.8})
    kept = apply_filter([det("person", 0.3), det("car", 0.7), det("boat", 0.6)], cfg)
    assert sorted(d.label for d in kept) == ["boat", "person"]
    assert cfg.model_floor == 0.2  # detector must be asked for the lowest threshold


def test_include_classes() -> None:
    cfg = FilterConfig(min_confidence=0.0, include_classes=frozenset({"boat"}))
    assert [d.label for d in apply_filter([det("person", 0.9), det("boat", 0.1)], cfg)] == ["boat"]


def test_min_box_area_drops_slivers() -> None:
    cfg = FilterConfig(min_confidence=0.0, min_box_area=50)
    kept = apply_filter([det("person", 0.9, size=5), det("person", 0.9, size=10)], cfg)
    assert len(kept) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_confidence": 1.2},
        {"min_confidence": -0.1},
        {"class_thresholds": {"person": 2.0}},
        {"min_box_area": -1},
        {"include_classes": frozenset()},
    ],
)
def test_invalid_configs(kwargs: dict[str, object]) -> None:
    with pytest.raises(ConfigError):
        FilterConfig(**kwargs)  # type: ignore[arg-type]


def test_validate_against_reports_unknown_names() -> None:
    cfg = FilterConfig(class_thresholds={"survivor": 0.5}, include_classes=frozenset({"car"}))
    with pytest.raises(ConfigError, match="survivor"):
        cfg.validate_against(["person", "car"])
    FilterConfig(include_classes=frozenset({"car"})).validate_against(["person", "car"])
