"""Confidence / class filtering applied to raw detector output.

The detector is asked for everything above :pyattr:`FilterConfig.model_floor` (the
lowest threshold anywhere in the config); this module then applies the exact
per-class rules, so filtering behaves identically for the real and the fake detector.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from drishti.errors import ConfigError
from drishti.records import Detection


def _check_unit(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ConfigError(f"{name} must be between 0 and 1, got {value}")


@dataclass(frozen=True)
class FilterConfig:
    min_confidence: float = 0.25
    class_thresholds: Mapping[str, float] = field(default_factory=dict)
    include_classes: frozenset[str] | None = None  # None means "every class"
    min_box_area: float = 0.0  # in pixels^2; drops degenerate slivers

    def __post_init__(self) -> None:
        _check_unit("min_confidence", self.min_confidence)
        for name, value in self.class_thresholds.items():
            _check_unit(f"threshold for class {name!r}", value)
        if self.min_box_area < 0:
            raise ConfigError(f"min_box_area must be >= 0, got {self.min_box_area}")
        if self.include_classes is not None and not self.include_classes:
            raise ConfigError("include_classes must name at least one class (or be omitted)")

    @property
    def model_floor(self) -> float:
        """Lowest threshold the detector must report so no rule loses candidates."""
        return min([self.min_confidence, *self.class_thresholds.values()])

    def threshold_for(self, label: str) -> float:
        return self.class_thresholds.get(label, self.min_confidence)

    def keep(self, detection: Detection) -> bool:
        if self.include_classes is not None and detection.label not in self.include_classes:
            return False
        if detection.box.area < self.min_box_area:
            return False
        return detection.confidence >= self.threshold_for(detection.label)

    def validate_against(self, known_labels: Iterable[str]) -> None:
        """Fail fast when the config names classes the model cannot produce."""
        known = set(known_labels)
        named = set(self.class_thresholds) | set(self.include_classes or ())
        unknown = sorted(named - known)
        if unknown:
            preview = ", ".join(sorted(known)[:12])
            raise ConfigError(
                f"unknown class name(s) {unknown}; the model knows: {preview}"
                + (", ..." if len(known) > 12 else "")
            )


def apply_filter(detections: Iterable[Detection], config: FilterConfig) -> list[Detection]:
    """Return the detections that pass ``config``, sorted by descending confidence."""
    kept = [d for d in detections if config.keep(d)]
    kept.sort(key=lambda d: d.confidence, reverse=True)
    return kept
