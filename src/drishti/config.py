"""Run settings: defaults < TOML config file < command-line flags."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from drishti.discovery import DEFAULT_EXTENSIONS
from drishti.errors import ConfigError
from drishti.filtering import FilterConfig

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    D = TypeVar("D", bound=DataclassInstance)

VALID_FORMATS = frozenset({"yolo", "coco"})


@dataclass(frozen=True)
class ModelSettings:
    weights: str = "yolo11n.pt"
    imgsz: int = 640
    device: str | None = None
    iou: float = 0.7


@dataclass(frozen=True)
class Settings:
    model: ModelSettings = field(default_factory=ModelSettings)
    filter: FilterConfig = field(default_factory=FilterConfig)
    recursive: bool = True
    extensions: frozenset[str] = DEFAULT_EXTENSIONS
    formats: frozenset[str] = frozenset({"yolo", "coco"})
    save_annotated: bool = True
    yolo_confidence_column: bool = False

    def __post_init__(self) -> None:
        unknown = self.formats - VALID_FORMATS
        if unknown or not self.formats:
            raise ConfigError(
                f"formats must be a non-empty subset of {sorted(VALID_FORMATS)}, got "
                f"{sorted(self.formats)}"
            )
        if self.model.imgsz <= 0 or self.model.imgsz % 32:
            raise ConfigError(f"imgsz must be a positive multiple of 32, got {self.model.imgsz}")
        if not 0.0 <= self.model.iou <= 1.0:
            raise ConfigError(f"iou must be between 0 and 1, got {self.model.iou}")


_ALLOWED: dict[str, set[str]] = {
    "model": {"weights", "imgsz", "device", "iou"},
    "filter": {"min_confidence", "class_thresholds", "include_classes", "min_box_area"},
    "input": {"recursive", "extensions"},
    "output": {"formats", "save_annotated", "yolo_confidence_column"},
}


def _section(doc: dict[str, Any], name: str) -> dict[str, Any]:
    value = doc.get(name, {})
    if not isinstance(value, dict):
        raise ConfigError(f"[{name}] must be a table")
    extra = set(value) - _ALLOWED[name]
    if extra:
        raise ConfigError(f"unknown key(s) in [{name}]: {sorted(extra)}")
    return value


def _typed(value: Any, kind: type | tuple[type, ...], key: str) -> Any:
    if isinstance(value, bool) and kind is not bool:
        raise ConfigError(f"{key} has the wrong type (bool)")
    if not isinstance(value, kind):
        raise ConfigError(f"{key} has the wrong type ({type(value).__name__})")
    return value


def _str_list(value: Any, key: str) -> list[str]:
    items = _typed(value, list, key)
    if not all(isinstance(v, str) and v for v in items):
        raise ConfigError(f"{key} must be a list of non-empty strings")
    return list(items)


def load_settings(path: Path | None) -> Settings:
    """Load a TOML settings file (see ``examples/drishti.toml``); ``None`` gives defaults."""
    if path is None:
        return Settings()
    try:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"invalid TOML in {path}: {exc}") from exc

    unknown_sections = set(doc) - set(_ALLOWED)
    if unknown_sections:
        raise ConfigError(f"unknown section(s): {sorted(unknown_sections)}")

    m, f, i, o = (_section(doc, s) for s in ("model", "filter", "input", "output"))
    base = Settings()

    model = ModelSettings(
        weights=_typed(m.get("weights", base.model.weights), str, "model.weights"),
        imgsz=_typed(m.get("imgsz", base.model.imgsz), int, "model.imgsz"),
        device=_typed(m["device"], str, "model.device") if "device" in m else None,
        iou=float(_typed(m.get("iou", base.model.iou), (int, float), "model.iou")),
    )
    thresholds_raw = _typed(f.get("class_thresholds", {}), dict, "filter.class_thresholds")
    thresholds = {
        str(k): float(_typed(v, (int, float), f"filter.class_thresholds.{k}"))
        for k, v in thresholds_raw.items()
    }
    include = (
        frozenset(_str_list(f["include_classes"], "filter.include_classes"))
        if "include_classes" in f
        else None
    )
    flt = FilterConfig(
        min_confidence=float(
            _typed(
                f.get("min_confidence", base.filter.min_confidence),
                (int, float),
                "filter.min_confidence",
            )
        ),
        class_thresholds=thresholds,
        include_classes=include,
        min_box_area=float(_typed(f.get("min_box_area", 0.0), (int, float), "filter.min_box_area")),
    )
    return Settings(
        model=model,
        filter=flt,
        recursive=_typed(i.get("recursive", base.recursive), bool, "input.recursive"),
        extensions=frozenset(_str_list(i["extensions"], "input.extensions"))
        if "extensions" in i
        else base.extensions,
        formats=frozenset(_str_list(o["formats"], "output.formats"))
        if "formats" in o
        else base.formats,
        save_annotated=_typed(
            o.get("save_annotated", base.save_annotated), bool, "output.save_annotated"
        ),
        yolo_confidence_column=_typed(
            o.get("yolo_confidence_column", False), bool, "output.yolo_confidence_column"
        ),
    )


def parse_class_threshold(text: str) -> tuple[str, float]:
    """Parse ``NAME=VALUE`` from the command line."""
    name, sep, value = text.rpartition("=")
    if not sep or not name.strip():
        raise ConfigError(f"expected NAME=VALUE, got {text!r}")
    try:
        return name.strip(), float(value)
    except ValueError as exc:
        raise ConfigError(f"threshold for {name!r} is not a number: {value!r}") from exc


def with_overrides(settings: D, **changes: Any) -> D:
    """``dataclasses.replace`` that ignores ``None`` values (flags the user did not pass)."""
    present = {k: v for k, v in changes.items() if v is not None}
    return replace(settings, **present) if present else settings
