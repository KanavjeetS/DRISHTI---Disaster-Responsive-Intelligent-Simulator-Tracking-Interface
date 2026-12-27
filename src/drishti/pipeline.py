"""Batch inference over a folder: discover -> decode -> detect -> filter -> (render)."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from drishti.detector import Detector, UltralyticsDetector
from drishti.discovery import DEFAULT_EXTENSIONS, find_images
from drishti.errors import ImageReadError
from drishti.evaluation import SAFE_CLASSES
from drishti.filtering import FilterConfig, apply_filter
from drishti.fsutil import safe_output_path
from drishti.imaging import draw_detections, load_image_with_digest
from drishti.logging_setup import get_logger
from drishti.records import ImageResult


@dataclass
class RunReport:
    source_root: Path
    class_names: Mapping[int, str]
    filter_config: FilterConfig
    results: list[ImageResult] = field(default_factory=list)
    started_at: str = ""
    source_sha256: dict[str, str] = field(default_factory=dict)
    elapsed_s: float = 0.0

    @property
    def succeeded(self) -> list[ImageResult]:
        return [r for r in self.results if r.ok]

    @property
    def failed(self) -> list[ImageResult]:
        return [r for r in self.results if not r.ok]

    def detections_per_class(self) -> dict[str, int]:
        counts = Counter(d.label for r in self.succeeded for d in r.detections)
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def summary(self) -> dict[str, Any]:
        ok = self.succeeded
        return {
            "source_root": str(self.source_root),
            "started_at": self.started_at,
            "elapsed_s": round(self.elapsed_s, 3),
            "images_total": len(self.results),
            "images_ok": len(ok),
            "images_failed": len(self.failed),
            "images_with_detections": sum(1 for r in ok if r.detections),
            "detections_total": sum(len(r.detections) for r in ok),
            "detections_per_class": self.detections_per_class(),
            "filter": {
                "min_confidence": self.filter_config.min_confidence,
                "class_thresholds": dict(self.filter_config.class_thresholds),
                "include_classes": sorted(self.filter_config.include_classes)
                if self.filter_config.include_classes is not None
                else None,
                "min_box_area": self.filter_config.min_box_area,
            },
            "source_sha256": dict(self.source_sha256),
            "failures": [{"image": r.relpath, "error": r.error} for r in self.failed],
        }


def run_batch(
    source_root: Path,
    detector: Detector,
    filter_config: FilterConfig,
    *,
    recursive: bool = True,
    extensions: Collection[str] = DEFAULT_EXTENSIONS,
    exclude: Collection[Path] = (),
    annotated_dir: Path | None = None,
) -> RunReport:
    """Run ``detector`` over every image under ``source_root``.

    A file that cannot be decoded is recorded as a failed :class:`ImageResult` and the
    batch continues; nothing is silently dropped. Detector exceptions are treated the
    same way so one bad frame cannot abort a long run.
    """
    log = get_logger()
    filter_config.validate_against(detector.class_names.values())
    root = source_root.resolve()
    images = find_images(root, recursive=recursive, extensions=extensions, exclude=exclude)
    report = RunReport(
        source_root=root,
        class_names=dict(detector.class_names),
        filter_config=filter_config,
        started_at=datetime.now(tz=UTC).isoformat(timespec="seconds"),
    )
    log.info("batch_started", extra={"source": str(root), "images": len(images)})
    t_batch = time.perf_counter()

    for index, path in enumerate(images, start=1):
        rel = path.relative_to(root).as_posix()
        t0 = time.perf_counter()
        try:
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ImageReadError("source no longer resolves inside input directory")
            image, source_digest = load_image_with_digest(path, root)
            if (
                isinstance(detector, UltralyticsDetector)
                and filter_config.include_classes
                and filter_config.include_classes <= SAFE_CLASSES
            ):
                raw = detector.detect_supplies(
                    image,
                    min_confidence=filter_config.model_floor,
                    labels=filter_config.include_classes,
                )
            else:
                raw = detector.detect(image, min_confidence=filter_config.model_floor)
            # Annotation integrity: discard degenerate or entirely outside-image
            # boxes; never export them as valid training labels.
            kept = [
                d
                for d in apply_filter(raw, filter_config)
                if d.box.clip(image.width, image.height).area > 0
            ]
            if annotated_dir is not None:
                target = safe_output_path(annotated_dir, rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                draw_detections(image, kept).save(target)
        except ImageReadError as exc:
            result = ImageResult(relpath=rel, error=str(exc), elapsed_ms=_ms_since(t0))
            log.warning("image_unreadable", extra={"image": rel, "error": str(exc)})
        except Exception as exc:  # detector/backend failure on a single image
            result = ImageResult(
                relpath=rel, error=f"{type(exc).__name__}: {exc}", elapsed_ms=_ms_since(t0)
            )
            log.error("image_failed", extra={"image": rel, "error": result.error})
        else:
            report.source_sha256[rel] = source_digest
            result = ImageResult(
                relpath=rel,
                width=image.width,
                height=image.height,
                detections=tuple(kept),
                elapsed_ms=_ms_since(t0),
            )
            log.info(
                "image_processed",
                extra={
                    "image": rel,
                    "n": index,
                    "of": len(images),
                    "raw": len(raw),
                    "kept": len(kept),
                    "ms": round(result.elapsed_ms, 1),
                },
            )
        report.results.append(result)

    report.elapsed_s = time.perf_counter() - t_batch
    summary = report.summary()
    log.info(
        "batch_finished",
        extra={
            k: summary[k]
            for k in ("images_total", "images_ok", "images_failed", "detections_total", "elapsed_s")
        },
    )
    return report


def _ms_since(t0: float) -> float:
    return (time.perf_counter() - t0) * 1000.0
