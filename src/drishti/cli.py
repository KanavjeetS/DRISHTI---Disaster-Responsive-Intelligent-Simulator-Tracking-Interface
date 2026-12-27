"""Command-line interface.

Exit codes: 0 success, 1 finished but some images failed, 2 usage/config/model error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from drishti import __version__
from drishti.config import (
    ModelSettings,
    Settings,
    load_settings,
    parse_class_threshold,
    with_overrides,
)
from drishti.detector import Detector, UltralyticsDetector
from drishti.errors import DrishtiError
from drishti.evaluation import evaluate_coco
from drishti.export import COCO_FILE, write_coco, write_summary, write_yolo
from drishti.filtering import FilterConfig
from drishti.logging_setup import configure_logging, get_logger
from drishti.pipeline import run_batch
from drishti.review_store import export_reviewed

DetectorFactory = Callable[[ModelSettings], Detector]

EXIT_OK, EXIT_PARTIAL, EXIT_USAGE = 0, 1, 2


def default_detector_factory(model: ModelSettings) -> Detector:
    return UltralyticsDetector(model.weights, imgsz=model.imgsz, device=model.device, iou=model.iou)


def _csv(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drishti",
        description="Batch YOLO auto-labelling and review helper for disaster-response imagery.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--log-format", choices=("text", "json"), default="text")
    parser.add_argument(
        "--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR")
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ann = sub.add_parser("annotate", help="run the detector over a folder and export labels")
    ann.add_argument("source", type=Path, help="folder of images")
    ann.add_argument("-o", "--out", type=Path, required=True, help="output folder")
    ann.add_argument("-c", "--config", type=Path, help="TOML settings file")
    ann.add_argument("--weights", help="YOLO weights name or path (default yolo11n.pt)")
    ann.add_argument("--imgsz", type=int, help="inference size, multiple of 32")
    ann.add_argument("--device", help="e.g. cpu, 0, mps (default: ultralytics picks)")
    ann.add_argument("--conf", type=float, help="global minimum confidence (default 0.25)")
    ann.add_argument(
        "--class-threshold",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="per-class minimum confidence; repeatable",
    )
    ann.add_argument("--classes", type=_csv, help="comma-separated class names to keep")
    ann.add_argument("--format", dest="formats", action="append", choices=("yolo", "coco"))
    ann.add_argument("--no-annotated", action="store_true", help="skip writing preview images")
    ann.add_argument("--yolo-conf-column", action="store_true", help="add score as 6th YOLO column")
    rec = ann.add_mutually_exclusive_group()
    rec.add_argument("--recursive", dest="recursive", action="store_true", default=None)
    rec.add_argument("--no-recursive", dest="recursive", action="store_false")

    cls = sub.add_parser("classes", help="print the class names a weights file can detect")
    cls.add_argument("--weights", default=ModelSettings().weights)

    rev = sub.add_parser("review", help="open the local review page for an output folder")
    rev.add_argument("out", type=Path)
    rev.add_argument("--host", default="127.0.0.1")
    rev.add_argument("--port", type=int, default=8765)

    exp = sub.add_parser("export-reviewed", help="export only reviewed images' labels")
    exp.add_argument("out", type=Path, help="output folder of a previous 'annotate' run")
    exp.add_argument("-d", "--dest", type=Path, required=True)
    exp.add_argument(
        "--status",
        action="append",
        choices=("accepted", "rejected", "pending"),
        help="statuses to include (default: accepted); repeatable",
    )
    ev = sub.add_parser(
        "evaluate", help="evaluate manifest-selected civilian supply labels offline"
    )
    ev.add_argument("--truth", type=Path, required=True)
    ev.add_argument("--predictions", type=Path, required=True)
    ev.add_argument("--manifest", type=Path, required=True)
    ev.add_argument("--iou", type=float, default=0.5)
    ev.add_argument("--confidence", type=float, default=0.0)
    return parser


def resolve_settings(args: argparse.Namespace) -> Settings:
    settings = load_settings(args.config)
    model = with_overrides(
        settings.model, weights=args.weights, imgsz=args.imgsz, device=args.device
    )
    flt = settings.filter
    thresholds = dict(flt.class_thresholds)
    thresholds.update(parse_class_threshold(t) for t in args.class_threshold)
    flt = FilterConfig(
        min_confidence=flt.min_confidence if args.conf is None else args.conf,
        class_thresholds=thresholds,
        include_classes=frozenset(args.classes) if args.classes else flt.include_classes,
        min_box_area=flt.min_box_area,
    )
    return replace(
        with_overrides(
            settings,
            recursive=args.recursive,
            formats=frozenset(args.formats) if args.formats else None,
        ),
        model=model,
        filter=flt,
        save_annotated=settings.save_annotated and not args.no_annotated,
        yolo_confidence_column=settings.yolo_confidence_column or args.yolo_conf_column,
    )


def cmd_annotate(args: argparse.Namespace, factory: DetectorFactory) -> int:
    log = get_logger()
    settings = resolve_settings(args)
    source: Path = args.source
    out: Path = args.out.absolute()
    if not source.is_dir():
        raise DrishtiError(f"input folder not found: {source}")
    if out.exists() or out.is_symlink():
        raise DrishtiError("output destination already exists; use a fresh run directory")
    detector = factory(settings.model)
    try:
        out.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise DrishtiError(f"cannot create fresh output directory: {exc}") from exc
    report = run_batch(
        source,
        detector,
        settings.filter,
        recursive=settings.recursive,
        extensions=settings.extensions,
        exclude=[out],
        annotated_dir=out / "annotated" if settings.save_annotated else None,
    )
    if "yolo" in settings.formats:
        write_yolo(
            report.results,
            report.class_names,
            out,
            include_confidence=settings.yolo_confidence_column,
        )
    if "coco" in settings.formats:
        write_coco(report.results, report.class_names, out / COCO_FILE)
    summary = report.summary()
    summary["model"] = {"weights": settings.model.weights, "imgsz": settings.model.imgsz}
    summary["formats"] = sorted(settings.formats)
    summary["run_integrity_version"] = 1
    if "coco" in settings.formats:
        summary["annotation_sha256"] = hashlib.sha256((out / COCO_FILE).read_bytes()).hexdigest()
    write_summary(summary, out)
    log.info("outputs_written", extra={"out": str(out)})
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "images_total",
                    "images_ok",
                    "images_failed",
                    "detections_total",
                    "detections_per_class",
                )
            },
            indent=2,
        )
    )
    return EXIT_PARTIAL if report.failed else EXIT_OK


def cmd_classes(args: argparse.Namespace, factory: DetectorFactory) -> int:
    detector = factory(ModelSettings(weights=args.weights))
    for cid, name in sorted(detector.class_names.items()):
        print(f"{cid}\t{name}")
    return EXIT_OK


def cmd_review(args: argparse.Namespace) -> int:  # pragma: no cover - starts a server
    try:
        from drishti.review import serve
    except ImportError as exc:
        raise DrishtiError("the review page needs: pip install 'drishti[review]'") from exc
    serve(args.out, host=args.host, port=args.port)
    return EXIT_OK


def cmd_export_reviewed(args: argparse.Namespace) -> int:
    counts = export_reviewed(args.out, args.dest, statuses=args.status or ["accepted"])
    print(json.dumps(counts))
    return EXIT_OK


def main(
    argv: Sequence[str] | None = None, *, detector_factory: DetectorFactory | None = None
) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_format, args.log_level)
    factory = detector_factory or default_detector_factory
    try:
        if args.command == "annotate":
            return cmd_annotate(args, factory)
        if args.command == "classes":
            return cmd_classes(args, factory)
        if args.command == "review":
            return cmd_review(args)
        if args.command == "evaluate":
            result = evaluate_coco(
                args.truth,
                args.predictions,
                args.manifest,
                iou_threshold=args.iou,
                confidence_threshold=args.confidence,
            )
            print(json.dumps(result, indent=2, allow_nan=False))
            return EXIT_OK if result["coverage"]["complete"] else EXIT_PARTIAL
        return cmd_export_reviewed(args)
    except (DrishtiError, OSError) as exc:
        if args.log_format == "json":  # keep stderr machine-readable
            get_logger().error("aborted", extra={"error": str(exc)})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
