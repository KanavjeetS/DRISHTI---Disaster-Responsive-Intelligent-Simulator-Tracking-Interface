"""Persisted human review decisions and export of the reviewed subset.

Decisions live in ``<out_dir>/review.json`` as ``{image_relpath: {status, note, updated_at}}``.
This module has no web dependencies so ``drishti export-reviewed`` works without the
``review`` extra.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Collection, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, get_args

from drishti.errors import AnnotationFormatError, DrishtiError
from drishti.export import COCO_FILE, read_coco, write_coco, write_yolo
from drishti.fsutil import atomic_write_json

REVIEW_FILE = "review.json"
Status = Literal["pending", "accepted", "rejected"]
STATUSES: frozenset[str] = frozenset(get_args(Status))
MAX_NOTE_LEN = 500

_lock = threading.Lock()


def load_reviews(out_dir: Path) -> dict[str, dict[str, Any]]:
    path = out_dir / REVIEW_FILE
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AnnotationFormatError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise AnnotationFormatError(f"{path} must contain a JSON object")
    return {str(k): v for k, v in data.items() if isinstance(v, dict)}


def record_review(out_dir: Path, relpath: str, status: str, note: str = "") -> dict[str, Any]:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {sorted(STATUSES)}")
    if len(note) > MAX_NOTE_LEN:
        raise ValueError(f"note is longer than {MAX_NOTE_LEN} characters")
    entry = {
        "status": status,
        "note": note,
        "updated_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
    }
    with _lock:  # the review server may handle requests on several threads
        reviews = load_reviews(out_dir)
        reviews[relpath] = entry
        atomic_write_json(out_dir / REVIEW_FILE, dict(sorted(reviews.items())))
    return entry


def review_counts(
    relpaths: Collection[str], reviews: Mapping[str, Mapping[str, Any]]
) -> dict[str, int]:
    counts = dict.fromkeys(sorted(STATUSES), 0)
    for rel in relpaths:
        status = str(reviews.get(rel, {}).get("status", "pending"))
        counts[status if status in counts else "pending"] += 1
    return counts


def export_reviewed(
    out_dir: Path, dest: Path, *, statuses: Collection[str] = ("accepted",)
) -> dict[str, int]:
    """Copy annotations of images whose review status is in ``statuses`` to ``dest``."""
    bad = set(statuses) - STATUSES
    if bad:
        raise DrishtiError(f"unknown status(es): {sorted(bad)}")
    coco_path = out_dir / COCO_FILE
    if not coco_path.is_file():
        raise DrishtiError(f"{coco_path} not found; run 'drishti annotate' with the coco format")
    names, results = read_coco(coco_path)
    reviews = load_reviews(out_dir)
    chosen = [
        r for r in results if str(reviews.get(r.relpath, {}).get("status", "pending")) in statuses
    ]
    write_coco(chosen, names, dest / COCO_FILE)
    write_yolo(chosen, names, dest)
    return {"images": len(chosen), "detections": sum(len(r.detections) for r in chosen)}
