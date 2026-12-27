"""Persisted human review decisions and export of the reviewed subset.

Decisions live in ``<out_dir>/review.json`` as ``{image_relpath: {status, note, updated_at}}``.
This module has no web dependencies so ``drishti export-reviewed`` works without the
``review`` extra.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, get_args

from drishti.errors import AnnotationFormatError, DrishtiError
from drishti.export import COCO_FILE, SUMMARY_FILE, read_coco, write_coco, write_yolo
from drishti.fsutil import atomic_write_json
from drishti.imaging import read_image_bytes

REVIEW_FILE = "review.json"
Status = Literal["pending", "accepted", "rejected"]
STATUSES: frozenset[str] = frozenset(get_args(Status))
MAX_NOTE_LEN = 500


def annotation_snapshot(out_dir: Path) -> str:
    path = out_dir / COCO_FILE
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
        raise AnnotationFormatError(f"{path} is not a regular annotation file")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _member_paths(out_dir: Path, snapshot: str) -> set[str]:
    _, results = read_coco(out_dir / COCO_FILE)
    if annotation_snapshot(out_dir) != snapshot:
        raise AnnotationFormatError("annotations changed during review; reopen the run")
    paths: set[str] = set()
    for result in results:
        rel = result.relpath
        parts = PurePosixPath(rel).parts
        if (
            not parts
            or PurePosixPath(rel).is_absolute()
            or ".." in parts
            or "\\" in rel
            or ":" in rel
            or rel in paths
        ):
            raise AnnotationFormatError("invalid or duplicate annotated image path")
        paths.add(rel)
    return paths


def run_sources(out_dir: Path, snapshot: str) -> tuple[Path, dict[str, str], str]:
    """Read the completed run's declared input hashes and annotation binding."""
    path = out_dir / SUMMARY_FILE
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024 * 1024:
        raise AnnotationFormatError("missing completed run integrity summary")
    try:
        raw = path.read_bytes()
        doc = json.loads(raw, object_pairs_hook=_no_duplicates)
        if (
            not isinstance(doc, dict)
            or doc.get("run_integrity_version") != 1
            or doc.get("annotation_sha256") != snapshot
            or not isinstance(doc.get("source_root"), str)
            or not isinstance(doc.get("source_sha256"), dict)
        ):
            raise AnnotationFormatError(
                "run summary invalid or stale; create a fresh annotation run"
            )
        hashes = doc["source_sha256"]
        if set(hashes) != _member_paths(out_dir, snapshot) or any(
            not isinstance(val, str) or not re.fullmatch(r"[0-9a-f]{64}", val)
            for val in hashes.values()
        ):
            raise AnnotationFormatError("invalid source image hash manifest")
        root = Path(doc["source_root"]).resolve()
        if not root.is_dir():
            raise AnnotationFormatError("recorded source directory unavailable")
        return root, dict(hashes), hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, RecursionError) as exc:
        raise AnnotationFormatError("invalid completed run integrity summary") from exc


def verified_source_bytes(
    out_dir: Path, relpath: str, snapshot: str, expected_summary: str | None = None
) -> tuple[bytes, str]:
    root, hashes, summary_digest = run_sources(out_dir, snapshot)
    if expected_summary is not None and expected_summary != summary_digest:
        raise AnnotationFormatError("run summary changed; reopen the run")
    if relpath not in hashes:
        raise AnnotationFormatError("image is not part of this run")
    content = read_image_bytes(root / relpath, root)
    if hashlib.sha256(content).hexdigest() != hashes[relpath]:
        raise AnnotationFormatError("source image bytes changed; re-annotate in a new run")
    return content, hashes[relpath]


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AnnotationFormatError("duplicate review JSON key")
        result[key] = value
    return result


def load_reviews(out_dir: Path) -> dict[str, dict[str, Any]]:
    path = out_dir / REVIEW_FILE
    if path.is_symlink():
        raise AnnotationFormatError("review file must not be a symlink")
    if not path.exists():
        return {}
    if path.stat().st_size > 64 * 1024 * 1024:
        raise AnnotationFormatError("review file exceeds byte limit")
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AnnotationFormatError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise AnnotationFormatError(f"{path} must contain a JSON object")
    snapshot = annotation_snapshot(out_dir)
    members = _member_paths(out_dir, snapshot)
    _, source_hashes, _ = run_sources(out_dir, snapshot)
    reviews: dict[str, dict[str, Any]] = {}
    for key, value in data.items():
        if key not in members or not isinstance(value, dict):
            raise AnnotationFormatError("review entry does not match an annotated image")
        if set(value) != {"status", "note", "updated_at", "annotation_sha256", "source_sha256"}:
            raise AnnotationFormatError(
                "unbound or malformed review entry; review again in a new run"
            )
        if (
            not isinstance(value["status"], str)
            or value["status"] not in STATUSES
            or not isinstance(value["note"], str)
            or len(value["note"]) > MAX_NOTE_LEN
            or not isinstance(value["updated_at"], str)
        ):
            raise AnnotationFormatError("invalid review entry")
        try:
            when = datetime.fromisoformat(value["updated_at"])
        except ValueError as exc:
            raise AnnotationFormatError("invalid review timestamp") from exc
        if (
            when.tzinfo is None
            or value["annotation_sha256"] != snapshot
            or value["source_sha256"] != source_hashes[key]
        ):
            raise AnnotationFormatError("review is stale or unbound; review again in a new run")
        reviews[key] = value
    return reviews


@contextmanager
def _exclusive_review(out_dir: Path) -> Iterator[None]:
    """Process-independent lock; crash leftovers intentionally fail closed."""
    lock = out_dir / ".review.lock"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise DrishtiError("review is locked; retry after the writer finishes") from exc
    try:
        yield
    finally:
        lock.rmdir()


def record_review(
    out_dir: Path,
    relpath: str,
    status: str,
    note: str = "",
    *,
    expected_snapshot: str | None = None,
    expected_summary: str | None = None,
) -> dict[str, Any]:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {sorted(STATUSES)}")
    if len(note) > MAX_NOTE_LEN:
        raise ValueError(f"note is longer than {MAX_NOTE_LEN} characters")
    with _exclusive_review(out_dir):
        snapshot = annotation_snapshot(out_dir)
        if expected_snapshot is not None and expected_snapshot != snapshot:
            raise AnnotationFormatError("annotations changed; reopen the review page")
        if relpath not in _member_paths(out_dir, snapshot):
            raise AnnotationFormatError("image is not part of this run")
        _, image_sha = verified_source_bytes(out_dir, relpath, snapshot, expected_summary)
        reviews = load_reviews(out_dir)
        entry = {
            "status": status,
            "note": note,
            "updated_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
            "annotation_sha256": snapshot,
            "source_sha256": image_sha,
        }
        reviews[relpath] = entry
        if annotation_snapshot(out_dir) != snapshot:
            raise AnnotationFormatError("annotations changed during review; reopen the run")
        atomic_write_json(out_dir / REVIEW_FILE, dict(sorted(reviews.items())))
    return entry


def review_counts(
    relpaths: Collection[str], reviews: Mapping[str, Mapping[str, Any]]
) -> dict[str, int]:
    counts = dict.fromkeys(sorted(STATUSES), 0)
    for rel in relpaths:
        status = str(reviews.get(rel, {}).get("status", "pending"))
        if status not in counts:
            raise AnnotationFormatError("invalid review status")
        counts[status] += 1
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
    snapshot = annotation_snapshot(out_dir)
    names, results = read_coco(coco_path)
    reviews = load_reviews(out_dir)
    if annotation_snapshot(out_dir) != snapshot:
        raise AnnotationFormatError("annotations changed during export")
    chosen = [
        r for r in results if str(reviews.get(r.relpath, {}).get("status", "pending")) in statuses
    ]
    _member_paths(out_dir, snapshot)
    for item in chosen:
        verified_source_bytes(out_dir, item.relpath, snapshot)
    try:
        dest.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise DrishtiError("review export destination already exists; choose a new folder") from exc
    marker = dest / ".export-incomplete"
    marker.touch(exist_ok=False)
    write_coco(chosen, names, dest / COCO_FILE)
    write_yolo(chosen, names, dest)
    marker.unlink()
    return {"images": len(chosen), "detections": sum(len(r.detections) for r in chosen)}
