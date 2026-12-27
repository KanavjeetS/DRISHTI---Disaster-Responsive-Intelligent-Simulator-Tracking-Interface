"""Small filesystem helpers."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from drishti.errors import AnnotationFormatError


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so readers never observe a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def safe_relative_path(name: str) -> PurePosixPath:
    """Reject portable path traversal and aliasing before any filesystem access."""
    if (
        not isinstance(name, str)
        or not name
        or len(name) > 4096
        or any(char in name for char in ("\\", ":", "\x00", "\r", "\n"))
    ):
        raise AnnotationFormatError("unsafe relative image path")
    if any(ord(char) < 32 or char in '<>"|?*' for char in name):
        raise AnnotationFormatError("unsafe relative image path")
    parts = name.split("/")
    if any(part in ("", ".", "..") or part.rstrip(" .") != part for part in parts):
        raise AnnotationFormatError("unsafe relative image path")
    devices = (
        {"CON", "PRN", "AUX", "NUL"}
        | {f"COM{i}" for i in range(1, 10)}
        | {f"LPT{i}" for i in range(1, 10)}
    )
    if any(part.split(".")[0].upper() in devices for part in parts):
        raise AnnotationFormatError("unsafe relative image path")
    return PurePosixPath(*parts)


def safe_output_path(root: Path, relative: str) -> Path:
    """Check the output root and every relative component for symlink aliases."""
    if root.is_symlink():
        raise AnnotationFormatError("output root is a symlink")
    safe = safe_relative_path(relative)
    canonical = root.resolve()
    target = canonical
    for part in safe.parts:
        target = target / part
        if target.is_symlink():
            raise AnnotationFormatError("output path contains a symlink")
    if not target.resolve().is_relative_to(canonical):
        raise AnnotationFormatError("output path escapes root")
    return target
