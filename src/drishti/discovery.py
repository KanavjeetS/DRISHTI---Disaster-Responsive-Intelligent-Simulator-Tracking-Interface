"""Finding images to process."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

DEFAULT_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)


def find_images(
    root: Path,
    *,
    recursive: bool = True,
    extensions: Collection[str] = DEFAULT_EXTENSIONS,
    exclude: Collection[Path] = (),
) -> list[Path]:
    """List image files under ``root`` in a stable, sorted order.

    * Extension matching is case-insensitive (``.JPG`` counts).
    * Hidden files and anything inside hidden directories are skipped.
    * Anything at or below a path in ``exclude`` is skipped, so an output directory
      placed inside the input folder is never re-ingested on a second run.
    * Symlinked files and directories are excluded (privacy and cycle safety).
    """
    if not root.exists():
        raise FileNotFoundError(f"input folder does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"input path is not a folder: {root}")

    root = root.resolve()
    wanted = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    excluded = [p.resolve() for p in exclude]
    candidates = root.rglob("*") if recursive else root.iterdir()

    found: list[Path] = []
    for path in candidates:
        rel_parts = path.relative_to(root).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if path.is_symlink() or path.suffix.lower() not in wanted or not path.is_file():
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(root) or any(
            resolved == ex or ex in resolved.parents for ex in excluded
        ):
            continue
        found.append(path)
    found.sort(key=lambda p: p.relative_to(root).as_posix())
    return found
