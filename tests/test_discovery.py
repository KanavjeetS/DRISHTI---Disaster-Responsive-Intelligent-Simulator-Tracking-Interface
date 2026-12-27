from __future__ import annotations

from pathlib import Path

import pytest

from conftest import MakeImage
from drishti.discovery import find_images


def rels(root: Path, paths: list[Path]) -> list[str]:
    return [p.relative_to(root.resolve()).as_posix() for p in paths]


def test_recursive_sorted_case_insensitive(make_image: MakeImage, image_root: Path) -> None:
    make_image("b.JPG")
    make_image("a.png")
    make_image("sub/c.jpeg")
    (image_root / "notes.txt").write_text("not an image")
    assert rels(image_root, find_images(image_root)) == ["a.png", "b.JPG", "sub/c.jpeg"]


def test_non_recursive(make_image: MakeImage, image_root: Path) -> None:
    make_image("a.png")
    make_image("sub/c.jpeg")
    assert rels(image_root, find_images(image_root, recursive=False)) == ["a.png"]


def test_hidden_files_and_dirs_skipped(make_image: MakeImage, image_root: Path) -> None:
    make_image(".hidden.png")
    make_image(".cache/x.png")
    make_image("ok.png")
    assert rels(image_root, find_images(image_root)) == ["ok.png"]


def test_output_dir_inside_input_is_excluded(make_image: MakeImage, image_root: Path) -> None:
    make_image("a.png")
    make_image("out/annotated/a.png")
    found = find_images(image_root, exclude=[image_root / "out"])
    assert rels(image_root, found) == ["a.png"]


def test_custom_extensions_without_dot(make_image: MakeImage, image_root: Path) -> None:
    make_image("a.png")
    make_image("b.bmp")
    assert rels(image_root, find_images(image_root, extensions=["bmp"])) == ["b.bmp"]


def test_missing_or_file_root(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_images(tmp_path / "nope")
    f = tmp_path / "file.png"
    f.write_bytes(b"x")
    with pytest.raises(NotADirectoryError):
        find_images(f)


def test_symlinked_source_file_is_not_read(
    make_image: MakeImage, image_root: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "private.png"
    outside.write_bytes(b"private")
    (image_root / "outside.png").symlink_to(outside)
    make_image("safe.png")
    assert rels(image_root, find_images(image_root)) == ["safe.png"]
