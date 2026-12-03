"""Helpers for inference visualization output paths."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_image_paths(dir_path: Path, exts: Optional[Iterable[str]] = None) -> list[Path]:
    """Recursively collect image files under ``dir_path``, sorted by relative path."""
    suffixes = {e.lower() for e in (exts or IMAGE_EXTS)}
    root = Path(dir_path)
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)


def assert_output_outside_input(input_dir: Path, output_dir: Path) -> None:
    """Refuse to write visualizations into the input folder or a subfolder of it."""
    inp = Path(input_dir).resolve()
    out = Path(output_dir).resolve()
    if out == inp or inp in out.parents:
        raise ValueError(
            f"Output directory {out} is the input folder or a subfolder of it; "
            "choose a different --output so source images are not overwritten."
        )


def resolve_image_output_path(
    input_path: Path,
    output: Optional[Path],
    *,
    input_root: Optional[Path] = None,
    default_suffix: str = "_torch_inference",
) -> Path:
    """Resolve the destination path for one visualized image.

    - No ``output``: write ``{stem}{default_suffix}{suffix}`` beside the source.
    - Folder batch (``input_root`` set): write under ``output`` preserving the
      relative path and the original filename (no suffix is added).
    - Single image: ``output`` may be a file path or a directory.
    """
    input_path = Path(input_path)
    if output is None:
        return input_path.with_stem(f"{input_path.stem}{default_suffix}")

    output = Path(output)
    if input_root is not None:
        return output / input_path.relative_to(input_root)

    if output.exists() and output.is_dir():
        return output / input_path.name
    if output.suffix:
        return output
    return output / input_path.name


def resolve_video_output_path(
    input_path: Path,
    output: Optional[Path],
    default_suffix: str = "_torch_inference",
) -> Path:
    """Resolve the destination path for a visualized video."""
    input_path = Path(input_path)
    if output is None:
        return input_path.with_stem(f"{input_path.stem}{default_suffix}")

    output = Path(output)
    if output.exists() and output.is_dir():
        return output / input_path.name
    if output.suffix:
        return output
    return output / input_path.name


def require_output_for_directory(input_path: Path, output: Optional[Path], flag: str = "-o/--output") -> Path:
    if Path(input_path).is_dir() and output is None:
        raise ValueError(
            f"{flag} is required when visualizing a folder of images, "
            "so results are written to a separate directory."
        )
    return Path(output) if output is not None else None  # type: ignore[return-value]
