"""Krea 2 dataset discovery and resolution parsing, independent of UI metadata."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
from typing import Any

_IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp", ".avif"}


class Krea2ResolutionError(ValueError):
    """Resolution validation with a stable code for the step-estimate UI."""

    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


def parse_krea2_resolution(value: Any) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        parts = value
    else:
        parts = [part.strip() for part in str(value).split(",")]
    if len(parts) != 2:
        raise Krea2ResolutionError(
            "resolution must be width,height / 分辨率必须为 宽,高", "krea2ResolutionFormat"
        )
    try:
        width, height = (int(parts[0]), int(parts[1]))
    except (TypeError, ValueError) as exc:
        raise Krea2ResolutionError(
            "resolution must contain two integers / 分辨率必须为两个整数", "krea2ResolutionIntegers"
        ) from exc
    if width < 16 or height < 16 or width % 16 or height % 16:
        raise Krea2ResolutionError(
            "resolution must be positive multiples of 16 / 分辨率必须为 16 的正整数倍", "krea2ResolutionMultiple16"
        )
    return width, height


def image_files(
    directory: str | Path,
    cache_dir: str | Path | None = None,
    caption_extension: str = ".txt",
) -> list[Path]:
    """Find captioned images, matching musubi's supported image formats."""
    from backend.training.config.storage_paths import resolve_existing_dir, resolve_training_path

    root = resolve_existing_dir(directory)
    if root is None:
        return []
    raw_cache = str(cache_dir or "").strip()
    excluded = resolve_training_path(raw_cache) if raw_cache else None
    if excluded is not None and root.resolve().is_relative_to(excluded):
        return []
    extensions = set(_IMAGE_EXTENSIONS)
    if any(importlib.util.find_spec(name) is not None for name in ("jxlpy", "pillow_jxl")):
        extensions.add(".jxl")
    norm_exts = tuple(dict.fromkeys(
        os.path.normcase(ext) for ext in (extensions | {ext.upper() for ext in extensions})
    ))
    norm_caption_ext = os.path.normcase(caption_extension)
    paths: list[Path] = []
    stack = [root]
    while stack:
        parent = stack.pop()
        parent_resolved = parent.resolve() if excluded is not None else None
        try:
            with os.scandir(parent) as it:
                entries = list(it)
        except OSError:
            continue
        captions: set[str] = set()
        candidates: list[os.DirEntry[str]] = []
        subdirs: list[Path] = []
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    subdir = parent / entry.name
                    if excluded is None or not subdir.resolve().is_relative_to(excluded):
                        subdirs.append(subdir)
                    continue
                if not entry.is_file():
                    continue
            except OSError:
                continue
            norm_name = os.path.normcase(entry.name)
            if norm_name.endswith(norm_caption_ext):
                captions.add(Path(entry.name).stem)
            if norm_name.endswith(norm_exts):
                candidates.append(entry)
        for entry in candidates:
            path = parent / entry.name
            # Match musubi's case-sensitive stems even on Windows.
            if path.stem in captions:
                if (
                    excluded is None
                    or not (entry.is_symlink() or parent_resolved == excluded.parent)
                    or not path.resolve().is_relative_to(excluded)
                ):
                    paths.append(path)
        stack.extend(subdirs)
    return sorted(paths)


def dataset_groups(config: dict[str, Any]) -> list[tuple[Path, Path, list[Path]]]:
    """Give each source directory its own cache namespace for musubi's flat reader."""
    from backend.training.config.storage_paths import normalize_training_path, resolve_existing_dir

    root = resolve_existing_dir(config.get("train_data_dir"))
    if root is None:
        return []
    raw_cache = str(config.get("dataset_cache_dir") or "").strip()
    cache = Path(normalize_training_path(raw_cache)) if raw_cache else Path("")
    groups: dict[Path, list[Path]] = {}
    for image in image_files(root, cache if raw_cache else None, str(config.get("caption_extension") or ".txt")):
        groups.setdefault(image.parent, []).append(image)
    result = []
    for directory, images in sorted(groups.items()):
        relative = directory.relative_to(root).as_posix()
        # Retain the existing flat-dataset cache location. Subdirectories need
        # separate namespaces: musubi names cache files using only image stems.
        target = (
            cache if directory == root
            else cache / "subsets" / hashlib.sha256(relative.encode("utf-8")).hexdigest()
        )
        result.append((directory, target, images))
    return result
