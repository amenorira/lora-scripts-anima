"""Find disk caches in the active dataset and handle the rebuild choice."""

import hashlib
import json
import os
import re
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from backend.async_utils import settled_to_thread
from backend.training.config.storage_paths import resolve_training_path
from backend.training.datasets.sd_dataset_config import _dreambooth_subsets
from backend.training.execution.preparation import training_error
from backend.utils.image_formats import BASE_IMAGE_EXTENSIONS


SD_CACHE_SUFFIXES = {
    "anima-lora": ("_anima.npz", "_anima_te.npz"),
    "sdxl-lora": ("_sdxl.npz", "_te_outputs.npz"),
    "moss-image-lora": ("_moss.npz", "_moss_te.npz"),
    "krea2-lora": ("_krea2.npz", "_krea2_te.npz"),
}
IMAGE_SUFFIXES = BASE_IMAGE_EXTENSIONS + (".avif", ".jxl")
_LEGACY_LATENT_KEY_RE = re.compile(r"latents(_\d+x\d+)?\.npy")


def _is_legacy_latent(path):
    # SDXL also accepts a plain <image stem>.npz. Check the archive's
    # latent keys so unrelated NumPy files with that name stay untouched.
    try:
        with ZipFile(path) as archive:
            keys = set(archive.namelist())
    except BadZipFile:
        return False
    for key in keys:
        if _LEGACY_LATENT_KEY_RE.fullmatch(key):
            suffix = key.removeprefix("latents")
            if {f"original_size{suffix}", f"crop_ltrb{suffix}"} <= keys:
                return True
    return False


def sd_scripts_cache_files(config, profile_id):
    latents, text = set(), set()
    latent_suffix, text_suffix = SD_CACHE_SUFFIXES[profile_id]
    latent_pattern = re.compile(r".+_\d{4,}x\d{4,}" + re.escape(latent_suffix))
    for key in ("train_data_dir", "reg_data_dir"):
        if not config.get(key):
            continue
        root = resolve_training_path(config[key])
        for subset in _dreambooth_subsets(str(root), is_reg=key == "reg_data_dir"):
            directory = Path(subset["image_dir"])
            if directory.resolve() != directory:
                continue
            with os.scandir(directory) as entries:
                files = [Path(entry.path) for entry in entries if entry.is_file(follow_symlinks=False)]
            image_stems = {path.stem for path in files if path.suffix.lower() in IMAGE_SUFFIXES}
            for path in files:
                if path.name.endswith(text_suffix):
                    text.add(path)
                elif latent_pattern.fullmatch(path.name):
                    latents.add(path)
                elif (profile_id == "sdxl-lora" and path.suffix == ".npz"
                      and path.stem in image_stems and _is_legacy_latent(path)):
                    latents.add(path)
    return latents, text


async def prepare_cache_choice(action, scan, *args):
    if action == "keep":
        return set(), None
    latents, text = await settled_to_thread(scan, *args)
    files = latents | text
    if not files:
        return files, None
    # Bind confirmation to the exact paths shown by the first request.
    scope = hashlib.sha256(json.dumps(sorted(map(str, files))).encode("utf-8")).hexdigest()
    if action != scope:
        return set(), training_error(
            "Existing training cache found / 检测到已有训练缓存",
            data={
                "latents": len(latents),
                "text": len(text),
                "directories": sorted({str(path.parent) for path in files}),
                "scope": scope,
            },
            code="trainingCacheFound",
        )
    return files, None


async def clear_cache_files(files):
    def clear():
        errors = []
        for path in sorted(files):
            try:
                if path.is_symlink() or path.parent.resolve() != path.parent:
                    errors.append(f"{path}: cache path changed")
                    continue
                path.unlink(missing_ok=True)
            except OSError as exc:
                errors.append(f"{path}: {exc}")
        return errors

    if files:
        errors = await settled_to_thread(clear)
        if errors:
            return training_error(
                "Could not clear training cache / 无法清理训练缓存",
                code="trainingCacheDeleteFailed",
                details=errors,
            )
    return None


def delete_te_cache(dirs: list[str]) -> tuple[int, list[str]]:
    """Support the legacy text-cache deletion endpoint."""
    norm_suffixes = tuple(os.path.normcase(text) for text in sorted({text for _, text in SD_CACHE_SUFFIXES.values()}))
    deleted = 0
    errors: list[str] = []
    for raw in dirs:
        raw = str(raw or "").strip()
        if not raw:
            continue
        path = resolve_training_path(raw)
        if not path.is_dir():
            errors.append(f"not a directory / 不是目录: {raw}")
            continue
        matches: list[tuple[int, Path]] = []
        for dirpath, dirnames, filenames in os.walk(path):
            parent = Path(dirpath)
            for name in (*dirnames, *filenames):
                norm_name = os.path.normcase(name)
                for index, suffix in enumerate(norm_suffixes):
                    if norm_name.endswith(suffix):
                        matches.append((index, parent / name))
                        break
        matches.sort()
        for _, npz_path in matches:
            try:
                npz_path.unlink()
                deleted += 1
            except OSError as exc:
                errors.append(f"{npz_path.name}: {exc}")
    return deleted, errors
