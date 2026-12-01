"""Read-only training-image geometry, using the installed trainers' bucket selectors."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
import os
from pathlib import Path
import secrets
import sys
import threading
import time

from PIL import Image

from backend.image_preview import _register_jpeg_xl_decoders, build_image_preview_url, open_preview_source
from backend.training.datasets.step_estimator import (
    StepEstimateError, _registered_dataset_subsets, _parse_resolution,
    _positive_int, _sd_bucket_manager, _sd_dataset_helpers,
)

_sessions: OrderedDict[str, tuple[float, dict[str, Path]]] = OrderedDict()
_lock = threading.Lock()
_DECODE_WORKERS = min(8, max(4, os.cpu_count() or 4))


class CropPreviewError(ValueError):
    """Per-image or viewport crop failure with a stable localization code."""

    def __init__(self, code: str, message: str, **params):
        super().__init__(message)
        self.code = code
        self.params = params


def resolve_preview_image(token: str, image_id: str) -> Path | None:
    with _lock:
        entry = _sessions.get(token)
        if entry is None or time.monotonic() - entry[0] > 86400:
            _sessions.pop(token, None)
            return None
        return entry[1].get(image_id)


@lru_cache(maxsize=1)
def _krea_selector_class():
    from backend.training.core_registry import MUSUBI_TUNER_DIR

    source = str(MUSUBI_TUNER_DIR / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    from musubi_tuner.dataset.bucket import BucketSelector
    from musubi_tuner.dataset.architectures import ARCHITECTURE_KREA2
    return partial(BucketSelector, architecture=ARCHITECTURE_KREA2)


@lru_cache(maxsize=16384)
def _header_image_size(source: Path, _mtime_ns: int, _size: int) -> tuple[int, int]:
    # Geometry needs only container dimensions; validate pixels separately so
    # displaying a large dataset does not wait for every image to decode.
    with open_preview_source(source) as image:
        return image.size


@lru_cache(maxsize=16384)
def _decoded_image_size(source: Path, _mtime_ns: int, _size: int) -> tuple[int, int]:
    # Both trainers decode pixels without EXIF rotation or a separate container check.
    with open_preview_source(source) as image:
        image.load()
        return image.size


def _probe_image_source(path: Path) -> tuple[Path, os.stat_result, tuple[int, int]]:
    # Authorize only the discovered image, retaining its logical name for grouping.
    source = path.resolve(strict=True)
    stat = source.stat()
    original = _header_image_size(source, stat.st_mtime_ns, stat.st_size)
    return source, stat, original


def validate_crops(session_id: str) -> dict:
    """Decode the already discovered images after the geometry is displayed."""
    with _lock:
        entry = _sessions.get(session_id)
        if entry is None or time.monotonic() - entry[0] > 86400:
            _sessions.pop(session_id, None)
            raise ValueError("Crop preview session expired")
        paths = list(entry[1].items())

    def validate(record):
        image_id, source = record
        try:
            stat = source.stat()
            _decoded_image_size(source, stat.st_mtime_ns, stat.st_size)
        except (OSError, SyntaxError, Image.DecompressionBombError, ValueError, AssertionError, ZeroDivisionError) as exc:
            return {"id": image_id, "error": str(exc)}
        return None

    if len(paths) < 2:
        errors = [error for record in paths if (error := validate(record)) is not None]
    else:
        with ThreadPoolExecutor(max_workers=min(_DECODE_WORKERS, len(paths))) as executor:
            errors = [error for error in executor.map(validate, paths) if error is not None]
    return {"session_id": session_id, "errors": errors}


def _display_name(path: Path, root: Path, logical_root: Path, is_reg: bool) -> str:
    if is_reg:
        return path.absolute().as_posix()
    for candidate, base in (
        (path, logical_root),
        (path.absolute(), logical_root.absolute()),
        (path, root),
        (path.absolute(), root.absolute()),
    ):
        try:
            return candidate.relative_to(base).as_posix()
        except ValueError:
            continue
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return path.absolute().as_posix()


def crop_geometry(original, bucket, resized):
    """Integer crop offsets match both trainers; normalized values drive the overlay."""
    width, height = original
    rw, rh = resized
    bw, bh = bucket
    if min(width, height, rw, rh, bw, bh) <= 0 or bw > rw or bh > rh:
        raise CropPreviewError("cropPreviewInvalidDimensions", "Invalid crop dimensions / 图片尺寸无法用于当前分桶")
    left, top = (rw - bw) // 2, (rh - bh) // 2
    return {
        "original": [width, height], "bucket": [bw, bh], "resized": [rw, rh],
        "crop": [left / rw, top / rh, bw / rw, bh / rh],
        "crop_percent": 100 * (1 - bw * bh / (rw * rh)),
        "scale": max(rw / width, rh / height),
    }


def inspect_crops(config: dict) -> dict:
    from backend.training.config.storage_paths import normalize_training_path, resolve_training_path

    raw_train = str(config.get("train_data_dir") or "").strip()
    root = resolve_training_path(raw_train) if raw_train else Path("")
    if not raw_train or not root.is_dir():
        raise StepEstimateError(
            "Select a valid training dataset directory / 请选择有效的训练数据集目录",
            code="cropPreviewInvalidDataset",
        )
    logical_root = Path(normalize_training_path(raw_train))
    if not logical_root.is_dir():
        logical_root = root
    krea = config.get("model_train_type") == "krea2-lora"
    enabled = bool(config.get("enable_bucket", krea))
    random_crop = bool(config.get("random_crop", False)) and not krea
    resize_to_bucket = enabled or bool(config.get("cache_latents") or config.get("cache_latents_to_disk"))
    resolution_value = config.get("resolution", "1024,1024")
    if krea:
        from backend.training.datasets.krea2_dataset import dataset_groups, parse_krea2_resolution

        resolution = parse_krea2_resolution(resolution_value)
        repeats = _positive_int(config, "krea_num_repeats", 1)
        records = [(p, repeats, False) for _, _, images in dataset_groups(config) for p in images]
        selector = _krea_selector_class()(resolution, enabled, bool(config.get("bucket_no_upscale", True)))
    else:
        resolution = _parse_resolution(resolution_value)
        _, glob_images, _ = _sd_dataset_helpers()
        records = []
        for subset in _registered_dataset_subsets(config, glob_images):
            counts = subset.get("per_image_repeats")
            for index, path in enumerate(subset["image_paths"]):
                repeats = subset["repeats"] if counts is None else counts[index]
                records.append((Path(path), repeats, subset["is_reg"]))
        if resize_to_bucket:
            selector = _sd_bucket_manager(config, resolution)

    sorted_records = sorted(records, key=lambda record: (record[2], str(record[0])))
    if not sorted_records:
        raise StepEstimateError(
            "No supported training images found / 未找到可用训练图片" +
            ("（Krea 2 需要同名标注文件）" if krea else "（请检查子目录的重复次数前缀）"),
            code="cropPreviewNoImagesKrea2" if krea else "cropPreviewNoImages",
        )

    Image.init()
    if any(path.suffix.lower() == ".jxl" for path, _, _ in sorted_records):
        _register_jpeg_xl_decoders()

    def _build_item(image_id: str, path: Path, repeats: int, is_reg: bool, probe_result):
        name = _display_name(path, root, logical_root, is_reg)
        item = {"id": image_id, "name": name, "sample_count": repeats, "is_reg": is_reg}
        try:
            source, stat, original = probe_result()
            if krea:
                bucket = selector.get_bucket_resolution(original)
                scale = max(bucket[0] / original[0], bucket[1] / original[1])
                resized = tuple(int(side * scale + 0.5) for side in original)
            elif resize_to_bucket:
                bucket, resized, _ = selector.select_bucket(*original)
            else:
                bucket, resized = resolution, original
                if config.get("face_crop_aug_range"):
                    raise CropPreviewError("cropPreviewFaceCropUnavailable", "Face-aware crop preview is unavailable / 暂不支持人脸增强裁剪预览")
                if min(original[0] - bucket[0], original[1] - bucket[1]) < 0:
                    raise CropPreviewError("cropPreviewImageSmaller", "Image is smaller than the training resolution / 图片小于训练尺寸，请启用分桶或调整分辨率")
                if original != bucket and not random_crop:
                    raise CropPreviewError("cropPreviewNeedsBucketOrRandomCrop", "Enable bucketing or random crop for this image / 此图片需要启用分桶或随机裁剪")
            item.update(crop_geometry(original, bucket, resized))
            versions[image_id] = f"{stat.st_mtime_ns}-{stat.st_size}"
            capability[image_id] = source
        except (OSError, SyntaxError, Image.DecompressionBombError, ValueError, AssertionError, ZeroDivisionError) as exc:
            item["error"] = str(exc)
            if isinstance(exc, CropPreviewError):
                item["error_code"] = exc.code
                if exc.params:
                    item["error_params"] = exc.params
        return item

    items, capability, versions = [], {}, {}
    if len(sorted_records) == 1:
        path, repeats, is_reg = sorted_records[0]
        items.append(_build_item("0", path, repeats, is_reg, lambda: _probe_image_source(path)))
    else:
        workers = min(_DECODE_WORKERS, len(sorted_records))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_probe_image_source, path) for path, _, _ in sorted_records]
            for index, ((path, repeats, is_reg), future) in enumerate(zip(sorted_records, futures)):
                items.append(_build_item(str(index), path, repeats, is_reg, future.result))
    with _lock:
        now = time.monotonic()
        # Reopening the same authorized file set keeps browser cache URLs stable.
        # Changed files still get a new version query from mtime and size.
        token = next((key for key, (created, paths) in _sessions.items()
                      if now - created <= 86400 and paths == capability), None)
        if token is None:
            token = secrets.token_urlsafe(24)
        _sessions[token] = (now, capability)
        _sessions.move_to_end(token)
        while len(_sessions) > 8:
            _sessions.popitem(last=False)
    for item in items:
        if item['id'] not in capability:
            continue
        for variant in ("thumb", "preview"):
            item[variant] = build_image_preview_url(
                scope="crop", variant=variant, session_id=token, path=item['id'], version=versions[item['id']],
            )
    return {"items": items, "random_crop": random_crop, "session_id": token}
