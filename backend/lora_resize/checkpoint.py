"""Checkpoint loading, resize metadata, safetensors hashing and atomic publication."""
from __future__ import annotations

import hashlib
import math
import pickle
import threading
import uuid
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from backend.utils.file_io import atomic_publish_file

from .common import (
    SUPPORTED_EXTS, ResizeCancelledError, TargetExistsError, UnsafeCheckpointError,
    _import_safetensors, _import_torch, is_safetensors_path, normalize_dynamic_method, to_display_path,
)

if TYPE_CHECKING:
    import torch


def build_default_output_filename(
    source_path: str | Path,
    *,
    new_rank: int = 32,
    dynamic_method: str | None = None,
    dynamic_param: float | None = None,
    save_precision: str | None = None,
) -> str:
    """Build default output filename matching frontend loraResizeMath.buildSuggestedFilename."""
    path = Path(source_path)
    stem = path.stem or "lora"
    ext = path.suffix.lower() if path.suffix.lower() in SUPPORTED_EXTS else ".safetensors"
    norm_method = normalize_dynamic_method(dynamic_method)
    rank = max(1, int(round(new_rank)))
    if norm_method is None:
        suffix = f"_r{rank}"
    else:
        if dynamic_param is not None and math.isfinite(float(dynamic_param)):
            p_str = f"{float(dynamic_param):.6f}".rstrip("0").rstrip(".").replace(".", "p")
        else:
            p_str = "0p95"
        short_method = "fro" if norm_method == "sv_fro" else ("cum" if norm_method == "sv_cumulative" else "ratio")
        suffix = f"_{short_method}{p_str}_max{rank}"
    if save_precision:
        suffix += f"_{str(save_precision).strip()}"
    return f"{stem}{suffix}{ext}"


def _load_torch_state_dict(file_path: Path) -> dict[str, Any]:
    torch = _import_torch()
    try:
        loaded = torch.load(str(file_path), map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        raise UnsafeCheckpointError(
            "Checkpoint cannot be loaded safely with weights_only=True / 权重文件包含不安全的 pickle 对象，已拒绝加载"
        ) from exc
    if isinstance(loaded, dict) and "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
        return loaded["state_dict"]
    if not isinstance(loaded, dict):
        raise ValueError("Unsupported checkpoint structure: expected a state dict / 不支持的权重结构")
    return loaded


def load_state_dict(
    file_path: str | Path,
    dtype: torch.dtype | None = None,
) -> tuple[dict[str, Any], dict[str, str] | None]:
    torch = _import_torch()
    path = Path(file_path)
    if is_safetensors_path(path):
        _, safe_open, _, _ = _import_safetensors()
        with safe_open(str(path), framework="pt", device="cpu") as f:
            metadata = f.metadata()
            sd = {key: f.get_tensor(key) for key in f.keys()}
    else:
        sd = _load_torch_state_dict(path)
        metadata = None

    if dtype is not None:
        for key in list(sd.keys()):
            value = sd[key]
            if isinstance(value, torch.Tensor) and value.dtype.is_floating_point:
                sd[key] = value.to(dtype)
    return sd, metadata


# ---------------------------------------------------------------------------
# Safetensors hashing (exact parity with vendor/sd-scripts/library/model_io.py)
# ---------------------------------------------------------------------------


def _addnet_hash_legacy(buf: BytesIO) -> str:
    m = hashlib.sha256()
    buf.seek(0x100000)
    m.update(buf.read(0x10000))
    return m.hexdigest()[0:8]


def _addnet_hash_safetensors(buf: BytesIO) -> str:
    hash_sha256 = hashlib.sha256()
    blksize = 1024 * 1024
    buf.seek(0)
    header = buf.read(8)
    n = int.from_bytes(header, "little")
    buf.seek(n + 8)
    for chunk in iter(lambda: buf.read(blksize), b""):
        hash_sha256.update(chunk)
    return hash_sha256.hexdigest()


def precalculate_safetensors_hashes(
    tensors: dict[str, torch.Tensor],
    metadata: dict[str, str],
) -> tuple[str, str]:
    """Compute (sshs_model_hash, sshs_legacy_hash) identically to sd-scripts."""
    _, _, save, _ = _import_safetensors()
    ss_meta = {k: str(v) for k, v in metadata.items() if k.startswith("ss_")}
    raw_bytes = save(tensors, ss_meta)
    buf = BytesIO(raw_bytes)
    return _addnet_hash_safetensors(buf), _addnet_hash_legacy(buf)


def _prepare_safetensors_state_dict(
    state_dict: dict[str, Any],
    log_cb: Callable[[str], None] | None = None,
) -> dict[str, torch.Tensor]:
    """Filter non-Tensor entries and ensure contiguous, non-aliased storage for safetensors."""
    torch = _import_torch()
    clean: dict[str, torch.Tensor] = {}
    seen_storages: set[int] = set()
    skipped: list[str] = []

    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            skipped.append(str(key))
            continue
        tensor = value.detach().cpu()
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        try:
            ptr = tensor.untyped_storage().data_ptr()
        except Exception:
            ptr = 0
        if ptr and ptr in seen_storages:
            tensor = tensor.clone()
            try:
                ptr = tensor.untyped_storage().data_ptr()
            except Exception:
                ptr = 0
        if ptr:
            seen_storages.add(ptr)
        clean[str(key)] = tensor

    if skipped and log_cb:
        log_cb(f"Skipped {len(skipped)} non-tensor checkpoint entries when saving safetensors")
    return clean


def resize_metadata(
    metadata: dict[str, str] | None,
    stats: dict[str, Any],
    *,
    old_dim: int | None,
    new_alpha: float | None,
    new_rank: int,
    eff_conv_rank: int,
    norm_dynamic: str | None,
    validated_param: float | None,
) -> dict[str, str]:
    valid_linear_ranks = stats.get("_valid_linear_ranks", [])
    valid_conv_ranks = stats.get("_valid_conv_ranks", [])
    meta = {str(k): str(v) for k, v in (metadata or {}).items()}
    comment = meta.get("ss_training_comment", "")
    if not norm_dynamic:
        non_uniform = len(valid_linear_ranks) > 1 or len(valid_conv_ranks) > 1
        if non_uniform:
            req_conv_desc = "" if new_rank == eff_conv_rank else f", conv: {eff_conv_rank}"
            meta["ss_training_comment"] = (
                f"dimension is resized from {old_dim} to Dynamic "
                f"(target: {new_rank}{req_conv_desc}, actual: {stats['min_new_rank']}-{stats['max_new_rank']}); "
                f"{comment}"
            )
            meta["ss_network_dim"] = "Dynamic"
            meta["ss_network_alpha"] = "Dynamic"
        else:
            if valid_linear_ranks:
                actual_dim = valid_linear_ranks[0]
            elif valid_conv_ranks:
                actual_dim = valid_conv_ranks[0]
            else:
                actual_dim = stats["max_new_rank"]
            conv_desc = (
                f" (conv: {valid_conv_ranks[0]})"
                if valid_linear_ranks and valid_conv_ranks and valid_conv_ranks[0] != actual_dim
                else ""
            )
            meta["ss_training_comment"] = f"dimension is resized from {old_dim} to {actual_dim}{conv_desc}; {comment}"
            meta["ss_network_dim"] = str(actual_dim)
            meta["ss_network_alpha"] = str(new_alpha)
    else:
        meta["ss_training_comment"] = (
            f"Dynamic resize with {norm_dynamic}: {validated_param} from {old_dim}; {comment}"
        )
        meta["ss_network_dim"] = "Dynamic"
        meta["ss_network_alpha"] = "Dynamic"
    return meta


def save_checkpoint(
    state_dict: dict[str, Any],
    dst_path: Path,
    meta: dict[str, str],
    *,
    overwrite: bool,
    cancel_event: threading.Event | None,
    publish_lock: threading.Lock | None,
    on_published: Callable[[Path], None] | None,
    log_cb: Callable[[str], None] | None,
) -> dict[str, str]:
    """Hash prepared weights, write a temporary file and publish it under the task lock."""
    writing_safetensors = is_safetensors_path(dst_path)
    out_metadata = {}
    if writing_safetensors:
        model_hash, legacy_hash = precalculate_safetensors_hashes(state_dict, meta)
        meta["sshs_model_hash"] = model_hash
        meta["sshs_legacy_hash"] = legacy_hash
        out_metadata = {
            "ss_network_dim": meta["ss_network_dim"],
            "ss_network_alpha": meta["ss_network_alpha"],
            "ss_training_comment": meta["ss_training_comment"],
            "sshs_model_hash": model_hash,
            "sshs_legacy_hash": legacy_hash,
        }

    if cancel_event is not None and cancel_event.is_set():
        raise ResizeCancelledError("Resize cancelled / 调整任务已取消")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.parent / f".{dst_path.name}.tmp.{uuid.uuid4().hex[:8]}"
    try:
        if log_cb:
            log_cb(f"Saving resized model to: {dst_path}")
        if writing_safetensors:
            _, _, _, save_file = _import_safetensors()
            save_file(state_dict, str(tmp_path), meta)
        else:
            _import_torch().save(state_dict, str(tmp_path))

        try:
            atomic_publish_file(
                tmp_path,
                dst_path,
                overwrite=bool(overwrite),
                cancel_event=cancel_event,
                attempt_lock=publish_lock,
                on_published=on_published,
            )
        except FileExistsError as exc:
            raise TargetExistsError(
                f"Target file already exists: {to_display_path(dst_path)} / 目标文件已存在"
            ) from exc
        except InterruptedError as exc:
            raise ResizeCancelledError("Resize cancelled / 调整任务已取消") from exc
    finally:
        tmp_path.unlink(missing_ok=True)
    return out_metadata
