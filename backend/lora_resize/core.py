"""Resize a loaded LoRA model or run the complete file conversion."""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .checkpoint import _prepare_safetensors_state_dict, load_state_dict, resize_metadata, save_checkpoint
from .common import (
    DEFAULT_SVD_LOWRANK_NITER, MAX_SVD_LOWRANK_NITER, SAVE_PRECISIONS, SUPPORTED_EXTS, SVD_METHODS,
    NoResizableLayersError, ResizeCancelledError, TargetExistsError, _import_torch, _torch_dtype_name,
    _validate_device, is_safetensors_path, normalize_dynamic_method, str_to_dtype, to_display_path,
    validate_dynamic_param, validate_ranks,
)
from .layers import _collect_lora_pairs, _extract_sd_descriptors, _match_lora_pairs, layer_weights, source_precision
from .svd import extract_conv, extract_linear

if TYPE_CHECKING:
    import torch


def resize_lora_model(
    lora_sd: dict[str, Any],
    new_rank: int,
    new_conv_rank: int | None,
    save_dtype: torch.dtype,
    device: str | None = None,
    dynamic_method: str | None = None,
    dynamic_param: float | None = None,
    verbose: bool = False,
    svd_lowrank_niter: int | None = None,
    svd_method: str = "qr",
    *,
    progress_cb: Callable[[int, int, str], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[dict[str, Any], int | None, float | None, dict[str, Any]]:
    """Resize a loaded LoRA state dict and return (state_dict, max_old_rank, last_alpha, stats)."""
    torch = _import_torch()
    if svd_method not in SVD_METHODS:
        raise ValueError(f"Unknown svd_method: {svd_method}, must be one of {SVD_METHODS}")
    norm_dynamic = normalize_dynamic_method(dynamic_method)
    validated_param = validate_dynamic_param(norm_dynamic, dynamic_param)
    eff_conv_rank = validate_ranks(new_rank, new_conv_rank)

    if svd_method == "qr":
        eff_niter = DEFAULT_SVD_LOWRANK_NITER
    else:
        eff_niter = DEFAULT_SVD_LOWRANK_NITER if svd_lowrank_niter is None else int(svd_lowrank_niter)
        if eff_niter < 0 or eff_niter > MAX_SVD_LOWRANK_NITER:
            raise ValueError(f"svd_lowrank_niter must be in [0, {MAX_SVD_LOWRANK_NITER}]")

    eff_device = _validate_device(device)
    pairs, _ = _collect_lora_pairs(lora_sd)
    total = len(pairs)
    if total == 0:
        raise NoResizableLayersError("No resizable standard LoRA layers found / 未检测到可调整的标准 LoRA 层")

    o_lora_sd = lora_sd.copy()
    max_old_rank: int | None = None
    first_linear_alpha: float | None = None
    first_valid_alpha: float | None = None
    fallback_alpha: float | None = None
    fro_list: list[float] = []
    new_ranks: list[int] = []
    valid_linear_ranks: set[int] = set()
    valid_conv_ranks: set[int] = set()
    save_dtype_name = _torch_dtype_name(save_dtype)

    if log_cb:
        if norm_dynamic:
            log_cb(
                f"Dynamic resize ({norm_dynamic}={validated_param}, max_rank={new_rank}, "
                f"conv_max_rank={eff_conv_rank}, svd={svd_method}, device={eff_device or 'cpu'})"
            )
        else:
            log_cb(
                f"Fixed resize (new_rank={new_rank}, conv_rank={eff_conv_rank}, "
                f"svd={svd_method}, device={eff_device or 'cpu'})"
            )

    try:
        with torch.no_grad():
            for idx, item in enumerate(pairs):
                if cancel_check and cancel_check():
                    raise ResizeCancelledError("Resize cancelled / 调整任务已取消")

                name = item["name"]
                if progress_cb:
                    progress_cb(idx, total, name)

                down_w, up_w = layer_weights(lora_sd, item, torch.float32)
                max_old_rank = max(max_old_rank or 0, item["old_rank"])

                extractor = extract_conv if item["kind"] == "conv2d" else extract_linear
                target_cap = eff_conv_rank if item["kind"] == "conv2d" else new_rank
                param_dict = extractor(
                    down_w,
                    up_w,
                    target_cap,
                    norm_dynamic,
                    validated_param,
                    eff_device,
                    item["scale"],
                    svd_method,
                    eff_niter,
                    save_dtype=save_dtype,
                )

                actual_rank = int(param_dict["new_rank"])
                new_ranks.append(actual_rank)
                fro_retained = param_dict["fro_retained"]
                if math.isfinite(fro_retained):
                    fro_list.append(float(fro_retained))

                if verbose and log_cb:
                    sum_ret = param_dict["sum_retained"]
                    max_rat = param_dict["max_ratio"]
                    sum_str = f"{sum_ret:.1%}" if math.isfinite(sum_ret) else "N/A"
                    fro_str = f"{fro_retained:.1%}" if math.isfinite(fro_retained) else "N/A"
                    rat_str = f"{max_rat:.1f}" if math.isfinite(max_rat) else "inf"
                    line = f"{name} | sum(S): {sum_str}, fro: {fro_str}, ratio: {rat_str}"
                    if norm_dynamic:
                        line += f", dim: {actual_rank}, alpha: {param_dict['new_alpha']:.4g}"
                    log_cb(line)

                layer_alpha = float(param_dict["new_alpha"])
                if fallback_alpha is None:
                    fallback_alpha = layer_alpha
                if not param_dict.get("zero_fallback"):
                    if first_valid_alpha is None:
                        first_valid_alpha = layer_alpha
                    if item["kind"] == "linear":
                        valid_linear_ranks.add(actual_rank)
                        if first_linear_alpha is None:
                            first_linear_alpha = layer_alpha
                    else:
                        valid_conv_ranks.add(actual_rank)

                down_cast = param_dict["lora_down"].to(save_dtype).contiguous()
                up_cast = param_dict["lora_up"].to(save_dtype).contiguous()
                alpha_cast = torch.tensor(layer_alpha).to(save_dtype)
                if not (
                    bool(torch.isfinite(down_cast).all().item())
                    and bool(torch.isfinite(up_cast).all().item())
                    and bool(torch.isfinite(alpha_cast).all().item())
                ):
                    raise ValueError(
                        f"Non-finite weights detected in layer '{name}' when converting to {save_dtype_name}; "
                        f"use bf16 or float precision instead / 层 '{name}' 转换为 {save_dtype_name} 时出现非有限权重（Inf/NaN），请改用 bf16 或 float 精度保存"
                    )
                o_lora_sd[item["down_key"]] = down_cast
                o_lora_sd[item["up_key"]] = up_cast
                o_lora_sd[item["alpha_key"]] = alpha_cast

            if progress_cb:
                progress_cb(total, total, "")
    finally:
        if eff_device and eff_device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    representative_alpha = (
        first_linear_alpha
        if first_linear_alpha is not None
        else (first_valid_alpha if first_valid_alpha is not None else fallback_alpha)
    )
    avg_fro = (sum(fro_list) / len(fro_list)) if fro_list else None
    min_fro = min(fro_list) if fro_list else None
    stats = {
        "total_layers": total,
        "avg_new_rank": round(sum(new_ranks) / len(new_ranks), 2) if new_ranks else 0.0,
        "min_new_rank": min(new_ranks) if new_ranks else 0,
        "max_new_rank": max(new_ranks) if new_ranks else 0,
        "avg_fro_retained": round(avg_fro, 6) if avg_fro is not None else None,
        "min_fro_retained": round(min_fro, 6) if min_fro is not None else None,
        "_valid_linear_ranks": sorted(valid_linear_ranks),
        "_valid_conv_ranks": sorted(valid_conv_ranks),
    }
    if verbose and log_cb and avg_fro is not None:
        std = math.sqrt(sum((x - avg_fro) ** 2 for x in fro_list) / len(fro_list))
        log_cb(f"Average Frobenius norm retention: {avg_fro:.2%} | std: {std:.3f}")

    return o_lora_sd, max_old_rank, representative_alpha, stats


def resize_lora_file(
    *,
    model_path: str | Path,
    save_to: str | Path,
    new_rank: int = 4,
    new_conv_rank: int | None = None,
    save_precision: str | None = None,
    device: str | None = None,
    verbose: bool = False,
    dynamic_method: str | None = None,
    dynamic_param: float | None = None,
    svd_method: str = "qr",
    svd_lowrank_niter: int | None = None,
    overwrite: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    publish_lock: threading.Lock | None = None,
    on_published: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Load, resize, update metadata/hashes, and atomically write a LoRA file."""
    torch = _import_torch()
    t0 = time.perf_counter()
    src_path = Path(model_path).resolve()
    dst_path = Path(save_to).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if src_path.suffix.lower() not in SUPPORTED_EXTS:
        raise ValueError(f"Unsupported file extension '{src_path.suffix}'. Supported: .safetensors, .pt, .pth, .ckpt")
    if dst_path.suffix.lower() not in SUPPORTED_EXTS:
        raise ValueError("Output file must end with .safetensors, .pt, .pth, or .ckpt")
    if not overwrite and dst_path.exists():
        raise TargetExistsError(f"Target file already exists: {to_display_path(dst_path)} / 目标文件已存在")

    if svd_method not in SVD_METHODS:
        raise ValueError(f"Unknown svd_method: {svd_method}, must be one of {SVD_METHODS}")
    norm_dynamic = normalize_dynamic_method(dynamic_method)
    validated_param = validate_dynamic_param(norm_dynamic, dynamic_param)
    eff_conv_rank = validate_ranks(new_rank, new_conv_rank)
    norm_precision = (str(save_precision).strip() or None) if save_precision is not None else None
    if norm_precision not in SAVE_PRECISIONS:
        raise ValueError(f"Invalid save_precision: {save_precision}, must be one of float, fp16, bf16")
    _validate_device(device)

    def _cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    source_size_bytes = src_path.stat().st_size
    lora_sd, metadata = load_state_dict(src_path, dtype=None)

    preserved_precision = norm_precision is None
    if preserved_precision:
        tensor_shapes, tensor_dtypes, alpha_values = _extract_sd_descriptors(lora_sd)
        pairs, _, _, _ = _match_lora_pairs(tensor_shapes, alpha_values)
        resolved_precision = source_precision(pairs, tensor_dtypes)["resolved_preserve_precision"]
    else:
        resolved_precision = norm_precision
    save_dtype = str_to_dtype(resolved_precision) or torch.float32
    resolved_dtype = _torch_dtype_name(save_dtype)

    if log_cb:
        prec_note = f"{resolved_precision} (preserved)" if preserved_precision else resolved_precision
        log_cb(f"Loading model: {src_path.name} | precision={prec_note}")

    state_dict, old_dim, new_alpha, stats = resize_lora_model(
        lora_sd,
        new_rank,
        eff_conv_rank,
        save_dtype,
        device=device,
        dynamic_method=norm_dynamic,
        dynamic_param=validated_param,
        verbose=verbose,
        svd_lowrank_niter=svd_lowrank_niter,
        svd_method=svd_method,
        progress_cb=progress_cb,
        log_cb=log_cb,
        cancel_check=_cancelled if cancel_event is not None else None,
    )
    # Release source state dict before serialization/hashing to reduce peak memory.
    del lora_sd

    if _cancelled():
        raise ResizeCancelledError("Resize cancelled / 调整任务已取消")

    meta = {}
    if is_safetensors_path(dst_path):
        meta = resize_metadata(
            metadata, stats, old_dim=old_dim, new_alpha=new_alpha, new_rank=new_rank,
            eff_conv_rank=eff_conv_rank, norm_dynamic=norm_dynamic, validated_param=validated_param,
        )
        state_dict = _prepare_safetensors_state_dict(state_dict, log_cb=log_cb)
        if _cancelled():
            raise ResizeCancelledError("Resize cancelled / 调整任务已取消")
    stats.pop("_valid_linear_ranks", None)
    stats.pop("_valid_conv_ranks", None)
    out_metadata = save_checkpoint(
        state_dict, dst_path, meta, overwrite=overwrite, cancel_event=cancel_event,
        publish_lock=publish_lock, on_published=on_published, log_cb=log_cb,
    )

    output_size_bytes = dst_path.stat().st_size
    size_reduction_percent = (
        round((1.0 - output_size_bytes / source_size_bytes) * 100.0, 2) if source_size_bytes > 0 else 0.0
    )
    elapsed_sec = round(time.perf_counter() - t0, 3)
    if log_cb:
        log_cb(
            f"Completed in {elapsed_sec:.2f}s | {source_size_bytes / (1024 * 1024):.2f} MB -> "
            f"{output_size_bytes / (1024 * 1024):.2f} MB ({size_reduction_percent:+.1f}%)"
        )

    return {
        "save_to": to_display_path(dst_path),
        "resolved_save_to": str(dst_path),
        "save_precision": resolved_precision,
        "resolved_dtype": resolved_dtype,
        "output_size_bytes": output_size_bytes,
        "source_size_bytes": source_size_bytes,
        "size_reduction_percent": size_reduction_percent,
        **stats,
        "elapsed_sec": elapsed_sec,
        "metadata": out_metadata,
    }
