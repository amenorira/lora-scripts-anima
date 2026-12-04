"""Header inspection and singular value analysis for client-side simulation."""
from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Callable

from .checkpoint import _load_torch_state_dict, load_state_dict
from .common import (
    DEFAULT_SVD_LOWRANK_NITER, MAX_SVD_LOWRANK_NITER, SUPPORTED_EXTS, SVD_METHODS,
    NoResizableLayersError, ResizeCancelledError, _import_safetensors, _import_torch,
    _validate_device, to_display_path,
)
from .layers import (
    _extract_sd_descriptors, _match_lora_pairs, classify_module_group, classify_unsupported_key,
    layer_weights, source_precision,
)
from .svd import svd_lora

_SUMMARY_METADATA_KEYS = (
    "ss_network_dim",
    "ss_network_alpha",
    "ss_network_module",
    "ss_base_model_version",
    "ss_training_comment",
    "ss_output_name",
)

_SAFETENSORS_DTYPE_MAP = {
    "F32": "fp32",
    "F16": "fp16",
    "BF16": "bf16",
    "F64": "fp64",
    "I32": "int32",
    "I64": "int64",
    "U8": "uint8",
    "F8_E4M3": "fp8_e4m3",
    "F8_E5M2": "fp8_e5m2",
}


def _build_inspect_summary(
    path: Path,
    tensor_shapes: dict[str, tuple[int, ...]],
    tensor_dtypes: dict[str, str],
    alpha_values: dict[str, float],
    raw_metadata: dict[str, str],
    *,
    display_path: str | None = None,
) -> dict[str, Any]:
    pairs, matched_keys, excluded_keys, excluded_layers = _match_lora_pairs(tensor_shapes, alpha_values)

    key_formats: list[str] = []
    key_formats_seen: set[str] = set()
    ranks_list: list[int] = []
    alpha_list: list[float] = []
    scale_list: list[float] = []
    linear_layers = 0
    conv2d_layers = 0

    for item in pairs:
        if item["kind"] == "conv2d":
            conv2d_layers += 1
        else:
            linear_layers += 1
        fmt_label = item["key_format"]
        if fmt_label not in key_formats_seen:
            key_formats_seen.add(fmt_label)
            key_formats.append(fmt_label)
        ranks_list.append(item["old_rank"])
        if item["alpha"] is not None:
            alpha_list.append(item["alpha"])
        scale_list.append(item["scale"])

    unsupported_types: list[str] = []
    unsupported_types_seen: set[str] = set()
    unsupported_samples: list[str] = []
    unsupported_count = 0
    other_tensors_count = 0

    for key in tensor_shapes:
        if key in matched_keys:
            continue
        u_type = classify_unsupported_key(key)
        if u_type is not None:
            unsupported_count += 1
            if u_type not in unsupported_types_seen:
                unsupported_types_seen.add(u_type)
                unsupported_types.append(u_type)
            if len(unsupported_samples) < 5:
                unsupported_samples.append(key)
        elif key not in excluded_keys:
            other_tensors_count += 1

    unique_ranks = sorted(set(ranks_list))

    metadata_summary: dict[str, Any] = {"raw_count": len(raw_metadata)}
    for mkey in _SUMMARY_METADATA_KEYS:
        if mkey in raw_metadata and raw_metadata[mkey] != "":
            metadata_summary[mkey] = raw_metadata[mkey]

    return {
        "model_path": display_path or to_display_path(path),
        "resolved_path": str(path),
        "filename": path.name,
        "format": path.suffix.lower().lstrip("."),
        "file_size_bytes": path.stat().st_size,
        "total_layers": linear_layers + conv2d_layers,
        "linear_layers": linear_layers,
        "conv2d_layers": conv2d_layers,
        "key_formats": key_formats,
        "ranks": {
            "min": unique_ranks[0] if unique_ranks else 0,
            "max": unique_ranks[-1] if unique_ranks else 0,
            "is_dynamic": len(unique_ranks) > 1,
            "unique": unique_ranks,
        },
        "alpha": {
            "has_alpha": bool(alpha_list),
            "min": min(alpha_list) if alpha_list else None,
            "max": max(alpha_list) if alpha_list else None,
            "default_scale": round(scale_list[0], 6) if scale_list else None,
        },
        **source_precision(pairs, tensor_dtypes),
        "metadata": metadata_summary,
        "unsupported_layers": {
            "count": unsupported_count,
            "excluded_layers": excluded_layers,
            "types": unsupported_types,
            "samples": unsupported_samples,
        },
        "other_tensors_count": other_tensors_count,
        "default_output_dir": to_display_path(path.parent),
    }


def inspect_lora_file(
    model_path: str | Path,
    *,
    display_path: str | None = None,
) -> dict[str, Any]:
    """Fast header-only inspection for safetensors, or single-pass load+inspect for torch checkpoints."""
    path = Path(model_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"Unsupported file extension '{ext}'. Supported: .safetensors, .pt, .pth, .ckpt")

    tensor_shapes: dict[str, tuple[int, ...]] = {}
    tensor_dtypes: dict[str, str] = {}
    alpha_values: dict[str, float] = {}
    raw_metadata: dict[str, str] = {}

    if ext == ".safetensors":
        _, safe_open, _, _ = _import_safetensors()
        with safe_open(str(path), framework="pt", device="cpu") as f:
            raw_metadata = dict(f.metadata() or {})
            for key in f.keys():
                sl = f.get_slice(key)
                shape = tuple(int(d) for d in sl.get_shape())
                tensor_shapes[key] = shape
                raw_dt = str(sl.get_dtype())
                tensor_dtypes[key] = _SAFETENSORS_DTYPE_MAP.get(raw_dt, raw_dt.lower())
                if key.endswith(".alpha") and (len(shape) == 0 or (len(shape) == 1 and shape[0] == 1)):
                    try:
                        alpha_values[key] = float(f.get_tensor(key).item())
                    except Exception:
                        pass
    else:
        loaded_sd = _load_torch_state_dict(path)
        tensor_shapes, tensor_dtypes, alpha_values = _extract_sd_descriptors(loaded_sd)

    return _build_inspect_summary(
        path, tensor_shapes, tensor_dtypes, alpha_values, raw_metadata, display_path=display_path
    )


def analyze_lora_spectrum(
    model_path: str | Path,
    *,
    svd_method: str = "qr",
    svd_lowrank_niter: int | None = None,
    device: str | None = None,
    display_path: str | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Compute singular values S for every LoRA layer once for instant client-side simulation."""
    torch = _import_torch()
    if svd_method not in SVD_METHODS:
        raise ValueError(f"Unknown svd_method: {svd_method}, must be one of {SVD_METHODS}")
    eff_niter = DEFAULT_SVD_LOWRANK_NITER if svd_lowrank_niter is None else int(svd_lowrank_niter)
    if eff_niter < 0 or eff_niter > MAX_SVD_LOWRANK_NITER:
        raise ValueError(f"svd_lowrank_niter must be in [0, {MAX_SVD_LOWRANK_NITER}]")
    eff_device = _validate_device(device)

    t0 = time.perf_counter()
    path = Path(model_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if path.suffix.lower() not in SUPPORTED_EXTS:
        raise ValueError(f"Unsupported file extension '{path.suffix}'. Supported: .safetensors, .pt, .pth, .ckpt")

    lora_sd, _ = load_state_dict(path, dtype=None)
    tensor_shapes, tensor_dtypes, alpha_values = _extract_sd_descriptors(lora_sd)
    pairs, matched_keys, _, _ = _match_lora_pairs(tensor_shapes, alpha_values)
    if not pairs:
        raise NoResizableLayersError("No resizable standard LoRA layers found / 未检测到可调整的标准 LoRA 层")
    precision = source_precision(pairs, tensor_dtypes)
    file_size_bytes = path.stat().st_size

    other_preserved_bytes = sum(
        int(v.numel() * v.element_size())
        for k, v in lora_sd.items()
        if k not in matched_keys and isinstance(v, torch.Tensor)
    )
    total = len(pairs)
    other_fixed_bytes = other_preserved_bytes + max(4096, len(lora_sd) * 96 + total * 16 + 4096)

    layers_out: list[dict[str, Any]] = []
    linear_layers = 0
    conv2d_layers = 0
    ranks: list[int] = []

    try:
        with torch.no_grad():
            for idx, item in enumerate(pairs):
                if cancel_check and cancel_check():
                    raise ResizeCancelledError("Analysis cancelled / 分析已取消")

                name = item["name"]
                if progress_cb:
                    progress_cb(idx, total, name)

                down_w, up_w = layer_weights(lora_sd, item, torch.float32)
                old_rank = item["old_rank"]
                ranks.append(old_rank)

                if item["kind"] == "conv2d":
                    conv2d_layers += 1
                    _, S, _ = svd_lora(
                        down_w.reshape(old_rank, -1),
                        up_w.reshape(item["out_dim"], -1),
                        old_rank,
                        eff_device,
                        svd_method,
                        eff_niter,
                    )
                    param_count_per_rank = item["in_dim"] * item["kernel_size"] * item["kernel_size"] + item["out_dim"]
                else:
                    linear_layers += 1
                    _, S, _ = svd_lora(down_w, up_w, old_rank, eff_device, svd_method, eff_niter)
                    param_count_per_rank = item["in_dim"] + item["out_dim"]

                sv_count = min(len(S), old_rank)
                sv_list = [float(x) for x in S[:sv_count].detach().cpu().tolist()]

                layers_out.append(
                    {
                        "name": name,
                        "kind": item["kind"],
                        "module_group": classify_module_group(name, item["kind"]),
                        "key_format": item["key_format"],
                        "old_rank": old_rank,
                        "in_dim": item["in_dim"],
                        "out_dim": item["out_dim"],
                        "kernel_size": item["kernel_size"],
                        "alpha": item["alpha"],
                        "scale": item["scale"],
                        "param_count_per_rank": param_count_per_rank,
                        "singular_values": sv_list,
                    }
                )
            if progress_cb:
                progress_cb(total, total, "")
    finally:
        if eff_device and eff_device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "analysis_id": uuid.uuid4().hex[:12],
        "model_path": display_path or to_display_path(path),
        "resolved_path": str(path),
        "svd_method": svd_method,
        "svd_lowrank_niter": eff_niter,
        "device": eff_device or "cpu",
        "file_size_bytes": file_size_bytes,
        "base_overhead_bytes": other_fixed_bytes,
        "other_float_elems": 0,
        "other_fixed_bytes": other_fixed_bytes,
        "source_dtype": precision["source_dtype"],
        "source_dtype_bytes": precision["source_dtype_bytes"],
        "primary_dtype": precision["primary_dtype"],
        "resolved_preserve_precision": precision["resolved_preserve_precision"],
        "total_layers": total,
        "linear_layers": linear_layers,
        "conv2d_layers": conv2d_layers,
        "max_old_rank": max(ranks) if ranks else 0,
        "min_old_rank": min(ranks) if ranks else 0,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "layers": layers_out,
    }
