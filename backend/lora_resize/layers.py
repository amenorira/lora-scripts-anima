"""Recognize LoRA pairs and describe their weights without changing the state dict."""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any, Iterable

from .common import _import_torch, _torch_dtype_name

if TYPE_CHECKING:
    import torch

LORA_DOWN_UP_FORMATS: list[tuple[str, str]] = [
    ("lora_down", "lora_up"),  # sd-scripts LoRA
    ("lora_A", "lora_B"),  # PEFT LoRA
    ("down", "up"),  # ControlLoRA
]

_PRIMARY_DTYPE_MAP = {
    "fp32": "float",
    "fp16": "fp16",
    "bf16": "bf16",
}

_DTYPE_BYTE_SIZE = {
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
    "fp16": 2,
    "bf16": 2,
    "fp32": 4,
    "float": 4,
    "fp64": 8,
}


def parse_lora_down_key(key: str) -> tuple[str, str, str, str, str] | None:
    """Match a LoRA down-projection key using the exact 3 formats of resize_lora.py.

    Returns ``(block_name, down_suffix, up_suffix, weight_suffix, format_label)`` or ``None``.
    """
    key_parts = key.split(".")
    for down_tok, up_tok in LORA_DOWN_UP_FORMATS:
        if len(key_parts) >= 2 and down_tok == key_parts[-2]:
            block_name = ".".join(key_parts[:-2])
            return block_name, "." + down_tok, "." + up_tok, "." + key_parts[-1], f"{down_tok}/{up_tok}"
        if len(key_parts) >= 1 and down_tok == key_parts[-1]:
            block_name = ".".join(key_parts[:-1])
            return block_name, "." + down_tok, "." + up_tok, "", f"{down_tok}/{up_tok}"
    return None


def classify_unsupported_key(key: str) -> str | None:
    """Detect known non-standard LoRA / LyCORIS tensor keys that cannot be SVD-resized."""
    lower = key.lower()
    parts = lower.split(".")
    if "dora_scale" in lower:
        return "dora_scale"
    if any(tok in lower for tok in ("hada_w1", "hada_w2", "hada_t1", "hada_t2")):
        return "loha"
    if any(tok in lower for tok in ("lokr_w1", "lokr_w2", "lokr_t2")):
        return "lokr"
    if any(tok in lower for tok in ("oft_blocks", "oft_diag", "boft")):
        return "oft/boft"
    if "lora_mid" in parts:
        return "lora_mid"
    if parts[-1] in ("diff", "diff_b") or (len(parts) >= 2 and parts[-2] in ("diff", "diff_b")):
        return "full_diff"
    return None


def _unsupported_block_prefix(key: str) -> tuple[str, str] | None:
    """Return ``(block_prefix, unsupported_type)`` when a tensor taints an entire layer block."""
    parts = key.split(".")
    lower_parts = [p.lower() for p in parts]
    for idx, part in enumerate(lower_parts):
        if "dora_scale" in part:
            return (".".join(parts[:idx]), "dora_scale") if idx > 0 else None
        if part == "lora_mid":
            return (".".join(parts[:idx]), "lora_mid") if idx > 0 else None
    u_type = classify_unsupported_key(key)
    if u_type is not None and len(parts) >= 2:
        if lower_parts[-1] in ("weight", "bias") and len(parts) >= 3:
            return ".".join(parts[:-2]), u_type
        return ".".join(parts[:-1]), u_type
    return None


def _collect_blocked_prefixes(keys: Iterable[str]) -> dict[str, str]:
    blocked: dict[str, str] = {}
    for key in keys:
        found = _unsupported_block_prefix(key)
        if found is not None and found[0]:
            blocked.setdefault(found[0], found[1])
    return blocked


def classify_module_group(layer_name: str, kind: str = "linear") -> str:
    """Classify a layer name into a coarse architectural group for overview charts."""
    lower = layer_name.lower()
    if kind == "conv2d":
        return "conv"
    if any(tok in lower for tok in ("lora_te", "text_encoder", "te1_", "te2_", "clip_", "t5_", "qwen_")):
        return "te"
    if any(tok in lower for tok in ("cross_attn", "attn2", "cross_attention")):
        return "cross_attn"
    if any(tok in lower for tok in ("self_attn", "attn1", "self_attention", "_attn_")):
        return "self_attn"
    if any(tok in lower for tok in ("_mlp", ".mlp", "_ff_", ".ff.", "feed_forward", "ffn", "proj_in", "proj_out")):
        return "mlp"
    return "other"


def _match_lora_pairs(
    tensor_shapes: dict[str, tuple[int, ...]],
    alpha_values: dict[str, float],
) -> tuple[list[dict[str, Any]], set[str], set[str], int]:
    """Single source of truth for matching resizable standard LoRA pairs."""
    blocked_prefixes = _collect_blocked_prefixes(tensor_shapes.keys())
    pairs: list[dict[str, Any]] = []
    matched_keys: set[str] = set()
    excluded_keys: set[str] = set()
    excluded_layers = 0

    for key, shape in tensor_shapes.items():
        parsed = parse_lora_down_key(key)
        if parsed is None:
            continue
        block_name, _down_suffix, up_suffix, weight_suffix, fmt_label = parsed
        up_key = block_name + up_suffix + weight_suffix
        up_shape = tensor_shapes.get(up_key)
        if up_shape is None:
            continue

        if len(shape) == 4 and len(up_shape) == 4:
            in_rank, in_size, k1, k2 = shape
            out_size, out_rank, up_k1, up_k2 = up_shape
            if (
                in_rank != out_rank
                or in_rank <= 0
                or in_size <= 0
                or out_size <= 0
                or k1 <= 0
                or k1 != k2
                or up_k1 != 1
                or up_k2 != 1
            ):
                continue
            kind = "conv2d"
            kernel_size = int(k1)
        elif len(shape) == 2 and len(up_shape) == 2:
            in_rank, in_size = shape
            out_size, out_rank = up_shape
            if in_rank != out_rank or in_rank <= 0 or in_size <= 0 or out_size <= 0:
                continue
            kind = "linear"
            kernel_size = 1
        else:
            continue

        alpha_key = block_name + ".alpha"
        if block_name in blocked_prefixes:
            excluded_layers += 1
            excluded_keys.add(key)
            excluded_keys.add(up_key)
            if alpha_key in tensor_shapes:
                excluded_keys.add(alpha_key)
            continue

        matched_keys.add(key)
        matched_keys.add(up_key)
        if alpha_key in tensor_shapes:
            matched_keys.add(alpha_key)

        alpha_val = alpha_values.get(alpha_key)
        pairs.append(
            {
                "name": block_name,
                "down_key": key,
                "up_key": up_key,
                "alpha_key": alpha_key,
                "key_format": fmt_label,
                "kind": kind,
                "old_rank": int(in_rank),
                "in_dim": int(in_size),
                "out_dim": int(out_size),
                "kernel_size": kernel_size,
                "alpha": alpha_val,
                "scale": (alpha_val / in_rank) if alpha_val is not None else 1.0,
            }
        )
    return pairs, matched_keys, excluded_keys, excluded_layers


def _extract_sd_descriptors(
    lora_sd: dict[str, Any],
) -> tuple[dict[str, tuple[int, ...]], dict[str, str], dict[str, float]]:
    torch = _import_torch()
    tensor_shapes: dict[str, tuple[int, ...]] = {}
    tensor_dtypes: dict[str, str] = {}
    alpha_values: dict[str, float] = {}
    for key, value in lora_sd.items():
        if isinstance(value, torch.Tensor):
            tensor_shapes[key] = tuple(int(d) for d in value.shape)
            tensor_dtypes[key] = _torch_dtype_name(value.dtype)
            if key.endswith(".alpha") and value.numel() == 1:
                alpha_values[key] = float(value.item())
        elif key.endswith(".alpha") and isinstance(value, (int, float)):
            alpha_values[key] = float(value)
    return tensor_shapes, tensor_dtypes, alpha_values


def _collect_lora_pairs(lora_sd: dict[str, Any]) -> tuple[list[dict[str, Any]], set[str]]:
    tensor_shapes, _, alpha_values = _extract_sd_descriptors(lora_sd)
    pairs, matched_keys, _, _ = _match_lora_pairs(tensor_shapes, alpha_values)
    return pairs, matched_keys


def source_precision(pairs: list[dict[str, Any]], tensor_dtypes: dict[str, str]) -> dict[str, Any]:
    """Use the most common down-weight dtype, breaking ties by name."""
    counts = Counter(tensor_dtypes.get(item["down_key"], "unknown") for item in pairs)
    dtypes = sorted(counts, key=lambda dtype: (-counts[dtype], dtype))
    source = dtypes[0] if dtypes else None
    primary = _PRIMARY_DTYPE_MAP.get(source)
    return {
        "dtypes": dtypes,
        "source_dtype": source,
        "source_dtype_bytes": _DTYPE_BYTE_SIZE.get(source),
        "primary_dtype": primary,
        "resolved_preserve_precision": primary or "float",
    }


def layer_weights(
    state_dict: dict[str, Any], pair: dict[str, Any], dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    return state_dict[pair["down_key"]].to(dtype), state_dict[pair["up_key"]].to(dtype)
