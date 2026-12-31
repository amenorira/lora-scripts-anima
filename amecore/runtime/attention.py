"""Unified attention dispatch for ameCORE.

Supports PyTorch SDPA (``torch`` / ``sdpa``), FlashAttention 2 (``flash``),
FlashAttention 3 (``flash3``), xFormers (``xformers``), and SageAttention
(``sageattn`` / ``sage``) with:
- Image-first variable-length sequences (``cu_seqlens`` / key-padding mask)
- Grouped-Query Attention (GQA) across all backends
- Python-int sequence length tracking to avoid ``torch.compile`` graph breaks
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import inspect
from typing import Optional, Sequence, Union

import torch
import torch.nn.functional as F

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel as _sdpa_kernel

    _SDPA_PRIORITY_BACKENDS = [
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]
    _HAS_SDPA_PRIORITY = "set_priority" in inspect.signature(_sdpa_kernel).parameters
except Exception:
    _sdpa_kernel = None
    _SDPA_PRIORITY_BACKENDS = None
    _HAS_SDPA_PRIORITY = False


def _detect_sdpa_enable_gqa() -> bool:
    """Detect at import time (CPU-only, no CUDA init) whether SDPA accepts ``enable_gqa``."""
    try:
        dq = torch.empty((1, 2, 1, 8), dtype=torch.float32)
        dk = torch.empty((1, 1, 1, 8), dtype=torch.float32)
        dv = torch.empty((1, 1, 1, 8), dtype=torch.float32)
        F.scaled_dot_product_attention(dq, dk, dv, enable_gqa=True)
        return True
    except Exception:
        return False


_SDPA_ENABLE_GQA_SUPPORTED: bool = _detect_sdpa_enable_gqa()
# Cache key: (device_index, dtype, has_mask, has_dropout, head_dim, head_ratio) -> supports fused native GQA
_CUDA_FUSED_GQA_CACHE: dict[tuple[Optional[int], torch.dtype, bool, bool, int, int], bool] = {}
_WARMED_CUDA_DEVICES: set[Optional[int]] = set()

try:
    from flash_attn.flash_attn_interface import flash_attn_func, flash_attn_varlen_func
except ImportError:
    flash_attn_func = None
    flash_attn_varlen_func = None

try:
    import flash_attn_interface  # FlashAttention 3 (Hopper)
except ImportError:
    flash_attn_interface = None

try:
    from sageattention import sageattn, sageattn_varlen
except ImportError:
    sageattn = None
    sageattn_varlen = None

try:
    import xformers.ops as xops
except ImportError:
    xops = None


def normalize_attn_mode(attn_mode: Optional[str]) -> str:
    mode = (attn_mode or "torch").strip().lower()
    if mode in ("sdpa", "torch", ""):
        return "torch"
    if mode in ("sage", "sageattn"):
        return "sageattn"
    if mode in ("flash", "flash2"):
        return "flash"
    if mode in ("flash3", "xformers"):
        return mode
    raise ValueError(f"Unsupported attention mode / 不支持的注意力后端: {attn_mode!r}")


@dataclass
class AttentionParams:
    """Precomputed per-forward attention metadata shared across transformer blocks."""

    attn_mode: str = "torch"
    split_attn: bool = False
    img_len: Optional[int] = None
    attention_mask: Optional[object] = None  # bool Tensor [B, 1, 1, L] or xFormers BlockDiagonalMask
    seqlens: Optional[list[int]] = None  # valid length (img_len + valid text len) per sample
    cu_seqlens: Optional[torch.Tensor] = None  # int32 [2*B + 1] for image-first varlen kernels
    max_seqlen: Optional[int] = None
    uniform_seqlen: Optional[int] = None  # set when every sample has the same valid length
    preserve_padded_length: bool = False  # keep bucket-aligned sequence length for torch.compile
    empty_row_mask: Optional[torch.Tensor] = None  # [B, 1, 1] bool for samples with 0 valid tokens (NaN guard)

    def __post_init__(self) -> None:
        self.attn_mode = normalize_attn_mode(self.attn_mode)

    @property
    def supports_fp32(self) -> bool:
        return self.attn_mode not in ("flash", "flash3")

    @property
    def requires_same_dtype(self) -> bool:
        return self.attn_mode == "xformers"

    @staticmethod
    def create_attention_params(attn_mode: Optional[str], split_attn: bool = False) -> "AttentionParams":
        return AttentionParams(attn_mode=normalize_attn_mode(attn_mode), split_attn=split_attn)

    @staticmethod
    def create_attention_params_from_mask(
        attn_mode: Optional[str],
        split_attn: bool,
        img_len: int,
        attention_mask: Optional[torch.Tensor],
        *,
        preserve_padded_length: bool = False,
    ) -> "AttentionParams":
        """Build attention parameters from a text-only boolean/0-1 mask.

        The combined sequence is assumed to be ordered image-first:
        ``[image (img_len valid tokens), text (valid prefix + tail padding)]``.
        """
        mode = normalize_attn_mode(attn_mode)
        if attention_mask is None:
            return AttentionParams(attn_mode=mode, split_attn=split_attn, preserve_padded_length=preserve_padded_length)

        if mode == "torch" and attention_mask.device.type == "cuda":
            _warm_cuda_gqa_cache(attention_mask.device)

        batch_size, txt_len = attention_mask.shape
        # Single device->host sync per model forward; blocks only see Python ints (no compile graph break).
        valid_txt = attention_mask.to(torch.int32).sum(dim=1).tolist()
        seqlens = [int(n) + int(img_len) for n in valid_txt]
        max_seqlen = int(txt_len) + int(img_len)

        if split_attn:
            return AttentionParams(
                attn_mode=mode,
                split_attn=True,
                img_len=img_len,
                attention_mask=attention_mask,
                seqlens=seqlens,
                cu_seqlens=None,
                max_seqlen=max_seqlen,
                uniform_seqlen=None,
                preserve_padded_length=preserve_padded_length,
            )

        # Fast path: no padding anywhere in the batch.
        if all(n == max_seqlen for n in seqlens):
            return AttentionParams(
                attn_mode=mode,
                split_attn=False,
                img_len=img_len,
                attention_mask=None,
                seqlens=seqlens,
                cu_seqlens=None,
                max_seqlen=max_seqlen,
                uniform_seqlen=max_seqlen,
                preserve_padded_length=preserve_padded_length,
            )

        uniform_seqlen = seqlens[0] if all(n == seqlens[0] for n in seqlens) else None

        # Image-first varlen segments: each sample spans [i*L, i*L + valid_i) (valid) and
        # [i*L + valid_i, (i+1)*L) (isolated padding segment).
        cu_list = [0]
        for i in range(batch_size):
            cu_list.append(i * max_seqlen + seqlens[i])
            cu_list.append((i + 1) * max_seqlen)
        cu_seqlens = torch.tensor(cu_list, dtype=torch.int32, device=attention_mask.device)

        full_mask = F.pad(attention_mask.to(torch.bool), (img_len, 0), value=True)  # [B, img_len + txt_len]
        empty_rows = [n == 0 for n in seqlens]
        empty_row_mask: Optional[torch.Tensor] = None
        if any(empty_rows):
            empty_row_mask = torch.tensor(empty_rows, dtype=torch.bool, device=attention_mask.device).view(batch_size, 1, 1)

        mask_payload: Optional[object] = full_mask

        if mode == "xformers":
            if xops is None:
                raise RuntimeError("xFormers attention was selected but xformers is not installed / 未安装 xformers")
            # Build block-diagonal segments isolating valid tokens from tail padding per sample.
            block_lens: list[int] = []
            for valid_len in seqlens:
                if valid_len > 0:
                    block_lens.append(valid_len)
                pad_len = max_seqlen - valid_len
                if pad_len > 0:
                    block_lens.append(pad_len)
            mask_payload = xops.fmha.attn_bias.BlockDiagonalMask.from_seqlens(
                block_lens, block_lens, device=attention_mask.device
            )
        elif mode == "torch":
            safe_mask = full_mask
            if empty_row_mask is not None and max_seqlen > 0:
                # Unmask position 0 on empty rows so SDPA softmax never receives an all-False row (NaN),
                # then zero out those rows via empty_row_mask after attention.
                safe_mask = full_mask.clone()
                safe_mask[empty_row_mask.view(batch_size), 0] = True
            mask_payload = safe_mask[:, None, None, :]  # [B, 1, 1, img_len + txt_len] bool

        return AttentionParams(
            attn_mode=mode,
            split_attn=False,
            img_len=img_len,
            attention_mask=mask_payload,
            seqlens=seqlens,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            uniform_seqlen=uniform_seqlen,
            preserve_padded_length=preserve_padded_length,
            empty_row_mask=empty_row_mask,
        )


def _sdpa_priority_context(device_type: str):
    """Prioritize fused SDPA backends (cuDNN / Flash / MemEfficient) ahead of Math on CUDA/ROCm.

    In PyTorch 2.5+ (notably Windows cu130 builds without built-in Flash SDPA), the default
    priority order places ``MATH`` ahead of ``CUDNN_ATTENTION`` and ``EFFICIENT_ATTENTION``
    ahead of ``CUDNN_ATTENTION``, causing GQA to fall back to slow ``MATH`` and MHA to use
    older CUTLASS kernels instead of native cuDNN 9.x SDPA. On ROCm, ``CUDNN_ATTENTION`` is
    skipped automatically by the dispatcher in favor of ``FLASH_ATTENTION`` / ``EFFICIENT_ATTENTION``.
    """
    if (
        device_type == "cuda"
        and _HAS_SDPA_PRIORITY
        and _sdpa_kernel is not None
        and _SDPA_PRIORITY_BACKENDS is not None
    ):
        return _sdpa_kernel(_SDPA_PRIORITY_BACKENDS, set_priority=True)
    return nullcontext()


def _probe_cuda_fused_gqa(
    device: torch.device,
    dtype: torch.dtype,
    has_mask: bool,
    has_dropout: bool,
    head_dim: int,
    head_ratio: int,
) -> bool:
    """Return True iff CUDA/ROCm SDPA dispatches ``enable_gqa=True`` to a non-math fused kernel."""
    key = (device.index, dtype, has_mask, has_dropout, head_dim, head_ratio)
    cached = _CUDA_FUSED_GQA_CACHE.get(key)
    if cached is not None:
        return cached
    if not _SDPA_ENABLE_GQA_SUPPORTED or not hasattr(torch, "_fused_sdp_choice"):
        _CUDA_FUSED_GQA_CACHE[key] = False
        return False
    # Never invoke non-tensor-returning _fused_sdp_choice during torch.compile tracing.
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return False
    try:
        dq = torch.empty((1, head_ratio, 16, head_dim), device=device, dtype=dtype)
        dk = torch.empty((1, 1, 16, head_dim), device=device, dtype=dtype)
        dv = torch.empty((1, 1, 16, head_dim), device=device, dtype=dtype)
        dm = torch.ones((1, 1, 1, 16), device=device, dtype=torch.bool) if has_mask else None
        with _sdpa_priority_context("cuda"):
            choice = int(
                torch._fused_sdp_choice(
                    dq,
                    dk,
                    dv,
                    attn_mask=dm,
                    dropout_p=0.1 if has_dropout else 0.0,
                    enable_gqa=True,
                )
            )
        # 0 == SDPBackend.MATH; require a fused backend (Flash / MemEfficient / cuDNN / Overrideable).
        supported = choice != 0
    except Exception:
        supported = False
    _CUDA_FUSED_GQA_CACHE[key] = supported
    return supported


def _warm_cuda_gqa_cache(device: torch.device) -> None:
    """Populate common CUDA GQA capability entries once per device before compiled blocks run."""
    if not _SDPA_ENABLE_GQA_SUPPORTED or device.type != "cuda":
        return
    if device.index in _WARMED_CUDA_DEVICES:
        return
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return
    _WARMED_CUDA_DEVICES.add(device.index)
    for dtype in (torch.bfloat16, torch.float16):
        for has_mask in (False, True):
            for head_dim in (64, 128):
                for head_ratio in (2, 4):
                    _probe_cuda_fused_gqa(device, dtype, has_mask, False, head_dim, head_ratio)


def _expand_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand K/V heads to match Q heads for backends lacking fast native GQA."""
    q_heads = q.shape[head_dim]
    kv_heads = k.shape[head_dim]
    if q_heads == kv_heads:
        return k, v
    if q_heads % kv_heads != 0:
        raise ValueError(f"GQA head count mismatch: q_heads={q_heads} is not divisible by kv_heads={kv_heads}")
    repeats = q_heads // kv_heads
    return k.repeat_interleave(repeats, dim=head_dim), v.repeat_interleave(repeats, dim=head_dim)


def _sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    drop_rate: float,
) -> torch.Tensor:
    """Compute PyTorch SDPA with fused-first backend priority and native GQA when non-math."""
    q_heads = q.shape[1]
    kv_heads = k.shape[1]
    is_gqa = q_heads != kv_heads
    if is_gqa and q_heads % kv_heads != 0:
        raise ValueError(f"GQA head count mismatch: q_heads={q_heads} is not divisible by kv_heads={kv_heads}")

    use_native_gqa = False
    if is_gqa and _SDPA_ENABLE_GQA_SUPPORTED:
        if q.device.type == "cuda":
            use_native_gqa = _probe_cuda_fused_gqa(
                q.device,
                q.dtype,
                attn_mask is not None,
                drop_rate > 0.0,
                q.shape[-1],
                q_heads // kv_heads,
            )
        else:
            use_native_gqa = True

    if is_gqa and not use_native_gqa:
        k, v = _expand_gqa(q, k, v, head_dim=1)

    with _sdpa_priority_context(q.device.type):
        if use_native_gqa:
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=drop_rate, enable_gqa=True
            )
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_rate)


def _flash3_output(result):
    return result[0] if isinstance(result, tuple) else result


def attention(
    qkv_or_q: Union[torch.Tensor, list[torch.Tensor]],
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    attn_params: Optional[AttentionParams] = None,
    drop_rate: float = 0.0,
) -> torch.Tensor:
    """Compute multi-head / GQA attention across supported backends.

    Args:
        qkv_or_q: Query tensor ``[B, L, H_q, D]`` or mutable list ``[q, k, v]``.
        k: Key tensor ``[B, L, H_kv, D]`` when ``qkv_or_q`` is a tensor.
        v: Value tensor ``[B, L, H_kv, D]`` when ``qkv_or_q`` is a tensor.
        attn_params: Precomputed ``AttentionParams`` (defaults to PyTorch SDPA).
        drop_rate: Attention dropout probability.

    Returns:
        Output tensor of shape ``[B, L, H_q * D]``.
    """
    if isinstance(qkv_or_q, list):
        q, k, v = qkv_or_q
        qkv_or_q.clear()
        del qkv_or_q
    else:
        q = qkv_or_q
        del qkv_or_q
        if k is None or v is None:
            raise ValueError("k and v must be provided when qkv_or_q is a tensor")

    if attn_params is None:
        attn_params = AttentionParams.create_attention_params("torch", False)

    mode = attn_params.attn_mode

    # Drop redundant mask/cu_seqlens when every sample is fully valid (no padding, no empty rows),
    # preventing SDPA/Flash from taking slower masked/varlen paths.
    seqlen_trimmed = False
    original_max_seqlen = attn_params.max_seqlen
    if (
        not attn_params.split_attn
        and (attn_params.attention_mask is not None or attn_params.cu_seqlens is not None)
        and attn_params.uniform_seqlen is not None
        and attn_params.uniform_seqlen >= q.shape[1]
        and attn_params.empty_row_mask is None
    ):
        attn_params = AttentionParams(
            attn_mode=mode,
            split_attn=False,
            max_seqlen=original_max_seqlen,
            uniform_seqlen=attn_params.uniform_seqlen,
            preserve_padded_length=attn_params.preserve_padded_length,
        )
    elif (
        # Optional uniform-length trim: skip when preserve_padded_length=True (keeps bucket-aligned shapes for compile)
        # or when uniform_seqlen == 0 (empty rows handled via empty_row_mask).
        not attn_params.split_attn
        and not attn_params.preserve_padded_length
        and (attn_params.attention_mask is not None or attn_params.cu_seqlens is not None)
        and attn_params.uniform_seqlen is not None
        and attn_params.uniform_seqlen > 0
        and mode in ("torch", "xformers", "flash", "flash3", "sageattn")
    ):
        seqlen = attn_params.uniform_seqlen
        if seqlen < q.shape[1]:
            q = q[:, :seqlen]
            k = k[:, :seqlen]
            v = v[:, :seqlen]
            seqlen_trimmed = True
        attn_params = AttentionParams(
            attn_mode=mode,
            split_attn=False,
            max_seqlen=original_max_seqlen,
            preserve_padded_length=False,
        )

    use_bhl_layout = mode == "torch" or (
        mode == "sageattn" and (attn_params.split_attn or attn_params.cu_seqlens is None)
    )

    def _to_backend(x: torch.Tensor) -> torch.Tensor:
        return x.transpose(1, 2) if use_bhl_layout else x

    def _pad_seq(x: torch.Tensor, target_len: int) -> torch.Tensor:
        if use_bhl_layout:
            pad = target_len - x.shape[-2]
            return F.pad(x, (0, 0, 0, pad), value=0) if pad > 0 else x
        pad = target_len - x.shape[-3]
        return F.pad(x, (0, 0, 0, 0, 0, pad), value=0) if pad > 0 else x

    if attn_params.split_attn:
        seqlens: Sequence[int] = attn_params.seqlens if attn_params.seqlens is not None else [q.shape[1]] * q.shape[0]
        target_len = attn_params.max_seqlen if attn_params.max_seqlen is not None else q.shape[1]
        q_list = [_to_backend(q[i : i + 1, : seqlens[i]]) for i in range(q.shape[0])]
        k_list = [_to_backend(k[i : i + 1, : seqlens[i]]) for i in range(k.shape[0])]
        v_list = [_to_backend(v[i : i + 1, : seqlens[i]]) for i in range(v.shape[0])]
        q = k = v = None

        outputs: list[torch.Tensor] = []
        for i in range(len(q_list)):
            qi, ki, vi = q_list[i], k_list[i], v_list[i]
            q_list[i] = k_list[i] = v_list[i] = None
            if seqlens[i] == 0:
                if use_bhl_layout:
                    outputs.append(qi.new_zeros((1, qi.shape[1], target_len, qi.shape[-1])))
                else:
                    outputs.append(qi.new_zeros((1, target_len, qi.shape[2], qi.shape[-1])))
                continue
            if mode == "torch":
                out_i = _sdpa_attention(qi, ki, vi, None, drop_rate)
            elif mode == "xformers":
                if xops is None:
                    raise RuntimeError("xFormers attention selected but xformers is not installed / 未安装 xformers")
                ki, vi = _expand_gqa(qi, ki, vi, head_dim=2)
                out_i = xops.memory_efficient_attention(qi, ki, vi, p=drop_rate)
            elif mode == "flash":
                if flash_attn_func is None:
                    raise RuntimeError("FlashAttention 2 selected but flash_attn is not installed / 未安装 flash_attn")
                out_i = flash_attn_func(qi, ki, vi, drop_rate)
            elif mode == "flash3":
                if flash_attn_interface is None:
                    raise RuntimeError("FlashAttention 3 selected but flash_attn_interface is not installed")
                out_i = _flash3_output(flash_attn_interface.flash_attn_func(qi, ki, vi))
            elif mode == "sageattn":
                if sageattn is None:
                    raise RuntimeError("SageAttention selected but sageattention is not installed / 未安装 sageattention")
                out_i = sageattn(qi, ki, vi)
            else:
                raise ValueError(f"Unsupported attention mode: {mode}")
            outputs.append(_pad_seq(out_i, target_len))
        out = torch.cat(outputs, dim=0)
    else:
        q = _to_backend(q)
        k = _to_backend(k)
        v = _to_backend(v)

        if mode == "torch":
            out = _sdpa_attention(q, k, v, attn_params.attention_mask, drop_rate)
        elif mode == "xformers":
            if xops is None:
                raise RuntimeError("xFormers attention selected but xformers is not installed / 未安装 xformers")
            k, v = _expand_gqa(q, k, v, head_dim=2)
            if attn_params.attention_mask is not None:
                batch_size, seqlen = q.shape[0], q.shape[1]
                qf = q.reshape(1, batch_size * seqlen, q.shape[2], q.shape[3])
                kf = k.reshape(1, batch_size * seqlen, k.shape[2], k.shape[3])
                vf = v.reshape(1, batch_size * seqlen, v.shape[2], v.shape[3])
                out = xops.memory_efficient_attention(qf, kf, vf, attn_bias=attn_params.attention_mask, p=drop_rate)
                out = out.view(batch_size, seqlen, out.shape[2], out.shape[3])
            else:
                out = xops.memory_efficient_attention(q, k, v, p=drop_rate)
        elif mode == "flash":
            if flash_attn_func is None:
                raise RuntimeError("FlashAttention 2 selected but flash_attn is not installed / 未安装 flash_attn")
            if attn_params.cu_seqlens is None:
                out = flash_attn_func(q, k, v, drop_rate)
            else:
                batch_size, seqlen = q.shape[0], q.shape[1]
                qf = q.reshape(batch_size * seqlen, q.shape[2], q.shape[3])
                kf = k.reshape(batch_size * seqlen, k.shape[2], k.shape[3])
                vf = v.reshape(batch_size * seqlen, v.shape[2], v.shape[3])
                out = flash_attn_varlen_func(
                    qf,
                    kf,
                    vf,
                    attn_params.cu_seqlens,
                    attn_params.cu_seqlens,
                    attn_params.max_seqlen,
                    attn_params.max_seqlen,
                    drop_rate,
                )
                out = out.view(batch_size, seqlen, out.shape[-2], out.shape[-1])
        elif mode == "flash3":
            if flash_attn_interface is None:
                raise RuntimeError("FlashAttention 3 selected but flash_attn_interface is not installed")
            if attn_params.cu_seqlens is None:
                out = _flash3_output(flash_attn_interface.flash_attn_func(q, k, v))
            else:
                batch_size, seqlen = q.shape[0], q.shape[1]
                qf = q.reshape(batch_size * seqlen, q.shape[2], q.shape[3])
                kf = k.reshape(batch_size * seqlen, k.shape[2], k.shape[3])
                vf = v.reshape(batch_size * seqlen, v.shape[2], v.shape[3])
                out = _flash3_output(
                    flash_attn_interface.flash_attn_varlen_func(
                        qf,
                        kf,
                        vf,
                        cu_seqlens_q=attn_params.cu_seqlens,
                        cu_seqlens_k=attn_params.cu_seqlens,
                        max_seqlen_q=attn_params.max_seqlen,
                        max_seqlen_k=attn_params.max_seqlen,
                    )
                )
                out = out.view(batch_size, seqlen, out.shape[-2], out.shape[-1])
        elif mode == "sageattn":
            if sageattn is None:
                raise RuntimeError("SageAttention selected but sageattention is not installed / 未安装 sageattention")
            if attn_params.cu_seqlens is None:
                out = sageattn(q, k, v)
            else:
                batch_size, seqlen = q.shape[0], q.shape[1]
                qf = q.reshape(batch_size * seqlen, q.shape[2], q.shape[3])
                kf = k.reshape(batch_size * seqlen, k.shape[2], k.shape[3])
                vf = v.reshape(batch_size * seqlen, v.shape[2], v.shape[3])
                out = sageattn_varlen(
                    qf,
                    kf,
                    vf,
                    attn_params.cu_seqlens,
                    attn_params.cu_seqlens,
                    attn_params.max_seqlen,
                    attn_params.max_seqlen,
                )
                out = out.view(batch_size, seqlen, out.shape[-2], out.shape[-1])
        else:
            raise ValueError(f"Unsupported attention mode: {mode}")

    if use_bhl_layout:
        out = out.transpose(1, 2)  # [B, L, H, D]
    out = out.reshape(out.shape[0], out.shape[1], -1)  # [B, L, H*D]

    if seqlen_trimmed and original_max_seqlen is not None and out.shape[1] < original_max_seqlen:
        out = F.pad(out, (0, 0, 0, original_max_seqlen - out.shape[1]), value=0)

    if attn_params.empty_row_mask is not None:
        out = out.masked_fill(attn_params.empty_row_mask, 0)

    return out
