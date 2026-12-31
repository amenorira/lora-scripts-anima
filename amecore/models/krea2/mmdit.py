"""Krea 2 (K2) 单流 MMDiT（SingleStreamDiT）。

特性：
- 完整保留官方/ComfyUI 权重键名布局（默认 `single_mmdit_large_wide`: features=6144, heads=48,
  kvheads=12, layers=28, patch=2, channels=16, txtlayers=12）。
- 注意力统一路由至 `amecore.runtime.attention`（支持 GQA、image-first varlen `cu_seqlens`、
  SDPA / Flash / xFormers / SageAttn）。
- 接入 `amecore.runtime.compile.align_sequence_batch` 序列长度分档对齐，确保 padding token
  在 mask 中恒为 False 且对有效图像 token 零数值影响。
- 完整支持梯度检查点（常规 / CPU offload / Unsloth offload / `gradient_checkpointing_skip_blocks`）
  与 BlockSwap（H2D-only + ring + pinned memory）。
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from einops import rearrange
from torch import Tensor

from amecore.bridge import sd_runtime
from amecore.kernels import (
    fused_gate_residual_add,
    fused_mul_sigmoid,
    fused_rms_norm,
    fused_rms_norm_modulate,
    fused_rope_apply,
    fused_swiglu,
)
from amecore.runtime.attention import AttentionParams, attention as common_attention
from amecore.runtime.compile import align_sequence_batch
from amecore.runtime.offload import checkpointed_forward

logger = logging.getLogger(__name__)


def rope_angles(pos: Tensor, dim: int, theta: float = 1e4, ntk: float = 1.0) -> Tensor:
    """Compute FP64 rotary phase angles ``[..., L, dim // 2]``."""
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / ((theta * ntk) ** scale)
    return torch.einsum("...n,d->...nd", pos.to(torch.float64), omega)


def rope(pos: Tensor, dim: int, theta: float = 1e4, ntk: float = 1.0) -> Tensor:
    """Legacy 2x2 rotation matrix builder retained for external callers."""
    out = rope_angles(pos, dim, theta=theta, ntk=ntk)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


def ropeapply(
    xq: Tensor,
    xk: Tensor,
    freqs: Union[Tensor, tuple[Tensor, Tensor]],
) -> tuple[Tensor, Tensor]:
    """Apply rotary embeddings.

    Supports both the fused ``(cos, sin)`` tuple on ``[B, L, H, D]`` and the
    legacy 5D rotation-matrix tensor on ``[B, H, L, D]``.
    """
    if isinstance(freqs, tuple):
        return fused_rope_apply(xq, xk, freqs[0], freqs[1])
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    freqs = freqs[:, None, :, :, :]
    xq_ = freqs[..., 0] * xq_[..., 0] + freqs[..., 1] * xq_[..., 1]
    xk_ = freqs[..., 0] * xk_[..., 0] + freqs[..., 1] * xk_[..., 1]
    return xq_.reshape(*xq.shape).to(xq.dtype), xk_.reshape(*xk.shape).to(xk.dtype)


def temb(
    t: Tensor,
    dim: int,
    period: float = 1e4,
    tfactor: float = 1e3,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(period) * torch.arange(half, dtype=torch.float32, device=device) / half)
    args = (t.float() * tfactor)[:, None, None] * freqs
    sin, cos = torch.sin(args), torch.cos(args)
    return torch.cat((cos, sin), dim=-1).to(dtype=dtype)


@dataclass
class SingleMMDiTConfig:
    features: int
    tdim: int
    txtdim: int
    heads: int
    multiplier: int
    layers: int
    patch: int
    channels: int
    bias: bool = False
    theta: float = 1e3
    kvheads: Optional[int] = None
    txtlayers: int = 1
    txtheads: int = 20
    txtkvheads: int = 20


# Krea 2 开源权重默认配置（28 层，6144 维，48 Q 头 / 12 KV 头，12 层 Qwen3-VL 特征融合）
single_mmdit_large_wide = SingleMMDiTConfig(
    features=6144,
    tdim=256,
    txtdim=2560,
    heads=48,
    kvheads=12,
    multiplier=4,
    layers=28,
    patch=2,
    channels=16,
    txtheads=20,
    txtkvheads=20,
    txtlayers=12,
)


class SimpleModulation(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.lin = nn.Parameter(torch.zeros(2, dim))
        self.multiplier = 2

    def forward(self, vec: Tensor) -> tuple[Tensor, Tensor]:
        out = vec + rearrange(self.lin, "two d -> 1 two d")
        scale, shift = out.chunk(self.multiplier, dim=1)
        return scale, shift


class DoubleSharedModulation(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.lin = nn.Parameter(torch.zeros(6 * dim))

    def forward(self, vec: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        out = vec + self.lin
        prescale, preshift, pregate, postscale, postshift, postgate = out.chunk(6, dim=-1)
        return prescale, preshift, pregate, postscale, postshift, postgate


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, axdims: list[int], theta: float = 1e2, ntk: float = 1.0) -> None:
        super().__init__()
        self.axdims = axdims
        self.theta = theta
        self.ntk = ntk

    def forward(self, pos: Tensor) -> tuple[Tensor, Tensor]:
        angles = torch.cat(
            [rope_angles(pos[..., i], d, self.theta, self.ntk) for i, d in enumerate(self.axdims)],
            dim=-1,
        )
        return torch.cos(angles).float(), torch.sin(angles).float()


class RMSNorm(nn.Module):
    def __init__(self, features: int, eps: float = 1e-05, device: Optional[torch.device] = None) -> None:
        super().__init__()
        self.features = features
        self.eps = eps
        self.scale = nn.Parameter(torch.zeros(features, device=device, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        return fused_rms_norm(x, self.scale, self.eps)

    def forward_modulate(self, x: Tensor, mod_scale: Tensor, mod_shift: Tensor) -> Tensor:
        if self._forward_hooks or self._forward_pre_hooks:
            return (1.0 + mod_scale) * self(x) + mod_shift
        return fused_rms_norm_modulate(x, self.scale, self.eps, mod_scale, mod_shift)


class QKNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.qnorm = RMSNorm(dim)
        self.knorm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.qnorm(q), self.knorm(k), v


class SwiGLU(nn.Module):
    def __init__(self, features: int, multiplier: int, bias: bool = False, multiple: int = 128) -> None:
        super().__init__()
        mlpdim = int(2 * features / 3) * multiplier
        mlpdim = multiple * ((mlpdim + multiple - 1) // multiple)

        self.gate = nn.Linear(features, mlpdim, bias=bias)
        self.up = nn.Linear(features, mlpdim, bias=bias)
        self.down = nn.Linear(mlpdim, features, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(fused_swiglu(self.gate(x), self.up(x)))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, kvheads: Optional[int] = None, bias: bool = False) -> None:
        super().__init__()
        self.heads = heads
        self.kvheads = kvheads if kvheads is not None else heads
        self.headdim = dim // self.heads

        self.wq = nn.Linear(dim, self.headdim * self.heads, bias=bias)
        self.wk = nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.wv = nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.gate = nn.Linear(dim, dim, bias=bias)
        self.qknorm = QKNorm(self.headdim)
        self.wo = nn.Linear(dim, dim, bias=bias)

    def forward(
        self,
        qkv: Tensor,
        freqs: Optional[Union[Tensor, tuple[Tensor, Tensor]]] = None,
        attn_params: Optional[AttentionParams] = None,
    ) -> Tensor:
        q, k, v, gate = self.wq(qkv), self.wk(qkv), self.wv(qkv), self.gate(qkv)

        # 全程保持 [B, L, H, D] 布局原地完成 QKNorm 与 RoPE，消除每层往返转置拷贝
        b, l, _ = q.shape
        q = q.view(b, l, self.heads, self.headdim)
        k = k.view(b, l, self.kvheads, self.headdim)
        v = v.view(b, l, self.kvheads, self.headdim)

        q, k, v = self.qknorm(q, k, v)
        if freqs is not None:
            if isinstance(freqs, tuple):
                q, k = fused_rope_apply(q, k, freqs[0], freqs[1])
            else:
                q, k = ropeapply(q.transpose(1, 2), k.transpose(1, 2), freqs)
                q, k = q.transpose(1, 2), k.transpose(1, 2)

        # 共享注意力期望 [B, L, H, D]，返回 [B, L, H*D]；GQA 在 runtime.attention 内部统一处理
        x = common_attention([q, k, v], attn_params=attn_params)
        return self.wo(fused_mul_sigmoid(x, gate))


class LastLayer(nn.Module):
    def __init__(self, features: int, patch: int, channels: int) -> None:
        super().__init__()
        self.norm = RMSNorm(features)
        self.linear = nn.Linear(features, patch * patch * channels, bias=True)
        self.modulation = SimpleModulation(features)

    def forward(self, x: Tensor, tvec: Tensor) -> Tensor:
        scale, shift = self.modulation(tvec)
        x = self.norm.forward_modulate(x, scale, shift)
        return self.linear(x)


def _run_checkpointed(
    block: nn.Module,
    *args: Any,
    enabled: bool,
    training: bool,
    cpu_offload: bool,
    unsloth_offload: bool,
    compute_device: Optional[torch.device] = None,
) -> Tensor:
    """委托 `amecore.runtime.offload.checkpointed_forward` 按块执行梯度检查点。"""
    return checkpointed_forward(
        block,
        *args,
        enabled=enabled,
        training=training,
        cpu_offload=cpu_offload,
        unsloth_offload=unsloth_offload,
        compute_device=compute_device,
    )


class TextFusionBlock(nn.Module):
    def __init__(
        self,
        features: int,
        heads: int,
        multiplier: int,
        bias: bool = False,
        kvheads: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(dim=features, heads=heads, bias=bias, kvheads=kvheads)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(self, x: Tensor, attn_params: Optional[AttentionParams] = None) -> Tensor:
        x = x + self.attn(self.prenorm(x), attn_params=attn_params)
        x = x + self.mlp(self.postnorm(x))
        return x


class TextFusionTransformer(nn.Module):
    """融合编码器多层隐藏态（2 层 layerwise blocks + 线性层投影 + 2 层 refiner blocks）。"""

    def __init__(
        self,
        num_txt_layers: int,
        txt_dim: int,
        heads: int,
        multiplier: int,
        bias: bool = False,
        kvheads: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.layerwise_blocks = nn.ModuleList(
            [TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)]
        )
        self.projector = nn.Linear(num_txt_layers, 1, bias=False)
        self.refiner_blocks = nn.ModuleList(
            [TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)]
        )

    def forward(
        self,
        x: Tensor,
        attn_params_nomask: Optional[AttentionParams] = None,
        attn_params: Optional[AttentionParams] = None,
        *,
        gradient_checkpointing: bool = False,
        cpu_offload: bool = False,
        unsloth_offload: bool = False,
        compute_device: Optional[torch.device] = None,
    ) -> Tensor:
        device = compute_device if compute_device is not None else x.device
        b, l, n, d = x.shape
        x = x.reshape(b * l, n, d)
        for block in self.layerwise_blocks:
            x = _run_checkpointed(
                block,
                x.contiguous(),
                attn_params_nomask,
                enabled=gradient_checkpointing,
                training=self.training,
                cpu_offload=cpu_offload,
                unsloth_offload=unsloth_offload,
                compute_device=device,
            )
        if x.device != device:
            x = x.to(device)
        x = rearrange(x, "(b l) n d -> b l d n", b=b, l=l)
        x = self.projector(x).squeeze(-1)

        for block in self.refiner_blocks:
            x = _run_checkpointed(
                block,
                x,
                attn_params,
                enabled=gradient_checkpointing,
                training=self.training,
                cpu_offload=cpu_offload,
                unsloth_offload=unsloth_offload,
                compute_device=device,
            )
        if x.device != device:
            x = x.to(device)

        return x


class SingleStreamBlock(nn.Module):
    def __init__(
        self,
        features: int,
        heads: int,
        multiplier: int,
        bias: bool = False,
        kvheads: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.mod = DoubleSharedModulation(features)
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(dim=features, heads=heads, bias=bias, kvheads=kvheads)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(
        self,
        x: Tensor,
        vec: Tensor,
        freqs: Union[Tensor, tuple[Tensor, Tensor]],
        attn_params: Optional[AttentionParams] = None,
    ) -> Tensor:
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        attn_out = self.attn(self.prenorm.forward_modulate(x, prescale, preshift), freqs, attn_params)
        x = fused_gate_residual_add(x, attn_out, pregate)
        mlp_out = self.mlp(self.postnorm.forward_modulate(x, postscale, postshift))
        x = fused_gate_residual_add(x, mlp_out, postgate)
        return x


class SingleStreamDiT(nn.Module):
    def __init__(
        self,
        config: SingleMMDiTConfig = single_mmdit_large_wide,
        attn_mode: str = "torch",
        split_attn: bool = False,
        seq_align: int = 256,
    ) -> None:
        super().__init__()
        self.config = config
        self.attn_mode = attn_mode
        self.split_attn = bool(split_attn)
        self.seq_align = max(0, int(seq_align))

        headdim = config.features // config.heads
        axes = [
            headdim - 12 * (headdim // 16),
            6 * (headdim // 16),
            6 * (headdim // 16),
        ]
        if sum(axes) != headdim or not all(a % 2 == 0 for a in axes):
            raise ValueError(f"Invalid RoPE axis split axes={axes} for headdim={headdim}")

        self.posemb = PositionalEncoding(config.features, axes, theta=config.theta, ntk=1.0)
        self.first = nn.Linear(config.channels * config.patch**2, config.features, bias=True)

        self.blocks = nn.ModuleList(
            [
                SingleStreamBlock(
                    config.features,
                    config.heads,
                    config.multiplier,
                    config.bias,
                    config.kvheads,
                )
                for _ in range(config.layers)
            ]
        )
        self.tmlp = nn.Sequential(
            nn.Linear(config.tdim, config.features),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.features, config.features),
        )
        self.txtfusion = TextFusionTransformer(
            config.txtlayers,
            config.txtdim,
            config.txtheads,
            config.multiplier,
            config.bias,
            config.txtkvheads,
        )
        self.txtmlp = nn.Sequential(
            RMSNorm(config.txtdim),
            nn.Linear(config.txtdim, config.features),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.features, config.features),
        )
        self.last = LastLayer(config.features, config.patch, config.channels)
        self.tproj = nn.Sequential(nn.GELU(approximate="tanh"), nn.Linear(config.features, config.features * 6))

        # 梯度检查点状态
        self.gradient_checkpointing: bool = False
        self.activation_cpu_offloading: bool = False
        self.unsloth_offload_checkpointing: bool = False
        self.gradient_checkpointing_skip_blocks: int = 0

        # BlockSwap 状态
        self.blocks_to_swap: int = 0
        self.offloader: Optional[Any] = None

    @property
    def device(self) -> torch.device:
        return self.first.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.first.weight.dtype

    # ── 梯度检查点（常规 / CPU offload / Unsloth offload / 跳层）──

    def enable_gradient_checkpointing(
        self,
        cpu_offload: bool = False,
        unsloth_offload: bool = False,
        skip_blocks: int = 0,
    ) -> None:
        num_layers = len(self.blocks)
        if not 0 <= int(skip_blocks) <= num_layers:
            raise ValueError(
                f"gradient_checkpointing_skip_blocks must be in [0, {num_layers}], got {skip_blocks} / "
                f"跳过检查点层数必须在 0~{num_layers} 之间"
            )
        if cpu_offload and unsloth_offload:
            raise ValueError(
                "cpu_offload and unsloth_offload cannot be enabled together / "
                "CPU 激活卸载与 Unsloth 激活卸载不能同时开启"
            )
        self.gradient_checkpointing = True
        self.activation_cpu_offloading = bool(cpu_offload)
        self.unsloth_offload_checkpointing = bool(unsloth_offload)
        self.gradient_checkpointing_skip_blocks = int(skip_blocks)
        num_ckpt = num_layers - self.gradient_checkpointing_skip_blocks
        logger.info(
            "Krea 2 DiT gradient checkpointing enabled (cpu_offload=%s, unsloth_offload=%s, blocks=%d/%d) / "
            "Krea 2 DiT 已启用梯度检查点（检查点层数 %d/%d）",
            self.activation_cpu_offloading,
            self.unsloth_offload_checkpointing,
            num_ckpt,
            num_layers,
            num_ckpt,
            num_layers,
        )

    def disable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = False
        self.activation_cpu_offloading = False
        self.unsloth_offload_checkpointing = False
        self.gradient_checkpointing_skip_blocks = 0

    # ── BlockSwap（H2D-only + ring + pinned memory）──

    def enable_block_swap(self, num_blocks: int, config: Any) -> None:
        num_blocks = int(num_blocks)
        num_main_blocks = len(self.blocks)
        if not 0 < num_blocks <= num_main_blocks - 2:
            raise ValueError(
                f"blocks_to_swap must be in [1, {num_main_blocks - 2}], got {num_blocks} / "
                f"Krea 2 块交换数量必须在 1~{num_main_blocks - 2} 之间"
            )
        self.blocks_to_swap = num_blocks
        self.offloader = sd_runtime.create_offloader("single", self.blocks, num_main_blocks, num_blocks, config)
        logger.info(
            "Krea 2 DiT block swap enabled (%d/%d blocks, device=%s, h2d_only=%s, ring=%s, pinned=%s) / "
            "Krea 2 DiT 已启用块交换（%d/%d 块）",
            num_blocks,
            num_main_blocks,
            getattr(config, "device", "cuda"),
            getattr(config, "h2d_only", False),
            getattr(config, "ring_size", 2),
            getattr(config, "use_pinned_memory", False),
            num_blocks,
            num_main_blocks,
        )

    def move_to_device_except_swap_blocks(self, device: torch.device) -> None:
        if self.blocks_to_swap:
            saved_blocks = self.blocks
            self.blocks = nn.ModuleList()
            try:
                self.to(device)
            finally:
                self.blocks = saved_blocks
        else:
            self.to(device)

    def prepare_block_swap_before_forward(self) -> None:
        if self.blocks_to_swap and self.offloader is not None:
            self.offloader.prepare_block_devices_before_forward(self.blocks)

    def switch_block_swap_for_inference(self) -> None:
        if self.blocks_to_swap and self.offloader is not None:
            self.offloader.set_forward_only(True)
            self.prepare_block_swap_before_forward()

    def switch_block_swap_for_training(self) -> None:
        if self.blocks_to_swap and self.offloader is not None:
            self.offloader.set_forward_only(False)
            self.prepare_block_swap_before_forward()

    # ── 前向 ──

    def forward(
        self,
        img: Tensor,
        context: Tensor,
        t: Tensor,
        pos: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        if context.ndim == 3:
            context = context.unflatten(-1, (self.config.txtlayers, self.config.txtdim))

        img = self.first(img)
        t_emb = self.tmlp(temb(t, self.config.tdim, device=img.device, dtype=img.dtype))
        tvec = self.tproj(t_emb)

        imglen = img.shape[1]
        if mask is None:
            txtmask = torch.ones((img.shape[0], context.shape[1]), device=img.device, dtype=torch.bool)
        else:
            txtmask = mask[:, imglen:].to(dtype=torch.bool)

        # 文本特征融合：layerwise_blocks 跨 12 层无 mask（固定关闭 split_attn 避免拆成 B*L 次小核）
        txt_attn_params_nomask = AttentionParams.create_attention_params_from_mask(
            self.attn_mode, False, 0, None
        )
        txt_attn_params = AttentionParams.create_attention_params_from_mask(
            self.attn_mode, self.split_attn, 0, txtmask
        )
        compute_device = img.device
        context = self.txtfusion(
            context,
            txt_attn_params_nomask,
            txt_attn_params,
            gradient_checkpointing=self.gradient_checkpointing,
            cpu_offload=self.activation_cpu_offloading,
            unsloth_offload=self.unsloth_offload_checkpointing,
            compute_device=compute_device,
        )
        context = self.txtmlp(context)

        # Image-first 拼接：[图像 token (全有效), 文本 token (有效前缀 + 尾部 padding)]
        combined = torch.cat((img, context), dim=1)

        # 序列长度分档对齐（稳定 torch.compile 形状）；尾部补齐在 txtmask 中恒为 False，数值零影响
        preserve_padded = False
        if self.seq_align > 0:
            combined, pos, txtmask, _ = align_sequence_batch(
                combined, pos, txtmask, multiple=self.seq_align
            )
            preserve_padded = True

        attn_params = AttentionParams.create_attention_params_from_mask(
            self.attn_mode,
            self.split_attn,
            imglen,
            txtmask,
            preserve_padded_length=preserve_padded,
        )
        freqs = self.posemb(pos)

        num_ckpt_blocks = len(self.blocks) - self.gradient_checkpointing_skip_blocks

        for index, block in enumerate(self.blocks):
            if self.blocks_to_swap and self.offloader is not None:
                self.offloader.wait_for_block(index)

            use_ckpt = self.gradient_checkpointing and index < num_ckpt_blocks
            if not (use_ckpt and self.training and self.activation_cpu_offloading) and combined.device != compute_device:
                combined = combined.to(compute_device)

            combined = _run_checkpointed(
                block,
                combined,
                tvec,
                freqs,
                attn_params,
                enabled=use_ckpt,
                training=self.training,
                cpu_offload=self.activation_cpu_offloading,
                unsloth_offload=self.unsloth_offload_checkpointing,
                compute_device=compute_device,
            )

            if self.blocks_to_swap and self.offloader is not None:
                self.offloader.submit_move_blocks_forward(self.blocks, index)

        if combined.device != compute_device:
            combined = combined.to(compute_device)

        final = self.last(combined, t_emb)
        return final[:, :imglen, :]
