"""Krea 2 (K2) Flow Matching 采样与预览调度。

复用 `backend/training/preview/schedules.py` 与 `solvers.py` 的统一采样调度，原生支持：
- 全套 `preview_sampler`：`euler` / `er_sde` / `euler_a` / `dpmpp_2m` / `heun`
- 全套 `preview_scheduler`：`native` / `simple` / `sgm_uniform` / `beta` / `beta57` / `normal` / `karras` / `exponential`
- `sample_flow_shift`：未指定时按 RAW 分辨率公式自动计算 `exp(mu)`；
  挂载 Turbo LoRA 时配置 `sample_flow_shift ≈ 3.16` 即可数学等价官方 Turbo `mu = 1.15`（`exp(1.15) = 3.1582`）。

不实现整模热换 `--turbo_dit`。
"""
from __future__ import annotations

import logging
import math
import os
from typing import Callable, Optional, Union

import torch
import torch.nn as nn
from einops import rearrange, repeat
from torch import Tensor

from amecore.models.krea2.encoder import gather_valid_text

logger = logging.getLogger(__name__)

# Krea 2 RAW 官方默认动态 mu 线性插值端点
KREA2_MU_MIN_RES = 256
KREA2_MU_MAX_RES = 1280
KREA2_MU_Y1 = 0.5
KREA2_MU_Y2 = 1.15
KREA2_TURBO_MU = 1.15
KREA2_TURBO_FLOW_SHIFT = math.exp(KREA2_TURBO_MU)  # ≈ 3.158193


def roundup(value: int, multiple: int, name: str = "dim") -> int:
    """将尺寸向上对齐至 `multiple` 的整数倍。"""
    aligned = ((int(value) + multiple - 1) // multiple) * multiple
    if aligned != value:
        logger.info("[ameCORE] Krea 2 sample %s=%d aligned to %d / 采样尺寸已对齐至 %d", name, value, aligned, aligned)
    return aligned


def compute_krea2_mu(
    seq_len: int,
    *,
    min_res: int = KREA2_MU_MIN_RES,
    max_res: int = KREA2_MU_MAX_RES,
    y1: float = KREA2_MU_Y1,
    y2: float = KREA2_MU_Y2,
    align: int = 16,
) -> float:
    """按图像 token 序列长度线性插值 Krea 2 RAW 动态时间偏移参数 `mu`。"""
    x1 = (min_res // align) ** 2
    x2 = (max_res // align) ** 2
    slope = (y2 - y1) / (x2 - x1)
    return slope * float(seq_len) + (y1 - slope * x1)


def resolve_krea2_flow_shift(
    width: int,
    height: int,
    sample_flow_shift: Optional[float] = None,
    *,
    align: int = 16,
    min_res: int = KREA2_MU_MIN_RES,
    max_res: int = KREA2_MU_MAX_RES,
    y1: float = KREA2_MU_Y1,
    y2: float = KREA2_MU_Y2,
) -> float:
    """解析采样使用的 `flow_shift`。

    数学等价关系：
        t' = exp(mu) / (exp(mu) + (1/t - 1)) = (shift * t) / (1 + (shift - 1) * t), shift = exp(mu)
    - 当显式传入 `sample_flow_shift` 时直接使用该值（如挂 Turbo LoRA 设 ~3.16 等价 mu=1.15）。
    - 当 `sample_flow_shift` 为 None 时，按当前分辨率自动计算 RAW 动态 `exp(mu)`。
    """
    if sample_flow_shift is not None:
        shift = float(sample_flow_shift)
        if not math.isfinite(shift) or shift <= 0:
            raise ValueError(f"sample_flow_shift must be positive and finite / sample_flow_shift 必须为有限正数: {shift}")
        return shift

    seq_len = max(1, (width // align) * (height // align))
    mu = compute_krea2_mu(seq_len, min_res=min_res, max_res=max_res, y1=y1, y2=y2, align=align)
    return math.exp(mu)


def build_krea2_sigmas(
    steps: int,
    width: int,
    height: int,
    *,
    scheduler: str = "native",
    sampler: str = "euler",
    flow_shift: Optional[float] = None,
    align: int = 16,
) -> tuple[Tensor, float]:
    """复用 `backend/training/preview/schedules.py` 构建 Krea 2 采样噪声时间表。

    注：`schedules.py` 的 `"anima"` 分支实现标准连续 Flow Matching 公式
    `shift * t / (1 + (shift - 1) * t)`，当 `shift = exp(mu)` 时与 Krea 2 官方 `timesteps()`
    严格数学恒等，同时原生打通 `simple` / `sgm_uniform` / `beta` / `beta57` 等全套调度器。

    Returns:
        `(sigmas, effective_flow_shift)`
    """
    from backend.training.preview.schedules import build_sigmas, solver_sigmas

    effective_shift = resolve_krea2_flow_shift(width, height, flow_shift, align=align)
    sigmas = build_sigmas(scheduler, int(steps), effective_shift, architecture="anima")
    sigmas = solver_sigmas(sigmas, sampler, effective_shift)
    return sigmas, effective_shift


def prepare_dit_inputs(
    latents: Tensor,
    txt_len: int,
    patch: int,
    txt_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """将 4D 潜变量 `[B, C, H, W]` patchify 并构造 image-first 顺序的 `(img_tokens, pos, mask)`。

    Image-first 排列保证每个样本的有效 token 构成连续前缀 `[img (全有效), text (有效前缀 + padding)]`，
    以适配共享变长注意力（cu_seqlens / varlen）。
    """
    if latents.ndim == 5:
        latents = latents.squeeze(2)
    b, _, h, w = latents.shape
    h_, w_ = h // patch, w // patch
    device = latents.device

    img_ids = torch.zeros((h_, w_, 3), device=device, dtype=torch.float32)
    img_ids[..., 1] = torch.arange(h_, device=device, dtype=torch.float32)[:, None]
    img_ids[..., 2] = torch.arange(w_, device=device, dtype=torch.float32)[None, :]
    img_pos = repeat(img_ids, "h w three -> b (h w) three", b=b, three=3)
    img_mask = torch.ones((b, h_ * w_), device=device, dtype=torch.bool)
    img_tokens = rearrange(latents, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)

    txt_pos = torch.zeros((b, txt_len, 3), device=device, dtype=torch.float32)
    txt_mask_bool = txt_mask.to(device=device, dtype=torch.bool)
    mask = torch.cat((img_mask, txt_mask_bool), dim=1)
    pos = torch.cat((img_pos, txt_pos), dim=1)
    return img_tokens, pos, mask


def unpatchify_latents(tokens: Tensor, lat_h: int, lat_w: int, patch: int) -> Tensor:
    """将 DiT 输出 token `[B, (h*w), (c*p*p)]` 还原为 4D 潜变量 `[B, C, H, W]`。"""
    return rearrange(
        tokens,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        ph=patch,
        pw=patch,
        h=lat_h // patch,
        w=lat_w // patch,
    )


def _normalize_text_branch(
    embeds: Tensor,
    mask: Optional[Tensor],
    *,
    num_layers: int,
    txt_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """将单条或批量文本嵌入统一为 4D `(B, L, num_layers, txt_dim)` 与 2D bool mask `(B, L)`。"""
    t = embeds
    if t.ndim == 2:
        # `(L, num_layers * txt_dim)` -> `(1, L, num_layers, txt_dim)`
        t = t.unflatten(-1, (num_layers, txt_dim)).unsqueeze(0)
    elif t.ndim == 3:
        if t.shape[-1] == num_layers * txt_dim:
            # `(B, L, num_layers * txt_dim)` -> `(B, L, num_layers, txt_dim)`
            t = t.unflatten(-1, (num_layers, txt_dim))
        else:
            # `(L, num_layers, txt_dim)` -> `(1, L, num_layers, txt_dim)`
            t = t.unsqueeze(0)
    elif t.ndim != 4:
        raise ValueError(f"Unsupported Krea 2 text_embeds shape / 不支持的文本嵌入形状: {tuple(t.shape)}")

    t = t.to(device=device, dtype=dtype)
    if mask is None:
        m = torch.ones((t.shape[0], t.shape[1]), device=device, dtype=torch.bool)
    else:
        m = mask.to(device=device, dtype=torch.bool)
        if m.ndim == 1:
            m = m.unsqueeze(0)
        if not bool(m.all()):
            t, m = gather_valid_text(t, m)
    return t, m


def _cpu_generator(seed: Optional[int]) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    if seed is None or int(seed) < 0:
        generator.manual_seed(int.from_bytes(os.urandom(4), "little"))
    else:
        generator.manual_seed(int(seed))
    return generator


@torch.no_grad()
def sample_krea2_latents(
    model: nn.Module,
    txt_embeds: Tensor,
    *,
    txt_mask: Optional[Tensor] = None,
    uncond_embeds: Optional[Tensor] = None,
    uncond_mask: Optional[Tensor] = None,
    device: Union[str, torch.device] = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    width: int = 1024,
    height: int = 1024,
    steps: int = 28,
    cfg_scale: float = 4.5,
    seed: Optional[int] = 2333,
    sampler: str = "euler",
    scheduler: str = "native",
    flow_shift: Optional[float] = None,
    compression: int = 8,
    progress: Optional[Callable[[int, int], None]] = None,
    show_progress: bool = False,
) -> Tensor:
    """使用统一 preview 调度器与求解器执行 Krea 2 Flow Matching 去噪，返回 4D 潜变量 `[B, C, H/8, W/8]`。"""
    from backend.training.preview.solvers import sample as run_preview_solver

    device = torch.device(device)
    patch = int(model.config.patch)
    channels = int(model.config.channels)
    num_layers = int(model.config.txtlayers)
    txt_dim = int(model.config.txtdim)
    align = compression * patch

    width = roundup(width, align, "width")
    height = roundup(height, align, "height")
    lat_h, lat_w = height // compression, width // compression

    txt, txtmask = _normalize_text_branch(
        txt_embeds, txt_mask, num_layers=num_layers, txt_dim=txt_dim, device=device, dtype=dtype
    )
    batch_size = txt.shape[0]
    do_cfg = float(cfg_scale) > 1.0 and uncond_embeds is not None
    untxt = untxtmask = None
    if do_cfg:
        untxt, untxtmask = _normalize_text_branch(
            uncond_embeds, uncond_mask, num_layers=num_layers, txt_dim=txt_dim, device=device, dtype=dtype
        )
        if untxt.shape[0] == 1 and batch_size > 1:
            untxt = untxt.expand(batch_size, -1, -1, -1)
            untxtmask = untxtmask.expand(batch_size, -1)

    generator = _cpu_generator(seed)
    initial = torch.randn(
        (batch_size, channels, lat_h, lat_w),
        generator=generator,
        dtype=torch.float32,
        device="cpu",
    ).to(device)

    _, pos, mask = prepare_dit_inputs(initial, txt.shape[1], patch, txtmask)
    unpos = unmask = None
    if do_cfg:
        _, unpos, unmask = prepare_dit_inputs(initial, untxt.shape[1], patch, untxtmask)

    sigmas, effective_shift = build_krea2_sigmas(
        steps,
        width,
        height,
        scheduler=scheduler,
        sampler=sampler,
        flow_shift=flow_shift,
        align=align,
    )
    logger.info(
        "Krea 2 preview sampling / Krea 2 预览采样: %dx%d, steps=%d, cfg=%.2f, sampler=%s, scheduler=%s, flow_shift=%.4f",
        width,
        height,
        len(sigmas) - 1,
        cfg_scale if do_cfg else 1.0,
        sampler,
        scheduler,
        effective_shift,
    )

    use_autocast = device.type in ("cuda", "xpu", "mps") and dtype in (torch.bfloat16, torch.float16)

    def _predict_velocity(x_fp32: Tensor, sigma: float) -> Tensor:
        img_tokens = rearrange(x_fp32.to(dtype), "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=patch, pw=patch)
        # 时间步保持 FP32 传入 temb，避免 BF16 截断导致时间步偏移及破坏 er_sde 首步避奇异点值
        t = torch.full((batch_size,), float(sigma), device=device, dtype=torch.float32)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_autocast):
            cond = model(img=img_tokens, context=txt, t=t, pos=pos, mask=mask)
            if do_cfg:
                uncond = model(img=img_tokens, context=untxt, t=t, pos=unpos, mask=unmask)
                v_tokens = uncond + float(cfg_scale) * (cond - uncond)
            else:
                v_tokens = cond
        return unpatchify_latents(v_tokens.float(), lat_h, lat_w, patch)

    # 求解器在 FP32 空间积分，确保高阶采样器（ER-SDE / DPM++ 2M / Heun）数值稳定
    total_steps = len(sigmas) - 1
    if progress is not None:
        with torch.autocast(device_type=device.type, enabled=False):
            denoised = run_preview_solver(_predict_velocity, initial, sigmas, sampler, generator, progress)
    elif show_progress:
        from tqdm.auto import tqdm

        with tqdm(total=total_steps, desc="Sampling", leave=True) as bar:
            def _update_bar(current: int, _total: int) -> None:
                bar.update(current - bar.n)

            with torch.autocast(device_type=device.type, enabled=False):
                denoised = run_preview_solver(_predict_velocity, initial, sigmas, sampler, generator, _update_bar)
    else:
        with torch.autocast(device_type=device.type, enabled=False):
            denoised = run_preview_solver(_predict_velocity, initial, sigmas, sampler, generator, lambda _c, _t: None)
    return denoised.to(dtype=dtype)
