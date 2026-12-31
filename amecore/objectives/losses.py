"""Flow Matching noise perturbation and loss computation for ameCORE.

Supports:
- Flow Matching velocity target (``noise - latents``) and input perturbation
  noise (``ip_noise_gamma``, optional random strength)
- ``l2`` / ``l1`` / ``huber`` / ``smooth_l1`` with dynamic ``huber_schedule``
  (``exponential`` / ``constant`` / ``snr``)
- Loss weighting schemes (``uniform`` / ``sigma_sqrt`` / ``logit_normal`` /
  ``mode`` / ``cosmap``)
- Alpha Masked Loss and ``prior_loss_weight`` / per-sample ``loss_weights``
- Unreduced per-sample losses returned alongside the scalar mean loss for
  ``observer.py`` timestep buckets and ``RunController`` diagnostics
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F

from .timesteps import NUM_TRAIN_TIMESTEPS


@dataclass
class LossResult:
    """Loss computation bundle preserving both scalar and per-sample losses."""

    loss: torch.Tensor  # scalar loss for backward()
    per_sample_loss: torch.Tensor  # [B] weighted per-sample loss
    raw_per_sample_loss: torch.Tensor  # [B] per-sample loss before sample loss_weights (for RunController diagnostics)


def flow_matching_target(latents: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    """Standard Rectified Flow velocity target ``v = noise - latents``."""
    return noise - latents


def add_flow_matching_noise(
    latents: torch.Tensor,
    noise: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    ip_noise_gamma: float = 0.0,
    ip_noise_gamma_random_strength: bool = False,
) -> torch.Tensor:
    """Construct noisy latents ``(1 - sigma) * latents + sigma * noise`` with optional IP noise."""
    s = sigmas.to(device=latents.device, dtype=torch.float32)
    while s.ndim < latents.ndim:
        s = s.unsqueeze(-1)

    lat_f32 = latents.float()
    noise_f32 = noise.float()
    if ip_noise_gamma and float(ip_noise_gamma) > 0.0:
        xi = torch.randn_like(noise_f32)
        strength = (
            torch.rand(1, device=latents.device, dtype=torch.float32) * float(ip_noise_gamma)
            if ip_noise_gamma_random_strength
            else float(ip_noise_gamma)
        )
        noisy = (1.0 - s) * lat_f32 + s * (noise_f32 + strength * xi)
    else:
        noisy = (1.0 - s) * lat_f32 + s * noise_f32
    return noisy.to(dtype=latents.dtype)


def compute_loss_weighting(
    weighting_scheme: str,
    sigmas: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Compute SD3 / Flow Matching per-sample loss weighting from ``sigmas`` (0~1).

    Returns ``None`` when the scheme implies unit weighting (``uniform``,
    ``logit_normal``, ``mode``) to avoid redundant multiplications.
    """
    scheme = (weighting_scheme or "uniform").strip().lower()
    if scheme in ("uniform", "none", "logit_normal", "mode"):
        return None
    s = sigmas.float().clamp(min=1e-5, max=1.0)
    if scheme == "sigma_sqrt":
        return s.pow(-2.0)
    if scheme == "cosmap":
        bot = 1.0 - 2.0 * s + 2.0 * s.pow(2)
        return 2.0 / (math.pi * bot.clamp(min=1e-6))
    raise ValueError(f"Unsupported weighting_scheme / 不支持的损失加权方式: {weighting_scheme!r}")


def compute_huber_threshold(
    loss_type: str,
    timesteps_1000: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    huber_schedule: str = "snr",
    huber_c: float = 0.1,
    huber_scale: float = 1.0,
    num_train_timesteps: int = NUM_TRAIN_TIMESTEPS,
    alphas_cumprod: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Compute per-sample Huber / Smooth-L1 threshold ``c`` of shape ``[B]``."""
    if loss_type not in ("huber", "smooth_l1"):
        return None

    b_size = int(timesteps_1000.shape[0])
    device = timesteps_1000.device
    c = float(huber_c)
    scale = float(huber_scale)
    sched = (huber_schedule or "snr").strip().lower()

    if sched == "constant":
        return torch.full((b_size,), c * scale, device=device, dtype=torch.float32)

    if sched == "exponential":
        alpha = -math.log(max(c, 1e-12)) / float(num_train_timesteps)
        return torch.exp(-alpha * timesteps_1000.float()) * scale

    if sched == "snr":
        if alphas_cumprod is not None:
            idx = timesteps_1000.long().clamp(0, alphas_cumprod.shape[0] - 1).to(alphas_cumprod.device)
            ac = alphas_cumprod[idx].float().to(device)
            sigma_ratio = ((1.0 - ac) / ac.clamp(min=1e-8)).sqrt()
        else:
            # Rectified Flow / Flow Matching equivalent noise-to-signal ratio: sigma / (1 - sigma).
            s = sigmas.float().to(device).clamp(min=0.0, max=1.0 - 1e-6)
            sigma_ratio = s / (1.0 - s)
        return ((1.0 - c) / (1.0 + sigma_ratio).pow(2) + c) * scale

    raise ValueError(f"Unknown huber_schedule / 不支持的 Huber 调度方式: {huber_schedule!r}")


def elementwise_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    loss_type: str = "l2",
    huber_c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute unreduced elementwise loss matching ``sd-scripts`` formulas."""
    pred_f = pred.float()
    target_f = target.float()
    lt = (loss_type or "l2").strip().lower()

    if lt == "l2":
        return F.mse_loss(pred_f, target_f, reduction="none")
    if lt == "l1":
        return F.l1_loss(pred_f, target_f, reduction="none")
    if lt in ("huber", "smooth_l1"):
        if huber_c is None:
            raise ValueError(f"huber_c is required for loss_type={lt!r}")
        c = huber_c.to(device=pred_f.device, dtype=torch.float32).view(-1, *([1] * (pred_f.ndim - 1)))
        base = torch.sqrt((pred_f - target_f).pow(2) + c.pow(2)) - c
        return (2.0 * c * base) if lt == "huber" else (2.0 * base)
    raise ValueError(f"Unsupported loss_type / 不支持的损失类型: {loss_type!r}")


def apply_alpha_mask(loss: torch.Tensor, alpha_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Multiply spatial elementwise loss by a ``[0, 1]`` alpha mask (4D or 5D latents)."""
    if alpha_mask is None:
        return loss

    mask = alpha_mask.to(device=loss.device, dtype=loss.dtype)
    if mask.ndim == 3:
        mask = mask.unsqueeze(1)  # [B, 1, H, W]

    if loss.ndim == 5:
        # [B, C, F, H, W] -> interpolate 2D mask to [H, W], then broadcast over C and F
        if mask.ndim == 5:
            mask_2d = mask[:, :1, 0, :, :]
        else:
            mask_2d = mask
        if mask_2d.shape[-2:] != loss.shape[-2:]:
            mask_2d = F.interpolate(mask_2d, size=loss.shape[-2:], mode="area")
        mask = mask_2d.unsqueeze(2)
    elif loss.ndim == 4:
        if mask.shape[-2:] != loss.shape[-2:]:
            mask = F.interpolate(mask, size=loss.shape[-2:], mode="area")
    else:
        raise ValueError(f"Alpha masked loss expects 4D or 5D loss tensor, got shape {tuple(loss.shape)}")

    return loss * mask


def compute_training_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    timesteps_1000: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    loss_type: str = "l2",
    huber_schedule: str = "snr",
    huber_c: float = 0.1,
    huber_scale: float = 1.0,
    weighting_scheme: str = "uniform",
    alpha_mask: Optional[torch.Tensor] = None,
    weight_mask: Optional[torch.Tensor] = None,
    loss_weights: Optional[torch.Tensor] = None,
    is_reg: Optional[torch.Tensor] = None,
    prior_loss_weight: float = 1.0,
) -> LossResult:
    """Compute scalar and per-sample training losses in one clean pass."""
    huber_thresh = compute_huber_threshold(
        loss_type,
        timesteps_1000,
        sigmas,
        huber_schedule=huber_schedule,
        huber_c=huber_c,
        huber_scale=huber_scale,
    )
    loss = elementwise_loss(pred, target, loss_type=loss_type, huber_c=huber_thresh)

    if alpha_mask is not None:
        loss = apply_alpha_mask(loss, alpha_mask)

    if weight_mask is not None:
        wm = weight_mask.to(device=loss.device, dtype=loss.dtype)
        while wm.ndim < loss.ndim:
            wm = wm.unsqueeze(-1)
        loss = loss * wm

    weighting = compute_loss_weighting(weighting_scheme, sigmas)
    if weighting is not None:
        w = weighting.to(device=loss.device, dtype=loss.dtype)
        while w.ndim < loss.ndim:
            w = w.unsqueeze(-1)
        loss = loss * w

    reduce_dims = list(range(1, loss.ndim))
    raw_per_sample = loss.mean(dim=reduce_dims) if reduce_dims else loss

    per_sample = raw_per_sample
    if loss_weights is not None:
        per_sample = per_sample * loss_weights.to(device=per_sample.device, dtype=per_sample.dtype)
    elif is_reg is not None and float(prior_loss_weight) != 1.0:
        reg_mask = is_reg.to(device=per_sample.device, dtype=torch.bool)
        sample_w = torch.where(
            reg_mask,
            torch.full_like(per_sample, float(prior_loss_weight)),
            torch.ones_like(per_sample),
        )
        per_sample = per_sample * sample_w

    return LossResult(
        loss=per_sample.mean(),
        per_sample_loss=per_sample,
        raw_per_sample_loss=raw_per_sample,
    )


def compute_training_loss_from_config(
    cfg: Any,
    pred: torch.Tensor,
    target: torch.Tensor,
    timesteps_1000: torch.Tensor,
    sigmas: torch.Tensor,
    *,
    alpha_mask: Optional[torch.Tensor] = None,
    weight_mask: Optional[torch.Tensor] = None,
    loss_weights: Optional[torch.Tensor] = None,
    is_reg: Optional[torch.Tensor] = None,
) -> LossResult:
    """Convenience wrapper applying ``TrainConfig`` loss fields."""
    use_masked = bool(getattr(cfg, "alpha_mask", False) or getattr(cfg, "masked_loss", False))
    return compute_training_loss(
        pred,
        target,
        timesteps_1000,
        sigmas,
        loss_type=getattr(cfg, "loss_type", "l2") or "l2",
        huber_schedule=getattr(cfg, "huber_schedule", "snr") or "snr",
        huber_c=float(getattr(cfg, "huber_c", 0.1)),
        huber_scale=float(getattr(cfg, "huber_scale", 1.0)),
        weighting_scheme=getattr(cfg, "weighting_scheme", "uniform") or "uniform",
        alpha_mask=alpha_mask if use_masked else None,
        weight_mask=weight_mask,
        loss_weights=loss_weights,
        is_reg=is_reg,
        prior_loss_weight=float(getattr(cfg, "prior_loss_weight", 1.0)),
    )
