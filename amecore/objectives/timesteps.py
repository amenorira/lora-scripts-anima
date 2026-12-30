"""Unified 0~1000 timestep sampling and sigma schedules for ameCORE.

All sampling modes output ``timesteps`` on the canonical ``[0, 1000]`` scale
and matching ``sigmas`` on ``[0, 1]`` in float32, decoupling objective sampling
from individual model plugins.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

NUM_TRAIN_TIMESTEPS = 1000

SUPPORTED_TIMESTEP_SAMPLING = frozenset(
    {
        "uniform",
        "sigmoid",
        "sigma",
        "shift",
        "flux_shift",
        "krea2_shift",
        "truncated_logit_normal",
        "logsnr",
    }
)

_SHIFT_AWARE_MODES = frozenset({"sigma", "shift", "truncated_logit_normal"})
_OFFSET_AWARE_MODES = frozenset({"sigmoid", "shift", "flux_shift", "krea2_shift", "truncated_logit_normal", "logsnr"})


@dataclass
class TimestepSample:
    """Output of a single timestep-sampling call."""

    timesteps: torch.Tensor  # [B] float32 in [0, 1000]
    sigmas: torch.Tensor  # [B] float32 in [0, 1]


def linear_mu(seq_len: float, x1: float = 256.0, y1: float = 0.5, x2: float = 4096.0, y2: float = 1.15) -> float:
    """Linearly interpolate resolution-aware flow shift ``mu`` between ``(x1, y1)`` and ``(x2, y2)``."""
    slope = (y2 - y1) / (x2 - x1)
    intercept = y1 - slope * x1
    return slope * float(seq_len) + intercept


def krea2_mu(latent_h: int, latent_w: int, patch: int = 2) -> float:
    """Krea 2 resolution-aware ``mu`` (linear 256 -> 1280 px at 16x compression: x1=256, x2=6400)."""
    packed_tokens = max(1, (latent_h // patch) * (latent_w // patch))
    return linear_mu(packed_tokens, x1=256.0, y1=0.5, x2=6400.0, y2=1.15)


def flux_mu(latent_h: int, latent_w: int, patch: int = 2) -> float:
    """FLUX.1 resolution-aware ``mu`` (x1=256, x2=4096, y1=0.5, y2=1.15)."""
    packed_tokens = max(1, (latent_h // patch) * (latent_w // patch))
    return linear_mu(packed_tokens, x1=256.0, y1=0.5, x2=4096.0, y2=1.15)


def time_shift(mu: float, t: torch.Tensor, sigma_exp: float = 1.0) -> torch.Tensor:
    """Apply exponential time shift ``exp(mu) / (exp(mu) + (1/t - 1)^sigma_exp)``."""
    if sigma_exp == 1.0:
        shift = math.exp(mu)
        return (t * shift) / (1.0 + (shift - 1.0) * t)
    exp_mu = math.exp(mu)
    t_clamped = t.clamp(min=1e-7, max=1.0 - 1e-7)
    return exp_mu / (exp_mu + (1.0 / t_clamped - 1.0) ** sigma_exp)


def build_flow_match_sigma_grid(
    num_train_timesteps: int = NUM_TRAIN_TIMESTEPS,
    shift: float = 1.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Descending sigma grid matching ``FlowMatchEulerDiscreteScheduler`` (index 0 -> sigma=1.0)."""
    steps = torch.linspace(float(num_train_timesteps), 1.0, num_train_timesteps, dtype=torch.float32, device=device)
    sigmas = steps / float(num_train_timesteps)
    if shift != 1.0:
        sigmas = (shift * sigmas) / (1.0 + (shift - 1.0) * sigmas)
    return sigmas


def compute_density_for_timestep_sampling(
    weighting_scheme: str,
    batch_size: int,
    *,
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    mode_scale: float = 1.29,
    logit_offset: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """SD3-style density sampling returning ``u`` in ``[0, 1)``."""
    if weighting_scheme == "logit_normal":
        u = torch.normal(mean=float(logit_mean), std=float(logit_std), size=(batch_size,), device=device)
        if logit_offset is not None:
            u = u + logit_offset.to(device=u.device, dtype=u.dtype)
        u = torch.sigmoid(u)
    elif weighting_scheme == "mode":
        u = torch.rand(size=(batch_size,), device=device)
        u = 1.0 - u - float(mode_scale) * (torch.cos(math.pi * u / 2.0) ** 2 - 1.0 + u)
    else:
        u = torch.rand(size=(batch_size,), device=device)
    return u.clamp(0.0, 1.0 - 1e-7)


def sample_truncated_logit_normal_indices(
    batch_size: int,
    num_timesteps: int,
    logit_mean: float,
    logit_std: float,
    cutoff: float,
    uniform_ratio: float,
    logit_offset: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """MOSS-Image inverse-CDF truncated logit-normal index sampler on descending grid."""
    if not (0.0 < cutoff <= 1.0):
        raise ValueError(f"timestep_cutoff must be in (0, 1], got {cutoff}")
    if not (0.0 <= uniform_ratio <= 1.0):
        raise ValueError(f"timestep_uniform_ratio must be in [0, 1], got {uniform_ratio}")

    mean = torch.full((batch_size,), float(logit_mean), dtype=torch.float64)
    if logit_offset is not None:
        mean = mean + logit_offset.detach().to(device="cpu", dtype=torch.float64)
    std = float(logit_std)

    if cutoff < 1.0:
        z_lo = -math.log(cutoff / (1.0 - cutoff))
        p_lo = torch.special.ndtr((z_lo - mean) / std)
    else:
        p_lo = torch.zeros_like(mean)
    p = p_lo + torch.rand(batch_size, dtype=torch.float64) * (1.0 - p_lo)
    z = mean + std * torch.special.ndtri(p.clamp(max=1.0 - 1e-12))

    s = torch.sigmoid(-z) / cutoff  # (0, 1]
    indices = (num_timesteps - torch.ceil(s * num_timesteps).long()).clamp(0, num_timesteps - 1)

    if uniform_ratio > 0.0:
        use_uniform = torch.rand(batch_size) < uniform_ratio
        indices = torch.where(use_uniform, torch.randint(0, num_timesteps, (batch_size,)), indices)

    return indices.to(device=device) if device is not None else indices


def timestep_sampling_uses_offset(timestep_sampling: str, weighting_scheme: str = "uniform") -> bool:
    """Return True when ``subset_timestep_offsets`` affects the active sampling mode."""
    if timestep_sampling in _OFFSET_AWARE_MODES:
        return True
    return timestep_sampling == "sigma" and weighting_scheme == "logit_normal"


def _draw_raw_sigmas(
    batch_size: int,
    *,
    timestep_sampling: str,
    device: torch.device,
    latent_hw: tuple[int, int],
    sigmoid_scale: float,
    discrete_flow_shift: float,
    weighting_scheme: str,
    logit_mean: float,
    logit_std: float,
    mode_scale: float,
    timestep_cutoff: float,
    timestep_uniform_ratio: float,
    timestep_offset: Optional[torch.Tensor],
    num_train_timesteps: int,
    sigma_grid: Optional[torch.Tensor],
) -> torch.Tensor:
    """Draw raw ``sigmas`` in ``[0, 1]`` (float32) before min/max timestep bounding."""
    if timestep_sampling == "uniform":
        return torch.rand((batch_size,), device=device, dtype=torch.float32)

    if timestep_sampling == "sigmoid":
        r = torch.randn((batch_size,), device=device, dtype=torch.float32)
        if timestep_offset is not None:
            r = r + timestep_offset.to(device=device, dtype=torch.float32)
        return torch.sigmoid(float(sigmoid_scale) * r)

    if timestep_sampling in ("shift", "flux_shift", "krea2_shift"):
        r = torch.randn((batch_size,), device=device, dtype=torch.float32)
        if timestep_offset is not None:
            r = r + timestep_offset.to(device=device, dtype=torch.float32)
        s = torch.sigmoid(float(sigmoid_scale) * r)
        if timestep_sampling == "shift":
            shift = float(discrete_flow_shift)
            return (s * shift) / (1.0 + (shift - 1.0) * s)
        h, w = latent_hw
        mu = krea2_mu(h, w) if timestep_sampling == "krea2_shift" else flux_mu(h, w)
        return time_shift(mu, s)

    if timestep_sampling == "logsnr":
        logsnr = torch.normal(mean=float(logit_mean), std=float(logit_std), size=(batch_size,), device=device)
        if timestep_offset is not None:
            # Positive offset shifts toward higher noise (larger sigma => smaller logsnr).
            logsnr = logsnr - 2.0 * timestep_offset.to(device=device, dtype=torch.float32)
        return torch.sigmoid(-logsnr / 2.0)

    if timestep_sampling == "truncated_logit_normal":
        assert sigma_grid is not None
        logit_offset = None if timestep_offset is None else -timestep_offset
        indices = sample_truncated_logit_normal_indices(
            batch_size=batch_size,
            num_timesteps=num_train_timesteps,
            logit_mean=logit_mean,
            logit_std=logit_std,
            cutoff=timestep_cutoff,
            uniform_ratio=timestep_uniform_ratio,
            logit_offset=logit_offset,
            device=device,
        )
        return sigma_grid[indices]

    if timestep_sampling == "sigma":
        assert sigma_grid is not None
        logit_offset = None
        if timestep_offset is not None and weighting_scheme == "logit_normal":
            logit_offset = -timestep_offset.detach().to(device=device, dtype=torch.float32)
        u = compute_density_for_timestep_sampling(
            weighting_scheme=weighting_scheme,
            batch_size=batch_size,
            logit_mean=logit_mean,
            logit_std=logit_std,
            mode_scale=mode_scale,
            logit_offset=logit_offset,
            device=device,
        )
        indices = (u * num_train_timesteps).long().clamp(0, num_train_timesteps - 1)
        return sigma_grid[indices]

    raise ValueError(
        f"Unsupported timestep_sampling / 不支持的时间步采样模式: {timestep_sampling!r}. "
        f"Expected one of {sorted(SUPPORTED_TIMESTEP_SAMPLING)}"
    )


def sample_timesteps(
    batch_size: int,
    *,
    device: torch.device,
    latent_hw: tuple[int, int] = (128, 128),
    timestep_sampling: str = "sigmoid",
    sigmoid_scale: float = 1.0,
    discrete_flow_shift: float = 1.0,
    weighting_scheme: str = "uniform",
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
    mode_scale: float = 1.29,
    timestep_cutoff: float = 1.0,
    timestep_uniform_ratio: float = 0.0,
    min_timestep: Optional[float] = None,
    max_timestep: Optional[float] = None,
    preserve_distribution_shape: bool = False,
    timestep_offset: Optional[torch.Tensor] = None,
    num_train_timesteps: int = NUM_TRAIN_TIMESTEPS,
    max_rejection_loops: int = 1000,
) -> TimestepSample:
    """Sample canonical ``0~1000`` timesteps and matching ``0~1`` sigmas.

    When ``min_timestep`` / ``max_timestep`` restrict the sampling range:
    - ``preserve_distribution_shape=False`` rescales ``sigmas`` linearly from
      ``[0, 1]`` into ``[t_min, t_max]`` (or restricts the discrete grid index
      window for ``sigma`` mode).
    - ``preserve_distribution_shape=True`` performs vectorized rejection
      sampling per sample slot so the conditional density inside ``[t_min, t_max]``
      strictly preserves the original distribution shape (including per-sample
      ``timestep_offset``).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if timestep_sampling not in SUPPORTED_TIMESTEP_SAMPLING:
        raise ValueError(
            f"Unsupported timestep_sampling / 不支持的时间步采样模式: {timestep_sampling!r}"
        )

    t_min_val = 0.0 if min_timestep is None else float(min_timestep)
    t_max_val = float(num_train_timesteps) if max_timestep is None else float(max_timestep)
    if not (0.0 <= t_min_val <= t_max_val <= float(num_train_timesteps)):
        raise ValueError(
            f"Invalid timestep range [{t_min_val}, {t_max_val}] for num_train_timesteps={num_train_timesteps}"
        )

    s_min = t_min_val / float(num_train_timesteps)
    s_max = t_max_val / float(num_train_timesteps)
    has_bounds = (min_timestep is not None and t_min_val > 0.0) or (
        max_timestep is not None and t_max_val < float(num_train_timesteps)
    )

    sigma_grid = (
        build_flow_match_sigma_grid(num_train_timesteps, discrete_flow_shift, device=device)
        if timestep_sampling in ("sigma", "truncated_logit_normal")
        else None
    )

    draw_kwargs = dict(
        timestep_sampling=timestep_sampling,
        device=device,
        latent_hw=latent_hw,
        sigmoid_scale=sigmoid_scale,
        discrete_flow_shift=discrete_flow_shift,
        weighting_scheme=weighting_scheme,
        logit_mean=logit_mean,
        logit_std=logit_std,
        mode_scale=mode_scale,
        timestep_cutoff=timestep_cutoff,
        timestep_uniform_ratio=timestep_uniform_ratio,
        num_train_timesteps=num_train_timesteps,
        sigma_grid=sigma_grid,
    )

    offset_tensor: Optional[torch.Tensor] = None
    if timestep_offset is not None:
        offset_tensor = timestep_offset.to(device=device, dtype=torch.float32)
        if offset_tensor.ndim == 0:
            offset_tensor = offset_tensor.expand(batch_size)
        elif offset_tensor.shape[0] != batch_size:
            raise ValueError(f"timestep_offset length {offset_tensor.shape[0]} != batch_size {batch_size}")

    if not has_bounds:
        sigmas = _draw_raw_sigmas(batch_size, timestep_offset=offset_tensor, **draw_kwargs)
    elif t_min_val == t_max_val:
        sigmas = torch.full((batch_size,), s_min, device=device, dtype=torch.float32)
    elif not preserve_distribution_shape:
        raw = _draw_raw_sigmas(batch_size, timestep_offset=offset_tensor, **draw_kwargs)
        sigmas = raw * (s_max - s_min) + s_min
    else:
        # Vectorized slot-wise rejection sampling preserves both distribution shape and per-sample offsets.
        sigmas = torch.empty((batch_size,), device=device, dtype=torch.float32)
        pending = torch.arange(batch_size, device=device)
        for _ in range(max_rejection_loops):
            if pending.numel() == 0:
                break
            sub_offset = offset_tensor[pending] if offset_tensor is not None else None
            cand = _draw_raw_sigmas(int(pending.numel()), timestep_offset=sub_offset, **draw_kwargs)
            accept = (cand >= s_min) & (cand <= s_max)
            if accept.any():
                sigmas[pending[accept]] = cand[accept]
                pending = pending[~accept]
        if pending.numel() > 0:
            logger.warning(
                f"preserve_distribution_shape: fell back to clamping for {pending.numel()} samples after "
                f"{max_rejection_loops} rejection rounds in [{t_min_val:g}, {t_max_val:g}] / "
                f"拒绝采样在 {max_rejection_loops} 轮后仍有 {pending.numel()} 个样本未命中区间，已回退截断"
            )
            sub_offset = offset_tensor[pending] if offset_tensor is not None else None
            fallback = _draw_raw_sigmas(int(pending.numel()), timestep_offset=sub_offset, **draw_kwargs)
            sigmas[pending] = fallback.clamp(min=s_min, max=s_max)

    sigmas = sigmas.to(dtype=torch.float32)
    timesteps = (sigmas * float(num_train_timesteps)).clamp(0.0, float(num_train_timesteps))
    return TimestepSample(timesteps=timesteps, sigmas=sigmas)


def sample_timesteps_from_config(
    cfg: Any,
    latents: torch.Tensor,
    *,
    timestep_offset: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> TimestepSample:
    """Convenience wrapper extracting timestep hyperparameters from ``TrainConfig``."""
    target_device = device if device is not None else latents.device
    h, w = int(latents.shape[-2]), int(latents.shape[-1])
    return sample_timesteps(
        batch_size=int(latents.shape[0]),
        device=target_device,
        latent_hw=(h, w),
        timestep_sampling=getattr(cfg, "timestep_sampling", "sigmoid") or "sigmoid",
        sigmoid_scale=float(getattr(cfg, "sigmoid_scale", 1.0)),
        discrete_flow_shift=float(getattr(cfg, "discrete_flow_shift", 1.0)),
        weighting_scheme=getattr(cfg, "weighting_scheme", "uniform") or "uniform",
        logit_mean=float(getattr(cfg, "logit_mean", 0.0)),
        logit_std=float(getattr(cfg, "logit_std", 1.0)),
        mode_scale=float(getattr(cfg, "mode_scale", 1.29)),
        timestep_cutoff=float(getattr(cfg, "timestep_cutoff", 1.0)),
        timestep_uniform_ratio=float(getattr(cfg, "timestep_uniform_ratio", 0.0)),
        min_timestep=getattr(cfg, "min_timestep", None),
        max_timestep=getattr(cfg, "max_timestep", None),
        preserve_distribution_shape=bool(getattr(cfg, "preserve_distribution_shape", False)),
        timestep_offset=timestep_offset,
    )


def describe_timestep_sampling(cfg: Any) -> str:
    """Concise summary line of active timestep sampling settings for startup logs."""
    mode = getattr(cfg, "timestep_sampling", "sigmoid") or "sigmoid"
    parts = [f"timestep_sampling={mode}"]
    shift = getattr(cfg, "discrete_flow_shift", 1.0)
    if mode in _SHIFT_AWARE_MODES:
        parts.append(f"discrete_flow_shift={shift} (applied)")
    if mode in ("sigmoid", "shift", "flux_shift", "krea2_shift"):
        parts.append(f"sigmoid_scale={getattr(cfg, 'sigmoid_scale', 1.0)}")
    if mode == "sigma":
        ws = getattr(cfg, "weighting_scheme", "uniform")
        parts.append(f"weighting_scheme={ws}")
        if ws == "logit_normal":
            parts.append(f"logit_mean={getattr(cfg, 'logit_mean', 0.0)}, logit_std={getattr(cfg, 'logit_std', 1.0)}")
    if mode in ("truncated_logit_normal", "logsnr"):
        parts.append(f"logit_mean={getattr(cfg, 'logit_mean', 0.0)}, logit_std={getattr(cfg, 'logit_std', 1.0)}")
    if mode == "truncated_logit_normal":
        parts.append(
            f"cutoff={getattr(cfg, 'timestep_cutoff', 1.0)}, uniform_ratio={getattr(cfg, 'timestep_uniform_ratio', 0.0)}"
        )
    min_t = getattr(cfg, "min_timestep", None)
    max_t = getattr(cfg, "max_timestep", None)
    if min_t is not None or max_t is not None:
        parts.append(
            f"range=[{0 if min_t is None else min_t}, {NUM_TRAIN_TIMESTEPS if max_t is None else max_t}], "
            f"preserve_shape={bool(getattr(cfg, 'preserve_distribution_shape', False))}"
        )
    return ", ".join(parts)
