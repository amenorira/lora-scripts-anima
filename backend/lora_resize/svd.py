"""SVD, dynamic rank selection and factor reconstruction for linear and convolutional layers."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .common import DEFAULT_SVD_LOWRANK_NITER, SVD_METHODS, _import_torch, normalize_dynamic_method, validate_dynamic_param

if TYPE_CHECKING:
    import torch

MIN_SV = 1e-6

# ---------------------------------------------------------------------------
# Indexing & SVD math (exact parity with vendor/sd-scripts/networks/resize_lora.py)
# ---------------------------------------------------------------------------


def index_sv_cumulative(S: torch.Tensor, target: float) -> int:
    if len(S) == 0:
        return 0
    torch = _import_torch()
    s64 = S.to(torch.float64)
    cumsum = torch.cumsum(s64, dim=0)
    if float(cumsum[-1].item()) <= 0.0:
        return 0
    cumulative_sums = cumsum / cumsum[-1]
    index = int(torch.searchsorted(cumulative_sums, float(target)))
    return max(0, min(index, len(S) - 1))


def index_sv_fro(S: torch.Tensor, target: float) -> int:
    if len(S) == 0:
        return 0
    torch = _import_torch()
    s64 = S.to(torch.float64)
    max_sv = float(s64.max().item())
    if max_sv <= 0.0:
        return 0
    cumsum = torch.cumsum((s64 / max_sv).pow(2), dim=0)
    sum_S_squared = cumsum / cumsum[-1]
    index = int(torch.searchsorted(sum_S_squared, float(target) ** 2))
    return max(0, min(index, len(S) - 1))


def index_sv_ratio(S: torch.Tensor, target: float) -> int:
    if len(S) == 0:
        return 0
    torch = _import_torch()
    max_sv = S[0]
    min_sv = max_sv / target
    index = int(torch.sum(S > min_sv).item()) - 1
    return max(0, min(index, len(S) - 1))


def orthonormal_complement_rows(Vh: torch.Tensor, num_rows: int, seed: int = 0) -> torch.Tensor:
    """Return num_rows orthonormal rows orthogonal to the rows of Vh. Deterministic for a given seed."""
    torch = _import_torch()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    G = torch.randn(num_rows, Vh.shape[1], generator=generator, dtype=torch.float64)
    Vh64 = Vh.to("cpu", torch.float64)
    for _ in range(2):
        G = G - (G @ Vh64.T) @ Vh64
    Qc, _ = torch.linalg.qr(G.T)
    return Qc.T.to(Vh.device, Vh.dtype)


def svd_merged(
    lora_down: torch.Tensor,
    lora_up: torch.Tensor,
    lora_rank: int,
    device: str | torch.device | None,
    svd_lowrank_niter: int = DEFAULT_SVD_LOWRANK_NITER,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SVD of the materialized product lora_up @ lora_down."""
    torch = _import_torch()
    source_rank = int(lora_down.shape[0])
    lora_down = lora_down.to(device)
    lora_up = lora_up.to(device)

    weight = lora_up @ lora_down
    out_size, in_size = weight.size()
    del lora_up, lora_down

    min_dim = min(out_size, in_size)
    sample_rank = max(int(lora_rank), source_rank)
    q = min(2 * sample_rank, min_dim)
    if svd_lowrank_niter > 0 and out_size > 2048 and in_size > 2048 and q < min_dim:
        U, S, V = torch.svd_lowrank(weight, q=q, niter=svd_lowrank_niter)
        Vh = V.T
    else:
        U, S, Vh = torch.linalg.svd(weight, full_matrices=False)
    # Mathematically rank(lora_up @ lora_down) <= source_rank; zero out numerical
    # tail noise beyond source_rank while preserving thin SVD shape for rank-up padding.
    if len(S) > source_rank:
        S = S.clone()
        S[source_rank:] = 0.0
    return U, S, Vh


def svd_qr(
    lora_down: torch.Tensor,
    lora_up: torch.Tensor,
    lora_rank: int,
    device: str | torch.device | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact SVD of lora_up @ lora_down via QR decomposition without materializing the product."""
    torch = _import_torch()
    lora_down = lora_down.to(device)
    lora_up = lora_up.to(device)

    Q, R = torch.linalg.qr(lora_up)
    C = R @ lora_down
    U, S, Vh = torch.linalg.svd(C, full_matrices=False)
    U = Q @ U

    max_possible_rank = min(U.shape[0], Vh.shape[1])
    num_pad = min(lora_rank, max_possible_rank) - len(S)
    if num_pad > 0:
        U = torch.cat([U, U.new_zeros(U.shape[0], num_pad)], dim=1)
        S = torch.cat([S, S.new_zeros(num_pad)])
        Vh = torch.cat([Vh, orthonormal_complement_rows(Vh, num_pad)], dim=0)
    return U, S, Vh


def svd_lora(
    lora_down: torch.Tensor,
    lora_up: torch.Tensor,
    lora_rank: int,
    device: str | torch.device | None,
    svd_method: str = "qr",
    svd_lowrank_niter: int = DEFAULT_SVD_LOWRANK_NITER,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if svd_method == "qr":
        return svd_qr(lora_down, lora_up, lora_rank, device)
    if svd_method == "merged":
        return svd_merged(lora_down, lora_up, lora_rank, device, svd_lowrank_niter)
    raise ValueError(f"Unknown svd_method: {svd_method}, must be one of {SVD_METHODS}")


def rank_resize(
    S: torch.Tensor,
    rank: int,
    dynamic_method: str | None,
    dynamic_param: float | None,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Compute target rank, alpha, and retention metrics from singular values S."""
    torch = _import_torch()
    dynamic_method = normalize_dynamic_method(dynamic_method)
    if dynamic_method is not None:
        dynamic_param = validate_dynamic_param(dynamic_method, dynamic_param)

    if len(S) == 0:
        return {
            "new_rank": 1,
            "new_alpha": float(scale),
            "sum_retained": float("nan"),
            "fro_retained": float("nan"),
            "max_ratio": float("inf"),
            "zero_fallback": True,
        }

    max_rank = min(rank, len(S))
    if dynamic_method == "sv_ratio":
        new_rank = index_sv_ratio(S, float(dynamic_param)) + 1
    elif dynamic_method == "sv_cumulative":
        new_rank = index_sv_cumulative(S, float(dynamic_param)) + 1
    elif dynamic_method == "sv_fro":
        new_rank = index_sv_fro(S, float(dynamic_param)) + 1
    else:
        new_rank = rank

    zero_fallback = False
    if S[0] <= MIN_SV:
        new_rank = 1
        zero_fallback = True
    elif new_rank > max_rank:
        new_rank = max_rank
    new_rank = max(1, min(int(new_rank), len(S)))
    new_alpha = float(scale * new_rank)

    s_sum = float(torch.sum(torch.abs(S)).item())
    s_rank = float(torch.sum(torch.abs(S[:new_rank])).item())
    sum_retained = (s_rank / s_sum) if s_sum > 0.0 else float("nan")

    S_squared = S.pow(2)
    s_fro = float(torch.sqrt(torch.sum(S_squared)).item())
    s_red_fro = float(torch.sqrt(torch.sum(S_squared[:new_rank])).item())
    fro_retained = (s_red_fro / s_fro) if s_fro > 0.0 else float("nan")

    denom_sv = float(S[new_rank - 1].item())
    max_ratio = (float(S[0].item()) / denom_sv) if denom_sv > 0.0 else float("inf")

    return {
        "new_rank": new_rank,
        "new_alpha": new_alpha,
        "sum_retained": sum_retained,
        "fro_retained": fro_retained,
        "max_ratio": max_ratio,
        "zero_fallback": zero_fallback,
    }


def _rebalance_svd_factors(
    U_part: torch.Tensor,
    S_part: torch.Tensor,
    Vh_part: torch.Tensor,
    save_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Factor U_part * diag(S_part) * Vh_part, rebalancing only components that would overflow save_dtype."""
    torch = _import_torch()
    U_out = U_part * S_part
    if save_dtype is None or save_dtype == U_out.dtype or not save_dtype.is_floating_point:
        return U_out, Vh_part

    up_peak = U_out.abs().amax(dim=0)
    overflow = ~torch.isfinite(up_peak.to(save_dtype))
    if not overflow.any().item():
        return U_out, Vh_part

    # Equalize each overflowing pair's peaks without changing its product.
    # Take square roots before division to avoid overflowing the ratio in FP32.
    down_peak = Vh_part.abs().amax(dim=1)
    scale = torch.where(overflow, up_peak.sqrt() / down_peak.sqrt(), 1.0)
    return U_out / scale, Vh_part * scale[:, None]


def _extract_layer(
    down_2d: torch.Tensor,
    up_2d: torch.Tensor,
    down_out_shape: tuple[int, ...],
    up_out_shape: tuple[int, ...],
    lora_rank: int,
    dynamic_method: str | None,
    dynamic_param: float | None,
    device: str | torch.device | None,
    scale: float,
    svd_method: str,
    svd_lowrank_niter: int,
    save_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    U, S, Vh = svd_lora(down_2d, up_2d, lora_rank, device, svd_method, svd_lowrank_niter)
    param_dict = rank_resize(S, lora_rank, dynamic_method, dynamic_param, scale)
    target_rank = param_dict["new_rank"]

    U, Vh = _rebalance_svd_factors(U[:, :target_rank], S[:target_rank], Vh[:target_rank, :], save_dtype)

    param_dict["lora_down"] = Vh.reshape(target_rank, *down_out_shape).cpu()
    param_dict["lora_up"] = U.reshape(up_out_shape[0], target_rank, *up_out_shape[1:]).cpu()
    return param_dict


def extract_conv(
    lora_down: torch.Tensor,
    lora_up: torch.Tensor,
    lora_rank: int,
    dynamic_method: str | None,
    dynamic_param: float | None,
    device: str | torch.device | None,
    scale: float = 1.0,
    svd_method: str = "qr",
    svd_lowrank_niter: int = DEFAULT_SVD_LOWRANK_NITER,
    save_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    in_rank, in_size, kernel_size, k_ = lora_down.shape
    out_size, out_rank, up_k1, up_k2 = lora_up.shape
    if in_rank != out_rank:
        raise ValueError(f"rank {in_rank} {out_rank} mismatch")
    if in_rank <= 0 or in_size <= 0 or out_size <= 0 or kernel_size <= 0:
        raise ValueError(f"invalid non-positive conv shape: down={tuple(lora_down.shape)}, up={tuple(lora_up.shape)}")
    if kernel_size != k_:
        raise ValueError(f"kernel {kernel_size} {k_} mismatch")
    if up_k1 != 1 or up_k2 != 1:
        raise ValueError(f"unsupported lora_up kernel ({up_k1}, {up_k2}), expected (1, 1)")

    return _extract_layer(
        lora_down.reshape(in_rank, -1),
        lora_up.reshape(out_size, -1),
        (in_size, kernel_size, kernel_size),
        (out_size, 1, 1),
        lora_rank,
        dynamic_method,
        dynamic_param,
        device,
        scale,
        svd_method,
        svd_lowrank_niter,
        save_dtype=save_dtype,
    )


def extract_linear(
    lora_down: torch.Tensor,
    lora_up: torch.Tensor,
    lora_rank: int,
    dynamic_method: str | None,
    dynamic_param: float | None,
    device: str | torch.device | None,
    scale: float = 1.0,
    svd_method: str = "qr",
    svd_lowrank_niter: int = DEFAULT_SVD_LOWRANK_NITER,
    save_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    in_rank, in_size = lora_down.shape
    out_size, out_rank = lora_up.shape
    if in_rank != out_rank:
        raise ValueError(f"rank {in_rank} {out_rank} mismatch")
    if in_rank <= 0 or in_size <= 0 or out_size <= 0:
        raise ValueError(f"invalid non-positive linear shape: down={tuple(lora_down.shape)}, up={tuple(lora_up.shape)}")

    return _extract_layer(
        lora_down,
        lora_up,
        (in_size,),
        (out_size,),
        lora_rank,
        dynamic_method,
        dynamic_param,
        device,
        scale,
        svd_method,
        svd_lowrank_niter,
        save_dtype=save_dtype,
    )
