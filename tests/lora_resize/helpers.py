from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file


def _make_synthetic_lora(
    path: Path,
    *,
    rank: int = 16,
    dtype: torch.dtype = torch.float32,
    include_conv: bool = True,
    include_zero: bool = True,
    include_unsupported: bool = False,
    include_tucker_locon: bool = False,
    include_int_tensors: bool = False,
    include_all_formats: bool = False,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Create a realistic synthetic LoRA file with controlled singular value decay."""
    torch.manual_seed(42)
    sd: dict[str, torch.Tensor] = {}

    def _add_linear(prefix: str, down_tok: str, up_tok: str, w_suf: str, in_d: int, out_d: int, r: int, alpha: float | None):
        u_raw = torch.randn(out_d, r, dtype=torch.float32)
        v_raw = torch.randn(in_d, r, dtype=torch.float32)
        q_u, _ = torch.linalg.qr(u_raw)
        q_v, _ = torch.linalg.qr(v_raw)
        sigmas = torch.tensor([0.7**i for i in range(r)], dtype=torch.float32)
        down = q_v.T.contiguous().to(dtype)
        up = (q_u * sigmas).contiguous().to(dtype)
        sd[f"{prefix}.{down_tok}{w_suf}"] = down
        sd[f"{prefix}.{up_tok}{w_suf}"] = up
        if alpha is not None:
            sd[f"{prefix}.alpha"] = torch.tensor(alpha, dtype=dtype)

    _add_linear("lora_unet_blocks_0_self_attn_q_proj", "lora_down", "lora_up", ".weight", 64, 64, rank, float(rank))
    _add_linear("lora_unet_blocks_0_mlp_fc1", "lora_down", "lora_up", ".weight", 64, 96, rank, float(rank) / 2.0)

    if include_all_formats:
        _add_linear("base_model.model.blocks.1.cross_attn.k_proj", "lora_A", "lora_B", ".weight", 48, 48, rank, float(rank))
        _add_linear("control_blocks.2.proj", "down", "up", "", 32, 32, rank, None)

    if include_conv:
        u_raw = torch.randn(32, rank, dtype=torch.float32)
        v_raw = torch.randn(16 * 3 * 3, rank, dtype=torch.float32)
        q_u, _ = torch.linalg.qr(u_raw)
        q_v, _ = torch.linalg.qr(v_raw)
        sigmas = torch.tensor([0.75**i for i in range(rank)], dtype=torch.float32)
        sd["lora_unet_conv_in.lora_down.weight"] = q_v.T.reshape(rank, 16, 3, 3).contiguous().to(dtype)
        sd["lora_unet_conv_in.lora_up.weight"] = (q_u * sigmas).reshape(32, rank, 1, 1).contiguous().to(dtype)
        sd["lora_unet_conv_in.alpha"] = torch.tensor(float(rank), dtype=dtype)

    if include_zero:
        sd["lora_te_layers_0_zero.lora_down.weight"] = torch.zeros(rank, 32, dtype=dtype)
        sd["lora_te_layers_0_zero.lora_up.weight"] = torch.zeros(32, rank, dtype=dtype)
        sd["lora_te_layers_0_zero.alpha"] = torch.tensor(float(rank), dtype=dtype)

    if include_unsupported:
        # Attach dora_scale to a dedicated DoRA block so standard blocks stay distinct
        _add_linear("lora_unet_blocks_9_dora_proj", "lora_down", "lora_up", ".weight", 64, 64, rank, float(rank))
        sd["lora_unet_blocks_9_dora_proj.dora_scale"] = torch.ones(64, dtype=dtype)
        sd["lycoris_block_0.hada_w1_a"] = torch.randn(32, 4, dtype=dtype)
        sd["lycoris_block_1.lokr_w1"] = torch.randn(8, 8, dtype=dtype)

    if include_tucker_locon:
        sd["lora_unet_tucker_conv.lora_down.weight"] = torch.randn(rank, 16, 1, 1, dtype=dtype)
        sd["lora_unet_tucker_conv.lora_mid.weight"] = torch.randn(rank, rank, 3, 3, dtype=dtype)
        sd["lora_unet_tucker_conv.lora_up.weight"] = torch.randn(32, rank, 1, 1, dtype=dtype)
        sd["lora_unet_tucker_conv.alpha"] = torch.tensor(float(rank), dtype=dtype)

    if include_int_tensors:
        sd["aux_step_counter"] = torch.tensor([12345], dtype=torch.int64)
        sd["aux_flags"] = torch.tensor([1, 0, 255], dtype=torch.uint8)

    if path.suffix.lower() == ".safetensors":
        save_file(sd, str(path), metadata=metadata or {"ss_training_comment": "initial comment", "ss_network_dim": str(rank)})
    else:
        torch.save(sd, str(path))
    return path
