"""Krea 2 (K2) ModelPlugin 实现与架构注册（`arch = "krea2"`）。

严格遵守轻量导入原则：模块顶层不触发 `library.*` 重型导入，所有策略与编解码依赖按需懒加载。
"""
from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from amecore.bridge import sd_runtime
from amecore.models.base import (
    LossOutput,
    ModelPlugin,
    ModelSpec,
    QuantScope,
    SampleContext,
    TargetSpec,
)
from amecore.models.registry import register_model

if TYPE_CHECKING:
    from amecore.config import TrainConfig
    from amecore.data.protocol import Batch, StrategyBundle

logger = logging.getLogger(__name__)

# ── Krea 2 精准 Linear 目标层选择（同时服务原生 LoRA 与 lycoris.kohya preset）──

KREA2_TARGET_MODES: tuple[str, ...] = ("all", "blocks", "attention", "custom")

_BLOCK_PROJECTIONS: tuple[str, ...] = (
    "attn.wq",
    "attn.wk",
    "attn.wv",
    "attn.wo",
    "attn.gate",
    "mlp.gate",
    "mlp.up",
    "mlp.down",
)

_EXTRA_LINEAR_NAMES: tuple[str, ...] = (
    "first",
    "last.linear",
    "tmlp.0",
    "tmlp.2",
    "txtmlp.1",
    "txtmlp.3",
    "tproj.1",
    "txtfusion.projector",
)


def krea2_linear_target_names(num_layers: int = 28) -> tuple[str, ...]:
    """返回标准 Krea 2 SingleStreamDiT 全部 Linear 名称（默认 28 层 = 264 个 Linear）。"""
    return tuple(
        [f"blocks.{i}.{suffix}" for i in range(num_layers) for suffix in _BLOCK_PROJECTIONS]
        + [
            f"txtfusion.{group}.{i}.{suffix}"
            for group in ("layerwise_blocks", "refiner_blocks")
            for i in range(2)
            for suffix in _BLOCK_PROJECTIONS
        ]
        + list(_EXTRA_LINEAR_NAMES)
    )


def _collect_dit_linear_names(dit: nn.Module) -> tuple[str, ...]:
    """从已实例化的 DiT（包括单元测试小模型）动态收集全部 Linear 模块路径。"""
    names: list[str] = []
    seen: set[str] = set()
    for raw_name, module in dit.named_modules():
        if not raw_name or hasattr(module, "_orig_mod"):
            continue
        if not isinstance(module, nn.Linear):
            continue
        clean = ".".join(part for part in raw_name.split(".") if part != "_orig_mod")
        if clean not in seen:
            seen.add(clean)
            names.append(clean)
    return tuple(names)


def _split_regex_lines(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        items = [str(item).strip() for item in value]
    else:
        items = [line.strip() for line in str(value).splitlines()]
    return [item for item in items if item]


def select_krea2_targets(
    mode: str = "all",
    *,
    include: Any = None,
    exclude: Any = None,
    all_names: Optional[Sequence[str]] = None,
) -> tuple[str, ...]:
    """按 4 档 `krea_target_mode` 返回精确 Linear 名称列表。

    - `all`（默认）：全部 264 层（224 主干 + 32 文本融合 + 8 头尾/投影）
    - `blocks`：主干 28 个 block 的全部 Attention + SwiGLU MLP（224 层）
    - `attention`：主干 28 个 block 的全部 Attention 投影（140 层）
    - `custom`：按 `include` / `exclude` 正则精确筛选（支持 `fullmatch`）
    """
    names = tuple(all_names) if all_names is not None else krea2_linear_target_names()
    norm_mode = (mode or "all").strip().lower()
    if norm_mode == "all":
        return names
    if norm_mode == "blocks":
        return tuple(name for name in names if name.startswith("blocks."))
    if norm_mode == "attention":
        return tuple(name for name in names if name.startswith("blocks.") and ".attn." in name)
    if norm_mode == "custom":
        include_patterns = _split_regex_lines(include) or [".*"]
        exclude_patterns = _split_regex_lines(exclude)
        inc_res = [re.compile(pat) for pat in include_patterns]
        exc_res = [re.compile(pat) for pat in exclude_patterns]
        return tuple(
            name
            for name in names
            if any(p.fullmatch(name) for p in inc_res) and not any(p.fullmatch(name) for p in exc_res)
        )
    raise ValueError(
        f"Unsupported krea_target_mode: {mode!r}; expected one of {KREA2_TARGET_MODES} / "
        f"不支持的 krea_target_mode 取值: {mode!r}"
    )


def build_krea2_lycoris_preset(selected_names: Sequence[str]) -> dict[str, Any]:
    """构造 `lycoris.kohya` 精确 preset 字典（覆盖全部目标 Linear，含 8 个头尾/投影层）。"""
    return {
        "enable_conv": False,
        "unet_target_module": [],
        "unet_target_name": [f"^{re.escape(name)}$" for name in selected_names],
        "text_encoder_target_module": [],
        "text_encoder_target_name": [],
        "module_algo_map": {},
        "name_algo_map": {},
        "exclude_name": [],
        "use_fnmatch": False,
    }


_DIT_KEY_PREFIXES: tuple[str, ...] = ("model.diffusion_model.", "diffusion_model.")


def _strip_dit_prefix(mapping: dict[str, Any]) -> dict[str, Any]:
    """兼容带 `model.diffusion_model.` 或 `diffusion_model.` 前缀的 checkpoint 与 groupsize 映射。"""
    if not mapping or not any(k.startswith(_DIT_KEY_PREFIXES) for k in mapping):
        return mapping
    stripped: dict[str, Any] = {}
    for key, value in mapping.items():
        new_key = key
        for prefix in _DIT_KEY_PREFIXES:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix) :]
                break
        stripped[new_key] = value
    return stripped


# ── Krea 2 ModelPlugin ────────────────────────────────────────


KREA2_QUANT_SCOPE = QuantScope(
    target_keys=("blocks.",),
    exclude_keys=(
        "first",
        "last.linear",
        "tmlp",
        "tproj",
        "txtmlp",
        "txtfusion",
        "mod.",
        "norm",
    ),
    convrot_groupsizes=(256, 64),
    fp8_quantization_mode="block",
    fp8_block_size=64,
    target_all=False,
)


@register_model("krea2")
class Krea2ModelPlugin(ModelPlugin):
    """Krea 2 (K2) 单流 MMDiT 模型插件。"""

    spec = ModelSpec(
        arch="krea2",
        display_name="Krea 2",
        reso_step=16,
        latent_channels=16,
        latent_downsample=8,
        cache_suffixes=("_krea2.npz", "_krea2_te.npz"),
        supports_fp8=True,
        supports_convrot=True,
        supports_text_encoder_training=False,
        supports_block_swap=True,
        modelspec_arch="Krea-2/lora",
        modelspec_impl="https://github.com/krea-ai/krea-2",
        prediction_type="flow_matching",
        default_timestep_sampling="krea2_shift",
        default_sample_steps=28,
        default_sample_cfg=4.5,
        default_sample_flow_shift=None,
    )

    def __init__(self) -> None:
        self._dit_convrot_int8: bool = False
        self._dit_fp8_scaled: bool = False
        self._dit_prequant_convrot: bool = False

    def validate_config(self, cfg: "TrainConfig") -> None:
        """校验 Krea 2 专属配置约束。"""
        if cfg.network_train_text_encoder_only or not cfg.network_train_unet_only:
            raise ValueError(
                "Krea 2 keeps Qwen3-VL text encoder frozen; set network_train_unet_only=True / "
                "Krea 2 锁定冻结文本编码器，请保持 network_train_unet_only=True"
            )
        if cfg.fp8_base and not cfg.fp8_scaled:
            raise ValueError(
                "Krea 2 FP8 requires fp8_scaled=True (plain fp8_base breaks norms/modulation) / "
                "Krea 2 使用 FP8 时必须同时开启 fp8_scaled"
            )
        if cfg.convrot_int8 and (cfg.fp8_base or cfg.fp8_scaled):
            raise ValueError(
                "convrot_int8 and fp8_scaled are mutually exclusive / "
                "convrot_int8 与 fp8_scaled 互斥，请仅启用一种量化方式"
            )
        if cfg.convrot_int8_bwd == "int8" and not sd_runtime.has_triton():
            raise ValueError(
                "convrot_int8_bwd='int8' requires triton (triton-windows on Windows) / "
                "convrot_int8_bwd='int8' 需要安装 triton（Windows 下为 triton-windows）"
            )
        if (cfg.blocks_to_swap or 0) > 0:
            if cfg.cpu_offload_checkpointing or cfg.unsloth_offload_checkpointing:
                raise ValueError(
                    "blocks_to_swap cannot be combined with cpu_offload_checkpointing or unsloth_offload_checkpointing / "
                    "块交换（blocks_to_swap）不能与 CPU/Unsloth 激活卸载同时开启"
                )
        if cfg.cpu_offload_checkpointing and cfg.unsloth_offload_checkpointing:
            raise ValueError(
                "cpu_offload_checkpointing and unsloth_offload_checkpointing are mutually exclusive / "
                "CPU 激活卸载与 Unsloth 激活卸载互斥"
            )

        selected = select_krea2_targets(
            cfg.krea_target_mode,
            include=cfg.krea_target_include,
            exclude=cfg.krea_target_exclude,
        )
        if not selected:
            raise ValueError(
                "krea_target_mode='custom' matched 0 Krea 2 Linear layers / "
                "自定义目标层正则未匹配到任何 Krea 2 Linear 层"
            )

    # ── 1. 懒加载生命周期 ──

    def load_vae(self, cfg: "TrainConfig", device: torch.device) -> nn.Module:
        if not cfg.vae:
            raise ValueError("Krea 2 requires `vae` (Qwen-Image VAE checkpoint) / Krea 2 必须配置 Qwen-Image VAE 路径")
        vae = sd_runtime.load_qwen_image_vae(
            cfg.vae,
            use_2d=bool(cfg.qwen_image_vae_2d),
            device=device,
            dtype=torch.bfloat16 if cfg.mixed_precision == "bf16" else torch.float32,
            spatial_chunk_size=cfg.vae_chunk_size,
            disable_cache=bool(cfg.vae_disable_cache),
            disable_mmap=bool(cfg.disable_mmap_load_safetensors),
        )
        vae.eval().requires_grad_(False)
        return vae

    def load_text_encoder(self, cfg: "TrainConfig", device: torch.device) -> nn.Module:
        if not cfg.text_encoder:
            raise ValueError(
                "Krea 2 requires `text_encoder` (Qwen3-VL-4B-Instruct safetensors) / "
                "Krea 2 必须配置 Qwen3-VL-4B 文本编码器路径"
            )
        from amecore.models.krea2.encoder import load_qwen3_vl_conditioner

        return load_qwen3_vl_conditioner(
            cfg.text_encoder,
            dtype=torch.bfloat16,
            device=device,
            max_length=int(cfg.max_token_length or 512),
            tokenizer_cache_dir=cfg.tokenizer_cache_dir,
            disable_mmap=bool(cfg.disable_mmap_load_safetensors),
            drop_vision=True,
        )

    def load_dit(
        self,
        cfg: "TrainConfig",
        device: torch.device,
        dtype: torch.dtype,
        *,
        calc_device: Optional[torch.device] = None,
        model_config: Optional[Any] = None,
    ) -> nn.Module:
        """加载 Krea 2 SingleStreamDiT（经由 `amecore.runtime.quantize` 自动识别 ComfyUI 预量化 ConvRot INT8，并支持动态 ConvRot INT8 与 Scaled FP8）。"""
        from amecore.models.krea2.mmdit import SingleStreamDiT, single_mmdit_large_wide
        from amecore.runtime.quantize import (
            apply_quantization_patch,
            cast_unquantized_tensors,
            detect_quant_mode,
            is_convrot_int8,
            is_fp8_scaled,
            load_quantized_state_dict,
        )

        dit_path = cfg.pretrained_model_name_or_path
        if not dit_path:
            raise ValueError(
                "Krea 2 requires `pretrained_model_name_or_path` (DiT safetensors) / "
                "Krea 2 必须配置 DiT 底模路径"
            )

        loading_device = torch.device(device)
        compute_device = torch.device(calc_device) if calc_device is not None else loading_device
        disable_mmap = bool(cfg.disable_mmap_load_safetensors)
        scope = self.quantize_scope()

        mode = detect_quant_mode(cfg, dit_path, disable_mmap=disable_mmap)
        seq_align = int(getattr(cfg, "compile_seq_align", 128) or 0) if cfg.compile else 0
        mmdit_cfg = model_config if model_config is not None else single_mmdit_large_wide
        with torch.device("meta"):
            dit = SingleStreamDiT(
                mmdit_cfg,
                attn_mode=cfg.attn_mode or "torch",
                split_attn=bool(cfg.split_attn),
                seq_align=seq_align,
            )

        move_to_dev = loading_device.type != "cpu" and loading_device == compute_device
        result = load_quantized_state_dict(
            dit_path,
            scope,
            mode=mode,
            calc_device=compute_device,
            move_to_device=move_to_dev,
            disable_mmap=disable_mmap,
        )
        result.state_dict = _strip_dit_prefix(result.state_dict)
        if result.convrot_groupsizes:
            result.convrot_groupsizes = _strip_dit_prefix(result.convrot_groupsizes)

        cast_unquantized_tensors(result.state_dict, dtype, mode)

        if mode != "none":
            bwd_mode = str(cfg.convrot_int8_bwd or "bf16").strip().lower()
            apply_quantization_patch(dit, result, convrot_bwd_mode=bwd_mode, embedding_dtype=dtype)

        if loading_device != compute_device and loading_device.type != "cpu":
            result.state_dict = {k: v.to(loading_device) for k, v in result.state_dict.items()}
        elif loading_device.type == "cpu":
            result.state_dict = {
                k: v.to("cpu") if isinstance(v, torch.Tensor) and v.device.type != "cpu" else v
                for k, v in result.state_dict.items()
            }

        dit.load_state_dict(result.state_dict, strict=True, assign=True)
        self._dit_convrot_int8 = is_convrot_int8(dit)
        self._dit_fp8_scaled = is_fp8_scaled(dit)
        self._dit_prequant_convrot = result.prequantized_count > 0
        return dit

    # ── 2. 编码与缓存策略 ──

    def build_strategies(self, cfg: "TrainConfig") -> "StrategyBundle":
        from amecore.data.protocol import StrategyBundle
        from amecore.models.krea2.strategy import (
            Krea2LatentsCachingStrategy,
            Krea2TextEncoderOutputsCachingStrategy,
            Krea2TextEncodingStrategy,
            Krea2TokenizeStrategy,
        )

        tokenize_strategy = Krea2TokenizeStrategy(
            max_length=int(cfg.max_token_length or 512),
            tokenizer_cache_dir=cfg.tokenizer_cache_dir,
        )
        text_encoding_strategy = Krea2TextEncodingStrategy()
        latents_caching_strategy = Krea2LatentsCachingStrategy(
            cache_to_disk=bool(cfg.cache_latents_to_disk),
            batch_size=int(cfg.vae_batch_size or cfg.train_batch_size or 1),
            skip_disk_cache_validity_check=bool(cfg.skip_cache_check),
        )
        te_caching_strategy = (
            Krea2TextEncoderOutputsCachingStrategy(
                cache_to_disk=bool(cfg.cache_text_encoder_outputs_to_disk),
                batch_size=int(cfg.text_encoder_batch_size or 1),
                skip_disk_cache_validity_check=bool(cfg.skip_cache_check),
            )
            if cfg.cache_text_encoder_outputs
            else None
        )
        return StrategyBundle(
            tokenize_strategy=tokenize_strategy,
            text_encoding_strategy=text_encoding_strategy,
            latents_caching_strategy=latents_caching_strategy,
            text_encoder_outputs_caching_strategy=te_caching_strategy,
        )

    def encode_latents(self, vae: nn.Module, images: torch.Tensor, cfg: "TrainConfig") -> torch.Tensor:
        latents = vae.encode_pixels_to_latents(images)
        if latents.ndim == 5 and latents.shape[2] == 1:
            latents = latents.squeeze(2)
        return latents

    def decode_latents(self, vae: nn.Module, latents: torch.Tensor, cfg: "TrainConfig") -> torch.Tensor:
        if latents.ndim == 5 and latents.shape[2] == 1:
            latents = latents.squeeze(2)
        return vae.decode_to_pixels(latents)

    # ── 3. 训练前向（统一 0~1000 时间步边界）──

    def _resolve_batch_text(
        self,
        dit: nn.Module,
        batch: "Batch",
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """从 Batch 提取并对齐文本嵌入 `(B, L, num_layers, txt_dim)` 与 bool mask `(B, L)`。"""
        text_embeds = batch.text_embeds
        text_mask = batch.text_mask

        # 训练态且携带缓存无条件嵌入时，支持缓存态 caption dropout（优先采用当前实时配置/subset dropout 率）
        if dit.training and batch.raw_batch:
            te_list = batch.raw_batch.get("text_encoder_outputs_list")
            if isinstance(te_list, (list, tuple)) and len(te_list) == 5:
                dropout_rates = batch.caption_dropout_rate if batch.caption_dropout_rate is not None else te_list[4]
                if isinstance(dropout_rates, torch.Tensor) and bool(torch.any(dropout_rates > 0.0).item()):
                    from amecore.models.krea2.strategy import Krea2TextEncodingStrategy

                    text_embeds, text_mask = Krea2TextEncodingStrategy().drop_cached_text_encoder_outputs(
                        te_list[0], te_list[1], te_list[2], te_list[3], dropout_rates
                    )

        if text_embeds is None:
            raise ValueError("Batch.text_embeds is None; run text encoding before forward_loss / Batch 缺少文本嵌入")

        if isinstance(text_embeds, (list, tuple)):
            seq_lens = [int(x.shape[0]) for x in text_embeds]
            max_len = max(seq_lens)
            padded = [
                F.pad(x, (0, 0) * (x.ndim - 1) + (0, max_len - int(x.shape[0]))) for x in text_embeds
            ]
            context = torch.stack(padded, dim=0).to(device=device, dtype=dtype)
            txtmask = torch.zeros((len(seq_lens), max_len), device=device, dtype=torch.bool)
            for i, length in enumerate(seq_lens):
                txtmask[i, :length] = True
        else:
            context = text_embeds.to(device=device, dtype=dtype)
            if text_mask is None:
                txtmask = torch.ones((context.shape[0], context.shape[1]), device=device, dtype=torch.bool)
            else:
                txtmask = text_mask.to(device=device, dtype=torch.bool)

        if context.ndim == 3:
            cfg = dit.config
            context = context.unflatten(-1, (int(cfg.txtlayers), int(cfg.txtdim)))
        return context, txtmask

    def forward_loss(
        self,
        dit: nn.Module,
        batch: "Batch",
        noise: torch.Tensor,
        noisy_latents: torch.Tensor,
        timesteps_1000: torch.Tensor,
        dtype: torch.dtype,
    ) -> LossOutput:
        from amecore.models.krea2.sampling import prepare_dit_inputs, unpatchify_latents

        latents = batch.latents
        if latents is None:
            raise ValueError("Batch.latents is None / Batch 缺少潜变量")

        is_5d = noisy_latents.ndim == 5
        nmi = noisy_latents.squeeze(2) if is_5d else noisy_latents
        clean_latents = latents.squeeze(2) if latents.ndim == 5 else latents
        clean_noise = noise.squeeze(2) if noise.ndim == 5 else noise

        device = nmi.device
        patch = int(dit.config.patch)
        _, _, lat_h, lat_w = nmi.shape

        context, txtmask = self._resolve_batch_text(dit, batch, device=device, dtype=dtype)
        img_tokens, pos, mask = prepare_dit_inputs(nmi, context.shape[1], patch, txtmask)
        img_tokens = img_tokens.to(device=device, dtype=dtype)

        # 统一 0~1000 边界 -> SingleStreamDiT 原生 [0, 1]（内部 temb 使用 tfactor=1e3）
        t = (timesteps_1000.to(device=device, dtype=torch.float32) / 1000.0)

        # 冻结主干 + 梯度检查点时，须确保入口激活带梯度标记，以便 checkpoint 回传梯度到 LoRA 参数
        if getattr(dit, "gradient_checkpointing", False) and dit.training:
            img_tokens.requires_grad_(True)
            context.requires_grad_(True)

        pred_tokens = dit(img=img_tokens, context=context, t=t, pos=pos, mask=mask)
        pred = unpatchify_latents(pred_tokens, lat_h, lat_w, patch)
        target = clean_noise.to(device=device, dtype=pred.dtype) - clean_latents.to(device=device, dtype=pred.dtype)

        if is_5d:
            pred = pred.unsqueeze(2)
            target = target.unsqueeze(2)

        # alpha_mask 由 objectives/losses.py 统一按 cfg.alpha_mask 与 area 插值处理，避免重复加权
        return LossOutput(pred=pred, target=target, weight_mask=None)

    # ── 4. 适配器与量化边界 ──

    def lora_target_spec(self, cfg: "TrainConfig", dit: Optional[nn.Module] = None) -> TargetSpec:
        all_names = _collect_dit_linear_names(dit) if dit is not None else krea2_linear_target_names()
        selected = select_krea2_targets(
            cfg.krea_target_mode,
            include=cfg.krea_target_include,
            exclude=cfg.krea_target_exclude,
            all_names=all_names,
        )
        return TargetSpec(
            target_names=set(selected),
            target_module_classes=("Linear",),
            include_patterns=(),
            exclude_patterns=(),
            lycoris_preset=build_krea2_lycoris_preset(selected),
            lora_prefix="lora_unet",
            describe=f"krea2:{cfg.krea_target_mode} ({len(selected)} Linear layers)",
        )

    def quantize_scope(self) -> QuantScope:
        return KREA2_QUANT_SCOPE

    def extra_metadata(self, cfg: "TrainConfig", dit: Optional[nn.Module] = None) -> dict[str, str]:
        from amecore.runtime.quantize import is_convrot_int8, is_fp8_scaled

        meta: dict[str, str] = {
            "ss_krea_target_mode": str(cfg.krea_target_mode or "all"),
        }
        fp8_active = self._dit_fp8_scaled or bool(cfg.fp8_scaled) or (dit is not None and is_fp8_scaled(dit))
        if fp8_active:
            meta["ss_fp8_scaled"] = "True"
        convrot_active = (
            self._dit_convrot_int8 or bool(cfg.convrot_int8) or (dit is not None and is_convrot_int8(dit))
        )
        if convrot_active:
            meta["ss_convrot_int8"] = "True"
            meta["ss_convrot_int8_bwd"] = str(cfg.convrot_int8_bwd or "bf16")
        return meta

    # ── 5. 采样与预览钩子（原生支持统一 preview 调度与 AssistantAdapter，无 --turbo_dit）──

    def on_before_sample(self, ctx: SampleContext) -> None:
        if hasattr(ctx.dit, "switch_block_swap_for_inference"):
            ctx.dit.switch_block_swap_for_inference()
        if ctx.assistant is not None and hasattr(ctx.assistant, "set_sampling_mode"):
            ctx.assistant.set_sampling_mode()

    def _get_or_encode_prompt(self, ctx: SampleContext, prompt_text: str) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        cached = ctx.cached_prompt_embeds.get(prompt_text)
        if cached is not None:
            if isinstance(cached, (list, tuple)):
                embeds = cached[0]
                mask = cached[1] if len(cached) > 1 and isinstance(cached[1], torch.Tensor) else None
                return embeds, mask
            return cached, None

        if ctx.text_encoder is None:
            raise RuntimeError(
                f"Prompt not found in cached_prompt_embeds and text_encoder is unloaded / "
                f"预览提示词未预编码且文本编码器已卸载: {prompt_text!r}"
            )
        tokens = ctx.strategies.tokenize_strategy.tokenize(prompt_text)
        encoded = ctx.strategies.text_encoding_strategy.encode_tokens(
            ctx.strategies.tokenize_strategy, [ctx.text_encoder], tokens
        )
        embeds = encoded[0].detach().cpu()
        mask = encoded[1].detach().cpu() if len(encoded) > 1 and isinstance(encoded[1], torch.Tensor) else None
        ctx.cached_prompt_embeds[prompt_text] = [embeds, mask]
        return embeds, mask

    def sample_latents(self, ctx: SampleContext, prompt_entry: dict[str, Any]) -> torch.Tensor:
        from amecore.models.krea2.sampling import sample_krea2_latents

        cfg = ctx.cfg
        prompt_text = str(prompt_entry.get("prompt", ""))
        negative_prompt = prompt_entry.get("negative_prompt")
        width = int(prompt_entry.get("width") or cfg.sample_width or 1024)
        height = int(prompt_entry.get("height") or cfg.sample_height or 1024)
        steps = int(prompt_entry.get("sample_steps") or prompt_entry.get("steps") or cfg.sample_steps or 28)
        cfg_scale = float(
            prompt_entry.get("scale")
            if prompt_entry.get("scale") is not None
            else (
                prompt_entry.get("cfg_scale")
                if prompt_entry.get("cfg_scale") is not None
                else (cfg.sample_cfg if cfg.sample_cfg is not None else self.spec.default_sample_cfg)
            )
        )
        seed = prompt_entry.get("seed") if prompt_entry.get("seed") is not None else cfg.sample_seed
        sampler = str(prompt_entry.get("sampler") or cfg.preview_sampler or "euler")
        scheduler = str(prompt_entry.get("scheduler") or cfg.preview_scheduler or "native")
        flow_shift = (
            prompt_entry.get("flow_shift")
            if prompt_entry.get("flow_shift") is not None
            else (
                prompt_entry.get("sample_flow_shift")
                if prompt_entry.get("sample_flow_shift") is not None
                else cfg.sample_flow_shift
            )
        )

        txt_embeds, txt_mask = self._get_or_encode_prompt(ctx, prompt_text)
        uncond_embeds: Optional[torch.Tensor] = None
        uncond_mask: Optional[torch.Tensor] = None
        if cfg_scale > 1.0:
            neg_text = "" if negative_prompt is None else str(negative_prompt)
            uncond_embeds, uncond_mask = self._get_or_encode_prompt(ctx, neg_text)

        return sample_krea2_latents(
            ctx.dit,
            txt_embeds,
            txt_mask=txt_mask,
            uncond_embeds=uncond_embeds,
            uncond_mask=uncond_mask,
            device=ctx.device,
            dtype=ctx.dtype,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            sampler=sampler,
            scheduler=scheduler,
            flow_shift=flow_shift,
            compression=self.spec.latent_downsample,
            show_progress=True,
        )

    def on_after_sample(self, ctx: SampleContext) -> None:
        if ctx.assistant is not None and hasattr(ctx.assistant, "set_training_mode"):
            ctx.assistant.set_training_mode()
        if hasattr(ctx.dit, "switch_block_swap_for_training"):
            ctx.dit.switch_block_swap_for_training()
