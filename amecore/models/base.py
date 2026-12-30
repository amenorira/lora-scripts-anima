"""ameCORE ModelPlugin 抽象基类与配套数据契约。

跨模型统一约定：
1. 时间步在训练循环与插件边界统一为 0~1000 浮点张量，由插件内部换算到模型原生尺度（如 0~1）。
2. 懒加载生命周期：先加载 VAE / Text Encoder 完成缓存后即可释放，再加载 DiT 进入训练。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    from amecore.config import TrainConfig
    from amecore.data.protocol import Batch, StrategyBundle


@dataclass(frozen=True)
class ModelSpec:
    """架构静态元信息声明。"""

    arch: str
    display_name: str
    reso_step: int = 16
    latent_channels: int = 16
    latent_downsample: int = 8
    cache_suffixes: tuple[str, ...] = ()
    supports_fp8: bool = True
    supports_convrot: bool = True
    supports_text_encoder_training: bool = False
    supports_block_swap: bool = True
    modelspec_arch: str = ""
    modelspec_impl: str = ""
    prediction_type: str = "flow_matching"
    default_timestep_sampling: str = "krea2_shift"
    default_sample_steps: int = 28
    default_sample_cfg: float = 4.5
    default_sample_flow_shift: Optional[float] = None


@dataclass
class TargetSpec:
    """适配器（原生 LoRA / LyCORIS）目标层精确规格。"""

    target_names: Optional[set[str]] = None
    target_module_classes: tuple[str, ...] = ("Linear",)
    include_patterns: tuple[str, ...] = ()
    exclude_patterns: tuple[str, ...] = ()
    lycoris_preset: Optional[dict[str, Any]] = None
    lora_prefix: str = "lora_unet"
    describe: str = ""


@dataclass(frozen=True)
class QuantScope:
    """量化白黑名单与量化参数范围（同时服务 ConvRot INT8 与 Scaled FP8）。"""

    target_keys: tuple[str, ...] = ()
    exclude_keys: tuple[str, ...] = ()
    convrot_groupsizes: tuple[int, ...] = (256, 64)
    fp8_quantization_mode: str = "block"
    fp8_block_size: int = 64
    target_all: bool = False


@dataclass
class LossOutput:
    """ModelPlugin.forward_loss 的标准化返回。"""

    pred: "torch.Tensor"
    target: "torch.Tensor"
    weight_mask: Optional["torch.Tensor"] = None
    extra_metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class SampleContext:
    """预览采样上下文，贯穿 on_before_sample → sample_latents → on_after_sample。"""

    cfg: "TrainConfig"
    dit: "nn.Module"
    vae: Optional["nn.Module"]
    text_encoder: Optional["nn.Module"]
    strategies: "StrategyBundle"
    device: "torch.device"
    dtype: "torch.dtype"
    step: int
    epoch: int
    cached_prompt_embeds: dict[str, Any] = field(default_factory=dict)
    network: Optional["nn.Module"] = None
    assistant: Optional[Any] = None
    extra: dict[str, Any] = field(default_factory=dict)


class ModelPlugin(ABC):
    """架构插件抽象基类：封装模型加载、策略构建、前向预测、量化/LoRA 边界与采样。"""

    spec: ModelSpec

    def validate_config(self, cfg: "TrainConfig") -> None:
        """可选：校验该架构专属配置约束，不满足时抛出 ValueError。"""

    # ── 1. 懒加载生命周期 ──
    @abstractmethod
    def load_vae(self, cfg: "TrainConfig", device: "torch.device") -> "nn.Module":
        """加载 VAE（通常在缓存或解码阶段按需调用）。"""

    @abstractmethod
    def load_text_encoder(self, cfg: "TrainConfig", device: "torch.device") -> "nn.Module":
        """加载文本编码器（纯文生图架构可在此丢弃视觉塔等冗余分支）。"""

    @abstractmethod
    def load_dit(
        self,
        cfg: "TrainConfig",
        device: "torch.device",
        dtype: "torch.dtype",
        *,
        calc_device: Optional["torch.device"] = None,
    ) -> "nn.Module":
        """加载 DiT 主干（支持在流式读取时结合 quantize_scope 完成 ConvRot INT8 / Scaled FP8 量化）。"""

    def get_transformer_blocks(self, dit: "nn.Module") -> list["nn.ModuleList"]:
        """返回供 BlockSwap 与 per-block torch.compile 使用的主干 Block 列表。"""
        blocks = getattr(dit, "blocks", None)
        if blocks is not None:
            return [blocks]
        return []

    # ── 2. 编码与缓存策略 ──
    @abstractmethod
    def build_strategies(self, cfg: "TrainConfig") -> "StrategyBundle":
        """构建分词、编码、潜变量缓存与文本缓存策略。"""

    def encode_latents(self, vae: "nn.Module", images: "torch.Tensor", cfg: "TrainConfig") -> "torch.Tensor":
        """在线模式：将像素张量 [-1, 1] 编码为归一化潜变量。"""
        if hasattr(vae, "encode_pixels_to_latents"):
            return vae.encode_pixels_to_latents(images)
        raise NotImplementedError(f"{self.spec.arch} 必须实现 encode_latents")

    def decode_latents(self, vae: "nn.Module", latents: "torch.Tensor", cfg: "TrainConfig") -> "torch.Tensor":
        """采样解码：将潜变量解码为 [-1, 1] 像素张量 [B, 3, H, W]。"""
        if hasattr(vae, "decode_to_pixels"):
            return vae.decode_to_pixels(latents)
        raise NotImplementedError(f"{self.spec.arch} 必须实现 decode_latents")

    def encode_text(
        self,
        text_encoder: "nn.Module",
        batch: "Batch",
        strategies: "StrategyBundle",
        cfg: "TrainConfig",
    ) -> tuple[Any, Optional["torch.Tensor"]]:
        """在线模式：对未缓存的 batch 实时编码文本，返回 (text_embeds, text_mask)。"""
        if batch.input_ids is not None:
            outputs = strategies.text_encoding_strategy.encode_tokens(
                strategies.tokenize_strategy, [text_encoder], batch.input_ids
            )
            if isinstance(outputs, (list, tuple)) and len(outputs) >= 2:
                return outputs[0], outputs[1]
            return outputs[0] if isinstance(outputs, (list, tuple)) else outputs, None
        raise NotImplementedError(f"{self.spec.arch} 必须实现 encode_text")

    # ── 3. 训练前向（统一 0~1000 时间步边界）──
    def prepare_noisy_latents(
        self,
        latents: "torch.Tensor",
        noise: "torch.Tensor",
        sigmas: "torch.Tensor",
    ) -> "torch.Tensor":
        """默认 Flow Matching 线性插值: x_t = (1 - sigma) * x_0 + sigma * noise。"""
        view_shape = [sigmas.shape[0]] + [1] * (latents.ndim - 1)
        s = sigmas.view(*view_shape).to(device=latents.device, dtype=latents.dtype)
        return (1.0 - s) * latents + s * noise

    @abstractmethod
    def forward_loss(
        self,
        dit: "nn.Module",
        batch: "Batch",
        noise: "torch.Tensor",
        noisy_latents: "torch.Tensor",
        timesteps_1000: "torch.Tensor",
        dtype: "torch.dtype",
    ) -> LossOutput:
        """执行模型前向并构造 (pred, target, weight_mask)。"""

    # ── 4. 适配器与量化边界 ──
    @abstractmethod
    def lora_target_spec(self, cfg: "TrainConfig", dit: Optional["nn.Module"] = None) -> TargetSpec:
        """返回原生 LoRA 与 LyCORIS 共用的精确目标层选择规则。"""

    @abstractmethod
    def quantize_scope(self) -> QuantScope:
        """返回 ConvRot INT8 与 Scaled FP8 量化白黑名单。"""

    def extra_metadata(self, cfg: "TrainConfig", dit: Optional["nn.Module"] = None) -> dict[str, str]:
        """可选：向导出权重补充架构专属元数据键。"""
        return {}

    # ── 5. 采样与预览钩子 ──
    def on_before_sample(self, ctx: SampleContext) -> None:
        """采样批次前钩子（例如切换推理状态、准备辅助适配器）。"""

    @abstractmethod
    def sample_latents(self, ctx: SampleContext, prompt_entry: dict[str, Any]) -> "torch.Tensor":
        """针对单条提示词执行去噪采样并返回最终潜变量 [1, C, H, W]。"""

    def on_after_sample(self, ctx: SampleContext) -> None:
        """采样批次后钩子（恢复训练状态）。"""
