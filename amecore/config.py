"""ameCORE 强类型训练配置，直接对齐 backend/training/fields/field_registry.py 的 TOML 契约。"""
from __future__ import annotations

import argparse
import ast
import logging
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Optional, Union, get_args, get_origin, get_type_hints

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

logger = logging.getLogger(__name__)


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"无法解析布尔值: {value!r}")


def _parse_opt_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return int(value)
    return int(float(value))


def _parse_opt_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return float(int(value))
    return float(value)


def _parse_int_or_float(value: Any) -> Union[int, float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    text = str(value).strip()
    if text.endswith("%"):
        return float(text[:-1]) / 100.0
    num = float(text)
    return int(num) if num.is_integer() and num >= 1 else num


def _parse_kv_list(raw: Any) -> dict[str, Any]:
    """将 `['k=v', ...]` 或 dict 解析为键值对字典。"""
    if not raw:
        return {}
    if isinstance(raw, dict):
        return dict(raw)
    items = [raw] if isinstance(raw, str) else list(raw)
    result: dict[str, Any] = {}
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        key, sep, val = text.partition("=")
        key = key.strip()
        if not sep or not key:
            continue
        val_str = val.strip()
        lowered = val_str.lower()
        if lowered == "true":
            parsed: Any = True
        elif lowered == "false":
            parsed = False
        elif lowered == "none":
            parsed = None
        else:
            try:
                parsed = ast.literal_eval(val_str)
            except (ValueError, SyntaxError):
                parsed = val_str
        result[key] = parsed
    return result


def _parse_arg_list(value: Any) -> list[str]:
    """解析 network_args / optimizer_args / lr_scheduler_args：单字符串整体保留，不按逗号劈裂。"""
    if value is None or value == "":
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def _parse_str_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def _parse_float_list(value: Any) -> list[float]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [float(part.strip()) for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple)):
        return [float(item) for item in value]
    return [float(value)]


_ARG_LIST_FIELDS = frozenset({"network_args", "optimizer_args", "lr_scheduler_args"})
_DICT_VALUE_FIELDS = frozenset({"subset_timestep_offsets", "extra"})


def _flatten_config_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """展平按 TOML section 分表的配置字典，同时保留真正的字典字段。"""
    flat: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, dict) and key not in _DICT_VALUE_FIELDS:
            flat.update(value)
        else:
            flat[key] = value
    return flat


@dataclass
class TrainConfig:
    """ameCORE 统一训练配置（与 field_registry.py TOML 键名 1:1 对齐，零旧 musubi 兼容）。"""

    # ── 架构与模型路径 ──
    arch: str = "krea2"
    pretrained_model_name_or_path: str = ""
    vae: Optional[str] = None
    text_encoder: Optional[str] = None
    tokenizer_cache_dir: Optional[str] = None
    resume: Optional[str] = None
    resume_from_huggingface: Optional[str] = None

    # ── 数据集与分桶 ──
    train_data_dir: Optional[str] = None
    reg_data_dir: Optional[str] = None
    dataset_config: Optional[str] = None
    resolution: Union[str, int, tuple[int, int], list[int]] = "1024,1024"
    enable_bucket: bool = True
    bucket_no_upscale: bool = True
    min_bucket_reso: int = 256
    max_bucket_reso: int = 2048
    bucket_reso_steps: int = 16
    flip_aug: bool = False
    random_crop: bool = False
    color_aug: bool = False
    face_crop_aug_range: Optional[str] = None
    alpha_mask: bool = False
    masked_loss: bool = False
    prior_loss_weight: float = 1.0
    resize_interpolation: Optional[str] = None
    debug_dataset: bool = False
    max_data_loader_n_workers: int = 2
    persistent_data_loader_workers: bool = True

    # ── 描述与分词 ──
    caption_extension: str = ".txt"
    caption_separator: str = ","
    max_token_length: int = 512
    shuffle_caption: bool = False
    keep_tokens: int = 0
    keep_tokens_separator: str = ""
    secondary_separator: Optional[str] = None
    enable_wildcard: bool = False
    enable_multiline_caption: bool = True
    multiline_caption_separator: str = "---===---"
    caption_prefix: Optional[str] = None
    caption_suffix: Optional[str] = None
    caption_dropout_rate: float = 0.0
    caption_dropout_every_n_epochs: int = 0
    caption_tag_dropout_rate: float = 0.0
    token_warmup_min: int = 1
    token_warmup_step: Union[int, float] = 0
    weighted_captions: bool = False

    # ── 网络与适配器 ──
    network_module: str = "amecore.lora_krea2"
    network_dim: int = 32
    network_alpha: float = 32.0
    network_dropout: Optional[float] = 0.0
    network_weights: Optional[str] = None
    dim_from_weights: bool = False
    network_train_unet_only: bool = True
    network_train_text_encoder_only: bool = False
    network_args: list[str] = field(default_factory=list)
    scale_weight_norms: Optional[float] = None
    base_weights: list[str] = field(default_factory=list)
    base_weights_multiplier: list[float] = field(default_factory=list)
    krea_target_mode: str = "all"  # all | blocks | attention | custom
    krea_target_include: Optional[str] = None
    krea_target_exclude: Optional[str] = None
    lycoris_kernel_backend: str = "auto"
    assistant_lora_path: Optional[str] = None
    assistant_lora_multiplier: float = 1.0
    assistant_lora_mode: str = "sample_only"  # sample_only | train_only
    assistant_lora_invert: bool = False

    # ── 训练核心与精度 ──
    max_train_epochs: Optional[int] = 10
    max_train_steps: Optional[int] = None
    train_batch_size: int = 1
    gradient_accumulation_steps: int = 1
    gradient_checkpointing: bool = True
    gradient_checkpointing_skip_blocks: int = 0
    seed: int = 1337
    mixed_precision: str = "bf16"  # bf16 | fp16 | no
    full_bf16: bool = False
    full_fp16: bool = False
    fp8_base: bool = False
    fp8_scaled: bool = False
    convrot_int8: bool = False
    convrot_int8_bwd: str = "bf16"  # bf16 | int8
    max_grad_norm: float = 1.0

    # ── 时间步与损失 ──
    timestep_sampling: str = "krea2_shift"
    sigmoid_scale: float = 1.0
    discrete_flow_shift: float = 1.0
    weighting_scheme: str = "uniform"
    logit_mean: float = 0.0
    logit_std: float = 1.0
    timestep_cutoff: float = 0.95
    timestep_uniform_ratio: float = 0.01
    mode_scale: float = 1.29
    min_timestep: Optional[int] = None
    max_timestep: Optional[int] = None
    preserve_distribution_shape: bool = False
    subset_timestep_offsets: dict[str, float] = field(default_factory=dict)
    loss_type: str = "l2"  # l2 | l1 | huber | smooth_l1
    huber_schedule: str = "exponential"  # exponential | constant | snr
    huber_c: float = 0.1
    huber_scale: float = 1.0
    ip_noise_gamma: Optional[float] = None
    ip_noise_gamma_random_strength: bool = False
    noise_offset: Optional[float] = None
    noise_offset_random_strength: bool = False
    adaptive_noise_scale: Optional[float] = None
    multires_noise_iterations: Optional[int] = None
    multires_noise_discount: float = 0.3

    # ── 优化器与学习率调度 ──
    optimizer_type: str = "AdamW8bit"
    optimizer_args: list[str] = field(default_factory=list)
    learning_rate: float = 1e-4
    unet_lr: Optional[float] = None
    text_encoder_lr: Optional[float] = None
    lr_scheduler: str = "constant"
    lr_scheduler_type: str = ""
    lr_scheduler_args: list[str] = field(default_factory=list)
    lr_warmup_steps: Union[int, float] = 0
    lr_decay_steps: Union[int, float] = 0
    lr_scheduler_num_cycles: int = 1
    lr_scheduler_power: float = 1.0
    lr_scheduler_timescale: int = 100
    lr_scheduler_min_lr_ratio: Optional[float] = None

    # ── 缓存与显存优化 ──
    cache_latents: bool = True
    cache_latents_to_disk: Optional[bool] = None
    cache_text_encoder_outputs: bool = True
    cache_text_encoder_outputs_to_disk: bool = False
    skip_cache_check: bool = False
    vae_batch_size: Optional[int] = None
    text_encoder_batch_size: int = 1
    qwen_image_vae_2d: bool = True
    vae_chunk_size: Optional[int] = None
    vae_disable_cache: bool = False
    lowram: bool = False
    disable_mmap_load_safetensors: bool = False
    blocks_to_swap: int = 0
    block_swap_h2d_only: bool = False
    block_swap_ring_size: int = 2
    use_pinned_memory_for_block_swap: bool = False
    cpu_offload_checkpointing: bool = False
    unsloth_offload_checkpointing: bool = False
    vram_limit_fraction: Optional[float] = None

    # ── 注意力与编译 ──
    attn_mode: str = "torch"  # torch | flash | xformers | sage
    split_attn: bool = False
    cuda_allow_tf32: bool = True
    cuda_cudnn_benchmark: bool = True
    compile: bool = False
    compile_backend: str = "inductor"
    compile_mode: str = "default"
    compile_dynamic: Optional[str] = "auto"
    compile_fullgraph: bool = False
    compile_cache_size_limit: Optional[int] = None
    compile_seq_align: int = 128  # 序列长度分档对齐步长（0 表示禁用）

    # ── 验证集 ──
    validation_split: float = 0.0
    validation_seed: Optional[int] = None
    validate_every_n_epochs: Optional[int] = None
    validate_every_n_steps: Optional[int] = None
    max_validation_steps: Optional[int] = None
    validation_timesteps: Optional[list[int]] = None

    # ── 保存、日志、观测与控制 ──
    output_dir: str = "./output"
    output_name: str = "my_lora"
    save_model_as: str = "safetensors"
    save_precision: str = "bf16"
    save_every_n_epochs: Optional[int] = None
    save_every_n_steps: Optional[int] = None
    save_last_n_epochs: Optional[int] = None
    save_last_n_steps: Optional[int] = None
    save_state: bool = False
    save_state_on_train_end: bool = False
    save_last_n_epochs_state: Optional[int] = None
    save_last_n_steps_state: Optional[int] = None
    logging_dir: Optional[str] = None
    log_with: Optional[str] = "tensorboard"
    log_prefix: Optional[str] = None
    log_tracker_name: Optional[str] = None
    log_grad_norm: bool = True
    log_grad_clipped: bool = True
    log_timestep_loss: bool = True
    log_timestep_count: bool = True
    run_control: bool = False
    no_metadata: bool = False
    minimum_metadata: bool = False
    training_comment: Optional[str] = None
    metadata_title: Optional[str] = None
    metadata_author: Optional[str] = None
    metadata_description: Optional[str] = None
    metadata_license: Optional[str] = None
    metadata_tags: Optional[str] = None

    # ── 预览采样 ──
    sample_prompts: Optional[str] = None
    sample_every_n_epochs: Optional[int] = None
    sample_every_n_steps: Optional[int] = None
    sample_at_first: bool = False
    preview_sampler: str = "euler"
    preview_scheduler: str = "native"
    preview_loras: list[dict[str, Any]] = field(default_factory=list)
    sample_width: int = 1024
    sample_height: int = 1024
    sample_steps: int = 28
    sample_cfg: float = 4.5
    sample_seed: int = 2333
    sample_flow_shift: Optional[float] = None

    # ── 未显式建模的扩展键（透明保留供插件或自定义参数使用） ──
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.cache_latents_to_disk is None:
            self.cache_latents_to_disk = bool(self.cache_latents)
        elif self.cache_latents_to_disk and not self.cache_latents:
            logger.warning(
                "cache_latents_to_disk=True requires cache_latents=True; enabling cache_latents / "
                "开启磁盘潜变量缓存时必须启用 cache_latents，已自动开启"
            )
            self.cache_latents = True
        if self.cache_text_encoder_outputs_to_disk and not self.cache_text_encoder_outputs:
            self.cache_text_encoder_outputs = True
        if self.alpha_mask and not self.masked_loss:
            self.masked_loss = True
        if self.unsloth_offload_checkpointing and not self.gradient_checkpointing:
            self.gradient_checkpointing = True
        if self.blocks_to_swap is None:
            self.blocks_to_swap = 0
        if self.gradient_checkpointing_skip_blocks is None:
            self.gradient_checkpointing_skip_blocks = 0

    @classmethod
    def field_names(cls) -> set[str]:
        return {f.name for f in fields(cls) if f.name != "extra"}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TrainConfig":
        """从扁平或带段分组的 TOML/JSON 字典构建 TrainConfig。"""
        flat = _flatten_config_dict(raw)
        hints = get_type_hints(cls)
        known = cls.field_names()
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = {}

        for key, value in flat.items():
            if key not in known:
                extra[key] = value
                continue

            tp = hints[key]
            origin = get_origin(tp)
            args = get_args(tp)
            is_optional = origin is Union and type(None) in args
            if value is None:
                if is_optional:
                    kwargs[key] = None
                continue

            core_types = tuple(a for a in args if a is not type(None)) if origin is Union else (tp,)
            if core_types == (bool,):
                kwargs[key] = _parse_bool(value)
            elif core_types == (int,):
                if is_optional:
                    kwargs[key] = _parse_opt_int(value)
                elif value != "":
                    kwargs[key] = int(float(value))
            elif core_types == (float,):
                if is_optional:
                    kwargs[key] = _parse_opt_float(value)
                elif value != "":
                    kwargs[key] = float(value)
            elif set(core_types) == {int, float}:
                if value != "":
                    kwargs[key] = _parse_int_or_float(value)
            elif key in _ARG_LIST_FIELDS:
                kwargs[key] = _parse_arg_list(value)
            elif len(core_types) == 1 and get_origin(core_types[0]) is list:
                elem = (get_args(core_types[0]) or (Any,))[0]
                if elem is str:
                    kwargs[key] = _parse_str_list(value)
                elif elem is float:
                    kwargs[key] = _parse_float_list(value)
                elif elem is int:
                    kwargs[key] = (
                        [int(v) for v in value]
                        if isinstance(value, (list, tuple))
                        else [int(v) for v in _parse_str_list(value)]
                    )
                else:
                    kwargs[key] = list(value) if isinstance(value, (list, tuple)) else []
            elif len(core_types) == 1 and get_origin(core_types[0]) is dict:
                kwargs[key] = {str(k): float(v) for k, v in value.items()} if isinstance(value, dict) else {}
            else:
                kwargs[key] = value

        if extra:
            logger.debug("Ignored extra config keys / 保留未建模的扩展配置键: %s", sorted(extra.keys()))
        return cls(**kwargs, extra=extra)

    @classmethod
    def from_toml(cls, path: Union[str, Path], overrides: Optional[dict[str, Any]] = None) -> "TrainConfig":
        """从 TOML 文件加载并合并命令行覆写参数。"""
        toml_path = Path(path)
        with toml_path.open("rb") as f:
            data = _flatten_config_dict(tomllib.load(f))
        if overrides:
            for k, v in overrides.items():
                if v is not None:
                    data[k] = v
        return cls.from_dict(data)

    def resolved_resolution(self) -> tuple[int, int]:
        """将 resolution 统一解析为 (width, height)。"""
        res = self.resolution
        if isinstance(res, int):
            return (res, res)
        if isinstance(res, (list, tuple)):
            if len(res) == 1:
                v = int(res[0])
                return (v, v)
            return (int(res[0]), int(res[1]))
        parts = [int(p.strip()) for p in str(res).split(",") if p.strip()]
        if not parts:
            return (1024, 1024)
        if len(parts) == 1:
            return (parts[0], parts[0])
        return (parts[0], parts[1])

    def parsed_network_args(self) -> dict[str, Any]:
        return _parse_kv_list(self.network_args)

    def parsed_optimizer_args(self) -> dict[str, Any]:
        return _parse_kv_list(self.optimizer_args)

    def parsed_lr_scheduler_args(self) -> dict[str, Any]:
        return _parse_kv_list(self.lr_scheduler_args)

    def effective_unet_lr(self) -> float:
        return self.unet_lr if self.unet_lr is not None else self.learning_rate

    def effective_text_encoder_lr(self) -> float:
        return self.text_encoder_lr if self.text_encoder_lr is not None else self.learning_rate

    def weight_dtype(self):
        import torch

        mp = (self.mixed_precision or "no").lower()
        if mp == "bf16":
            return torch.bfloat16
        if mp == "fp16":
            return torch.float16
        return torch.float32

    def save_dtype(self):
        import torch

        sp = (self.save_precision or self.mixed_precision or "bf16").lower()
        if sp == "bf16":
            return torch.bfloat16
        if sp == "fp16":
            return torch.float16
        return torch.float32

    def to_namespace(self) -> argparse.Namespace:
        """导出与 vendor/sd-scripts 桥接组件兼容的 argparse.Namespace。"""
        data: dict[str, Any] = {}
        for f in fields(self):
            if f.name == "extra":
                continue
            data[f.name] = getattr(self, f.name)

        # sd-scripts 的 ConfigSanitizer/BlueprintGenerator 期望 resolution 为 (W, H) 元组
        w, h = self.resolved_resolution()
        data["resolution"] = (w, h)
        # 补齐 sd-scripts 桥接偶尔读取的字段
        data.setdefault("v2", False)
        data.setdefault("v_parameterization", False)
        data.setdefault("in_json", None)
        data.setdefault("conditioning_data_dir", None)
        data.setdefault("train_inpainting", False)
        data.setdefault("skip_image_resolution", None)
        data.setdefault("cache_info", False)
        data.setdefault("dataset_repeats", 1)
        data.setdefault("huggingface_token", None)
        if self.face_crop_aug_range:
            parts = [float(p.strip()) for p in str(self.face_crop_aug_range).split(",") if p.strip()]
            data["face_crop_aug_range"] = (parts[0], parts[1]) if len(parts) == 2 else None
        else:
            data["face_crop_aug_range"] = None
        return argparse.Namespace(**data)
