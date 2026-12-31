"""Krea 2 (K2) 文本条件编码器：Qwen3-VL-4B-Instruct。

关键特性：
- 支持单文件与分片 safetensors 权重，兼容官方 HF（`model.language_model.*` / `model.visual.*`）
  与 ComfyUI（`model.*` / `visual.*`）两种键名布局。
- 纯文生图优化：提供 `drop_vision_tower()` 并默认在流式加载时直接跳过视觉塔权重，
  无损节省显存、内存与加载耗时；前向直通 `language_model` 跳过无用 `lm_head` 大词表投影。
- 显式构造单调 `position_ids` 兼容 transformers 4.x 与 5.x。
- 抽取 12 层隐藏态 `(2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)`，裁掉模板前缀并可选去除中间 padding，
  输出紧凑 varlen 序列 `(B, L_valid_max, 12, 2560)` 与 `(B, L_valid_max)` bool mask。
- 支持 `tokenizer_cache_dir` 离线加载本地分词器。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
from torch import Tensor

from amecore.bridge import sd_runtime
from amecore.runtime.quantize import resolve_safetensors_files

logger = logging.getLogger(__name__)

QWEN3_VL_4B_INSTRUCT_REPO_ID = "Qwen/Qwen3-VL-4B-Instruct"

# Krea 2 官方文本模板与抽取层定义
PROMPT_TEMPLATE_PREFIX = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n"
)
PROMPT_TEMPLATE_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
PROMPT_TEMPLATE_PREFIX_DROP_TOKENS = 34
PROMPT_TEMPLATE_SUFFIX_TOKEN_LEN = 5
KREA2_SELECT_LAYERS: tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)

# 内置 Qwen3-VL-4B-Instruct 配置，离线构建模型无需联网拉取 config.json
QWEN3_VL_4B_INSTRUCT_CONFIG: dict[str, Any] = {
    "architectures": ["Qwen3VLForConditionalGeneration"],
    "image_token_id": 151655,
    "model_type": "qwen3_vl",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 151643,
        "dtype": "bfloat16",
        "eos_token_id": 151645,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2560,
        "initializer_range": 0.02,
        "intermediate_size": 9728,
        "max_position_embeddings": 262144,
        "model_type": "qwen3_vl_text",
        "num_attention_heads": 32,
        "num_hidden_layers": 36,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_scaling": {
            "mrope_interleaved": True,
            "mrope_section": [24, 20, 20],
            "rope_type": "default",
        },
        "rope_theta": 5000000,
        "tie_word_embeddings": True,
        "use_cache": False,
        "vocab_size": 151936,
    },
    "tie_word_embeddings": True,
    "transformers_version": "4.57.0.dev0",
    "video_token_id": 151656,
    "vision_config": {
        "deepstack_visual_indexes": [5, 11, 17],
        "depth": 24,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1024,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4096,
        "model_type": "qwen3_vl",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 2560,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "vision_end_token_id": 151653,
    "vision_start_token_id": 151652,
}


@dataclass(frozen=True)
class TextEncoderConfig:
    max_length: int = 512
    select_layers: tuple[int, ...] = KREA2_SELECT_LAYERS
    tokenizer_repo: str = QWEN3_VL_4B_INSTRUCT_REPO_ID


def gather_valid_text(txt: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """剔除被 mask 的 padding token，将有效 token 压缩为连续前缀并右补零至 batch 最大有效长度。

    Qwen3-VL 条件器在 prompt 与模板 suffix 之间保留了 padding，因此有效 token 不连续。
    共享变长注意力（cu_seqlens / trim）要求每个样本的有效 token 位于前缀连续区间，
    且文本 token 的 RoPE 位置恒为 0，去除中间 padding 数学上完全无损。

    Args:
        txt: `(B, seq, ...)` 浮点隐藏态（支持 3D `(B, seq, C)` 或 4D `(B, seq, L, D)`）。
        mask: `(B, seq)` 布尔或 0/1 掩码。
    Returns:
        `(out, new_mask)`: `(B, max_valid, ...)`, `(B, max_valid)` bool。
    """
    bool_mask = mask.to(dtype=torch.bool)
    batch_size = txt.shape[0]
    valid = [txt[i][bool_mask[i]] for i in range(batch_size)]
    max_len = max((v.shape[0] for v in valid), default=1)
    if max_len == 0:
        max_len = 1
    out = txt.new_zeros((batch_size, max_len, *txt.shape[2:]))
    new_mask = torch.zeros((batch_size, max_len), device=txt.device, dtype=torch.bool)
    for i, v in enumerate(valid):
        n = v.shape[0]
        if n > 0:
            out[i, :n] = v
            new_mask[i, :n] = True
    return out, new_mask


def build_monotonic_position_ids(mask: Tensor) -> Tensor:
    """构造单调非递减 `position_ids`，兼容 transformers 4.x 与 5.x。

    模板 suffix 位于 prompt padding 之后，其旋转位置编码必须紧接 prompt 最后一个有效 token，
    而非按物理序列下标计数；padding 位复用前一个有效位置以保持单调。
    """
    return (mask.to(dtype=torch.long).cumsum(dim=-1) - 1).clamp(min=0)


def _compact_token_batch(
    input_ids: Tensor,
    mask: Tensor,
    prefix_drop: int,
) -> tuple[Tensor, Tensor]:
    """剔除 prompt 与模板 suffix 之间的中间 padding，将每个样本紧缩为连续有效前缀并按 batch 动态右对齐。

    由于 Qwen3-VL 为因果解码器且 `position_ids` 仅对有效 token 单调递增，将中间无效 padding
    移至尾部并裁掉 batch 全无效列在数学上与定长 546 padding 严格等价，且能消除 80%~90% 的冷缓存空算。
    """
    if mask.numel() == 0 or bool(mask.all().item()):
        return input_ids, mask
    if prefix_drop > 0 and (mask.shape[1] < prefix_drop or not bool(mask[:, :prefix_drop].all().item())):
        return input_ids, mask

    batch_size = input_ids.shape[0]
    valid_rows = [input_ids[i][mask[i]] for i in range(batch_size)]
    max_valid = max((int(row.shape[0]) for row in valid_rows), default=1)
    if max_valid == 0:
        return input_ids, mask

    compact_ids = input_ids.new_zeros((batch_size, max_valid))
    compact_mask = torch.zeros((batch_size, max_valid), device=mask.device, dtype=torch.bool)
    for i, row in enumerate(valid_rows):
        n = int(row.shape[0])
        if n > 0:
            compact_ids[i, :n] = row
            compact_mask[i, :n] = True
    return compact_ids, compact_mask


def drop_vision_tower(model: nn.Module) -> nn.Module:
    """原地丢弃 Qwen3-VL 视觉塔（幂等），纯文生图场景无损节省显存。

    支持直接传入 `Qwen3VLForConditionalGeneration`、`Qwen3VLModel` 或 `Qwen3VLConditioner`。
    """
    target = getattr(model, "qwen", model)
    inner = getattr(target, "model", None)
    if inner is not None and hasattr(inner, "visual") and inner.visual is not None:
        inner.visual = None
    elif hasattr(target, "visual") and target.visual is not None:
        target.visual = None
    return model


def _is_visual_key(key: str) -> bool:
    return key.startswith("visual.") or key.startswith("model.visual.")


def normalize_qwen3_vl_key(key: str) -> str:
    """将 ComfyUI 扁平键名（`model.` / `visual.`）映射至 HF `Qwen3VLForConditionalGeneration` 布局。"""
    if key.startswith("model.language_model.") or key.startswith("model.visual."):
        return key
    if key.startswith("visual."):
        return "model.visual." + key[len("visual.") :]
    if key.startswith("language_model."):
        return "model." + key
    if key.startswith("model."):
        return "model.language_model." + key[len("model.") :]
    return key


def convert_comfyui_qwen3vl_state_dict(
    sd: dict[str, Tensor],
    *,
    skip_vision: bool = True,
) -> dict[str, Tensor]:
    """转换键名并可选剔除视觉塔权重。"""
    converted: dict[str, Tensor] = {}
    for key, value in sd.items():
        if skip_vision and _is_visual_key(key):
            continue
        converted[normalize_qwen3_vl_key(key)] = value
    return converted


def _stream_load_qwen3_vl_state_dict(
    model_path: Union[str, Path],
    *,
    device: Union[str, torch.device],
    dtype: Optional[torch.dtype],
    disable_mmap: bool = True,
    skip_vision: bool = True,
) -> dict[str, Tensor]:
    """流式读取 safetensors 权重：启用 `skip_vision` 时直接跳过视觉塔张量，完全不读入内存。"""
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Text encoder checkpoint not found / 未找到文本编码器权重: {p}")
    files = resolve_safetensors_files(p)
    target_device = torch.device(device)
    state_dict: dict[str, Tensor] = {}
    skipped_visual = 0

    for file_path in files:
        with sd_runtime.open_safetensors(file_path, disable_numpy_memmap=disable_mmap) as reader:
            for key in reader.keys():
                if skip_vision and _is_visual_key(key):
                    skipped_visual += 1
                    continue
                tensor = reader.get_tensor(key)
                if dtype is not None and tensor.is_floating_point():
                    tensor = tensor.to(device=target_device, dtype=dtype)
                else:
                    tensor = tensor.to(device=target_device)
                state_dict[normalize_qwen3_vl_key(key)] = tensor

    if skipped_visual > 0:
        logger.info(
            "Skipped %d vision tower tensors while loading Qwen3-VL / 加载 Qwen3-VL 时已跳过 %d 个视觉塔张量",
            skipped_visual,
            skipped_visual,
        )
    return state_dict


def load_qwen3_vl_tokenizer(
    tokenizer_repo: str = QWEN3_VL_4B_INSTRUCT_REPO_ID,
    *,
    tokenizer_cache_dir: Optional[Union[str, Path]] = None,
    max_length: int = TextEncoderConfig.max_length,
) -> Any:
    """加载 Qwen3-VL 分词器，优先支持 `tokenizer_cache_dir` 离线本地目录或本地缓存目录。"""
    from transformers import AutoTokenizer

    if tokenizer_cache_dir is not None and str(tokenizer_cache_dir).strip():
        cache_path = Path(tokenizer_cache_dir)
        # 情况 1：用户直接指定了一个本地分词器目录
        if (cache_path / "tokenizer_config.json").is_file() or (cache_path / "tokenizer.json").is_file():
            logger.info("Loading Qwen3-VL tokenizer from local dir / 从本地目录加载分词器: %s", cache_path)
            return AutoTokenizer.from_pretrained(str(cache_path), model_max_length=max_length, local_files_only=True)

        # 情况 2：缓存根目录下的 `<repo_id>` 子目录（与 sd-scripts 约定一致）
        cached_sub = cache_path / tokenizer_repo.replace("/", "_")
        if cached_sub.is_dir() and (
            (cached_sub / "tokenizer_config.json").is_file() or (cached_sub / "tokenizer.json").is_file()
        ):
            logger.info("Loading Qwen3-VL tokenizer from cache / 从缓存加载分词器: %s", cached_sub)
            return AutoTokenizer.from_pretrained(str(cached_sub), model_max_length=max_length, local_files_only=True)

        # 情况 3：首次在线拉取并持久化到缓存目录
        logger.info("Fetching Qwen3-VL tokenizer (%s) and caching to %s / 拉取并缓存分词器", tokenizer_repo, cached_sub)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_repo, model_max_length=max_length)
        cached_sub.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(cached_sub))
        return tokenizer

    # 未配置 tokenizer_cache_dir：支持 tokenizer_repo 本身为本地路径或 HF Repo ID
    repo_path = Path(tokenizer_repo)
    if repo_path.is_dir():
        return AutoTokenizer.from_pretrained(str(repo_path), model_max_length=max_length, local_files_only=True)
    return AutoTokenizer.from_pretrained(tokenizer_repo, model_max_length=max_length)


def load_qwen3_vl_model(
    model_path: Union[str, Path],
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: Union[str, torch.device] = "cpu",
    disable_mmap: bool = True,
    drop_vision: bool = True,
    config_dict: Optional[dict[str, Any]] = None,
) -> nn.Module:
    """从内置配置构建 Qwen3-VL-4B 并从本地 safetensors 流式加载语言模型权重。"""
    from accelerate import init_empty_weights
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    config = Qwen3VLConfig.from_dict(config_dict or QWEN3_VL_4B_INSTRUCT_CONFIG)
    with init_empty_weights():
        model = Qwen3VLForConditionalGeneration._from_config(config)

    if drop_vision:
        drop_vision_tower(model)

    logger.info(
        "Loading text encoder (Qwen3-VL-4B) from %s / 正在加载文本编码器 (Qwen3-VL-4B): %s",
        model_path,
        model_path,
    )
    sd = _stream_load_qwen3_vl_state_dict(
        model_path,
        device=device,
        dtype=dtype,
        disable_mmap=disable_mmap,
        skip_vision=drop_vision,
    )

    info = model.load_state_dict(sd, strict=False, assign=True)
    # Qwen3-VL-4B 词嵌入与 lm_head 共享权重（tie_word_embeddings=true），checkpoint 常省略 lm_head.weight
    model.tie_weights()

    unexpected = list(info.unexpected_keys)
    missing = [k for k in info.missing_keys if k != "lm_head.weight"]
    if unexpected or missing:
        raise RuntimeError(
            f"Qwen3-VL checkpoint key mismatch / Qwen3-VL 权重键名不匹配: "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}"
        )

    # 权重在流式加载时已按目标 dtype 转换；仅迁移设备，避免将非持久化 FP32 缓冲（如 rotary_emb.inv_freq）截断为 BF16
    model.to(device=device)
    return model.eval().requires_grad_(False)


class Qwen3VLConditioner(nn.Module):
    """Krea 2 文本条件编码器封装。

    支持两种输入：
    - `encode_tokens(input_ids, attention_mask)`：直接编码已按官方模板分词的张量（供 Dataset/Strategy 复用）。
    - `forward(texts)`：按官方模板分词并编码（供预览采样与独立调用）。
    """

    def __init__(
        self,
        qwen: nn.Module,
        tokenizer: Any,
        *,
        max_length: int = TextEncoderConfig.max_length,
        select_layers: Sequence[int] = KREA2_SELECT_LAYERS,
        prefix: str = PROMPT_TEMPLATE_PREFIX,
        suffix: str = PROMPT_TEMPLATE_SUFFIX,
        prefix_drop_tokens: int = PROMPT_TEMPLATE_PREFIX_DROP_TOKENS,
        suffix_token_len: int = PROMPT_TEMPLATE_SUFFIX_TOKEN_LEN,
    ) -> None:
        super().__init__()
        self.qwen = qwen.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.select_layers = tuple(int(i) for i in select_layers)
        self.prompt_template_encode_prefix = prefix
        self.prompt_template_encode_suffix = suffix
        self.prompt_template_encode_start_idx = int(prefix_drop_tokens)
        self.prompt_template_encode_suffix_start_idx = int(suffix_token_len)

        # 预分词固定模板 suffix，避免每次前向重复分词
        self._suffix_ids: Optional[Tensor] = None
        self._suffix_mask: Optional[Tensor] = None

    @property
    def device(self) -> torch.device:
        try:
            return next(self.qwen.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        try:
            return next(self.qwen.parameters()).dtype
        except StopIteration:
            return torch.bfloat16

    def drop_vision_tower(self) -> "Qwen3VLConditioner":
        """丢弃底层 Qwen3-VL 视觉塔（幂等）。"""
        drop_vision_tower(self.qwen)
        return self

    def _get_suffix_tokens(self) -> tuple[Tensor, Tensor]:
        if self._suffix_ids is None or self._suffix_mask is None:
            encoded = self.tokenizer(
                [self.prompt_template_encode_suffix],
                return_tensors="pt",
                add_special_tokens=False,
            )
            self._suffix_ids = encoded["input_ids"].to(dtype=torch.long)
            self._suffix_mask = encoded["attention_mask"].to(dtype=torch.bool)
        return self._suffix_ids, self._suffix_mask

    def tokenize_prompts(self, text: Union[str, list[str]]) -> tuple[Tensor, Tensor]:
        """按 Krea 2 官方模板对文本列表动态分词，返回 `(input_ids, attention_mask)`（CPU int64 / bool）。"""
        prompts = [text] if isinstance(text, str) else list(text)
        prefixed = [self.prompt_template_encode_prefix + item for item in prompts]
        prefix_max_len = self.max_length + self.prompt_template_encode_start_idx - self.prompt_template_encode_suffix_start_idx
        inputs = self.tokenizer(
            prefixed,
            truncation=True,
            return_length=False,
            return_overflowing_tokens=False,
            padding=True,
            max_length=prefix_max_len,
            return_tensors="pt",
        )
        suffix_ids, suffix_mask = self._get_suffix_tokens()
        batch_size = len(prompts)
        input_ids = torch.cat([inputs["input_ids"].to(dtype=torch.long), suffix_ids.expand(batch_size, -1)], dim=1)
        mask = torch.cat([inputs["attention_mask"].to(dtype=torch.bool), suffix_mask.expand(batch_size, -1)], dim=1)
        return input_ids, mask

    def _forward_hidden_states(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        position_ids: Tensor,
        *,
        all_valid: bool = False,
    ) -> tuple[Tensor, ...]:
        """执行文本前向并返回全部层隐藏态。

        当底层为 `Qwen3VLForConditionalGeneration` 时直接调用 `model.language_model`，
        与整模前向逐比特数值一致，同时跳过无用的 151,936 维 `lm_head` 投影以节省显存与耗时。
        """
        inner_model = getattr(self.qwen, "model", None)
        language_model = getattr(inner_model, "language_model", None) if inner_model is not None else None
        if language_model is not None:
            # 无 padding 时传 attention_mask=None，跳过 4D mask 构造以启用纯因果高效 SDPA 路径
            outputs = language_model(
                input_ids=input_ids,
                attention_mask=None if all_valid else attention_mask,
                position_ids=position_ids,
                use_cache=False,
                output_hidden_states=True,
            )
        else:
            outputs = self.qwen(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
            )
        return outputs.hidden_states

    @torch.no_grad()
    def encode_tokens(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        *,
        compact: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """将已分词的 `(input_ids, attention_mask)` 编码为 12 层堆叠隐藏态。

        Args:
            input_ids: `(B, seq_full)` 含模板前缀、prompt、padding 与 suffix 的完整 token 序列。
            attention_mask: `(B, seq_full)` 有效 token 掩码。
            compact: True 时剔除前缀后的中间 padding，输出紧凑 varlen 前缀序列 `(B, max_valid, L, D)`。
        Returns:
            `(hiddens, mask)`: `hiddens` 为 `(B, seq', len(select_layers), hidden_dim)`，`mask` 为 `(B, seq')` bool。
        """
        device = self.device
        prefix_idx = self.prompt_template_encode_start_idx
        # 先在输入所在设备（通常为 CPU）紧缩中间 padding，避免无用 H2D 传输与 GPU 同步
        input_ids = input_ids.to(dtype=torch.long)
        mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)
        if compact:
            input_ids, mask = _compact_token_batch(input_ids, mask, prefix_idx)
        all_valid = mask.numel() > 0 and bool(mask.all().item())
        input_ids = input_ids.to(device=device, non_blocking=True)
        mask = mask.to(device=device, non_blocking=True)
        position_ids = build_monotonic_position_ids(mask)

        hidden_states = self._forward_hidden_states(input_ids, mask, position_ids, all_valid=all_valid)
        hiddens = torch.stack([hidden_states[i] for i in self.select_layers], dim=2)

        if prefix_idx > 0 and hiddens.shape[1] > prefix_idx:
            hiddens = hiddens[:, prefix_idx:]
            mask = mask[:, prefix_idx:]

        if compact:
            return gather_valid_text(hiddens, mask)
        return hiddens, mask

    @torch.no_grad()
    def forward(
        self,
        text: Union[str, list[str]],
        *,
        compact: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """编码提示词文本列表，返回 `(hiddens, mask)`。"""
        input_ids, mask = self.tokenize_prompts(text)
        return self.encode_tokens(input_ids, mask, compact=compact)


def load_qwen3_vl_conditioner(
    model_path: Union[str, Path],
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: Union[str, torch.device] = "cpu",
    max_length: int = TextEncoderConfig.max_length,
    select_layers: Sequence[int] = KREA2_SELECT_LAYERS,
    tokenizer_repo: str = QWEN3_VL_4B_INSTRUCT_REPO_ID,
    tokenizer_cache_dir: Optional[Union[str, Path]] = None,
    disable_mmap: bool = True,
    drop_vision: bool = True,
) -> Qwen3VLConditioner:
    """加载 Krea 2 使用的 Qwen3-VL-4B 条件编码器（默认跳过/丢弃视觉塔）。"""
    qwen = load_qwen3_vl_model(
        model_path,
        dtype=dtype,
        device=device,
        disable_mmap=disable_mmap,
        drop_vision=drop_vision,
    )
    tokenizer = load_qwen3_vl_tokenizer(
        tokenizer_repo,
        tokenizer_cache_dir=tokenizer_cache_dir,
        max_length=max_length,
    )
    conditioner = Qwen3VLConditioner(
        qwen,
        tokenizer,
        max_length=max_length,
        select_layers=select_layers,
    )
    return conditioner.eval().requires_grad_(False)
