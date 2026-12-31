"""Krea 2 (K2) DatasetGroup 策略实现：分词、VAE 潜变量缓存、文本编码与 varlen 文本特征缓存。

架构边界：所有 `library.strategy_base` 基类均经由 `amecore.bridge.sd_runtime` 获取，
严禁直接 `import library.*`。
"""
from __future__ import annotations

import logging
import os
import random
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import Tensor

from amecore.bridge import sd_runtime
from amecore.models.krea2.encoder import (
    KREA2_SELECT_LAYERS,
    PROMPT_TEMPLATE_PREFIX,
    PROMPT_TEMPLATE_PREFIX_DROP_TOKENS,
    PROMPT_TEMPLATE_SUFFIX,
    PROMPT_TEMPLATE_SUFFIX_TOKEN_LEN,
    QWEN3_VL_4B_INSTRUCT_REPO_ID,
    TextEncoderConfig,
    gather_valid_text,
    load_qwen3_vl_tokenizer,
)

logger = logging.getLogger(__name__)

_STRATEGY_BASES = sd_runtime.get_strategy_base_classes()
_TokenizeStrategyBase = _STRATEGY_BASES["TokenizeStrategy"]
_TextEncodingStrategyBase = _STRATEGY_BASES["TextEncodingStrategy"]
_LatentsCachingStrategyBase = _STRATEGY_BASES["LatentsCachingStrategy"]
_TextEncoderOutputsCachingStrategyBase = _STRATEGY_BASES["TextEncoderOutputsCachingStrategy"]

KREA2_LATENTS_NPZ_SUFFIX = "_krea2.npz"
KREA2_TEXT_ENCODER_OUTPUTS_NPZ_SUFFIX = "_krea2_te.npz"
KREA2_VAE_SCALE_FACTOR = 8


def bf16_to_uint16(tensor: Tensor) -> np.ndarray:
    """将张量转为 bf16 原始位（uint16 numpy 数组），以在 `.npz` 中无损紧凑存储 bf16。"""
    return tensor.to(torch.bfloat16).contiguous().cpu().view(torch.int16).numpy().view(np.uint16)


def uint16_to_float32(array: np.ndarray) -> np.ndarray:
    """将 uint16 bf16 位模式精确还原为 float32 numpy 数组。"""
    return (array.astype(np.uint32) << 16).view(np.float32)


def _pad_variable_embeds(embeds_list: Sequence[Tensor]) -> tuple[Tensor, Tensor]:
    """将变长嵌入列表（每项 `[L_i, ...]`）右补零对齐为 batch 张量与 int32 掩码。"""
    batch_size = len(embeds_list)
    max_len = max((int(e.shape[0]) for e in embeds_list), default=1)
    if max_len == 0:
        max_len = 1
    ref = embeds_list[0]
    padded = ref.new_zeros((batch_size, max_len, *ref.shape[1:]))
    mask = torch.zeros((batch_size, max_len), device=ref.device, dtype=torch.int32)
    for i, item in enumerate(embeds_list):
        length = int(item.shape[0])
        if length > 0:
            padded[i, :length] = item
            mask[i, :length] = 1
    return padded, mask


class Krea2TokenizeStrategy(_TokenizeStrategyBase):
    """Krea 2 分词策略：套用官方 Qwen3-VL 系统模板并支持 `tokenizer_cache_dir` 离线加载。"""

    def __init__(
        self,
        max_length: int = TextEncoderConfig.max_length,
        tokenizer_cache_dir: Optional[str] = None,
        *,
        tokenizer_repo: str = QWEN3_VL_4B_INSTRUCT_REPO_ID,
        tokenizer: Any = None,
    ) -> None:
        self.max_length = int(max_length)
        self.tokenizer_cache_dir = tokenizer_cache_dir
        self.tokenizer_repo = tokenizer_repo
        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else load_qwen3_vl_tokenizer(
                tokenizer_repo,
                tokenizer_cache_dir=tokenizer_cache_dir,
                max_length=self.max_length,
            )
        )
        self._suffix_ids: Optional[Tensor] = None
        self._suffix_mask: Optional[Tensor] = None

    def _get_suffix(self) -> tuple[Tensor, Tensor]:
        if self._suffix_ids is None or self._suffix_mask is None:
            encoded = self.tokenizer([PROMPT_TEMPLATE_SUFFIX], return_tensors="pt", add_special_tokens=False)
            self._suffix_ids = encoded["input_ids"].to(dtype=torch.long)
            self._suffix_mask = encoded["attention_mask"].to(dtype=torch.long)
        return self._suffix_ids, self._suffix_mask

    def tokenize(self, text: Union[str, List[str]]) -> List[Tensor]:
        """返回 `[input_ids [B, L_full], attention_mask [B, L_full]]`（int64）。"""
        prompts = [text] if isinstance(text, str) else list(text)
        prefixed = [PROMPT_TEMPLATE_PREFIX + item for item in prompts]
        prefix_max_len = self.max_length + PROMPT_TEMPLATE_PREFIX_DROP_TOKENS - PROMPT_TEMPLATE_SUFFIX_TOKEN_LEN
        inputs = self.tokenizer(
            prefixed,
            truncation=True,
            return_length=False,
            return_overflowing_tokens=False,
            padding="max_length",
            max_length=prefix_max_len,
            return_tensors="pt",
        )
        suffix_ids, suffix_mask = self._get_suffix()
        batch_size = len(prompts)
        input_ids = torch.cat([inputs["input_ids"].to(dtype=torch.long), suffix_ids.expand(batch_size, -1)], dim=1)
        attention_mask = torch.cat([inputs["attention_mask"].to(dtype=torch.long), suffix_mask.expand(batch_size, -1)], dim=1)
        return [input_ids, attention_mask]


class Krea2TextEncodingStrategy(_TextEncodingStrategyBase):
    """Krea 2 文本编码策略：调用 Qwen3VLConditioner 提取紧凑 varlen 12 层隐藏态并支持缓存态 caption dropout。"""

    def __init__(self, num_select_layers: int = len(KREA2_SELECT_LAYERS)) -> None:
        self.num_select_layers = int(num_select_layers)

    def encode_tokens(
        self,
        tokenize_strategy: Any,
        models: List[Any],
        tokens: List[Tensor],
    ) -> List[Tensor]:
        """
        Args:
            models: `[Qwen3VLConditioner]`
            tokens: `[input_ids [B, L_full], attention_mask [B, L_full]]`
        Returns:
            `[prompt_embeds [B, L_valid_max, L_sel, D], attn_mask [B, L_valid_max] int32]`
        """
        encoder = models[0]
        input_ids, attention_mask = tokens[0], tokens[1]
        if hasattr(encoder, "encode_tokens"):
            hiddens, mask = encoder.encode_tokens(input_ids, attention_mask, compact=True)
        else:
            # 兜底支持直接传入原始 HF 模型（便于轻量测试）
            device = next(encoder.parameters()).device
            ids = input_ids.to(device=device, dtype=torch.long)
            m = attention_mask.to(device=device, dtype=torch.bool)
            pos = (m.long().cumsum(dim=-1) - 1).clamp(min=0)
            outputs = encoder(input_ids=ids, attention_mask=m, position_ids=pos, output_hidden_states=True)
            hiddens = torch.stack([outputs.hidden_states[i] for i in KREA2_SELECT_LAYERS], dim=2)
            if hiddens.shape[1] > PROMPT_TEMPLATE_PREFIX_DROP_TOKENS:
                hiddens = hiddens[:, PROMPT_TEMPLATE_PREFIX_DROP_TOKENS:]
                m = m[:, PROMPT_TEMPLATE_PREFIX_DROP_TOKENS:]
            hiddens, mask = gather_valid_text(hiddens, m)
        return [hiddens, mask.to(dtype=torch.int32)]

    def drop_cached_text_encoder_outputs(
        self,
        prompt_embeds: Tensor,
        attn_mask: Tensor,
        uncond_embeds: Tensor,
        uncond_mask: Tensor,
        caption_dropout_rates: Optional[Tensor] = None,
    ) -> List[Tensor]:
        """对缓存文本特征执行 caption dropout：被丢弃样本替换为预缓存的 `""` 无条件嵌入。

        兼容 3D `[B, L, L_sel * D]`（经 DatasetGroup collate）与 4D `[B, L, L_sel, D]`。
        """
        if caption_dropout_rates is None or bool(torch.all(caption_dropout_rates == 0.0).item()):
            return [prompt_embeds, attn_mask]

        selected: list[Tensor] = []
        for i in range(prompt_embeds.shape[0]):
            if random.random() < float(caption_dropout_rates[i].item()):
                selected.append(uncond_embeds[i][uncond_mask[i].bool()])
            else:
                selected.append(prompt_embeds[i][attn_mask[i].bool()])
        padded_embeds, padded_mask = _pad_variable_embeds(selected)
        return [padded_embeds, padded_mask]


class Krea2TextEncoderOutputsCachingStrategy(_TextEncoderOutputsCachingStrategyBase):
    """Krea 2 varlen 文本特征缓存策略（后缀 `_krea2_te.npz`）。

    磁盘紧凑格式（无 padding、bf16-in-uint16 减半体积、完整支持多行候选描述与缓存态 caption dropout）：
    - `num_candidates`: int32 标量
    - `prompt_embeds_{k}`: uint16 `[L_k, num_layers, hidden_dim]`
    - `attn_mask_{k}`: int32 `[L_k]`
    - `caption_{k}`: str（用于校验描述变更）
    - `uncond_embeds`: uint16 `[L_u, num_layers, hidden_dim]`
    - `uncond_mask`: int32 `[L_u]`
    - `caption_dropout_rate`: float32 标量

    向 `DatasetGroup` 返回时将 `[L, num_layers, hidden_dim]` 展平为 2D `[L, num_layers * hidden_dim]`，
    使上游 `dataset.py` 的 `none_or_stack_elements` 能在任意 `batch_size` 下按 dim=0 精确右补零；
    模型插件在消费时自动还原为 `[B, L, num_layers, hidden_dim]`。
    """

    KREA2_TEXT_ENCODER_OUTPUTS_NPZ_SUFFIX = KREA2_TEXT_ENCODER_OUTPUTS_NPZ_SUFFIX

    def __init__(
        self,
        cache_to_disk: bool,
        batch_size: Optional[int],
        skip_disk_cache_validity_check: bool,
        is_partial: bool = False,
    ) -> None:
        super().__init__(cache_to_disk, batch_size, skip_disk_cache_validity_check, is_partial)
        self._uncond_embeds: Optional[Tensor] = None  # [L_u, num_layers, hidden_dim] bf16 on CPU

    @property
    def supports_multiple_caption_candidates(self) -> bool:
        return True

    def get_outputs_npz_path(self, image_abs_path: str) -> str:
        return os.path.splitext(image_abs_path)[0] + self.KREA2_TEXT_ENCODER_OUTPUTS_NPZ_SUFFIX

    def is_disk_cached_outputs_expected(self, npz_path: str, captions: Optional[List[str]] = None) -> bool:
        if not self.cache_to_disk or not os.path.exists(npz_path):
            return False
        if self.skip_disk_cache_validity_check:
            return True

        try:
            with np.load(npz_path) as npz:
                for key in ("num_candidates", "uncond_embeds", "uncond_mask", "caption_dropout_rate"):
                    if key not in npz:
                        return False
                num_candidates = int(npz["num_candidates"])
                if captions is not None and num_candidates != len(captions):
                    return False
                for k in range(num_candidates):
                    for key in (f"prompt_embeds_{k}", f"attn_mask_{k}", f"caption_{k}"):
                        if key not in npz:
                            return False
                    if captions is not None and str(npz[f"caption_{k}"]) != captions[k]:
                        return False
        except Exception as exc:
            logger.error("Failed reading Krea 2 TE cache / 读取文本缓存失败: %s (%s)", npz_path, exc)
            raise
        return True

    @staticmethod
    def _to_2d_float32(array_u16: np.ndarray) -> np.ndarray:
        arr = uint16_to_float32(array_u16)
        if arr.ndim == 3:
            return arr.reshape(arr.shape[0], -1)
        return arr

    def load_outputs_npz(self, npz_path: str, candidate_index: int = 0) -> List[np.ndarray]:
        """加载指定候选描述的紧凑文本嵌入，返回 `[prompt_embeds 2D, attn_mask 1D, uncond_embeds 2D, uncond_mask 1D, dropout_rate]`。"""
        with np.load(npz_path) as data:
            num_candidates = int(data["num_candidates"])
            if candidate_index >= num_candidates:
                raise ValueError(
                    f"Cached Krea 2 text outputs have {num_candidates} candidate(s), requested {candidate_index}: {npz_path} / "
                    f"缓存的文本特征仅有 {num_candidates} 个候选描述，但请求了索引 {candidate_index}"
                )
            prompt_embeds = self._to_2d_float32(data[f"prompt_embeds_{candidate_index}"])
            attn_mask = data[f"attn_mask_{candidate_index}"].astype(np.int32, copy=False)
            uncond_embeds = self._to_2d_float32(data["uncond_embeds"])
            uncond_mask = data["uncond_mask"].astype(np.int32, copy=False)
            caption_dropout_rate = np.array(data["caption_dropout_rate"], dtype=np.float32)
        return [prompt_embeds, attn_mask, uncond_embeds, uncond_mask, caption_dropout_rate]

    def get_uncond_embeds(
        self,
        tokenize_strategy: Any,
        models: List[Any],
        text_encoding_strategy: Any,
    ) -> Tensor:
        """编码一次空提示词 `""` 并常驻缓存，供所有样本的缓存态 caption dropout 复用。"""
        if self._uncond_embeds is None:
            with torch.no_grad():
                tokens = tokenize_strategy.tokenize("")
                embeds, mask = text_encoding_strategy.encode_tokens(tokenize_strategy, models, tokens)
            self._uncond_embeds = embeds[0][mask[0].bool()].to(torch.bfloat16).cpu()
            logger.debug(
                "Encoded Krea 2 unconditional prompt (''): %d tokens / 已编码空提示词无条件嵌入（%d tokens）",
                self._uncond_embeds.shape[0],
                self._uncond_embeds.shape[0],
            )
        return self._uncond_embeds

    def cache_batch_outputs(
        self,
        tokenize_strategy: Any,
        models: List[Any],
        text_encoding_strategy: Any,
        infos: List,
        captions: List[str],
    ) -> None:
        self.cache_batch_outputs_multi(tokenize_strategy, models, text_encoding_strategy, infos, [[c] for c in captions])

    def cache_batch_outputs_multi(
        self,
        tokenize_strategy: Any,
        models: List[Any],
        text_encoding_strategy: Any,
        infos: List,
        captions_list: List[List[str]],
    ) -> None:
        uncond_embeds = self.get_uncond_embeds(tokenize_strategy, models, text_encoding_strategy)
        uncond_np = bf16_to_uint16(uncond_embeds)
        uncond_mask_np = np.ones(uncond_embeds.shape[0], dtype=np.int32)
        uncond_2d_f32 = self._to_2d_float32(uncond_np)

        flat_captions = [caption for captions in captions_list for caption in captions]
        chunk_size = max(1, int(self.batch_size)) if self.batch_size else len(flat_captions)
        encoded_embeds: list[np.ndarray] = []
        encoded_masks: list[np.ndarray] = []
        for start in range(0, len(flat_captions), chunk_size):
            chunk = flat_captions[start : start + chunk_size]
            tokens = tokenize_strategy.tokenize(chunk)
            with torch.no_grad():
                chunk_embeds, chunk_mask = text_encoding_strategy.encode_tokens(tokenize_strategy, models, tokens)
            for idx in range(len(chunk)):
                length = int(chunk_mask[idx].sum().item())
                encoded_embeds.append(bf16_to_uint16(chunk_embeds[idx, :length]))
                encoded_masks.append(np.ones(length, dtype=np.int32))

        offset = 0
        for info, captions in zip(infos, captions_list):
            count = len(captions)
            embeds_list = encoded_embeds[offset : offset + count]
            mask_list = encoded_masks[offset : offset + count]
            offset += count
            caption_dropout_rate = np.array(getattr(info, "caption_dropout_rate", 0.0), dtype=np.float32)

            if self.cache_to_disk:
                arrays: dict[str, Any] = {
                    "num_candidates": np.array(len(captions), dtype=np.int32),
                    "uncond_embeds": uncond_np,
                    "uncond_mask": uncond_mask_np,
                    "caption_dropout_rate": caption_dropout_rate,
                }
                for k, (embeds_k, mask_k, caption_k) in enumerate(zip(embeds_list, mask_list, captions)):
                    arrays[f"prompt_embeds_{k}"] = embeds_k
                    arrays[f"attn_mask_{k}"] = mask_k
                    arrays[f"caption_{k}"] = np.array(caption_k)
                np.savez(info.text_encoder_outputs_npz, **arrays)
            else:
                info.text_encoder_outputs = [
                    (
                        self._to_2d_float32(embeds_k),
                        mask_k,
                        uncond_2d_f32,
                        uncond_mask_np,
                        caption_dropout_rate,
                    )
                    for embeds_k, mask_k in zip(embeds_list, mask_list)
                ]


class Krea2LatentsCachingStrategy(_LatentsCachingStrategyBase):
    """Krea 2 潜变量缓存策略：复用 Qwen-Image VAE（支持 2D/3D、chunk 与 disable_cache），后缀 `_krea2.npz`。"""

    KREA2_LATENTS_NPZ_SUFFIX = KREA2_LATENTS_NPZ_SUFFIX

    def __init__(self, cache_to_disk: bool, batch_size: int, skip_disk_cache_validity_check: bool) -> None:
        super().__init__(cache_to_disk, batch_size, skip_disk_cache_validity_check)

    @property
    def cache_suffix(self) -> str:
        return self.KREA2_LATENTS_NPZ_SUFFIX

    def get_latents_npz_path(self, absolute_path: str, image_size: Tuple[int, int]) -> str:
        return os.path.splitext(absolute_path)[0] + f"_{image_size[0]:04d}x{image_size[1]:04d}" + self.KREA2_LATENTS_NPZ_SUFFIX

    def is_disk_cached_latents_expected(
        self, bucket_reso: Tuple[int, int], npz_path: str, flip_aug: bool, alpha_mask: bool
    ) -> bool:
        return self._default_is_disk_cached_latents_expected(
            KREA2_VAE_SCALE_FACTOR, bucket_reso, npz_path, flip_aug, alpha_mask, multi_resolution=True
        )

    def load_latents_from_disk(
        self, npz_path: str, bucket_reso: Tuple[int, int]
    ) -> Tuple[Optional[np.ndarray], Optional[List[int]], Optional[List[int]], Optional[np.ndarray], Optional[np.ndarray]]:
        return self._default_load_latents_from_disk(KREA2_VAE_SCALE_FACTOR, npz_path, bucket_reso)

    def cache_batch_latents(
        self,
        vae: Any,
        image_infos: List,
        flip_aug: bool,
        alpha_mask: bool,
        random_crop: bool,
    ) -> None:
        vae_device = vae.device
        vae_dtype = vae.dtype

        def encode_by_vae(img_tensor: Tensor) -> Tensor:
            # Qwen-Image VAE（2D 或 3D）内部完成 (z - mean) / std 归一化；统一输出 4D [B, 16, H/8, W/8]
            latents = vae.encode_pixels_to_latents(img_tensor)
            if latents.ndim == 5 and latents.shape[2] == 1:
                latents = latents.squeeze(2)
            return latents.to("cpu")

        self._default_cache_batch_latents(
            encode_by_vae,
            vae_device,
            vae_dtype,
            image_infos,
            flip_aug,
            alpha_mask,
            random_crop,
            multi_resolution=True,
        )
        sd_runtime.clean_memory_on_device(vae_device)
