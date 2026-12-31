"""ameCORE 统一 Batch 契约、策略包与数据提供者协议。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader


def _move_obj(obj: Any, device: Any, dtype: Any = None) -> Any:
    import torch

    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        if dtype is not None and obj.is_floating_point():
            return obj.to(device=device, dtype=dtype, non_blocking=True)
        return obj.to(device=device, non_blocking=True)
    if isinstance(obj, list):
        return [_move_obj(item, device, dtype) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_move_obj(item, device, dtype) for item in obj)
    return obj


@dataclass
class Batch:
    """跨模型统一的训练/验证 Batch 数据结构。

    除常规图文训练字段外，预留 `cond_latents`（多图参考/编辑）与 `frame_counts`（多帧/视频）。
    """

    latents: Optional["torch.Tensor"] = None
    images: Optional["torch.Tensor"] = None
    text_embeds: Optional[Any] = None
    text_mask: Optional["torch.Tensor"] = None
    input_ids: Optional[Any] = None
    captions: list[str] = field(default_factory=list)
    alpha_mask: Optional["torch.Tensor"] = None
    loss_weights: Optional["torch.Tensor"] = None
    subset_id: Optional[list[tuple[int, int]]] = None
    image_keys: list[str] = field(default_factory=list)
    original_sizes: Optional["torch.Tensor"] = None
    target_sizes: Optional["torch.Tensor"] = None
    timestep_offset: Optional["torch.Tensor"] = None
    caption_dropout_rate: Optional["torch.Tensor"] = None
    raw_batch: dict[str, Any] = field(default_factory=dict)

    # 面向多图编辑 / 视频扩展预留的可选字段
    cond_latents: Optional["torch.Tensor"] = None
    frame_counts: Optional["torch.Tensor"] = None

    @property
    def batch_size(self) -> int:
        if self.latents is not None:
            return int(self.latents.shape[0])
        if self.images is not None:
            return int(self.images.shape[0])
        if self.image_keys:
            return len(self.image_keys)
        if self.captions:
            return len(self.captions)
        return 0

    def to(self, device: Any, dtype: Any = None) -> "Batch":
        """将张量字段迁移到目标设备（浮点张量可选转 dtype），返回新的 Batch 视图。"""
        return Batch(
            latents=_move_obj(self.latents, device, dtype),
            images=_move_obj(self.images, device, dtype),
            text_embeds=_move_obj(self.text_embeds, device, dtype),
            text_mask=_move_obj(self.text_mask, device, None),
            input_ids=_move_obj(self.input_ids, device, None),
            captions=self.captions,
            alpha_mask=_move_obj(self.alpha_mask, device, dtype),
            loss_weights=_move_obj(self.loss_weights, device, None),
            subset_id=self.subset_id,
            image_keys=self.image_keys,
            original_sizes=self.original_sizes,
            target_sizes=self.target_sizes,
            timestep_offset=_move_obj(self.timestep_offset, device, None),
            caption_dropout_rate=self.caption_dropout_rate,
            raw_batch=self.raw_batch,
            cond_latents=_move_obj(self.cond_latents, device, dtype),
            frame_counts=_move_obj(self.frame_counts, device, None),
        )


@dataclass
class StrategyBundle:
    """模型插件提供的分词、编码与缓存策略集合。"""

    tokenize_strategy: Any
    text_encoding_strategy: Any
    latents_caching_strategy: Optional[Any] = None
    text_encoder_outputs_caching_strategy: Optional[Any] = None


class DataProvider(ABC):
    """数据提供者抽象，隔离底层数据集实现与训练循环。"""

    train_dataset: Any
    val_dataset: Optional[Any]

    @abstractmethod
    def build_dataloader(
        self,
        *,
        is_validation: bool = False,
        num_workers: int = 0,
        persistent_workers: bool = False,
        shared_epoch: Any = None,
        shared_step: Any = None,
        seed: Optional[int] = None,
    ) -> "DataLoader":
        """构建训练或验证 DataLoader。"""

    @abstractmethod
    def to_batch(self, raw_batch: dict[str, Any], *, subset_timestep_offsets: Optional[dict[str, float]] = None) -> Batch:
        """将底层数据集产出的 dict 规范化为统一 Batch。"""
