"""ameCORE 统一 Batch 契约、策略包与数据提供者协议。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader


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
