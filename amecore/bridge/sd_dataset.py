"""组合复用 vendor/sd-scripts/library/dataset.py 与 config_util.py 的数据桥接层。

仅 amecore/bridge/ 允许导入 library.*；上层训练循环与插件只接触 Batch、StrategyBundle 与本模块接口。
"""
from __future__ import annotations

import argparse
import logging
import os
from multiprocessing import Value
from operator import itemgetter
from typing import Any, Optional

from amecore.bridge import ensure_vendor_paths
from amecore.config import TrainConfig
from amecore.data.protocol import Batch, DataProvider, StrategyBundle

logger = logging.getLogger(__name__)

# ConfigSanitizer.argparse_schema 中允许 None 的键；其余可选字符串键若为 None 必须省略，否则 voluptuous 报类型错
_NULLABLE_SANITIZER_KEYS = {
    "face_crop_aug_range",
    "resolution",
    "skip_image_resolution",
    "max_token_length",
}
_OPTIONAL_STR_KEYS = {
    "secondary_separator",
    "caption_prefix",
    "caption_suffix",
    "resize_interpolation",
    "class_tokens",
}


def install_strategies(bundle: StrategyBundle, *, reset: bool = True) -> None:
    """向 library.strategy_base 注册当前运行的策略单例（reset=True 支持同进程多次测试）。"""
    ensure_vendor_paths()
    from library import strategy_base

    pairs = [
        (strategy_base.TokenizeStrategy, bundle.tokenize_strategy),
        (strategy_base.TextEncodingStrategy, bundle.text_encoding_strategy),
        (strategy_base.LatentsCachingStrategy, bundle.latents_caching_strategy),
        (strategy_base.TextEncoderOutputsCachingStrategy, bundle.text_encoder_outputs_caching_strategy),
    ]
    for cls, instance in pairs:
        if reset:
            cls._strategy = None
        if instance is not None:
            cls.set_strategy(instance)


def _build_sanitizer_namespace(cfg: TrainConfig) -> argparse.Namespace:
    """构造严格满足 ConfigSanitizer.argparse_schema 的 Namespace。"""
    ns = cfg.to_namespace()
    data = vars(ns)
    cleaned: dict[str, Any] = {}
    for key, value in data.items():
        if value is None and key in _OPTIONAL_STR_KEYS and key not in _NULLABLE_SANITIZER_KEYS:
            continue
        cleaned[key] = value
    return argparse.Namespace(**cleaned)


class _TrainingDataset:
    """在样本读取前同步 epoch/step，保证多 worker 下分桶排列与续训顺序确定性。"""

    def __init__(self, dataset: Any, epoch: Any, step: Any) -> None:
        self.dataset = dataset
        self.epoch = epoch
        self.step = step

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        if hasattr(self.dataset, "set_current_epoch"):
            self.dataset.set_current_epoch(self.epoch.value)
        if hasattr(self.dataset, "set_current_step"):
            self.dataset.set_current_step(self.step.value)
        return self.dataset[index]


class SDDatasetProvider(DataProvider):
    """基于 sd-scripts DatasetGroup 的数据提供者，统一输出 Batch 并提供元数据统计。"""

    def __init__(
        self,
        train_dataset: Any,
        val_dataset: Optional[Any],
        *,
        cfg: TrainConfig,
        use_user_config: bool,
        use_dreambooth_method: bool = True,
    ) -> None:
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.use_user_config = use_user_config
        self.use_dreambooth_method = use_dreambooth_method
        self._subset_name_map: dict[tuple[int, int], str] = {}
        self._subset_attr_offsets: dict[tuple[int, int], float] = {}
        self._subset_caption_dropout: dict[tuple[int, int], float] = {}
        self._index_subsets()

    def _index_subsets(self) -> None:
        """索引 (dataset_idx, subset_idx) -> 目录名、custom_attributes 偏移与实时 caption_dropout_rate。"""
        for ds_idx, dataset in enumerate(getattr(self.train_dataset, "datasets", [])):
            for sub_idx, subset in enumerate(getattr(dataset, "subsets", [])):
                key = (ds_idx, sub_idx)
                image_dir = getattr(subset, "image_dir", None)
                if image_dir:
                    self._subset_name_map[key] = os.path.basename(os.path.normpath(str(image_dir)))
                raw_dropout = getattr(subset, "caption_dropout_rate", None)
                if raw_dropout is not None:
                    try:
                        self._subset_caption_dropout[key] = max(0.0, min(1.0, float(raw_dropout)))
                    except (TypeError, ValueError):
                        self._subset_caption_dropout[key] = 0.0
                custom = getattr(subset, "custom_attributes", None) or {}
                raw_offset = custom.get("timestep_offset")
                if raw_offset is None and isinstance(custom.get("timestep_sampling"), dict):
                    raw_offset = custom["timestep_sampling"].get("offset")
                if raw_offset is not None:
                    try:
                        self._subset_attr_offsets[key] = float(raw_offset)
                    except (TypeError, ValueError):
                        pass

    @classmethod
    def build(
        cls,
        cfg: TrainConfig,
        strategies: StrategyBundle,
        *,
        reso_step: int = 16,
        validation_seed: Optional[int] = None,
    ) -> "SDDatasetProvider":
        """构建训练与验证 DatasetGroup，完成分桶并校验缓存兼容性。"""
        ensure_vendor_paths()
        from library import config_util

        install_strategies(strategies, reset=True)
        ns = _build_sanitizer_namespace(cfg)
        use_user_config = bool(cfg.dataset_config)

        blueprint_generator = config_util.BlueprintGenerator(config_util.ConfigSanitizer(True, True, False, True))
        if use_user_config:
            logger.info("Loading dataset config / 加载数据集配置: %s", cfg.dataset_config)
            user_config = config_util.load_user_config(str(cfg.dataset_config))
        else:
            if not cfg.train_data_dir:
                raise ValueError("train_data_dir or dataset_config is required / 必须指定 train_data_dir 或 dataset_config")
            logger.info("Using DreamBooth dataset directory / 使用 DreamBooth 子目录结构: %s", cfg.train_data_dir)
            subsets = config_util.generate_dreambooth_subsets_config_by_subdirs(cfg.train_data_dir, cfg.reg_data_dir)
            if not subsets:
                raise ValueError(
                    f"No valid training subsets found under {cfg.train_data_dir} / "
                    f"在 {cfg.train_data_dir} 下未发现有效的 <repeats>_<name> 训练子目录"
                )
            user_config = {"datasets": [{"subsets": subsets}]}

        gen_kwargs = {"validation_seed": validation_seed} if validation_seed is not None else {}
        blueprint = blueprint_generator.generate(user_config, ns, **gen_kwargs)
        train_group, val_group = config_util.generate_dataset_group_by_blueprint(blueprint.dataset_group)

        if len(train_group) == 0:
            raise ValueError("Training dataset is empty / 训练数据集为空，请检查图片路径与分桶设置")

        if reso_step > 0:
            train_group.verify_bucket_reso_steps(reso_step)
            if val_group is not None:
                val_group.verify_bucket_reso_steps(reso_step)

        if cfg.cache_latents:
            if not train_group.is_latent_cacheable():
                raise ValueError(
                    "cache_latents cannot be used with color_aug or random_crop / "
                    "启用潜变量缓存时不可同时启用 color_aug 或 random_crop"
                )
            if val_group is not None and not val_group.is_latent_cacheable():
                raise ValueError(
                    "cache_latents cannot be used with validation color_aug or random_crop / "
                    "验证集启用潜变量缓存时不可同时启用 color_aug 或 random_crop"
                )

        if cfg.cache_text_encoder_outputs:
            te_strategy = strategies.text_encoder_outputs_caching_strategy
            supports_multi = bool(getattr(te_strategy, "supports_multiple_caption_candidates", False))
            if not train_group.is_text_encoder_output_cacheable(
                cache_supports_dropout=True,
                supports_multiple_caption_candidates=supports_multi,
            ):
                raise ValueError(
                    "cache_text_encoder_outputs conflicts with shuffle_caption, token_warmup_step or caption_tag_dropout_rate / "
                    "文本编码缓存与 shuffle_caption / token_warmup_step / caption_tag_dropout_rate 互斥"
                )

        train_group.set_current_strategies()
        if val_group is not None:
            val_group.set_current_strategies()

        return cls(
            train_group,
            val_group,
            cfg=cfg,
            use_user_config=use_user_config,
            use_dreambooth_method=True,
        )

    def build_dataloader(
        self,
        *,
        is_validation: bool = False,
        num_workers: int = 0,
        persistent_workers: bool = False,
        shared_epoch: Any = None,
        shared_step: Any = None,
        seed: Optional[int] = None,
    ):
        """构建对齐 sd-scripts 的 DataLoader（批次已由 DatasetGroup 内部打包，外部 batch_size=1）。"""
        from torch.utils.data import DataLoader

        dataset = self.val_dataset if is_validation else self.train_dataset
        if dataset is None:
            return None

        if not is_validation and seed is not None:
            for child_dataset in getattr(dataset, "datasets", ()):
                if hasattr(child_dataset, "set_seed"):
                    child_dataset.set_seed(int(seed))

        epoch_val = shared_epoch if shared_epoch is not None else Value("i", 0)
        step_val = shared_step if shared_step is not None else Value("i", 0)
        workers = max(0, int(num_workers))

        return DataLoader(
            _TrainingDataset(dataset, epoch_val, step_val),
            batch_size=1,
            shuffle=not is_validation,
            collate_fn=itemgetter(0),
            num_workers=workers,
            persistent_workers=bool(persistent_workers and workers > 0),
        )

    def to_batch(
        self,
        raw_batch: dict[str, Any],
        *,
        subset_timestep_offsets: Optional[dict[str, float]] = None,
    ) -> Batch:
        """将 DatasetGroup.__getitem__ 返回的字典规范化为 Batch dataclass。"""
        import torch

        te_outputs = raw_batch.get("text_encoder_outputs_list")
        text_embeds: Any = None
        text_mask: Optional[torch.Tensor] = None
        if te_outputs is not None:
            if isinstance(te_outputs, (list, tuple)):
                if len(te_outputs) == 1:
                    text_embeds = te_outputs[0]
                elif len(te_outputs) >= 2:
                    text_embeds = te_outputs[0]
                    text_mask = te_outputs[1] if isinstance(te_outputs[1], torch.Tensor) else None
            else:
                text_embeds = te_outputs

        subset_indices = raw_batch.get("subset_indices")
        offsets_cfg = subset_timestep_offsets if subset_timestep_offsets is not None else self.cfg.subset_timestep_offsets
        timestep_offset: Optional[torch.Tensor] = None
        caption_dropout_rate: Optional[torch.Tensor] = None
        if subset_indices:
            default_dropout = max(0.0, min(1.0, float(getattr(self.cfg, "caption_dropout_rate", 0.0) or 0.0)))
            resolved_offsets: list[float] = []
            resolved_dropouts: list[float] = []
            has_nonzero = False
            for ds_idx, sub_idx in subset_indices:
                pair = (int(ds_idx), int(sub_idx))
                offset = self._subset_attr_offsets.get(pair, 0.0)
                if offsets_cfg:
                    name = self._subset_name_map.get(pair)
                    if name and name in offsets_cfg:
                        offset = float(offsets_cfg[name])
                    elif f"{ds_idx}:{sub_idx}" in offsets_cfg:
                        offset = float(offsets_cfg[f"{ds_idx}:{sub_idx}"])
                    elif str(sub_idx) in offsets_cfg:
                        offset = float(offsets_cfg[str(sub_idx)])
                if offset != 0.0:
                    has_nonzero = True
                resolved_offsets.append(offset)
                resolved_dropouts.append(self._subset_caption_dropout.get(pair, default_dropout))
            if has_nonzero:
                timestep_offset = torch.tensor(resolved_offsets, dtype=torch.float32)
            caption_dropout_rate = torch.tensor(resolved_dropouts, dtype=torch.float32)

        return Batch(
            latents=raw_batch.get("latents"),
            images=raw_batch.get("images"),
            text_embeds=text_embeds,
            text_mask=text_mask,
            input_ids=raw_batch.get("input_ids_list"),
            captions=list(raw_batch.get("captions") or []),
            alpha_mask=raw_batch.get("alpha_masks"),
            loss_weights=raw_batch.get("loss_weights"),
            subset_id=[(int(a), int(b)) for a, b in subset_indices] if subset_indices else None,
            image_keys=list(raw_batch.get("image_keys") or []),
            original_sizes=raw_batch.get("original_sizes_hw"),
            target_sizes=raw_batch.get("target_sizes_hw"),
            timestep_offset=timestep_offset,
            caption_dropout_rate=caption_dropout_rate,
            raw_batch=raw_batch,
        )


__all__ = ["SDDatasetProvider", "install_strategies"]
