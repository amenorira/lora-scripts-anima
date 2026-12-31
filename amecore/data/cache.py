"""在线与磁盘 .npz 缓存编排：执行懒加载编码、磁盘校验与编码器即用即卸。"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

from amecore.bridge import sd_runtime

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    from amecore.config import TrainConfig
    from amecore.data.protocol import DataProvider, StrategyBundle
    from amecore.models.base import ModelPlugin
    from amecore.observer import TrainingObserver

logger = logging.getLogger(__name__)


def _all_ranks_true(flag: bool, device: Any) -> bool:
    """多卡真实分布式进程组下对布尔条件做 MIN 归约达成全卡共识；单卡或假多卡单测直接返回原值。"""
    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return bool(flag)
    if dist.get_world_size() <= 1:
        return bool(flag)
    backend = (dist.get_backend() or "").lower()
    comm_device = torch.device("cpu") if backend == "gloo" else device
    tensor = torch.tensor(1 if flag else 0, device=comm_device, dtype=torch.int32)
    dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
    return bool(tensor.item())


def _iter_sub_datasets(data_provider: "DataProvider") -> list[Any]:
    groups = [data_provider.train_dataset]
    if data_provider.val_dataset is not None:
        groups.append(data_provider.val_dataset)
    result: list[Any] = []
    for group in groups:
        sub = getattr(group, "datasets", None)
        if sub:
            result.extend(sub)
    return result


def _all_latents_disk_cached(data_provider: "DataProvider", strategy: Any) -> bool:
    """检查磁盘潜变量缓存是否全部命中；已确认命中的样本即时绑定 `info.latents_npz`，避免部分命中时重复校验。"""
    if strategy is None or not getattr(strategy, "cache_to_disk", False):
        return False
    sub_datasets = _iter_sub_datasets(data_provider)
    if not sub_datasets:
        return False
    checked = 0
    for dataset in sub_datasets:
        image_data = getattr(dataset, "image_data", None)
        image_to_subset = getattr(dataset, "image_to_subset", None)
        if not image_data or image_to_subset is None:
            return False
        for info in image_data.values():
            subset = image_to_subset[info.image_key]
            npz_path = info.latents_npz or strategy.get_latents_npz_path(info.absolute_path, info.image_size)
            if not strategy.is_disk_cached_latents_expected(
                info.bucket_reso, npz_path, subset.flip_aug, subset.alpha_mask
            ):
                if info.latents_npz is not None:
                    info.latents_npz = None
                return False
            info.latents_npz = npz_path
            checked += 1
    return checked > 0


def _all_text_outputs_disk_cached(data_provider: "DataProvider", strategy: Any) -> bool:
    """检查磁盘文本编码缓存是否全部命中；全命中时跳过加载文本编码器。"""
    if strategy is None or not getattr(strategy, "cache_to_disk", False):
        return False
    sub_datasets = _iter_sub_datasets(data_provider)
    if not sub_datasets:
        return False
    multi = bool(getattr(strategy, "supports_multiple_caption_candidates", False))
    bindings: list[tuple[Any, str]] = []
    for dataset in sub_datasets:
        image_data = getattr(dataset, "image_data", None)
        image_to_subset = getattr(dataset, "image_to_subset", None)
        if not image_data or image_to_subset is None:
            return False
        for info in image_data.values():
            subset = image_to_subset[info.image_key]
            te_npz = strategy.get_outputs_npz_path(info.absolute_path)
            if multi:
                captions = dataset.process_caption_candidates_for_cache(subset, info.caption)
                ok = strategy.is_disk_cached_outputs_expected(te_npz, captions)
            else:
                ok = strategy.is_disk_cached_outputs_expected(te_npz)
            if not ok:
                return False
            bindings.append((info, te_npz))
    if not bindings:
        return False
    for info, te_npz in bindings:
        info.text_encoder_outputs_npz = te_npz
    return True


def cache_latents_if_needed(
    cfg: "TrainConfig",
    plugin: "ModelPlugin",
    data_provider: "DataProvider",
    accelerator: Any,
    observer: "TrainingObserver",
    *,
    strategies: Optional["StrategyBundle"] = None,
    vae: Optional["nn.Module"] = None,
    keep_vae_on_cpu: bool = False,
) -> Optional["nn.Module"]:
    """懒加载 VAE 并执行潜变量缓存；若磁盘缓存已全命中则跳过加载 VAE，节省显存与耗时。"""
    device = accelerator.device
    if not cfg.cache_latents:
        if vae is None:
            observer.log_loading_vae(plugin.spec.display_name)
            vae = plugin.load_vae(cfg, device)
            vae.eval()
            vae.requires_grad_(False)
        return vae

    latents_strategy = strategies.latents_caching_strategy if strategies is not None else None
    if cfg.cache_latents_to_disk and _all_ranks_true(
        _all_latents_disk_cached(data_provider, latents_strategy), device
    ):
        logger.info(
            "[ameCORE] All latents already cached on disk; skipping VAE load / "
            "潜变量磁盘缓存已全部命中，跳过加载 VAE"
        )
        accelerator.wait_for_everyone()
        if vae is not None and keep_vae_on_cpu:
            vae.to("cpu")
            return vae
        return None

    if vae is None:
        observer.log_loading_vae(plugin.spec.display_name)
        vae = plugin.load_vae(cfg, device)
        vae.eval()
        vae.requires_grad_(False)
    else:
        vae.to(device)

    observer.log_caching_latents()
    data_provider.train_dataset.new_cache_latents(vae, accelerator)
    if data_provider.val_dataset is not None:
        data_provider.val_dataset.new_cache_latents(vae, accelerator)
    accelerator.wait_for_everyone()

    if keep_vae_on_cpu:
        vae.to("cpu")
        sd_runtime.clean_memory_on_device(device)
        return vae

    # 无需保留时直接释放 VAE（预览时再按需加载）
    vae.to("cpu")
    del vae
    sd_runtime.clean_memory_on_device(device)
    return None


def cache_text_outputs_if_needed(
    cfg: "TrainConfig",
    plugin: "ModelPlugin",
    data_provider: "DataProvider",
    strategies: "StrategyBundle",
    accelerator: Any,
    observer: "TrainingObserver",
    *,
    text_encoder: Optional["nn.Module"] = None,
    sample_prompts: Optional[list[dict[str, Any]]] = None,
) -> tuple[Optional["nn.Module"], dict[str, Any]]:
    """懒加载 Text Encoder，完成数据集文本缓存与预览提示词预编码后立即释放显存。"""
    import torch

    device = accelerator.device
    cached_prompt_embeds: dict[str, Any] = {}

    if not cfg.cache_text_encoder_outputs:
        if text_encoder is None:
            observer.log_loading_text_encoder(plugin.spec.display_name)
            text_encoder = plugin.load_text_encoder(cfg, device)
            text_encoder.eval()
            text_encoder.requires_grad_(False)
        return text_encoder, cached_prompt_embeds

    te_strategy_cache = strategies.text_encoder_outputs_caching_strategy
    if cfg.cache_text_encoder_outputs_to_disk and not sample_prompts:
        if _all_ranks_true(_all_text_outputs_disk_cached(data_provider, te_strategy_cache), device):
            logger.info(
                "[ameCORE] All Text Encoder outputs already cached on disk; skipping text encoder load / "
                "文本编码磁盘缓存已全部命中，跳过加载文本编码器"
            )
            accelerator.wait_for_everyone()
            return text_encoder, cached_prompt_embeds

    if text_encoder is None:
        observer.log_loading_text_encoder(plugin.spec.display_name)
        text_encoder = plugin.load_text_encoder(cfg, device)
        text_encoder.eval()
        text_encoder.requires_grad_(False)
    else:
        text_encoder.to(device)

    observer.log_caching_text_outputs()
    data_provider.train_dataset.new_cache_text_encoder_outputs([text_encoder], accelerator)
    if data_provider.val_dataset is not None:
        data_provider.val_dataset.new_cache_text_encoder_outputs([text_encoder], accelerator)

    # 同步预编码预览提示词（含空字符串 "" 供无条件 CFG 复用），释放 Text Encoder 后采样无需重载
    if sample_prompts:
        observer.log_encoding_sample_prompts(cfg.sample_prompts or "inline")
        tok_strategy = strategies.tokenize_strategy
        te_strategy = strategies.text_encoding_strategy
        texts_to_encode: list[str] = [""]
        for entry in sample_prompts:
            for key in ("prompt", "negative_prompt"):
                val = entry.get(key)
                if val is not None and val not in texts_to_encode:
                    texts_to_encode.append(str(val))
        with torch.no_grad():
            for text in texts_to_encode:
                if text in cached_prompt_embeds:
                    continue
                tokens = tok_strategy.tokenize(text)
                encoded = te_strategy.encode_tokens(tok_strategy, [text_encoder], tokens)
                if isinstance(encoded, (list, tuple)):
                    cached_prompt_embeds[text] = [
                        t.detach().cpu() if isinstance(t, torch.Tensor) else t for t in encoded
                    ]
                elif isinstance(encoded, torch.Tensor):
                    cached_prompt_embeds[text] = encoded.detach().cpu()
                else:
                    cached_prompt_embeds[text] = encoded

    accelerator.wait_for_everyone()

    # 文本缓存完成后立即释放编码器（训练冻结文本编码器时零常驻开销）
    if cfg.network_train_unet_only or not plugin.spec.supports_text_encoder_training:
        text_encoder.to("cpu")
        del text_encoder
        sd_runtime.clean_memory_on_device(device)
        return None, cached_prompt_embeds

    text_encoder.to("cpu")
    sd_runtime.clean_memory_on_device(device)
    return text_encoder, cached_prompt_embeds


__all__ = [
    "cache_latents_if_needed",
    "cache_text_outputs_if_needed",
]
