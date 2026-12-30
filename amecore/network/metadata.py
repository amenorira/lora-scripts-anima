"""Full ``ss_*`` and SAI ``modelspec.*`` metadata builder for ameCORE.

Aligns 1:1 with ``vendor/sd-scripts/train_network.py`` (L665-L905) and
``library/sai_model_spec.py`` (accessed via ``amecore.bridge.sd_runtime``) so
exported ``.safetensors`` files render completely in ``lora-metadata-viewer``,
Civitai, and ComfyUI.
"""
from __future__ import annotations

import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from amecore.bridge import sd_runtime
from amecore.models.base import ModelPlugin
from amecore.runtime.quantize import is_convrot_int8, is_fp8_scaled

_AMECORE_VERSION_PREFIX = "ameCORE"


def _format_resolution(cfg: Any) -> str:
    if hasattr(cfg, "resolved_resolution"):
        w, h = cfg.resolved_resolution()
        return f"{w}x{h}"
    res = getattr(cfg, "resolution", "1024,1024")
    if isinstance(res, (tuple, list)):
        return f"{res[0]}x{res[1]}" if len(res) >= 2 else f"{res[0]}x{res[0]}"
    parts = [p.strip() for p in str(res).split(",") if p.strip()]
    return f"{parts[0]}x{parts[1]}" if len(parts) >= 2 else f"{parts[0]}x{parts[0]}"


def _extract_dataset_metadata(
    train_dataset_group: Any,
    cfg: Any,
    total_batch_size: int,
) -> dict[str, Any]:
    """Extract ``ss_datasets``, ``ss_tag_frequency``, ``ss_dataset_dirs``, ``ss_bucket_info``, etc."""
    if train_dataset_group is None:
        return {}

    datasets = list(getattr(train_dataset_group, "datasets", ()) or ())
    if not datasets:
        return {}

    use_user_config = bool(getattr(cfg, "dataset_config", None)) or len(datasets) > 1
    out: dict[str, Any] = {}

    datasets_meta: list[dict[str, Any]] = []
    tag_frequency: dict[str, Any] = {}
    dataset_dirs_info: dict[str, Any] = {}
    reg_dataset_dirs_info: dict[str, Any] = {}
    merged_bucket_info: dict[str, Any] = {}

    for ds in datasets:
        is_db = ds.__class__.__name__ == "DreamBoothDataset" or hasattr(ds, "is_dreambooth")
        ds_tag_freq = getattr(ds, "tag_frequency", None) or {}
        ds_bucket_info = getattr(ds, "bucket_info", None) or {}
        ds_meta: dict[str, Any] = {
            "is_dreambooth": bool(is_db),
            "batch_size_per_device": getattr(ds, "batch_size", getattr(cfg, "train_batch_size", 1)),
            "num_train_images": getattr(ds, "num_train_images", 0),
            "num_reg_images": getattr(ds, "num_reg_images", 0),
            "resolution": (getattr(ds, "width", None), getattr(ds, "height", None)),
            "enable_bucket": bool(getattr(ds, "enable_bucket", getattr(cfg, "enable_bucket", True))),
            "min_bucket_reso": getattr(ds, "min_bucket_reso", getattr(cfg, "min_bucket_reso", None)),
            "max_bucket_reso": getattr(ds, "max_bucket_reso", getattr(cfg, "max_bucket_reso", None)),
            "skip_image_resolution": getattr(ds, "skip_image_resolution", None),
            "tag_frequency": ds_tag_freq,
            "bucket_info": ds_bucket_info,
            "resize_interpolation": getattr(ds, "resize_interpolation", getattr(cfg, "resize_interpolation", None)),
        }

        subsets_meta: list[dict[str, Any]] = []
        for subset in getattr(ds, "subsets", ()) or ():
            sub_meta: dict[str, Any] = {
                "img_count": getattr(subset, "img_count", 0),
                "num_repeats": getattr(subset, "num_repeats", 1),
                "color_aug": bool(getattr(subset, "color_aug", False)),
                "flip_aug": bool(getattr(subset, "flip_aug", False)),
                "random_crop": bool(getattr(subset, "random_crop", False)),
                "shuffle_caption": bool(getattr(subset, "shuffle_caption", False)),
                "keep_tokens": getattr(subset, "keep_tokens", 0),
                "keep_tokens_separator": getattr(subset, "keep_tokens_separator", ""),
                "secondary_separator": getattr(subset, "secondary_separator", None),
                "enable_wildcard": bool(getattr(subset, "enable_wildcard", False)),
                "enable_multiline_caption": bool(getattr(subset, "enable_multiline_caption", False)),
                "multiline_caption_separator": getattr(subset, "multiline_caption_separator", "---===---"),
                "caption_prefix": getattr(subset, "caption_prefix", None),
                "caption_suffix": getattr(subset, "caption_suffix", None),
                "resize_interpolation": getattr(subset, "resize_interpolation", None),
            }
            is_reg = bool(getattr(subset, "is_reg", False))
            img_dir = getattr(subset, "image_dir", None)
            meta_file = getattr(subset, "metadata_file", None)
            dir_key: Optional[str] = None
            if img_dir:
                dir_name = os.path.basename(str(img_dir).rstrip("/\\")) or str(img_dir)
                sub_meta["image_dir"] = dir_name
                dir_key = dir_name
            if hasattr(subset, "class_tokens"):
                sub_meta["class_tokens"] = getattr(subset, "class_tokens", None)
                sub_meta["is_reg"] = is_reg
            elif meta_file:
                meta_name = os.path.basename(str(meta_file))
                sub_meta["metadata_file"] = meta_name
                dir_key = meta_name

            subsets_meta.append(sub_meta)

            if dir_key is not None:
                entry = {
                    "n_repeats": getattr(subset, "num_repeats", 1),
                    "img_count": getattr(subset, "img_count", 0),
                }
                target_map = reg_dataset_dirs_info if is_reg else dataset_dirs_info
                key = dir_key
                suffix = 2
                while key in target_map:
                    key = f"{dir_key} ({suffix})"
                    suffix += 1
                target_map[key] = entry

        ds_meta["subsets"] = subsets_meta
        datasets_meta.append(ds_meta)

        for dir_name, freq in ds_tag_freq.items():
            if dir_name not in tag_frequency:
                tag_frequency[dir_name] = freq
        if ds_bucket_info and not merged_bucket_info:
            merged_bucket_info = ds_bucket_info

    out["ss_datasets"] = json.dumps(datasets_meta, ensure_ascii=False)
    out["ss_tag_frequency"] = json.dumps(tag_frequency, ensure_ascii=False)
    out["ss_dataset_dirs"] = json.dumps(dataset_dirs_info, ensure_ascii=False)
    if reg_dataset_dirs_info or not use_user_config:
        out["ss_reg_dataset_dirs"] = json.dumps(reg_dataset_dirs_info, ensure_ascii=False)
    out["ss_bucket_info"] = json.dumps(merged_bucket_info, ensure_ascii=False)

    # Also populate single-dataset flat fields for maximum viewer compatibility.
    first_ds = datasets[0]
    w, h = cfg.resolved_resolution() if hasattr(cfg, "resolved_resolution") else (1024, 1024)
    out.update(
        {
            "ss_batch_size_per_device": getattr(cfg, "train_batch_size", 1),
            "ss_total_batch_size": total_batch_size,
            "ss_resolution": f"({w}, {h})",
            "ss_color_aug": bool(getattr(cfg, "color_aug", False)),
            "ss_flip_aug": bool(getattr(cfg, "flip_aug", False)),
            "ss_random_crop": bool(getattr(cfg, "random_crop", False)),
            "ss_shuffle_caption": bool(getattr(cfg, "shuffle_caption", False)),
            "ss_enable_bucket": bool(getattr(first_ds, "enable_bucket", getattr(cfg, "enable_bucket", True))),
            "ss_bucket_no_upscale": bool(
                getattr(first_ds, "bucket_no_upscale", getattr(cfg, "bucket_no_upscale", True))
            ),
            "ss_min_bucket_reso": getattr(first_ds, "min_bucket_reso", getattr(cfg, "min_bucket_reso", None)),
            "ss_max_bucket_reso": getattr(first_ds, "max_bucket_reso", getattr(cfg, "max_bucket_reso", None)),
            "ss_skip_image_resolution": getattr(first_ds, "skip_image_resolution", None),
            "ss_keep_tokens": getattr(cfg, "keep_tokens", 0),
        }
    )
    return out


@dataclass
class MetadataBundle:
    """Holds immutable training-start metadata and finalizes per-checkpoint headers."""

    full_metadata: dict[str, str]
    minimum_metadata: dict[str, str]
    sai_metadata: dict[str, str] = field(default_factory=dict)
    no_metadata: bool = False
    use_minimum_metadata: bool = False

    def for_checkpoint(
        self,
        *,
        steps: int,
        epoch: int,
        finished_at: Optional[float] = None,
    ) -> Optional[dict[str, str]]:
        """Produce the final string-only metadata dict for a saved checkpoint."""
        if self.no_metadata:
            return None

        ts = time.time() if finished_at is None else float(finished_at)
        if self.use_minimum_metadata:
            result = dict(self.minimum_metadata)
        else:
            result = dict(self.full_metadata)
            result["ss_steps"] = str(int(steps))
            result["ss_epoch"] = str(int(epoch))
            result["ss_training_finished_at"] = f"{ts:.6f}"

        result.update(self.sai_metadata)
        return {str(k): str(v) for k, v in result.items() if v is not None}


def build_training_metadata(
    cfg: Any,
    plugin: ModelPlugin,
    *,
    train_dataset_group: Any = None,
    val_dataset_group: Any = None,
    num_batches_per_epoch: int = 0,
    num_train_epochs: int = 0,
    max_train_steps: int = 0,
    total_batch_size: int = 1,
    optimizer_name: str = "",
    optimizer_args_str: str = "",
    network_args: Optional[dict[str, Any]] = None,
    dit: Any = None,
    session_id: Optional[int] = None,
    training_started_at: Optional[float] = None,
) -> MetadataBundle:
    """Build full ``ss_*`` + SAI ``modelspec.*`` metadata bundle at training start."""
    sid = random.randint(0, 2**32 - 1) if session_id is None else int(session_id)
    started_at = time.time() if training_started_at is None else float(training_started_at)
    commit_hash = sd_runtime.get_git_revision_hash()

    unet_lr = cfg.effective_unet_lr() if hasattr(cfg, "effective_unet_lr") else getattr(cfg, "unet_lr", None)
    te_lr = (
        None
        if getattr(cfg, "network_train_unet_only", True)
        else (
            cfg.effective_text_encoder_lr()
            if hasattr(cfg, "effective_text_encoder_lr")
            else getattr(cfg, "text_encoder_lr", None)
        )
    )

    num_train_images = getattr(train_dataset_group, "num_train_images", 0) if train_dataset_group is not None else 0
    num_reg_images = getattr(train_dataset_group, "num_reg_images", 0) if train_dataset_group is not None else 0
    num_val_images = getattr(val_dataset_group, "num_train_images", 0) if val_dataset_group is not None else 0

    opt_entry = optimizer_name + (f"({optimizer_args_str})" if optimizer_args_str else "")
    lr_sched_args = cfg.parsed_lr_scheduler_args() if hasattr(cfg, "parsed_lr_scheduler_args") else {}

    metadata: dict[str, Any] = {
        "ss_session_id": sid,
        "ss_training_started_at": f"{started_at:.6f}",
        "ss_output_name": getattr(cfg, "output_name", "my_lora"),
        "ss_learning_rate": getattr(cfg, "learning_rate", 1e-4),
        "ss_text_encoder_lr": te_lr,
        "ss_unet_lr": unet_lr,
        "ss_num_train_images": num_train_images,
        "ss_num_validation_images": num_val_images,
        "ss_num_reg_images": num_reg_images,
        "ss_num_batches_per_epoch": num_batches_per_epoch,
        "ss_num_epochs": num_train_epochs,
        "ss_gradient_checkpointing": bool(getattr(cfg, "gradient_checkpointing", False)),
        "ss_gradient_accumulation_steps": getattr(cfg, "gradient_accumulation_steps", 1),
        "ss_max_train_steps": max_train_steps,
        "ss_lr_warmup_steps": getattr(cfg, "lr_warmup_steps", 0),
        "ss_lr_scheduler": getattr(cfg, "lr_scheduler", "constant"),
        "ss_network_module": getattr(cfg, "network_module", None) or f"amecore.lora_{plugin.spec.arch}",
        "ss_network_dim": getattr(cfg, "network_dim", None),
        "ss_network_alpha": getattr(cfg, "network_alpha", None),
        "ss_network_dropout": getattr(cfg, "network_dropout", None),
        "ss_mixed_precision": getattr(cfg, "mixed_precision", "bf16"),
        "ss_full_fp16": bool(getattr(cfg, "full_fp16", False)),
        "ss_full_bf16": bool(getattr(cfg, "full_bf16", False)),
        "ss_v2": False,
        "ss_base_model_version": plugin.spec.arch,
        "ss_clip_skip": None,
        "ss_max_token_length": getattr(cfg, "max_token_length", None),
        "ss_cache_latents": bool(getattr(cfg, "cache_latents", False)),
        "ss_seed": getattr(cfg, "seed", None),
        "ss_lowram": bool(getattr(cfg, "lowram", False)),
        "ss_noise_offset": getattr(cfg, "noise_offset", None),
        "ss_multires_noise_iterations": getattr(cfg, "multires_noise_iterations", None),
        "ss_multires_noise_discount": getattr(cfg, "multires_noise_discount", None),
        "ss_adaptive_noise_scale": getattr(cfg, "adaptive_noise_scale", None),
        "ss_zero_terminal_snr": False,
        "ss_training_comment": getattr(cfg, "training_comment", None),
        "ss_sd_scripts_commit_hash": commit_hash,
        "ss_optimizer": opt_entry,
        "ss_max_grad_norm": getattr(cfg, "max_grad_norm", 1.0),
        "ss_caption_dropout_rate": getattr(cfg, "caption_dropout_rate", 0.0),
        "ss_caption_dropout_every_n_epochs": getattr(cfg, "caption_dropout_every_n_epochs", 0),
        "ss_caption_tag_dropout_rate": getattr(cfg, "caption_tag_dropout_rate", 0.0),
        "ss_face_crop_aug_range": getattr(cfg, "face_crop_aug_range", None),
        "ss_prior_loss_weight": getattr(cfg, "prior_loss_weight", 1.0),
        "ss_min_snr_gamma": None,
        "ss_scale_weight_norms": getattr(cfg, "scale_weight_norms", None),
        "ss_ip_noise_gamma": getattr(cfg, "ip_noise_gamma", None),
        "ss_debiased_estimation": False,
        "ss_noise_offset_random_strength": bool(getattr(cfg, "noise_offset_random_strength", False)),
        "ss_ip_noise_gamma_random_strength": bool(getattr(cfg, "ip_noise_gamma_random_strength", False)),
        "ss_loss_type": getattr(cfg, "loss_type", "l2"),
        "ss_huber_schedule": getattr(cfg, "huber_schedule", "snr"),
        "ss_huber_scale": getattr(cfg, "huber_scale", 1.0),
        "ss_huber_c": getattr(cfg, "huber_c", 0.1),
        "ss_fp8_base": bool(getattr(cfg, "fp8_base", False)),
        "ss_fp8_base_unet": False,
        "ss_fp8_scaled": bool(getattr(cfg, "fp8_scaled", False) or (dit is not None and is_fp8_scaled(dit))),
        "ss_convrot_int8": bool(getattr(cfg, "convrot_int8", False) or (dit is not None and is_convrot_int8(dit))),
        "ss_validation_seed": getattr(cfg, "validation_seed", None),
        "ss_validation_split": getattr(cfg, "validation_split", 0.0),
        "ss_max_validation_steps": getattr(cfg, "max_validation_steps", None),
        "ss_validate_every_n_epochs": getattr(cfg, "validate_every_n_epochs", None),
        "ss_validate_every_n_steps": getattr(cfg, "validate_every_n_steps", None),
        "ss_resize_interpolation": getattr(cfg, "resize_interpolation", None),
        # Architecture-level timestep / weighting metadata
        "ss_weighting_scheme": getattr(cfg, "weighting_scheme", "uniform"),
        "ss_logit_mean": getattr(cfg, "logit_mean", 0.0),
        "ss_logit_std": getattr(cfg, "logit_std", 1.0),
        "ss_mode_scale": getattr(cfg, "mode_scale", 1.29),
        "ss_timestep_sampling": getattr(cfg, "timestep_sampling", "sigmoid"),
        "ss_sigmoid_scale": getattr(cfg, "sigmoid_scale", 1.0),
        "ss_discrete_flow_shift": getattr(cfg, "discrete_flow_shift", 1.0),
    }

    if lr_sched_args:
        metadata["ss_lr_scheduler_args"] = json.dumps(lr_sched_args, ensure_ascii=False)
    if getattr(cfg, "lr_scheduler_type", ""):
        metadata["ss_lr_scheduler_type"] = getattr(cfg, "lr_scheduler_type")
    if getattr(cfg, "min_timestep", None) is not None:
        metadata["ss_min_timestep"] = getattr(cfg, "min_timestep")
    if getattr(cfg, "max_timestep", None) is not None:
        metadata["ss_max_timestep"] = getattr(cfg, "max_timestep")

    # Network args (complete JSON dict)
    effective_net_args = network_args if network_args is not None else (
        cfg.parsed_network_args() if hasattr(cfg, "parsed_network_args") else {}
    )
    if effective_net_args:
        metadata["ss_network_args"] = json.dumps(effective_net_args, ensure_ascii=False)

    # Plugin-specific metadata (e.g. actual detected convrot_int8, krea_target_mode, ...)
    extra_meta = plugin.extra_metadata(cfg, dit)
    if extra_meta:
        metadata.update(extra_meta)

    # Dataset / bucket / tag_frequency metadata
    metadata.update(_extract_dataset_metadata(train_dataset_group, cfg, total_batch_size))

    # Base model, VAE (dual hashes), and split text encoder name
    model_path = getattr(cfg, "pretrained_model_name_or_path", None)
    if model_path:
        if os.path.isfile(model_path):
            metadata["ss_sd_model_hash"] = sd_runtime.model_hash(model_path)
            metadata["ss_new_sd_model_hash"] = sd_runtime.calculate_sha256(model_path)
            metadata["ss_sd_model_name"] = os.path.basename(model_path)
        else:
            metadata["ss_sd_model_name"] = str(model_path)

    vae_path = getattr(cfg, "vae", None)
    if vae_path:
        if os.path.isfile(vae_path):
            metadata["ss_vae_hash"] = sd_runtime.model_hash(vae_path)
            metadata["ss_new_vae_hash"] = sd_runtime.calculate_sha256(vae_path)
            metadata["ss_vae_name"] = os.path.basename(vae_path)
        else:
            metadata["ss_vae_name"] = str(vae_path)

    te_path = getattr(cfg, "text_encoder", None)
    if te_path:
        metadata["ss_text_encoder_name"] = os.path.basename(str(te_path)) if os.path.exists(str(te_path)) else str(te_path)

    # Stringify all values (safetensors requires str -> str).
    full_str: dict[str, str] = {str(k): str(v) for k, v in metadata.items()}

    # Minimum metadata subset (matches sd-scripts SS_METADATA_MINIMUM_KEYS).
    min_keys = sd_runtime.get_minimum_metadata_keys()
    minimum_str = {k: full_str[k] for k in min_keys if k in full_str}

    # SAI ModelSpec: keep official model repo URL in modelspec.implementation,
    # and identify ameCORE version in modelspec.implementation_version.
    import amecore

    amecore_version = str(getattr(amecore, "__version__", "") or "").strip().lstrip("vV")
    impl_version = f"{_AMECORE_VERSION_PREFIX} v{amecore_version}" if amecore_version else _AMECORE_VERSION_PREFIX
    min_t = getattr(cfg, "min_timestep", None)
    max_t = getattr(cfg, "max_timestep", None)
    ts_range = f"{0 if min_t is None else min_t},{1000 if max_t is None else max_t}" if (min_t is not None or max_t is not None) else None

    sai_meta = sd_runtime.build_sai_model_spec_metadata(
        architecture=plugin.spec.modelspec_arch or f"{plugin.spec.arch}/lora",
        implementation=plugin.spec.modelspec_impl or plugin.spec.arch,
        title=getattr(cfg, "metadata_title", None) or getattr(cfg, "output_name", "LoRA"),
        resolution=_format_resolution(cfg),
        implementation_version=impl_version,
        prediction_type=plugin.spec.prediction_type or None,
        timestep_range=ts_range,
        author=getattr(cfg, "metadata_author", None),
        description=getattr(cfg, "metadata_description", None),
        license=getattr(cfg, "metadata_license", None),
        tags=getattr(cfg, "metadata_tags", None),
    )

    return MetadataBundle(
        full_metadata=full_str,
        minimum_metadata=minimum_str,
        sai_metadata=sai_meta,
        no_metadata=bool(getattr(cfg, "no_metadata", False)),
        use_minimum_metadata=bool(getattr(cfg, "minimum_metadata", False)),
    )
