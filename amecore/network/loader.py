"""Unified adapter loader for native LoRA and ``vendor/lycoris/kohya.py``.

Automatically converts each model's ``TargetSpec`` into either native LoRA
filters or an exact LyCORIS preset (covering all 264 Krea 2 Linear layers),
configures ``LYCORIS_KERNEL_BACKEND``, and enforces ``bypass_mode=True`` when
the base model is quantized (ConvRot INT8 / Scaled FP8).
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F

from amecore.bridge import ensure_vendor_paths
from amecore.models.base import ModelPlugin, TargetSpec
from amecore.runtime.quantize import is_quantized_model

from .lora import LoRANetwork

logger = logging.getLogger(__name__)

_NATIVE_MODULES = frozenset({"", "lora", "amecore.lora", "networks.lora"})
_NATIVE_ARCH_RE = re.compile(r"^amecore\.lora_[a-z0-9_]+$")
_RUNTIME_PRESET_KEY = "__amecore_runtime_preset__"


def is_native_lora_module(network_module: Optional[str]) -> bool:
    name = (network_module or "").strip().lower()
    return name in _NATIVE_MODULES or bool(_NATIVE_ARCH_RE.fullmatch(name))


def is_lycoris_module(network_module: Optional[str]) -> bool:
    name = (network_module or "").strip().lower()
    return name == "lycoris.kohya" or name.startswith("lycoris.")


def build_lycoris_preset(target_spec: TargetSpec) -> dict[str, Any]:
    """Build an exact ``lycoris.kohya`` preset dictionary from a model's ``TargetSpec``."""
    if target_spec.lycoris_preset is not None:
        return dict(target_spec.lycoris_preset)

    if target_spec.target_names is not None:
        return {
            "enable_conv": False,
            "unet_target_module": [],
            "unet_target_name": [f"^{re.escape(name)}$" for name in sorted(target_spec.target_names)],
            "text_encoder_target_module": [],
            "text_encoder_target_name": [],
            "module_algo_map": {},
            "name_algo_map": {},
            "exclude_name": list(target_spec.exclude_patterns),
            "use_fnmatch": False,
        }

    return {
        "enable_conv": False,
        "unet_target_module": list(target_spec.target_module_classes),
        "unet_target_name": list(target_spec.include_patterns),
        "text_encoder_target_module": [],
        "text_encoder_target_name": [],
        "module_algo_map": {},
        "name_algo_map": {},
        "exclude_name": list(target_spec.exclude_patterns),
        "use_fnmatch": False,
    }


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _configure_lycoris_kernel_backend(cfg: Any) -> None:
    requested = str(getattr(cfg, "lycoris_kernel_backend", "auto") or "auto").strip().lower()
    if requested and requested != "auto":
        os.environ["LYCORIS_KERNEL_BACKEND"] = requested
    else:
        os.environ.setdefault("LYCORIS_KERNEL_BACKEND", "auto")


def _load_lycoris(
    cfg: Any,
    target_spec: TargetSpec,
    dit: nn.Module,
    *,
    text_encoders: Any,
    vae: Any,
    net_kwargs: dict[str, Any],
    quantized: bool,
    apply_unet: bool,
    apply_te: bool,
) -> Tuple[nn.Module, dict[str, Any]]:
    _configure_lycoris_kernel_backend(cfg)
    ensure_vendor_paths()

    from lycoris import config as lycoris_config
    from lycoris import kohya as lycoris_kohya

    kwargs = dict(net_kwargs)
    algo = str(kwargs.get("algo", "lora") or "lora").lower()
    kwargs["algo"] = algo

    if quantized:
        if _to_bool(kwargs.get("dora_wd", False)):
            raise ValueError(
                "LyCORIS dora_wd cannot be used with a quantized base (FP8 / ConvRot INT8) / "
                "开启基座量化（FP8 / ConvRot INT8）时不能使用 DoRA (dora_wd)"
            )
        if not _to_bool(kwargs.get("bypass_mode", False)):
            logger.info(
                "Quantized base detected: enabling LyCORIS bypass_mode=True / "
                "检测到量化基座，自动为 LyCORIS 启用 bypass_mode=True"
            )
            kwargs["bypass_mode"] = True

    if cfg.network_dropout and "dropout" not in kwargs:
        kwargs["dropout"] = float(cfg.network_dropout)

    # Inject target_spec preset in-memory unless user explicitly supplied a preset path/name.
    use_runtime_preset = "preset" not in kwargs or not kwargs["preset"]
    preset_dict = build_lycoris_preset(target_spec) if use_runtime_preset else None

    if getattr(cfg, "dim_from_weights", False) and getattr(cfg, "network_weights", None):
        network, _ = lycoris_kohya.create_network_from_weights(
            1.0,
            cfg.network_weights,
            vae,
            text_encoders if apply_te else None,
            dit,
            **kwargs,
        )
        # create_network_from_weights populates unet_loras/text_encoder_loras (network.loras
        # is only synced in apply_to) and ignores training kwargs; propagate them explicitly.
        bypass_enabled = _to_bool(kwargs.get("bypass_mode", False))
        loaded_mods = list(getattr(network, "unet_loras", ())) + list(getattr(network, "text_encoder_loras", ()))
        for mod in loaded_mods:
            if bypass_enabled and hasattr(mod, "bypass_mode"):
                mod.bypass_mode = True
            if "dropout" in kwargs:
                p = float(kwargs["dropout"] or 0.0)
                if hasattr(mod, "drop"):
                    mod.drop = nn.Identity() if p == 0.0 else nn.Dropout(p)
                if isinstance(getattr(mod, "dropout", None), nn.Module):
                    mod.dropout = nn.Identity() if p == 0.0 else nn.Dropout(p)
                elif hasattr(mod, "dropout"):
                    mod.dropout = p
            if "rank_dropout" in kwargs:
                rp = float(kwargs["rank_dropout"] or 0.0)
                if hasattr(mod, "rank_dropout"):
                    mod.rank_dropout = rp
                if hasattr(mod, "rank_drop"):
                    mod.rank_drop = nn.Identity() if rp == 0.0 else nn.Dropout(rp)
            if "module_dropout" in kwargs and hasattr(mod, "module_dropout"):
                mod.module_dropout = float(kwargs["module_dropout"] or 0.0)
        lp_ratio = kwargs.get("loraplus_lr_ratio")
        lp_unet = kwargs.get("loraplus_unet_lr_ratio")
        lp_te = kwargs.get("loraplus_text_encoder_lr_ratio")
        if any(v is not None for v in (lp_ratio, lp_unet, lp_te)) and hasattr(network, "set_loraplus_lr_ratio"):
            network.set_loraplus_lr_ratio(
                float(lp_ratio) if lp_ratio is not None else None,
                float(lp_unet) if lp_unet is not None else None,
                float(lp_te) if lp_te is not None else None,
            )
    else:
        if use_runtime_preset and preset_dict is not None:
            lycoris_config.PRESET[_RUNTIME_PRESET_KEY] = preset_dict
            call_kwargs = {**kwargs, "preset": _RUNTIME_PRESET_KEY}
        else:
            call_kwargs = kwargs
        try:
            network = lycoris_kohya.create_network(
                1.0,
                int(cfg.network_dim),
                float(cfg.network_alpha),
                vae,
                text_encoders if apply_te else None,
                dit,
                **call_kwargs,
            )
        finally:
            lycoris_config.PRESET.pop(_RUNTIME_PRESET_KEY, None)

        if getattr(cfg, "network_weights", None):
            info = network.load_weights(cfg.network_weights)
            logger.info(f"Loaded LyCORIS weights from {cfg.network_weights}: {info}")

    network.apply_to(text_encoders if apply_te else None, dit, apply_text_encoder=apply_te, apply_unet=apply_unet)
    if hasattr(network, "prepare_grad_etc"):
        network.prepare_grad_etc(text_encoders if apply_te else None, dit)

    recorded_kwargs = dict(kwargs)
    if target_spec.describe:
        recorded_kwargs.setdefault("target_spec", target_spec.describe)
    return network, recorded_kwargs


def _load_native_lora(
    cfg: Any,
    target_spec: TargetSpec,
    dit: nn.Module,
    *,
    text_encoders: Any,
    net_kwargs: dict[str, Any],
    apply_unet: bool,
    apply_te: bool,
) -> Tuple[nn.Module, dict[str, Any]]:
    kwargs = dict(net_kwargs)
    inc_patterns = list(target_spec.include_patterns)
    exc_patterns = list(target_spec.exclude_patterns)
    if "include_patterns" in kwargs:
        extra_inc = kwargs["include_patterns"]
        inc_patterns.extend(extra_inc if isinstance(extra_inc, (list, tuple)) else [str(extra_inc)])
    if "exclude_patterns" in kwargs:
        extra_exc = kwargs["exclude_patterns"]
        exc_patterns.extend(extra_exc if isinstance(extra_exc, (list, tuple)) else [str(extra_exc)])

    if getattr(cfg, "dim_from_weights", False) and getattr(cfg, "network_weights", None):
        network, sd = LoRANetwork.from_weights(
            dit,
            cfg.network_weights,
            text_encoders=text_encoders if apply_te else None,
            multiplier=1.0,
            prefix=target_spec.lora_prefix,
            dropout=cfg.network_dropout,
            rank_dropout=kwargs.get("rank_dropout"),
            module_dropout=kwargs.get("module_dropout"),
            loraplus_lr_ratio=kwargs.get("loraplus_lr_ratio"),
            loraplus_unet_lr_ratio=kwargs.get("loraplus_unet_lr_ratio"),
            loraplus_text_encoder_lr_ratio=kwargs.get("loraplus_text_encoder_lr_ratio"),
        )
        network.apply_to(text_encoders if apply_te else None, dit, apply_text_encoder=apply_te, apply_unet=apply_unet)
        info = network.load_weights(sd)
        logger.info(f"Loaded native LoRA weights (dim_from_weights) from {cfg.network_weights}: {info}")
    else:
        network = LoRANetwork(
            dit,
            text_encoders=text_encoders if apply_te else None,
            prefix=target_spec.lora_prefix,
            multiplier=1.0,
            lora_dim=int(cfg.network_dim),
            alpha=float(cfg.network_alpha),
            conv_lora_dim=kwargs.get("conv_dim"),
            conv_alpha=kwargs.get("conv_alpha"),
            dropout=cfg.network_dropout,
            rank_dropout=kwargs.get("rank_dropout"),
            module_dropout=kwargs.get("module_dropout"),
            target_names=target_spec.target_names,
            target_modules=target_spec.target_module_classes,
            include_patterns=inc_patterns or None,
            exclude_patterns=exc_patterns or None,
            loraplus_lr_ratio=kwargs.get("loraplus_lr_ratio"),
            loraplus_unet_lr_ratio=kwargs.get("loraplus_unet_lr_ratio"),
            loraplus_text_encoder_lr_ratio=kwargs.get("loraplus_text_encoder_lr_ratio"),
        )
        network.apply_to(text_encoders if apply_te else None, dit, apply_text_encoder=apply_te, apply_unet=apply_unet)
        if getattr(cfg, "network_weights", None):
            info = network.load_weights(cfg.network_weights)
            logger.info(f"Loaded native LoRA weights from {cfg.network_weights}: {info}")

    network.prepare_grad_etc(dit)
    recorded_kwargs = dict(kwargs)
    if target_spec.describe:
        recorded_kwargs.setdefault("target_spec", target_spec.describe)
    return network, recorded_kwargs


def create_network(
    cfg: Any,
    plugin: ModelPlugin,
    dit: nn.Module,
    *,
    text_encoders: Optional[Sequence[nn.Module]] = None,
    vae: Optional[nn.Module] = None,
    is_quantized: Optional[bool] = None,
) -> Tuple[nn.Module, dict[str, Any]]:
    """Create, attach, and prepare the training adapter (native LoRA or LyCORIS)."""
    default_module = f"amecore.lora_{plugin.spec.arch}" if plugin.spec.arch else "amecore.lora"
    net_module = str(getattr(cfg, "network_module", None) or default_module).strip()
    net_kwargs = cfg.parsed_network_args() if hasattr(cfg, "parsed_network_args") else {}
    target_spec = plugin.lora_target_spec(cfg, dit)

    apply_unet = not bool(getattr(cfg, "network_train_text_encoder_only", False))
    apply_te = (
        not bool(getattr(cfg, "network_train_unet_only", True))
        and plugin.spec.supports_text_encoder_training
        and bool(text_encoders)
    )
    quantized = is_quantized_model(dit) if is_quantized is None else bool(is_quantized)
    if not quantized:
        quantized = bool(getattr(cfg, "fp8_scaled", False) or getattr(cfg, "convrot_int8", False))

    if is_lycoris_module(net_module):
        return _load_lycoris(
            cfg,
            target_spec,
            dit,
            text_encoders=text_encoders,
            vae=vae,
            net_kwargs=net_kwargs,
            quantized=quantized,
            apply_unet=apply_unet,
            apply_te=apply_te,
        )

    if is_native_lora_module(net_module):
        return _load_native_lora(
            cfg,
            target_spec,
            dit,
            text_encoders=text_encoders,
            net_kwargs=net_kwargs,
            apply_unet=apply_unet,
            apply_te=apply_te,
        )

    raise ValueError(
        f"Unsupported network_module in ameCORE / ameCORE 不支持的网络模块: {net_module!r}. "
        "Use 'amecore.lora_<arch>' (e.g. 'amecore.lora_krea2') or 'lycoris.kohya'."
    )


_MERGE_SUFFIXES: Tuple[Tuple[str, str], ...] = (
    (".lora_A.default.weight", "down"),
    (".lora_B.default.weight", "up"),
    (".lora_down.weight", "down"),
    (".lora_up.weight", "up"),
    (".lora_A.weight", "down"),
    (".lora_B.weight", "up"),
    (".lora_A", "down"),
    (".lora_B", "up"),
    (".alpha", "alpha"),
)


def _build_merge_alias_map(model: nn.Module) -> dict[str, nn.Module]:
    alias_map: dict[str, nn.Module] = {}
    for name, mod in model.named_modules():
        if not name or hasattr(mod, "_orig_mod"):
            continue
        if not isinstance(getattr(mod, "weight", None), torch.Tensor):
            continue
        clean = ".".join(part for part in name.split(".") if part != "_orig_mod")
        under = clean.replace(".", "_")
        for alias in (
            clean,
            f"diffusion_model.{clean}",
            f"model.diffusion_model.{clean}",
            f"transformer.{clean}",
            f"lora_unet_{under}",
            f"lora_transformer_{under}",
            f"lora_unet.{clean}",
        ):
            alias_map.setdefault(alias, mod)
    return alias_map


def merge_base_weights(
    model: nn.Module,
    weights_paths: Sequence[Union[str, Path]],
    multipliers: Optional[Sequence[float]] = None,
) -> int:
    """Merge standard LoRA weight files in-place into an unquantized base model."""
    paths = [str(p) for p in (weights_paths or ()) if str(p).strip()]
    if not paths:
        return 0
    if is_quantized_model(model):
        raise ValueError(
            "Cannot merge base_weights into a quantized base model (FP8 / ConvRot INT8) / "
            "量化基座（FP8 / ConvRot INT8）不支持合并 base_weights"
        )

    alias_map = _build_merge_alias_map(model)
    mult_list = list(multipliers or ())
    total_merged = 0

    for idx, path in enumerate(paths):
        mult = float(mult_list[idx]) if idx < len(mult_list) else 1.0
        if mult == 0.0:
            continue
        if not os.path.isfile(path):
            raise FileNotFoundError(f"base_weights file not found / 未找到底模合并权重文件: {path}")

        sd = (
            safetensors.torch.load_file(path)
            if os.path.splitext(path)[1].lower() == ".safetensors"
            else torch.load(path, map_location="cpu", weights_only=True)
        )
        groups: dict[str, dict[str, torch.Tensor]] = {}
        for key, tensor in sd.items():
            for suffix, part in _MERGE_SUFFIXES:
                if key.endswith(suffix):
                    groups.setdefault(key[: -len(suffix)], {})[part] = tensor
                    break

        file_merged = 0
        file_unmatched = 0
        with torch.no_grad():
            for base, parts in groups.items():
                down = parts.get("down")
                up = parts.get("up")
                if down is None or up is None:
                    continue
                mod = alias_map.get(base)
                if mod is None:
                    file_unmatched += 1
                    continue
                weight = mod.weight
                dev = weight.device
                d = down.to(device=dev, dtype=torch.float32)
                u = up.to(device=dev, dtype=torch.float32)
                rank = int(d.shape[0])
                alpha = parts.get("alpha")
                scale = (float(alpha.detach().float().item()) / rank) if alpha is not None else 1.0

                if d.ndim == 2 and u.ndim == 2:
                    delta = u @ d
                elif d.ndim == 4 and u.ndim == 4 and d.shape[2:] == (1, 1) and u.shape[2:] == (1, 1):
                    delta = (u.squeeze(-1).squeeze(-1) @ d.squeeze(-1).squeeze(-1)).unsqueeze(-1).unsqueeze(-1)
                elif d.ndim == 4 and u.ndim == 4:
                    delta = F.conv2d(d.permute(1, 0, 2, 3), u).permute(1, 0, 2, 3)
                else:
                    raise ValueError(
                        f"Unsupported LoRA weight shape in {path} for {base}: down={tuple(d.shape)}, up={tuple(u.shape)}"
                    )
                if delta.shape != weight.shape:
                    raise ValueError(
                        f"Shape mismatch merging {base} from {path}: delta={tuple(delta.shape)} vs weight={tuple(weight.shape)}"
                    )
                weight.data.copy_((weight.data.float() + delta * (mult * scale)).to(dtype=weight.dtype))
                file_merged += 1

        if file_merged == 0:
            raise ValueError(
                f"No matching standard LoRA weights merged from {path} / "
                f"未能从 {path} 合并任何匹配的标准 LoRA 层（请检查权重格式与底模是否匹配）"
            )
        logger.info(
            "merging module: %s (multiplier=%g, merged=%d, unmatched=%d) / 正在合并底模权重: %s（已合并 %d 层）",
            path,
            mult,
            file_merged,
            file_unmatched,
            path,
            file_merged,
        )
        total_merged += file_merged

    return total_merged
