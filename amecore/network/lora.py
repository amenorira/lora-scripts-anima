"""Native generic LoRA implementation for ameCORE.

Contract with ``backend/training/preview/live.py``:
- Each ``LoRAModule`` stores the original layer's forward as ``self.org_forward``
  and removes ``self.org_module`` from child modules in ``apply_to()``.
- ``LoRAModule.state_dict()`` contains strictly ``lora_down.weight``,
  ``lora_up.weight``, and ``alpha`` so ``parse_training_adapter()`` reconstructs
  live preview deltas without merging into frozen/quantized base weights.
"""
from __future__ import annotations

import logging
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import safetensors.torch
import torch
import torch.nn as nn
import torch.nn.functional as F

from amecore.bridge import sd_runtime
from amecore.kernels.lora import fused_lora_linear

logger = logging.getLogger(__name__)


class LoRAModule(nn.Module):
    """Low-rank adapter that patches ``org_module.forward`` in place."""

    def __init__(
        self,
        lora_name: str,
        org_module: nn.Module,
        multiplier: float = 1.0,
        lora_dim: int = 4,
        alpha: Optional[float] = 1.0,
        dropout: Optional[float] = None,
        rank_dropout: Optional[float] = None,
        module_dropout: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.lora_name = lora_name
        self.lora_dim = int(lora_dim)
        cls_name = org_module.__class__.__name__

        if cls_name == "Conv2d":
            in_dim, out_dim = org_module.in_channels, org_module.out_channels
            self.lora_down = nn.Conv2d(
                in_dim, self.lora_dim, org_module.kernel_size, org_module.stride, org_module.padding, bias=False
            )
            self.lora_up = nn.Conv2d(self.lora_dim, out_dim, (1, 1), (1, 1), bias=False)
            self._is_conv = True
        elif cls_name == "Conv3d":
            in_dim, out_dim = org_module.in_channels, org_module.out_channels
            self.lora_down = nn.Conv3d(
                in_dim, self.lora_dim, org_module.kernel_size, org_module.stride, org_module.padding, bias=False
            )
            self.lora_up = nn.Conv3d(self.lora_dim, out_dim, (1, 1, 1), (1, 1, 1), bias=False)
            self._is_conv = True
        elif hasattr(org_module, "in_features") and hasattr(org_module, "out_features"):
            in_dim, out_dim = int(org_module.in_features), int(org_module.out_features)
            self.lora_down = nn.Linear(in_dim, self.lora_dim, bias=False)
            self.lora_up = nn.Linear(self.lora_dim, out_dim, bias=False)
            self._is_conv = False
        else:
            raise TypeError(f"Unsupported LoRA target module type: {cls_name}")

        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)

        if isinstance(alpha, torch.Tensor):
            alpha = float(alpha.detach().float().cpu().item())
        alpha_val = float(self.lora_dim) if (alpha is None or float(alpha) == 0.0) else float(alpha)
        self.scale = alpha_val / float(self.lora_dim)
        self.register_buffer("alpha", torch.tensor(alpha_val))

        self.multiplier = float(multiplier)
        self.dropout = float(dropout) if dropout else None
        self.rank_dropout = float(rank_dropout) if rank_dropout else None
        self.module_dropout = float(module_dropout) if module_dropout else None
        self.enabled = True

        # Keep org_module outside nn.Module._modules via a plain list once applied
        # so state_dict() stays strictly {lora_down.weight, lora_up.weight, alpha}.
        self._org_module_ref: list[nn.Module] = [org_module]
        self.org_forward = None

    def apply_to(self) -> None:
        org_module = self._org_module_ref[0]
        if self.org_forward is None:
            self.org_forward = org_module.forward
            org_module.forward = self.forward

    def restore(self) -> None:
        if self.org_forward is not None:
            self._org_module_ref[0].forward = self.org_forward
            self.org_forward = None

    def _load_from_state_dict(
        self,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if self.alpha.device.type != "meta":
            alpha_val = float(self.alpha.item())
            if alpha_val == 0.0:
                alpha_val = float(self.lora_dim)
                self.alpha.fill_(alpha_val)
            self.scale = alpha_val / float(self.lora_dim)

    @staticmethod
    def _autocast_enabled_for(x: torch.Tensor) -> bool:
        if not x.is_floating_point():
            return False
        try:
            return torch.is_autocast_enabled(x.device.type)
        except TypeError:
            return torch.is_autocast_enabled()

    def _rank_dropout_mask(self, lx: torch.Tensor) -> torch.Tensor:
        mask = (torch.rand((lx.size(0), self.lora_dim), device=lx.device) > self.rank_dropout).to(lx.dtype)
        extra = lx.ndim - 2
        if extra <= 0:
            return mask
        if self._is_conv:
            return mask.view(mask.shape[0], mask.shape[1], *([1] * extra))
        return mask.view(mask.shape[0], *([1] * extra), mask.shape[1])

    def _match_input_dtype(self, x: torch.Tensor) -> torch.Tensor:
        target_dtype = self.lora_down.weight.dtype
        if x.is_floating_point() and x.dtype != target_dtype and not self._autocast_enabled_for(x):
            return x.to(target_dtype)
        return x

    @staticmethod
    def _match_output_dtype(value: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if value.is_floating_point() and ref.is_floating_point() and value.dtype != ref.dtype:
            return value.to(ref.dtype)
        return value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        org_out = self.org_forward(x)
        if not self.enabled or self.multiplier == 0.0:
            return org_out

        if self.module_dropout is not None and self.training:
            if torch.rand(1).item() < self.module_dropout:
                return org_out

        use_fused = (
            not self._is_conv
            and not (self.training and (self.dropout is not None or self.rank_dropout is not None))
            and not self.lora_down._forward_hooks
            and not self.lora_up._forward_hooks
            and not self.lora_down._backward_hooks
            and not self.lora_up._backward_hooks
        )
        if use_fused:
            x_in = self._match_input_dtype(x)
            down_w = self.lora_down.weight
            up_w = self.lora_up.weight
            if self._autocast_enabled_for(x_in):
                try:
                    ac_dtype = torch.get_autocast_dtype(x_in.device.type)
                except Exception:
                    ac_dtype = org_out.dtype
                if x_in.dtype != ac_dtype:
                    x_in = x_in.to(ac_dtype)
                if down_w.dtype != ac_dtype:
                    down_w = down_w.to(ac_dtype)
                if up_w.dtype != ac_dtype:
                    up_w = up_w.to(ac_dtype)
            return fused_lora_linear(org_out, x_in, down_w, up_w, self.multiplier * self.scale)

        lx = self.lora_down(self._match_input_dtype(x))

        if self.dropout is not None and self.training:
            lx = F.dropout(lx, p=self.dropout, training=True)

        if self.rank_dropout is not None and self.training:
            lx = lx * self._rank_dropout_mask(lx)
            scale = self.scale / (1.0 - self.rank_dropout)
        else:
            scale = self.scale

        lx = self.lora_up(lx)
        eff_scale = self.multiplier * scale
        out = org_out + lx if eff_scale == 1.0 else torch.add(org_out, lx, alpha=eff_scale)
        return self._match_output_dtype(out, org_out)


def _is_supported_target(module: nn.Module, *, enable_conv: bool = False) -> Tuple[bool, bool]:
    """Return ``(is_supported, is_spatial_conv)``."""
    name = module.__class__.__name__
    if name == "Linear" or (isinstance(module, nn.Linear)):
        return True, False
    if name == "Conv2d":
        is_1x1 = getattr(module, "kernel_size", None) == (1, 1)
        return (is_1x1 or enable_conv), not is_1x1
    if name == "Conv3d":
        is_1x1 = getattr(module, "kernel_size", None) == (1, 1, 1)
        return (is_1x1 or enable_conv), not is_1x1
    return False, False


class LoRANetwork(nn.Module):
    """Generic LoRA network supporting exact target sets, regex filters, and LoRA+."""

    def __init__(
        self,
        unet: nn.Module,
        *,
        text_encoders: Optional[Union[nn.Module, Sequence[nn.Module]]] = None,
        prefix: str = "lora_unet",
        text_encoder_prefix: str = "lora_te",
        multiplier: float = 1.0,
        lora_dim: int = 4,
        alpha: Optional[float] = 1.0,
        conv_lora_dim: Optional[int] = None,
        conv_alpha: Optional[float] = None,
        dropout: Optional[float] = None,
        rank_dropout: Optional[float] = None,
        module_dropout: Optional[float] = None,
        target_names: Optional[Iterable[str]] = None,
        target_modules: Optional[Sequence[str]] = None,
        include_patterns: Optional[Sequence[str]] = None,
        exclude_patterns: Optional[Sequence[str]] = None,
        modules_dim: Optional[Dict[str, int]] = None,
        modules_alpha: Optional[Dict[str, float]] = None,
        loraplus_lr_ratio: Optional[float] = None,
        loraplus_unet_lr_ratio: Optional[float] = None,
        loraplus_text_encoder_lr_ratio: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.text_encoder_prefix = text_encoder_prefix
        self.multiplier = float(multiplier)
        self.lora_dim = int(lora_dim)
        self.alpha = float(lora_dim) if alpha is None else float(alpha)
        self.conv_lora_dim = int(conv_lora_dim) if conv_lora_dim else None
        self.conv_alpha = float(conv_alpha) if conv_alpha is not None else self.alpha
        self.dropout = float(dropout) if dropout else None
        self.rank_dropout = float(rank_dropout) if rank_dropout else None
        self.module_dropout = float(module_dropout) if module_dropout else None

        self.loraplus_lr_ratio = float(loraplus_lr_ratio) if loraplus_lr_ratio is not None else None
        self.loraplus_unet_lr_ratio = float(loraplus_unet_lr_ratio) if loraplus_unet_lr_ratio is not None else None
        self.loraplus_text_encoder_lr_ratio = (
            float(loraplus_text_encoder_lr_ratio) if loraplus_text_encoder_lr_ratio is not None else None
        )

        exact_set = set(target_names) if target_names is not None else None
        target_mod_set = set(target_modules) if target_modules is not None else None
        inc_res = [re.compile(p) for p in (include_patterns or ())]
        exc_res = [re.compile(p) for p in (exclude_patterns or ())]

        self.unet_loras: List[LoRAModule] = self._build_modules(
            unet,
            prefix=prefix,
            exact_set=exact_set,
            target_mod_set=target_mod_set,
            inc_res=inc_res,
            exc_res=exc_res,
            modules_dim=modules_dim,
            modules_alpha=modules_alpha,
        )
        self.text_encoder_loras: List[LoRAModule] = []
        if text_encoders is not None:
            te_list = [text_encoders] if isinstance(text_encoders, nn.Module) else list(text_encoders)
            multi = len(te_list) > 1
            for idx, te in enumerate(te_list):
                if te is None:
                    continue
                te_pfx = f"{text_encoder_prefix}{idx + 1}" if multi else text_encoder_prefix
                self.text_encoder_loras.extend(
                    self._build_modules(
                        te,
                        prefix=te_pfx,
                        exact_set=None,
                        target_mod_set=None,
                        inc_res=inc_res,
                        exc_res=exc_res,
                        modules_dim=modules_dim,
                        modules_alpha=modules_alpha,
                    )
                )

        self.loras: List[LoRAModule] = self.text_encoder_loras + self.unet_loras
        seen: set[str] = set()
        for lora in self.loras:
            if lora.lora_name in seen:
                raise ValueError(f"Duplicate LoRA module name: {lora.lora_name}")
            seen.add(lora.lora_name)

        logger.info(
            f"Created native LoRA: unet={len(self.unet_loras)}, text_encoder={len(self.text_encoder_loras)}, "
            f"dim={self.lora_dim}, alpha={self.alpha} / "
            f"已创建原生 LoRA：主干 {len(self.unet_loras)} 层，文本编码器 {len(self.text_encoder_loras)} 层"
        )

    def _build_modules(
        self,
        root: nn.Module,
        *,
        prefix: str,
        exact_set: Optional[set[str]],
        target_mod_set: Optional[set[str]],
        inc_res: list[re.Pattern[str]],
        exc_res: list[re.Pattern[str]],
        modules_dim: Optional[Dict[str, int]],
        modules_alpha: Optional[Dict[str, float]],
    ) -> List[LoRAModule]:
        loras: List[LoRAModule] = []
        enable_conv = self.conv_lora_dim is not None and self.conv_lora_dim > 0

        # Collect eligible container prefixes if target_mod_set is specified without exact_set.
        allowed_roots: Optional[set[str]] = None
        if exact_set is None and target_mod_set is not None:
            allowed_roots = {name for name, m in root.named_modules() if m.__class__.__name__ in target_mod_set}

        for name, mod in root.named_modules():
            if not name:
                continue
            # Strip torch.compile's _orig_mod wrapper segment if present.
            clean_name = ".".join(part for part in name.split(".") if part != "_orig_mod")
            if hasattr(mod, "_orig_mod"):
                continue

            supported, is_spatial_conv = _is_supported_target(mod, enable_conv=enable_conv)
            if not supported:
                continue

            if exact_set is not None:
                if clean_name not in exact_set:
                    continue
            elif allowed_roots is not None:
                if not any(
                    clean_name == r or clean_name.startswith(r + ".") for r in allowed_roots
                ):
                    continue

            if inc_res and not any(p.fullmatch(clean_name) or p.search(clean_name) for p in inc_res):
                continue
            if exc_res and any(p.fullmatch(clean_name) or p.search(clean_name) for p in exc_res):
                continue

            lora_name = f"{prefix}_{clean_name}".replace(".", "_")
            if modules_dim is not None:
                if lora_name not in modules_dim:
                    continue
                dim = int(modules_dim[lora_name])
                alpha = float(modules_alpha.get(lora_name, dim)) if modules_alpha else float(dim)
            else:
                dim = self.conv_lora_dim if is_spatial_conv else self.lora_dim
                alpha = self.conv_alpha if is_spatial_conv else self.alpha

            if not dim or dim <= 0:
                continue

            loras.append(
                LoRAModule(
                    lora_name=lora_name,
                    org_module=mod,
                    multiplier=self.multiplier,
                    lora_dim=dim,
                    alpha=alpha,
                    dropout=self.dropout,
                    rank_dropout=self.rank_dropout,
                    module_dropout=self.module_dropout,
                )
            )
        return loras

    def apply_to(
        self,
        text_encoder: Any = None,
        unet: Any = None,
        apply_text_encoder: bool = False,
        apply_unet: bool = True,
    ) -> None:
        del text_encoder, unet
        if not apply_text_encoder:
            self.text_encoder_loras = []
        if not apply_unet:
            self.unet_loras = []
        self.loras = self.text_encoder_loras + self.unet_loras
        if not self.loras:
            raise RuntimeError("No LoRA modules matched target layers / 未匹配到任何 LoRA 目标层")
        for lora in self.loras:
            lora.apply_to()
            self.add_module(lora.lora_name, lora)

    def restore(self) -> None:
        for lora in self.loras:
            lora.restore()

    def set_multiplier(self, multiplier: float) -> None:
        self.multiplier = float(multiplier)
        for lora in self.loras:
            lora.multiplier = self.multiplier

    def set_enabled(self, enabled: bool) -> None:
        for lora in self.loras:
            lora.enabled = bool(enabled)

    def set_loraplus_lr_ratio(
        self,
        loraplus_lr_ratio: Optional[float] = None,
        loraplus_unet_lr_ratio: Optional[float] = None,
        loraplus_text_encoder_lr_ratio: Optional[float] = None,
    ) -> None:
        self.loraplus_lr_ratio = float(loraplus_lr_ratio) if loraplus_lr_ratio is not None else None
        self.loraplus_unet_lr_ratio = float(loraplus_unet_lr_ratio) if loraplus_unet_lr_ratio is not None else None
        self.loraplus_text_encoder_lr_ratio = (
            float(loraplus_text_encoder_lr_ratio) if loraplus_text_encoder_lr_ratio is not None else None
        )

    def prepare_grad_etc(self, *models: Any) -> None:
        del models
        self.requires_grad_(True)

    def on_epoch_start(self, *models: Any) -> None:
        del models
        self.train()

    def prepare_optimizer_params(
        self,
        text_encoder_lr: Optional[float] = None,
        unet_lr: Optional[float] = None,
        learning_rate: Optional[float] = None,
        **kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        del kwargs
        self.requires_grad_(True)
        default_lr = learning_rate if learning_rate is not None else 1e-4

        all_params: List[Dict[str, Any]] = []
        lr_descriptions: List[str] = []

        def _assemble(
            loras: List[LoRAModule],
            base_lr: float,
            ratio: Optional[float],
            desc_prefix: str,
        ) -> None:
            down_or_all: List[nn.Parameter] = []
            up_plus: List[nn.Parameter] = []
            for lora in loras:
                # Keep lora_down then lora_up ordering for paired optimizers (LoRA-Muon / LoRA-RITE).
                for name, param in lora.named_parameters():
                    if not param.requires_grad:
                        continue
                    if ratio is not None and ratio != 1.0 and "lora_up" in name:
                        up_plus.append(param)
                    else:
                        down_or_all.append(param)
            if down_or_all:
                all_params.append({"params": down_or_all, "lr": float(base_lr)})
                lr_descriptions.append(desc_prefix)
            if up_plus and ratio is not None:
                all_params.append({"params": up_plus, "lr": float(base_lr) * float(ratio)})
                lr_descriptions.append(f"{desc_prefix} plus")

        if self.text_encoder_loras:
            te_lr = default_lr if text_encoder_lr is None else text_encoder_lr
            te_ratio = self.loraplus_text_encoder_lr_ratio or self.loraplus_lr_ratio
            _assemble(self.text_encoder_loras, te_lr, te_ratio, "textencoder")

        if self.unet_loras:
            u_lr = default_lr if unet_lr is None else unet_lr
            u_ratio = self.loraplus_unet_lr_ratio or self.loraplus_lr_ratio
            _assemble(self.unet_loras, u_lr, u_ratio, "unet")

        return all_params, lr_descriptions

    def apply_max_norm_regularization(
        self, max_norm_value: float, device: torch.device
    ) -> Tuple[int, float, float]:
        keys_scaled = 0
        norms: List[float] = []
        with torch.no_grad():
            for lora in self.loras:
                down = lora.lora_down.weight.to(device=device, dtype=torch.float32)
                up = lora.lora_up.weight.to(device=device, dtype=torch.float32)
                scale = float(lora.scale)
                if down.ndim == 2:
                    updown = up @ down
                elif down.ndim == 4 and down.shape[2:] == (1, 1):
                    updown = (up.squeeze(-1).squeeze(-1) @ down.squeeze(-1).squeeze(-1)).unsqueeze(-1).unsqueeze(-1)
                elif down.ndim == 4:
                    updown = F.conv2d(down.permute(1, 0, 2, 3), up).permute(1, 0, 2, 3)
                else:
                    continue
                updown.mul_(scale)
                norm = updown.norm().clamp(min=max_norm_value / 2.0)
                desired = torch.clamp(norm, max=max_norm_value)
                ratio = float((desired / norm).item())
                if ratio != 1.0:
                    sqrt_ratio = math.sqrt(ratio)
                    lora.lora_up.weight.mul_(sqrt_ratio)
                    lora.lora_down.weight.mul_(sqrt_ratio)
                    keys_scaled += 1
                norms.append(float(norm.item()) * ratio)
        if not norms:
            return 0, 0.0, 0.0
        return keys_scaled, sum(norms) / len(norms), max(norms)

    def load_weights(self, file_or_sd: Union[str, Path, Dict[str, torch.Tensor]]) -> Dict[str, List[str]]:
        if isinstance(file_or_sd, dict):
            weights_sd = file_or_sd
        else:
            path = str(file_or_sd)
            weights_sd = (
                safetensors.torch.load_file(path)
                if os.path.splitext(path)[1].lower() == ".safetensors"
                else torch.load(path, map_location="cpu", weights_only=True)
            )
        missing, unexpected = self.load_state_dict(weights_sd, strict=False)
        info: Dict[str, List[str]] = {}
        if missing:
            info["missing"] = list(missing)
        if unexpected:
            info["unexpected"] = list(unexpected)
        return info

    def save_weights(
        self,
        file: Union[str, Path],
        dtype: Optional[torch.dtype] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        path = str(file)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        sd: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            t = v.detach().to("cpu")
            if dtype is not None and t.is_floating_point() and t.dtype != dtype:
                t = t.to(dtype)
            else:
                t = t.clone()
            sd[k] = t

        if os.path.splitext(path)[1].lower() == ".safetensors":
            out_meta: Optional[Dict[str, str]] = None
            if metadata:
                out_meta = {str(k): str(v) for k, v in metadata.items()}
                model_hash, legacy_hash = sd_runtime.precalculate_safetensors_hashes(sd, out_meta)
                out_meta["sshs_model_hash"] = model_hash
                out_meta["sshs_legacy_hash"] = legacy_hash
            safetensors.torch.save_file(sd, path, metadata=out_meta)
        else:
            torch.save(sd, path)

    @classmethod
    def from_weights(
        cls,
        unet: nn.Module,
        weights: Union[str, Path, Dict[str, torch.Tensor]],
        *,
        text_encoders: Optional[Union[nn.Module, Sequence[nn.Module]]] = None,
        multiplier: float = 1.0,
        prefix: str = "lora_unet",
        dropout: Optional[float] = None,
        rank_dropout: Optional[float] = None,
        module_dropout: Optional[float] = None,
        loraplus_lr_ratio: Optional[float] = None,
        loraplus_unet_lr_ratio: Optional[float] = None,
        loraplus_text_encoder_lr_ratio: Optional[float] = None,
    ) -> Tuple["LoRANetwork", Dict[str, torch.Tensor]]:
        """Instantiate a ``LoRANetwork`` matching the ranks/alphas stored in ``weights``."""
        if isinstance(weights, dict):
            sd = weights
        else:
            path = str(weights)
            sd = (
                safetensors.torch.load_file(path)
                if os.path.splitext(path)[1].lower() == ".safetensors"
                else torch.load(path, map_location="cpu", weights_only=True)
            )
        modules_dim: Dict[str, int] = {}
        modules_alpha: Dict[str, float] = {}
        for key, value in sd.items():
            if "." not in key:
                continue
            lora_name = key.split(".", 1)[0]
            if key.endswith(".lora_down.weight"):
                modules_dim[lora_name] = int(value.shape[0])
            elif key.endswith(".alpha"):
                modules_alpha[lora_name] = float(value.detach().float().cpu().item())

        net = cls(
            unet,
            text_encoders=text_encoders,
            prefix=prefix,
            multiplier=multiplier,
            dropout=dropout,
            rank_dropout=rank_dropout,
            module_dropout=module_dropout,
            modules_dim=modules_dim,
            modules_alpha=modules_alpha,
            loraplus_lr_ratio=loraplus_lr_ratio,
            loraplus_unet_lr_ratio=loraplus_unet_lr_ratio,
            loraplus_text_encoder_lr_ratio=loraplus_text_encoder_lr_ratio,
        )
        return net, sd
