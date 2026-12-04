"""Dataset TOML helpers for sd-scripts DreamBooth directory training."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


SUBSET_TIMESTEP_OFFSETS_KEY = "subset_timestep_offsets"


def normalize_subset_timestep_offsets(value: Any) -> dict[str, float]:
    """Return finite, non-zero per-subset offsets keyed by folder name."""
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise ValueError("subset_timestep_offsets must be an object / 子集时间步偏移必须是对象")

    offsets: dict[str, float] = {}
    for raw_name, raw_offset in value.items():
        name = str(raw_name).strip()
        if not name or "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError(f"Invalid dataset subset name / 数据集子集名称无效: {raw_name}")
        if raw_offset in (None, ""):
            continue
        try:
            offset = float(raw_offset)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid timestep sampling offset for subset '{name}' / 子集“{name}”的时间步偏移无效"
            ) from exc
        if not math.isfinite(offset):
            raise ValueError(
                f"Timestep sampling offset must be finite for subset '{name}' / 子集“{name}”的时间步偏移必须是有限数字"
            )
        if offset != 0.0:
            offsets[name] = offset
    return offsets


def parse_dreambooth_folder(name: str, *, require_name: bool = False) -> tuple[int, str] | None:
    """Match sd-scripts. The training folder UI and rename tool also require a label."""
    prefix, _, label = name.partition("_")
    if require_name and (not label or not prefix.isdecimal()):
        return None
    try:
        repeats = int(prefix)
    except ValueError:
        return None
    return (repeats, label) if repeats >= 1 else None


def _dreambooth_subsets(base_dir: str | None, *, is_reg: bool) -> list[dict[str, Any]]:
    from backend.training.config.storage_paths import resolve_existing_dir

    root = resolve_existing_dir(base_dir)
    if root is None:
        return []

    subsets: list[dict[str, Any]] = []
    # Match config_util.generate_dreambooth_subsets_config_by_subdirs: regularization
    # registration is order-sensitive, including when no dataset TOML is generated.
    for subdir in root.iterdir():
        if not subdir.is_dir():
            continue
        parsed = parse_dreambooth_folder(subdir.name)
        if parsed is None:
            continue
        repeats, label = parsed
        subsets.append(
            {
                "image_dir": str(subdir),
                "num_repeats": repeats,
                "is_reg": is_reg,
                "class_tokens": label,
            }
        )
    return subsets


def build_sd_scripts_dataset_config(
    config: dict[str, Any], subset_timestep_offsets: dict[str, float]
) -> dict[str, Any]:
    """Reproduce sd-scripts' directory subsets and attach per-subset offsets."""
    train_subsets = _dreambooth_subsets(str(config.get("train_data_dir") or ""), is_reg=False)
    reg_subsets = _dreambooth_subsets(str(config.get("reg_data_dir") or ""), is_reg=True)
    available = {Path(subset["image_dir"]).name for subset in train_subsets}
    unknown = sorted(set(subset_timestep_offsets) - available)
    if unknown:
        names = ", ".join(unknown)
        raise ValueError(f"Dataset subsets no longer exist: {names} / 数据集子集已不存在: {names}")

    for subset in train_subsets:
        offset = subset_timestep_offsets.get(Path(subset["image_dir"]).name)
        if offset is not None:
            subset["custom_attributes"] = {"timestep_sampling": {"offset": offset}}

    return {"datasets": [{"subsets": train_subsets + reg_subsets}]}
