"""Dataset diagnostics metadata, config/manifest resolution, and caption/dimension readers."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from backend.constants import REPO_ROOT
from backend.monitor.run_control import read_object
from backend.monitor.run_registry import read_run_config

if TYPE_CHECKING:
    from backend.monitor.dataset_diagnostics import _LossFileState

LOSS_FILE = "loss.jsonl"
MANIFEST_FILE = "manifest.json"

HIGH_RESIDUAL_THRESHOLD = 0.20
LOW_RESIDUAL_THRESHOLD = -0.20
CONVERGING_SLOPE_THRESHOLD = -0.02
MIN_CONVERGING_SLOPE_THRESHOLD = -0.004
CONVERGING_CUMULATIVE_DROP = 0.10
_MAX_DETAIL_SAMPLES = 500
_MAX_METADATA_PREVIEW_BYTES = 16 * 1024 * 1024
_IMAGE_ID_RE = re.compile(r"^[0-9a-f]{16}$")


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except OverflowError:
        return None
    return fval if math.isfinite(fval) else None


def _opt_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _image_id_for_key(image_key: str) -> str:
    return hashlib.sha1(image_key.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _normalize_image_key(raw_key: str) -> str:
    """Normalize path separators, redundant slashes, and Windows drive letter casing."""
    text = str(raw_key or "").replace("\\", "/").strip()
    if not text:
        return ""
    unc_prefix = "//" if text.startswith("//") else ""
    body = re.sub(r"/+", "/", text[2:] if unc_prefix else text)
    normalized = unc_prefix + body
    if len(normalized) > 1 and normalized.endswith("/") and not (len(normalized) == 3 and normalized[1] == ":"):
        normalized = normalized.rstrip("/")
    if len(normalized) >= 2 and normalized[0].isalpha() and normalized[1] == ":":
        normalized = normalized[0].upper() + normalized[1:]
    return normalized


def _case_key(path_text: str) -> str:
    """Fold Windows / drive-qualified paths 1:1 per character for consistent deduplication."""
    if os.name == "nt" or (len(path_text) >= 2 and path_text[0].isalpha() and path_text[1] == ":"):
        if path_text.isascii():
            return path_text.lower()
        return "".join(ch.lower() if len(ch.lower()) == 1 else ch for ch in path_text)
    return path_text


def _split_image_key(raw_key: str) -> tuple[str, str, str]:
    """Return (filename, full_directory, concise_dir_label) independent of OS separators."""
    normalized = _normalize_image_key(raw_key)
    if "/" not in normalized:
        return normalized or "(unknown)", "", ""
    directory, name = normalized.rsplit("/", 1)
    parts = [part for part in PurePosixPath(directory).parts if part not in ("", "/")]
    if not parts:
        dir_label = directory
    elif len(parts) == 1:
        dir_label = parts[0]
    else:
        dir_label = "/".join(parts[-2:])
    return name or normalized, directory, dir_label


def _run_config(record: dict[str, Any] | None) -> dict[str, Any]:
    if not record or not record.get("run_path"):
        return {}
    return read_run_config(Path(record["run_path"]))


def _resolve_relative_path(raw_path: str | Path, manifest_cwd: str | None = None) -> Path:
    path = Path(str(raw_path))
    if path.is_absolute():
        return path
    if isinstance(manifest_cwd, str) and manifest_cwd.strip():
        cwd_candidate = Path(manifest_cwd.strip()) / path
        if cwd_candidate.exists():
            return cwd_candidate
        repo_candidate = REPO_ROOT / path
        return repo_candidate if repo_candidate.exists() else cwd_candidate
    return REPO_ROOT / path


def _dataset_config_path(
    record: dict[str, Any] | None,
    config: dict[str, Any] | None = None,
    *,
    manifest_cwd: str | None = None,
) -> Path | None:
    if not record or not record.get("run_path"):
        return None
    run_path = Path(record["run_path"])
    snapshot = run_path / "dataset.toml"
    if snapshot.is_file():
        return snapshot
    cfg = config if config is not None else _run_config(record)
    configured = cfg.get("dataset_config")
    if not configured:
        return None
    return _resolve_relative_path(str(configured), manifest_cwd=manifest_cwd)


def _dataset_config(
    record: dict[str, Any] | None,
    config: dict[str, Any],
    *,
    manifest_cwd: str | None = None,
) -> dict[str, Any] | None:
    """Read the dataset configuration used by the run, when one was supplied."""
    path = _dataset_config_path(record, config, manifest_cwd=manifest_cwd)
    if path is None:
        return None
    try:
        if path.suffix.lower() == ".json":
            with path.open("r", encoding="utf-8") as stream:
                value = json.load(stream)
            return value if isinstance(value, dict) else None
        import tomllib

        with path.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, UnicodeError, ValueError):
        return None


def _canonical_path(path: str | Path) -> str:
    try:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = REPO_ROOT / candidate
        return os.path.normcase(str(candidate.resolve()))
    except (OSError, RuntimeError, ValueError):
        return ""


def _manifest_matches_run(manifest: dict[str, Any] | None, run_id: str, available_runs: list[str]) -> bool:
    if not isinstance(manifest, dict) or not manifest or run_id == "all":
        return False
    m_run = manifest.get("run_id")
    if isinstance(m_run, str) and m_run.strip():
        return m_run.strip() == run_id
    return not available_runs or run_id == available_runs[-1]


def _match_manifest_and_trust(
    manifest: dict[str, Any] | None, run_id: str, available_runs: list[str],
) -> tuple[bool, bool, dict[str, Any]]:
    manifest_matches = _manifest_matches_run(manifest, run_id, available_runs)
    config_trusted = manifest_matches or (not manifest and (not available_runs or run_id == available_runs[-1]))
    active_manifest = manifest if manifest_matches else {}
    return manifest_matches, config_trusted, active_manifest


def _path_name_matches(cand_path: Any, runtime_name: Any) -> bool:
    if not cand_path or not runtime_name:
        return False
    left = Path(str(cand_path).replace("\\", "/").rstrip("/")).name
    right = Path(str(runtime_name).replace("\\", "/").rstrip("/")).name
    if not left or not right:
        return False
    if os.name == "nt" or (":" in str(cand_path)) or (":" in str(runtime_name)):
        return left.casefold() == right.casefold()
    return left == right


def _align_subset_cursor(
    subset_lookup: dict[tuple[int, int], dict[str, Any]],
    ds_index: int,
    cfg_subsets: list[dict[str, Any]],
    ds: dict[str, Any],
    general: dict[str, Any],
) -> dict[int, int]:
    """Align surviving runtime ss_datasets subset indices to original config subsets."""
    aligned: dict[int, int] = {}
    runtime_indices = sorted(sub_idx for (d_i, sub_idx) in subset_lookup if d_i == ds_index)
    cursor = 0
    for s_idx in runtime_indices:
        runtime = subset_lookup.get((ds_index, s_idx))
        if not runtime:
            continue
        name = runtime.get("metadata_file") or runtime.get("label")
        found = None
        for cfg_i in range(cursor, len(cfg_subsets)):
            cand = cfg_subsets[cfg_i]
            if not isinstance(cand, dict):
                continue
            cand_path = cand.get("metadata_file") if runtime.get("metadata_file") else (
                cand.get("image_dir") or ds.get("image_dir") or general.get("image_dir")
            )
            cand_reg = cand.get("is_reg", ds.get("is_reg", general.get("is_reg", False)))
            if _path_name_matches(cand_path, name) and (
                runtime.get("is_reg") is None or bool(cand_reg) == runtime["is_reg"]
            ):
                found = cfg_i
                break
        if found is not None:
            aligned[s_idx] = found
            cursor = found + 1
    return aligned


def _opt_subset_offset(*containers: dict[str, Any] | None) -> float | None:
    """Resolve custom_attributes.timestep_sampling.offset using subset -> dataset -> general precedence."""
    for container in containers:
        if not isinstance(container, dict):
            continue
        ca = container.get("custom_attributes")
        if ca is None:
            continue
        if not isinstance(ca, dict):
            return None
        ts = ca.get("timestep_sampling")
        if not isinstance(ts, dict):
            return None
        val = _opt_float(ts.get("offset"))
        return val if (val is not None and abs(val) > 1e-9) else None
    return None


def _build_subset_lookup(
    manifest: dict[str, Any], record: dict[str, Any] | None = None, *, allow_config: bool = True,
) -> tuple[dict[tuple[int, int], dict[str, Any]], set[str]]:
    lookup, reg_dirs, _ = _build_subset_metadata(manifest, record, allow_config=allow_config)
    return lookup, reg_dirs


def _build_subset_metadata(
    manifest: dict[str, Any], record: dict[str, Any] | None = None, *, allow_config: bool = True,
) -> tuple[dict[tuple[int, int], dict[str, Any]], set[str], set[str]]:
    metadata = manifest.get("metadata") if isinstance(manifest, dict) and isinstance(manifest.get("metadata"), dict) else {}
    lookup: dict[tuple[int, int], dict[str, Any]] = {}
    ss_datasets = metadata.get("ss_datasets")
    if isinstance(ss_datasets, list):
        for d_idx, ds in enumerate(ss_datasets):
            if not isinstance(ds, dict):
                continue
            subsets = ds.get("subsets")
            if not isinstance(subsets, list):
                continue
            for s_idx, sub in enumerate(subsets):
                if not isinstance(sub, dict):
                    continue
                label = sub.get("image_dir") or sub.get("metadata_file") or f"{d_idx}-{s_idx}"
                img_count = _opt_int(sub.get("img_count"))
                num_repeats = _opt_int(sub.get("num_repeats"))
                is_reg = bool(sub["is_reg"]) if "is_reg" in sub else False if sub.get("metadata_file") else None
                entry: dict[str, Any] = {
                    "label": str(label),
                    "is_reg": is_reg,
                    "num_repeats": num_repeats if num_repeats is not None and num_repeats > 0 else None,
                    "img_count": img_count if img_count is not None and img_count > 0 else None,
                    "metadata_file": sub.get("metadata_file"),
                    "class_tokens": sub.get("class_tokens"),
                }
                aug_flags = [k for k in ("flip_aug", "color_aug", "random_crop", "shuffle_caption") if sub.get(k)]
                if aug_flags:
                    entry["aug_flags"] = aug_flags
                offset = _opt_subset_offset(sub, ds)
                if offset is not None:
                    entry["timestep_offset"] = offset
                lookup[(d_idx, s_idx)] = entry
    reg_dirs: set[str] = set()
    train_dirs: set[str] = set()
    manifest_args = manifest.get("args") if isinstance(manifest, dict) and isinstance(manifest.get("args"), dict) else {}
    if manifest_args.get("reg_data_dir"):
        reg_dirs.add(str(manifest_args["reg_data_dir"]))
    if manifest_args.get("train_data_dir"):
        train_dirs.add(str(manifest_args["train_data_dir"]))
    manifest_cwd = manifest.get("cwd") if isinstance(manifest, dict) else None
    if allow_config:
        config = _run_config(record)
        if config.get("reg_data_dir"):
            reg_dirs.add(str(config["reg_data_dir"]))
        if config.get("train_data_dir"):
            train_dirs.add(str(config["train_data_dir"]))
        dataset_config = _dataset_config(record, config, manifest_cwd=manifest_cwd)
        if isinstance(dataset_config, dict):
            general = dataset_config.get("general") if isinstance(dataset_config.get("general"), dict) else {}
            for d_idx, ds in enumerate(dataset_config.get("datasets", [])):
                if not isinstance(ds, dict):
                    continue
                ds_subsets = ds.get("subsets")
                if not isinstance(ds_subsets, list):
                    continue
                cfg_subsets = [sub for sub in ds_subsets if isinstance(sub, dict)]
                for sub in cfg_subsets:
                    is_reg = sub.get("is_reg", ds.get("is_reg", general.get("is_reg", False)))
                    image_dir = sub.get("image_dir") or ds.get("image_dir") or general.get("image_dir")
                    if image_dir:
                        (reg_dirs if is_reg else train_dirs).add(str(image_dir))
                runtime_indices = sorted(sub_idx for (ds_idx, sub_idx) in lookup if ds_idx == d_idx)
                if runtime_indices:
                    aligned = _align_subset_cursor(lookup, d_idx, cfg_subsets, ds, general)
                    for s_idx in runtime_indices:
                        runtime = lookup[(d_idx, s_idx)]
                        cfg_idx = aligned.get(s_idx)
                        if cfg_idx is None:
                            if 0 <= s_idx < len(cfg_subsets):
                                offset = _opt_subset_offset(cfg_subsets[s_idx], ds, general)
                                if offset is not None:
                                    runtime.setdefault("timestep_offset", offset)
                            continue
                        cand = cfg_subsets[cfg_idx]
                        cand_path = cand.get("metadata_file") if runtime.get("metadata_file") else (
                            cand.get("image_dir") or ds.get("image_dir") or general.get("image_dir")
                        )
                        if cand_path:
                            runtime["source_path"] = _canonical_path(cand_path) or _case_key(_normalize_image_key(str(cand_path)))
                        offset = _opt_subset_offset(cand, ds, general)
                        if offset is not None:
                            runtime.setdefault("timestep_offset", offset)
                else:
                    for s_idx, sub in enumerate(cfg_subsets):
                        offset = _opt_subset_offset(sub, ds, general)
                        if offset is not None:
                            lookup.setdefault((d_idx, s_idx), {})["timestep_offset"] = offset
    return lookup, reg_dirs, train_dirs


def _decode_json_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def _build_dir_lookup(manifest: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Fallback metadata lookup for --train_data_dir / --reg_data_dir runs without ss_datasets."""
    metadata = manifest.get("metadata") if isinstance(manifest, dict) and isinstance(manifest.get("metadata"), dict) else {}
    if isinstance(metadata.get("ss_datasets"), list):
        return {"train": {}, "reg": {}}
    train_dirs: dict[str, dict[str, Any]] = {}
    reg_dirs: dict[str, dict[str, Any]] = {}
    for key, is_reg, target in (("ss_dataset_dirs", False, train_dirs), ("ss_reg_dataset_dirs", True, reg_dirs)):
        mapping = _decode_json_dict(metadata.get(key))
        for dir_name, info in mapping.items():
            if not isinstance(info, dict):
                continue
            img_count = _opt_int(info.get("img_count"))
            num_repeats = _opt_int(info.get("n_repeats"))
            target[str(dir_name)] = {
                "is_reg": is_reg,
                "img_count": img_count if img_count is not None and img_count > 0 else None,
                "num_repeats": num_repeats if num_repeats is not None and num_repeats > 0 else None,
            }
    return {"train": train_dirs, "reg": reg_dirs}


def _split_dir_lookup(
    dir_lookup: dict[str, Any] | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if not dir_lookup:
        return {}, {}
    if "train" in dir_lookup or "reg" in dir_lookup:
        train_map = dir_lookup.get("train")
        reg_map = dir_lookup.get("reg")
        if isinstance(train_map, dict) or isinstance(reg_map, dict):
            return (train_map if isinstance(train_map, dict) else {}), (reg_map if isinstance(reg_map, dict) else {})
    train_map = {k: v for k, v in dir_lookup.items() if isinstance(v, dict) and v.get("is_reg") is not True}
    reg_map = {k: v for k, v in dir_lookup.items() if isinstance(v, dict) and v.get("is_reg") is True}
    return train_map, reg_map


def _lookup_dir_info(dir_lookup: dict[str, Any] | None, label: str, is_reg: bool | None) -> dict[str, Any] | None:
    if not dir_lookup or not label:
        return None
    train_map, reg_map = _split_dir_lookup(dir_lookup)
    if is_reg is True:
        return reg_map.get(label)
    if is_reg is False:
        return train_map.get(label)
    in_train = train_map.get(label)
    in_reg = reg_map.get(label)
    if in_train and not in_reg:
        return in_train
    if in_reg and not in_train:
        return in_reg
    return None


def _unique_dataset_image_weight(ds: dict[str, Any], binfo: dict[str, Any] | None = None) -> float | None:
    subsets = ds.get("subsets")
    if isinstance(subsets, list) and subsets:
        train_subs = [sub for sub in subsets if isinstance(sub, dict) and not sub.get("is_reg")]
        reg_subs = [sub for sub in subsets if isinstance(sub, dict) and sub.get("is_reg")]
        if (train_subs or reg_subs) and all((_opt_int(sub.get("img_count")) or 0) > 0 for sub in (*train_subs, *reg_subs)):
            unique_total = sum(_opt_int(sub.get("img_count")) or 0 for sub in train_subs)
            if reg_subs:
                num_train_images = _opt_int(ds.get("num_train_images"))
                if num_train_images is None or num_train_images <= 0:
                    num_train_images = sum(
                        (_opt_int(sub.get("img_count")) or 0) * max(1, _opt_int(sub.get("num_repeats")) or 1)
                        for sub in train_subs
                    )
                reg_expanded_total = sum(
                    (_opt_int(sub.get("img_count")) or 0) * max(1, _opt_int(sub.get("num_repeats")) or 1)
                    for sub in reg_subs
                )
                if num_train_images > 0 and reg_expanded_total > num_train_images:
                    remaining = num_train_images
                    for sub in reg_subs:
                        if remaining <= 0:
                            break
                        cnt = _opt_int(sub.get("img_count")) or 0
                        rep = max(1, _opt_int(sub.get("num_repeats")) or 1)
                        used = min(cnt, math.ceil(remaining / rep))
                        unique_total += used
                        remaining -= used * rep
                else:
                    unique_total += sum(_opt_int(sub.get("img_count")) or 0 for sub in reg_subs)
            buckets = binfo.get("buckets") if isinstance(binfo, dict) else None
            if ds.get("is_dreambooth") is False and isinstance(buckets, (dict, list)):
                items = buckets.values() if isinstance(buckets, dict) else buckets
                bucket_total = sum(
                    max(0, _opt_int(item.get("count")) or 0)
                    for item in items
                    if isinstance(item, dict)
                )
                if bucket_total == 0:
                    return 0.0
                reps = {max(1, _opt_int(sub.get("num_repeats")) or 1) for sub in (*train_subs, *reg_subs)}
                if len(reps) == 1:
                    return bucket_total / next(iter(reps))
                expected_expanded = sum(
                    (_opt_int(sub.get("img_count")) or 0) * max(1, _opt_int(sub.get("num_repeats")) or 1)
                    for sub in (*train_subs, *reg_subs)
                )
                if expected_expanded > 0 and bucket_total < expected_expanded:
                    return None
            if unique_total > 0:
                return float(unique_total)
    return float(_opt_int(ds.get("num_train_images")) or 1)


def _extract_bucket_ar_error(manifest: dict[str, Any]) -> float | None:
    metadata = manifest.get("metadata") if isinstance(manifest, dict) and isinstance(manifest.get("metadata"), dict) else {}
    ss_datasets = metadata.get("ss_datasets")
    if isinstance(ss_datasets, list):
        entries: list[tuple[float, float | None]] = []
        for ds in ss_datasets:
            if not isinstance(ds, dict):
                continue
            binfo = _decode_json_dict(ds.get("bucket_info"))
            ar = _opt_float(binfo.get("mean_img_ar_error"))
            if ar is None or ar < 0:
                continue
            w = _unique_dataset_image_weight(ds, binfo)
            if w is not None and w <= 0:
                continue
            entries.append((ar, w))
        if not entries:
            return None
        if len(entries) == 1:
            return entries[0][0]
        if any(w is None for _, w in entries):
            return None
        weighted = sum(ar * w for ar, w in entries if w is not None)
        total_w = sum(w for _, w in entries if w is not None)
        return (weighted / total_w) if total_w > 0 else None
    binfo = _decode_json_dict(metadata.get("ss_bucket_info"))
    ar = _opt_float(binfo.get("mean_img_ar_error"))
    return ar if ar is not None and ar >= 0 else None


def _resolve_subset_label(
    row: dict[str, Any], subset_lookup: dict[tuple[int, int], dict[str, Any]], *, fallback_to_key: bool = False,
) -> str:
    info = subset_lookup.get((row.get("dataset"), row.get("subset")))
    if info and info.get("label"):
        return str(info["label"])
    if fallback_to_key:
        return _subset_key(row)
    _, directory, _ = _split_image_key(row.get("image", ""))
    return directory.rstrip("/").rsplit("/", 1)[-1] if directory else _subset_key(row)


def _timestep_scale(profile: str) -> str:
    if profile == "anima-lora":
        return "unit"
    if profile in ("sdxl-lora", "moss-image-lora", "flux-lora", "krea2-lora"):
        return "thousand"
    return "unknown"


_SCRIPT_PROFILE_MAP = {
    "anima_train_network.py": "anima-lora",
    "anima_train.py": "anima-lora",
    "sdxl_train_network.py": "sdxl-lora",
    "sdxl_train.py": "sdxl-lora",
    "moss_image_train_network.py": "moss-image-lora",
    "moss_image_train.py": "moss-image-lora",
    "flux_train_network.py": "flux-lora",
    "flux_train.py": "flux-lora",
}
_ARCH_PROFILE_MAP = {
    "krea2": "krea2-lora",
}


def _detect_profile(record: dict[str, Any]) -> str:
    extra = record.get("extra") if isinstance(record.get("extra"), dict) else {}
    profile = str(extra.get("profile_id") or "").strip()
    if not profile and record.get("run_path"):
        run_path = Path(record["run_path"])
        cfg = read_run_config(run_path)
        profile = str(cfg.get("model_train_type") or "").strip()
        if not profile:
            # Older run records or imported runs may identify the trainer via extra or manifest.json.
            from backend.training.config.config_import import infer_training_profile

            manifest = read_object(run_path / "log" / ".run-control" / MANIFEST_FILE)
            arch_hint = str(manifest.get("arch") or "").strip() if isinstance(manifest, dict) else ""
            if arch_hint in _ARCH_PROFILE_MAP:
                return _ARCH_PROFILE_MAP[arch_hint]
            trainer_hint = str(extra.get("trainer_file") or "").strip()
            if not trainer_hint and isinstance(manifest, dict):
                trainer_hint = str(manifest.get("script") or "").strip()
            try:
                profile = infer_training_profile(cfg, {"extra": {**extra, "trainer_file": trainer_hint}}) or ""
            except ValueError:
                profile = ""
            if not profile and trainer_hint:
                script_name = PurePosixPath(trainer_hint.replace("\\", "/")).name
                profile = _SCRIPT_PROFILE_MAP.get(script_name, "")
    return profile


def _subset_key(row: dict[str, Any]) -> str:
    if row["dataset"] is None or row["subset"] is None:
        return "(unknown)"
    return f"{row['dataset']}-{row['subset']}"


def _build_canonical_dir_roots(reg_dirs: set[str], train_dirs: set[str] | None) -> list[tuple[str, bool]]:
    candidates: list[tuple[str, bool]] = []
    for root in reg_dirs:
        canon = _canonical_path(root)
        if canon:
            candidates.append((canon, True))
    for root in (train_dirs or ()):
        canon = _canonical_path(root)
        if canon:
            candidates.append((canon, False))
    candidates.sort(key=lambda item: len(item[0]), reverse=True)
    return candidates


def _match_canonical_roots(path_canon: str, roots: list[tuple[str, bool]]) -> bool | None:
    if not path_canon or not roots:
        return None
    for root_canon, root_is_reg in roots:
        try:
            if os.path.commonpath((path_canon, root_canon)) == root_canon:
                return root_is_reg
        except ValueError:
            continue
    return None


def _row_is_reg(
    row: dict[str, Any],
    subset_lookup: dict[tuple[int, int], dict[str, Any]],
    reg_dirs: set[str],
    dir_lookup: dict[str, Any] | None = None,
    subset_label: str = "",
    train_dirs: set[str] | None = None,
    *,
    canonical_roots: list[tuple[str, bool]] | None = None,
    dir_match_cache: dict[tuple[str, bool], bool | None] | None = None,
) -> bool | None:
    d, s = row["dataset"], row["subset"]
    if d is not None and s is not None and (d, s) in subset_lookup:
        is_reg = subset_lookup[(d, s)].get("is_reg")
        if is_reg is not None:
            return bool(is_reg)
    image = row.get("image") or ""
    if image and (reg_dirs or train_dirs):
        is_abs_outside = bool(reg_dirs and Path(image).is_absolute())
        parent_key = os.path.dirname(image)
        if dir_match_cache is not None and parent_key:
            cache_key = (parent_key, is_abs_outside)
            if cache_key in dir_match_cache:
                matched = dir_match_cache[cache_key]
            else:
                roots = canonical_roots if canonical_roots is not None else _build_canonical_dir_roots(reg_dirs, train_dirs)
                matched = _match_canonical_roots(_canonical_path(parent_key), roots)
                if matched is None and is_abs_outside:
                    matched = False
                dir_match_cache[cache_key] = matched
            if matched is not None:
                return matched
        else:
            roots = canonical_roots if canonical_roots is not None else _build_canonical_dir_roots(reg_dirs, train_dirs)
            matched = _match_canonical_roots(_canonical_path(image), roots)
            if matched is not None:
                return matched
            if is_abs_outside:
                # A concrete, absolute image outside the recorded regularization roots
                # is a training image; metadata keys alone cannot establish a path.
                return False
    lw = row.get("loss_weight")
    if lw is not None and abs(lw - 1.0) > 1e-5:
        return True
    if dir_lookup and subset_label:
        train_map, reg_map = _split_dir_lookup(dir_lookup)
        in_train = subset_label in train_map
        in_reg = subset_label in reg_map
        if in_reg != in_train:
            return in_reg
    return None


def _file_revision(path: Path):
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


def _metadata_revision(state, record, *, manifest_cwd: str | None = None):
    run_path = Path(record["run_path"])
    ds_path = _dataset_config_path(record, manifest_cwd=manifest_cwd)
    return (
        state.local_generation,
        _file_revision(state.path.with_name(MANIFEST_FILE)),
        _file_revision(run_path / "config.toml"),
        (str(ds_path), _file_revision(ds_path)) if ds_path is not None else None,
    )


def _opt_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return _finite_float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return _finite_float(float(text))
        except ValueError:
            return None
    return None


def _opt_timestep_bound(value: Any) -> int | None:
    num = _opt_float(value)
    if num is None or not num.is_integer():
        return None
    ival = int(num)
    return ival if 0 <= ival <= 1000 else None


def _opt_resolution_str(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        num = _finite_float(value)
        return str(int(num)) if num is not None and num > 0 else None
    if isinstance(value, (list, tuple)) and 1 <= len(value) <= 2:
        nums = [_opt_float(item) for item in value]
        if all(n is not None and n > 0 for n in nums):
            return ",".join(str(int(n)) if n.is_integer() else str(n) for n in nums)
    return None


def _extract_sampling_config(
    manifest: dict[str, Any], record: dict[str, Any] | None, *, allow_config: bool = True, profile: str = "",
) -> dict[str, Any]:
    args = manifest.get("args") if isinstance(manifest, dict) and isinstance(manifest.get("args"), dict) else None
    source = args if args else (_run_config(record) if allow_config else {})
    if not isinstance(source, dict) or not source:
        return {}
    cfg: dict[str, Any] = {}
    ts_sampling = source.get("timestep_sampling")
    if isinstance(ts_sampling, str) and ts_sampling.strip():
        cfg["timestep_sampling"] = ts_sampling.strip()
    elif profile == "sdxl-lora":
        cfg["timestep_sampling"] = "uniform"
    shift = _opt_float(source.get("discrete_flow_shift"))
    if shift is not None:
        cfg["discrete_flow_shift"] = shift
    sigmoid_scale = _opt_float(source.get("sigmoid_scale"))
    if sigmoid_scale is not None:
        cfg["sigmoid_scale"] = sigmoid_scale
    weighting = source.get("weighting_scheme")
    if isinstance(weighting, str) and weighting.strip():
        cfg["weighting_scheme"] = weighting.strip()
    if profile not in ("anima-lora", "moss-image-lora"):
        min_t = _opt_timestep_bound(source.get("min_timestep"))
        max_t = _opt_timestep_bound(source.get("max_timestep"))
        if min_t is not None and max_t is not None and min_t >= max_t:
            min_t = max_t = None
        if min_t is not None:
            cfg["min_timestep"] = min_t
        if max_t is not None:
            cfg["max_timestep"] = max_t
        if source.get("preserve_distribution_shape") is True:
            cfg["preserve_distribution_shape"] = True
    for key in ("logit_mean", "logit_std", "mode_scale", "timestep_cutoff", "timestep_uniform_ratio"):
        fval = _opt_float(source.get(key))
        if fval is not None:
            cfg[key] = fval
    res_str = _opt_resolution_str(source.get("resolution"))
    if res_str is not None:
        cfg["resolution"] = res_str
    return cfg


def _deweight_scheme_for(profile: str, sampling_config: dict[str, Any]) -> str | None:
    if profile not in ("anima-lora", "moss-image-lora", "krea2-lora"):
        return None
    scheme = str(sampling_config.get("weighting_scheme") or "").strip().lower()
    return scheme if scheme in ("sigma_sqrt", "cosmap") else None


def _expected_images_count(state: _LossFileState, effective_reg_mode: str) -> int | None:
    """Compute deduplicated expected image count filtered by effective_reg_mode."""
    def _keep(is_reg_val: Any) -> bool:
        if effective_reg_mode == "exclude":
            return is_reg_val is not True
        if effective_reg_mode == "only":
            return is_reg_val is True
        return True

    if state.subset_lookup:
        dedup: dict[tuple[bool, str], Any] = {}
        for (d_idx, s_idx), info in state.subset_lookup.items():
            if not _keep(info.get("is_reg")):
                continue
            ident = info.get("source_path") or _case_key(
                _normalize_image_key(str(info.get("metadata_file") or info.get("label") or f"{d_idx}-{s_idx}"))
            )
            key = (bool(info.get("is_reg")), ident)
            if key not in dedup:
                dedup[key] = info.get("img_count")
        if not dedup:
            return None
        img_counts = list(dedup.values())
        return sum(img_counts) if all(isinstance(c, int) and c > 0 for c in img_counts) else None
    if state.dir_lookup:
        train_map, reg_map = _split_dir_lookup(state.dir_lookup)
        dedup_dirs: dict[tuple[bool, str], Any] = {}
        for is_reg_dir, mapping in ((False, train_map), (True, reg_map)):
            for dir_name, info in mapping.items():
                if not _keep(is_reg_dir):
                    continue
                key = (is_reg_dir, _case_key(_normalize_image_key(dir_name)))
                if key not in dedup_dirs:
                    dedup_dirs[key] = info.get("img_count")
        if not dedup_dirs:
            return None
        img_counts = list(dedup_dirs.values())
        return sum(img_counts) if all(isinstance(c, int) and c > 0 for c in img_counts) else None
    return None


def _caption_extension(value: Any) -> str | None:
    if not isinstance(value, str) or any(c in value for c in "/\\"):
        return None
    return "." + value if value and not value.startswith(".") else value


def _caption_config_for_row(
    row: dict[str, Any], image_path: Path | None, config: dict[str, Any],
    dataset: dict[str, Any] | None, subset_lookup: dict[tuple[int, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Follow sd-scripts' subset, dataset, general, argument precedence."""
    info = subset_lookup.get((row.get("dataset"), row.get("subset"))) or {}
    if dataset is None:
        metadata_file = config.get("in_json") or info.get("metadata_file")
        if metadata_file:
            # Manifest metadata_file is only a basename, not a usable full path.
            return [{"source": "metadata", "metadata_file": config.get("in_json"), "options": config}]
        class_tokens = info.get("class_tokens")
        if class_tokens is None and image_path is not None:
            for key in ("train_data_dir", "reg_data_dir"):
                root = config.get(key)
                if root and _canonical_path(image_path.parent.parent) == _canonical_path(root):
                    parts = image_path.parent.name.split("_")
                    if parts and parts[0].isdigit():
                        class_tokens = "_".join(parts[1:])
                    break
        return [{"source": "sidecar", "extension": _caption_extension(config.get("caption_extension", ".caption")),
                 "class_tokens": class_tokens}]

    datasets = dataset.get("datasets")
    if not isinstance(datasets, list):
        return []
    d_idx, s_idx = row.get("dataset"), row.get("subset")
    selected = [(d_idx, datasets[d_idx])] if isinstance(d_idx, int) and 0 <= d_idx < len(datasets) else list(enumerate(datasets))
    general = dataset.get("general") if isinstance(dataset.get("general"), dict) else {}
    matches: list[dict[str, Any]] = []
    for ds_index, ds in selected:
        if not isinstance(ds, dict) or not isinstance(ds.get("subsets"), list):
            continue
        subsets = ds["subsets"]
        matching: list[tuple[int, dict[str, Any]]] = []
        for index, sub in enumerate(subsets):
            if not isinstance(sub, dict):
                continue
            metadata_file = sub.get("metadata_file")
            metadata_name = info.get("metadata_file")
            image_dir = sub.get("image_dir") or ds.get("image_dir") or general.get("image_dir")
            metadata_match = bool(metadata_file and metadata_name and
                                  _path_name_matches(metadata_file, metadata_name))
            if metadata_file and not info and image_path is None and ds_index == d_idx and index == s_idx:
                metadata_match = True
            image_match = bool(image_dir and image_path and
                               _canonical_path(image_dir) == _canonical_path(image_path.parent))
            if not (metadata_match or image_match):
                continue
            matching.append((index, sub))

        # Runtime subset indices can shift when sd-scripts skips an empty or
        # duplicate config subset. The manifest records the surviving order;
        # align it with the original config before interpreting the index.
        aligned = None
        if isinstance(s_idx, int) and s_idx >= 0 and (ds_index, s_idx) in subset_lookup:
            aligned = _align_subset_cursor(subset_lookup, ds_index, subsets, ds, general).get(s_idx)
        elif isinstance(s_idx, int) and 0 <= s_idx < len(subsets):
            aligned = s_idx
        if aligned is not None and any(index == aligned for index, _ in matching):
            matching = [(index, sub) for index, sub in matching if index == aligned]

        for _, sub in matching:
            metadata_file = sub.get("metadata_file")
            options = {**config, **general, **ds, **sub}
            if metadata_file:
                matches.append({"source": "metadata", "metadata_file": metadata_file, "options": options})
            else:
                matches.append({"source": "sidecar", "extension": _caption_extension(options.get("caption_extension", ".caption")),
                                "class_tokens": options.get("class_tokens")})
    return matches


def _normalize_metadata_key(raw_key: str) -> str:
    norm = _normalize_image_key(raw_key)
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


@lru_cache(maxsize=2)
def _read_metadata_revision(path: str, device: int, inode: int, modified_ns: int, size: int) -> dict[str, dict[str, Any]]:
    del device, inode, modified_ns, size  # The full file revision remains part of the cache key.
    def caption_fields(value: dict[str, Any]) -> dict[str, Any]:
        return {"caption": value.get("caption"), "tags": value.get("tags")}

    exact: dict[str, dict[str, Any]] = {}
    normalized: dict[str, dict[str, Any]] = {}
    folded: dict[str, dict[str, Any]] = {}

    def add_entry(raw_key: str, entry: dict[str, Any]) -> None:
        fields = caption_fields(entry)
        exact[raw_key] = fields
        norm = _normalize_metadata_key(raw_key)
        if norm:
            normalized[norm] = fields
            folded[_case_key(norm)] = fields

    with Path(path).open("r", encoding="utf-8") as stream:
        if path.lower().endswith(".jsonl"):
            for line in stream:
                row = json.loads(line)
                if isinstance(row, dict) and isinstance(row.get("image_path"), str):
                    add_entry(row["image_path"], row)
        else:
            value = json.load(stream)
            if isinstance(value, dict):
                for key, entry in value.items():
                    if isinstance(key, str) and isinstance(entry, dict):
                        add_entry(key, entry)
    return {"exact": exact, "normalized": normalized, "folded": folded}


def _metadata_caption_preview(
    path: str | None,
    image_key: str,
    options: dict[str, Any],
    *,
    manifest_cwd: str | None = None,
) -> dict[str, Any]:
    result = {"exists": False, "filename": "", "path": "", "text": "", "error": "",
              "editor_safe": False, "source": "metadata", "text_available": False}
    if not path:
        return result
    metadata_path = _resolve_relative_path(path, manifest_cwd=manifest_cwd).resolve()
    result.update(filename=metadata_path.name, path=str(metadata_path))
    try:
        stat = metadata_path.stat()
        if stat.st_size > _MAX_METADATA_PREVIEW_BYTES:
            return result
        data = _read_metadata_revision(str(metadata_path), stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
        result["text_available"] = True
        norm_key = _normalize_metadata_key(image_key)
        entry = (
            data["exact"].get(image_key)
            or (data["normalized"].get(norm_key) if norm_key else None)
            or (data["folded"].get(_case_key(norm_key)) if norm_key else None)
        )
        if not isinstance(entry, dict):
            return result
        caption, tags = entry.get("caption") or "", entry.get("tags") or ""
        separator = str(options.get("caption_separator") or ",")
        multiline_separator = str(options.get("multiline_caption_separator") or "---===---")
        if isinstance(caption, list):
            caption = f"\n{multiline_separator}\n".join(str(value) for value in caption)
        if not isinstance(caption, str) or not isinstance(tags, str):
            raise ValueError("Invalid caption in metadata")
        if tags and options.get("enable_multiline_caption"):
            parts = re.split(r"(?m)^\s*" + re.escape(multiline_separator) + r"(?:\s*#.*)?\s*$", caption)
            caption = f"\n{multiline_separator}\n".join(
                f"{part.strip()}{separator}{tags}" if part.strip() else tags for part in parts
            )
        elif tags and options.get("enable_wildcard"):
            tags = tags.replace("\n", separator)
            lines = [line for line in caption.split("\n") if line.strip()]
            caption = "\n".join(f"{line}{separator}{tags}" for line in lines) if lines else tags
        elif tags:
            caption = f"{caption}{separator}{tags}" if caption else tags
        result.update(exists=True, text=caption)
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        result["error"] = str(exc)
    return result


def _sidecar_candidates(image_path: Path, extension: str) -> list[Path]:
    stem = os.path.splitext(str(image_path))[0]
    parts = stem.split("_")
    face_stem = "_".join(parts[:-4]) if len(parts) >= 5 else stem
    return [Path(stem + extension), Path(face_stem + extension)]


def _read_caption_preview(
    image_path: Path | None, *, record: dict[str, Any] | None = None,
    rows: list[dict[str, Any]] | None = None,
    subset_lookup: dict[tuple[int, int], dict[str, Any]] | None = None,
    allow_config: bool = True,
    manifest_cwd: str | None = None,
) -> dict[str, Any]:
    empty = {"exists": False, "filename": "", "path": "", "text": "", "error": "",
             "editor_safe": False, "source": "unknown"}
    if not allow_config:
        return empty
    config = _run_config(record)
    dataset = _dataset_config(record, config, manifest_cwd=manifest_cwd)
    if dataset is None and record and record.get("run_path") and (
        config.get("dataset_config") or (Path(record["run_path"]) / "dataset.toml").exists()
    ):
        return empty
    image_rows = rows or [{"image": str(image_path or ""), "dataset": None, "subset": None}]
    image_rows = list({(row.get("dataset"), row.get("subset"), row.get("image")): row for row in image_rows}.values())
    choices = []
    for row in image_rows:
        choices.extend(_caption_config_for_row(row, image_path, config, dataset, subset_lookup or {}))
    if not choices:
        return empty
    def source_key(item: dict[str, Any]) -> tuple[Any, ...]:
        if item["source"] == "metadata":
            options = item["options"]
            path = item.get("metadata_file")
            return ("metadata", _canonical_path(_resolve_relative_path(path, manifest_cwd=manifest_cwd)) if path else "",
                    options.get("caption_separator") or ",", bool(options.get("enable_wildcard")),
                    bool(options.get("enable_multiline_caption")),
                    options.get("multiline_caption_separator") or "---===---")
        extension = item.get("extension")
        class_tokens = item.get("class_tokens")
        if image_path is not None and isinstance(extension, str):
            for candidate in _sidecar_candidates(image_path, extension):
                if candidate.is_file():
                    return ("sidecar", _canonical_path(candidate))
            if class_tokens:
                return ("class_tokens", str(class_tokens))
        return ("sidecar", extension, class_tokens)

    keys = {source_key(item) for item in choices}
    if len(keys) != 1:
        return {**empty, "source": "ambiguous"}
    choice = choices[0]
    if choice["source"] == "metadata":
        return _metadata_caption_preview(
            choice.get("metadata_file"),
            str(image_rows[0].get("image") or ""),
            choice["options"],
            manifest_cwd=manifest_cwd,
        )
    if image_path is None:
        return empty
    extension = choice.get("extension")
    if not isinstance(extension, str):
        return empty
    candidates = _sidecar_candidates(image_path, extension)
    cap_path = next((candidate for candidate in candidates if candidate.is_file()), candidates[0])
    result = {**empty, "filename": cap_path.name, "path": str(cap_path), "source": "sidecar"}
    try:
        from backend.tageditor.core import caption_candidates, read_caption_snapshot

        editor_candidates = caption_candidates(image_path)
        editor_path = editor_candidates[0] if editor_candidates else image_path.with_suffix(".txt")
        result["editor_safe"] = len(editor_candidates) <= 1 and editor_path == cap_path
        if not cap_path.is_file():
            if choice.get("class_tokens"):
                result.update(exists=True, filename="", path="", text=str(choice["class_tokens"]),
                              source="class_tokens", editor_safe=False)
            return result
        text, _, _ = read_caption_snapshot(cap_path)
        result.update(exists=True, text=text)
    except (OSError, UnicodeDecodeError) as exc:
        result["error"] = str(exc)
    return result


def _read_image_dimensions(image_path: Path) -> tuple[int | None, int | None, int | None]:
    try:
        size = image_path.stat().st_size
    except OSError:
        return None, None, None
    try:
        from backend.image_preview import open_preview_source

        with open_preview_source(image_path) as img:
            return img.width, img.height, size
    except Exception:
        return None, None, size
