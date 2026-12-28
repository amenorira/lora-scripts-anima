"""Per-image dataset diagnostic detail, epoch trajectory, and preview resolution."""
from __future__ import annotations

import stat as stat_module
import urllib.parse
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .index import PROFILE_BINS, ZONES, deweight_losses, epoch_metrics
from .metadata import (
    HIGH_RESIDUAL_THRESHOLD,
    LOSS_FILE,
    LOW_RESIDUAL_THRESHOLD,
    _IMAGE_ID_RE,
    _MAX_DETAIL_SAMPLES,
    _detect_profile,
    _lookup_dir_info,
    _read_caption_preview,
    _read_image_dimensions,
    _timestep_scale,
)

if TYPE_CHECKING:
    import numpy as np


def _core_module():
    from backend.monitor import dataset_diagnostics

    return dataset_diagnostics


def _truncate_detail_samples(items: list, is_non_finite, sort_key) -> list:
    if len(items) <= _MAX_DETAIL_SAMPLES:
        return items
    nf_items = [item for item in items if is_non_finite(item)]
    if len(nf_items) >= _MAX_DETAIL_SAMPLES:
        return nf_items[-_MAX_DETAIL_SAMPLES:]
    fin_items = [item for item in items if not is_non_finite(item)]
    trimmed = nf_items + fin_items[-(_MAX_DETAIL_SAMPLES - len(nf_items)):]
    trimmed.sort(key=sort_key)
    return trimmed


def read_dataset_diagnostic_image(
    record: dict[str, Any] | None,
    *,
    image_id: str,
    min_count: int = 3,
    num_bins: int = 10,
    run_id: str = "",
    refresh_local: bool = False,
    reg_mode: str = "all",
    include_local: bool = True,
    include_profile: bool = True,
    detail_mode: str = "full",
) -> dict[str, Any] | None:
    _core = _core_module()
    if not record or not _IMAGE_ID_RE.fullmatch(image_id or ""):
        return None
    profile = _detect_profile(record)
    if profile == "krea2-lora":
        return None
    loss_path = Path(record["run_path"]) / "log" / ".run-control" / LOSS_FILE
    if not loss_path.is_file():
        return None
    req_reg_mode = reg_mode if reg_mode in ("all", "exclude", "only") else "all"
    hover_only = detail_mode == "hover"
    state = _core._get_loss_state(loss_path)
    try:
        with state.lock:
            state.sync()
            selected, runs = state.select(run_id)
            entry = state.image_registry.get(image_id)
            if not entry:
                return None
            ctx = _core._prepare_analysis_context(
                state, runs, selected, profile, num_bins, min_count, record, req_reg_mode,
                refresh_local=refresh_local, need_mask=True,
            )
            scale = _timestep_scale(profile)
            bins, min_samples = ctx["bins"], ctx["min_samples"]
            config_trusted, sampling_config = ctx["config_trusted"], ctx["sampling_config"]
            deweight_scheme, manifest_cwd, labels = ctx["deweight_scheme"], ctx["manifest_cwd"], ctx["labels"]
            subset_lookup = state.subset_lookup
            effective_reg_mode, allowed_structures, _, _, _ = ctx["reg_scope"]
            revision, data_revision = ctx["revision"], ctx["data_revision"]
            matching = list(state.image_samples(runs, entry))
            if allowed_structures is not None:
                matching = [row for row in matching if allowed_structures[row["structure"]]]
            if not matching:
                return None
            index = state.indexed(
                selected, runs, bins, scale,
                deweight_scheme=deweight_scheme, reg_mode=effective_reg_mode,
                allowed_structures=allowed_structures, reg_mask_version=state.reg_mask_version,
            )
            means, distinct, eligible = index.baseline()
            by_timestep = None
            profile_bins = None
            cached_image = None
            if not hover_only:
                summary_key = (selected, profile, bins, min_samples, effective_reg_mode, deweight_scheme)
                cached_entry = state.summary_lru.get(summary_key)
                cached_summary = (
                    cached_entry[1] if (cached_entry is not None and cached_entry[0] == data_revision)
                    else (state.cached_summary if state.cached_revision == data_revision else None)
                )
                if cached_summary is not None:
                    sampling_config = cached_summary["sampling_config"]
                    by_timestep = cached_summary["by_timestep"] if include_profile else None
                    profile_bins = cached_summary["timestep_profile"]["bins"] if include_profile else None
                    cached_image = next((img for img in cached_summary["by_image"] if img["image_id"] == image_id), None)
                else:
                    by_timestep = _core._timestep_table(index, means, distinct, eligible) if include_profile else None
                    profile_bins = index.profile_bins(state.epoch_numbers) if include_profile else None
            import numpy as np

            finite_rows = [row for row in matching if row["loss"] is not None]
            non_finite = [row for row in matching if row["loss"] is None]
            finite_ts = np.asarray([row["timestep"] for row in finite_rows], dtype=np.float64)
            finite_losses = np.asarray([row["loss"] for row in finite_rows], dtype=np.float64)
            if index.deweight_scheme and len(finite_losses):
                finite_losses = deweight_losses(finite_losses, finite_ts, scale, index.deweight_scheme)
            row_bins = index.bins(finite_ts)
            residuals = [
                float(val / means[bin_id] - 1) if eligible[bin_id] else None
                for val, bin_id in zip(finite_losses.tolist(), row_bins)
            ]
            epoch_ids = sorted({row["epoch_id"] for row in finite_rows if row["epoch"] is not None},
                               key=lambda epoch_id: state.epoch_numbers[epoch_id])
            epoch_numbers = np.array([state.epoch_numbers[epoch_id] for epoch_id in epoch_ids], dtype=np.int64)
            epoch_totals = [column[epoch_ids] for column in index.epoch_totals(state.epoch_numbers)]
            cum_by_ep = index.cumulative_image_trajectory_residuals(
                entry["index"], state.epoch_images, state.epoch_numbers, image_epoch_ids=epoch_ids,
            )
            if not hover_only:
                slope_eps = epoch_numbers[(epoch_totals[4] > 0) & (epoch_numbers >= 0)]
                img_ep_from = int(slope_eps[0]) if len(slope_eps) else None
                img_ep_to = int(slope_eps[-1]) if len(slope_eps) else None
                converging_slope = _core._converging_slope_threshold(img_ep_from, img_ep_to)
                nf_by_epoch = Counter(int(row["epoch"]) for row in non_finite if row["epoch"] is not None)
                finite_epochs_map = {
                    int(epoch): {"epoch": int(epoch), **_core._stats_at(epoch_totals[:4], i), "non_finite_count": int(nf_by_epoch.get(int(epoch), 0))}
                    for i, epoch in enumerate(epoch_numbers)
                }
                all_epoch_nums = sorted(set(finite_epochs_map) | set(nf_by_epoch))
                epochs = [
                    finite_epochs_map[ep] if ep in finite_epochs_map else {
                        "epoch": int(ep), "count": 0, "comparable_count": 0,
                        "mean_loss": None, "mean_residual": None, "non_finite_count": int(nf_by_epoch[ep]),
                    }
                    for ep in all_epoch_nums
                ]
                if cached_image is not None:
                    image_summary = dict(cached_image)
                else:
                    total, _, count, residual, slope_count, slope_residual = epoch_totals
                    epoch_stats = [column[0] for column in epoch_metrics(
                        1, np.zeros(len(epoch_ids), dtype=np.int64), epoch_numbers,
                        total, count, residual, slope_count, slope_residual,
                    )]
                    image = entry["index"]
                    stats = _core._stats_values(*index.single("image", image, means, eligible))
                    zones = {
                        zone: _core._stats_values(*index.single("zone", image * len(ZONES) + z, means, eligible))
                        for z, zone in enumerate(ZONES)
                    }
                    image_summary = _core._image_stats(
                        state, index, entry, labels, stats, epoch_stats, zones, min_samples,
                        converging_slope=converging_slope,
                    )
                subset_meta: dict[str, Any] = {}
                sub_key = image_summary.get("subset") or ""
                sub_info = None
                if isinstance(sub_key, str) and sub_key.count("-") == 1:
                    ds_idx, sub_idx = sub_key.split("-", 1)
                    if ds_idx.isdigit() and sub_idx.isdigit():
                        sub_info = subset_lookup.get((int(ds_idx), int(sub_idx)))
                if not sub_info and getattr(state, "dir_lookup", None):
                    sub_info = _lookup_dir_info(state.dir_lookup, image_summary.get("subset_label") or "", image_summary.get("is_reg"))
                if sub_info:
                    if sub_info.get("num_repeats"):
                        subset_meta["num_repeats"] = sub_info["num_repeats"]
                    if sub_info.get("timestep_offset") is not None:
                        subset_meta["timestep_offset"] = sub_info["timestep_offset"]
                    if sub_info.get("aug_flags"):
                        subset_meta["aug_flags"] = list(sub_info["aug_flags"])
                lw_values = [float(row["loss_weight"]) for row in matching if row.get("loss_weight") is not None]
                if lw_values:
                    avg_lw = sum(lw_values) / len(lw_values)
                    if abs(avg_lw - 1.0) > 1e-4:
                        subset_meta["loss_weight"] = round(avg_lw, 4)
            state_path_str = str(state.path)
            image_key = entry["key"]
            cache_epoch = (state.state_token, state.local_generation)
            run_ref = record.get("run_dir", "")
            loss_deweighted = bool(index.deweight_scheme)
    finally:
        _core._trim_loss_cache()

    trajectory = _build_image_trajectory(
        non_finite, epoch_numbers, epoch_totals, min_samples, cum_by_ep,
    )
    diag_losses = finite_losses.tolist()
    if hover_only:
        hover_rows = [
            (
                row["step"] if row["step"] is not None else -1,
                row["epoch"] or 0,
                False,
                _core._round_opt(row["timestep"]),
                _core._round_opt(diag_loss),
                _core._round_opt(residual),
            )
            for row, residual, diag_loss in zip(finite_rows, residuals, diag_losses)
        ]
        hover_rows.extend(
            (
                row["step"] if row["step"] is not None else -1,
                row["epoch"] or 0,
                True,
                _core._round_opt(row["timestep"]),
                None,
                None,
            )
            for row in non_finite
        )
        hover_rows.sort(key=lambda item: (item[0], item[1]))
        hover_rows = _truncate_detail_samples(hover_rows, lambda item: item[2], lambda item: (item[0], item[1]))
        return {
            "revision": revision,
            "run_id": selected,
            "reg_mode": effective_reg_mode,
            "compact_hover": True,
            "trajectory": trajectory,
            "samples": [
                [item[3], item[4], item[5], 1] if item[2] else [item[3], item[4], item[5]]
                for item in hover_rows
            ],
        }
    samples = [_detail_sample(row, residual, diag_loss) for row, residual, diag_loss in zip(finite_rows, residuals, diag_losses)]
    samples.extend(_detail_sample(row, None) for row in non_finite)
    samples.sort(key=lambda item: (item["step"] if item["step"] is not None else -1, item["epoch"] or 0))
    samples_total = len(samples)
    first_non_finite = next((item for item in samples if item["non_finite"]), None)
    visible_samples = _truncate_detail_samples(
        samples,
        lambda item: item["non_finite"],
        lambda item: (item["step"] if item["step"] is not None else -1, item["epoch"] or 0),
    )

    payload: dict[str, Any] = {
        "revision": revision, "run_id": selected, "reg_mode": effective_reg_mode,
        "loss_deweighted": loss_deweighted,
        "timestep_scale": scale, "sampling_config": sampling_config,
        "thresholds": {
            "high_residual": HIGH_RESIDUAL_THRESHOLD, "low_residual": LOW_RESIDUAL_THRESHOLD,
            "converging_slope": converging_slope, "min_count": min_samples, "num_bins": bins,
        },
        "subset_meta": subset_meta,
        "image": image_summary, "epoch_series": epochs, "trajectory": trajectory,
        "first_non_finite": first_non_finite,
        "samples": visible_samples, "samples_total": samples_total,
        "samples_truncated": samples_total > _MAX_DETAIL_SAMPLES,
    }
    if include_profile:
        payload["by_timestep"] = by_timestep
        payload["timestep_profile"] = {"num_bins": PROFILE_BINS, "bins": profile_bins}
    if include_local:
        local_path, version = _core._stat_local_image_cached(state_path_str, image_key, cache_epoch)
        encoded_run_ref = urllib.parse.quote_plus(run_ref) if run_ref else ""
        image_summary.update(
            _core._preview_fields_from_stat(
                image_id,
                encoded_run_ref,
                (str(local_path) if local_path is not None else None, version),
            )
        )
        payload["caption"] = _read_caption_preview(
            local_path,
            record=record,
            rows=matching,
            subset_lookup=subset_lookup,
            allow_config=config_trusted,
            manifest_cwd=manifest_cwd,
        )
        if local_path is not None:
            width, height, size = _read_image_dimensions(local_path)
            payload["file_info"] = {"exists": size is not None, "abs_path": str(local_path), "dir_path": str(local_path.parent),
                                    "size": size, "width": width, "height": height}
        else:
            payload["file_info"] = {"exists": False, "raw_key": image_key}
    return payload


def _build_image_trajectory(
    non_finite: list[dict[str, Any]],
    epoch_numbers: np.ndarray,
    epoch_totals: list[np.ndarray],
    min_samples: int,
    cum_by_ep: dict[int, tuple[int, int, float]],
) -> list[dict[str, Any]]:
    """Reconstruct cumulative per-epoch scatter coordinates without future-epoch look-ahead."""
    _core = _core_module()
    nf_by_epoch: dict[int, int] = Counter(int(row["epoch"]) for row in non_finite if row.get("epoch") is not None)
    _, _, peer_compared_arr, peer_residual_arr, slope_compared_arr, slope_residual_arr = epoch_totals
    peer_by_epoch = {
        int(ep): (int(peer_compared_arr[i]), float(peer_residual_arr[i]))
        for i, ep in enumerate(epoch_numbers)
        if int(ep) >= 0
    }
    slope_peer_by_epoch = {
        int(ep): (int(slope_compared_arr[i]), float(slope_residual_arr[i]))
        for i, ep in enumerate(epoch_numbers)
        if int(ep) >= 0
    }

    all_epochs = sorted(set(cum_by_ep) | set(nf_by_epoch) | set(peer_by_epoch))
    cum_count = 0
    cum_comp_count = 0
    cum_res_sum = 0.0
    cum_non_finite = 0
    ep0: int | None = None
    ep_last: int | None = None
    n = 0
    mx = 0.0
    my = 0.0
    sxx = 0.0
    sxy = 0.0
    prefix_slope: float | None = None
    trajectory: list[dict[str, Any]] = []
    last_ep = all_epochs[-1] if all_epochs else None

    for ep in all_epochs:
        if ep in cum_by_ep:
            cum_count, cum_comp_count, cum_res_sum = cum_by_ep[ep]
        cum_non_finite += nf_by_epoch.get(ep, 0)
        ep_peer = slope_peer_by_epoch.get(ep) if ep == last_ep else peer_by_epoch.get(ep)
        if ep_peer is not None:
            p_comp, p_res = ep_peer
            if p_comp > 0:
                y = p_res / p_comp
                if ep0 is None:
                    ep0 = ep
                ep_last = ep
                x = float(ep - ep0)
                n += 1
                dx = x - mx
                mx += dx / n
                dy = y - my
                my += dy / n
                x_diff = x - mx
                sxx += dx * x_diff
                sxy += dy * x_diff
                prefix_slope = (sxy / sxx) if (n >= 3 and sxx > 0.0) else None

        if cum_comp_count >= min_samples and prefix_slope is not None:
            cum_mean_res = cum_res_sum / cum_comp_count
            trajectory.append({
                "epoch": int(ep),
                "mean_residual": round(cum_mean_res, 6),
                "slope": round(prefix_slope, 6),
                "count": int(cum_count),
                "non_finite_count": int(cum_non_finite),
                "status": _core._classify_image(
                    count=cum_count,
                    comparable_count=cum_comp_count,
                    non_finite_count=cum_non_finite,
                    mean_residual=cum_mean_res,
                    slope=prefix_slope,
                    min_count=min_samples,
                    converging_slope=_core._converging_slope_threshold(ep0, ep_last),
                ),
            })

    return trajectory


def _detail_sample(row, residual, diag_loss=None):
    fields = ("step", "epoch", "timestep", "width", "height", "batch_size", "loss_weight")
    raw_loss = row["loss"]
    loss = float(diag_loss) if (diag_loss is not None and raw_loss is not None) else raw_loss
    return {
        **{field: row[field] for field in fields},
        "loss": loss,
        "raw_loss": raw_loss,
        "residual": residual,
        "non_finite": raw_loss is None,
    }



def resolve_loss_sample_image(run_dir: str, image_id: str) -> Path | None:
    """Resolve an image_id strictly against keys recorded in that run's loss.jsonl."""
    _core = _core_module()
    from backend.monitor.run_registry import load_run_record

    if not run_dir or not _IMAGE_ID_RE.fullmatch(image_id or ""):
        return None
    record = load_run_record(run_dir)
    if not record:
        return None
    loss_path = Path(record["run_path"]) / "log" / ".run-control" / LOSS_FILE
    try:
        st = loss_path.stat()
        if not stat_module.S_ISREG(st.st_mode):
            return None
    except OSError:
        return None
    identity = (st.st_dev, st.st_ino)
    state = _core._get_loss_state(loss_path)
    try:
        with state.lock:
            entry = state.image_registry.get(image_id)
            needs_sync = (
                entry is None
                or state.stat_key != identity
                or st.st_size < state.offset
                or (st.st_size == state.offset and state.mtime != st.st_mtime_ns)
            )
            if needs_sync:
                state.sync()
                entry = state.image_registry.get(image_id)
            if not entry:
                return None
            state_path_str = str(state.path)
            image_key = entry["key"]
            cache_epoch = (state.state_token, state.local_generation)
    finally:
        _core._trim_loss_cache()
    return _core._stat_local_image_cached(state_path_str, image_key, cache_epoch)[0]
