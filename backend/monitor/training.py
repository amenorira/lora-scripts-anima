"""
训练状态解析 — 日志解析 + TensorBoard Event 读取 + TOML 配置解析
"""
from __future__ import annotations

import ast
import logging
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterable
from weakref import WeakValueDictionary

from backend.constants import OUTPUT_DIR
from backend.log import log
from backend.monitor.run_registry import resolve_run_dir_path
from backend.training.fields.field_registry import get_all_fields, field_applies_to_profile
from backend.utils.file_io import is_fuse_or_network_fs


_REGISTRY_FIELDS = get_all_fields()
_tb_unavailable_logged = False


def _log_tb_unavailable_once(exc: Exception) -> None:
    global _tb_unavailable_logged
    if not _tb_unavailable_logged:
        _tb_unavailable_logged = True
        log.debug("TensorBoard event_accumulator unavailable: %s", exc)

# TensorBoard 的 DirectoryWatcher 会在每次读到当前 event 文件末尾时输出
# "No path found after ..."。这是正常增量读取状态，不应污染训练控制台。
logging.getLogger("tensorboard").setLevel(logging.WARNING)

# ── TensorBoard Event 缓存 ─────────────────────────────────
# 缓存 EventAccumulator 实例，按 log_dir 索引
# 每次请求检查 event file 的时间与大小；新 step 写入后立即 Reload。
# 锁顺序固定为：entry lock -> _tb_cache_lock（_tb_cache_lock 仅做内存字典操作，从不跨 Reload 持有）。
class _AccumulatorLock:
    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.RLock()


_tb_cache: dict[str, tuple[float, tuple[str, int, int], str, Any]] = {}
_tb_cache_lock = threading.Lock()
_tb_entry_locks: WeakValueDictionary[tuple[str, str], _AccumulatorLock] = WeakValueDictionary()
# Foreign sample sources retain only their small epoch tables, so several
# resumed runs do not evict the current run's full step/LR accumulator.
_tb_epoch_cache: dict[str, tuple] = {}

# Live readers retain file cursors and new points, not the complete scalar history.
_tb_live_cache: dict[str, tuple] = {}
# 缓存每个 log_dir 已发现的最新 tfevents 路径与父目录 mtime，避免每秒 rglob 遍历（尤其在 FUSE 网盘上）
_tb_event_path_cache: dict[str, tuple[float, Path, int]] = {}
_TB_EVENT_RESCAN_LOCAL = 10.0
_TB_EVENT_RESCAN_FUSE = 30.0


def _get_tb_entry_lock(cache_kind: str, log_dir_str: str) -> _AccumulatorLock:
    key = (cache_kind, log_dir_str)
    with _tb_cache_lock:
        holder = _tb_entry_locks.get(key)
        if holder is None:
            holder = _AccumulatorLock()
            _tb_entry_locks[key] = holder
        return holder


def _store_tb_cache(
    cache: dict[str, tuple],
    log_dir_str: str,
    stamp: tuple[str, int, int],
    event_dir: str,
    ea: Any,
    *,
    max_entries: int,
) -> None:
    with _tb_cache_lock:
        cache[log_dir_str] = (time.time(), stamp, event_dir, ea)
        if len(cache) > max_entries:
            oldest = min((k for k in cache if k != log_dir_str), key=lambda k: cache[k][0])
            del cache[oldest]

# 监控面板采集的 TensorBoard scalar 标签（全量与增量读取共用）
_LOSS_TAGS = (
    "loss/average", "loss/current", "loss/epoch_average", "loss/epoch",
    "loss/timestep/epoch/low", "loss/timestep/epoch/mid", "loss/timestep/epoch/high",
)
_STEP_LOSS_TAGS = {"loss/average", "loss/current"}
_CHECKPOINT_LOSS_TAGS = ("loss/epoch_average", "loss/average", "loss/current")


def _is_epoch_loss_tag(tag: str) -> bool:
    return tag in {"loss/epoch", "loss/epoch_average"} or tag.startswith("loss/timestep/epoch/")


def _is_lr_tag(tag: str) -> bool:
    return tag.startswith("lr/") and tag != "lr/backbone"


def primary_learning_rate_tag(tags: Iterable[str]) -> str | None:
    """Select a native backbone group, preferring adaptive scalar metrics."""
    tags = tuple(tags)
    for prefix in ("lr/d*eff_lr/", "lr/d*lr/", "lr/"):
        matches = [tag for tag in tags if tag.startswith(prefix)
                   and re.match(r"(?:unet(?:$|[ _])|group\d+(?:$|[ _]))", tag[len(prefix):])]
        if matches:
            standard = prefix + "unet"
            return standard if standard in matches else matches[0]
    return None


def _discover_latest_event_file(log_dir: Path) -> tuple[Path, Any] | None:
    """定位 log_dir 下最新的 TensorBoard event 文件，并缓存路径以避免高频 rglob。"""
    log_dir_str = str(log_dir)
    now = time.monotonic()
    rescan_interval = _TB_EVENT_RESCAN_FUSE if is_fuse_or_network_fs(log_dir) else _TB_EVENT_RESCAN_LOCAL

    with _tb_cache_lock:
        cached = _tb_event_path_cache.get(log_dir_str)
    if cached is not None:
        discovered_at, cached_path, cached_parent_mtime = cached
        if now - discovered_at < rescan_interval:
            try:
                parent_mtime = cached_path.parent.stat().st_mtime_ns
                if parent_mtime == cached_parent_mtime:
                    return cached_path, cached_path.stat()
            except OSError:
                pass

    event_files = list(log_dir.rglob("events.out.tfevents.*"))
    if not event_files:
        with _tb_cache_lock:
            _tb_event_path_cache.pop(log_dir_str, None)
        return None

    ef_with_stat = []
    for p in event_files:
        try:
            ef_with_stat.append((p, p.stat()))
        except OSError:
            continue
    if not ef_with_stat:
        with _tb_cache_lock:
            _tb_event_path_cache.pop(log_dir_str, None)
        return None

    ef_with_stat.sort(key=lambda x: x[1].st_mtime_ns, reverse=True)
    latest_ef_path, latest_stat = ef_with_stat[0]
    try:
        parent_mtime = latest_ef_path.parent.stat().st_mtime_ns
    except OSError:
        parent_mtime = -1
    with _tb_cache_lock:
        _tb_event_path_cache[log_dir_str] = (now, latest_ef_path, parent_mtime)
        if len(_tb_event_path_cache) > 64:
            oldest = min(_tb_event_path_cache, key=lambda k: _tb_event_path_cache[k][0])
            del _tb_event_path_cache[oldest]
    return latest_ef_path, latest_stat


def _resolve_tb_log_dirs(run_dir: str | None) -> list[Path]:
    """定位 TensorBoard log/ 目录（支持传入 run 目录、log 目录或其子目录）。"""
    log_dirs: list[Path] = []
    if run_dir:
        rd = resolve_run_dir_path(run_dir)
        candidates = (
            (rd / "log", rd)
            if rd.name == "log"
            else (rd / "log", rd.parent if rd.parent.name == "log" else rd.parent / "log")
        )
        for candidate in candidates:
            if candidate.is_dir():
                log_dirs.append(candidate)
                break
    elif OUTPUT_DIR.exists():
        for rd in sorted(OUTPUT_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            log_sub = rd / "log"
            if log_sub.is_dir():
                log_dirs.append(log_sub)
    return log_dirs


def _get_cached_accumulator(log_dir: Path, *, incremental: bool = False, epoch_only: bool = False) -> Any | None:
    """获取缓存的 EventAccumulator，若 event file 未变化则复用"""
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except Exception as exc:
        _log_tb_unavailable_once(exc)
        return None

    cache_kind = "live" if incremental else "epoch" if epoch_only else "full"
    cache = _tb_live_cache if incremental else _tb_epoch_cache if epoch_only else _tb_cache
    max_entries = 16 if epoch_only else 3
    log_dir_str = str(log_dir)
    holder = _get_tb_entry_lock(cache_kind, log_dir_str)
    with holder.lock:
        discovered = _discover_latest_event_file(log_dir)
        if discovered is None:
            with _tb_cache_lock:
                cache.pop(log_dir_str, None)
            return None

        # 使用最新 event file 的所在目录（EventAccumulator 不递归搜索子目录）
        latest_ef_path, latest_stat = discovered
        stamp = (str(latest_ef_path), latest_stat.st_mtime_ns, latest_stat.st_size)
        event_dir = str(latest_ef_path.parent)  # 实际包含 event file 的目录
        now = time.time()

        cached_ea = None
        with _tb_cache_lock:
            entry = cache.get(log_dir_str)
            if entry is not None:
                _, cached_stamp, cached_event_dir, existing_ea = entry
                if cached_event_dir == event_dir and cached_stamp == stamp:
                    cache[log_dir_str] = (now, stamp, cached_event_dir, existing_ea)
                    return existing_ea
                if cached_event_dir == event_dir:
                    cached_ea = existing_ea

        if cached_ea is not None:
            try:
                cached_ea.Reload()
                _store_tb_cache(cache, log_dir_str, stamp, event_dir, cached_ea, max_entries=max_entries)
                return cached_ea
            except Exception as exc:
                log.debug("TensorBoard accumulator reload failed (%s): %s", log_dir_str, exc)
                with _tb_cache_lock:
                    if cache.get(log_dir_str, (None, None, None, None))[-1] is cached_ea:
                        cache.pop(log_dir_str, None)

        # 缓存未命中或日志目录切换：创建新 accumulator
        try:
            accumulator_type = event_accumulator.EventAccumulator
            if incremental:
                class LiveAccumulator(accumulator_type):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.pending = {}
                        self.last_steps = {}

                    def _ProcessScalar(self, tag, wall_time, step, scalar):
                        if not math.isfinite(scalar):
                            return
                        if tag in _STEP_LOSS_TAGS:
                            # 同一步的修正可能在下一次轮询才写入。
                            point = {"step": step, "value": scalar}
                            if tag == "loss/current" and math.isfinite(wall_time):
                                point["wall_time"] = wall_time
                            self.pending.setdefault(tag, {})[step] = point
                        elif (tag in _LOSS_TAGS or _is_lr_tag(tag)) and step > self.last_steps.get(tag, -1):
                            self.pending.setdefault(tag, {})[step] = {"step": step, "value": scalar}
                            self.last_steps[tag] = step

                accumulator_type = LiveAccumulator
            elif epoch_only:
                class EpochAccumulator(accumulator_type):
                    def _ProcessScalar(self, tag, wall_time, step, scalar):
                        if _is_epoch_loss_tag(tag):
                            super()._ProcessScalar(tag, wall_time, step, scalar)

                accumulator_type = EpochAccumulator
            ea = accumulator_type(
                event_dir,
                size_guidance={event_accumulator.SCALARS: 0},
            )
            ea.Reload()
            # Epoch-only readers are much smaller than complete step histories.
            _store_tb_cache(cache, log_dir_str, stamp, event_dir, ea, max_entries=max_entries)
            return ea
        except Exception:
            return None


# ── TensorBoard Event 降采样 (LTTB) ────────────────────────

def _lttb_downsample(points, target: int):
    """Largest Triangle Three Buckets 降采样，保留曲线视觉特征"""
    n = len(points)
    if n <= target or target < 3:
        return points[:]

    result = [points[0]]
    bucket_size = (n - 2) / (target - 2)
    a = 0

    for i in range(target - 2):
        bucket_start = 1 + int(i * bucket_size)
        bucket_end = 1 + int((i + 1) * bucket_size)
        bucket_end = min(bucket_end, n - 1)
        # 保证 bucket 内至少有一个点
        if bucket_start >= bucket_end:
            bucket_end = min(bucket_start + 1, n - 1)

        max_area = -1.0
        max_idx = bucket_start
        pa_x = points[a].step
        pa_y = points[a].value

        for j in range(bucket_start, bucket_end):
            area = abs(
                (points[j].step - pa_x) * (points[n - 1].value - pa_y)
                - (points[n - 1].step - pa_x) * (points[j].value - pa_y)
            )
            if area > max_area:
                max_area = area
                max_idx = j

        result.append(points[max_idx])
        a = max_idx

    result.append(points[-1])
    return result


def read_tensorboard_loss(
    limit: int | None = None,
    downsample_to: int = 2000,
    run_dir: str | None = None,
    *,
    epoch_only: bool = False,
) -> list[dict]:
    """从 TensorBoard event 文件读取 Loss/LR scalar，自动降采样。
    若指定 run_dir，仅读取该目录下的 log/；否则扫描 output/*/log/（按 mtime 倒序取最新）。
    使用缓存避免高频实时采样时重复解析 event 文件。"""
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except Exception as exc:
        _log_tb_unavailable_once(exc)
        return []

    # 扫描 per-run 文件夹下的 log/ 子目录
    log_dirs = _resolve_tb_log_dirs(run_dir)

    cache_kind = "epoch" if epoch_only else "full"
    for log_dir in (log_dirs[:1] if run_dir else log_dirs[:5]):
        holder = _get_tb_entry_lock(cache_kind, str(log_dir))
        with holder.lock:
            ea = _get_cached_accumulator(log_dir, epoch_only=epoch_only)
            if ea is None:
                continue

            try:
                available = ea.Tags().get("scalars", [])
            except Exception:
                continue

            scalar_tags = [tag for tag in _LOSS_TAGS if tag in available and (not epoch_only or _is_epoch_loss_tag(tag))]
            if not epoch_only:
                scalar_tags.extend(tag for tag in available if _is_lr_tag(tag))

            tag_events: list[tuple[str, list]] = []
            for tag in scalar_tags:
                try:
                    tag_events.append((tag, list(ea.Scalars(tag))))
                except Exception:
                    continue

        series_list = []
        for tag, events in tag_events:
            # Full step curves use every epoch. Keep the existing cap for raw
            # exports and epoch series, which are returned without downsampling.
            sample_curve = downsample_to >= 3 and not _is_epoch_loss_tag(tag)
            window = limit if limit is not None or sample_curve else 50000
            source = events[-window:] if window else events
            finite = [event for event in source if math.isfinite(event.value)]
            if not finite:
                continue
            primary = tag in _STEP_LOSS_TAGS
            extrema = finite
            if primary and len(source) < len(events):
                extrema = (e for e in events if math.isfinite(e.value))
            best = min(extrema, key=lambda e: e.value)
            curve = _lttb_downsample(finite, downsample_to) if sample_curve and len(finite) > downsample_to else finite
            if primary:
                by_step = {event.step: event for event in finite}
                tail = [by_step[step] for step in sorted(by_step)[-160:]]
            else:
                tail = finite[-40:]
            series_list.append({
                "tag": tag,
                "name": tag.replace("/", " ").replace("_", " "),
                "points": [{"step": int(e.step), "value": float(e.value)} for e in curve],
                "latest": float(finite[-1].value),
                "min": float(best.value),
                "min_step": int(best.step),
                "max": float(max(e.value for e in finite)),
                # 小图需要连续的最新原始点；全局 LTTB 曲线的尾部会随重采样改变。
                # 40 个诊断观测各需前置 120 点；参照图仍由前端截取最近 120 点。
                "diagnostic_points": [{"step": int(e.step), "value": float(e.value)} for e in tail],
                **({"latest_wall_time": tail[-1].wall_time} if tag == "loss/current" and math.isfinite(tail[-1].wall_time) else {}),
            })

        if series_list:
            return series_list

    return []


def _has_finite_scalar(events: list) -> bool:
    for idx in range(len(events) - 1, -1, -1):
        if math.isfinite(events[idx].value):
            return True
    return False


def read_tensorboard_checkpoint_events(run_dir: str | None = None) -> dict[str, list]:
    """仅读取检查点 loss 匹配所需的 3 个 tag 原始 ScalarEvent。

    直接复用已缓存的 EventAccumulator，不扫描 LR tag、不构造 dict 列表、
    也不做 50000 点截断；仅当 loss/average 无有效有限值时才读取 loss/current。
    """
    if not run_dir:
        return {}
    log_dirs = _resolve_tb_log_dirs(run_dir)
    if not log_dirs:
        return {}

    log_dir = log_dirs[0]
    holder = _get_tb_entry_lock("full", str(log_dir))
    with holder.lock:
        ea = _get_cached_accumulator(log_dir, epoch_only=False)
        if ea is None:
            return {}
        try:
            available = set(ea.Tags().get("scalars", []))
        except Exception:
            return {}

        result: dict[str, list] = {}
        primary_tags, fallback_tag = _CHECKPOINT_LOSS_TAGS[:2], _CHECKPOINT_LOSS_TAGS[2]
        for tag in primary_tags:
            if tag not in available:
                continue
            try:
                events = list(ea.Scalars(tag))
            except Exception:
                continue
            if events:
                result[tag] = events
        if fallback_tag in available and not _has_finite_scalar(result.get("loss/average", [])):
            try:
                events = list(ea.Scalars(fallback_tag))
            except Exception:
                events = []
            if events:
                result[fallback_tag] = events
        return result


def read_tensorboard_incremental(run_dir: str | None = None) -> dict[str, list[dict]]:
    """从 TB event 文件读取自上次调用以来的新增 scalar 点。
    返回 {tag: [{"step": N, "value": V}, ...]}，无新数据时返回空 dict。
    """
    # 扫描 log 目录（复用 read_tensorboard_loss 的路径逻辑）
    log_dirs = _resolve_tb_log_dirs(run_dir)

    for log_dir in log_dirs[:1]:
        holder = _get_tb_entry_lock("live", str(log_dir))
        with holder.lock:
            ea = _get_cached_accumulator(log_dir, incremental=True)
            if ea is None:
                continue
            pending, ea.pending = ea.pending, {}
        return {
            tag: [values[step] for step in sorted(values)]
            for tag, values in pending.items()
        }
    return {}


# ── 训练日志解析 ───────────────────────────────────────────

# ── 训练日志解析正则（模块级预编译，避免每次调用重复匹配） ──
_RE_PROGRESS = re.compile(
    r"^\s*steps:\s*(?P<pct>\d{1,3})%\|.*?\|\s*(?P<step>\d+)\s*/\s*(?P<total>\d+)"
    r"(?:\s*\[(?P<elapsed>[^<,\]]+)(?:<(?P<eta>[^,\]]+))?[^\]]*\])?",
    re.MULTILINE | re.IGNORECASE,
)
_RE_LOSS_CURRENT = re.compile(r"loss/current\s*[=:]\s*([0-9.eE+-]+)")
_RE_LOSS_AVERAGE = re.compile(r"loss/average\s*[=:]\s*([0-9.eE+-]+)")
_RE_LOSS_TRAIN = re.compile(r"train_loss\s*[=:]\s*([0-9.eE+-]+)")
_RE_LOSS_AVR = re.compile(r"avr_loss\s*[=:]\s*([0-9.eE+-]+)")
_RE_LOSS_GENERIC = re.compile(r"\bloss\b(?!/(?:current|average|epoch))\s*[=:]\s*([0-9.eE+-]+)")
_RE_LR = re.compile(r"(?:lr|learning_rate)\s*[=:]\s*([0-9.eE+-]+)")
_RE_EPOCH = re.compile(r"(?:epoch|Epoch)\s*[:= ]\s*(\d+)(?:\s*/\s*(\d+))?")
_RE_SPEED = re.compile(r"([0-9.]+)\s*(it/s|s/it)")
_RE_BATCHES_PER_EPOCH = re.compile(r"num batches per epoch(?:\s*/[^:]*)?:\s*(\d+)", re.IGNORECASE)
_RE_GRAD_ACCUM = re.compile(r"gradient accumulation steps(?:\s*/[^=:]*)?\s*[=:]\s*(\d+)", re.IGNORECASE)
_RE_ERROR_TRACEBACK = re.compile(r"\btraceback\b", re.IGNORECASE)
_RE_ERROR_CUDA = re.compile(r"(?:cuda|hip) out of memory", re.IGNORECASE)
_RE_ERROR_EXEC = re.compile(r"error executing job", re.IGNORECASE)
_RE_ERROR_EXIT = re.compile(r"exited with code [1-9]", re.IGNORECASE)
_RE_ERROR_FAIL = re.compile(r"failed to (?:load|initialize|open|import|download|start|create)", re.IGNORECASE)

# ── 全周期训练阶段（Activity）与非致命采样报错解析正则 ──
_RE_TQDM_DETERMINATE = re.compile(
    r"^\s*(?P<label>[^|]*?)(?P<pct>\d{1,3})%\|[^|]*\|\s*(?P<cur>\d+)\s*/\s*(?P<tot>\d+)(?:\s*\[|$)"
)
_RE_TQDM_STREAM = re.compile(
    r"^\s*(?P<label>[^|:\[\]]*?)(?::\s*|\s+)?(?P<cur>\d+)it\s*\["
)
_RE_SAMPLE_ONLY_BAR_LABEL = re.compile(
    r"(?:^|\b)(?:sampling\b|denoising steps\b|sampling timesteps\b)",
    re.IGNORECASE,
)
_RE_ACTIVITY_TERMINAL_CLEAR = re.compile(
    r"(?:training finished|\[Krea 2 cache\]\s*completed)",
    re.IGNORECASE,
)
_RE_ACTIVITY_CLEAR = re.compile(
    r"(?:training finished|model saved\.?|Krea 2:\s*(?:RAW weights restored|disabling Turbo LoRA after sampling)|\[Krea 2 cache\]\s*completed|^\s*epoch\s+\d+\s*/\s*\d+\s*$)",
    re.IGNORECASE,
)
_RE_SAVING_LATENT_CACHE_ITEM = re.compile(r"Saving cache for item\b.*latents shape:", re.IGNORECASE)
_LOG_MSG_PREFIX = (
    r"^(?:\s*(?:\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\s+)?"
    r"(?:(?:DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL)(?::[^\s:]*:|\s+))?)?\s*"
)
_RE_USER_PROMPT_LINE = re.compile(
    _LOG_MSG_PREFIX
    + r"(?:(?:negative[_ ])?prompt:\s+|cache TE outputs for:\s*|cache Text Encoder outputs for prompt:\s+|Item\s+\d+:[^\n]*,\s*prompt:\s+)",
    re.IGNORECASE,
)
_RE_ACTIVITY_RULES: tuple[tuple[re.Pattern, str], ...] = (
    # Krea 2 独立缓存与权重切换
    (re.compile(r"\[Krea 2 cache\]\s*(?!reuse\b).*latents?", re.IGNORECASE), "caching_latents"),
    (re.compile(r"\[Krea 2 cache\]\s*(?!reuse\b).*text encoder", re.IGNORECASE), "caching_text"),
    (re.compile(r"Krea 2:\s*(?:loading|caching|swapping in|enabling)\s+Turbo|Krea 2:\s*snapshotting RAW weights", re.IGNORECASE), "turbo_loading"),
    (re.compile(r"Krea 2:\s*restoring RAW weights", re.IGNORECASE), "turbo_restoring"),
    # 落盘保存
    (re.compile(r"saving checkpoint\s*:", re.IGNORECASE), "saving_checkpoint"),
    (re.compile(r"saving state at\b|saving last state\b|save train state to\b", re.IGNORECASE), "saving_state"),
    # 续训恢复
    (re.compile(r"resume training from\b|load train state from\b|skipping \d+ steps\b", re.IGNORECASE), "resuming_state"),
    # 采样提示词预编码（需在通用 text encoder 缓存之前匹配）
    (re.compile(r"cache Text Encoder outputs for sample prompt|Encoding sample prompts", re.IGNORECASE), "encoding_prompts"),
    # 缓存与数据集准备
    (re.compile(r"caching Text Encoder outputs|Encoding with Qwen3-VL|encoding with Text Encoder|cache_text_encoder_outputs:Encoding dataset\b", re.IGNORECASE), "caching_text"),
    (re.compile(r"caching latents\b|cache_latents:Encoding dataset\b", re.IGNORECASE), "caching_latents"),
    (re.compile(r"checking cache validity", re.IGNORECASE), "checking_cache"),
    (re.compile(r"loading image sizes\.?|get image size from name of cache files|cache image info for", re.IGNORECASE), "scanning_images"),
    (re.compile(r"\bmake buckets\b", re.IGNORECASE), "building_buckets"),
    # 模型与权重加载（兼容 SDXL / Anima / MOSS-Image / Krea 2）
    (re.compile(r"Loading (?:Qwen3|(?:MOSS-Image|Krea 2) text encoder|text encoder)|(?:loading|building) text encoders?\b", re.IGNORECASE), "loading_text_encoder"),
    (re.compile(r"(?:Loading|load|building) (?:Anima |MOSS-Image |FLUX\.2 |Krea 2 )?(?:VAE|AE)\b", re.IGNORECASE), "loading_vae"),
    (re.compile(r"Loading (?:Anima |MOSS-Image |Krea 2 )?DiT\b|load (?:StableDiffusion checkpoint|Diffusers pretrained models)\s*:|loading model for process\b|(?:building|loading) U-Net\b", re.IGNORECASE), "loading_model"),
    (re.compile(r"merging module\s*:", re.IGNORECASE), "merging_weights"),
    (re.compile(r"load network weights from\b", re.IGNORECASE), "loading_lora"),
    # 优化器与进入训练循环
    (re.compile(r"prepare optimizer,\s*data loader", re.IGNORECASE), "preparing_optimizer"),
    (re.compile(r"\brunning training\b", re.IGNORECASE), "warming_up"),
)
_RE_NON_FATAL_SAMPLE_ERROR = re.compile(
    r"(?:preview prompt encoding failed|failed to generate sample|error generating sample|sample generation failed|"
    r"preview\s+(?:image|sample|generation|encoding|cuda|cleanup|decode|saving)[^.\n]{0,48}failed|"
    r"failed to (?:generate|encode|decode|save) (?:preview|sample))",
    re.IGNORECASE,
)
_RE_TRAINING_LOOP = re.compile(r"\brunning training\b", re.IGNORECASE)
_PERCENT_ACTIVITY_PHASES = frozenset({
    "loading_model", "loading_text_encoder", "loading_vae", "loading_lora",
    "quantizing_fp8", "turbo_loading", "turbo_restoring",
})
_COUNT_ACTIVITY_PHASES = frozenset({
    "reading_captions", "scanning_images", "checking_cache",
    "caching_latents", "caching_text", "validating",
})

# ── 采样预览进度解析正则 ──
_RE_SAMPLE_START = re.compile(
    r"generating sample images at step(?:\s*/[^:]*)?(?:\s*:|\s+)\s*(\d+)",
    re.IGNORECASE,
)
_RE_SAMPLE_PROMPT = re.compile(r"(?:^|\s)prompt:\s+", re.IGNORECASE)
_RE_SAMPLE_NEG_PROMPT = re.compile(r"negative[_ ]prompt:\s+", re.IGNORECASE)
_RE_SAMPLE_SOLVER_DONE = re.compile(r"Preview finished\s*/\s*预览采样完成", re.IGNORECASE)
_RE_SAMPLE_BAR = re.compile(
    r"^\s*(?P<label>[^|]*?)(?P<pct>\d{1,3})%\|[^|]*\|\s*(?P<cur>\d+)\s*/\s*(?P<tot>\d+)(?:\s*\[|$)"
)
_RE_NON_SAMPLE_BAR_LABEL = re.compile(
    r"(?:^\s*steps\s*:|(?:^|\b)(?:loading\b|read caption|get image size|sampling timesteps|generating captions|caching|downloading|fetching))",
    re.IGNORECASE,
)
_RE_SAMPLE_EXIT = re.compile(
    r"(?:no prompt file|training finished|saving checkpoint:|saving model:|model saved|epoch is incremented|"
    r"Krea 2:\s*(?:restoring RAW weights|RAW weights restored|disabling Turbo LoRA after sampling)|"
    r"^\s*epoch\s+\d+\s*/\s*\d+\s*$)",
    re.IGNORECASE,
)


def parse_sampling_update(
    lines: list[str],
    *,
    state: dict | None = None,
    multi_process: bool = False,
) -> tuple[dict | None, int]:
    """Advance sampling state and count batch starts, including back-to-back batches."""
    current = state.copy() if state else None
    starts = 0

    for raw_line in lines:
        line = str(raw_line or "")
        if not line.strip():
            continue

        start_match = _RE_SAMPLE_START.search(line)
        if start_match:
            starts += 1
            current = {
                "phase": "sampling",
                "image_index": 0,
                "step": 0,
                "total_steps": 0,
                "train_step": int(start_match.group(1)),
            }
            continue

        if current is None:
            continue

        if _RE_SAMPLE_EXIT.search(line):
            current = None
            continue

        train_match = _RE_PROGRESS.match(line)
        if train_match:
            train_step = int(train_match.group("step"))
            started_at = current.get("train_step")
            if started_at is None or train_step > started_at or current["image_index"] > 0 or current["total_steps"] > 0:
                current = None
            continue

        if _RE_SAMPLE_SOLVER_DONE.search(line):
            current["phase"] = "decoding"
            if current["total_steps"] > 0:
                current["step"] = current["total_steps"]
            continue

        if _RE_SAMPLE_PROMPT.search(line) and not _RE_SAMPLE_NEG_PROMPT.search(line):
            if not multi_process:
                current["image_index"] += 1
            current["phase"] = "sampling"
            current["step"] = 0
            current["total_steps"] = 0
            continue

        bar_match = _RE_SAMPLE_BAR.match(line)
        if bar_match:
            label = (bar_match.group("label") or "").strip()
            if label and _RE_NON_SAMPLE_BAR_LABEL.search(label):
                continue
            cur = int(bar_match.group("cur"))
            tot = int(bar_match.group("tot"))
            if tot > 0:
                if not multi_process and current["image_index"] == 0:
                    current["image_index"] = 1
                step = max(0, min(cur, tot))
                current["step"] = step
                current["total_steps"] = tot
                current["phase"] = "decoding" if step >= tot else "sampling"

    return current, starts


def _make_activity(
    phase: str,
    *,
    current: int | None = None,
    total: int | None = None,
    percent: int | None = None,
    unit: str = "",
) -> dict:
    return {
        "phase": phase,
        "current": current,
        "total": total,
        "percent": percent,
        "unit": unit,
    }


def parse_activity_update(
    lines: list[str],
    *,
    state: dict | None = None,
    compiled: bool = False,
) -> dict | None:
    """Advance non-step training activity phase and tqdm sub-progress from log lines.

    Covers both sd-scripts (Anima / MOSS-Image) and musubi-tuner (Krea 2 train / cache).
    Returns None once normal training steps are advancing or an explicit completion hits.
    """
    current = dict(state) if isinstance(state, dict) else None

    for raw_line in lines:
        line = str(raw_line or "")
        stripped = line.strip()
        if not stripped:
            continue

        # Training step bar: step > 0 means active stepping (hide activity capsule to avoid duplication).
        train_match = _RE_PROGRESS.match(line)
        if train_match:
            if int(train_match.group("step")) > 0:
                current = None
            elif current is None:
                current = _make_activity("compiling" if compiled else "warming_up")
            continue

        # Ignore free-form user prompt/caption lines so arbitrary words never hijack phase transitions.
        if _RE_USER_PROMPT_LINE.search(line):
            continue

        # Sampling progress is owned by parse_sampling_update; hand off cleanly.
        if _RE_SAMPLE_START.search(line):
            current = None
            continue

        if _RE_ACTIVITY_CLEAR.search(line):
            current = None
            continue

        # Determinate tqdm bar must run before _RE_ACTIVITY_RULES so filenames like
        # "Loading qwen3_0.6b.safetensors: 45%|...| 120/268" keep their percentage progress.
        bar_match = _RE_TQDM_DETERMINATE.match(line)
        if bar_match:
            label = (bar_match.group("label") or "").strip()
            if label and _RE_SAMPLE_ONLY_BAR_LABEL.search(label):
                continue
            pct = max(0, min(100, int(bar_match.group("pct"))))
            cur = max(0, int(bar_match.group("cur")))
            tot = max(0, int(bar_match.group("tot")))
            low_label = label.lower()

            if "read caption" in low_label:
                current = _make_activity("reading_captions", current=cur, total=tot, percent=pct, unit="items")
            elif "get image size" in low_label or "loading image size" in low_label:
                current = _make_activity("scanning_images", current=cur, total=tot, percent=pct, unit="items")
            elif low_label.startswith("loading "):
                phase = (
                    current["phase"]
                    if current and current.get("phase") in _PERCENT_ACTIVITY_PHASES
                    else "loading_model"
                )
                current = _make_activity(phase, current=cur, total=tot, percent=pct, unit="percent")
            elif "val" in low_label and ("step" in low_label or "eval" in low_label or "valid" in low_label):
                current = _make_activity("validating", current=cur, total=tot, percent=pct, unit="items")
            elif not label and current:
                phase = current.get("phase", "")
                if phase in _COUNT_ACTIVITY_PHASES:
                    current = _make_activity(phase, current=cur, total=tot, percent=pct, unit="items")
                elif phase == "loading_model":
                    # fp8_optimization_utils runs an unlabeled tqdm over keys after loading weights.
                    prev_pct = current.get("percent")
                    next_phase = "quantizing_fp8" if (prev_pct is None or prev_pct >= 100 or cur < (current.get("current") or 0)) else "loading_model"
                    current = _make_activity(next_phase, current=cur, total=tot, percent=pct, unit="percent")
                elif phase in _PERCENT_ACTIVITY_PHASES:
                    current = _make_activity(phase, current=cur, total=tot, percent=pct, unit="percent")
            continue

        matched_rule = False
        for pattern, phase in _RE_ACTIVITY_RULES:
            if pattern.search(line):
                if phase == "warming_up" and compiled:
                    phase = "compiling"
                current = _make_activity(phase)
                matched_rule = True
                break
        if matched_rule:
            continue

        # Per-item latent cache log: initialize caching_latents only if not already in it, preserving batch count.
        if _RE_SAVING_LATENT_CACHE_ITEM.search(line):
            if not current or current.get("phase") != "caching_latents":
                current = _make_activity("caching_latents")
            continue

        # Streaming tqdm without total (musubi-tuner generator caches): "12it [00:05, 2.34it/s]"
        stream_match = _RE_TQDM_STREAM.match(line)
        if stream_match and current and current.get("phase") in _COUNT_ACTIVITY_PHASES:
            label = (stream_match.group("label") or "").strip()
            if label and _RE_SAMPLE_ONLY_BAR_LABEL.search(label):
                continue
            cur = max(0, int(stream_match.group("cur")))
            current = _make_activity(current["phase"], current=cur, total=None, percent=None, unit="batches")

    return current


def find_non_fatal_sample_error(lines: list[str]) -> tuple[str, int] | None:
    """Return latest (headline, line_index) for non-fatal preview/sampling errors, ignoring prompt text."""
    found: tuple[str, int] | None = None
    for idx, raw_line in enumerate(lines):
        line = str(raw_line or "").strip()
        if not line:
            continue
        if _RE_USER_PROMPT_LINE.search(line):
            continue
        if _RE_NON_FATAL_SAMPLE_ERROR.search(line):
            found = (" ".join(line.split())[:220], idx)
    return found


def detect_non_fatal_sample_error(lines: list[str]) -> str | None:
    """Return latest non-fatal preview/sampling error headline in log delta, if any."""
    found = find_non_fatal_sample_error(lines)
    return found[0] if found else None


def has_activity_clear(lines: list[str]) -> bool:
    """Return True if any line marks terminal completion of a training or standalone cache run."""
    return any(
        not _RE_USER_PROMPT_LINE.search(s) and _RE_ACTIVITY_TERMINAL_CLEAR.search(s)
        for s in (str(raw or "") for raw in lines)
    )


def has_training_loop_started(lines: list[str]) -> bool:
    """Return True if any line indicates the training loop has started."""
    return any(
        not _RE_USER_PROMPT_LINE.search(s) and _RE_TRAINING_LOOP.search(s)
        for s in (str(raw or "") for raw in lines)
    )


def parse_log_progress(lines: list[str], native: dict | None = None) -> dict:
    """从训练日志中解析进度、Loss、LR"""
    text = "\n".join(lines[-3000:])
    info = dict(native or {})
    if not info.get("error_msg"):
        for pattern in (_RE_ERROR_CUDA, _RE_ERROR_FAIL, _RE_ERROR_EXEC, _RE_ERROR_EXIT, _RE_ERROR_TRACEBACK):
            match = pattern.search(text)
            if match:
                info.update(has_error=True, error_msg=match.group(0))
                break

    # 精确每轮步数：由日志输出的每轮批数与梯度累积计算（如有）
    batch_matches = _RE_BATCHES_PER_EPOCH.findall(text)
    if batch_matches:
        batches_per_epoch = int(batch_matches[-1])
        if batches_per_epoch > 0:
            accum_matches = _RE_GRAD_ACCUM.findall(text)
            grad_accum = max(1, int(accum_matches[-1])) if accum_matches else 1
            info["steps_per_epoch"] = max(1, math.ceil(batches_per_epoch / grad_accum))

    # 进度: "steps: 45%|████ | 450/1000 [02:30<03:03]"
    # 最后一条匹配记录是最新训练进度。
    progress_matches = list(_RE_PROGRESS.finditer(text))
    if native:
        # 速度、剩余时间和已运行时间统一取自 train.log 的 tqdm 进度条，与训练日志保持一致。
        for key in ("speed", "eta", "elapsed"):
            info.pop(key, None)
        for m in reversed(progress_matches):
            if int(m.group("step")) <= 0:
                continue
            elapsed = (m.group("elapsed") or "").strip()
            if elapsed and any(ch.isdigit() for ch in elapsed):
                info["elapsed"] = elapsed
            eta = (m.group("eta") or "").strip()
            if eta and any(ch.isdigit() for ch in eta):
                info["eta"] = eta
            speed_m = list(_RE_SPEED.finditer(m.group(0)))
            if speed_m:
                last = speed_m[-1]
                info["speed"] = last.group(1) + last.group(2)
            if any(key in info for key in ("speed", "eta", "elapsed")):
                break
        return info

    if progress_matches:
        m = progress_matches[-1]
        step = int(m.group("step"))
        total = int(m.group("total"))
        info["step"] = step
        info["total_steps"] = total
        info["percent"] = min(100.0, round(step * 100 / total, 2)) if total else 0
        info["eta"] = m.group("eta") or ""
        info["elapsed"] = m.group("elapsed") or ""

    # 按优先级解析 loss：loss/current > loss/average > train_loss > avr_loss > loss
    # 每个模式取最后一次匹配（最新值），避免取到日志开头的旧数据
    loss_matchers = [
        (_RE_LOSS_CURRENT, "loss/current"),
        (_RE_LOSS_AVERAGE, "loss/average"),
        (_RE_LOSS_TRAIN, "train_loss"),
        (_RE_LOSS_AVR, "avr_loss"),
        (_RE_LOSS_GENERIC, "loss"),
    ]
    for pattern, _name in loss_matchers:
        loss_matches = list(pattern.finditer(text))
        if loss_matches:
            info["loss"] = loss_matches[-1].group(1)
            break

    lr_m = _RE_LR.findall(text)
    if lr_m:
        info["lr"] = lr_m[-1]

    # epoch 取最后一次匹配（最新值）
    ep_matches = list(_RE_EPOCH.finditer(text))
    if ep_matches:
        ep_m = ep_matches[-1]
        info["epoch"] = f"{ep_m.group(1)}/{ep_m.group(2)}" if ep_m.group(2) else ep_m.group(1)

    # 速度必须来自同一条最新训练进度，不能从缓存、下载等其他 tqdm 行误抓。
    speed_m = list(_RE_SPEED.finditer(m.group(0))) if progress_matches else []
    if speed_m:
        last = speed_m[-1]
        info["speed"] = last.group(1) + last.group(2)

    return info


def _format_param_value(v: Any) -> str:
    """将 TOML 原生值格式化为展示字符串。

    - 布尔 → "true"/"false"，由前端展示为开启/关闭
    - list → 逗号连接的字符串
    - 数值保留原始精度，由界面按字段定义展示
    - 路径类字段保留原值
    """
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    return str(v)


# section 输出顺序（与 field_registry.get_fields_json 一致）
_SECTION_ORDER = ["model", "network", "training", "optimizer",
                  "regularization", "caption", "performance", "save", "preview"]


def extract_train_params(config: dict, profile_id: str = "") -> list[dict]:
    """从 TOML 配置提取结构化训练参数，按 registry 分组输出。

    返回条目格式（供前端分组渲染 + 本地化标签）::

        {key, desc_key, value, section, type, label_raw?}

    - ``desc_key`` — registry 字段的 i18n 键，前端 ``t(desc_key)`` 取本地化标签
    - ``section``   — registry 分组（model/network/.../preview），前端 ``t('section.'+s)`` 取组标题
    - ``type``      — 字段输入类型（toggle → 前端渲染 ✓/✕ 徽标）
    - ``label_raw`` — 仅 network_args/optimizer_args 解析出的 ``algo=lokr`` 这类自定义项：
                      无 desc_key，直接显示键名作为标签
    """
    if not config:
        return []

    params: list[dict] = []
    profile_id = profile_id or config.get("model_train_type", "")
    if not profile_id and "dit" in config and "text_encoder" in config:
        profile_id = "krea2-lora"
    seen = set()

    # 1) registry 字段：按 section 顺序遍历，保证分组与字段顺序稳定
    #    hidden 字段（如 logging_dir/log_with）在前端表单不展示，但训练时仍写入
    #    config.toml 并实际生效——只要 config 里存在且非空就显示，避免遗漏生效配置。
    for section in _SECTION_ORDER:
        for f in _REGISTRY_FIELDS:
            if not field_applies_to_profile(f, profile_id):
                continue
            if profile_id != "krea2-lora" and f.get("target") != "toml":
                continue
            if f["section"] != section:
                continue
            key = f["key"]
            if key not in config or key in seen:
                continue
            v = config[key]
            if v is None or v == "":
                continue
            entry = {
                "key": key,
                "desc_key": f.get("desc_key", ""),
                "value": _format_param_value(v),
                "section": section,
                "type": f.get("type", "text"),
            }
            params.append(entry)
            seen.add(key)

    # Runtime-only and legacy fields remain inspectable without guessing a label.
    for key, value in config.items():
        if key not in seen and key not in {"network_args", "optimizer_args", "lr_scheduler_args"} and value is not None and value != "":
            params.append({"key": key, "desc_key": "", "label_raw": key,
                           "value": _format_param_value(value), "section": "misc", "type": "text"})

    # 2) adapter 折叠的网络/优化器/调度器子参数数组
    #    形如 ["algo=lokr", "preset=attn-mlp"] → 拆成独立条目，归入对应 section
    for arr_key, section in (("network_args", "network"), ("optimizer_args", "optimizer"), ("lr_scheduler_args", "optimizer")):
        arr = config.get(arr_key)
        if not isinstance(arr, list) or not arr:
            continue
        for item in arr:
            s = str(item).strip()
            if not s:
                continue
            if "=" in s:
                k, _, val = s.partition("=")
                k = k.strip()
                val = val.strip()
            else:
                k, val = s, "true"
            # 跳过空键（如纯标志位无值时 k 已是值，仍展示）
            entry = {
                "key": f"{arr_key}.{k}",
                "desc_key": "",
                "value": val,
                "section": section,
                "type": "text",
                "label_raw": k,
            }
            # 保留原文字面量；已知表单文本/选项可另外使用解码后的字符串。
            if arr_key != "network_args" and val and val[0] in {"'", '"'}:
                try:
                    decoded = ast.literal_eval(val)
                except (ValueError, SyntaxError):
                    pass
                else:
                    if isinstance(decoded, str):
                        entry["string_value"] = decoded
            params.append(entry)

    return params
