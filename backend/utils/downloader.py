"""通用多源流式下载引擎（ModelScope / HF Mirror / Hugging Face / 直链）。

全项目唯一的 HTTP 大文件下载核心，供后端与工具统一复用：
  - tools/download_models.py（Anima / Krea 2 / MOSS-Image / Train Use 模型）
  - backend/tagger/registry.py（Tagger 模型）
  - backend/tageditor/dictionary.py（Tag Editor 词典）
  - tools/wheel_download.py（FlashAttention / MOSS 加速预编译轮子）
  - tools/ensure_runtime.py（ROCm 制品缓存）

特性：
  - requests 流式下载（绕开 hf_hub_download + hf_xet 拿不到进度的限制）
  - 多分块并发（Range）+ 跨源断点续传（.partN/.partial）+ 低速/429 自动切源回退
  - HEAD 缺失 Content-Length 时自动回退 GET Range: 0-0（兼容 ModelScope CDN）
  - 按源隔离认证头（HF_TOKEN 绝不发往 ModelScope 或第三方直链）
  - 大小与 SHA-256 校验、本地暂存与原子落盘、rich 朴素进度条

公共 API：
  - download_file(sources, dest, ...) -> Path
  - download_hub_file(repo_id, hf_path, dest, *, ms_repo=..., ms_path=..., ...) -> Path
  - download_progress(progress, lock, filename) -> context manager
  - make_progress_bar(console=None) -> rich.progress.Progress
"""
from __future__ import annotations

import errno
import hashlib
import os
import re
import sys
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Callable, Optional, Sequence
from urllib.parse import urlsplit

from tools.network_mirror import (
    DownloadSource,
    classify_url_provider,
    invalidate_hf_cache,
    resolve_download_sources,
)


# ── 下载参数 ──────────────────────────────────────────
_CHUNK = 64 * 1024                # 64 KB，弱网/限流时更快响应取消与刷新进度
_COPY_BUF = 8 * 1024 * 1024       # 合并分块时的读写缓冲
_CONNECT_TIMEOUT = 2              # 单次连接等待；失败直接换源，不叠加内部重试
_READ_TIMEOUT = 5                 # 连续无数据等待，不限制正常传输的总时长
_HEAD_TIMEOUT = (2, 2)            # 元信息探测也快速失败

# 低速停滞保护（仅在还有备用源时生效）
_MIN_SPEED_BYTES = 50 * 1024      # 50 KB/s
_LOW_SPEED_WINDOW = 10.0          # 连续低速 10s 则保留进度并切换备用源

# 多线程分块下载
_MAX_PARTS = 8                    # 最多 8 个并发分块
_PART_MIN = 32 * 1024 * 1024      # 单分块最小 32MB，文件更小则单线程
_REPORT_INTERVAL = 0.3            # 进度条 / 共享 progress 刷新间隔（秒）
_RATE_LIMIT_BACKOFF_S = 2.0       # 最后一源遇到 429 时降单连接的退避等待

_HF_PROVIDERS = frozenset({"huggingface", "hf-mirror"})
_MIRROR_PROVIDERS = frozenset({"modelscope", "huggingface", "hf-mirror"})
_CONTENT_RANGE_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+)", re.IGNORECASE)


class IntegrityError(IOError):
    """下载内容完整性错误（大小校验失败 / 坏分块 / 内容截断 / 校验值不匹配）。

    与普通网络错误区分：端点切换时遇到 IntegrityError 才清理已下的 .partN/
    .partial（坏数据不能续传），普通网络瞬断或 429 限流则保留以供下个端点跨源续传——
    否则弱网下每个端点都断在半路会反复清零，永远下不完。
    """


class LocalStorageError(OSError):
    """本地磁盘/权限/落盘错误（与远端源无关，不触发跨源重试或失效测速缓存）。"""


class _StallError(IOError):
    """下载速度持续过低，保留已落盘分块并切换到下一个备用源续传。"""


class _RateLimitError(IOError):
    """上游返回 HTTP 429，保留已落盘分块并切备用源或降并发重试。"""


def _wrap_local_storage_error(exc: OSError) -> LocalStorageError:
    if isinstance(exc, LocalStorageError):
        return exc
    winerror = getattr(exc, "winerror", None)
    if exc.errno is not None or winerror is not None:
        return LocalStorageError(exc.errno, exc.strerror or str(exc), exc.filename, winerror, exc.filename2)
    return LocalStorageError(str(exc))


@contextmanager
def _local_storage():
    """将本地文件系统 OSError 转为 LocalStorageError，放行 IntegrityError 与非存储异常。"""
    try:
        yield
    except (IntegrityError, LocalStorageError):
        raise
    except OSError as exc:
        raise _wrap_local_storage_error(exc) from exc


class _LocalWriter:
    """本地写盘句柄：open/write/close 的 OSError 转为 LocalStorageError，异常退出不掩盖原错。"""

    def __init__(self, path: Path, mode: str):
        self._path, self._mode = path, mode

    def __enter__(self) -> _LocalWriter:
        with _local_storage():
            self._fh = open(self._path, self._mode)
        return self

    def write(self, data: bytes) -> int:
        try:
            return self._fh.write(data)
        except LocalStorageError:
            raise
        except OSError as exc:
            raise _wrap_local_storage_error(exc) from exc

    def __exit__(self, exc_type, _exc, _tb) -> None:
        if exc_type is not None:
            with suppress(OSError):
                self._fh.close()
        else:
            with _local_storage():
                self._fh.close()


def _hf_token() -> str | None:
    token = None
    with suppress(Exception):
        from huggingface_hub import get_token
        token = get_token()
    token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return (token or "").strip() or None


def _emit_log(on_log: Optional[Callable[[str], None]], msg: str) -> None:
    if on_log:
        with suppress(Exception):
            on_log(msg)


def _headers_for_source(source: DownloadSource, base_headers: dict[str, str], *, authenticate: bool) -> dict[str, str]:
    """按目标源隔离认证头，避免将 HF Token 泄漏给 ModelScope 或第三方直链。"""
    headers = {"Accept-Encoding": "identity", **base_headers}
    if not authenticate or any(k.lower() == "authorization" for k in headers):
        return headers
    if source.provider in _HF_PROVIDERS:
        token = _hf_token()
    elif source.provider == "modelscope":
        token = (os.environ.get("MODELSCOPE_API_KEY") or os.environ.get("MODELSCOPE_SDK_TOKEN") or "").strip() or None
    else:
        token = None
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _normalize_sources(sources: Sequence[DownloadSource | str]) -> list[DownloadSource]:
    out: list[DownloadSource] = []
    for item in sources:
        if isinstance(item, DownloadSource):
            if item.url.strip():
                out.append(item)
        elif clean := (str(item) or "").strip():
            out.append(DownloadSource(clean, classify_url_provider(clean)))
    return out


def _is_identity_encoding(response) -> bool:
    return (response.headers.get("content-encoding") or "").strip().lower() in ("", "identity")


def _check_response(response, *, reject_416: bool = False) -> None:
    if response.status_code == 429:
        raise _RateLimitError("HTTP 429 Too Many Requests")
    if reject_416 and response.status_code == 416:
        raise IntegrityError("Download range rejected / 下载范围已失效")
    response.raise_for_status()
    if "text/html" in (response.headers.get("content-type") or "").lower():
        raise IntegrityError("Unexpected HTML response / 收到非预期 HTML 页面")


def _human_bytes(n: float) -> str:
    """字节数 → 人类可读（保留 2 位，G/M 为主）。"""
    if n >= 1024 ** 3:
        return f"{n / 1024 ** 3:.2f}G"
    if n >= 1024 ** 2:
        return f"{n / 1024 ** 2:.2f}M"
    return f"{n / 1024:.1f}K"


def _format_progress_line(filename: str, pct: int, downloaded: int,
                          total: int, speed: float) -> str:
    """构造单行控制台进度条（供 \\r 原地刷新）。纯 ASCII，兼容 Windows cmd。"""
    width = 20
    if total > 0:
        filled = max(0, min(width, int(round(width * pct / 100))))
        bar = "#" * filled + "." * (width - filled)
        pct_s = f"{pct:3d}%"
        return (f"{filename} [{bar}] {pct_s} "
                f"{_human_bytes(downloaded)}/{_human_bytes(total)} {speed:5.1f}MB/s")
    name = filename if len(filename) <= 24 else filename[:23] + "…"
    return f"{name} {_human_bytes(downloaded)} {speed:5.1f}MB/s"


def _extract_response_total(response) -> int:
    if not _is_identity_encoding(response):
        return 0
    cr = (response.headers.get("content-range") or "").strip()
    if match := _CONTENT_RANGE_RE.fullmatch(cr):
        return int(match[3])
    if response.status_code == 200:
        cl = (response.headers.get("content-length") or "").strip()
        if cl.isdigit():
            return int(cl)
    return 0


def _head_total(url: str, headers: dict[str, str]) -> tuple[int, bool | None]:
    """探测文件总大小与 Range 支持：优先 HEAD，拿不到长度时回退 GET Range: 0-0（兼容 ModelScope CDN）。"""
    import requests
    with requests.head(url, headers=headers, allow_redirects=True, timeout=_HEAD_TIMEOUT) as h:
        if h.status_code not in (405, 501):
            _check_response(h)
            if h.status_code in (200, 206):
                total = _extract_response_total(h)
                if total > 0:
                    accept_ranges = (h.headers.get("accept-ranges") or "").strip().lower()
                    range_supported = False if accept_ranges == "none" else (True if accept_ranges == "bytes" else None)
                    return total, range_supported

    # ModelScope 等 CDN 对 HEAD 不返回 Content-Length 也不重定向到 LFS 节点，
    # 补一次 1 字节 Range 探测即可拿到精确总大小与 Range 支持情况。
    with requests.get(url, headers={**headers, "Range": "bytes=0-0"}, stream=True,
                      allow_redirects=True, timeout=_HEAD_TIMEOUT) as r:
        if r.status_code in (405, 416, 501):
            return 0, None
        _check_response(r)
        if r.status_code == 206:
            return _extract_response_total(r), True
        if r.status_code == 200:
            return _extract_response_total(r), False
    return 0, None


class _RangeUnsupported(Exception):
    """服务器忽略 Range，应停止分块并切回一次完整 GET。"""


def _range_response(response, start: int, end: int | None = None) -> int:
    """校验续传偏移，避免把不同区间或压缩数据拼进已有文件。"""
    cr = (response.headers.get("content-range") or "").strip()
    match = _CONTENT_RANGE_RE.fullmatch(cr)
    if (not match or int(match[1]) != start or int(match[2]) < start
            or int(match[2]) >= int(match[3])
            or (end is not None and int(match[2]) != end)
            or not _is_identity_encoding(response)):
        raise IntegrityError("Invalid download range / 下载续传范围不匹配")
    return int(match[3])


def _staging_prefix(dest: Path) -> Path:
    """在本地 CACHE_DIR/downloads 为目标文件分配确定性暂存前缀，避免在 FUSE/网盘上写分块。"""
    from backend.constants import CACHE_DIR

    stage_dir = CACHE_DIR / "downloads"
    with _local_storage():
        stage_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(str(dest.resolve()).encode("utf-8", errors="ignore")).hexdigest()[:16]
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", dest.name)[:64] or "file"
    return stage_dir / f"{safe_name}.{key}"


def _copy_to_staged(
    sources: Sequence[Path], dest: Path, *,
    progress: dict | None = None, lock: Optional[threading.Lock] = None,
    filename: str = "", file_index: int = 0, file_total: int = 1, total: int = 0,
    on_log: Optional[Callable[[str], None]] = None,
    expected_size: int | None = None, expected_sha256: str | None = None,
) -> int:
    """将源分块（或单文件）单次流式写入目标目录临时文件，顺带校验并原子替换。"""
    label = filename or dest.name
    staged_dest = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
    hasher = hashlib.sha256() if expected_sha256 else None
    written, last_bytes, last_rep = 0, 0, None
    with _local_storage():
        dest.parent.mkdir(parents=True, exist_ok=True)
        if progress is not None and lock is not None:
            with lock:
                progress.update({
                    "filename": label, "file_index": file_index, "file_total": file_total,
                    "downloaded": total, "total": total, "assembled": 0, "speed": 0.0, "phase": "assembling",
                })
            _emit_log(on_log, f"{label}: assembling and saving / 正在合并并写入目标位置...")
        try:
            with open(staged_dest, "wb") as out:
                for src_path in sources:
                    with open(src_path, "rb") as inp:
                        while chunk := inp.read(_COPY_BUF):
                            out.write(chunk)
                            if hasher is not None:
                                hasher.update(chunk)
                            written += len(chunk)
                            if progress is not None and lock is not None:
                                now = time.monotonic()
                                if last_rep is None or (dt := now - last_rep) >= _REPORT_INTERVAL or (total > 0 and written >= total):
                                    speed = 0.0 if last_rep is None else round((written - last_bytes) / max(dt, 1e-6) / (1024 ** 2), 2)
                                    with lock:
                                        progress.update({"assembled": written, "speed": speed, "phase": "assembling"})
                                    last_rep, last_bytes = now, written
            if expected_size is not None and expected_size > 0 and written != expected_size:
                raise IntegrityError(f"{label}: size mismatch / 大小不匹配 {written} != {expected_size}")
            if hasher is not None and hasher.hexdigest().lower() != expected_sha256.lower():
                raise IntegrityError(f"{label}: sha256 mismatch / 校验值不匹配")
            os.replace(staged_dest, dest)
        except BaseException:
            with suppress(OSError):
                staged_dest.unlink(missing_ok=True)
            raise
    return written


def _promote_file(source: Path, dest: Path, **copy_kwargs) -> None:
    """原子发布已校验文件；跨设备（EXDEV）时经目标目录临时文件分块复制再替换。"""
    with _local_storage():
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(source, dest)
            return
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
    _copy_to_staged((source,), dest, **copy_kwargs)
    with suppress(OSError):
        source.unlink(missing_ok=True)


def _record_file_done(
    dest: Path, got: int, final_total: int, progress: dict, lock: threading.Lock,
    filename: str, file_index: int, file_total: int,
    on_log: Optional[Callable[[str], None]], on_progress: Optional[Callable[[str], None]],
) -> Path:
    with lock:
        progress.update({
            "filename": filename, "file_index": file_index, "file_total": file_total,
            "downloaded": got, "total": final_total, "assembled": got,
            "speed": 0.0, "phase": "file_done",
        })
    if on_progress:
        _emit_log(on_progress, _format_progress_line(filename, 100, got, final_total, 0.0))
    _emit_log(on_log, f"{filename}: 100% | {_human_bytes(got)}/{_human_bytes(final_total)} [Done / 完成]")
    return dest


def _read_meta(meta_file: Path) -> str:
    with suppress(OSError):
        return meta_file.read_text(encoding="ascii", errors="ignore").strip()
    return ""


def _parse_single_meta(saved_meta: str) -> int:
    raw = saved_meta[7:] if saved_meta.startswith("single:") else ""
    return int(raw) if raw.isdigit() and int(raw) > 0 else 0


def _finish_download(
    partial: Path, dest: Path, progress: dict, lock: threading.Lock,
    filename: str, file_index: int, file_total: int,
    on_log: Optional[Callable[[str], None]], on_progress: Optional[Callable[[str], None]],
    *, expected_size: Optional[int], expected_sha256: Optional[str],
    stream_total: int, display_total: int = 0,
) -> Path:
    with _local_storage():
        got = partial.stat().st_size
        target_size = expected_size if expected_size is not None else stream_total
        if target_size > 0 and got != target_size:
            raise IntegrityError(f"{filename}: size mismatch / 大小不匹配 {got} != {target_size}")
        if expected_sha256:
            with open(partial, "rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest.lower() != expected_sha256.lower():
                raise IntegrityError(f"{filename}: sha256 mismatch / 校验值不匹配")
    final_total = display_total or stream_total or got
    _promote_file(
        partial, dest, progress=progress, lock=lock, filename=filename,
        file_index=file_index, file_total=file_total, total=final_total, on_log=on_log,
    )
    return _record_file_done(
        dest, got, final_total, progress, lock, filename, file_index, file_total, on_log, on_progress,
    )


def _iter_chunks(response):
    """按包立即产出可用字节（避免慢速滴流时阻塞等待填满整个缓冲区）。"""
    from urllib3.response import HTTPResponse

    raw = getattr(response, "raw", None)
    if isinstance(raw, HTTPResponse) and callable(getattr(raw, "read1", None)):
        while chunk := raw.read1(_CHUNK, decode_content=True):
            yield chunk
        return
    yield from response.iter_content(chunk_size=_CHUNK)


def _download_part(url: str, part_file: Path, range_start: int, range_end: int,
                   part_index: int, part_size: int, part_bytes: list[int],
                   stop: threading.Event, expected_total: int, headers: dict[str, str]) -> None:
    """每块仅尝试一次；失败由端点层续传，其他线程收到停止信号即退出。"""
    import requests
    if stop.is_set():
        raise RuntimeError("Download cancelled after another part failed")
    with _local_storage():
        done = part_file.stat().st_size if part_file.exists() else 0
    if done > part_size:
        done = 0
    part_bytes[part_index] = done
    if done == part_size:
        return
    start = range_start + done
    range_headers = {**headers, "Range": f"bytes={start}-{range_end}"}
    with requests.get(url, headers=range_headers, stream=True, allow_redirects=True,
                      timeout=(_CONNECT_TIMEOUT, _READ_TIMEOUT)) as r:
        _check_response(r, reject_416=True)
        if r.status_code == 200:
            raise _RangeUnsupported()
        if _range_response(r, start, range_end) != expected_total:
            raise IntegrityError("Download size changed between HEAD and GET / 下载文件大小已变化")
        with _LocalWriter(part_file, "ab" if done else "wb") as f:
            for chunk in _iter_chunks(r):
                if stop.is_set():
                    raise RuntimeError("Download cancelled after another part failed")
                if not chunk:
                    continue
                if part_bytes[part_index] + len(chunk) > part_size:
                    raise IntegrityError("Download part exceeds requested size")
                f.write(chunk)
                part_bytes[part_index] += len(chunk)
    with _local_storage():
        got = part_file.stat().st_size
    if got != part_size:
        if stop.is_set():
            raise RuntimeError("Download cancelled after another part failed")
        raise IntegrityError(f"part {part_index} short: {got}/{part_size}")


def _split_ranges(total: int, n_parts: int) -> list[tuple[int, int]]:
    """把 [0, total) 均分为 n_parts 个闭区间字节范围。"""
    base = total // n_parts
    return [(i * base, (total - 1) if i == n_parts - 1 else (i + 1) * base - 1) for i in range(n_parts)]


def _below_speed_window(samples: deque[tuple[float, int]], now: float, downloaded: int) -> bool:
    """Use cumulative bytes over a full window so chunk boundaries do not reset the timer."""
    samples.append((now, downloaded))
    cutoff = now - _LOW_SPEED_WINDOW
    while len(samples) > 1 and samples[1][0] <= cutoff:
        samples.popleft()
    start, previous = samples[0]
    return start <= cutoff and downloaded - previous < _MIN_SPEED_BYTES * (now - start)


def _select_multipart_error(errors: Sequence[BaseException], first_err: BaseException | None) -> BaseException | None:
    for exc_type in (LocalStorageError, IntegrityError, _StallError, _RateLimitError, _RangeUnsupported):
        for err in errors:
            if isinstance(err, exc_type):
                return err
    return first_err or (errors[0] if errors else None)


def _download_single_stream(
    url: str, dest: Path, stage_prefix: Path, progress: dict, lock: threading.Lock,
    filename: str, file_index: int, file_total: int,
    on_log: Optional[Callable[[str], None]], on_progress: Optional[Callable[[str], None]],
    *, headers: dict[str, str], allow_stall_abort: bool = False,
    expected_size: Optional[int] = None, expected_sha256: Optional[str] = None,
    known_total: int = 0,
) -> Path:
    """小文件或不支持分块时单连接下载；失败保留 partial，交给下一端点续传。"""
    import requests

    partial = Path(f"{stage_prefix}.partial")
    meta_file = Path(f"{stage_prefix}.meta")
    expected_meta_total = known_total or (expected_size or 0)
    saved_total = _parse_single_meta(_read_meta(meta_file))

    with _local_storage():
        existing = partial.stat().st_size if partial.exists() else 0
    if existing > 0 and (
        saved_total <= 0
        or (expected_meta_total > 0 and saved_total != expected_meta_total)
        or existing >= saved_total
    ):
        cleanup_temp(dest)
        existing = 0
        saved_total = 0

    if existing > 0:
        headers = {**headers, "Range": f"bytes={existing}-"}

    with requests.get(url, headers=headers, stream=True, allow_redirects=True,
                      timeout=(_CONNECT_TIMEOUT, _READ_TIMEOUT)) as r:
        _check_response(r, reject_416=True)
        if r.status_code == 206:
            stream_total = _range_response(r, existing)
            guard_total = expected_meta_total or saved_total
            if guard_total > 0 and stream_total != guard_total:
                raise IntegrityError(f"{filename}: size mismatch / 大小不匹配 {stream_total} != {guard_total}")
        else:
            existing = 0  # 服务端忽略续传，完整响应必须覆盖写入
            stream_total = _extract_response_total(r)
        if expected_size is not None and stream_total > 0 and stream_total != expected_size:
            raise IntegrityError(f"{filename}: size mismatch / 大小不匹配 {stream_total} != {expected_size}")
        effective_total = stream_total or expected_meta_total
        with _local_storage():
            if effective_total > 0:
                meta_file.write_text(f"single:{effective_total}", encoding="ascii")
            else:
                meta_file.unlink(missing_ok=True)
        downloaded = existing
        last_rep = time.monotonic()
        last_bytes = downloaded
        samples = deque([(last_rep, downloaded)])
        with lock:
            progress.update({"downloaded": downloaded, "total": effective_total,
                             "speed": 0.0, "phase": "downloading"})
        with _LocalWriter(partial, "ab" if existing else "wb") as f:
            for chunk in _iter_chunks(r):
                if not chunk:
                    continue
                if effective_total > 0 and downloaded + len(chunk) > effective_total:
                    raise IntegrityError(f"{filename}: download exceeds expected size")
                f.write(chunk)
                downloaded += len(chunk)
                now = time.monotonic()
                if (dt := now - last_rep) >= _REPORT_INTERVAL:
                    speed = (downloaded - last_bytes) / max(dt, 1e-6) / (1024 ** 2)
                    with lock:
                        progress.update({"downloaded": downloaded, "speed": round(speed, 2)})
                    if on_progress:
                        pct = int(downloaded * 100 / effective_total) if effective_total > 0 else -1
                        _emit_log(on_progress, _format_progress_line(filename, pct, downloaded, effective_total, speed))
                    if (allow_stall_abort and downloaded != effective_total
                            and _below_speed_window(samples, now, downloaded)):
                        raise _StallError(f"{filename}: sustained low speed")
                    last_rep, last_bytes = now, downloaded

    return _finish_download(
        partial, dest, progress, lock, filename, file_index, file_total,
        on_log, on_progress, expected_size=expected_size, expected_sha256=expected_sha256,
        stream_total=stream_total, display_total=effective_total,
    )


def download_file(
    sources: Sequence[DownloadSource | str],
    dest: Path,
    *,
    progress: dict | None = None,
    lock: Optional[threading.Lock] = None,
    on_log: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[str], None]] = None,
    file_index: int = 0,
    file_total: int = 1,
    label: Optional[str] = None,
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    headers: dict[str, str] | None = None,
    authenticate: bool = False,
) -> Path:
    """按序尝试多个候选源下载同一文件（多分块并发 + 跨源续传 + 429/低速切源 + 进度上报）。"""
    normalized = _normalize_sources(sources)
    if not normalized:
        raise ValueError("sources must not be empty / sources 不能为空")

    lock = lock if lock is not None else threading.Lock()
    progress = progress if progress is not None else {}
    label = label or dest.name
    base_headers = dict(headers or {})

    def _notify_fail(src: DownloadSource) -> None:
        if src.provider in _MIRROR_PROVIDERS:
            invalidate_hf_cache()

    def _mark_retrying(msg: str) -> None:
        with lock:
            progress["phase"] = "retrying"
        _emit_log(on_log, msg)

    last_err: Exception | None = None
    for s_idx, src in enumerate(normalized):
        is_last = s_idx == len(normalized) - 1
        host = urlsplit(src.url).netloc or src.url
        request_headers = _headers_for_source(src, base_headers, authenticate=authenticate)
        probe_info: dict[str, object] = {
            "total": src.probed_total,
            "range_supported": src.range_supported,
        }

        def _run(concurrency: int, allow_stall: bool) -> Path:
            try:
                result = _download_one_endpoint(
                    src.url, dest, progress, lock, on_log, on_progress,
                    file_index=file_index, file_total=file_total,
                    headers=request_headers, allow_stall_abort=allow_stall,
                    expected_size=expected_size, expected_sha256=expected_sha256,
                    concurrency=concurrency, probe_info=probe_info,
                )
            except IntegrityError:
                cleanup_temp(dest)
                raise
            cleanup_temp(dest)
            return result

        with lock:
            progress.update({
                "source": host, "provider": src.provider,
                "source_index": s_idx + 1, "source_total": len(normalized),
                "phase": "connecting",
            })
        _emit_log(on_log, f"{label}: connecting to {host} / 正在连接 {host} ({s_idx + 1}/{len(normalized)})")
        try:
            return _run(_MAX_PARTS, not is_last)
        except LocalStorageError:
            raise
        except _RateLimitError as e:
            last_err = e
            _notify_fail(src)
            if not is_last:
                _mark_retrying(f"{label}: source {host} rate-limited (429), keeping progress and switching to next source / 源 {host} 触发限流（429），保留进度切换备用源续传...")
                continue
            _mark_retrying(f"{label}: source {host} rate-limited (429), backing off to single connection / 源 {host} 触发限流（429），退避后改用单连接重试...")
            time.sleep(_RATE_LIMIT_BACKOFF_S)
            return _run(1, False)
        except IntegrityError as e:
            last_err = e
            _notify_fail(src)
            if is_last:
                raise
            _mark_retrying(f"{label}: source {host} integrity error, cleared and restarting from next source / 源 {host} 完整性错误，已清理并切换重下...")
        except Exception as e:
            last_err = e
            _notify_fail(src)
            if is_last:
                raise
            _mark_retrying(f"{label}: source {host} interrupted ({type(e).__name__}), keeping progress and resuming from next source / 源 {host} 中断（{type(e).__name__}），保留进度切换备用源续传...")
    raise last_err if last_err else RuntimeError("download failed")


def download_hub_file(
    repo_id: str,
    hf_path: str,
    dest: Path,
    *,
    progress: dict | None = None,
    lock: Optional[threading.Lock] = None,
    on_log: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[str], None]] = None,
    revision: str = "main",
    file_index: int = 0,
    file_total: int = 1,
    repo_type: str = "model",
    ms_repo: Optional[str] = None,
    ms_path: Optional[str] = None,
    ms_revision: str = "master",
    extra_urls: Sequence[str] = (),
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    probe_speed: Optional[bool] = None,
) -> Path:
    """下载仓库文件（多源选路 + 大文件实测测速 + 分块并发 + 跨源续传）。"""
    sources = resolve_download_sources(
        repo_id, hf_path, revision=revision, repo_type=repo_type,
        ms_repo=ms_repo, ms_path=ms_path, ms_revision=ms_revision,
        extra_urls=extra_urls, expected_size=expected_size, probe_speed=probe_speed,
    )
    return download_file(
        sources, dest, progress=progress, lock=lock, on_log=on_log, on_progress=on_progress,
        file_index=file_index, file_total=file_total, label=hf_path,
        expected_size=expected_size, expected_sha256=expected_sha256, authenticate=True,
    )


def _download_multipart(
    url: str, dest: Path, stage_prefix: Path, total: int,
    progress: dict, lock: threading.Lock, filename: str, file_index: int, file_total: int,
    on_log: Optional[Callable[[str], None]], on_progress: Optional[Callable[[str], None]],
    *, headers: dict[str, str], allow_stall_abort: bool = False,
    expected_size: Optional[int] = None, expected_sha256: Optional[str] = None,
    concurrency: int = _MAX_PARTS,
) -> Path:
    """多分块并发 Range 下载，含进度上报、低速停滞保护、合并与校验落盘。"""
    n_parts = min(_MAX_PARTS, max(1, total // _PART_MIN))
    meta_file = Path(f"{stage_prefix}.meta")
    expected_meta = f"{total}:{n_parts}"
    ranges = _split_ranges(total, n_parts)
    part_sizes = [re_ - rs + 1 for rs, re_ in ranges]
    part_files = [Path(f"{stage_prefix}.part{i}") for i in range(n_parts)]
    meta_stale = _read_meta(meta_file) != expected_meta
    if meta_stale:
        cleanup_temp(dest)
    with _local_storage():
        if meta_stale:
            meta_file.write_text(expected_meta, encoding="ascii")
        part_bytes = [
            sz if pf.exists() and (sz := pf.stat().st_size) <= part_sizes[i] else 0
            for i, pf in enumerate(part_files)
        ]

    with lock:
        progress.update({"filename": filename, "file_index": file_index,
                         "file_total": file_total, "downloaded": sum(part_bytes),
                         "total": total, "speed": 0.0, "phase": "downloading"})

    stop = threading.Event()
    stall_err: list[Exception] = []

    def _report():
        last_bytes = sum(part_bytes)
        last_ts = time.monotonic()
        samples = deque([(last_ts, last_bytes)])
        while not stop.wait(_REPORT_INTERVAL):
            now = time.monotonic()
            cur = sum(part_bytes)
            dt = now - last_ts
            speed = (cur - last_bytes) / max(dt, 1e-6) / (1024 ** 2)
            pct = int(cur * 100 / total) if total > 0 else 0
            with lock:
                progress.update({"filename": filename, "file_index": file_index,
                                 "file_total": file_total, "downloaded": cur, "total": total,
                                 "speed": round(speed, 2), "phase": "downloading"})
            if on_progress:
                _emit_log(on_progress, _format_progress_line(filename, pct, cur, total, speed))
            if allow_stall_abort and cur < total and _below_speed_window(samples, now, cur):
                stall_err.append(_StallError(f"{filename}: sustained low speed"))
                with lock:
                    progress["phase"] = "retrying"
                stop.set()
                break
            last_bytes, last_ts = cur, now

    reporter = threading.Thread(target=_report, daemon=True)
    reporter.start()

    try:
        first_err: Exception | None = None
        with ThreadPoolExecutor(max_workers=max(1, min(concurrency, n_parts))) as ex:
            futs = [
                ex.submit(_download_part, url, part_files[i], rs, re_,
                          i, part_sizes[i], part_bytes, stop, total, headers)
                for i, (rs, re_) in enumerate(ranges)
            ]
            try:
                for f in as_completed(futs):
                    f.result()
            except Exception as exc:
                first_err = exc
                stop.set()
                _emit_log(on_log, f"{filename}: stopping remaining parts / 正在停止其余分块连接")
                for f in futs:
                    f.cancel()
    finally:
        stop.set()
        reporter.join(timeout=2)

    failed_futs = [exc for f in futs if f.done() and not f.cancelled() and (exc := f.exception()) is not None]
    if first_err is not None or failed_futs or any(f.cancelled() for f in futs):
        errors: list[BaseException] = [*stall_err, *failed_futs]
        if err := _select_multipart_error(errors, first_err):
            raise err

    written = _copy_to_staged(
        part_files, dest, progress=progress, lock=lock, filename=filename,
        file_index=file_index, file_total=file_total, total=total, on_log=on_log,
        expected_size=expected_size if expected_size is not None else total,
        expected_sha256=expected_sha256,
    )
    for temp_file in (*part_files, meta_file):
        with suppress(OSError):
            temp_file.unlink(missing_ok=True)
    return _record_file_done(
        dest, written, total, progress, lock, filename, file_index, file_total, on_log, on_progress,
    )


def _download_one_endpoint(
    url: str, dest: Path, progress: dict, lock: threading.Lock, on_log, on_progress, *,
    file_index: int, file_total: int, headers: dict[str, str],
    allow_stall_abort: bool = False, expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None, concurrency: int = _MAX_PARTS,
    probe_info: Optional[dict[str, object]] = None,
) -> Path:
    """对单个 URL 执行下载：探测元信息并分派至单连接或多分块下载。"""
    filename = dest.name
    with lock:
        progress.update({"filename": filename, "file_index": file_index,
                         "file_total": file_total, "downloaded": 0, "total": 0,
                         "speed": 0.0, "phase": "connecting"})
    known_total = probe_info.get("total") if probe_info is not None else None
    range_supported = probe_info.get("range_supported") if probe_info is not None else None
    if isinstance(known_total, int) and known_total > 0:
        total = known_total
    elif concurrency <= 1 or range_supported is False:
        total = 0
    else:
        total, head_range = _head_total(url, headers)
        if range_supported is None:
            range_supported = head_range
    if probe_info is not None:
        if total > 0:
            probe_info["total"] = total
        if range_supported is not None:
            probe_info["range_supported"] = range_supported
    if expected_size is not None and total > 0 and total != expected_size:
        raise IntegrityError(f"{filename}: size mismatch / 大小不匹配 {total} != {expected_size}")
    stage_prefix = _staging_prefix(dest)

    def _run_single() -> Path:
        return _download_single_stream(
            url, dest, stage_prefix, progress, lock, filename, file_index, file_total,
            on_log, on_progress, headers=headers, allow_stall_abort=allow_stall_abort,
            expected_size=expected_size, expected_sha256=expected_sha256,
            known_total=total,
        )

    if total < _PART_MIN or range_supported is False:
        return _run_single()

    try:
        return _download_multipart(
            url, dest, stage_prefix, total, progress, lock,
            filename, file_index, file_total, on_log, on_progress,
            headers=headers, allow_stall_abort=allow_stall_abort,
            expected_size=expected_size, expected_sha256=expected_sha256,
            concurrency=concurrency,
        )
    except _RangeUnsupported:
        if probe_info is not None:
            probe_info["range_supported"] = False
        _emit_log(on_log, f"{filename}: range unsupported, using one connection / 源不支持分块，改用单连接")
        return _run_single()


def cleanup_temp(dest: Path) -> None:
    """删除某文件的所有临时分块 / .partial / .meta（含本地暂存与旧版同目录残留）。"""
    with suppress(Exception):
        stage_prefix = _staging_prefix(dest)
        candidates = [
            Path(f"{stage_prefix}.partial"),
            Path(f"{stage_prefix}.meta"),
            *(Path(f"{stage_prefix}.part{i}") for i in range(_MAX_PARTS)),
            dest.with_suffix(dest.suffix + ".partial"),
            *(dest.with_suffix(dest.suffix + f".part{i}") for i in range(_MAX_PARTS)),
        ]
        for candidate in candidates:
            candidate.unlink(missing_ok=True)


# ── rich Progress 进度条（朴素 ASCII 风格，统一构造）──────────
@contextmanager
def download_progress(progress: dict, lock: threading.Lock, filename: str = "?"):
    """Mirror the shared byte counters on a terminal. Rich calculates transfer speed."""
    from backend.log import console

    if not console or not console.is_terminal:
        yield lambda _line: None
        return

    bar = make_progress_bar(console=console)
    task_id = None
    current_file = None

    def update(_line):
        nonlocal task_id, current_file
        with lock:
            name = progress.get("filename") or filename
            key = (progress.get("file_index"), name)
            total = progress.get("total") or None
            completed = progress.get("downloaded") or 0
        if key != current_file:
            if task_id is not None:
                bar.remove_task(task_id)
            task_id = bar.add_task(name, total=total, completed=completed)
            current_file = key
        else:
            bar.update(task_id, total=total, completed=completed)

    bar.start()
    try:
        yield update
    finally:
        with suppress(OSError):
            bar.stop()
            print(file=sys.stderr, flush=True)


def make_progress_bar(console=None):
    """返回配好朴素 ASCII 列的 rich Progress 实例。

    列：描述 | #/. 进度条(24格) | 百分比 | 已下/总量 | 速度
    total 未知时百分比留空、已下/总量只显示已下（避免 /? 占位）。
    """
    from backend.log import COLORS, console as app_console
    from rich.progress import (BarColumn, Progress, ProgressColumn,
                               TextColumn, TransferSpeedColumn)
    from rich.text import Text
    from rich import filesize

    class _PlainBarColumn(BarColumn):
        """纯 ASCII 进度条：# 已完成 / . 待下载，无彩色填充。"""
        def render(self, task):
            if task.total is None or task.total == 0:
                return Text("." * 24, style=COLORS["muted"])
            pct = max(0.0, min(1.0, task.completed / task.total))
            filled = int(round(24 * pct))
            return Text("#" * filled + "." * (24 - filled), style=COLORS["muted"])

    class _PlainDownloadColumn(ProgressColumn):
        """已下载/总大小；total 未知时只显示已下载，避免 437.3/? 的丑占位。"""
        def render(self, task):
            completed = int(task.completed)
            base = int(task.total) if task.total else completed
            unit, suffix = filesize.pick_unit_and_suffix(
                base, ["bytes", "kB", "MB", "GB", "TB"], 1000)
            precision = 0 if unit == 1 else 1
            done_str = f"{completed / unit:,.{precision}f}"
            if task.total:
                total_str = f"{int(task.total) / unit:,.{precision}f}"
                return Text(f"{done_str}/{total_str} {suffix}", style="progress.download")
            return Text(f"{done_str} {suffix}", style="progress.download")

    class _PlainPctColumn(ProgressColumn):
        """百分比；total 未知时留空（避免 --% 花哨）。"""
        def render(self, task):
            if task.total is None or task.total == 0:
                return Text("   ", style="progress.percentage")
            pct = max(0, min(100, int(task.completed * 100 / task.total)))
            return Text(f"{pct:3d}%", style="progress.percentage")

    return Progress(
        TextColumn("{task.description}"),
        _PlainBarColumn(bar_width=24),
        _PlainPctColumn(),
        _PlainDownloadColumn(),
        TransferSpeedColumn(),
        console=console or app_console,
        transient=True,    # 完成后自动清除进度条，由日志行承接最终状态
        expand=False,
    )
