"""Automatic network endpoint detection, throughput speed probing, and mirror fallback.

Uses Python standard library only so it can run during early bootstrap before
third-party packages (such as requests) are installed.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import threading
import time
from typing import Any, NamedTuple
import urllib.request
from urllib.parse import quote, unquote, urljoin, urlsplit

MODELSCOPE_OFFICIAL = "https://modelscope.cn"
HF_OFFICIAL = "https://huggingface.co"
HF_MIRROR = "https://hf-mirror.com"
HF_PROBE_PATH = "/gpt2/resolve/main/config.json"

VALID_DOWNLOAD_SOURCES: tuple[str, ...] = ("auto", "huggingface", "modelscope", "hf-mirror")
_HF_MODE_ENDPOINTS: dict[str, str] = {"huggingface": HF_OFFICIAL, "hf-mirror": HF_MIRROR}
_HUB_PROVIDERS = ("huggingface", "modelscope", "hf-mirror")
_DEFAULT_PROVIDER_ORDER = (*_HUB_PROVIDERS, "direct")
_HOST_PROVIDERS = (
    ("modelscope.cn", "modelscope"), ("modelscope.ai", "modelscope"),
    ("hf-mirror.com", "hf-mirror"), ("huggingface.co", "huggingface"),
)
_MODE_ORDER: dict[str, tuple[str, ...]] = {
    "modelscope": ("modelscope", "hf-mirror", "huggingface", "direct"),
    "hf-mirror": ("hf-mirror", "modelscope", "huggingface", "direct"),
    "huggingface": ("huggingface", "hf-mirror", "modelscope", "direct"),
}

LARGE_FILE_PROBE_THRESHOLD = 10 * 1024 * 1024  # 10 MiB: probe target file directly
SPEED_PROBE_WARMUP_BYTES = 256 * 1024          # 256 KiB warm-up discarded before timing
SPEED_PROBE_BYTES = 4 * 1024 * 1024            # 4 MiB total candidate probe window
SPEED_PROBE_TIMEOUT = 2.0                      # total wall-clock seconds per candidate probe
SPEED_PROBE_MIN_TIMED_BYTES = 256 * 1024       # require >= 256 KiB steady-state data
SPEED_PROBE_MIN_TIMED_SECONDS = 0.005          # require >= 5 ms steady-state window
HF_LATENCY_TIE_MARGIN = 0.03                   # prefer official HF within 30 ms tie margin

PYPI_OFFICIAL = "https://pypi.org/simple"
PYPI_MIRRORS: tuple[str, ...] = (
    "https://mirrors.cloud.tencent.com/pypi/simple",
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://pypi.mirrors.ustc.edu.cn/simple",
    "https://repo.huaweicloud.com/repository/pypi/simple",
    "https://mirrors.bfsu.edu.cn/pypi/web/simple",
)

PYTORCH_OFFICIAL_BASE = "https://download.pytorch.org/whl"
PYTORCH_MIRROR_BASES: tuple[str, ...] = (
    "https://mirrors.nju.edu.cn/pytorch/whl",
    "https://mirror.sjtu.edu.cn/pytorch-wheels",
)

PIP_INDEX_FETCH_TIMEOUT = 2.5
PIP_PROBE_TIMEOUT = 2.0
PYTORCH_PROBE_TIMEOUT = 2.5
PIP_SPEED_PROBE_BYTES = 2 * 1024 * 1024
PYTORCH_SPEED_PROBE_BYTES = 4 * 1024 * 1024
MIRROR_FAST_MIN_BPS = 5 * 1024 * 1024
MIRROR_FAST_OFFICIAL_RATIO = 0.5
OFFICIAL_FAST_FALLBACK_MIN_BPS = 512 * 1024
PIP_MAX_SOURCE_ATTEMPTS = 3
PIP_DEFAULT_TIMEOUT = "20"
PIP_DEFAULT_RETRIES = "1"
ENV_PIP_CACHE_FILE = "ANIMA_PIP_CACHE_FILE"
ENV_PIP_TMP_ROOT = "ANIMA_PIP_TMP_ROOT"
ENV_PIP_KEEP_SESSION_TMP = "ANIMA_PIP_KEEP_SESSION_TMP"
_REPO_ROOT = Path(__file__).resolve().parents[1]

CACHE_TTL = 900.0
_PROBE_USER_AGENT = "lora-scripts-anima/network-probe"
_CONTENT_RANGE_RE = re.compile(r"bytes\s+\d+-\d+/(\d+)", re.IGNORECASE)
_HREF_RE = re.compile(r"""href\s*=\s*["']([^"']+)["']""", re.IGNORECASE)

_hf_lock = threading.Lock()
_download_source = "auto"
_hf_cache: tuple[float, list[str]] | None = None
_hf_generation = 0
_provider_order_cache: tuple[float, list[str]] | None = None

_pip_lock = threading.Lock()
_index_sources_cache: dict[tuple[str, str], tuple[float, list["IndexCandidate"]]] = {}


@dataclass(frozen=True)
class IndexCandidate:
    """Probed PyPI or PyTorch package index candidate."""

    url: str
    speed_bps: float = 0.0
    is_official: bool = False
    reachable: bool = False
    probe_skipped: bool = False


@dataclass(frozen=True)
class DownloadSource:
    """Normalized candidate download source returned by the routing layer."""

    url: str
    provider: str = "direct"  # "modelscope" | "hf-mirror" | "huggingface" | "direct"
    probed_total: int | None = None
    range_supported: bool | None = None


@dataclass(frozen=True)
class _SpeedProbeResult:
    ok: bool
    speed_bps: float
    elapsed: float
    total_size: int | None = None
    range_supported: bool | None = None


class _ProbedCandidate(NamedTuple):
    source: DownloadSource
    result: _SpeedProbeResult
    index: int


def _dedupe(items: Sequence[Any], key_fn: Callable[[Any], str]) -> list[Any]:
    seen: set[str] = set()
    out: list[Any] = []
    for item in items:
        if (key := key_fn(item)) and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _map_concurrent(items: Sequence[Any], fn: Callable[[Any], Any], key_fn: Callable[[Any], Any], default: Any) -> dict[Any, Any]:
    results: dict[Any, Any] = {}
    with ThreadPoolExecutor(max_workers=max(1, len(items))) as pool:
        futures = {key_fn(item): pool.submit(fn, item) for item in items}
        for key, fut in futures.items():
            try:
                results[key] = fut.result()
            except Exception:
                results[key] = default
    return results


def _has_socks_proxy(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    for keys in (("HTTPS_PROXY", "https_proxy"), ("ALL_PROXY", "all_proxy")):
        values = [val.lower() for k in keys if (val := (source.get(k) or "").strip())]
        if values:
            return any(v.startswith("socks") for v in values)
    return False


def _probe_http(
    url: str, *, timeout: float, range_header: str | None = None,
    reject_html: bool = False,
    reader: Callable[[Any, int, float, float], Any], on_fail: Callable[[float], Any],
) -> Any:
    headers = {"User-Agent": _PROBE_USER_AGENT, "Accept-Encoding": "identity"}
    if range_header:
        headers["Range"] = range_header
    request = urllib.request.Request(url, headers=headers, method="GET")
    started = time.monotonic()
    deadline = started + max(timeout, 0.05)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", None)
            status = response.getcode() if status is None else status
            if status not in (200, 206):
                return on_fail(time.monotonic() - started)
            if reject_html and "text/html" in (response.headers.get("Content-Type") or "").lower():
                return on_fail(time.monotonic() - started)
            return reader(response, status, started, deadline)
    except Exception:
        return on_fail(time.monotonic() - started)


def _probe_url(
    url: str, *, timeout: float = 2.0, byte_range: bool = True,
    expect_prefix: bytes | None = None, reject_html: bool = False,
) -> tuple[bool, float]:
    """Probe reachability of *url*, returning (ok, elapsed_seconds)."""
    return _probe_http(
        url, timeout=timeout, range_header="bytes=0-0" if byte_range else None, reject_html=reject_html,
        reader=lambda r, _s, st, _dl: (not expect_prefix or r.read(len(expect_prefix)) == expect_prefix, time.monotonic() - st),
        on_fail=lambda elapsed: (False, elapsed),
    )


def _probe_many(
    urls: Sequence[str], *, timeout: float, byte_range: bool = True,
    expect_prefix: bytes | None = None, reject_html: bool = False,
) -> dict[str, tuple[bool, float]]:
    return _map_concurrent(
        urls,
        lambda u: _probe_url(u, timeout=timeout, byte_range=byte_range, expect_prefix=expect_prefix, reject_html=reject_html),
        lambda u: u, (False, timeout),
    )


def _probe_source_speed(
    source: DownloadSource, *, timeout: float = SPEED_PROBE_TIMEOUT,
    probe_bytes: int = SPEED_PROBE_BYTES,
) -> _SpeedProbeResult:
    """Measure real transfer throughput after a warm-up discard under a wall-clock deadline."""
    warmup_target = SPEED_PROBE_WARMUP_BYTES if probe_bytes > SPEED_PROBE_WARMUP_BYTES else 0

    def _read(response: Any, status: int, started: float, deadline: float) -> _SpeedProbeResult:
        range_supported = status == 206
        total_size: int | None = None
        encoding = (response.headers.get("Content-Encoding") or "").strip().lower()
        if encoding in ("", "identity"):
            if match := _CONTENT_RANGE_RE.fullmatch((response.headers.get("Content-Range") or "").strip()):
                total_size = int(match.group(1))
            elif status == 200 and (cl := (response.headers.get("Content-Length") or "").strip()).isdigit():
                total_size = int(cl)

        read_fn = getattr(response, "read1", response.read)
        sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
        warmup_left, warmup_got, timed_got, remaining = warmup_target, 0, 0, probe_bytes
        timed_started = time.monotonic() if warmup_left == 0 else None
        with suppress(TimeoutError):
            while remaining > 0 and (rem_time := deadline - time.monotonic()) > 0:
                if sock is not None and hasattr(sock, "settimeout"):
                    with suppress(Exception):
                        sock.settimeout(rem_time)
                chunk = read_fn(min(65536, warmup_left or remaining))
                if not chunk:
                    break
                n = len(chunk)
                remaining -= n
                if warmup_left > 0:
                    warmup_got += n
                    warmup_left = max(0, warmup_left - n)
                    if warmup_left == 0:
                        timed_started = time.monotonic()
                else:
                    timed_got += n

        now = time.monotonic()
        total_elapsed = max(now - started, 1e-4)
        total_received = warmup_got + timed_got
        if total_received == 0 and total_size != 0:
            return _SpeedProbeResult(False, 0.0, total_elapsed, total_size, range_supported)
        timed_dt = now - timed_started if timed_started is not None else 0.0
        use_steady = (
            timed_started is not None
            and timed_got >= SPEED_PROBE_MIN_TIMED_BYTES
            and timed_dt >= SPEED_PROBE_MIN_TIMED_SECONDS
        )
        speed_bps = timed_got / timed_dt if use_steady else total_received / total_elapsed
        return _SpeedProbeResult(True, speed_bps, total_elapsed, total_size, range_supported)

    return _probe_http(
        source.url, timeout=timeout, range_header=f"bytes=0-{max(0, probe_bytes - 1)}",
        reject_html=True,
        reader=_read, on_fail=lambda elapsed: _SpeedProbeResult(False, 0.0, elapsed),
    )


def _probe_sources_concurrent(
    sources: Sequence[DownloadSource], *, timeout: float = SPEED_PROBE_TIMEOUT,
    probe_bytes: int = SPEED_PROBE_BYTES,
) -> dict[str, _SpeedProbeResult]:
    return _map_concurrent(
        sources,
        lambda src: _probe_source_speed(src, timeout=timeout, probe_bytes=probe_bytes),
        lambda src: src.url, _SpeedProbeResult(False, 0.0, timeout),
    )


def get_download_source() -> str:
    """Return the active model download source mode."""
    with _hf_lock:
        return _download_source


def set_download_source(source: str | None) -> str:
    """Set the active model download source mode and sync caches / HF_ENDPOINT."""
    global _download_source, _hf_cache, _hf_generation, _provider_order_cache
    raw = source.strip().lower() if isinstance(source, str) else "auto"
    normalized = raw if raw in VALID_DOWNLOAD_SOURCES else "auto"
    with _hf_lock:
        changed = normalized != _download_source
        _download_source = normalized
        if changed:
            _hf_cache = _provider_order_cache = None
            _hf_generation += 1
        if endpoint := _HF_MODE_ENDPOINTS.get(normalized):
            os.environ["HF_ENDPOINT"] = endpoint
        elif changed:
            os.environ.pop("HF_ENDPOINT", None)
        return _download_source


def classify_url_provider(url: str) -> str:
    """Infer provider identifier from URL host."""
    host = (urlsplit(url).hostname or "").lower()
    for domain, provider in _HOST_PROVIDERS:
        if host == domain or host.endswith("." + domain):
            return provider
    return "direct"


def _probe_hf_endpoints(timeout: float = 2.0) -> list[str]:
    """Probe HF endpoints and prefer whichever reachable endpoint has lower latency."""
    off_url, mir_url = HF_OFFICIAL + HF_PROBE_PATH, HF_MIRROR + HF_PROBE_PATH
    results = _probe_many((off_url, mir_url), timeout=timeout, expect_prefix=b"{", reject_html=True)
    off_ok, off_t = results.get(off_url, (False, timeout))
    mir_ok, mir_t = results.get(mir_url, (False, timeout))
    if off_ok and mir_ok:
        return [HF_OFFICIAL, HF_MIRROR] if off_t <= mir_t + HF_LATENCY_TIE_MARGIN else [HF_MIRROR, HF_OFFICIAL]
    return [HF_MIRROR, HF_OFFICIAL] if mir_ok else [HF_OFFICIAL, HF_MIRROR]


def resolve_hf_endpoints(*, force_refresh: bool = False) -> list[str]:
    """Return ordered HF endpoints based on active download source or latency probe."""
    global _hf_cache

    with _hf_lock:
        if endpoint := _HF_MODE_ENDPOINTS.get(_download_source):
            os.environ["HF_ENDPOINT"] = endpoint
            return [endpoint, HF_MIRROR if endpoint == HF_OFFICIAL else HF_OFFICIAL]
        if not force_refresh and _hf_cache is not None and time.monotonic() - _hf_cache[0] < CACHE_TTL:
            os.environ["HF_ENDPOINT"] = _hf_cache[1][0]
            return list(_hf_cache[1])
        generation = _hf_generation

    if _has_socks_proxy():
        return [HF_OFFICIAL, HF_MIRROR]

    probed = _probe_hf_endpoints()

    with _hf_lock:
        if _hf_generation == generation:
            _hf_cache = (time.monotonic(), probed)
            os.environ["HF_ENDPOINT"] = probed[0]
            return list(probed)
        if endpoint := _HF_MODE_ENDPOINTS.get(_download_source):
            return [endpoint, HF_MIRROR if endpoint == HF_OFFICIAL else HF_OFFICIAL]
        return list(probed)


def invalidate_hf_cache() -> None:
    """Clear cached endpoint and provider speed probe results so the next call re-probes."""
    global _hf_cache, _hf_generation, _provider_order_cache
    with _hf_lock:
        _hf_cache = _provider_order_cache = None
        _hf_generation += 1


def warm_up_hf_endpoint() -> str:
    """Non-throwing startup helper that resolves and caches the preferred HF endpoint."""
    try:
        endpoints = resolve_hf_endpoints()
        return endpoints[0] if endpoints else HF_OFFICIAL
    except Exception:
        return _HF_MODE_ENDPOINTS.get(get_download_source(), HF_OFFICIAL)


def apply_hf_endpoint_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an env dict with the active or probed HF_ENDPOINT applied."""
    target = dict(os.environ if env is None else env)
    if not _HF_MODE_ENDPOINTS.get(get_download_source()) and (
        _has_socks_proxy(target) or _has_socks_proxy()
    ):
        return target
    try:
        endpoints = resolve_hf_endpoints()
    except Exception:
        return target
    if endpoints:
        target["HF_ENDPOINT"] = endpoints[0]
    return target


def modelscope_resolve_url(repo_id: str, path: str, *, revision: str = "master", repo_type: str = "model") -> str:
    """Build a direct ModelScope resolve URL."""
    prefix = "datasets" if repo_type == "dataset" else "models"
    return f"{MODELSCOPE_OFFICIAL}/{prefix}/{repo_id}/resolve/{quote(revision, safe='')}/{quote(path.lstrip('/'), safe='/')}"


def _hf_url(endpoint: str, repo_id: str, path: str, *, revision: str = "main", repo_type: str = "model") -> str:
    prefix = {"dataset": f"datasets/{repo_id}", "space": f"spaces/{repo_id}"}.get(repo_type, repo_id)
    return f"{endpoint.rstrip('/')}/{prefix}/resolve/{quote(revision, safe='')}/{quote(path.lstrip('/'), safe='/')}"


def _cached_provider_order() -> list[str] | None:
    with _hf_lock:
        if _provider_order_cache is not None and time.monotonic() - _provider_order_cache[0] < CACHE_TTL:
            return list(_provider_order_cache[1])
    return None


def _store_provider_order(ordered: Sequence[DownloadSource], *, generation: int | None = None) -> None:
    """Merge observed hub-provider ranking into cached order without perturbing unprobed providers."""
    global _provider_order_cache
    observed = list(dict.fromkeys(src.provider for src in ordered if src.provider in _HUB_PROVIDERS))
    if len(observed) < 2:
        return
    with _hf_lock:
        if generation is not None and _hf_generation != generation:
            return
        now = time.monotonic()
        cached = _provider_order_cache[1] if (_provider_order_cache and now - _provider_order_cache[0] < CACHE_TTL) else ()
        base = list(dict.fromkeys((*cached, *_HUB_PROVIDERS)))
        obs_set, obs_iter = set(observed), iter(observed)
        merged = [next(obs_iter) if p in obs_set else p for p in base]
        _provider_order_cache = (now, merged)


def _rank_probed_sources(
    sources: Sequence[DownloadSource], results: Mapping[str, _SpeedProbeResult],
    *, generation: int | None = None, expected_size: int | None = None,
) -> list[DownloadSource]:
    """Rank reachable sources strictly by measured throughput, followed by failed sources."""
    default_fail = _SpeedProbeResult(False, 0.0, SPEED_PROBE_TIMEOUT)
    enriched: list[_ProbedCandidate] = []
    for index, src in enumerate(sources):
        res = results.get(src.url, default_fail)
        enriched.append(_ProbedCandidate(
            DownloadSource(
                src.url, src.provider,
                res.total_size if res.total_size is not None else src.probed_total,
                res.range_supported if res.range_supported is not None else src.range_supported,
            ),
            res, index,
        ))
    ok_items = [c for c in enriched if c.result.ok]
    if not ok_items:
        return [c.source for c in enriched]

    ordered_ok = sorted(ok_items, key=lambda c: (-c.result.speed_bps, c.index))
    ordered = [c.source for c in ordered_ok] + [c.source for c in enriched if not c.result.ok]
    known_sizes = [c.result.total_size for c in ok_items if c.result.total_size is not None]
    small_expected = expected_size is not None and expected_size < LARGE_FILE_PROBE_THRESHOLD
    small_probed = bool(known_sizes) and max(known_sizes) < LARGE_FILE_PROBE_THRESHOLD
    if not small_expected and not small_probed:
        _store_provider_order(ordered, generation=generation)
    return ordered


def _apply_provider_preference(sources: Sequence[DownloadSource], preferred_order: Sequence[str]) -> list[DownloadSource]:
    rank = {provider: idx for idx, provider in enumerate(preferred_order)}
    return [src for _, src in sorted(enumerate(sources), key=lambda p: (rank.get(p[1].provider, len(rank)), p[0]))]


def resolve_download_sources(
    repo_id: str | None = None, hf_path: str | None = None, *,
    revision: str = "main", repo_type: str = "model",
    ms_repo: str | None = None, ms_path: str | None = None, ms_revision: str = "master",
    extra_urls: Sequence[str] = (), expected_size: int | None = None,
    probe_speed: bool | None = None,
) -> list[DownloadSource]:
    """Build and rank multi-provider download sources using UI preference or throughput probing."""
    candidates: list[DownloadSource] = []
    if repo_id and hf_path:
        candidates.append(DownloadSource(_hf_url(HF_OFFICIAL, repo_id, hf_path, revision=revision, repo_type=repo_type), "huggingface"))
    if ms_repo and (ms_path or hf_path):
        candidates.append(DownloadSource(modelscope_resolve_url(ms_repo, ms_path or hf_path or "", revision=ms_revision, repo_type=repo_type), "modelscope"))
    if repo_id and hf_path:
        candidates.append(DownloadSource(_hf_url(HF_MIRROR, repo_id, hf_path, revision=revision, repo_type=repo_type), "hf-mirror"))
    for url in extra_urls:
        if clean := (url or "").strip():
            candidates.append(DownloadSource(clean, classify_url_provider(clean)))

    candidates = _dedupe(candidates, lambda s: s.url.strip().rstrip("/"))
    if len(candidates) <= 1:
        return candidates

    if (mode := get_download_source()) in _MODE_ORDER:
        return _apply_provider_preference(candidates, _MODE_ORDER[mode])

    should_probe = probe_speed if probe_speed is not None else (expected_size is None or expected_size >= LARGE_FILE_PROBE_THRESHOLD)
    socks_active = _has_socks_proxy()
    if should_probe and not socks_active:
        with _hf_lock:
            generation = _hf_generation
        return _rank_probed_sources(candidates, _probe_sources_concurrent(candidates), generation=generation, expected_size=expected_size)

    if cached := _cached_provider_order():
        return _apply_provider_preference(candidates, cached)
    if socks_active:
        return _apply_provider_preference(candidates, _DEFAULT_PROVIDER_ORDER)

    hf_order = [classify_url_provider(ep) for ep in resolve_hf_endpoints()]
    fallback = _DEFAULT_PROVIDER_ORDER if (hf_order and hf_order[0] == "huggingface") else _MODE_ORDER["hf-mirror"]
    return _apply_provider_preference(candidates, fallback)


def wheel_download_sources(entry: Mapping[str, object], *, probe_speed: bool | None = None) -> list[DownloadSource]:
    """Return ranked download sources for a wheel catalog entry."""
    def _field(key: str, default: str = "") -> str:
        return str(entry.get(key) or default).strip()

    hf_path, size_val, upstream = _field("hf_path") or None, entry.get("size"), _field("url")
    return resolve_download_sources(
        _field("hf_repo") or None, hf_path,
        revision=_field("hf_revision", "main"), repo_type=_field("hf_repo_type", "dataset"),
        ms_repo=_field("ms_repo") or None, ms_path=_field("ms_path") or hf_path,
        ms_revision=_field("ms_revision", "master"),
        extra_urls=(upstream,) if upstream else (),
        expected_size=size_val if isinstance(size_val, int) and not isinstance(size_val, bool) and size_val > 0 else None,
        probe_speed=probe_speed,
    )


_PIP_ISOLATED_STRIP_KEYS = frozenset({
    "PIP_INDEX_URL", "PIP_PYPI_URL", "PIP_EXTRA_INDEX_URL", "PIP_TRUSTED_HOST",
    "PIP_FIND_LINKS", "PIP_NO_INDEX", "PIP_CONFIG_FILE", "PIP_CACHE_DIR",
    "UV_INDEX_URL", "UV_DEFAULT_INDEX", "UV_EXTRA_INDEX_URL", "UV_INDEX",
    "UV_NO_INDEX", "UV_CONFIG_FILE", "UV_NO_CONFIG", "UV_FIND_LINKS",
    "UV_CACHE_DIR", "UV_LINK_MODE", "UV_OFFLINE", "UV_INDEX_STRATEGY", "UV_INSECURE_HOST",
    "ANIMA_AUTO_PIP_INDEX_URL",
})


def get_install_tmp_root(*, repo_root: Path | None = None, env: Mapping[str, str] | None = None) -> Path:
    """Return the project-local temporary workspace for pip/uv downloads and unpacks."""
    source = os.environ if env is None else env
    if custom := (source.get(ENV_PIP_TMP_ROOT) or "").strip():
        return Path(custom)
    if cache_dir := (source.get("ANIMA_CACHE_DIR") or "").strip():
        return Path(cache_dir) / "pip_tmp"
    return (repo_root or _REPO_ROOT) / "cache" / "pip_tmp"


def ensure_install_tmp_dirs(
    tmp_root: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[Path, Path, Path]:
    """Create short project-local (pip_cache, uv_cache, tmp) directories to avoid C: drive writes."""
    root = tmp_root if tmp_root is not None else get_install_tmp_root(env=env)
    pip_cache, uv_cache, tmp_dir = root / "pip", root / "uv", root / "tmp"
    for directory in (pip_cache, uv_cache, tmp_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return pip_cache, uv_cache, tmp_dir


def cleanup_install_tmp_dir(
    tmp_root: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> None:
    """Remove project-local pip/uv download cache and temp unpack files to reclaim disk space."""
    root = tmp_root if tmp_root is not None else get_install_tmp_root(env=env)
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)


def build_isolated_pip_env(
    env: Mapping[str, str] | None = None,
    *,
    index_url: str | None = None,
    extra_index_url: str | None = None,
    default_timeout: str | None = PIP_DEFAULT_TIMEOUT,
    default_retries: str | None = PIP_DEFAULT_RETRIES,
    tmp_root: Path | None = None,
    isolate_temp: bool = True,
) -> dict[str, str]:
    """Return a clean pip/uv env isolated from host pip.ini, system indexes, and system temp/cache."""
    source = os.environ if env is None else env
    target = {k: v for k, v in source.items() if k.upper() not in _PIP_ISOLATED_STRIP_KEYS}
    target["PIP_CONFIG_FILE"] = os.devnull
    target["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    target["UV_NO_CONFIG"] = "1"
    if default_timeout:
        target["PIP_DEFAULT_TIMEOUT"] = str(default_timeout)
    if default_retries is not None:
        target["PIP_RETRIES"] = str(default_retries)
    if index_url:
        target["PIP_INDEX_URL"] = index_url
    if extra_index_url:
        target["PIP_EXTRA_INDEX_URL"] = extra_index_url
    if isolate_temp:
        with suppress(OSError):
            pip_cache, uv_cache, tmp_dir = ensure_install_tmp_dirs(tmp_root, env=source)
            target["PIP_CACHE_DIR"] = str(pip_cache)
            target["UV_CACHE_DIR"] = str(uv_cache)
            target["UV_LINK_MODE"] = "copy"
            tmp_str = str(tmp_dir)
            for k in list(target):
                if k.upper() in ("TMP", "TEMP", "TMPDIR"):
                    target.pop(k, None)
            target["TMP"] = target["TEMP"] = target["TMPDIR"] = tmp_str
    return target


def format_source_host(url: str) -> str:
    return (urlsplit(url).hostname or url).strip()


def format_speed_human(speed_bps: float) -> str:
    if speed_bps >= 1024 * 1024:
        return f"{speed_bps / (1024 * 1024):.1f} MB/s"
    if speed_bps >= 1024:
        return f"{speed_bps / 1024:.0f} KB/s"
    return f"{max(speed_bps, 0.0):.0f} B/s"


def format_selected_source_message(kind: str, candidate: IndexCandidate) -> str:
    """Format a compact bilingual source selection line without duplicating host or speed."""
    host = format_source_host(candidate.url)
    label = "PyPI source / 依赖源" if kind == "PyPI" else f"{kind} / 源"
    if candidate.probe_skipped:
        return f"{label}  {host}  official (direct)"
    speed_text = format_speed_human(candidate.speed_bps)
    if candidate.is_official:
        return f"{label}  {host}  official  {speed_text}"
    return f"{label}  {host}  {speed_text}"


def format_switch_source_message(prev_host: str, next_host: str, attempt: int, total: int) -> str:
    """Format a compact bilingual mirror failover notice without duplicating hostnames."""
    return f"Retry / 切换源  {prev_host} -> {next_host}  ({attempt}/{total})"


def pytorch_channel_from_url(url: str | None) -> str | None:
    """Extract PyTorch wheel channel (e.g. 'cu130', 'rocm7.2') from an index URL."""
    if not url:
        return None
    parts = [seg for seg in urlsplit(url.strip()).path.split("/") if seg]
    if not parts:
        return None
    candidate = parts[-1].lower()
    if re.fullmatch(r"(?:cu\d+|rocm\d+(?:\.\d+)*|cpu)", candidate):
        return candidate
    return None


def pytorch_index_urls(channel: str) -> tuple[str, ...]:
    """Return (official_url, *mirror_urls) for a PyTorch wheel channel."""
    clean = channel.strip().strip("/")
    return (
        f"{PYTORCH_OFFICIAL_BASE}/{clean}",
        *(f"{base.rstrip('/')}/{clean}" for base in PYTORCH_MIRROR_BASES),
    )


def _fetch_simple_html(url: str, *, timeout: float) -> tuple[str, str] | None:
    """Fetch a PEP 503 simple HTML index page, returning (html, final_url) or None."""
    headers = {"User-Agent": _PROBE_USER_AGENT, "Accept-Encoding": "identity"}
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=max(timeout, 0.2)) as response:
            status = getattr(response, "status", None)
            status = response.getcode() if status is None else status
            if status != 200:
                return None
            raw = response.read(2 * 1024 * 1024)
            return raw.decode("utf-8", errors="ignore"), response.geturl()
    except Exception:
        return None


def _extract_wheel_links(html: str, base_url: str) -> list[tuple[str, str]]:
    """Return list of (decoded_filename_lower, absolute_url_without_fragment) for .whl links."""
    links: list[tuple[str, str]] = []
    for raw_href in _HREF_RE.findall(html):
        clean_href = raw_href.split("#", 1)[0].strip()
        if not clean_href.lower().endswith(".whl"):
            continue
        abs_url = urljoin(base_url, clean_href)
        filename = unquote(urlsplit(abs_url).path.rsplit("/", 1)[-1]).lower()
        if filename:
            links.append((filename, abs_url))
    return links


def _match_wheel_for_version(
    links: Sequence[tuple[str, str]],
    package_name: str,
    version: str,
    *,
    platform_name: str | None = None,
    machine: str | None = None,
) -> str | None:
    """Return a platform- and Python-compatible wheel URL for (package_name, version)."""
    norm_pkg = package_name.strip().lower().replace("-", "_")
    ver_lower = version.strip().lower()
    prefixes = (f"{norm_pkg}-{ver_lower}-",) if "+" in ver_lower else (f"{norm_pkg}-{ver_lower}-", f"{norm_pkg}-{ver_lower}+")
    matched = [(fname, url) for fname, url in links if fname.startswith(prefixes)]
    if not matched:
        return None

    plat = (platform_name or sys.platform).lower()
    arch_raw = (machine or platform.machine()).lower()
    arch = "x86_64" if arch_raw in ("amd64", "x86_64", "x64") else ("aarch64" if arch_raw in ("arm64", "aarch64") else arch_raw)
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"

    compatible: list[tuple[tuple[int, int], str]] = []
    for fname, url in matched:
        if "none-any" in fname:
            compatible.append(((1, 1), url))
            continue
        if plat.startswith("win"):
            plat_ok = ("win_arm64" if arch == "aarch64" else "win_amd64") in fname
        else:
            plat_ok = ("manylinux" in fname or "linux" in fname) and (not arch or arch in fname)
        py_ok = py_tag in fname or "abi3" in fname or "-py3-" in fname
        if plat_ok and py_ok:
            compatible.append(((2 if py_tag in fname else 1, 1), url))
    return max(compatible, key=lambda item: item[0])[1] if compatible else None


def _speed_probe_index_wheel(
    index_url: str, wheel_url: str, provider: str, *, is_official: bool, timeout: float, probe_bytes: int
) -> IndexCandidate:
    res = _probe_source_speed(DownloadSource(wheel_url, provider), timeout=max(timeout, 0.5), probe_bytes=probe_bytes)
    if not res.ok or res.speed_bps <= 0:
        return IndexCandidate(index_url, 0.0, is_official=is_official, reachable=False)
    return IndexCandidate(index_url, res.speed_bps, is_official=is_official, reachable=True)


def _probe_pypi_index(index_url: str, *, is_official: bool, timeout: float = PIP_PROBE_TIMEOUT) -> IndexCandidate:
    """Measure real wheel download throughput against a PyPI simple index."""
    fetched = _fetch_simple_html(index_url.rstrip("/") + "/pip/", timeout=max(timeout, PIP_INDEX_FETCH_TIMEOUT))
    links = [(f, u) for f, u in _extract_wheel_links(*fetched) if f.startswith("pip-")] if fetched else []
    if not links:
        return IndexCandidate(index_url, 0.0, is_official=is_official, reachable=False)
    return _speed_probe_index_wheel(
        index_url, links[-1][1], "pypi-official" if is_official else "pypi-mirror",
        is_official=is_official, timeout=timeout, probe_bytes=PIP_SPEED_PROBE_BYTES,
    )


def _probe_pytorch_index(
    index_url: str,
    *,
    is_official: bool,
    required_packages: Sequence[tuple[str, str]] = (),
    timeout: float = PYTORCH_PROBE_TIMEOUT,
) -> IndexCandidate:
    """Verify required package versions concurrently on a PyTorch wheel index and measure throughput."""
    base = index_url.rstrip("/")
    targets = tuple((pkg.strip(), ver.strip()) for pkg, ver in required_packages if pkg.strip() and ver.strip())
    fetch_timeout = max(timeout, PIP_INDEX_FETCH_TIMEOUT)
    sample_whl: str | None = None

    if targets:
        fetched_map = _map_concurrent(
            targets,
            lambda item: _fetch_simple_html(f"{base}/{item[0].lower()}/", timeout=fetch_timeout),
            lambda item: item[0],
            None,
        )
        for pkg, ver in targets:
            fetched = fetched_map.get(pkg)
            matched_url = _match_wheel_for_version(_extract_wheel_links(*fetched), pkg, ver) if fetched else None
            if not matched_url:
                return IndexCandidate(index_url, 0.0, is_official=is_official, reachable=False)
            sample_whl = sample_whl or matched_url
    else:
        fetched = _fetch_simple_html(f"{base}/torch/", timeout=fetch_timeout)
        links = _extract_wheel_links(*fetched) if fetched else []
        sample_whl = links[-1][1] if links else None

    if not sample_whl:
        return IndexCandidate(index_url, 0.0, is_official=is_official, reachable=False)
    return _speed_probe_index_wheel(
        index_url, sample_whl, "pytorch-official" if is_official else "pytorch-mirror",
        is_official=is_official, timeout=timeout, probe_bytes=PYTORCH_SPEED_PROBE_BYTES,
    )


def rank_index_candidates(candidates: Sequence[IndexCandidate]) -> list[IndexCandidate]:
    """Rank reachable indexes by measured throughput, preferring fast mirrors while keeping official fallback."""
    reachable = [c for c in candidates if c.reachable and (c.speed_bps > 0 or c.probe_skipped)]
    if not reachable:
        return []
    official = next((c for c in reachable if c.is_official), None)
    mirrors = sorted((c for c in reachable if not c.is_official), key=lambda c: -c.speed_bps)

    prefer_fast_mirror = bool(
        mirrors
        and mirrors[0].speed_bps >= MIRROR_FAST_MIN_BPS
        and (official is None or mirrors[0].speed_bps >= official.speed_bps * MIRROR_FAST_OFFICIAL_RATIO)
    )
    if prefer_fast_mirror:
        ordered = [mirrors[0], *mirrors[1:]]
        if official is not None:
            ordered.append(official)
    else:
        ordered = sorted(reachable, key=lambda c: (-c.speed_bps, 0 if c.is_official else 1))

    # Whenever a mirror leads and official is reachable, keep official in the top 3 fallback slots
    # (2nd when official is reasonably fast >= 0.5 MB/s, otherwise 3rd after the runner-up mirror).
    if ordered and not ordered[0].is_official and official is not None:
        rest = [c for c in ordered[1:] if c.url != official.url]
        if official.speed_bps >= OFFICIAL_FAST_FALLBACK_MIN_BPS or not rest:
            return [ordered[0], official, *rest]
        return [ordered[0], rest[0], official, *rest[1:]]
    return ordered


def _pytorch_cache_key(channel: str, required_packages: Sequence[tuple[str, str]]) -> str:
    norm_ch = channel.strip().strip("/").lower()
    norm_req = sorted((p.strip().lower(), v.strip().lower()) for p, v in required_packages if p.strip() and v.strip())
    return f"{norm_ch}|" + ",".join(f"{p}=={v}" for p, v in norm_req)


def _read_session_pip_cache(bucket: str, key: str, *, env: Mapping[str, str] | None = None) -> list[IndexCandidate] | None:
    cache_path = ((os.environ if env is None else env).get(ENV_PIP_CACHE_FILE) or "").strip()
    if not cache_path:
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as fh:
            section = json.load(fh).get(bucket)
        entry = section.get(key) if isinstance(section, dict) else None
        raw_items = entry.get("items") if isinstance(entry, dict) else None
        if not isinstance(raw_items, list) or time.time() - float(entry.get("ts") or 0.0) >= CACHE_TTL:
            return None
        return [
            IndexCandidate(
                url=e["url"],
                speed_bps=float(e.get("speed_bps") or 0.0),
                is_official=bool(e.get("is_official")),
                reachable=bool(e.get("reachable", True)),
                probe_skipped=bool(e.get("probe_skipped", False)),
            )
            for e in raw_items
            if isinstance(e, dict) and isinstance(e.get("url"), str)
        ] or None
    except Exception:
        return None


def _write_session_pip_cache(
    bucket: str, key: str, items: Sequence[IndexCandidate], *, env: Mapping[str, str] | None = None
) -> None:
    cache_path = ((os.environ if env is None else env).get(ENV_PIP_CACHE_FILE) or "").strip()
    if not cache_path:
        return
    try:
        payload: dict[str, Any] = {}
        if os.path.isfile(cache_path):
            with suppress(Exception):
                with open(cache_path, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    payload = loaded
        section = payload.get(bucket) if isinstance(payload.get(bucket), dict) else {}
        section[key] = {"ts": time.time(), "items": [asdict(c) for c in items]}
        payload[bucket] = section
        if parent := os.path.dirname(cache_path):
            os.makedirs(parent, exist_ok=True)
        tmp = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp, cache_path)
    except Exception:
        pass


def invalidate_pip_mirror_cache(*, env: Mapping[str, str] | None = None) -> None:
    """Clear in-memory and session-file PyPI/PyTorch speed probe caches."""
    cache_path = ((os.environ if env is None else env).get(ENV_PIP_CACHE_FILE) or "").strip()
    with _pip_lock:
        _index_sources_cache.clear()
        if cache_path:
            with suppress(OSError):
                os.remove(cache_path)


def _get_cached_index(bucket: str, key: str, *, env: Mapping[str, str] | None = None) -> list[IndexCandidate] | None:
    with _pip_lock:
        entry = _index_sources_cache.get((bucket, key))
        if entry is not None and time.monotonic() - entry[0] < CACHE_TTL:
            return list(entry[1])
        if (session_cached := _read_session_pip_cache(bucket, key, env=env)) is not None:
            _index_sources_cache[(bucket, key)] = (time.monotonic(), list(session_cached))
            return list(session_cached)
    return None


def _store_cached_index(
    bucket: str, key: str, items: Sequence[IndexCandidate], *, env: Mapping[str, str] | None = None
) -> list[IndexCandidate]:
    result = list(items)
    with _pip_lock:
        _index_sources_cache[(bucket, key)] = (time.monotonic(), list(result))
        _write_session_pip_cache(bucket, key, result, env=env)
    return result


def _resolve_index_pool(
    bucket: str,
    key: str,
    all_urls: Sequence[tuple[str, bool]],
    probe_one: Callable[[str, bool], IndexCandidate],
    *,
    force_refresh: bool,
    env: Mapping[str, str] | None,
) -> list[IndexCandidate]:
    if not force_refresh and (cached := _get_cached_index(bucket, key, env=env)) is not None:
        return cached
    if _has_socks_proxy(env):
        direct = [IndexCandidate(all_urls[0][0], 0.0, is_official=True, reachable=True, probe_skipped=True)]
        return _store_cached_index(bucket, key, direct, env=env)
    probed = _map_concurrent(
        all_urls,
        lambda item: probe_one(item[0], item[1]),
        lambda item: item[0],
        IndexCandidate("", 0.0, False, False),
    )
    ranked = rank_index_candidates([probed[u] for u, _ in all_urls if u in probed])
    return _store_cached_index(bucket, key, ranked, env=env) if ranked else []


def get_cached_pypi_sources(*, env: Mapping[str, str] | None = None) -> list[IndexCandidate] | None:
    """Return cached PyPI candidates without triggering any network probe."""
    return _get_cached_index("pypi", "default", env=env)


def get_cached_pytorch_sources(
    channel: str,
    *,
    required_packages: Sequence[tuple[str, str]] = (),
    env: Mapping[str, str] | None = None,
) -> list[IndexCandidate] | None:
    """Return cached PyTorch candidates without triggering any network probe."""
    return _get_cached_index("pytorch", _pytorch_cache_key(channel, required_packages), env=env)


def resolve_pypi_sources(
    *,
    force_refresh: bool = False,
    timeout: float = PIP_PROBE_TIMEOUT,
    env: Mapping[str, str] | None = None,
) -> list[IndexCandidate]:
    """Return ranked reachable PyPI index candidates (empty list if all unreachable)."""
    all_urls = [(PYPI_OFFICIAL, True), *((u, False) for u in PYPI_MIRRORS)]
    return _resolve_index_pool(
        "pypi", "default", all_urls,
        lambda u, off: _probe_pypi_index(u, is_official=off, timeout=timeout),
        force_refresh=force_refresh, env=env,
    )


def resolve_pytorch_sources(
    channel: str,
    *,
    required_packages: Sequence[tuple[str, str]] = (),
    force_refresh: bool = False,
    timeout: float = PYTORCH_PROBE_TIMEOUT,
    env: Mapping[str, str] | None = None,
) -> list[IndexCandidate]:
    """Return ranked reachable PyTorch wheel index candidates containing required_packages."""
    urls = pytorch_index_urls(channel.strip().strip("/").lower())
    all_urls = [(urls[0], True), *((u, False) for u in urls[1:])]
    return _resolve_index_pool(
        "pytorch", _pytorch_cache_key(channel, required_packages), all_urls,
        lambda u, off: _probe_pytorch_index(u, is_official=off, required_packages=required_packages, timeout=timeout),
        force_refresh=force_refresh, env=env,
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "hf-endpoint"
    if cmd == "hf-endpoint":
        print(warm_up_hf_endpoint())
        return 0
    print(f"Unknown command: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
