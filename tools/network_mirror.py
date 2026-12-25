"""Automatic network endpoint detection, throughput speed probing, and mirror fallback.

Uses Python standard library only so it can run during early bootstrap before
third-party packages (such as requests) are installed.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, NamedTuple
import urllib.request
from urllib.parse import quote, urlsplit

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
PYPI_MIRRORS = ("https://pypi.tuna.tsinghua.edu.cn/simple", "https://mirrors.aliyun.com/pypi/simple")

CACHE_TTL = 900.0
_PROBE_USER_AGENT = "lora-scripts-anima/network-probe"
_CONTENT_RANGE_RE = re.compile(r"bytes\s+\d+-\d+/(\d+)", re.IGNORECASE)

_hf_lock = threading.Lock()
_download_source = "auto"
_hf_cache: tuple[float, list[str]] | None = None
_hf_generation = 0
_provider_order_cache: tuple[float, list[str]] | None = None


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


_PIP_CONFIG_ENV_KEYS = frozenset({
    "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "ALLUSERSPROFILE",
    "XDG_CONFIG_HOME", "XDG_CONFIG_DIRS", "HOME", "USERPROFILE", "VIRTUAL_ENV",
})
_PIP_INDEX_ENV_KEYS = ("PIP_INDEX_URL", "PIP_PYPI_URL")
_PIP_URL_ENV_KEYS = (*_PIP_INDEX_ENV_KEYS, "PIP_EXTRA_INDEX_URL")
_PIP_OUT_ENV_KEYS = (*_PIP_URL_ENV_KEYS, "PIP_TRUSTED_HOST", "ANIMA_AUTO_PIP_INDEX_URL")
_pip_config_checked = False
_pip_mirror_probed = False


def _pip_config_helpers():
    if __package__:
        from .pip_index_config import pip_flag_enabled, read_indexes
    else:  # python tools/network_mirror.py pip-index / pip-env
        from pip_index_config import pip_flag_enabled, read_indexes
    return pip_flag_enabled, read_indexes


def _pip_config_signature(source: Mapping[str, str]) -> dict[str, str]:
    return {u: v for k, v in source.items() if (u := k.upper()).startswith("PIP_") or u in _PIP_CONFIG_ENV_KEYS}


def _read_pip_indexes(env: Mapping[str, str] | None = None) -> dict[str, str] | None:
    """Read effective pip index config, spawning a subprocess only when pip config env differs."""
    _, read_indexes = _pip_config_helpers()
    try:
        # pip loads paths such as PIP_CONFIG_FILE from its process environment.
        if env is not None and _pip_config_signature(env) != _pip_config_signature(os.environ):
            output = subprocess.check_output(
                [sys.executable, "-B", str(Path(__file__).with_name("pip_index_config.py"))],
                env=dict(env), text=True,
            )
            return dict(line.split("\t", 1) for line in output.splitlines() if "\t" in line)
        return read_indexes()
    except Exception:
        return None  # A bootstrap interpreter may have venv but no pip to read its config.


def _has_pip_index_env(source: Mapping[str, str]) -> bool:
    return any(source.get(key, "").strip() for key in _PIP_INDEX_ENV_KEYS)


def _upgrade_http_url_list(raw: str) -> tuple[str, list[str]]:
    """Upgrade http:// URLs in a whitespace-separated list to https://, keeping other tokens."""
    upgraded: list[str] = []
    hosts: list[str] = []
    for token in raw.split():
        if token[:7].lower() == "http://":
            secure = "https://" + token[7:]
            if host := (urlsplit(secure).hostname or "").strip():
                upgraded.append(secure)
                hosts.append(host)
                continue
        upgraded.append(token)
    return (" ".join(upgraded) if hosts else raw), hosts


def _merge_trusted_hosts(target: dict[str, str], hosts: Sequence[str]) -> list[str]:
    unique = _dedupe(hosts, str.lower)
    if unique:
        target["PIP_TRUSTED_HOST"] = " ".join(_dedupe((*target.get("PIP_TRUSTED_HOST", "").split(), *unique), str.lower))
    return unique


def upgrade_http_pip_mirror_env(
    env: Mapping[str, str] | None = None,
    *,
    include_index_url: bool = True,
) -> tuple[dict[str, str], list[str]]:
    """Upgrade http:// pip mirrors (config or env) to https:// and update PIP_TRUSTED_HOST."""
    pip_flag_enabled, _ = _pip_config_helpers()
    target = dict(os.environ if env is None else env)
    if pip_flag_enabled(target.get("PIP_NO_INDEX", "")):
        return target, []
    indexes = _read_pip_indexes(env)
    if indexes and "global.no-index" in indexes:
        return target, []

    upgraded_hosts: list[str] = []

    def _upgrade_key(env_key: str, raw: str) -> None:
        if raw:
            secure, hosts = _upgrade_http_url_list(raw)
            if hosts:
                target[env_key] = secure
                upgraded_hosts.extend(hosts)

    if indexes:
        if include_index_url and not _has_pip_index_env(target):
            _upgrade_key("PIP_INDEX_URL", indexes.get("global.index-url", ""))
        if not target.get("PIP_EXTRA_INDEX_URL", "").strip():
            _upgrade_key("PIP_EXTRA_INDEX_URL", indexes.get("global.extra-index-url", ""))
    for key in (_PIP_URL_ENV_KEYS if include_index_url else ("PIP_EXTRA_INDEX_URL",)):
        _upgrade_key(key, target.get(key, ""))
    return target, _merge_trusted_hosts(target, upgraded_hosts)


def select_pip_index(*, env: Mapping[str, str] | None = None, timeout: float = 1.5) -> str | None:
    """Return a fast PyPI mirror URL only when unset and pypi.org is slow/unreachable."""
    pip_flag_enabled, _ = _pip_config_helpers()
    source = os.environ if env is None else env
    if _has_pip_index_env(source) or pip_flag_enabled(source.get("PIP_NO_INDEX", "")):
        return None
    indexes = _read_pip_indexes(env)
    if indexes is None or "global.index-url" in indexes or "global.no-index" in indexes:
        return None
    probe_urls = [base.rstrip("/") + "/pip/" for base in (PYPI_OFFICIAL, *PYPI_MIRRORS)]
    results = _probe_many(probe_urls, timeout=timeout, byte_range=False)
    off_ok, off_t = results.get(probe_urls[0], (False, timeout))
    if off_ok and off_t <= 1.0:
        return None
    working = [(m, results[u][1]) for m, u in zip(PYPI_MIRRORS, probe_urls[1:]) if results.get(u, (False, timeout))[0]]
    return min(working, key=lambda item: item[1])[0] if working else None


def _resolve_pip_env(env: Mapping[str, str] | None = None) -> tuple[dict[str, str], list[str]]:
    target, upgraded_hosts = upgrade_http_pip_mirror_env(env)
    if not _has_pip_index_env(target) and (selected := select_pip_index(env=env)):
        target["PIP_INDEX_URL"] = selected
        target["ANIMA_AUTO_PIP_INDEX_URL"] = selected
    return target, upgraded_hosts


def apply_pip_index_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an env dict with HTTP pip upgrades and auto-selected PIP_INDEX_URL applied."""
    return _resolve_pip_env(env)[0]


def ensure_pip_mirror_env(*, probe_mirror: bool = True) -> None:
    """Upgrade HTTP pip mirrors and lazily populate PIP_INDEX_URL on first actual pip install."""
    global _pip_config_checked, _pip_mirror_probed
    if not _pip_config_checked or any("http://" in os.environ.get(k, "").lower() for k in _PIP_URL_ENV_KEYS):
        _pip_config_checked = True
        with suppress(Exception):
            upgraded_env, _ = upgrade_http_pip_mirror_env()
            for key in (*_PIP_URL_ENV_KEYS, "PIP_TRUSTED_HOST"):
                if (val := upgraded_env.get(key)) and val != os.environ.get(key):
                    os.environ[key] = val
    if not probe_mirror or _pip_mirror_probed or _has_pip_index_env(os.environ):
        return
    _pip_mirror_probed = True
    with suppress(Exception):
        if selected := select_pip_index():
            os.environ["PIP_INDEX_URL"] = selected
            os.environ["ANIMA_AUTO_PIP_INDEX_URL"] = selected


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "hf-endpoint"
    if cmd == "pip-env":
        target, upgraded_hosts = _resolve_pip_env()
        for key in _PIP_OUT_ENV_KEYS:
            if (value := target.get(key, "")) and value != os.environ.get(key, ""):
                print(f"ENV\t{key}\t{value}")
        if upgraded_hosts:
            print("UPGRADED_HOSTS\t" + " ".join(upgraded_hosts))
        return 0
    if cmd == "pip-index":
        if selected := select_pip_index():
            print(selected)
        return 0
    if cmd == "hf-endpoint":
        print(warm_up_hf_endpoint())
        return 0
    print(f"Unknown command: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
