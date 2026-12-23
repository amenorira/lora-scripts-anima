"""Automatic network endpoint detection, weighted speed probing, and mirror fallback.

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

DOWNLOAD_SOURCE_ENV = "ANIMA_DOWNLOAD_SOURCE"
AUTO_HF_ENDPOINT_ENV = "ANIMA_AUTO_HF_ENDPOINT"
_MIRROR_PROVIDERS = frozenset({"modelscope", "hf-mirror"})
_HUB_PROVIDERS = ("modelscope", "hf-mirror", "huggingface")
_HOST_PROVIDERS = (
    ("modelscope.cn", "modelscope"), ("modelscope.ai", "modelscope"),
    ("hf-mirror.com", "hf-mirror"), ("huggingface.co", "huggingface"),
)
_MODE_ORDER: dict[str, tuple[str, ...]] = {
    "modelscope": ("modelscope", "hf-custom", "hf-mirror", "huggingface", "direct"),
    "hf-mirror": ("hf-mirror", "modelscope", "hf-custom", "huggingface", "direct"),
    "huggingface": ("huggingface", "hf-custom", "hf-mirror", "modelscope", "direct"),
}
_PROXY_ENV_KEYS = ("ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")

LARGE_FILE_PROBE_THRESHOLD = 10 * 1024 * 1024  # 10 MiB: probe target file directly
SPEED_PROBE_WARMUP_BYTES = 64 * 1024           # 64 KiB warm-up discarded before timing
SPEED_PROBE_BYTES = 576 * 1024                 # 64 KiB warm-up + 512 KiB timed transfer
SPEED_PROBE_TIMEOUT = 3.0                      # total wall-clock seconds per candidate probe
MIRROR_GOOD_SPEED_BPS = 5 * 1024 * 1024        # 5 MiB/s: mirror source is fast enough
UPSTREAM_SPEEDUP_RATIO = 2.5                   # switch to upstream if >= 2.5x faster
UPSTREAM_DOMINANT_RATIO = 5.0                  # override mirror preference if upstream is >= 5x faster
MODELSCOPE_TIEBREAK_WEIGHT = 1.25              # prefer ModelScope over hf-mirror within 25% speed

PYPI_OFFICIAL = "https://pypi.org/simple"
PYPI_MIRRORS = ("https://pypi.tuna.tsinghua.edu.cn/simple", "https://mirrors.aliyun.com/pypi/simple")

CACHE_TTL = 900.0
_PROBE_USER_AGENT = "lora-scripts-anima/network-probe"
_CONTENT_RANGE_RE = re.compile(r"bytes\s+\d+-\d+/(\d+)", re.IGNORECASE)

_hf_lock = threading.Lock()
_hf_cache: tuple[float, list[str]] | None = None
_hf_generation = 0
_provider_order_cache: tuple[float, list[str]] | None = None


@dataclass(frozen=True)
class DownloadSource:
    """Normalized candidate download source returned by the routing layer."""

    url: str
    provider: str = "direct"  # "modelscope" | "hf-mirror" | "huggingface" | "hf-custom" | "direct"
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
        speed_bps = (
            timed_got / max(now - timed_started, 1e-4)
            if timed_got > 0 and timed_started is not None
            else total_received / total_elapsed
        )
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


def _explicit_hf_endpoint() -> str | None:
    env_ep = (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/")
    auto_ep = (os.environ.get(AUTO_HF_ENDPOINT_ENV) or "").strip().rstrip("/")
    return env_ep if (env_ep and env_ep != auto_ep) else None


def _hf_endpoint_candidates(user_ep: str | None = None) -> list[str]:
    raw = ([user_ep] if user_ep else []) + [HF_MIRROR, HF_OFFICIAL]
    return _dedupe(raw, lambda u: u.strip().rstrip("/"))


def classify_url_provider(url: str) -> str:
    """Infer provider identifier from URL host."""
    host = (urlsplit(url).hostname or "").lower()
    for domain, provider in _HOST_PROVIDERS:
        if host == domain or host.endswith("." + domain):
            return provider
    if user_ep := _explicit_hf_endpoint():
        custom_host = (urlsplit(user_ep).hostname or "").lower()
        if custom_host and host == custom_host:
            return "hf-custom"
    return "direct"


def _download_source_mode() -> str:
    raw = (os.environ.get(DOWNLOAD_SOURCE_ENV) or "auto").strip().lower()
    mode = {"ms": "modelscope", "hf": "huggingface", "mirror": "hf-mirror"}.get(raw, raw)
    return mode if mode in _MODE_ORDER else "auto"


def _probe_hf_endpoints(timeout: float = 2.0) -> list[str]:
    """Probe HF endpoints, preferring the mirror when latency is close."""
    off_url, mir_url = HF_OFFICIAL + HF_PROBE_PATH, HF_MIRROR + HF_PROBE_PATH
    results = _probe_many((off_url, mir_url), timeout=timeout, expect_prefix=b"{", reject_html=True)
    off_ok, off_t = results.get(off_url, (False, timeout))
    mir_ok, mir_t = results.get(mir_url, (False, timeout))
    if mir_ok and (not off_ok or mir_t <= off_t * 1.5 + 0.15):
        return [HF_MIRROR, HF_OFFICIAL]
    return [HF_OFFICIAL, HF_MIRROR] if off_ok else [HF_MIRROR, HF_OFFICIAL]


def resolve_hf_endpoints(*, force_refresh: bool = False) -> list[str]:
    """Return ordered HF endpoints: ANIMA_DOWNLOAD_SOURCE > explicit HF_ENDPOINT > auto-probe."""
    global _hf_cache

    mode = _download_source_mode()
    if mode in ("huggingface", "hf-mirror"):
        return [HF_OFFICIAL, HF_MIRROR] if mode == "huggingface" else [HF_MIRROR, HF_OFFICIAL]

    with _hf_lock:
        if user_ep := _explicit_hf_endpoint():
            return _hf_endpoint_candidates(user_ep)
        if not force_refresh and _hf_cache is not None and time.monotonic() - _hf_cache[0] < CACHE_TTL:
            return list(_hf_cache[1])
        generation = _hf_generation

    if _has_socks_proxy():
        return [HF_MIRROR, HF_OFFICIAL]

    probed = _probe_hf_endpoints()

    with _hf_lock:
        if user_ep := _explicit_hf_endpoint():
            return _hf_endpoint_candidates(user_ep)
        if _hf_generation == generation:
            _hf_cache = (time.monotonic(), probed)
            os.environ["HF_ENDPOINT"] = os.environ[AUTO_HF_ENDPOINT_ENV] = probed[0]
        return list(probed)


def invalidate_hf_cache() -> None:
    """Clear cached endpoint and provider speed probe results so the next call re-probes."""
    global _hf_cache, _hf_generation, _provider_order_cache
    with _hf_lock:
        _hf_cache = None
        _provider_order_cache = None
        _hf_generation += 1


def warm_up_hf_endpoint() -> str:
    """Non-throwing startup helper that probes and caches the best HF endpoint."""
    try:
        endpoints = resolve_hf_endpoints()
        return endpoints[0] if endpoints else HF_OFFICIAL
    except Exception:
        return os.environ.get("HF_ENDPOINT") or HF_OFFICIAL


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
    """Merge observed hub-provider ranking without demoting unprobed mirrors unnecessarily."""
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
        if "modelscope" not in obs_set and observed[0] == "huggingface" and merged.index("modelscope") < merged.index("huggingface"):
            merged.remove("huggingface")
            merged.insert(0, "huggingface")
        _provider_order_cache = (now, merged)


def _rank_probed_sources(
    sources: Sequence[DownloadSource], results: Mapping[str, _SpeedProbeResult],
    *, generation: int | None = None, expected_size: int | None = None,
) -> list[DownloadSource]:
    """Rank sources by real probe throughput with mirror preference."""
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

    mirrors = sorted(
        (c for c in ok_items if c.source.provider in _MIRROR_PROVIDERS),
        key=lambda c: (-(c.result.speed_bps * (MODELSCOPE_TIEBREAK_WEIGHT if c.source.provider == "modelscope" else 1.0)), c.index),
    )
    upstreams = sorted(
        (c for c in ok_items if c.source.provider not in _MIRROR_PROVIDERS),
        key=lambda c: (-c.result.speed_bps, c.index),
    )
    if mirrors and upstreams:
        best_mirror = max(c.result.speed_bps for c in mirrors)
        prefer_mirror = (
            (best_mirror >= MIRROR_GOOD_SPEED_BPS and upstreams[0].result.speed_bps < best_mirror * UPSTREAM_DOMINANT_RATIO)
            or upstreams[0].result.speed_bps < best_mirror * UPSTREAM_SPEEDUP_RATIO
        )
        ordered_ok = (mirrors + upstreams) if prefer_mirror else (upstreams + mirrors)
    else:
        ordered_ok = mirrors + upstreams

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
    """Build and rank multi-provider download sources using throughput-based speed probing.

    Precedence: explicit ANIMA_DOWNLOAD_SOURCE > explicit HF_ENDPOINT > speed probe / cached order.
    """
    candidates: list[DownloadSource] = []
    if ms_repo and (ms_path or hf_path):
        ms_url = modelscope_resolve_url(ms_repo, ms_path or hf_path or "", revision=ms_revision, repo_type=repo_type)
        candidates.append(DownloadSource(ms_url, "modelscope"))

    user_ep = _explicit_hf_endpoint()
    if repo_id and hf_path:
        for ep in _hf_endpoint_candidates(user_ep):
            url = _hf_url(ep, repo_id, hf_path, revision=revision, repo_type=repo_type)
            candidates.append(DownloadSource(url, classify_url_provider(url)))
    for url in extra_urls:
        if clean := (url or "").strip():
            candidates.append(DownloadSource(clean, classify_url_provider(clean)))

    candidates = _dedupe(candidates, lambda s: s.url.strip().rstrip("/"))
    if len(candidates) <= 1:
        return candidates

    mode = _download_source_mode()
    if mode in _MODE_ORDER:
        return _apply_provider_preference(candidates, _MODE_ORDER[mode])
    if user_ep:
        order = list(dict.fromkeys((classify_url_provider(user_ep), "hf-custom", "modelscope", "hf-mirror", "huggingface", "direct")))
        ranked = _apply_provider_preference(candidates, order)
        prefix = user_ep.rstrip("/")
        return sorted(ranked, key=lambda s: not (s.url.rstrip("/") == prefix or s.url.startswith(prefix + "/")))

    should_probe = probe_speed if probe_speed is not None else (expected_size is None or expected_size >= LARGE_FILE_PROBE_THRESHOLD)
    socks_active = _has_socks_proxy()
    if should_probe and not socks_active:
        with _hf_lock:
            generation = _hf_generation
        results = _probe_sources_concurrent(candidates)
        return _rank_probed_sources(candidates, results, generation=generation, expected_size=expected_size)

    if cached := _cached_provider_order():
        return _apply_provider_preference(candidates, cached)
    if socks_active:
        return _apply_provider_preference(candidates, ("modelscope", "hf-mirror", "huggingface", "direct"))

    hf_order = [classify_url_provider(ep) for ep in resolve_hf_endpoints()]
    default_order = [*hf_order, "modelscope", "direct"] if (hf_order and hf_order[0] == "huggingface") else ["modelscope", *hf_order, "direct"]
    return _apply_provider_preference(candidates, default_order)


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


def _skip_pip_probe(env: Mapping[str, str] | None = None) -> bool:
    if __package__:
        from .pip_index_config import pip_flag_enabled, read_indexes
    else:  # python tools/network_mirror.py pip-index
        from pip_index_config import pip_flag_enabled, read_indexes

    source = os.environ if env is None else env
    has_index = any(source.get(key, "").strip() for key in ("PIP_INDEX_URL", "PIP_PYPI_URL"))
    if has_index or pip_flag_enabled(source.get("PIP_NO_INDEX", "")):
        return True
    try:
        # pip loads paths such as PIP_CONFIG_FILE from its process environment.
        if env is not None and dict(env) != dict(os.environ):
            output = subprocess.check_output(
                [sys.executable, "-B", str(Path(__file__).with_name("pip_index_config.py"))],
                env=env, text=True,
            )
            keys = {line.partition("\t")[0] for line in output.splitlines()}
        else:
            keys = read_indexes().keys()
        return "global.index-url" in keys or "global.no-index" in keys
    except Exception:
        return True  # A bootstrap interpreter may have venv but no pip to read its config.


def select_pip_index(*, env: Mapping[str, str] | None = None, timeout: float = 1.5) -> str | None:
    """Return a fast PyPI mirror URL only when unset and pypi.org is slow/unreachable."""
    if _skip_pip_probe(env):
        return None
    probe_urls = [base.rstrip("/") + "/pip/" for base in (PYPI_OFFICIAL, *PYPI_MIRRORS)]
    results = _probe_many(probe_urls, timeout=timeout, byte_range=False)
    off_ok, off_t = results.get(probe_urls[0], (False, timeout))
    if off_ok and off_t <= 1.0:
        return None
    working = [(m, results[u][1]) for m, u in zip(PYPI_MIRRORS, probe_urls[1:]) if results.get(u, (False, timeout))[0]]
    return min(working, key=lambda item: item[1])[0] if working else None


def apply_pip_index_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Return an env dict with auto-selected PIP_INDEX_URL applied if needed."""
    target = dict(os.environ if env is None else env)
    if selected := select_pip_index(env=target):
        target["PIP_INDEX_URL"] = selected
    return target


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "hf-endpoint"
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
