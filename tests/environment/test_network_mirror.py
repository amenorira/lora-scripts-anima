"""Tests for automatic network endpoint detection, speed probing, and mirror fallback."""
from contextlib import nullcontext
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import network_mirror as nm
from tools import pip_runner as pr

_MIB = 1024 * 1024
_PROXY_ENV_KEYS = ("ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
_WHEEL_ENTRY = {
    "hf_repo": "org/wheels", "hf_path": "flash_attn.whl", "ms_repo": "org/wheels",
    "url": "https://github.com/org/wheels/releases/download/v1/flash_attn.whl", "size": 80_000_000,
}


class _FakeHTTPResponse:
    def __init__(self, status, headers, body=b"", *, chunk_hook=None):
        self.status = status
        self.headers = headers
        self._body = body
        self._pos = 0
        self._chunk_hook = chunk_hook

    def read(self, n=-1):
        if self._chunk_hook is not None:
            self._chunk_hook(n, self._pos)
        if self._pos >= len(self._body):
            return b""
        chunk = self._body[self._pos :] if n < 0 else self._body[self._pos : self._pos + n]
        self._pos += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _make_speed_probe(speeds_mib, *, size=100_000_000, elapsed=0.05, hook=None):
    def fake_probe(sources, **kwargs):
        if hook is not None:
            hook()
        return {
            s.url: nm._SpeedProbeResult(True, speeds_mib[s.provider] * _MIB, elapsed, size, True)
            for s in sources
            if s.provider in speeds_mib
        }
    return fake_probe


class NetworkMirrorTests(unittest.TestCase):
    def setUp(self):
        self._env_backup = os.environ.copy()
        for key in (
            "HF_ENDPOINT", "PIP_INDEX_URL", "PIP_PYPI_URL", "PIP_EXTRA_INDEX_URL",
            "PIP_TRUSTED_HOST", "PIP_CONFIG_FILE", "PIP_NO_INDEX", "PIP_FIND_LINKS",
            "UV_INDEX_URL", "UV_DEFAULT_INDEX", "UV_EXTRA_INDEX_URL", "UV_CONFIG_FILE",
            "ANIMA_AUTO_PIP_INDEX_URL", "ANIMA_PIP_CACHE_FILE",
            "ANIMA_DOWNLOAD_SOURCE", "ANIMA_AUTO_HF_ENDPOINT",
            "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "MODELSCOPE_API_KEY", "MODELSCOPE_SDK_TOKEN",
            *_PROXY_ENV_KEYS,
        ):
            os.environ.pop(key, None)
        nm.invalidate_pip_mirror_cache()
        nm.set_download_source("auto")
        nm.invalidate_hf_cache()

    def tearDown(self):
        nm.invalidate_pip_mirror_cache()
        nm.set_download_source("auto")
        nm.invalidate_hf_cache()
        os.environ.clear()
        os.environ.update(self._env_backup)

    def test_official_blocked_selects_mirror_first(self):
        def fake_probe(url, *, timeout=2.0, **kwargs):
            return (url.startswith(nm.HF_MIRROR), 0.08 if url.startswith(nm.HF_MIRROR) else timeout)

        with patch.object(nm, "_probe_url", side_effect=fake_probe):
            eps = nm.resolve_hf_endpoints()

        self.assertEqual(eps, [nm.HF_MIRROR, nm.HF_OFFICIAL])
        self.assertEqual(os.environ.get("HF_ENDPOINT"), nm.HF_MIRROR)

    def test_env_vars_do_not_override_auto_mode_and_cache_reprobes(self):
        os.environ["HF_ENDPOINT"] = "https://stale-custom.example"
        os.environ["ANIMA_DOWNLOAD_SOURCE"] = "hf-mirror"
        calls = []

        def fake_probe(url, *, timeout=2.0, **kwargs):
            calls.append(url)
            return (url.startswith(nm.HF_OFFICIAL), 0.1)

        with patch.object(nm, "_probe_url", side_effect=fake_probe):
            first = nm.resolve_hf_endpoints()
            second = nm.resolve_hf_endpoints()
        self.assertEqual(first, [nm.HF_OFFICIAL, nm.HF_MIRROR])
        self.assertEqual(second, [nm.HF_OFFICIAL, nm.HF_MIRROR])
        self.assertEqual(len(calls), 2)
        self.assertEqual(os.environ.get("HF_ENDPOINT"), nm.HF_OFFICIAL)

        with patch.object(nm, "_probe_sources_concurrent", return_value={}) as probe:
            nm.resolve_download_sources(
                "circlestone-labs/Anima", "model.safetensors",
                ms_repo="circlestone-labs/Anima", expected_size=50_000_000,
            )
        probe.assert_called_once()

        nm.invalidate_hf_cache()
        with patch.object(
            nm,
            "_probe_url",
            side_effect=lambda url, **kw: (url.startswith(nm.HF_MIRROR), 0.05 if url.startswith(nm.HF_MIRROR) else 2.0),
        ):
            third = nm.resolve_hf_endpoints()
        self.assertEqual(third, [nm.HF_MIRROR, nm.HF_OFFICIAL])
        self.assertEqual(os.environ.get("HF_ENDPOINT"), nm.HF_MIRROR)

    def test_download_source_state_transitions_update_caches_and_hf_endpoint(self):
        # Seed caches in auto mode and confirm re-setting "auto" keeps caches intact.
        with patch.object(nm, "_probe_hf_endpoints", return_value=[nm.HF_OFFICIAL, nm.HF_MIRROR]):
            nm.resolve_hf_endpoints()
        with patch.object(
            nm, "_probe_sources_concurrent",
            side_effect=_make_speed_probe({"huggingface": 80.0, "modelscope": 15.0, "hf-mirror": 20.0}, size=50_000_000),
        ):
            nm.resolve_download_sources("circlestone-labs/Anima", "model.safetensors", ms_repo="circlestone-labs/Anima", expected_size=50_000_000)
        self.assertEqual(nm.set_download_source("auto"), "auto")
        self.assertIsNotNone(nm._hf_cache)
        self.assertIsNotNone(nm._cached_provider_order())

        # Explicit HF modes invalidate caches, set HF_ENDPOINT immediately, skip probing, and keep fallbacks.
        for raw, mode, exp_eps, exp_order in (
            ("hf-mirror", "hf-mirror", [nm.HF_MIRROR, nm.HF_OFFICIAL], ["hf-mirror", "modelscope", "huggingface"]),
            ("  HuggingFace ", "huggingface", [nm.HF_OFFICIAL, nm.HF_MIRROR], ["huggingface", "hf-mirror", "modelscope"]),
        ):
            with self.subTest(mode=mode):
                self.assertEqual(nm.set_download_source(raw), mode)
                self.assertEqual(nm.get_download_source(), mode)
                self.assertIsNone(nm._hf_cache)
                self.assertEqual(os.environ.get("HF_ENDPOINT"), exp_eps[0])
                with patch.object(nm, "_probe_url") as p_url, patch.object(nm, "_probe_sources_concurrent") as p_spd:
                    self.assertEqual(nm.resolve_hf_endpoints(), exp_eps)
                    ranked = nm.resolve_download_sources("circlestone-labs/Anima", "model.safetensors", ms_repo="circlestone-labs/Anima", expected_size=50_000_000)
                p_url.assert_not_called()
                p_spd.assert_not_called()
                self.assertEqual([s.provider for s in ranked], exp_order)
                # Switching back to auto clears stale HF_ENDPOINT and caches.
                self.assertEqual(nm.set_download_source("auto"), "auto")
                self.assertNotIn("HF_ENDPOINT", os.environ)
                self.assertIsNone(nm._hf_cache)

        # huggingface -> modelscope clears stale HF_OFFICIAL, skips speed probe, and probes HF endpoints for fallback.
        nm.set_download_source("huggingface")
        self.assertEqual(nm.set_download_source("modelscope"), "modelscope")
        self.assertNotIn("HF_ENDPOINT", os.environ)
        with patch.object(nm, "_probe_sources_concurrent") as p_spd:
            ranked = nm.resolve_download_sources("circlestone-labs/Anima", "model.safetensors", ms_repo="circlestone-labs/Anima", expected_size=50_000_000)
        p_spd.assert_not_called()
        self.assertEqual([s.provider for s in ranked], ["modelscope", "hf-mirror", "huggingface"])
        with patch.object(nm, "_probe_hf_endpoints", return_value=[nm.HF_MIRROR, nm.HF_OFFICIAL]) as p_hf:
            self.assertEqual(nm.resolve_hf_endpoints(), [nm.HF_MIRROR, nm.HF_OFFICIAL])
        p_hf.assert_called_once()
        self.assertEqual(os.environ.get("HF_ENDPOINT"), nm.HF_MIRROR)

        # Invalid/empty/None inputs normalize to "auto" and clear stale HF_ENDPOINT.
        for bad in ("bogus", None, ""):
            self.assertEqual(nm.set_download_source(bad), "auto")
        self.assertNotIn("HF_ENDPOINT", os.environ)

    def test_default_mirror_pools_exclude_aliyun_and_isolate_host_env(self):
        for url in (*nm.PYPI_MIRRORS, *nm.PYTORCH_MIRROR_BASES):
            self.assertNotIn("aliyun", url.lower())
        self.assertGreaterEqual(len(nm.PYPI_MIRRORS), 5)
        self.assertEqual(len(nm.PYTORCH_MIRROR_BASES), 2)

        dirty = {
            "PIP_INDEX_URL": "http://mirrors.aliyun.com/pypi/simple",
            "pip_extra_index_url": "http://pypi.douban.com/simple",
            "PIP_TRUSTED_HOST": "mirrors.aliyun.com",
            "PIP_CONFIG_FILE": "C:/Users/demo/pip/pip.ini",
            "PIP_NO_INDEX": "1",
            "UV_INDEX_URL": "https://mirrors.aliyun.com/pypi/simple",
            "UV_CONFIG_FILE": "/etc/uv.toml",
            "UV_OFFLINE": "1",
            "UV_INDEX_STRATEGY": "first-index",
            "HTTPS_PROXY": "http://127.0.0.1:7890",
            "KEEP_ME": "yes",
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp) / "pip_tmp"
            isolated = nm.build_isolated_pip_env(dirty, index_url="https://pypi.org/simple", tmp_root=tmp_root)
            self.assertEqual(isolated["PIP_CONFIG_FILE"], os.devnull)
            self.assertEqual(isolated["UV_NO_CONFIG"], "1")
            self.assertEqual(isolated["PIP_INDEX_URL"], "https://pypi.org/simple")
            self.assertEqual(isolated["HTTPS_PROXY"], "http://127.0.0.1:7890")
            self.assertEqual(isolated["KEEP_ME"], "yes")
            self.assertEqual(isolated["PIP_CACHE_DIR"], str(tmp_root / "pip"))
            self.assertEqual(isolated["UV_CACHE_DIR"], str(tmp_root / "uv"))
            self.assertEqual(isolated["UV_LINK_MODE"], "copy")
            self.assertEqual(isolated["TMP"], str(tmp_root / "tmp"))
            self.assertEqual(isolated["TEMP"], str(tmp_root / "tmp"))
            self.assertEqual(isolated["TMPDIR"], str(tmp_root / "tmp"))
            self.assertTrue((tmp_root / "pip").is_dir())
            for stripped in (
                "pip_extra_index_url", "PIP_TRUSTED_HOST", "PIP_NO_INDEX",
                "UV_INDEX_URL", "UV_CONFIG_FILE", "UV_OFFLINE", "UV_INDEX_STRATEGY",
            ):
                self.assertNotIn(stripped, isolated)
            nm.cleanup_install_tmp_dir(tmp_root)
            self.assertFalse(tmp_root.exists())

        sel_msg = nm.format_selected_source_message(
            "PyPI", nm.IndexCandidate("https://repo.huaweicloud.com/repository/pypi/simple", 35.0 * _MIB, reachable=True)
        )
        self.assertEqual(sel_msg.count("repo.huaweicloud.com"), 1)
        self.assertIn("35.0 MB/s", sel_msg)
        sw_msg = nm.format_switch_source_message("repo.huaweicloud.com", "pypi.org", 2, 3)
        self.assertEqual(sw_msg.count("repo.huaweicloud.com"), 1)
        self.assertIn("repo.huaweicloud.com -> pypi.org", sw_msg)

    def test_rank_index_candidates_prefers_fast_mirror_and_keeps_official_fallback(self):
        def _c(url, mbps, *, official=False, reachable=True):
            return nm.IndexCandidate(url, mbps * _MIB, is_official=official, reachable=reachable)

        # 1) Official 50 MB/s far faster than mirrors -> official wins.
        official_faster = nm.rank_index_candidates([
            _c(nm.PYPI_OFFICIAL, 50.0, official=True),
            _c(nm.PYPI_MIRRORS[0], 6.0),
            _c(nm.PYPI_MIRRORS[1], 2.0),
        ])
        self.assertEqual([c.url for c in official_faster], [nm.PYPI_OFFICIAL, nm.PYPI_MIRRORS[0], nm.PYPI_MIRRORS[1]])

        # 2) Fast mirror (>= 5 MB/s and >= 50% of official) wins; official stays 2nd fallback for sync lag.
        fast_mirror = nm.rank_index_candidates([
            _c(nm.PYPI_OFFICIAL, 15.0, official=True),
            _c(nm.PYPI_MIRRORS[0], 12.0),
            _c(nm.PYPI_MIRRORS[1], 10.0),
        ])
        self.assertEqual([c.url for c in fast_mirror], [nm.PYPI_MIRRORS[0], nm.PYPI_OFFICIAL, nm.PYPI_MIRRORS[1]])

        # 3) Official unreachable -> only reachable mirrors ranked by speed.
        mirror_only = nm.rank_index_candidates([
            _c(nm.PYPI_OFFICIAL, 0.0, official=True, reachable=False),
            _c(nm.PYPI_MIRRORS[0], 9.0),
            _c(nm.PYPI_MIRRORS[1], 17.0),
        ])
        self.assertEqual([c.url for c in mirror_only], [nm.PYPI_MIRRORS[1], nm.PYPI_MIRRORS[0]])

        # 4) Slow official (< 0.5 MB/s) + moderate mirrors (< 5 MB/s): fastest mirror 1st, runner-up 2nd, official 3rd.
        slow_official = nm.rank_index_candidates([
            _c(nm.PYPI_OFFICIAL, 0.2, official=True),
            _c(nm.PYPI_MIRRORS[0], 3.0),
            _c(nm.PYPI_MIRRORS[1], 2.0),
            _c(nm.PYPI_MIRRORS[2], 1.0),
        ])
        self.assertEqual(
            [c.url for c in slow_official[:3]],
            [nm.PYPI_MIRRORS[0], nm.PYPI_MIRRORS[1], nm.PYPI_OFFICIAL],
        )

        # 5) Offline / all unreachable -> empty list for immediate fast-fail.
        offline = nm.rank_index_candidates([
            _c(nm.PYPI_OFFICIAL, 0.0, official=True, reachable=False),
            _c(nm.PYPI_MIRRORS[0], 0.0, reachable=False),
        ])
        self.assertEqual(offline, [])

    def test_probe_pypi_and_pytorch_indexes_verify_versions_and_measure_wheel_speed(self):
        pip_html = '<a href="../../packages/pip-25.0-py3-none-any.whl">old</a><a href="../../packages/pip-26.3.1-py3-none-any.whl#sha256=abc">new</a>'
        seen_urls: list[str] = []

        def fake_speed(src, **_kw):
            seen_urls.append(src.url)
            return nm._SpeedProbeResult(True, 15.0 * _MIB, 0.2)

        with patch.object(nm, "_fetch_simple_html", return_value=(pip_html, "https://mirrors.cloud.tencent.com/pypi/simple/pip/")), \
             patch.object(nm, "_probe_source_speed", side_effect=fake_speed):
            cand = nm._probe_pypi_index("https://mirrors.cloud.tencent.com/pypi/simple", is_official=False)
        self.assertTrue(cand.reachable)
        self.assertAlmostEqual(cand.speed_bps, 15.0 * _MIB)
        self.assertEqual(seen_urls[0], "https://mirrors.cloud.tencent.com/pypi/packages/pip-26.3.1-py3-none-any.whl")

        # PyTorch probe verifies URL-encoded %2B versions and rejects lagging mirrors missing torchvision.
        torch_html = (
            '<a href="torch-2.12.1%2Bcu130-cp312-cp312-linux_x86_64.whl">linux</a>'
            '<a href="torch-2.12.1%2Bcu130-cp312-cp312-win_amd64.whl#sha256=xyz">win</a>'
        )
        tv_ok_html = '<a href="torchvision-0.27.1%2Bcu130-cp312-cp312-win_amd64.whl">ok</a>'
        tv_old_html = '<a href="torchvision-0.26.0%2Bcu130-cp312-cp312-win_amd64.whl">old</a>'

        def fake_fetch_ok(url, **_kw):
            if url.endswith("/torch/"):
                return torch_html, url
            return tv_ok_html, url

        def fake_fetch_lagging(url, **_kw):
            if url.endswith("/torch/"):
                return torch_html, url
            return tv_old_html, url

        seen_urls.clear()
        with patch.object(nm, "_fetch_simple_html", side_effect=fake_fetch_ok), \
             patch.object(nm, "_probe_source_speed", side_effect=fake_speed):
            ok_cand = nm._probe_pytorch_index(
                "https://mirrors.nju.edu.cn/pytorch/whl/cu130",
                is_official=False,
                required_packages=(("torch", "2.12.1+cu130"), ("torchvision", "0.27.1+cu130")),
            )
        self.assertTrue(ok_cand.reachable)
        self.assertIn("torch-2.12.1%2Bcu130", seen_urls[0])

        with patch.object(nm, "_fetch_simple_html", side_effect=fake_fetch_lagging), \
             patch.object(nm, "_probe_source_speed") as speed_mock:
            lag_cand = nm._probe_pytorch_index(
                "https://mirror.sjtu.edu.cn/pytorch-wheels/cu130",
                is_official=False,
                required_packages=(("torch", "2.12.1+cu130"), ("torchvision", "0.27.1+cu130")),
            )
        self.assertFalse(lag_cand.reachable)
        speed_mock.assert_not_called()

        # Cross-platform and cross-architecture wheel mismatches must be rejected.
        linux_links = [
            ("torch-2.12.1+cu130-cp312-cp312-manylinux_2_28_aarch64.whl", "https://m.invalid/arm64.whl"),
            ("torch-2.12.1+cu130-cp312-cp312-manylinux_2_28_x86_64.whl", "https://m.invalid/x86_64.whl"),
        ]
        self.assertIsNone(nm._match_wheel_for_version(linux_links, "torch", "2.12.1+cu130", platform_name="win32", machine="AMD64"))
        self.assertEqual(
            nm._match_wheel_for_version(linux_links, "torch", "2.12.1+cu130", platform_name="linux", machine="x86_64"),
            "https://m.invalid/x86_64.whl",
        )
        self.assertIsNone(
            nm._match_wheel_for_version([linux_links[0]], "torch", "2.12.1+cu130", platform_name="linux", machine="x86_64"),
        )
        self.assertEqual(
            nm._match_wheel_for_version(linux_links, "torch", "2.12.1+cu130", platform_name="linux", machine="aarch64"),
            "https://m.invalid/arm64.whl",
        )

    def test_pypi_and_pytorch_session_cache_and_socks_bypass(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "pip_cache.json"
            os.environ[nm.ENV_PIP_CACHE_FILE] = str(cache_file)

            def fake_pypi_probe(url, *, is_official, timeout=2.5):
                spd = 18.0 * _MIB if url == nm.PYPI_MIRRORS[0] else 10.0 * _MIB
                return nm.IndexCandidate(url, spd, is_official=is_official, reachable=True)

            with patch.object(nm, "_probe_pypi_index", side_effect=fake_pypi_probe) as probe:
                first = nm.resolve_pypi_sources()
                self.assertEqual(first[0].url, nm.PYPI_MIRRORS[0])
                self.assertTrue(cache_file.is_file())
                # Simulate a fresh child process by clearing in-memory cache only.
                with nm._pip_lock:
                    nm._index_sources_cache.clear()
                second = nm.resolve_pypi_sources()
                self.assertEqual([c.url for c in second], [c.url for c in first])
                self.assertEqual(probe.call_count, 1 + len(nm.PYPI_MIRRORS))

            nm.invalidate_pip_mirror_cache()
            self.assertFalse(cache_file.exists())

        # Pure SOCKS transport skips probing and uses official sources directly.
        os.environ["ALL_PROXY"] = "socks5h://127.0.0.1:7890"
        with patch.object(nm, "_probe_pypi_index") as p_pypi, patch.object(nm, "_probe_pytorch_index") as p_pt:
            py_res = nm.resolve_pypi_sources()
            pt_res = nm.resolve_pytorch_sources("cu130", required_packages=(("torch", "2.12.1+cu130"),))
        p_pypi.assert_not_called()
        p_pt.assert_not_called()
        self.assertEqual(py_res[0].url, nm.PYPI_OFFICIAL)
        self.assertTrue(py_res[0].probe_skipped)
        self.assertEqual(pt_res[0].url, "https://download.pytorch.org/whl/cu130")
        self.assertTrue(pt_res[0].probe_skipped)

    def test_web_ui_pip_install_failover_and_host_isolation(self):
        from backend.server.routes import environment as route

        cands = [
            nm.IndexCandidate(nm.PYPI_MIRRORS[0], 18.0 * _MIB, is_official=False, reachable=True),
            nm.IndexCandidate(nm.PYPI_OFFICIAL, 12.0 * _MIB, is_official=True, reachable=True),
            nm.IndexCandidate(nm.PYPI_MIRRORS[1], 10.0 * _MIB, is_official=False, reachable=True),
        ]
        seen_envs: list[dict[str, str]] = []

        def fake_exec(cmd, *, env, emit=None, **_kw):
            seen_envs.append(dict(env))
            return (0 if len(seen_envs) == 2 else 1), "timed out"

        with patch.dict(os.environ, {"PIP_INDEX_URL": "http://mirrors.aliyun.com/pypi/simple"}, clear=False), \
             patch.object(pr, "get_cached_pypi_sources", return_value=None), \
             patch.object(pr, "resolve_pypi_sources", return_value=cands), \
             patch.object(pr, "_exec_command", side_effect=fake_exec):
            code = route._pip_install(Mock(), ["pip", "install", "example"])
        self.assertEqual(code, 0)
        self.assertEqual([e.get("PIP_INDEX_URL") for e in seen_envs], [nm.PYPI_MIRRORS[0], nm.PYPI_OFFICIAL])
        self.assertTrue(all(e.get("PIP_CONFIG_FILE") == os.devnull for e in seen_envs))

    def test_probe_url_rejects_html_and_wrong_prefix_accepts_json_byte(self):
        cases = [
            ("html", 200, {"Content-Type": "text/html; charset=utf-8"}, b"<html>blocked</html>", False),
            ("wrong_prefix", 200, {"Content-Type": "text/plain"}, b"not-json", False),
            ("json_byte", 206, {"Content-Type": "text/plain; charset=utf-8"}, b"{", True),
        ]
        for label, status, headers, body, expected_ok in cases:
            with self.subTest(case=label), patch.object(nm.urllib.request, "urlopen", return_value=_FakeHTTPResponse(status, headers, body)):
                ok, _ = nm._probe_url("https://hf-mirror.com/gpt2/resolve/main/config.json", expect_prefix=b"{", reject_html=True)
                self.assertEqual(ok, expected_ok)

    def test_probe_source_speed_warmup_excludes_handshake_rtt_and_records_range_support(self):
        payload = b"x" * nm.SPEED_PROBE_BYTES
        clock = [100.0]

        def fake_open(req, *, timeout=None):
            clock[0] += 0.80  # DNS + TLS + 302 redirect + CDN TLS + TTFB
            return _FakeHTTPResponse(
                206,
                {"Content-Type": "application/octet-stream", "Content-Range": f"bytes 0-{nm.SPEED_PROBE_BYTES - 1}/4000000000"},
                payload,
                # 64 KiB per chunk: 4 warm-up chunks + 60 timed chunks (3840 KiB) at 0.001s/chunk => 64 MiB/s
                chunk_hook=lambda n, pos: clock.__setitem__(0, clock[0] + (0.02 if pos == 0 else 0.001)),
            )

        src = nm.DownloadSource("https://modelscope.cn/models/a/b/resolve/master/m.bin", "modelscope")
        with patch.object(nm.time, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(nm.urllib.request, "urlopen", side_effect=fake_open):
            res = nm._probe_source_speed(src)

        self.assertTrue(res.ok)
        self.assertTrue(res.range_supported)
        self.assertEqual(res.total_size, 4_000_000_000)
        timed_bytes = nm.SPEED_PROBE_BYTES - nm.SPEED_PROBE_WARMUP_BYTES
        self.assertAlmostEqual(res.speed_bps, timed_bytes / 0.06, delta=2 * _MIB)

    def test_probe_source_speed_short_timed_window_falls_back_to_total_elapsed(self):
        src = nm.DownloadSource("https://hf-mirror.com/a/b/resolve/main/m.bin", "hf-mirror")
        cases = (
            ("tiny_tail_bytes", 16 * 1024, 0.40, 0.40, 0.001),
            ("sub_5ms_burst", 512 * 1024, 0.50, 0.05, 0.0002),
        )
        for label, tail_bytes, open_dt, warm_dt, tail_dt in cases:
            with self.subTest(case=label):
                size = nm.SPEED_PROBE_WARMUP_BYTES + tail_bytes
                clock = [200.0]

                def fake_open(req, *, timeout=None, sz=size, odt=open_dt, wdt=warm_dt, tdt=tail_dt, clk=clock):
                    clk[0] += odt
                    return _FakeHTTPResponse(
                        206, {"Content-Range": f"bytes 0-{sz - 1}/100000000"}, b"a" * sz,
                        chunk_hook=lambda _n, pos: clk.__setitem__(0, clk[0] + (wdt if pos < nm.SPEED_PROBE_WARMUP_BYTES else tdt)),
                    )

                with patch.object(nm.time, "monotonic", side_effect=lambda clk=clock: clk[0]), \
                     patch.object(nm.urllib.request, "urlopen", side_effect=fake_open):
                    res = nm._probe_source_speed(src, timeout=3.0)
                self.assertTrue(res.ok)
                self.assertAlmostEqual(res.speed_bps, size / res.elapsed, delta=1024.0)

    def test_probe_source_speed_http200_range_false_html_rejected_and_small_fallback(self):
        src = nm.DownloadSource("https://example.invalid/large.bin", "direct")
        with patch.object(
            nm.urllib.request, "urlopen",
            return_value=_FakeHTTPResponse(200, {"Content-Type": "application/octet-stream", "Content-Length": "200000000"}, b"a" * 16384),
        ):
            res = nm._probe_source_speed(src)
        self.assertTrue(res.ok)
        self.assertFalse(res.range_supported)
        self.assertEqual(res.total_size, 200_000_000)
        self.assertGreater(res.speed_bps, 0.0)

        with patch.object(
            nm.urllib.request, "urlopen",
            return_value=_FakeHTTPResponse(200, {"Content-Type": "text/html; charset=utf-8"}, b"<html>login</html>"),
        ):
            self.assertFalse(nm._probe_source_speed(src).ok)

    def test_probe_source_speed_is_strictly_anonymous_even_with_tokens_in_env(self):
        os.environ["HF_TOKEN"] = "hf_secret"
        os.environ["HUGGING_FACE_HUB_TOKEN"] = "hf_hub_secret"
        os.environ["MODELSCOPE_API_KEY"] = "ms_secret"
        os.environ["MODELSCOPE_SDK_TOKEN"] = "ms_sdk_secret"
        seen_auth: list[str | None] = []

        def fake_open(req, *, timeout=None):
            seen_auth.append(req.get_header("Authorization"))
            return _FakeHTTPResponse(206, {"Content-Range": "bytes 0-15/16"}, b"0" * 16)

        sources = [
            nm.DownloadSource("https://huggingface.co/a/b/resolve/main/f", "huggingface"),
            nm.DownloadSource("https://hf-mirror.com/a/b/resolve/main/f", "hf-mirror"),
            nm.DownloadSource("https://modelscope.cn/models/a/b/resolve/master/f", "modelscope"),
            nm.DownloadSource("https://github.com/org/repo/releases/download/v1/f", "direct"),
        ]
        with patch.object(nm.urllib.request, "urlopen", side_effect=fake_open):
            for s in sources:
                self.assertTrue(nm._probe_source_speed(s).ok)

        self.assertEqual(seen_auth, [None, None, None, None])

    def test_hf_endpoints_latency_probe_unbiased(self):
        cases = [
            ("overseas_official_faster", (True, 0.04), (True, 0.18), [nm.HF_OFFICIAL, nm.HF_MIRROR]),
            ("tie_within_margin_prefers_official", (True, 0.12), (True, 0.10), [nm.HF_OFFICIAL, nm.HF_MIRROR]),
            ("mirror_clearly_faster", (True, 0.25), (True, 0.10), [nm.HF_MIRROR, nm.HF_OFFICIAL]),
            ("official_blocked_mirror_ok", (False, 2.0), (True, 0.15), [nm.HF_MIRROR, nm.HF_OFFICIAL]),
            ("mirror_blocked_official_ok", (True, 0.20), (False, 2.0), [nm.HF_OFFICIAL, nm.HF_MIRROR]),
            ("both_fail_clean_fallback", (False, 2.0), (False, 2.0), [nm.HF_OFFICIAL, nm.HF_MIRROR]),
        ]
        for label, off_res, mir_res, expected in cases:
            with self.subTest(case=label):
                nm.invalidate_hf_cache()
                with patch.object(
                    nm, "_probe_url",
                    side_effect=lambda u, *, timeout=2.0, o=off_res, m=mir_res, **kw: m if u.startswith(nm.HF_MIRROR) else o,
                ):
                    self.assertEqual(nm.resolve_hf_endpoints(), expected)

    def test_speed_probe_ranks_strictly_by_measured_throughput(self):
        cases = [
            ("colab_overseas_hf_wins", {"huggingface": 80.0, "modelscope": 15.0, "hf-mirror": 20.0}, 4_000_000_000, ["huggingface", "hf-mirror", "modelscope"]),
            ("hf_slightly_faster_still_wins", {"huggingface": 14.0, "modelscope": 12.0, "hf-mirror": 8.0}, 100_000_000, ["huggingface", "modelscope", "hf-mirror"]),
            ("domestic_no_proxy_modelscope_wins", {"modelscope": 25.0, "hf-mirror": 12.0}, 100_000_000, ["modelscope", "hf-mirror", "huggingface"]),
            ("domestic_no_proxy_hfmirror_wins", {"modelscope": 10.0, "hf-mirror": 30.0}, 100_000_000, ["hf-mirror", "modelscope", "huggingface"]),
            ("tie_breaks_by_original_order", {"huggingface": 20.0, "modelscope": 20.0, "hf-mirror": 20.0}, 100_000_000, ["huggingface", "modelscope", "hf-mirror"]),
        ]
        for label, speeds_mib, size, expected_order in cases:
            with self.subTest(case=label):
                nm.invalidate_hf_cache()
                with patch.object(nm, "_probe_sources_concurrent", side_effect=_make_speed_probe(speeds_mib, size=size)):
                    ranked = nm.resolve_download_sources(
                        "circlestone-labs/Anima", "model.safetensors",
                        ms_repo="circlestone-labs/Anima", expected_size=size,
                    )
                self.assertEqual([s.provider for s in ranked], expected_order)
                self.assertEqual(ranked[0].probed_total, size)
                self.assertTrue(ranked[0].range_supported)

    def test_provider_order_cache_merges_cleanly_and_ignores_direct_and_tiny(self):
        # 1) HF-only probe where hf-mirror beats huggingface ranks hf-mirror first without polluting with direct.
        with patch.object(
            nm, "_probe_sources_concurrent",
            side_effect=_make_speed_probe({"direct": 30.0, "hf-mirror": 15.0, "huggingface": 8.0}, size=200_000_000),
        ):
            nm.resolve_download_sources(
                "SmilingWolf/wd-eva02-large-tagger-v3", "model.onnx",
                extra_urls=("https://github.com/org/repo/releases/download/v1/model.onnx",),
                expected_size=200_000_000,
            )
            small = nm.resolve_download_sources(
                "pixai-labs/pixai-tagger-v1.0", "config.json",
                ms_repo="pixai-labs/pixai-tagger-v1.0", expected_size=1024,
            )

        cached = nm._cached_provider_order()
        self.assertEqual(cached, ["hf-mirror", "modelscope", "huggingface"])
        self.assertNotIn("direct", cached)
        self.assertEqual([s.provider for s in small], ["hf-mirror", "modelscope", "huggingface"])

        # 2) HF-only probe where huggingface beats hf-mirror puts huggingface first.
        nm.invalidate_hf_cache()
        with patch.object(
            nm, "_probe_sources_concurrent",
            side_effect=_make_speed_probe({"hf-mirror": 2.0, "huggingface": 35.0}, size=200_000_000),
        ):
            nm.resolve_download_sources(
                "SmilingWolf/wd-eva02-large-tagger-v3", "model.onnx", expected_size=200_000_000,
            )
            upstream_small = nm.resolve_download_sources(
                "pixai-labs/pixai-tagger-v1.0", "config.json",
                ms_repo="pixai-labs/pixai-tagger-v1.0", expected_size=1024,
            )
        self.assertEqual(nm._cached_provider_order(), ["huggingface", "modelscope", "hf-mirror"])
        self.assertEqual([s.provider for s in upstream_small], ["huggingface", "modelscope", "hf-mirror"])

        # 3) Already-observed modelscope winner is preserved across a subsequent HF-only probe.
        nm.invalidate_hf_cache()
        with patch.object(
            nm, "_probe_sources_concurrent",
            side_effect=_make_speed_probe({"modelscope": 40.0, "hf-mirror": 15.0, "huggingface": 5.0}, size=200_000_000),
        ):
            nm.resolve_download_sources(
                "circlestone-labs/Anima", "model.safetensors",
                ms_repo="circlestone-labs/Anima", expected_size=200_000_000,
            )
        with patch.object(
            nm, "_probe_sources_concurrent",
            side_effect=_make_speed_probe({"hf-mirror": 15.0, "huggingface": 5.0}, size=200_000_000),
        ):
            nm.resolve_download_sources(
                "SmilingWolf/wd-eva02-large-tagger-v3", "model.onnx", expected_size=200_000_000,
            )
        self.assertEqual(nm._cached_provider_order(), ["modelscope", "hf-mirror", "huggingface"])

        # 4) Tiny unknown-size file (< LARGE_FILE_PROBE_THRESHOLD) must not poison cache.
        nm.invalidate_hf_cache()
        with patch.object(
            nm, "_probe_sources_concurrent",
            side_effect=_make_speed_probe({"huggingface": 50.0, "hf-mirror": 0.001, "modelscope": 0.001}, size=2048),
        ):
            nm.resolve_download_sources(
                "pixai-labs/pixai-tagger-v1.0", "config.json",
                ms_repo="pixai-labs/pixai-tagger-v1.0", expected_size=None,
            )
        self.assertIsNone(nm._cached_provider_order())

    def test_invalidation_during_inflight_probe_blocks_stale_cache_write(self):
        probe_fn = _make_speed_probe(
            {"modelscope": 20.0, "hf-mirror": 20.0, "huggingface": 20.0},
            size=50_000_000, hook=nm.invalidate_hf_cache,
        )
        with patch.object(nm, "_probe_sources_concurrent", side_effect=probe_fn):
            nm.resolve_download_sources(
                "circlestone-labs/Anima", "model.safetensors",
                ms_repo="circlestone-labs/Anima", expected_size=50_000_000,
            )
        self.assertIsNone(nm._cached_provider_order())

    def test_stale_resolve_hf_endpoints_does_not_mutate_env_after_invalidation(self):
        def fake_probe_endpoints():
            nm.invalidate_hf_cache()
            return [nm.HF_OFFICIAL, nm.HF_MIRROR]

        with patch.object(nm, "_probe_hf_endpoints", side_effect=fake_probe_endpoints):
            eps = nm.resolve_hf_endpoints()

        self.assertEqual(eps, [nm.HF_OFFICIAL, nm.HF_MIRROR])
        self.assertNotIn("HF_ENDPOINT", os.environ)

        with patch.object(nm, "_probe_hf_endpoints", return_value=[nm.HF_MIRROR, nm.HF_OFFICIAL]) as probe:
            fresh = nm.resolve_hf_endpoints()
        probe.assert_called_once()
        self.assertEqual(fresh, [nm.HF_MIRROR, nm.HF_OFFICIAL])
        self.assertEqual(os.environ.get("HF_ENDPOINT"), nm.HF_MIRROR)

    def test_small_file_reuses_cached_provider_order_without_speed_probe(self):
        probe_fn = _make_speed_probe({"modelscope": 20.0, "hf-mirror": 10.0, "huggingface": 10.0}, size=50_000_000)
        with patch.object(nm, "_probe_sources_concurrent", side_effect=probe_fn) as probe:
            nm.resolve_download_sources(
                "pixai-labs/pixai-tagger-v1.0", "model.safetensors",
                ms_repo="pixai-labs/pixai-tagger-v1.0", expected_size=50_000_000,
            )
            small = nm.resolve_download_sources(
                "pixai-labs/pixai-tagger-v1.0", "config.json",
                ms_repo="pixai-labs/pixai-tagger-v1.0", expected_size=693_918,
            )

        probe.assert_called_once()
        self.assertEqual(small[0].provider, "modelscope")

    def test_socks_env_precedence_for_https_probing(self):
        # HTTP https_proxy takes precedence over SOCKS all_proxy for HTTPS requests: probing stays enabled.
        os.environ["http_proxy"] = "http://127.0.0.1:7890"
        os.environ["https_proxy"] = "http://127.0.0.1:7890"
        os.environ["all_proxy"] = "socks5://127.0.0.1:7890"
        self.assertFalse(nm._has_socks_proxy())
        with patch.object(nm, "_probe_sources_concurrent", return_value={}) as p_spd:
            nm.resolve_download_sources(
                "circlestone-labs/Anima", "model.safetensors",
                ms_repo="circlestone-labs/Anima", expected_size=4_000_000_000,
            )
        p_spd.assert_called_once()

        # Pure SOCKS via all_proxy (no HTTPS_PROXY/https_proxy) disables urllib probing and uses neutral order.
        os.environ.pop("https_proxy")
        os.environ["all_proxy"] = "socks5h://127.0.0.1:7890"
        self.assertTrue(nm._has_socks_proxy())
        with patch.object(nm, "_probe_sources_concurrent") as p_spd, patch.object(nm, "_probe_url") as p_url:
            eps = nm.resolve_hf_endpoints()
            ranked = nm.resolve_download_sources(
                "circlestone-labs/Anima", "model.safetensors",
                ms_repo="circlestone-labs/Anima", expected_size=4_000_000_000,
            )
        p_spd.assert_not_called()
        p_url.assert_not_called()
        self.assertEqual(eps, [nm.HF_OFFICIAL, nm.HF_MIRROR])
        self.assertNotIn("HF_ENDPOINT", os.environ)
        self.assertIsNone(nm._hf_cache)
        self.assertEqual([s.provider for s in ranked], ["huggingface", "modelscope", "hf-mirror"])

        # Explicit HTTPS_PROXY=socks5://... also disables probing.
        os.environ.pop("all_proxy")
        os.environ["HTTPS_PROXY"] = "socks5://127.0.0.1:1080"
        self.assertTrue(nm._has_socks_proxy())

    def test_wheel_download_sources_and_classify_url_provider(self):
        with patch.object(nm, "_probe_url", side_effect=lambda u, **kw: (u.startswith(nm.HF_MIRROR), 0.1)):
            sources = nm.wheel_download_sources(_WHEEL_ENTRY, probe_speed=False)
        self.assertEqual([s.provider for s in sources], ["hf-mirror", "modelscope", "huggingface", "direct"])
        self.assertIn("/datasets/org/wheels/resolve/main/flash_attn.whl", sources[0].url)
        self.assertIn("/datasets/org/wheels/resolve/master/flash_attn.whl", sources[1].url)

        nm.invalidate_hf_cache()
        with patch.object(nm, "_probe_url", side_effect=lambda u, **kw: (u.startswith(nm.HF_OFFICIAL), 0.05)):
            official_sources = nm.wheel_download_sources(_WHEEL_ENTRY, probe_speed=False)
        self.assertEqual([s.provider for s in official_sources], ["huggingface", "modelscope", "hf-mirror", "direct"])

        self.assertEqual(nm.classify_url_provider("https://cdn.modelscope.ai/a"), "modelscope")
        self.assertEqual(nm.classify_url_provider("https://hf-mirror.internal:8443/a/b"), "direct")
        self.assertEqual(nm.classify_url_provider("https://files.pythonhosted.org/x.whl"), "direct")

    def test_probe_source_speed_enforces_wall_clock_deadline_with_read1_on_trickling_link(self):
        clock = [50.0]
        timeouts_seen: list[float] = []

        class _TricklingResp(_FakeHTTPResponse):
            def __init__(self):
                # Mixed-case "Bytes" also verifies case-insensitive Content-Range parsing.
                super().__init__(206, {"Content-Range": f"Bytes 0-{nm.SPEED_PROBE_BYTES - 1}/100000000"}, b"z" * nm.SPEED_PROBE_BYTES)
                sock = Mock()
                sock.settimeout.side_effect = lambda t: timeouts_seen.append(t)
                self.fp = Mock(raw=Mock(_sock=sock))

            def read(self, n=-1):
                raise AssertionError("Speed probe must prefer read1() over blocking read()")

            def read1(self, n=-1):
                clock[0] += 0.5
                return super().read(min(n, 4096) if n > 0 else 4096)

        src = nm.DownloadSource("https://hf-mirror.com/a/b/resolve/main/m.bin", "hf-mirror")
        with patch.object(nm.time, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(nm.urllib.request, "urlopen", return_value=_TricklingResp()):
            res = nm._probe_source_speed(src, timeout=2.0)

        self.assertTrue(res.ok)
        self.assertTrue(res.range_supported)
        self.assertEqual(res.total_size, 100_000_000)
        self.assertEqual(len(timeouts_seen), 4)
        self.assertLess(timeouts_seen[-1], timeouts_seen[0])
        self.assertAlmostEqual(res.speed_bps, (4 * 4096) / 2.0, delta=64.0)

    def test_all_fail_probe_preserves_order_and_leaves_cache_empty(self):
        with patch.object(nm, "_probe_sources_concurrent", return_value={}):
            ranked = nm.resolve_download_sources(
                "circlestone-labs/Anima", "model.safetensors",
                ms_repo="circlestone-labs/Anima", expected_size=100_000_000,
            )
        self.assertEqual([s.provider for s in ranked], ["huggingface", "modelscope", "hf-mirror"])
        self.assertIsNone(nm._cached_provider_order())

    def test_resolve_hf_endpoints_cache_hit_syncs_env_and_mode_switch_wins_race(self):
        with patch.object(nm, "_probe_hf_endpoints", return_value=[nm.HF_MIRROR, nm.HF_OFFICIAL]) as probe:
            self.assertEqual(nm.resolve_hf_endpoints(), [nm.HF_MIRROR, nm.HF_OFFICIAL])
            os.environ.pop("HF_ENDPOINT", None)
            self.assertEqual(nm.resolve_hf_endpoints(), [nm.HF_MIRROR, nm.HF_OFFICIAL])
        probe.assert_called_once()
        self.assertEqual(os.environ.get("HF_ENDPOINT"), nm.HF_MIRROR)

        # Switching to an explicit HF mode mid-probe must return the explicit endpoint without caching stale probe.
        nm.invalidate_hf_cache()
        def switch_mid_probe():
            nm.set_download_source("hf-mirror")
            return [nm.HF_OFFICIAL, nm.HF_MIRROR]

        with patch.object(nm, "_probe_hf_endpoints", side_effect=switch_mid_probe):
            self.assertEqual(nm.resolve_hf_endpoints(), [nm.HF_MIRROR, nm.HF_OFFICIAL])
        self.assertIsNone(nm._hf_cache)
        self.assertEqual(os.environ.get("HF_ENDPOINT"), nm.HF_MIRROR)

    def test_apply_hf_endpoint_env_recovers_after_source_switch_invalidation_and_respects_socks(self):
        # Switching auto -> modelscope clears HF_ENDPOINT; apply_hf_endpoint_env re-probes once and caches.
        with patch.object(nm, "_probe_hf_endpoints", return_value=[nm.HF_MIRROR, nm.HF_OFFICIAL]) as probe:
            nm.warm_up_hf_endpoint()
            nm.set_download_source("modelscope")
            self.assertNotIn("HF_ENDPOINT", os.environ)
            env1 = nm.apply_hf_endpoint_env({"FOO": "1"})
            env2 = nm.apply_hf_endpoint_env({"FOO": "2"})
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(env1, {"FOO": "1", "HF_ENDPOINT": nm.HF_MIRROR})
        self.assertEqual(env2, {"FOO": "2", "HF_ENDPOINT": nm.HF_MIRROR})
        self.assertEqual(os.environ.get("HF_ENDPOINT"), nm.HF_MIRROR)

        # After invalidate_hf_cache(), stale HF_ENDPOINT in env must be refreshed rather than skipped.
        nm.invalidate_hf_cache()
        with patch.object(nm, "_probe_hf_endpoints", return_value=[nm.HF_OFFICIAL, nm.HF_MIRROR]) as probe:
            refreshed = nm.apply_hf_endpoint_env({"HF_ENDPOINT": nm.HF_MIRROR})
        probe.assert_called_once()
        self.assertEqual(refreshed["HF_ENDPOINT"], nm.HF_OFFICIAL)

        # Pure SOCKS in custom env or process env leaves target untouched in auto/modelscope,
        # while explicit HF mode still applies the pinned endpoint.
        nm.set_download_source("auto")
        with patch.object(nm, "_probe_hf_endpoints") as probe:
            socks_custom = nm.apply_hf_endpoint_env({"ALL_PROXY": "socks5h://127.0.0.1:7890"})
            self.assertNotIn("HF_ENDPOINT", socks_custom)
            with patch.dict(os.environ, {"ALL_PROXY": "socks5h://127.0.0.1:7890"}, clear=False):
                socks_proc = nm.apply_hf_endpoint_env({"BAR": "1"})
                self.assertNotIn("HF_ENDPOINT", socks_proc)
                nm.set_download_source("hf-mirror")
                explicit_socks = nm.apply_hf_endpoint_env({"BAR": "1"})
                self.assertEqual(explicit_socks["HF_ENDPOINT"], nm.HF_MIRROR)
        probe.assert_not_called()

        # Unexpected probe failure falls back cleanly without breaking child launch.
        nm.set_download_source("auto")
        with patch.object(nm, "resolve_hf_endpoints", side_effect=RuntimeError("boom")):
            self.assertEqual(nm.apply_hf_endpoint_env({"KEEP": "yes"}), {"KEEP": "yes"})


if __name__ == "__main__":
    unittest.main()
