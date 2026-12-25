"""Tests for automatic network endpoint detection, speed probing, and mirror fallback."""
from contextlib import nullcontext
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import network_mirror as nm
from tools.pip_index_config import read_indexes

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
            "PIP_TRUSTED_HOST", "ANIMA_AUTO_PIP_INDEX_URL",
            "ANIMA_DOWNLOAD_SOURCE", "ANIMA_AUTO_HF_ENDPOINT",
            "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "MODELSCOPE_API_KEY", "MODELSCOPE_SDK_TOKEN",
            *_PROXY_ENV_KEYS,
        ):
            os.environ.pop(key, None)
        nm._pip_config_checked = False
        nm._pip_mirror_probed = False
        nm.set_download_source("auto")
        nm.invalidate_hf_cache()

    def tearDown(self):
        nm._pip_config_checked = False
        nm._pip_mirror_probed = False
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

    def test_pip_auto_selection_preserves_effective_install_config(self):
        from pip._internal.configuration import kinds

        with tempfile.TemporaryDirectory() as tmp:
            system = Path(tmp) / "system.ini"
            custom = Path(tmp) / "custom.ini"
            system.write_text("[global]\nindex-url=https://system.invalid/simple\n", encoding="utf-8")
            custom.write_text("[global]\nindex-url=https://custom.invalid/simple\n"
                              "[install]\nindex-url=https://install.invalid/simple\n", encoding="utf-8")
            files = {kinds.GLOBAL: [str(system)], kinds.USER: [], kinds.SITE: []}
            os.environ.pop("PIP_CONFIG_FILE", None)
            with patch("pip._internal.configuration.get_configuration_files", return_value=files), \
                 patch.object(nm, "_probe_many") as probe:
                self.assertEqual(read_indexes()["global.index-url"], "https://system.invalid/simple")
                self.assertIsNone(nm.select_pip_index())
                child_env = {**os.environ, "PIP_CONFIG_FILE": str(custom)}
                self.assertIsNone(nm.select_pip_index(env=child_env))
                os.environ["PIP_CONFIG_FILE"] = str(custom)
                self.assertEqual(read_indexes()["global.index-url"], "https://install.invalid/simple")
                self.assertIsNone(nm.select_pip_index())
                os.environ["PIP_INDEX_URL"] = "https://environment.invalid/simple"
                self.assertEqual(read_indexes()["global.index-url"], os.environ["PIP_INDEX_URL"])
                probe.assert_not_called()

    def test_offline_install_skips_probes_with_pip_precedence(self):
        from pip._internal.configuration import kinds

        with tempfile.TemporaryDirectory() as tmp:
            ini = Path(tmp) / "pip.ini"
            ini.write_text("[global]\nno-index=false\n[install]\nno-index=yes\nfind-links=" + tmp, encoding="utf-8")
            files = {kinds.GLOBAL: [], kinds.USER: [], kinds.SITE: []}
            env = {k: v for k, v in os.environ.items() if not k.startswith("PIP_")}
            with patch.dict(os.environ, env, clear=True), \
                 patch("pip._internal.configuration.get_configuration_files", return_value=files), \
                 patch.object(nm, "_probe_many", return_value={}) as probe:
                os.environ["PIP_CONFIG_FILE"] = str(ini)
                nm.select_pip_index()
                nm.select_pip_index(env={**os.environ, "PIP_FIND_LINKS": tmp})
                os.environ.update(PIP_CONFIG_FILE=os.devnull, PIP_NO_INDEX="on")
                nm.select_pip_index()
                probe.assert_not_called()
                os.environ.update(PIP_CONFIG_FILE=str(ini), PIP_NO_INDEX="0")
                nm.select_pip_index()
                probe.assert_called_once()

    def test_install_retry_only_falls_back_for_auto_selected_mirrors(self):
        from backend.server.routes import environment as route

        mirror = nm.PYPI_MIRRORS[0]
        manual = "https://custom.invalid/simple"
        for env, selected, flags, expected in (
            ({}, mirror, [], [mirror, None, None]),
            ({"PIP_INDEX_URL": mirror, "ANIMA_AUTO_PIP_INDEX_URL": mirror}, None, [], [mirror, None, None]),
            ({"PIP_INDEX_URL": manual}, None, [], [manual] * 3),
            ({"PIP_INDEX_URL": manual, "ANIMA_AUTO_PIP_INDEX_URL": mirror}, None, [], [manual] * 3),
            ({}, None, ["--index-url", manual], [None] * 3),
            ({}, None, ["--pypi-url", manual], [None] * 3),
            ({"PIP_NO_INDEX": "1"}, None, ["--no-index"], [None] * 3),
        ):
            with self.subTest(env=env, flags=flags):
                attempts = []

                def fake_pip(cmd, *, env, **kwargs):
                    attempts.append(env.get("PIP_INDEX_URL"))
                    return nullcontext(Mock(stdout=[], returncode=0 if len(attempts) == 3 else 1))

                with patch.dict(os.environ, {"PIP_CONFIG_FILE": os.devnull, **env}, clear=True), \
                     patch.object(route.time, "sleep"), patch.object(route.subprocess, "Popen", side_effect=fake_pip), \
                     patch.object(nm, "select_pip_index", return_value=selected) as select:
                    self.assertEqual(route._pip_install(Mock(), ["pip", "install", *flags, "example"]), 0)
                    self.assertEqual(attempts, expected)
                    if flags:
                        select.assert_not_called()

    def test_upgrade_http_pip_mirror_env_handles_ini_multi_url_and_avoids_extra_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            ini = Path(tmp) / "pip.ini"
            ini.write_text(
                "[global]\n"
                "index-url = http://mirrors.aliyun.com/pypi/simple\n"
                "extra-index-url =\n"
                "    HTTP://pypi.douban.com:8080/simple\n"
                "    https://download.pytorch.org/whl/cu130\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"PIP_CONFIG_FILE": str(ini), "PIP_TRUSTED_HOST": "existing.local"}, clear=False), \
                 patch.object(nm.subprocess, "check_output", side_effect=AssertionError("unexpected subprocess")):
                # Non-pip env additions (as in Web UI _pip_install) must stay in-process.
                child_env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
                upgraded, hosts = nm.upgrade_http_pip_mirror_env(child_env)
                self.assertEqual(upgraded["PIP_INDEX_URL"], "https://mirrors.aliyun.com/pypi/simple")
                self.assertEqual(
                    upgraded["PIP_EXTRA_INDEX_URL"],
                    "https://pypi.douban.com:8080/simple https://download.pytorch.org/whl/cu130",
                )
                self.assertEqual(hosts, ["mirrors.aliyun.com", "pypi.douban.com"])
                self.assertEqual(upgraded["PIP_TRUSTED_HOST"], "existing.local mirrors.aliyun.com pypi.douban.com")

                # Explicit index flag upgrades only extra-index-url, not index-url.
                extra_only, extra_hosts = nm.upgrade_http_pip_mirror_env(child_env, include_index_url=False)
                self.assertNotIn("PIP_INDEX_URL", extra_only)
                self.assertEqual(extra_hosts, ["pypi.douban.com"])
                self.assertEqual(extra_only["PIP_TRUSTED_HOST"], "existing.local pypi.douban.com")

            # no-index skips upgrades completely.
            offline = Path(tmp) / "offline.ini"
            offline.write_text("[global]\nno-index = true\nindex-url = http://mirrors.aliyun.com/pypi/simple\n", encoding="utf-8")
            with patch.dict(os.environ, {"PIP_CONFIG_FILE": str(offline)}, clear=False):
                same, no_hosts = nm.upgrade_http_pip_mirror_env()
                self.assertNotIn("PIP_INDEX_URL", same)
                self.assertEqual(no_hosts, [])

    def test_ensure_pip_mirror_env_upgrades_http_separates_probe_memo_and_cli_pip_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            ini = Path(tmp) / "pip.ini"
            ini.write_text("[global]\nindex-url = http://mirrors.aliyun.com/pypi/simple\n", encoding="utf-8")
            with patch.dict(os.environ, {"PIP_CONFIG_FILE": str(ini)}, clear=False), \
                 patch.object(nm, "_probe_many") as probe:
                nm.ensure_pip_mirror_env()
                self.assertEqual(os.environ.get("PIP_INDEX_URL"), "https://mirrors.aliyun.com/pypi/simple")
                self.assertEqual(os.environ.get("PIP_TRUSTED_HOST"), "mirrors.aliyun.com")
                self.assertNotIn("ANIMA_AUTO_PIP_INDEX_URL", os.environ)
                probe.assert_not_called()

            # probe_mirror=False must not block a subsequent probe_mirror=True when no index is configured.
            nm._pip_config_checked = False
            nm._pip_mirror_probed = False
            with patch.dict(os.environ, {"PIP_CONFIG_FILE": os.devnull}, clear=True), \
                 patch.object(nm, "select_pip_index", return_value=nm.PYPI_MIRRORS[0]) as select:
                nm.ensure_pip_mirror_env(probe_mirror=False)
                select.assert_not_called()
                nm.ensure_pip_mirror_env(probe_mirror=True)
                nm.ensure_pip_mirror_env(probe_mirror=True)
                select.assert_called_once()
                self.assertEqual(os.environ.get("PIP_INDEX_URL"), nm.PYPI_MIRRORS[0])
                self.assertEqual(os.environ.get("ANIMA_AUTO_PIP_INDEX_URL"), nm.PYPI_MIRRORS[0])

            # CLI pip-env emits ENV lines and UPGRADED_HOSTS for HTTP mirror, or ANIMA_AUTO_PIP_INDEX_URL for auto mirror.
            buf = io.StringIO()
            with patch.dict(os.environ, {"PIP_CONFIG_FILE": str(ini)}, clear=True), \
                 patch("sys.stdout", buf), \
                 patch.object(nm, "_probe_many") as probe:
                self.assertEqual(nm.main(["pip-env"]), 0)
                probe.assert_not_called()
            lines = buf.getvalue().splitlines()
            self.assertIn("ENV\tPIP_INDEX_URL\thttps://mirrors.aliyun.com/pypi/simple", lines)
            self.assertIn("ENV\tPIP_TRUSTED_HOST\tmirrors.aliyun.com", lines)
            self.assertIn("UPGRADED_HOSTS\tmirrors.aliyun.com", lines)

            buf2 = io.StringIO()
            with patch.dict(os.environ, {"PIP_CONFIG_FILE": os.devnull}, clear=True), \
                 patch("sys.stdout", buf2), \
                 patch.object(nm, "select_pip_index", return_value=nm.PYPI_MIRRORS[1]):
                self.assertEqual(nm.main(["pip-env"]), 0)
            lines2 = buf2.getvalue().splitlines()
            self.assertIn(f"ENV\tPIP_INDEX_URL\t{nm.PYPI_MIRRORS[1]}", lines2)
            self.assertIn(f"ENV\tANIMA_AUTO_PIP_INDEX_URL\t{nm.PYPI_MIRRORS[1]}", lines2)
            self.assertFalse(any(line.startswith("UPGRADED_HOSTS\t") for line in lines2))

    def test_pip_install_upgrades_http_mirror_without_popping_on_retry(self):
        from backend.server.routes import environment as route

        with tempfile.TemporaryDirectory() as tmp:
            ini = Path(tmp) / "pip.ini"
            ini.write_text(
                "[global]\nindex-url = http://mirrors.aliyun.com/pypi/simple\n"
                "extra-index-url = http://pypi.douban.com/simple https://download.pytorch.org/whl/cu130\n",
                encoding="utf-8",
            )
            seen_envs: list[dict[str, str]] = []

            def fake_pip(cmd, *, env, **kwargs):
                seen_envs.append(dict(env))
                return nullcontext(Mock(stdout=[], returncode=0 if len(seen_envs) == 2 else 1))

            with patch.dict(os.environ, {"PIP_CONFIG_FILE": str(ini)}, clear=True), \
                 patch.object(route.time, "sleep"), \
                 patch.object(route.subprocess, "Popen", side_effect=fake_pip), \
                 patch.object(nm, "_probe_many") as probe:
                self.assertEqual(route._pip_install(Mock(), ["pip", "install", "example"], max_retries=1), 0)
            probe.assert_not_called()
            self.assertEqual(len(seen_envs), 2)
            for env in seen_envs:
                self.assertEqual(env.get("PIP_INDEX_URL"), "https://mirrors.aliyun.com/pypi/simple")
                self.assertEqual(env.get("PIP_EXTRA_INDEX_URL"), "https://pypi.douban.com/simple https://download.pytorch.org/whl/cu130")
                self.assertEqual(env.get("PIP_TRUSTED_HOST"), "mirrors.aliyun.com pypi.douban.com")

            # Explicit --index-url only upgrades extra-index-url and skips select_pip_index.
            explicit_envs: list[dict[str, str]] = []
            with patch.dict(os.environ, {"PIP_CONFIG_FILE": str(ini)}, clear=True), \
                 patch.object(route.subprocess, "Popen", side_effect=lambda cmd, *, env, **kw: (explicit_envs.append(dict(env)), nullcontext(Mock(stdout=[], returncode=0)))[1]), \
                 patch.object(nm, "select_pip_index") as select:
                self.assertEqual(route._pip_install(Mock(), ["pip", "install", "--index-url", "https://download.pytorch.org/whl/cu130", "xformers"]), 0)
            select.assert_not_called()
            self.assertNotIn("PIP_INDEX_URL", explicit_envs[0])
            self.assertEqual(explicit_envs[0].get("PIP_EXTRA_INDEX_URL"), "https://pypi.douban.com/simple https://download.pytorch.org/whl/cu130")
            self.assertEqual(explicit_envs[0].get("PIP_TRUSTED_HOST"), "pypi.douban.com")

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
