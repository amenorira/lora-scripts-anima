"""Tests for automatic network endpoint detection, speed probing, and mirror fallback."""
from contextlib import nullcontext
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import network_mirror as nm
from tools.pip_index_config import read_indexes

_MIB = 1024 * 1024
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
            "HF_ENDPOINT", nm.AUTO_HF_ENDPOINT_ENV, "PIP_INDEX_URL", nm.DOWNLOAD_SOURCE_ENV,
            "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "MODELSCOPE_API_KEY", "MODELSCOPE_SDK_TOKEN",
            *nm._PROXY_ENV_KEYS,
        ):
            os.environ.pop(key, None)
        nm.invalidate_hf_cache()

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env_backup)
        nm.invalidate_hf_cache()

    def test_official_blocked_selects_mirror_first(self):
        def fake_probe(url, *, timeout=2.0, **kwargs):
            return (url.startswith(nm.HF_MIRROR), 0.08 if url.startswith(nm.HF_MIRROR) else timeout)

        with patch.object(nm, "_probe_url", side_effect=fake_probe):
            eps = nm.resolve_hf_endpoints()

        self.assertEqual(eps, [nm.HF_MIRROR, nm.HF_OFFICIAL])
        self.assertEqual(os.environ.get("HF_ENDPOINT"), nm.HF_MIRROR)
        self.assertEqual(os.environ.get(nm.AUTO_HF_ENDPOINT_ENV), nm.HF_MIRROR)

    def test_explicit_user_hf_endpoint_preserved_and_auto_cache_reprobes(self):
        os.environ["HF_ENDPOINT"] = "https://custom-hf.example"
        with patch.object(nm, "_probe_url") as probe:
            eps = nm.resolve_hf_endpoints()
        probe.assert_not_called()
        self.assertEqual(eps[0], "https://custom-hf.example")
        self.assertEqual(os.environ["HF_ENDPOINT"], "https://custom-hf.example")

        os.environ.pop("HF_ENDPOINT")
        calls = []

        def fake_probe(url, *, timeout=2.0, **kwargs):
            calls.append(url)
            return (url.startswith(nm.HF_OFFICIAL), 0.1)

        with patch.object(nm, "_probe_url", side_effect=fake_probe):
            first = nm.resolve_hf_endpoints()
            second = nm.resolve_hf_endpoints()
        self.assertEqual(first[0], nm.HF_OFFICIAL)
        self.assertEqual(second[0], nm.HF_OFFICIAL)
        self.assertEqual(len(calls), 2)
        self.assertEqual(os.environ[nm.AUTO_HF_ENDPOINT_ENV], nm.HF_OFFICIAL)

        nm.invalidate_hf_cache()
        with patch.object(
            nm,
            "_probe_url",
            side_effect=lambda url, **kw: (url.startswith(nm.HF_MIRROR), 0.05 if url.startswith(nm.HF_MIRROR) else 2.0),
        ):
            third = nm.resolve_hf_endpoints()
        self.assertEqual(third[0], nm.HF_MIRROR)
        self.assertEqual(os.environ["HF_ENDPOINT"], nm.HF_MIRROR)
        self.assertEqual(os.environ[nm.AUTO_HF_ENDPOINT_ENV], nm.HF_MIRROR)

    def test_auto_hf_endpoint_env_not_treated_as_user_override_in_child_process(self):
        # Simulates a child process inheriting auto-applied HF_ENDPOINT + ANIMA_AUTO_HF_ENDPOINT.
        os.environ["HF_ENDPOINT"] = nm.HF_MIRROR
        os.environ[nm.AUTO_HF_ENDPOINT_ENV] = nm.HF_MIRROR

        with patch.object(nm, "_probe_url", side_effect=lambda u, **kw: (u.startswith(nm.HF_OFFICIAL), 0.1)) as p_url:
            eps = nm.resolve_hf_endpoints()
        self.assertEqual(eps, [nm.HF_OFFICIAL, nm.HF_MIRROR])
        self.assertEqual(p_url.call_count, 2)

        os.environ["HF_ENDPOINT"] = nm.HF_MIRROR
        os.environ[nm.AUTO_HF_ENDPOINT_ENV] = nm.HF_MIRROR
        nm.invalidate_hf_cache()
        with patch.object(nm, "_probe_sources_concurrent", return_value={}) as probe:
            nm.resolve_download_sources(
                "circlestone-labs/Anima", "model.safetensors",
                ms_repo="circlestone-labs/Anima", expected_size=50_000_000,
            )
        probe.assert_called_once()

        # Explicit user change away from auto marker IS respected without probing.
        os.environ["HF_ENDPOINT"] = nm.HF_OFFICIAL
        with patch.object(nm, "_probe_url") as p_url:
            eps = nm.resolve_hf_endpoints()
        p_url.assert_not_called()
        self.assertEqual(eps, [nm.HF_OFFICIAL, nm.HF_MIRROR])

    def test_explicit_hf_endpoint_official_and_mirror_and_custom_placed_first(self):
        cases = [
            (nm.HF_OFFICIAL, ["huggingface", "modelscope", "hf-mirror"], ["huggingface", "hf-mirror"]),
            (nm.HF_MIRROR, ["hf-mirror", "modelscope", "huggingface"], ["hf-mirror", "huggingface"]),
            ("https://custom-hf.example", ["hf-custom", "modelscope", "hf-mirror", "huggingface"], ["hf-custom", "hf-mirror", "huggingface"]),
        ]
        for ep, expected_with_ms, expected_hf_only in cases:
            with self.subTest(ep=ep):
                os.environ["HF_ENDPOINT"] = ep
                with patch.object(nm, "_probe_url") as p_url, patch.object(nm, "_probe_sources_concurrent") as p_spd:
                    eps = nm.resolve_hf_endpoints()
                    with_ms = nm.resolve_download_sources(
                        "circlestone-labs/Anima", "model.safetensors",
                        ms_repo="circlestone-labs/Anima", expected_size=50_000_000,
                    )
                    hf_only = nm.resolve_download_sources(
                        "circlestone-labs/Anima", "model.safetensors",
                        expected_size=50_000_000,
                    )
                p_url.assert_not_called()
                p_spd.assert_not_called()
                self.assertEqual(eps[0], ep)
                self.assertEqual([s.provider for s in with_ms], expected_with_ms)
                self.assertTrue(with_ms[0].url.startswith(ep + "/"))
                self.assertEqual([s.provider for s in hf_only], expected_hf_only)
                self.assertTrue(hf_only[0].url.startswith(ep + "/"))

    def test_explicit_download_source_precedes_explicit_hf_endpoint_consistently(self):
        os.environ["HF_ENDPOINT"] = "https://custom-hf.example"
        for raw_mode, expected_first_provider, expected_hf_first in (
            ("hf", "huggingface", nm.HF_OFFICIAL),
            ("huggingface", "huggingface", nm.HF_OFFICIAL),
            ("mirror", "hf-mirror", nm.HF_MIRROR),
            ("hf-mirror", "hf-mirror", nm.HF_MIRROR),
            ("ms", "modelscope", "https://custom-hf.example"),
        ):
            with self.subTest(mode=raw_mode):
                os.environ[nm.DOWNLOAD_SOURCE_ENV] = raw_mode
                with patch.object(nm, "_probe_url") as p_url, patch.object(nm, "_probe_sources_concurrent") as p_spd:
                    eps = nm.resolve_hf_endpoints()
                    ranked = nm.resolve_download_sources(
                        "circlestone-labs/Anima", "model.safetensors",
                        ms_repo="circlestone-labs/Anima", expected_size=50_000_000,
                    )
                p_url.assert_not_called()
                p_spd.assert_not_called()
                self.assertEqual(eps[0], expected_hf_first)
                self.assertEqual(ranked[0].provider, expected_first_provider)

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

                with patch.dict(os.environ, env, clear=True), \
                     patch.object(route.time, "sleep"), patch.object(route.subprocess, "Popen", side_effect=fake_pip), \
                     patch.object(nm, "select_pip_index", return_value=selected) as select:
                    self.assertEqual(route._pip_install(Mock(), ["pip", "install", *flags, "example"]), 0)
                    self.assertEqual(attempts, expected)
                    if flags:
                        select.assert_not_called()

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
                chunk_hook=lambda n, pos: clock.__setitem__(0, clock[0] + (0.02 if pos == 0 else 0.00625)),
            )

        src = nm.DownloadSource("https://modelscope.cn/models/a/b/resolve/master/m.bin", "modelscope")
        with patch.object(nm.time, "monotonic", side_effect=lambda: clock[0]), \
             patch.object(nm.urllib.request, "urlopen", side_effect=fake_open):
            res = nm._probe_source_speed(src)

        self.assertTrue(res.ok)
        self.assertTrue(res.range_supported)
        self.assertEqual(res.total_size, 4_000_000_000)
        self.assertGreater(res.speed_bps, nm.MIRROR_GOOD_SPEED_BPS)
        self.assertAlmostEqual(res.speed_bps, 512 * 1024 / 0.05, delta=512 * 1024)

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

    def test_hf_endpoints_prefer_mirror_when_latency_close(self):
        cases = [
            ("close_latency", 0.25, 0.18, [nm.HF_MIRROR, nm.HF_OFFICIAL]),
            ("upstream_much_faster", 0.35, 0.05, [nm.HF_OFFICIAL, nm.HF_MIRROR]),
        ]
        for label, mir_t, off_t, expected in cases:
            with self.subTest(case=label):
                nm.invalidate_hf_cache()
                with patch.object(
                    nm, "_probe_url",
                    side_effect=lambda u, *, timeout=2.0, m=mir_t, o=off_t, **kw: (True, m if u.startswith(nm.HF_MIRROR) else o),
                ):
                    self.assertEqual(nm.resolve_hf_endpoints(), expected)

    def test_speed_probe_ranking_policies(self):
        cases = [
            ("mirror_preferred_when_fast_enough", {"modelscope": 12.0, "hf-mirror": 6.0, "huggingface": 25.0}, 4_000_000_000, ["modelscope", "hf-mirror", "huggingface"]),
            ("mirror_preferred_below_dominant_ratio", {"modelscope": 15.0, "hf-mirror": 8.0, "huggingface": 60.0}, 100_000_000, ["modelscope", "hf-mirror", "huggingface"]),
            ("tie_break_uses_max_mirror_for_good_threshold", {"modelscope": 4.5, "hf-mirror": 5.2, "huggingface": 12.0}, 100_000_000, ["modelscope", "hf-mirror", "huggingface"]),
            ("upstream_dominant_ratio_switches_to_hf", {"modelscope": 6.0, "hf-mirror": 4.0, "huggingface": 60.0}, 100_000_000, ["huggingface", "modelscope", "hf-mirror"]),
            ("upstream_switches_to_hf_when_much_faster", {"modelscope": 2.0, "hf-mirror": 1.5, "huggingface": 35.0}, 100_000_000, ["huggingface", "modelscope", "hf-mirror"]),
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

    def test_non_modelscope_probe_does_not_demote_modelscope_and_ignores_direct_and_tiny(self):
        # 1) Probing an HF-only + direct large file must NOT demote unprobed modelscope behind HF.
        with patch.object(
            nm, "_probe_sources_concurrent",
            side_effect=_make_speed_probe({"direct": 30.0, "hf-mirror": 10.0, "huggingface": 8.0}, size=200_000_000),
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
        self.assertEqual(cached, ["modelscope", "hf-mirror", "huggingface"])
        self.assertNotIn("direct", cached)
        self.assertEqual([s.provider for s in small], ["modelscope", "hf-mirror", "huggingface"])

        # 2) HF-only probe where upstream beats hf-mirror places huggingface ahead of unprobed modelscope.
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

        # 3) Tiny unknown-size file (< LARGE_FILE_PROBE_THRESHOLD) must not poison cache.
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
        self.assertNotIn(nm.AUTO_HF_ENDPOINT_ENV, os.environ)

        with patch.object(nm, "_probe_hf_endpoints", return_value=[nm.HF_MIRROR, nm.HF_OFFICIAL]) as probe:
            fresh = nm.resolve_hf_endpoints()
        probe.assert_called_once()
        self.assertEqual(fresh, [nm.HF_MIRROR, nm.HF_OFFICIAL])
        self.assertEqual(os.environ.get("HF_ENDPOINT"), nm.HF_MIRROR)
        self.assertEqual(os.environ.get(nm.AUTO_HF_ENDPOINT_ENV), nm.HF_MIRROR)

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

        # Pure SOCKS via all_proxy (no HTTPS_PROXY/https_proxy) disables urllib probing and uses default order.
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
        self.assertEqual(eps, [nm.HF_MIRROR, nm.HF_OFFICIAL])
        self.assertNotIn("HF_ENDPOINT", os.environ)
        self.assertNotIn(nm.AUTO_HF_ENDPOINT_ENV, os.environ)
        self.assertIsNone(nm._hf_cache)
        self.assertEqual([s.provider for s in ranked], ["modelscope", "hf-mirror", "huggingface"])

        # Explicit HTTPS_PROXY=socks5://... also disables probing.
        os.environ.pop("all_proxy")
        os.environ["HTTPS_PROXY"] = "socks5://127.0.0.1:1080"
        self.assertTrue(nm._has_socks_proxy())

    def test_wheel_download_sources_and_classify_url_provider(self):
        with patch.object(nm, "_probe_url", side_effect=lambda u, **kw: (u.startswith(nm.HF_MIRROR), 0.1)):
            sources = nm.wheel_download_sources(_WHEEL_ENTRY, probe_speed=False)
        self.assertEqual([s.provider for s in sources], ["modelscope", "hf-mirror", "huggingface", "direct"])
        self.assertIn("/datasets/org/wheels/resolve/main/flash_attn.whl", sources[1].url)
        self.assertIn("/datasets/org/wheels/resolve/master/flash_attn.whl", sources[0].url)

        os.environ["HF_ENDPOINT"] = "https://hf-mirror.internal:8443"
        self.assertEqual(nm.classify_url_provider("https://cdn.modelscope.ai/a"), "modelscope")
        self.assertEqual(nm.classify_url_provider("https://hf-mirror.internal:8443/a/b"), "hf-custom")
        self.assertEqual(nm.classify_url_provider("https://files.pythonhosted.org/x.whl"), "direct")

    def test_probe_source_speed_enforces_wall_clock_deadline_with_read1_on_trickling_link(self):
        clock = [50.0]
        timeouts_seen: list[float] = []

        class _TricklingResp(_FakeHTTPResponse):
            def __init__(self):
                # Mixed-case "Bytes" also verifies case-insensitive Content-Range parsing.
                super().__init__(206, {"Content-Range": "Bytes 0-589823/100000000"}, b"z" * nm.SPEED_PROBE_BYTES)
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
        self.assertEqual([s.provider for s in ranked], ["modelscope", "hf-mirror", "huggingface"])
        self.assertIsNone(nm._cached_provider_order())


if __name__ == "__main__":
    unittest.main()
