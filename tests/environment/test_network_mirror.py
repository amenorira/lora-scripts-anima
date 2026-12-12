"""Tests for automatic network endpoint detection and mirror fallback."""
from contextlib import nullcontext
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tools import network_mirror as nm
from tools.pip_index_config import read_indexes


class NetworkMirrorTests(unittest.TestCase):
    def setUp(self):
        self._env_backup = os.environ.copy()
        for key in ("HF_ENDPOINT", "PIP_INDEX_URL"):
            os.environ.pop(key, None)
        nm.invalidate_hf_cache()
        nm._auto_applied_hf_endpoint = None

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env_backup)
        nm.invalidate_hf_cache()
        nm._auto_applied_hf_endpoint = None

    def test_official_blocked_selects_mirror_first(self):
        def fake_probe(url, *, timeout=2.0, **kwargs):
            return (url.startswith(nm.HF_MIRROR), 0.08 if url.startswith(nm.HF_MIRROR) else timeout)

        with patch.object(nm, "_probe_url", side_effect=fake_probe):
            eps = nm.resolve_hf_endpoints()

        self.assertEqual(eps, [nm.HF_MIRROR, nm.HF_OFFICIAL])
        self.assertEqual(os.environ.get("HF_ENDPOINT"), nm.HF_MIRROR)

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

        nm.invalidate_hf_cache()
        with patch.object(
            nm,
            "_probe_url",
            side_effect=lambda url, **kw: (url.startswith(nm.HF_MIRROR), 0.05 if url.startswith(nm.HF_MIRROR) else 2.0),
        ):
            third = nm.resolve_hf_endpoints()
        self.assertEqual(third[0], nm.HF_MIRROR)
        self.assertEqual(os.environ["HF_ENDPOINT"], nm.HF_MIRROR)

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
        class FakeResp:
            def __init__(self, status, content_type, body):
                self.status = status
                self.headers = {"Content-Type": content_type}
                self._body = body

            def read(self, n=-1):
                return self._body[:n] if n >= 0 else self._body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with patch.object(nm.urllib.request, "urlopen", return_value=FakeResp(200, "text/html; charset=utf-8", b"<html>blocked</html>")):
            ok, _ = nm._probe_url("https://hf-mirror.com/gpt2/resolve/main/config.json", expect_prefix=b"{", reject_html=True)
            self.assertFalse(ok)

        with patch.object(nm.urllib.request, "urlopen", return_value=FakeResp(200, "text/plain", b"not-json")):
            ok, _ = nm._probe_url("https://hf-mirror.com/gpt2/resolve/main/config.json", expect_prefix=b"{", reject_html=True)
            self.assertFalse(ok)

        with patch.object(nm.urllib.request, "urlopen", return_value=FakeResp(206, "text/plain; charset=utf-8", b"{")):
            ok, _ = nm._probe_url("https://huggingface.co/gpt2/resolve/main/config.json", expect_prefix=b"{", reject_html=True)
            self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
