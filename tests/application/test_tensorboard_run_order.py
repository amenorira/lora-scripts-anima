import json
import hashlib
from html.parser import HTMLParser
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

from tensorboard import assets, default, program
from tensorboard.backend import application
from tensorboard.backend.event_processing import data_provider, event_multiplexer
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.data import provider
from tensorboard.plugins import base_plugin
from tensorboard.plugins.core import core_plugin
from tensorboard.summary.writer.event_file_writer import EventFileWriter
from werkzeug.test import Client

from backend.tensorboard.run_order import (
    _NewestFirstCorePluginLoader,
    newest_first_plugins,
    patch_runs_time_sort,
)
from backend.tensorboard.timesteps import TimestepPlugin
from backend.tensorboard.assets import build_assets_provider
from backend.tensorboard.theme import patch_theme_bridge
from backend.tensorboard.ui_state import patch_settings_bootstrap


class _FakeDataProvider:
    def __init__(self, runs):
        self._runs = runs

    def list_runs(self, ctx, *, experiment_id):
        return list(self._runs)


class TensorBoardRunOrderTests(unittest.TestCase):
    def test_serve_runs_orders_newest_first_with_none_last(self):
        fake_provider = _FakeDataProvider(
            [
                provider.Run("a", "alpha", 100.0),
                provider.Run("b", "beta", 300.0),
                provider.Run("c", "gamma", None),
                provider.Run("d", "delta", 300.0),
            ]
        )
        plugin = _NewestFirstCorePluginLoader().load(
            base_plugin.TBContext(data_provider=fake_provider)
        )
        self.assertIs(type(plugin), core_plugin.CorePlugin)
        client = Client(plugin.get_plugin_apps()["/data/runs"])
        response = client.get("/data/runs")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            json.loads(response.get_data(as_text=True)),
            ["beta", "delta", "alpha", "gamma"],
        )

    def test_newest_first_plugins_replaces_core_loader(self):
        original = default.get_plugins()
        wrapped = newest_first_plugins(original)
        self.assertEqual(len(wrapped), len(original))
        self.assertIsInstance(wrapped[0], _NewestFirstCorePluginLoader)
        self.assertEqual(wrapped[1:], original[1:])
        plugin = wrapped[0].load(base_plugin.TBContext())
        self.assertIs(type(plugin), core_plugin.CorePlugin)

    def test_patch_runs_time_sort_patches_default_tensorboard_bundle(self):
        with assets.get_default_assets_zip_provider()() as handle, zipfile.ZipFile(handle) as archive:
            raw_js = archive.read("index.js")
        patched = patch_runs_time_sort(raw_js).decode("utf-8")
        self.assertIn('sortingInfo:{name:"run",order:Mo.DESCENDING}', patched)
        self.assertNotIn('sortingInfo:{name:"run",order:Mo.ASCENDING}', patched)
        self.assertIn("startTime:i.length-r", patched)
        self.assertIn("_runStartTime:o.run.startTime", patched)
        self.assertIn('let s="run"===e.name?o._runStartTime:o[e.name],a="run"===e.name?r._runStartTime:r[e.name];', patched)

    def test_patch_runs_time_sort_falls_back_when_pattern_missing(self):
        sample = b'sortingInfo:{name:"run",order:Mo.ASCENDING};console.log(1);'
        with self.assertLogs("backend.tensorboard.run_order", level="WARNING"):
            self.assertEqual(patch_runs_time_sort(sample), sample)

    def test_assets_provider_includes_scripts_styles_and_patched_js(self):
        provider_fn = build_assets_provider("/proxy/7860/tensorboard")
        with provider_fn() as handle, zipfile.ZipFile(handle) as archive:
            html = archive.read("index.html").decode("utf-8")
            js = archive.read("index.js").decode("utf-8")
            self.assertIn(b'--anima-theme-header-bg', archive.read('anima-theme.css'))
            self.assertIn(b'MutationObserver', archive.read('anima-theme.js'))
        self.assertIn("/proxy/7860/tensorboard/data/plugin/anima_timesteps/index.js", html)
        self.assertIn('sortingInfo:{name:"run",order:Mo.DESCENDING}', js)
        self.assertIn('animaSyncTheme', js)
        self.assertIn('href="/proxy/7860/tensorboard/anima-theme.css"', html)
        self.assertIn('src="/proxy/7860/tensorboard/anima-theme.js"', html)
        self.assertLess(html.index('/anima-theme.js'), html.index('/bootstrap.js'))

        class Scripts(HTMLParser):
            def __init__(self):
                super().__init__()
                self.scripts = []

            def handle_starttag(self, tag, attrs):
                if tag == 'script':
                    self.scripts.append(dict(attrs))

        parser = Scripts()
        parser.feed(html)
        bootstrap = next(s for s in parser.scripts if s.get('src', '').endswith('/bootstrap.js'))
        self.assertEqual(bootstrap['src'], '/proxy/7860/anima-ui/tensorboard/bootstrap.js')
        self.assertEqual(bootstrap['data-api-url'], '/proxy/7860/api/ui-state')
        self.assertEqual(bootstrap['data-ui-state-src'], '/proxy/7860/anima-ui/js/shared/ui-state.js')
        self.assertTrue(bootstrap['data-main-src'].startswith('index.js?'))
        self.assertEqual(bootstrap['data-main-src'],
                         'index.js?_file_hash=' + hashlib.sha256(js.encode('utf-8')).hexdigest()[:16])
        self.assertFalse(any(s.get('src', '').startswith('index.js') for s in parser.scripts))

    def test_main_script_cache_key_changes_with_our_patches(self):
        def main_src():
            with build_assets_provider('/tensorboard')() as handle, zipfile.ZipFile(handle) as archive:
                html = archive.read('index.html').decode('utf-8')
            return html.split('data-main-src="', 1)[1].split('"', 1)[0]

        initial = main_src()
        with mock.patch('backend.tensorboard.assets.patch_theme_bridge',
                        side_effect=lambda content: patch_theme_bridge(content) + b'\n/* updated integration */'):
            self.assertNotEqual(initial, main_src())

    def test_settings_bootstrap_preserves_unknown_tensorboard_html(self):
        original = b'<body><script src="future-entry.js"></script></body>'
        with self.assertLogs('backend.tensorboard.ui_state', level='WARNING'):
            self.assertEqual(patch_settings_bootstrap(original, '/tensorboard'), original)

    def test_theme_bridge_preserves_unknown_tensorboard_bundle(self):
        original = b'future_tensorboard();'
        with self.assertLogs('backend.tensorboard.theme', level='WARNING'):
            self.assertEqual(patch_theme_bridge(original), original)

    def test_tensorboard_wsgi_app_serves_runs_newest_first_with_path_prefix(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for name, wall_time in (("alpha_old", 1_700_000_000.0), ("zeta_new", 1_800_000_000.0)):
                writer = EventFileWriter(str(root / name))
                writer.add_event(
                    Event(
                        wall_time=wall_time,
                        step=1,
                        summary=Summary(value=[Summary.Value(tag="loss", simple_value=0.5)]),
                    )
                )
                writer.close()

            board = program.TensorBoard(
                plugins=[*newest_first_plugins(default.get_plugins()), TimestepPlugin],
                assets_zip_provider=build_assets_provider("/tensorboard"),
            )
            board.configure(
                argv=[
                    "tensorboard",
                    "--logdir",
                    str(root),
                    "--path_prefix",
                    "/tensorboard",
                    "--load_fast",
                    "false",
                ]
            )
            multiplexer = event_multiplexer.EventMultiplexer(
                run_path_map={"alpha_old": str(root / "alpha_old"), "zeta_new": str(root / "zeta_new")}
            )
            multiplexer.Reload()
            tb_provider = data_provider.MultiplexerDataProvider(multiplexer, str(root))
            app = application.TensorBoardWSGIApp(
                board.flags,
                board.plugin_loaders,
                tb_provider,
                board.assets_zip_provider,
                multiplexer,
            )
            client = Client(app)

            env_resp = client.get("/tensorboard/data/environment")
            self.assertEqual(env_resp.status_code, 200)

            runs_resp = client.get("/tensorboard/data/runs")
            self.assertEqual(runs_resp.status_code, 200)
            self.assertEqual(json.loads(runs_resp.get_data(as_text=True)), ["zeta_new", "alpha_old"])

            exp_runs_resp = client.get("/tensorboard/experiment/default/data/runs")
            self.assertEqual(exp_runs_resp.status_code, 200)
            self.assertEqual(json.loads(exp_runs_resp.get_data(as_text=True)), ["zeta_new", "alpha_old"])

            js_resp = client.get("/tensorboard/index.js")
            self.assertEqual(js_resp.status_code, 200)
            self.assertIn('sortingInfo:{name:"run",order:Mo.DESCENDING}', js_resp.get_data(as_text=True))
            self.assertIn('animaSyncTheme', js_resp.get_data(as_text=True))
            for name, mime in [('anima-theme.css', 'text/css'), ('anima-theme.js', 'text/javascript')]:
                response = client.get('/tensorboard/' + name)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.mimetype, mime)
            chart_resp = client.get('/tensorboard/data/plugin/anima_timesteps/index.js')
            self.assertEqual(chart_resp.status_code, 200)


if __name__ == "__main__":
    unittest.main()
