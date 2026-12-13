import json
from pathlib import Path
import tempfile
import unittest

from tensorboard import default, program
from tensorboard.backend import application
from tensorboard.backend.event_processing import data_provider, event_multiplexer
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter
from werkzeug.test import Client

from backend.tensorboard.run_order import (
    newest_first_plugins,
    patch_runs_time_sort,
)
from backend.tensorboard.timesteps import TimestepPlugin
from backend.tensorboard.assets import build_assets_provider


class TensorBoardRunOrderTests(unittest.TestCase):
    def test_patch_runs_time_sort_falls_back_when_pattern_missing(self):
        sample = b'sortingInfo:{name:"run",order:Mo.ASCENDING};console.log(1);'
        with self.assertLogs("backend.tensorboard.run_order", level="WARNING"):
            self.assertEqual(patch_runs_time_sort(sample), sample)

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
