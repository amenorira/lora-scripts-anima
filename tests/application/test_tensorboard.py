"""TensorBoard WSGI run-order and run-selection patch regression tests."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import zipfile

from tensorboard import assets, default, program
from tensorboard.backend import application
from tensorboard.backend.event_processing import data_provider, event_multiplexer
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter
from werkzeug.test import Client

from backend.tensorboard.assets import build_assets_provider
from backend.tensorboard.run_order import newest_first_plugins, patch_runs_time_sort
from backend.tensorboard.run_selection import patch_run_selection
from backend.tensorboard.timesteps import TimestepPlugin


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
            self.assertIn("animaSyncTheme", js_resp.get_data(as_text=True))
            for name, mime in [("anima-theme.css", "text/css"), ("anima-theme.js", "text/javascript")]:
                response = client.get("/tensorboard/" + name)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.mimetype, mime)
            chart_resp = client.get("/tensorboard/data/plugin/anima_timesteps/index.js")
            self.assertEqual(chart_resp.status_code, 200)


class TensorBoardRunSelectionTests(unittest.TestCase):
    def test_unknown_bundle_is_preserved(self):
        for original in (b"future_tensorboard();", b"txe=dh(exe,$ye)"):
            with self.assertLogs("backend.tensorboard.run_selection", level="WARNING"):
                self.assertEqual(patch_run_selection(original), original)

    def test_served_reducer_restores_before_return_and_saves_all_selection_actions(self):
        node = shutil.which("node")
        self.assertIsNotNone(node, "Node is required for TensorBoard integration tests")
        with assets.get_default_assets_zip_provider()() as handle, zipfile.ZipFile(handle) as archive:
            original = archive.read("index.js")
        self.assertNotEqual(patch_run_selection(original), original)
        with build_assets_provider("/tensorboard")() as handle, zipfile.ZipFile(handle) as archive:
            js = archive.read("index.js").decode("utf-8")
        start = js.index("exe=Bi(Jye,")
        end = js.index(";function Pq(", start)
        reducer = js[start:end]
        script = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const action = type => ({type});
const context = {
  Map, window: {}, Jye: {selectionState: new Map()},
  lg: action('fetch'), EE: action('toggle'), TE: action('single'), DE: action('page'),
  w9: action('headerAdd'), RE: action('headerRemove'), M9: action('headerOrder'), kE: action('sort'),
  $ye: state => state,
  xe: (action, reducer) => ({type: action.type, reducer}),
  Bi: (initial, ...handlers) => (state = initial, action) => {
    for (const handler of handlers) if (handler.type === action.type) state = handler.reducer(state, action);
    return state;
  },
  dh: (...reducers) => (state, action) => reducers.reduce((s, reducer) => reducer(s, action), state),
};
vm.createContext(context);
vm.runInContext(REDUCER, context);
const runs = [{id:'default/A'}, {id:'default/B'}];
const fetch = {type:'fetch', runsForAllExperiments:runs, newRuns:{default:{runs}}};
let restores = 0, saves = 0;
context.window.ANIMA_TB_RUN_SELECTION = {
  restore(previous, next, fresh) {
    restores++;
    assert.equal(previous.size, 0);
    assert.equal(fresh, fetch.newRuns);
    return new Map([['default/A', true], ['default/B', false]]);
  },
  save(selection) { saves++; assert(selection instanceof Map); },
};
let state = context.txe(undefined, fetch);
assert.equal(restores, 1);
assert.equal(state.selectionState.get('default/B'), false, 'restored before charts observe the result');
state = context.txe(state, {type:'toggle', runId:'default/B'});
assert.equal(state.selectionState.get('default/B'), true);
state = context.txe(state, {type:'single', runId:'default/A'});
assert.equal(state.selectionState.get('default/B'), false);
state = context.txe(state, {type:'page', runIds:runs.map(run => run.id)});
assert.equal(state.selectionState.get('default/B'), true);
assert.equal(saves, 3);
assert.equal(context.txe(state, {type:'unrelated'}), state);
assert.equal(context.txe(state, {type:'fetchFailed'}), state);
assert.equal(saves, 3);
assert.equal(restores, 1);
delete context.window.ANIMA_TB_RUN_SELECTION;
assert.equal(context.txe(undefined, fetch).selectionState.get('default/B'), true);
""".replace("REDUCER", json.dumps(reducer))
        result = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
