import json
import shutil
import subprocess
import unittest
import zipfile

from tensorboard import assets

from backend.tensorboard.assets import build_assets_provider
from backend.tensorboard.run_selection import patch_run_selection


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
