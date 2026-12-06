const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { execFileSync } = require('node:child_process');
const { ROOT, TRAINING_CORE_SCRIPTS, loadFrontend, trainingFieldSections, createMemoryStorage,
  deferred, response } = require('./helpers.cjs');

const plain = value => JSON.parse(JSON.stringify(value));
const subsets = () => ['10_closeup', '20_wide'].map(name => ({ name, is_reg: false, image_count: 1 }));

function application(profile = 'anima-lora') {
  const requests = [], submitted = [], localStorage = createMemoryStorage();
  const context = loadFrontend(['shared/utils', 'app/config', ...TRAINING_CORE_SCRIPTS,
    'training/dataset-repeat', 'training/toml', 'training/config-io'], {
    window: { TRAIN_SECTIONS: trainingFieldSections(), t: key => key },
    document: { getElementById: () => null, querySelector: () => null, querySelectorAll: () => [] },
    btoa, TextEncoder, setTimeout, clearTimeout, localStorage,
    fetch: async (url, options) => {
      const pending = deferred();
      requests.push({ url, body: JSON.parse(options.body), pending });
      return pending.promise;
    },
  });
  const w = context.window;
  const app = Object.assign({}, w.utilsMixin, w.trainingCoreMixin, w.datasetRepeatMixin,
    w.trainingTomlMixin, w.trainingConfigIoMixin, {
      t: key => key, toast() {}, $nextTick: callback => callback(),
      updateToml() {}, updateTomlDebounced() {}, renderTrainingForm() {}, rebuildForm() {},
      _clearProfileFieldWatchers() {}, _destroyTrainTypePanel() {}, _scheduleProfileFieldWatchers() {},
      validateForm: () => true, refreshOutputPathInfo: async () => ({ available: true, writable: true }),
      scheduleStepEstimate() {},
      _submitTraining: async payload => submitted.push(plain(payload)),
    });
  app.formDefaults = app._buildFormDefaults(profile);
  app.form = { ...app.formDefaults, model_train_type: profile, train_data_dir: 'dataset-a',
    timestep_sampling: 'sigmoid', subset_timestep_offsets: {}, enable_preview: false };
  app._activeTrainType = profile;
  app.currentRoute = app._trainingSessionRoute = 'train-basic';
  app.formHistory = [plain(app.form)];
  app.formHistoryIdx = 0;
  const scan = () => {
    app.stepEstimate = { subsets: subsets() };
    app._stepEstimateTrainDataDir = app.form.train_data_dir;
    app._reconcileSubsetTimestepOffsets();
  };
  scan();
  return { app, scan, requests, submitted, localStorage };
}

for (const profile of ['anima-lora', 'moss-image-lora']) {
  test(`${profile}: a directory edit clears offsets before scanning, persisting or submitting`, async () => {
    const { app, scan, submitted, localStorage } = application(profile);
    app.setSubsetTimestepOffsetDraft('10_closeup', '-0.35');
    app.setField('train_data_dir', 'dataset-b');
    assert.deepEqual(plain(app.form.subset_timestep_offsets), {});
    assert.deepEqual(plain(app.subsetTimestepOffsetDrafts), {});
    assert.deepEqual(plain(app._collectTrainingPayload().subset_timestep_offsets), {});
    assert.equal(app.timestepOffsetSubsets().length, 0, 'old scan rows must disappear');
    app.commitSubsetTimestepOffsetDraft('10_closeup');
    app.setSubsetTimestepOffsetDraft('10_closeup', '-0.7');
    assert.deepEqual(plain(app.form.subset_timestep_offsets), {}, 'stale row events cannot edit B');
    scan();
    assert.equal(app.subsetTimestepOffsetInputValue('10_closeup'), '');
    app._captureProfileDraft(profile, app.form);
    app._persistProfileDrafts();
    assert.deepEqual(JSON.parse(localStorage.getItem('anima-form-profiles-train-basic'))[profile].subset_timestep_offsets, {});
    app.refreshStepEstimate = async () => app.stepEstimate;
    await app.startTraining();
    assert.equal(submitted.length, 1);
    assert.equal(submitted[0].train_data_dir, 'dataset-b');
    assert.deepEqual(submitted[0].subset_timestep_offsets, {});
    assert.deepEqual(submitted[0]._form_state.subset_timestep_offsets, {});
  });
}

test('offset undo cannot cross datasets or rewrite another dataset history', () => {
  const { app, scan } = application();
  app.setSubsetTimestepOffset('10_closeup', -0.35);
  app.setField('train_data_dir', 'dataset-b');
  scan();
  app.undoSubsetTimestepOffset('10_closeup');
  assert.equal(app.subsetTimestepOffsetValue('10_closeup'), '');
  app.setSubsetTimestepOffset('10_closeup', 0.2);
  app.setField('train_batch_size', 3);
  app.undoSubsetTimestepOffset('10_closeup');
  app.undoSubsetTimestepOffset('10_closeup');
  assert.equal(app.subsetTimestepOffsetValue('10_closeup'), '');
  assert.equal(app.form.train_batch_size, 3);
  assert.equal(app.formHistory.find(state => state.train_data_dir === 'dataset-a'
    && state.subset_timestep_offsets['10_closeup'] === -0.35).subset_timestep_offsets['10_closeup'], -0.35);
  app.setSubsetTimestepOffset('10_closeup', 0.4);
  app.undoField('train_data_dir');
  scan();
  assert.equal(app.form.train_data_dir, 'dataset-a');
  assert.equal(app.subsetTimestepOffsetValue('10_closeup'), -0.35);
  assert.equal(app.form.train_batch_size, 3);
  app.undoSubsetTimestepOffset('10_closeup');
  assert.equal(app.subsetTimestepOffsetValue('10_closeup'), '');
  app.undoField('train_batch_size');
  assert.equal(app.form.train_batch_size, 1);
});

test('unchanged directories retain offsets, clearing or resetting the directory discards them', () => {
  const { app } = application();
  app.setSubsetTimestepOffset('10_closeup', -0.35);
  app.setField('train_data_dir', 'dataset-a');
  app.setField('train_data_dir', ' dataset-a ');
  assert.equal(app.subsetTimestepOffsetValue('10_closeup'), -0.35);
  app.setField('train_data_dir', '');
  assert.deepEqual(plain(app.form.subset_timestep_offsets), {});
  app.undoField('train_data_dir');
  assert.equal(app.subsetTimestepOffsetValue('10_closeup'), -0.35);
  app.resetField('train_data_dir');
  assert.deepEqual(plain(app.form.subset_timestep_offsets), {});
});

test('late scans cannot restore offsets during rapid dataset switches', async () => {
  const { app, requests } = application();
  app.setSubsetTimestepOffsetDraft('10_closeup', '-0.35');
  const scanA = app.refreshStepEstimate();
  app.setField('train_data_dir', 'dataset-b');
  const scanB = app.refreshStepEstimate();
  app.setField('train_data_dir', 'dataset-c');
  const scanC = app.refreshStepEstimate();
  requests[2].pending.resolve(response({ subsets: subsets() }));
  await scanC;
  app.setSubsetTimestepOffset('20_wide', 0.1);
  requests[1].pending.resolve(response({ subsets: subsets() }));
  requests[0].pending.resolve(response({ subsets: subsets() }));
  await Promise.all([scanA, scanB]);
  assert.equal(app._stepEstimateTrainDataDir, 'dataset-c');
  assert.deepEqual(plain(app.form.subset_timestep_offsets), { '20_wide': 0.1 });
});

test('whole-config imports and profile restores keep their own offsets but ignore old input drafts', async () => {
  const { app, scan } = application();
  app.setSubsetTimestepOffsetDraft('10_closeup', '-0.35');
  // Even an import for the same directory must replace the unfinished input draft.
  await app._applyImportedFlatConfig({ model_train_type: 'anima-lora', train_data_dir: 'dataset-a',
    timestep_sampling: 'sigmoid', subset_timestep_offsets: { '10_closeup': 0.2 } });
  assert.equal(app.subsetTimestepOffsetInputValue('10_closeup'), '+0.2');
  app.commitSubsetTimestepOffsetDraft('10_closeup');
  assert.equal(app.subsetTimestepOffsetValue('10_closeup'), 0.2);
  app.setSubsetTimestepOffsetDraft('10_closeup', '0.25');
  await app._applyImportedFlatConfig({ model_train_type: 'anima-lora', train_data_dir: 'dataset-b',
    timestep_sampling: 'sigmoid', subset_timestep_offsets: { '10_closeup': 0.6 } });
  app._reconcileSubsetTimestepOffsets();
  assert.equal(app.subsetTimestepOffsetValue('10_closeup'), 0.6, 'old scan cannot prune imported offsets');
  scan();
  assert.equal(app.subsetTimestepOffsetInputValue('10_closeup'), '+0.6');
  app.setSubsetTimestepOffset('10_closeup', 0.45);
  app.undoSubsetTimestepOffset('10_closeup');
  assert.equal(app.subsetTimestepOffsetValue('10_closeup'), 0.6, 'undo restores the imported dataset value');
  app._profileFormDrafts['moss-image-lora'] = { model_train_type: 'moss-image-lora', train_data_dir: 'dataset-c',
    timestep_sampling: 'sigmoid', subset_timestep_offsets: { '10_closeup': -0.1 } };
  app.switchTrainType('moss-image-lora');
  scan();
  assert.equal(app.subsetTimestepOffsetValue('10_closeup'), -0.1);
  app.switchTrainType('anima-lora');
  scan();
  assert.equal(app.form.train_data_dir, 'dataset-b');
  assert.equal(app.subsetTimestepOffsetValue('10_closeup'), 0.6);
});

test('the switched payload generates dataset TOML with only B offsets', () => {
  const { app, scan } = application();
  app.setSubsetTimestepOffset('10_closeup', -0.35);
  app.setField('train_data_dir', 'dataset-b');
  scan();
  app.setSubsetTimestepOffset('20_wide', 0.1);
  const python = path.join(ROOT, 'venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  const result = execFileSync(python, ['-B', '-X', 'utf8', '-c', `
import json, sys, tempfile, tomllib
from pathlib import Path
from tools.runtime_paths import configure_test_paths
configure_test_paths()
from backend.training.datasets.sd_dataset_config import build_sd_scripts_dataset_config, normalize_subset_timestep_offsets
from backend.training.config import toml_writer
config = json.load(sys.stdin)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / config['train_data_dir']
    for name in ('10_closeup', '20_wide'):
        (root / name).mkdir(parents=True)
    config['train_data_dir'] = str(root)
    dataset = build_sd_scripts_dataset_config(config, normalize_subset_timestep_offsets(config['subset_timestep_offsets']))
    output = Path(tmp) / 'dataset.toml'
    output.write_text(toml_writer.dumps(dataset), encoding='utf-8')
    parsed = tomllib.loads(output.read_text(encoding='utf-8'))
    print(json.dumps({Path(item['image_dir']).name: item.get('custom_attributes', {}) for item in parsed['datasets'][0]['subsets']}))
`], { cwd: ROOT, input: JSON.stringify(app._collectTrainingPayload()), encoding: 'utf8', timeout: 30000 });
  assert.deepEqual(JSON.parse(result), { '10_closeup': {}, '20_wide': { timestep_sampling: { offset: 0.1 } } });
});
