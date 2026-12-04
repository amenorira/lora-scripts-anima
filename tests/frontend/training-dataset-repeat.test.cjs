const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, readRepo, deferred } = require('./helpers.cjs');

const dictionary = JSON.parse(readRepo('frontend/i18n/zh-CN.json'));
const subset = (name, repeats = 1) => ({ name, repeats, image_count: 1, sample_count: repeats, is_reg: false });
function application(result, names) {
  const requests = [], toasts = [], state = { result, names };
  const { window } = loadFrontend(['training/dataset-repeat', 'training/preflight', 'training/timestep-preview', 'shared/confirmation-dialog'], {
    window: {}, setTimeout, clearTimeout,
    fetch: async (url, options) => {
      requests.push({ url, body: JSON.parse(options.body) });
      if (url.endsWith('/dataset-repeat') && state.pending) return state.pending.promise;
      if (url.endsWith('/estimate') && state.estimatePending) return state.estimatePending.promise;
      return { ok: true, json: async () => url.endsWith('/estimate')
        ? { status: 'success', data: state.estimateData || { subsets: state.names.map(name => subset(name)) } } : state.result };
    },
  });
  const app = Object.assign({}, window.datasetRepeatMixin, window.trainingPreflight, window.trainingTimestepPreview, window.confirmationDialogMixin, {
    form: { model_train_type: 'anima-lora', train_data_dir: 'train',
      subset_timestep_offsets: { '5_alpha': 0.2, '2_beta': -0.1 } },
    stepEstimate: { subsets: [subset('5_alpha', 5), subset('2_beta', 2)] },
    _stepEstimateTrainDataDir: 'train',
    datasetRepeatDrafts: { '5_alpha': '8', '2_beta': '3' },
    datasetRepeatLastApplied: { dir: 'train', items: [{ oldName: '1_old', newName: '2_old' }] },
    datasetRepeatFailure: null, datasetRepeatApplying: false,
    _refreshSubsetTimestepEditor() {}, _setFieldSource() {}, _persistProfileFieldSources() {},
    _persistProfileDrafts() {}, pushHistory() {}, updateToml() {},
    $refs: { confirmBody: { scrollTop: 0 }, confirmDetails: { scrollTop: 0 } },
    t: (key, fallback) => key.split('.').reduce((value, part) => value?.[part], dictionary) ?? fallback ?? key,
    toast: (...args) => toasts.push(args),
  });
  return { app, state, requests, toasts };
}

const recovery = (oldName, currentName) => ({ oldName, currentName,
  originalPath: `C:/train/${oldName}`, currentPath: `C:/train/${currentName}` });
const failed = (code, items = []) => ({ status: 'fail', data: { errorCode: code,
  errorParams: { names: '5_alpha, 2_beta', reason: 'in use $&' }, recovery: items } });
const plain = value => JSON.parse(JSON.stringify(value));

test('partial rollback clears stale state and affected offsets, rescans and reports actual paths', async () => {
  for (const currentName of ['8_alpha', '.repeat_tmp_test']) {
    const h = application(failed('rollbackFailed', [recovery('5_alpha', currentName)]),
      currentName.startsWith('.') ? ['2_beta'] : [currentName, '2_beta']);
    await h.app.applyDatasetRepeatChanges();
    assert.deepEqual(plain(h.app.datasetRepeatDrafts), {});
    assert.equal(h.app.datasetRepeatLastApplied, null);
    assert.equal(h.app.datasetRepeatApplying, false);
    assert.deepEqual(plain(h.app.form.subset_timestep_offsets), { '2_beta': -0.1 });
    assert.deepEqual(h.requests.map(item => item.url), ['/api/training/dataset-repeat', '/api/training/estimate']);
    assert.ok(h.app.datasetRepeatFailureText().includes(`C:/train/${currentName} → C:/train/5_alpha`));
    assert.match(h.toasts[0][0], /in use \$&/);
    h.state.names = ['5_alpha', '2_beta'];
    await h.app.refreshStepEstimate();
    assert.equal(h.app.form.subset_timestep_offsets['5_alpha'], undefined);
    assert.equal(h.app.datasetRepeatReadOnly(), false);
  }
});

test('complete rollback keeps retry drafts and undo while refreshing the disk listing', async () => {
  const h = application(failed('renameFailed'), ['5_alpha', '2_beta']);
  const last = h.app.datasetRepeatLastApplied;
  await h.app.applyDatasetRepeatChanges();
  assert.deepEqual(plain(h.app.datasetRepeatDrafts), { '5_alpha': '8', '2_beta': '3' });
  assert.equal(h.app.datasetRepeatLastApplied, last);
  assert.equal(h.app.datasetRepeatFailure, null);
  assert.equal(h.requests.length, 2);
});

test('late partial failure updates the original dataset draft without touching an unrelated form', async () => {
  const h = application(failed('rollbackFailed', [recovery('5_alpha', '.repeat_tmp_test')]), ['2_beta']);
  h.state.pending = deferred();
  h.app._profileFormDrafts = { 'anima-lora': { ...h.app.form } };
  const pending = h.app.applyDatasetRepeatChanges();
  h.app.form = { model_train_type: 'moss-image-lora', train_data_dir: 'other', subset_timestep_offsets: { '5_alpha': 0.8 } };
  h.state.pending.resolve({ ok: true, json: async () => h.state.result });
  await pending;
  assert.equal(h.app.datasetRepeatFailureText(), '');
  assert.deepEqual(plain(h.app.datasetRepeatDrafts), {});
  assert.deepEqual(plain(h.app.form.subset_timestep_offsets), { '5_alpha': 0.8 });
  assert.deepEqual(plain(h.app._profileFormDrafts['anima-lora'].subset_timestep_offsets), { '2_beta': -0.1 });
  h.app.form.train_data_dir = 'train';
  assert.match(h.app.datasetRepeatFailureText(), /\.repeat_tmp_test/);
});

test('successful renames update all profiles using that dataset after a profile switch', async () => {
  const h = application({ status: 'success', data: { applied: [{ oldName: '5_alpha', newName: '8_alpha', repeats: 8 }] } },
    ['8_alpha', '2_beta']);
  h.state.pending = deferred();
  h.app._profileFormDrafts = { 'anima-lora': { ...h.app.form } };
  const pending = h.app.applyDatasetRepeatChanges();
  h.app.form = { model_train_type: 'moss-image-lora', train_data_dir: 'train',
    subset_timestep_offsets: { '5_alpha': 0.8, '2_beta': -0.2 } };
  h.state.pending.resolve({ ok: true, json: async () => h.state.result });
  await pending;
  assert.equal(h.app.form.subset_timestep_offsets['8_alpha'], 0.8);
  assert.equal(h.app._profileFormDrafts['anima-lora'].subset_timestep_offsets['8_alpha'], 0.2);
  assert.equal(h.app._profileFormDrafts['anima-lora'].subset_timestep_offsets['5_alpha'], undefined);
});

test('unknown request outcomes discard unreliable drafts, undo and offsets and rescan', async () => {
  const h = application(null, ['5_alpha', '2_beta']);
  h.state.pending = deferred();
  const pending = h.app.applyDatasetRepeatChanges();
  h.state.pending.reject(new Error('connection lost'));
  await pending;
  assert.equal(h.app.datasetRepeatLastApplied, null);
  assert.deepEqual(plain(h.app.datasetRepeatDrafts), {});
  assert.deepEqual(plain(h.app.form.subset_timestep_offsets), {});
  assert.match(h.app.datasetRepeatFailureText(), /connection lost/);
  assert.equal(h.requests.length, 2);
});

test('in-place prefix, step delta (including reg), balance drafts and reset-all offsets compute accurately', () => {
  const h = application({ status: 'success', data: { applied: [] } }, []);
  h.app.stepEstimate = {
    batch_size: 2,
    gradient_accumulation_steps: 1,
    gpu_processes: 1,
    epochs: 10,
    subsets: [
      { name: '3_main', repeats: 3, image_count: 60, sample_count: 180, is_reg: false },
      { name: '2_detail', repeats: 2, image_count: 20, sample_count: 40, is_reg: false },
    ],
  };
  h.app.datasetRepeatDrafts = {};
  assert.equal(h.app.datasetRepeatDisplayPrefix(h.app.stepEstimate.subsets[1]), '2');
  assert.equal(h.app.datasetRepeatDisplayRest(h.app.stepEstimate.subsets[1]), '_detail');
  assert.equal(h.app.datasetRepeatStepDelta(), 0);

  h.app.balanceDatasetRepeatDrafts();
  assert.equal(h.app.datasetRepeatDrafts['2_detail'], '9');
  assert.equal(h.app.datasetRepeatDrafts['3_main'], undefined);
  assert.equal(h.app.datasetRepeatDisplayPrefix(h.app.stepEstimate.subsets[1]), '9');
  assert.equal(h.app.datasetRepeatStepDelta(), 700);

  // Regularization subsets double effective samples per epoch when repeats=1
  h.app.stepEstimate.subsets.push({ name: '1_reg', repeats: 1, image_count: 100, sample_count: 220, is_reg: true });
  assert.equal(h.app.datasetRepeatStepDelta(), 1400);

  // Bucketed batch_size > 1 suppresses step delta to avoid opposite-sign estimates; batch_size === 1 stays exact
  h.app.stepEstimate.enable_bucket = true;
  assert.equal(h.app.datasetRepeatStepDelta(), 0);
  h.app.stepEstimate.batch_size = 1;
  assert.equal(h.app.datasetRepeatStepDelta(), 2800);
  h.app.stepEstimate.enable_bucket = false;
  h.app.stepEstimate.batch_size = 2;

  // Regularization repeat-group boundary: 1 train img (10 -> 11) with 2 reg imgs x 10 repeats jumps 20 -> 31 (+11 steps)
  h.app.stepEstimate = {
    batch_size: 1,
    gradient_accumulation_steps: 1,
    gpu_processes: 1,
    epochs: 1,
    enable_bucket: false,
    subsets: [
      { name: '10_char', repeats: 10, image_count: 1, sample_count: 10, is_reg: false },
      { name: '10_reg', repeats: 10, image_count: 1, unused_images: 1, sample_count: 10, is_reg: true },
    ],
  };
  h.app.datasetRepeatDrafts = { '10_char': '11' };
  assert.equal(h.app.datasetRepeatStepDelta(), 11);
  // Reducing train repeats below first reg repeat group keeps 10 reg samples (1 + 10 = 11 vs 20 -> -9 steps)
  h.app.datasetRepeatDrafts = { '10_char': '1' };
  assert.equal(h.app.datasetRepeatStepDelta(), -9);
  // Multi-GPU, grad accumulation, and multi-epoch scaling with multiple reg subsets
  h.app.stepEstimate = {
    batch_size: 2,
    gradient_accumulation_steps: 2,
    gpu_processes: 2,
    epochs: 3,
    enable_bucket: false,
    subsets: [
      { name: '10_char', repeats: 10, image_count: 2, sample_count: 20, is_reg: false },
      { name: '10_reg_a', repeats: 10, image_count: 2, unused_images: 0, sample_count: 20, is_reg: true },
      { name: '5_reg_b', repeats: 5, image_count: 0, unused_images: 3, sample_count: 0, is_reg: true },
    ],
  };
  // applied: train=20, reg=20 -> total=40 -> ceil(40/8)=5; preview (r=11): train=22, reg=25 -> total=47 -> ceil(47/8)=6; delta=(6-5)*3=+3
  h.app.datasetRepeatDrafts = { '10_char': '11' };
  assert.equal(h.app.datasetRepeatStepDelta(), 3);

  // Already balanced high-repeat subsets must not shrink
  h.app.stepEstimate.subsets = [
    { name: '10_char', repeats: 10, image_count: 40, sample_count: 400, is_reg: false },
    { name: '20_detail', repeats: 20, image_count: 20, sample_count: 400, is_reg: false },
  ];
  h.app.datasetRepeatDrafts = {};
  h.app.balanceDatasetRepeatDrafts();
  assert.deepEqual(plain(h.app.datasetRepeatDrafts), {});

  h.app.form.timestep_sampling = 'sigmoid';
  assert.equal(h.app.subsetTimestepOffsetActiveCount(), 0);
  h.app.form.subset_timestep_offsets = { '10_char': 0.25, '20_detail': -0.6 };
  assert.equal(h.app.subsetTimestepOffsetInputValue('10_char'), '+0.25');
  assert.equal(h.app.subsetTimestepOffsetHasLarge(), true);
  h.app.resetAllSubsetTimestepOffsets();
  assert.deepEqual(plain(h.app.form.subset_timestep_offsets), {});
});

test('confirmPendingDatasetRepeatBeforeStart works with real confirmation dialog while trainingStarting is true', async () => {
  const h = application(
    { status: 'success', data: { applied: [{ oldName: '5_alpha', newName: '8_alpha', repeats: 8 }] } },
    ['8_alpha', '2_beta'],
  );
  h.app.trainingStarting = true;
  h.app.datasetRepeatDrafts = { '5_alpha': '8' };

  const confirmPromise = h.app.confirmPendingDatasetRepeatBeforeStart();
  assert.equal(h.app.showConfirmModal, true);
  assert.equal(h.app.confirmDialog.actionLabel, dictionary.datasetRepeat.applyAndStart);
  assert.equal(h.app.confirmDialog.secondaryLabel, dictionary.datasetRepeat.startWithoutApply);
  assert.equal(h.app.confirmDialog.fields[0].items.length, 1);
  await h.app.confirmAction();
  h.app.confirmAfterClose();
  assert.equal(await confirmPromise, true);
  assert.equal(h.requests.length, 2);

  // Failed apply blocks start
  const hFail = application(failed('renameFailed'), ['5_alpha', '2_beta']);
  hFail.app.trainingStarting = true;
  hFail.app.datasetRepeatDrafts = { '5_alpha': '8' };
  const failPromise = hFail.app.confirmPendingDatasetRepeatBeforeStart();
  await hFail.app.confirmAction();
  hFail.app.confirmAfterClose();
  assert.equal(await failPromise, false);

  // Secondary continues without renaming; cancel stops start
  h.app.datasetRepeatDrafts = { '8_alpha': '10' };
  const secondaryPromise = h.app.confirmPendingDatasetRepeatBeforeStart();
  await h.app.confirmSecondaryAction();
  h.app.confirmAfterClose();
  assert.equal(await secondaryPromise, true);
  assert.equal(h.requests.length, 2);

  const cancelPromise = h.app.confirmPendingDatasetRepeatBeforeStart();
  h.app.cancelConfirm();
  h.app.confirmAfterClose();
  assert.equal(await cancelPromise, false);

  // Stale estimate directory skips confirmation
  h.app._stepEstimateTrainDataDir = 'other_dir';
  assert.equal(await h.app.confirmPendingDatasetRepeatBeforeStart(), true);
  h.app._stepEstimateTrainDataDir = 'train';

  // Invalid draft uses actionLabel for startWithoutApply and focuses train_data_dir on secondary
  const focused = [];
  h.app.focusTrainingField = key => focused.push(key);
  h.app.datasetRepeatDrafts = { '8_alpha': '0' };
  const invalidPromise = h.app.confirmPendingDatasetRepeatBeforeStart();
  assert.equal(h.app.confirmDialog.actionLabel, dictionary.datasetRepeat.startWithoutApply);
  assert.equal(h.app.confirmDialog.secondaryLabel, dictionary.datasetRepeat.editDrafts);
  await h.app.confirmSecondaryAction();
  h.app.confirmAfterClose();
  assert.equal(await invalidPromise, false);
  assert.deepEqual(focused, ['train_data_dir']);
});

test('repeat drafts are scoped to their dataset directory and never rename a switched dataset', async () => {
  const h = application(
    { status: 'success', data: { applied: [{ oldName: '1_face', newName: '8_face', repeats: 8 }] } },
    ['1_face'],
  );
  const face = subset('1_face', 1);
  h.app.form.train_data_dir = 'dir_a';
  h.app._stepEstimateTrainDataDir = 'dir_a';
  h.app.stepEstimate = { subsets: [face] };
  h.app.datasetRepeatDrafts = {};
  h.app.datasetRepeatDraftDir = null;

  h.app.setDatasetRepeatDraft(face, '8');
  assert.equal(h.app.datasetRepeatHasDraft(), true);
  assert.equal(h.app.datasetRepeatInputValue(face), '8');

  // Switch to dataset B that also has a 1_face folder and finishes scanning
  h.app.form.train_data_dir = 'dir_b';
  h.app._stepEstimateTrainDataDir = 'dir_b';
  h.app.stepEstimate = { subsets: [subset('1_face', 1)] };

  assert.equal(h.app.datasetRepeatHasDraft(), false);
  assert.equal(h.app.datasetRepeatDirtyCount(), 0);
  assert.equal(h.app.datasetRepeatInputValue(h.app.stepEstimate.subsets[0]), '1');
  assert.equal(await h.app.confirmPendingDatasetRepeatBeforeStart(), true);
  assert.equal(h.app.showConfirmModal, false);
  assert.equal(h.requests.length, 0);
});

test('switching directory hides stale subsets and shows scanning state until new scan finishes', () => {
  const h = application({ status: 'success', data: { applied: [] } }, []);
  h.app.form.train_data_dir = 'dir_a';
  h.app._stepEstimateTrainDataDir = 'dir_a';
  h.app.stepEstimate = {
    subsets: [
      { name: '1_main', repeats: 1, image_count: 100, sample_count: 100, is_reg: false },
      { name: '1_face', repeats: 1, image_count: 10, sample_count: 10, is_reg: false },
    ],
  };
  h.app.resetDatasetRepeatDrafts();

  // Switch to dir_b before scan completes: hide stale dir_a list and show loading text
  h.app.form.train_data_dir = 'dir_b';
  assert.equal(h.app.datasetRepeatShowList(), false);
  assert.deepEqual(plain(h.app.datasetRepeatSubsets()), []);
  assert.equal(h.app.datasetRepeatEmptyText(), dictionary.datasetRepeat.loading);
  assert.equal(h.app.datasetRepeatCanApply(), false);
  h.app.balanceDatasetRepeatDrafts();
  assert.deepEqual(plain(h.app.datasetRepeatDrafts), {});
  assert.equal(h.app.datasetRepeatDraftDir, null);

  // Once dir_b scan completes, list reappears and balance uses dir_b counts (total 200 samples)
  h.app._stepEstimateTrainDataDir = 'dir_b';
  h.app.stepEstimate = {
    subsets: [
      { name: '1_main', repeats: 1, image_count: 10, sample_count: 10, is_reg: false },
      { name: '1_face', repeats: 1, image_count: 100, sample_count: 100, is_reg: false },
    ],
  };
  assert.equal(h.app.datasetRepeatShowList(), true);
  h.app.balanceDatasetRepeatDrafts();
  assert.deepEqual(plain(h.app.datasetRepeatDrafts), { '1_main': '10' });
  assert.equal(h.app.datasetRepeatTotalSamples(), 200);
});
