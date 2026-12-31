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

  // Invalid draft uses actionLabel for startWithoutApply and opens subset workbench on secondary
  let openedWorkbench = 0;
  h.app.openSubsetWorkbench = () => { openedWorkbench += 1; };
  h.app.datasetRepeatDrafts = { '8_alpha': '0' };
  const invalidPromise = h.app.confirmPendingDatasetRepeatBeforeStart();
  assert.equal(h.app.confirmDialog.actionLabel, dictionary.datasetRepeat.startWithoutApply);
  assert.equal(h.app.confirmDialog.secondaryLabel, dictionary.datasetRepeat.editDrafts);
  await h.app.confirmSecondaryAction();
  h.app.confirmAfterClose();
  assert.equal(await invalidPromise, false);
  assert.equal(openedWorkbench, 1);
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

test('subset orb states, segmented ring, edge snapping, persistence and workbench slider work accurately', async () => {
  const { createMemoryStorage } = require('./helpers.cjs');
  const localStorage = createMemoryStorage();
  const { window } = loadFrontend(['training/dataset-repeat', 'training/timestep-preview', 'training/subset-workbench'], {
    window: { innerWidth: 1200, innerHeight: 800 },
    document: { getElementById: () => null },
    localStorage, setTimeout, clearTimeout,
  });
  const app = Object.assign({}, window.datasetRepeatMixin, window.trainingTimestepPreview, window.subsetWorkbenchMixin, {
    currentRoute: 'train-basic',
    _trainFormMountedRoute: 'train-basic',
    form: { model_train_type: 'anima-lora', train_data_dir: 'train', timestep_sampling: 'sigmoid', subset_timestep_offsets: {} },
    stepEstimate: null,
    stepEstimateLoading: false,
    _stepEstimateTrainDataDir: 'train',
    datasetRepeatDrafts: {},
    datasetRepeatDraftDir: null,
    datasetRepeatApplying: false,
    datasetRepeatFailure: null,
    trainingActive: false,
    _setFieldSource() {}, _persistProfileFieldSources() {}, pushHistory() {}, updateToml() {},
    t: key => key.split('.').reduce((value, part) => value?.[part], dictionary) ?? key,
  });

  // Visibility: training route across all profiles (including Krea 2 ameCORE)
  assert.equal(app.subsetOrbVisible(), true);
  app.form.model_train_type = 'krea2-lora';
  assert.equal(app.subsetOrbVisible(), true);
  app.form.model_train_type = 'anima-lora';
  app.currentRoute = 'history';
  assert.equal(app.subsetOrbVisible(), false);
  app.currentRoute = 'train-basic';

  // 6 states & badge tones
  assert.equal(app.subsetOrbState(), 'empty');
  assert.equal(app.subsetOrbCenterText(), '0');
  assert.equal(app.subsetOrbBadgeTone(), '');

  app.stepEstimateLoading = true;
  assert.equal(app.subsetOrbState(), 'loading');
  app.stepEstimateLoading = false;

  app.stepEstimate = { subsets: [{ name: '5_alpha', repeats: 5, image_count: 20, sample_count: 100, is_reg: false }] };
  assert.equal(app.subsetOrbState(), 'single');
  assert.equal(app.subsetOrbSegments().length, 1);
  assert.equal(app.subsetOrbSegments()[0].ratio, 1);
  const singleRingSvg = app.subsetOrbRingHtml();
  assert.match(singleRingSvg, /^<svg class="subset-orb-ring" viewBox="0 0 52 52"/);
  assert.match(singleRingSvg, /class="subset-orb-ring-seg"[^>]*stroke="var\(--subset-color-1\)"/);

  app.stepEstimate = {
    subsets: [
      { name: '5_alpha', repeats: 5, image_count: 20, sample_count: 100, is_reg: false },
      { name: '10_beta', repeats: 10, image_count: 30, sample_count: 300, is_reg: false },
    ],
  };
  assert.equal(app.subsetOrbState(), 'multi');
  const segs = app.subsetOrbSegments();
  assert.equal(segs.length, 2);
  assert.equal(segs[0].ratio, 0.25);
  assert.equal(segs[1].ratio, 0.75);
  const multiRingSvg = app.subsetOrbRingHtml();
  assert.equal((multiRingSvg.match(/class="subset-orb-ring-seg"/g) || []).length, 2);
  assert.match(multiRingSvg, /stroke="var\(--subset-color-2\)"/);

  // 11-subset wrap avoids first/last color collision on the closed ring
  assert.equal(app.subsetColorForIndex(10, 11), 'var(--subset-color-2)');
  assert.equal(app.subsetColorForIndex(10, 12), 'var(--subset-color-1)');

  // Hover peek items cap visible subsets at 8 and append a single summary row when exceeded
  const peekItems = app.subsetOrbPeekItems();
  assert.equal(peekItems.length, 2);
  assert.equal(peekItems[0].imagesText, '20 张图');
  assert.equal(peekItems[0].shareText, '25.0%');
  assert.equal(peekItems[0].offsetText, '');
  assert.equal(app.subsetOrbPeekHasOffset(), false);
  assert.equal(app.subsetWorkbenchFooterStatusText(), '');

  // Badge tone precedence: accent (small offset) < changed (repeat draft) < warning (|offset|>0.5) < danger (invalid/failure)
  app.form.subset_timestep_offsets = { '5_alpha': 0.2 };
  assert.equal(app.subsetOrbBadgeTone(), 'accent');
  assert.equal(app.subsetOrbPeekHasOffset(), true);
  assert.equal(app.subsetOrbPeekItems()[0].offsetText, '+0.2');
  assert.equal(app.subsetWorkbenchOffsetBadge('5_alpha'), '+0.2');
  // Unsupported timestep_sampling suppresses offset highlights in peek & master badge consistently
  app.form.timestep_sampling = 'uniform';
  assert.equal(app.subsetOrbPeekHasOffset(), false);
  assert.equal(app.subsetOrbPeekItems()[0].offsetText, '');
  assert.equal(app.subsetWorkbenchOffsetBadge('5_alpha'), '');
  app.form.timestep_sampling = 'sigmoid';
  app.setDatasetRepeatDraft(app.stepEstimate.subsets[0], '8');
  assert.equal(app.subsetOrbBadgeTone(), 'changed');
  assert.match(app.subsetWorkbenchFooterStatusText(), /1/);
  app.form.subset_timestep_offsets = { '5_alpha': -0.7 };
  assert.equal(app.subsetOrbBadgeTone(), 'warning');
  app.setDatasetRepeatDraft(app.stepEstimate.subsets[0], '0');
  assert.equal(app.subsetOrbBadgeTone(), 'danger');
  assert.equal(app.subsetWorkbenchFooterStatusText(), dictionary.datasetRepeat.invalidRow);
  app.resetDatasetRepeatDrafts();
  app.form.subset_timestep_offsets = {};

  app.trainingActive = true;
  assert.equal(app.subsetOrbState(), 'locked');
  assert.match(app.subsetOrbRingHtml(), /stroke="var\(--text-tertiary\)" opacity="0\.45"/);
  assert.equal(app.subsetWorkbenchFooterStatusText(), dictionary.datasetRepeat.locked);
  app.trainingActive = false;

  // Four-edge snapping + { side, yRatio } persistence
  const { snapCoordsToEdge, SUBSET_ORB_STORAGE_KEY, quantizeOffsetSliderValue } = app._subsetWorkbenchHelpers;
  const bounds = { left: 200, top: 0, width: 800, height: 600, minX: 214, maxX: 934, minY: 14, maxY: 534 };
  const snapLeft = snapCoordsToEdge(220, 274, bounds);
  assert.equal(snapLeft.side, 'left');
  assert.equal(snapLeft.x, 214);
  assert.equal(snapLeft.yRatio, 0.5);

  const snapTop = snapCoordsToEdge(574, 18, bounds);
  assert.equal(snapTop.side, 'top');
  assert.equal(snapTop.y, 14);

  const snapBottom = snapCoordsToEdge(574, 528, bounds);
  assert.equal(snapBottom.side, 'bottom');
  assert.equal(snapBottom.y, 534);

  localStorage.setItem(SUBSET_ORB_STORAGE_KEY, JSON.stringify({ side: 'left', yRatio: 0.5 }));
  app.initSubsetOrb();
  assert.equal(app.subsetOrbSide, 'left');
  assert.equal(app.subsetOrbYRatio, 0.5);
  assert.match(app.subsetOrbPeekClass(), /orb-peek--right/);

  // Workbench selection tracking across rename
  app.openSubsetWorkbench('5_alpha');
  assert.equal(app.subsetWorkbenchOpen, true);
  assert.equal(app.subsetWorkbenchSelectedSubset().name, '5_alpha');
  app._syncSubsetWorkbenchSelectionAfterRename([{ oldName: '5_alpha', newName: '8_alpha' }]);
  assert.equal(app.subsetWorkbenchSelectedName, '8_alpha');

  // Bipolar slider quantization & zero snap
  assert.equal(quantizeOffsetSliderValue(0.03), 0);
  assert.equal(quantizeOffsetSliderValue(-0.04), 0);
  assert.equal(quantizeOffsetSliderValue(0.24), 0.25);
  assert.equal(quantizeOffsetSliderValue(-0.63, true), -0.63);
  assert.equal(quantizeOffsetSliderValue(1.5), 1);

  app.setSubsetTimestepOffset('5_alpha', 0.4);
  assert.equal(app.subsetOffsetSliderPercent('5_alpha'), 70);
  app.handleSubsetOffsetSliderDblClick('5_alpha');
  assert.equal(app.subsetTimestepOffsetValue('5_alpha'), '');

  // Escape in repeat input: intercepts only when drafts exist, lets dialog close otherwise
  let prevented = 0;
  app.setDatasetRepeatDraft(app.stepEstimate.subsets[0], '9');
  app.handleDatasetRepeatKeydown(app.stepEstimate.subsets[0], { key: 'Escape', preventDefault() { prevented++; } });
  assert.equal(prevented, 1);
  assert.equal(app.datasetRepeatHasDraft(), false);
  app.handleDatasetRepeatKeydown(app.stepEstimate.subsets[0], { key: 'Escape', preventDefault() { prevented++; } });
  assert.equal(prevented, 1, 'Escape without draft must bubble to close dialog');

  // Slider drag skips duplicate TOML writes when quantized value is unchanged
  const listeners = new Map();
  window.addEventListener = (type, fn) => listeners.set(type, fn);
  window.removeEventListener = (type) => listeners.delete(type);
  let tomlUpdates = 0, historyPushes = 0;
  app.updateToml = () => { tomlUpdates++; };
  app.pushHistory = () => { historyPushes++; };
  const track = { getBoundingClientRect: () => ({ left: 0, width: 200 }) };
  app.handleSubsetOffsetSliderPointerDown('5_alpha', {
    button: 0, pointerId: 1, clientX: 150, shiftKey: false, currentTarget: track, preventDefault() {},
  });
  assert.equal(app.subsetTimestepOffsetValue('5_alpha'), 0.5);
  assert.equal(tomlUpdates, 1);
  listeners.get('pointermove')?.({ pointerId: 1, clientX: 151, shiftKey: false });
  assert.equal(tomlUpdates, 1, 'Unchanged quantized value must not trigger updateToml');
  listeners.get('pointerup')?.({ pointerId: 1 });
  assert.equal(historyPushes, 1);

  // disposeSubsetOrb resets dragging & click-suppression flags
  app.subsetOrbDragging = true;
  app._subsetOrbSuppressClick = true;
  app.disposeSubsetOrb();
  assert.equal(app.subsetOrbDragging, false);
  assert.equal(app._subsetOrbSuppressClick, false);

  // suspendTrainForm closes open subset workbench & timestep preview on route leave
  const { TRAINING_CORE_SCRIPTS } = require('./helpers.cjs');
  const coreCtx = loadFrontend([...TRAINING_CORE_SCRIPTS, 'training/subset-workbench'], {
    window: {}, document: { getElementById: () => null }, setTimeout, clearTimeout,
  });
  const suspendApp = Object.assign({}, coreCtx.window.trainingCoreMixin, coreCtx.window.subsetWorkbenchMixin, {
    _trainFormMountedRoute: 'train-basic',
    _activeTrainType: 'anima-lora',
    form: { model_train_type: 'anima-lora' },
    subsetWorkbenchOpen: true,
    timestepPreviewOpen: true,
    _cancelKreaDitFormatCheck() {}, _invalidateTrainingPickers() {}, _cancelScheduledTrainTypeSwitch() {},
    _captureProfileDraft() {}, _persistProfileDrafts() {}, _persistProfileFieldSources() {},
    _persistActiveTrainingForm() {}, _saveTrainingScrollPosition() {}, _cancelTrainingPreflight() {},
    _cancelPendingPreviewTimers() {}, stopSectionScroll() {},
  });
  suspendApp.suspendTrainForm('train-basic');
  assert.equal(suspendApp.subsetWorkbenchOpen, false);
  assert.equal(suspendApp.timestepPreviewOpen, false);

  // Dialog stacking order in index.html: subsetWorkbenchDialog precedes timestepPreviewDialog
  const html = readRepo('frontend/index.html');
  const wbIdx = html.indexOf('id="subsetWorkbenchDialog"');
  const tsIdx = html.indexOf('id="timestepPreviewDialog"');
  assert.ok(wbIdx > 0 && tsIdx > 0 && wbIdx < tsIdx, 'subsetWorkbenchDialog must precede timestepPreviewDialog');
});

test('subset workbench avoids selection jump during rename, persists interrupted slider drags, normalizes orb ring, and caps peek rows', async () => {
  // 1) Renaming a non-first subset keeps selection on it until refreshStepEstimate resolves
  const h = application(
    { status: 'success', data: { applied: [{ oldName: '2_beta', newName: '3_beta', repeats: 3 }] } },
    ['5_alpha', '3_beta'],
  );
  const { window: wbWin } = loadFrontend(['training/subset-workbench'], {
    window: { innerWidth: 1200, innerHeight: 800 },
    document: { getElementById: () => null },
    setTimeout, clearTimeout,
  });
  Object.assign(h.app, wbWin.subsetWorkbenchMixin);
  h.app.datasetRepeatDrafts = { '2_beta': '3' };
  h.app.subsetWorkbenchSelectedName = '2_beta';
  h.state.estimatePending = deferred();

  const applying = h.app.applyDatasetRepeatChanges();
  // Flush microtasks so /dataset-repeat finishes while /estimate is still pending
  for (let i = 0; i < 6; i++) await Promise.resolve();
  assert.equal(h.app.datasetRepeatApplying, true);
  assert.equal(h.app.datasetRepeatReadOnly(), true);
  assert.equal(h.app.datasetRepeatCanApply(), false);
  assert.equal(h.app.subsetWorkbenchSelectedName, '2_beta');
  assert.equal(h.app.subsetWorkbenchSelectedSubset().name, '2_beta');
  assert.equal(h.app.subsetTimestepOffsetNumber('2_beta'), -0.1);
  assert.equal(h.app.datasetRepeatDrafts['2_beta'], '3');
  // Duplicate click while /estimate is still in flight must be blocked
  assert.equal(await h.app.applyDatasetRepeatChanges(), false);
  assert.deepEqual(h.requests.map(item => item.url), ['/api/training/dataset-repeat', '/api/training/estimate']);

  h.state.estimatePending.resolve({
    ok: true,
    json: async () => ({ status: 'success', data: { subsets: [subset('5_alpha', 5), subset('3_beta', 3)] } }),
  });
  await applying;
  assert.equal(h.app.datasetRepeatApplying, false);
  assert.equal(h.app.datasetRepeatReadOnly(), false);
  assert.equal(h.app.subsetWorkbenchSelectedName, '3_beta');
  assert.equal(h.app.subsetWorkbenchSelectedSubset().name, '3_beta');
  assert.equal(h.app.subsetTimestepOffsetNumber('3_beta'), -0.1);
  assert.deepEqual(plain(h.app.form.subset_timestep_offsets), { '5_alpha': 0.2, '3_beta': -0.1 });
  assert.deepEqual(plain(h.app.datasetRepeatDrafts), {});

  // 1b) If /estimate fails after a successful rename, offsets still migrate and are not wiped
  const hFail = application(
    { status: 'success', data: { applied: [{ oldName: '2_beta', newName: '3_beta', repeats: 3 }] } },
    ['5_alpha', '3_beta'],
  );
  Object.assign(hFail.app, wbWin.subsetWorkbenchMixin);
  hFail.app.datasetRepeatDrafts = { '2_beta': '3' };
  hFail.app.subsetWorkbenchSelectedName = '2_beta';
  hFail.state.estimatePending = deferred();
  const applyingFail = hFail.app.applyDatasetRepeatChanges();
  for (let i = 0; i < 6; i++) await Promise.resolve();
  assert.equal(hFail.app.datasetRepeatApplying, true);
  hFail.state.estimatePending.reject(new Error('estimate offline'));
  await applyingFail;
  assert.equal(hFail.app.datasetRepeatApplying, false);
  assert.equal(hFail.app.subsetWorkbenchSelectedName, '3_beta');
  assert.deepEqual(plain(hFail.app.form.subset_timestep_offsets), { '5_alpha': 0.2, '3_beta': -0.1 });
  assert.deepEqual(plain(hFail.app.datasetRepeatDrafts), {});

  // 2) Interrupting slider drag via closeSubsetWorkbench / disposeSubsetOrb persists and pushes history once
  const listeners = new Map();
  wbWin.addEventListener = (type, fn) => listeners.set(type, fn);
  wbWin.removeEventListener = (type) => listeners.delete(type);
  let persistCount = 0, historyCount = 0;
  h.app.form.timestep_sampling = 'sigmoid';
  h.app.form.subset_timestep_offsets = {};
  h.app._persistProfileFieldSources = () => { persistCount++; };
  h.app.pushHistory = () => { historyCount++; };
  const track = { getBoundingClientRect: () => ({ left: 0, width: 200 }) };

  h.app.handleSubsetOffsetSliderPointerDown('3_beta', {
    button: 0, pointerId: 7, clientX: 160, shiftKey: false, currentTarget: track, preventDefault() {},
  });
  assert.equal(h.app.subsetTimestepOffsetValue('3_beta'), 0.6);
  // Interrupt via Escape / close before pointerup
  h.app.closeSubsetWorkbench();
  assert.equal(persistCount, 1);
  assert.equal(historyCount, 1);
  // Repeated cleanup or late pointerup must be idempotent
  h.app.disposeSubsetOrb();
  listeners.get('pointerup')?.({ pointerId: 7 });
  assert.equal(persistCount, 1);
  assert.equal(historyCount, 1);

  // 3) subsetOrbSegments normalizes arcs after min-arc clamping so segments never exceed circumference or overlap
  const { SUBSET_ORB_RING_CIRC, SUBSET_ORB_PEEK_MAX } = h.app._subsetWorkbenchHelpers;
  const assertSegmentsFit = (subsets) => {
    h.app.stepEstimate = { subsets };
    const segs = h.app.subsetOrbSegments();
    assert.equal(segs.length, subsets.length);
    const gap = Math.min(2.6, SUBSET_ORB_RING_CIRC / (subsets.length * 4));
    let arcSum = 0;
    for (let i = 0; i < segs.length; i++) {
      const [arc, rest] = segs[i].dasharray.split(' ').map(Number);
      const start = -Number(segs[i].dashoffset);
      assert.ok(arc > 0 && rest > 0, `segment ${i} must have positive arc and rest`);
      arcSum += arc;
      if (i + 1 < segs.length) {
        const nextStart = -Number(segs[i + 1].dashoffset);
        assert.ok(start + arc <= nextStart + 0.02, `segment ${i} overlaps segment ${i + 1}`);
      } else {
        assert.ok(start + arc + gap <= SUBSET_ORB_RING_CIRC + 0.05, 'segments exceed ring circumference');
      }
    }
    assert.ok(arcSum + gap * subsets.length <= SUBSET_ORB_RING_CIRC + 0.1);
  };
  // Skewed sample ratio: 1 huge + 15 tiny subsets
  assertSegmentsFit([
    { name: '10_huge', repeats: 10, image_count: 1000, sample_count: 10000, is_reg: false },
    ...Array.from({ length: 15 }, (_, i) => ({
      name: `1_tiny_${i}`, repeats: 1, image_count: 1, sample_count: 1, is_reg: false,
    })),
  ]);
  // Many subsets: 60 equal subsets
  assertSegmentsFit(Array.from({ length: 60 }, (_, i) => ({
    name: `1_many_${i}`, repeats: 1, image_count: 5, sample_count: 5, is_reg: false,
  })));

  // 4) subsetOrbPeekItems shows exact list up to 8 and caps >8 with a single overflow summary row
  h.app.stepEstimate = {
    subsets: Array.from({ length: SUBSET_ORB_PEEK_MAX }, (_, i) => ({
      name: `1_s${i}`, repeats: 1, image_count: 10, sample_count: 10, is_reg: false,
    })),
  };
  assert.equal(h.app.subsetOrbPeekItems().length, SUBSET_ORB_PEEK_MAX);
  assert.equal(h.app.subsetOrbPeekItems().some(item => item.isOverflow), false);

  h.app.stepEstimate = {
    subsets: Array.from({ length: 10 }, (_, i) => ({
      name: `1_s${i}`, repeats: 1, image_count: 10, sample_count: 10, is_reg: false,
    })),
  };
  const capped = h.app.subsetOrbPeekItems();
  assert.equal(capped.length, SUBSET_ORB_PEEK_MAX + 1);
  const overflow = capped[capped.length - 1];
  assert.equal(overflow.isOverflow, true);
  assert.equal(overflow.displayName, '另有 2 个子集');
  assert.equal(overflow.imagesText, '20 张图');
  assert.equal(overflow.shareText, '20.0%');
});
