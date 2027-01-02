const test = require('node:test');
const assert = require('node:assert/strict');
const { TRAINING_CORE_SCRIPTS, composeMixins, loadFrontend, trainingFieldSections, createMemoryStorage } = require('./helpers.cjs');

const STEP_ESTIMATE_TEMPLATES = Object.fromEntries([
  ['stepsValue', '{steps}'], ['epochsValue', '{epochs}'], ['samplesValue', '{samples}'], ['batchesValue', '{batches}'],
  ['totalBatchMultiGpu', '{totalBatch},{gpus}'], ['totalBatchHint', '{batch},{accumulation},{totalBatch}'],
  ['totalBatchHintMultiGpu', '{batch},{accumulation},{gpus},{totalBatch}'], ['imageTerm', '{images},{repeats}'],
  ['imageExprSingle', '{trainImages},{repeats}'], ['imageExprMulti', '{trainImages},{trainTerms}'],
  ['regUnusedNote', '{unused}'], ['regExpr', '{regImages},{regTerms},{unusedNote}'],
  ['sampleSubject', '{samples}'], ['sampleSubjectCombined', '{samples}'],
  ['bucketExpr', '{sampleSubject},{buckets},{batch}'], ['batchExpr', '{sampleSubject},{batch}'],
  ['epochExpr', '{batches},{accumulation}'], ['epochExprMultiGpu', '{batches},{gpus},{accumulation}'],
  ['totalExpr', '{epochs},{steps}'], ['maxStepsExpr', '{epochs}'],
  ['headerTooltip', '{totalSteps},{stepsPerEpoch},{epochs}'], ['headerTooltipStepsMode', '{totalSteps},{stepsPerEpoch},{epochs}'],
].map(([k, p]) => [`stepEstimate.${k}`, `${k}(${p})`]));
const stepEstimateT = key => STEP_ESTIMATE_TEMPLATES[key] || key;

function application(profile, values = {}, globals = {}, { persist = false } = {}) {
  const context = loadFrontend(['shared/constants', 'shared/utils', 'app/config', ...TRAINING_CORE_SCRIPTS, 'training/toml', 'training/dataset-repeat', 'training/config-io', 'monitor/history-render'], {
    window: { TRAIN_SECTIONS: trainingFieldSections() }, document: { getElementById: () => null, querySelectorAll: () => [] }, btoa, TextEncoder, clearTimeout,
    requestAnimationFrame: callback => setTimeout(callback, 0), cancelAnimationFrame: clearTimeout,
    AbortController, ...globals,
  });
  const w = context.window;
  context.ROUTE_CONFIG = w.ROUTE_CONFIG;
  w.t = key => key;
  const app = Object.assign({}, w.utilsMixin, w.trainingCoreMixin, w.trainingTomlMixin, w.datasetRepeatMixin, w.trainingConfigIoMixin, w.monitorHistoryRenderMixin, {
    t: key => key, tMonitor: key => key, toast() {},
    ...(persist ? {} : { _persistProfileFieldSources() {}, _persistProfileDrafts() {} }),
    _scheduleProfileFieldWatchers() {},
    _allShowIfKeys: () => [], updateTomlDebounced() {}, updateToml() {},
    renderTrainingForm() {}, rebuildForm() {}, startProgress() {}, finishProgress() {},
    navigate() {}, historyReuseBusy: '', _reuseRequestSeq: 0,
    loadSystemCapabilities: async () => ({ backend: 'cuda', capabilities: {} }),
    $nextTick: callback => callback(),
  });
  app._profileFormDrafts = {};
  app._profileFieldSources = {};
  app._profileLockStashes = {};
  app._profileActiveLockedKeys = {};
  app._optimizerDrafts = {};
  app.formDefaults = app._buildFormDefaults(profile);
  app.form = { ...app.formDefaults, model_train_type: profile, ...values };
  app.formErrors = {};
  app.currentRoute = 'train-basic';
  app._activeTrainType = profile;
  app._replaceProfileFieldSources(profile, app.formDefaults, Object.keys(values), 'user');
  app._activateProfileLockStash(profile);
  app.formHistory = [{ ...app.form }];
  app.formHistoryIdx = 0;
  return app;
}

test('restored drafts retain their fields while incompatible network selections are normalized', () => {
  for (const [savedType, module, type, expected] of [
    ['sd-lora', 'networks.lora', 'anima-lora', 'networks.lora_anima'],
    ['sdxl-lora', 'networks.lora_anima', 'sdxl-lora', 'networks.lora'],
    ['anima-lora', 'lycoris.kohya', 'anima-lora', 'lycoris.kohya'],
    ['moss-image-lora', 'networks.lora_generic', 'moss-image-lora', 'networks.lora_generic'],
  ]) {
    const app = application('anima-lora', { model_train_type: savedType, network_module: module, learning_rate: '0.123' });
    app._initializeTrainingFormState('train-basic', true);
    assert.equal(app.form.model_train_type, type);
    assert.equal(app.form.network_module, expected);
    assert.equal(app.form.learning_rate, '0.123');
  }
});

function mountReactiveReadonlyWatchers(app) {
  // Load the shipped Alpine reactivity/watch implementation without starting
  // its DOM scan. Verify synchronous reconciliation and pure readonly watchers.
  const context = loadFrontend(['vendor/alpine.min', ...TRAINING_CORE_SCRIPTS], {
    window: { Element: class {} },
    document: { createElement: () => ({}), addEventListener() {}, querySelectorAll: () => [] },
    MutationObserver: class {}, queueMicrotask() {}, setTimeout, clearTimeout,
    requestAnimationFrame: callback => setTimeout(callback, 0), cancelAnimationFrame: clearTimeout,
  });
  context.queueMicrotask = queueMicrotask;
  const alpine = context.window.Alpine;
  const triggered = { calls: 0 };
  app.form = alpine.reactive(app.form);
  app.$nextTick = alpine.nextTick;
  app._watchTrainingState = (getter, callback) => context.window.trainingCoreMixin._watchTrainingState.call(app,
    getter, (...args) => { triggered.calls++; callback(...args); });
  app._reconcileTrainingForm({ mode: 'init' });
  app.setupReadonlyWatchers();
  return triggered;
}

test('optimizer drafts survive synchronous reconciliation and Alpine readonly watchers', async () => {
  const app = application('anima-lora', { optimizer_type: 'AdamW8bit', adafactor_relative_step: true });
  const triggered = mountReactiveReadonlyWatchers(app);
  const settle = () => app.$nextTick();
  try {
    await settle();
    app.setField('optimizer_type', 'AdaFactor');
    // Resolve synchronously against restored relative_step=false.
    assert.equal(app.form.learning_rate, '2e-5');
    assert.equal(app.form.adafactor_scale_parameter, false);
    await settle();
    assert.equal(app.form.learning_rate, '2e-5');
    app.setField('adafactor_relative_step', true);
    await settle();
    assert.ok(triggered.calls > 0);
    assert.equal(app.form.adafactor_scale_parameter, true);
    app.setField('adafactor_warmup_init', true);
    app.setField('adafactor_relative_step', false);
    await settle();
    assert.equal(app.form.adafactor_scale_parameter, false);
    assert.equal(app.form.adafactor_warmup_init, false);
    app.setField('adafactor_scale_parameter', true);
    app.setField('learning_rate', '0.123');
    app.setField('betas', '0.3, 0.4');
    app.setField('optimizer_args_custom', 'amsgrad=True');
    await settle();
    triggered.calls = 0;

    app.setField('optimizer_type', 'AdamW8bit');
    await settle();
    assert.ok(triggered.calls > 0);
    assert.equal(app.form.learning_rate, '2e-5');
    assert.equal(app.form.betas, '0.9, 0.999');
    assert.equal(app.form.optimizer_args_custom, '');
    assert.equal(app.form.adafactor_relative_step, true);
    assert.equal(app.form.adafactor_scale_parameter, true);
    assert.equal(app.form.adafactor_warmup_init, false);

    // Individual reset uses the same effective default and provenance as a switch.
    app.setField('betas', '0.1, 0.2');
    app.resetField('betas');
    await settle();
    assert.equal(app.form.betas, '0.9, 0.999');
    assert.equal(app.formDefaults.betas, '0.9, 0.999');
    assert.equal(app._fieldSources.betas, 'auto');

    app.setField('lr_scheduler', 'cosine');
    app.setField('optimizer_type', 'AdaFactor');
    await settle();
    assert.equal(app.form.learning_rate, '0.123');
    assert.equal(app.form.betas, '0.3, 0.4');
    assert.equal(app.form.optimizer_args_custom, 'amsgrad=True');
    assert.equal(app.form.adafactor_relative_step, false);
    assert.equal(app.form.adafactor_scale_parameter, true);
    assert.equal(app.form.adafactor_warmup_init, false);
    assert.equal(app._fieldSources.learning_rate, 'user');
    assert.equal(app.form.lr_scheduler, 'cosine');
    app.setField('adafactor_relative_step', true);
    await settle();
    assert.equal(app.form.lr_scheduler, 'constant');
    assert.equal(app.form.lr_warmup_steps, 0);
    app.setField('adafactor_relative_step', false);
    await settle();
    assert.equal(app.form.lr_scheduler, 'cosine');
  } finally {
    app._readonlyWatchers.forEach(dispose => dispose());
  }
});

test('Krea 2 quantization mutual exclusion and LyCORIS bypass/DoRA guards reconcile cleanly', () => {
  const app = application('krea2-lora', { network_module: 'lycoris.kohya', dora_wd: true });
  app._reconcileTrainingForm({ mode: 'init' });
  app.setField('fp8_scaled', true);
  assert.equal(app.form.fp8_scaled, true);
  assert.equal(app.form.convrot_int8, false);
  assert.equal(app.form.bypass_mode, true);
  assert.equal(app.form.dora_wd, false);
  assert.equal(app._readonlyReason(app.findFieldDef('convrot_int8')), 'field.kreaQuantMutuallyExclusive');
  assert.equal(app._readonlyReason(app.findFieldDef('bypass_mode')), 'field.kreaQuantLycorisLocked');
  assert.equal(app._readonlyReason(app.findFieldDef('dora_wd')), 'field.kreaQuantLycorisLocked');

  // Turning off fp8_scaled unlocks convrot_int8, bypass_mode and dora_wd, and reverts auto-enabled bypass_mode to false.
  app.setField('fp8_scaled', false);
  assert.equal(app.form.bypass_mode, false);
  assert.equal(app._readonlyReason(app.findFieldDef('convrot_int8')), '');
  assert.equal(app._readonlyReason(app.findFieldDef('bypass_mode')), '');
  assert.equal(app._readonlyReason(app.findFieldDef('dora_wd')), '');

  // User-enabled bypass_mode ('user') is preserved when quantization is toggled on then off.
  app.setField('bypass_mode', true);
  assert.equal(app._fieldSources.bypass_mode, 'user');
  app.setField('fp8_scaled', true);
  assert.equal(app.form.bypass_mode, true);
  app.setField('fp8_scaled', false);
  assert.equal(app.form.bypass_mode, true);

  // Turning on convrot_int8 disables dora_wd and forces bypass_mode=true while locking fp8_scaled.
  app.setField('dora_wd', true);
  app.setField('bypass_mode', false);
  app.setField('convrot_int8', true);
  assert.equal(app.form.convrot_int8, true);
  assert.equal(app.form.fp8_scaled, false);
  assert.equal(app.form.bypass_mode, true);
  assert.equal(app.form.dora_wd, false);
  assert.equal(app._readonlyReason(app.findFieldDef('fp8_scaled')), 'field.kreaQuantMutuallyExclusive');
  app.setField('convrot_int8', false);
  assert.equal(app.form.bypass_mode, false);
});

test('step estimate rows, total batch size and warning states handle single, reg, multi-GPU, max-steps and Krea modes', () => {
  const app = application('anima-lora');
  app.t = stepEstimateT;
  app.locale = 'zh-CN';

  // Empty dataset prompt is neutral; real errors trigger warning state.
  app._setStepEstimateError('stepEstimate.selectDataset');
  assert.equal(app.stepEstimateHasWarningError(), false);
  app._setStepEstimateError('stepEstimate.errors.noValidImageFolder');
  assert.equal(app.stepEstimateHasWarningError(), true);

  // Single uniform subset + bucketed training.
  app.stepEstimateError = null;
  app.stepEstimate = {
    subsets: [{ name: '12_character', image_count: 17, repeats: 12, sample_count: 204, is_reg: false }],
    repeated_samples: 204,
    enable_bucket: true,
    bucket_count: 15,
    batch_size: 2,
    batches_per_epoch: 102,
    gradient_accumulation_steps: 2,
    gpu_processes: 1,
    steps_per_epoch: 51,
    epochs: 20,
    total_steps: 1020,
    duration_mode: 'epochs',
  };
  assert.equal(app.stepEstimateTotalText(), 'stepsValue(1,020)');
  assert.equal(app.stepEstimateTotalBatchText(), '4');
  assert.equal(app.stepEstimateTotalBatchHint(), 'totalBatchHint(2,2,4)');
  const standardRows = app.stepEstimateRows();
  assert.deepEqual(Array.from(standardRows, row => row.key), ['train', 'batches', 'epoch', 'total']);
  assert.equal(standardRows[0].expr, 'imageExprSingle(17,12)');
  assert.equal(standardRows[1].expr, 'bucketExpr(sampleSubject(204),15,2)');
  assert.equal(standardRows[1].op, '=');
  assert.equal(standardRows[3].isTotal, true);
  assert.equal(standardRows[3].result, 'stepsValue(1,020)');

  // Multi-subset + reg + multi-GPU + max_steps mode.
  app.stepEstimate = {
    subsets: [
      { name: '10_a', image_count: 10, repeats: 10, sample_count: 100, is_reg: false },
      { name: '5_b', image_count: 20, repeats: 5, sample_count: 100, is_reg: false },
      { name: '1_reg', image_count: 210, repeats: 1, sample_count: 200, unused_images: 10, is_reg: true },
    ],
    repeated_samples: 400,
    enable_bucket: false,
    bucket_count: 0,
    batch_size: 2,
    batches_per_epoch: 200,
    gradient_accumulation_steps: 2,
    gpu_processes: 2,
    steps_per_epoch: 50,
    epochs: 24,
    total_steps: 1200,
    duration_mode: 'steps',
  };
  assert.equal(app.stepEstimateEpochsLabel(), 'stepEstimate.metricApproxEpochs');
  assert.equal(app.stepEstimateTotalBatchText(), 'totalBatchMultiGpu(8,2)');
  const regRows = app.stepEstimateRows();
  assert.deepEqual(Array.from(regRows, row => row.key), ['train', 'reg', 'batches', 'epoch', 'total']);
  assert.equal(regRows[1].expr, 'regExpr(210,imageTerm(210,1),regUnusedNote(10))');
  assert.equal(regRows[2].expr, 'batchExpr(sampleSubjectCombined(400),2)');
  assert.equal(regRows[3].expr, 'epochExprMultiGpu(200,2,2)');
  assert.equal(regRows[4].expr, 'maxStepsExpr(24)');

  // Krea 2 (ameCORE) uses unified exact DreamBooth batch operator.
  app.stepEstimate = {
    engine_id: 'amecore',
    subsets: [{ name: '6_dir_a', image_count: 32, repeats: 6, sample_count: 192, is_reg: false }],
    repeated_samples: 192,
    enable_bucket: false,
    batch_size: 2,
    batches_per_epoch: 96,
    gradient_accumulation_steps: 1,
    gpu_processes: 1,
    steps_per_epoch: 96,
    epochs: 10,
    total_steps: 960,
    duration_mode: 'epochs',
  };
  const kreaRows = app.stepEstimateRows();
  assert.equal(kreaRows[1].op, '=');
});

test('automagic_move_decay showIf matches numeric zero equivalents and rejects empty, boolean, or non-zero beta1', () => {
  const app = application('anima-lora', {
    optimizer_type: 'vendor.automagic_optimizer.integration.Automagic5',
  });
  const field = app.findFieldDef('automagic_move_decay');
  assert.ok(field, 'automagic_move_decay field exists');
  for (const beta1 of [0, '0', '0.0']) {
    app.form.automagic_beta1 = beta1;
    assert.equal(app._fieldShowIfMet(field), true, String(beta1));
  }
  for (const beta1 of ['', false, 0.9]) {
    app.form.automagic_beta1 = beta1;
    assert.equal(app._fieldShowIfMet(field), false, String(beta1));
  }

  // Single-condition showIf in renderField matches numeric '0.0' via _evalShowIfCond.
  app.form.automagic_beta1 = '0.0';
  const singleField = { ...field, showIf: { key: 'automagic_beta1', eq: 0 } };
  assert.equal(app._fieldShowIfMet(singleField), true);
  assert.doesNotMatch(app.renderField(singleField), /field-hidden/);

  // Exclusive upper bound clamps strictly below max (never to illegal 1) while preserving fine valid decimals.
  app.setField('automagic_beta1', 1.5);
  assert.ok(app.form.automagic_beta1 < 1 && app.form.automagic_beta1 === 0.99, String(app.form.automagic_beta1));
  app.setField('automagic_beta1', 0.995);
  assert.equal(app.form.automagic_beta1, 0.995);

  // Clearing max_grad_norm treats it as default 1 (still locks and disables automagic_fused).
  app.form.gradient_accumulation_steps = 1;
  app.form.mixed_precision = 'bf16';
  app.form.max_grad_norm = '';
  app.form.automagic_fused = true;
  assert.equal(app._automagicFusedHasConflict(), true);
  assert.equal(app._readonlyReason(app.findFieldDef('automagic_fused')), 'field.automagic_fusedLocked');
  app._enforceAutomagicFusedUiConstraints();
  assert.equal(app.form.automagic_fused, false);
});

test('hard-lock fields keep user edits across ordinary optimizer switches and soft defaults honor defaultByGroup', () => {
  const app = application('anima-lora');
  app._reconcileTrainingForm({ mode: 'init' });
  app.setField('gradient_accumulation_steps', 4);
  app.setField('full_bf16', true);
  app.setField('enable_loraplus', true);
  app.setField('lr_warmup_steps', 100);
  app.setField('split_attn', true);

  for (const opt of ['Lion', 'AdamW', 'CAME', 'AdamW8bit']) {
    app.setField('optimizer_type', opt);
    assert.equal(app.form.gradient_accumulation_steps, 4, opt);
    assert.equal(app.form.full_bf16, true, opt);
    assert.equal(app.form.enable_loraplus, true, opt);
    assert.equal(app.form.lr_warmup_steps, 100, opt);
    assert.equal(app.form.split_attn, true, opt);
  }

  // MOSS and Anima soft lr_scheduler defaults return to group default 'constant', never SDXL 'cosine_with_restarts'.
  for (const [profile, expectedDefault] of [
    ['anima-lora', 'constant'],
    ['moss-image-lora', 'constant'],
    ['sdxl-lora', 'cosine_with_restarts'],
  ]) {
    const pApp = application(profile);
    pApp._reconcileTrainingForm({ mode: 'init' });
    assert.equal(pApp.form.lr_scheduler, expectedDefault, profile);
    pApp.setField('optimizer_type', 'Prodigy');
    assert.equal(pApp.form.lr_scheduler, 'cosine', `${profile} Prodigy recommendation`);
    assert.equal(pApp._fieldSources.lr_scheduler, 'auto');
    pApp.setField('optimizer_type', 'AdamW8bit');
    assert.equal(pApp.form.lr_scheduler, expectedDefault, `${profile} fallback`);
    assert.equal(pApp._fieldSources.lr_scheduler, 'default');
  }
});

test('passing through consecutive locked optimizers preserves first stash, restores provenance, and merges warnings', () => {
  const toasts = [];
  const app = application('anima-lora');
  app.toast = (msg, tone) => toasts.push({ msg, tone });
  app._reconcileTrainingForm({ mode: 'init' });
  app.setField('mixed_precision', 'fp16');
  app.setField('gradient_accumulation_steps', 4);
  app.setField('lr_scheduler', 'cosine');
  app.setField('lr_warmup_steps', 100);
  app.setField('full_bf16', true);
  app.setField('enable_loraplus', true);
  toasts.length = 0;

  // Enter EmoSens: locks grad_acc=1, scheduler=constant, warmup=0, loraplus=false; adjusts mixed_precision fp16->bf16.
  const emosens = 'vendor.emo_optimizer.emosens.EmoSens';
  app.setField('optimizer_type', emosens);
  assert.equal(app.form.gradient_accumulation_steps, 1);
  assert.equal(app.form.mixed_precision, 'bf16');
  assert.equal(app.form.lr_scheduler, 'constant');
  assert.equal(app.form.lr_warmup_steps, 0);
  assert.equal(app.form.enable_loraplus, false);
  assert.equal(app.form.full_bf16, true);
  // Locked fields sync formDefaults so .field-changed is off while locked.
  assert.equal(app.formDefaults.gradient_accumulation_steps, 1);
  assert.equal(app.formDefaults.lr_scheduler, 'constant');
  // EmoSens merges both gradient_accumulation_steps and mixed_precision into ONE warning toast.
  const emosensWarnings = toasts.filter(item => item.tone === 'warning' && item.msg.includes('field.emosensAutoAdjusted'));
  assert.equal(emosensWarnings.length, 1);
  // Cross-section warning for enable_loraplus (network section) also fires because it changed from true -> false.
  assert.ok(toasts.some(item => item.tone === 'warning' && item.msg.includes('field.enable_loraplus_optimizerLocked')));

  // Switch EmoSens -> ScheduleFree: grad_acc & loraplus unlock and restore; scheduler/warmup stay locked with original stash intact.
  app.setField('optimizer_type', 'AdamWScheduleFree');
  assert.equal(app.form.gradient_accumulation_steps, 4);
  assert.equal(app._fieldSources.gradient_accumulation_steps, 'user');
  assert.equal(app.form.enable_loraplus, true);
  assert.equal(app.form.lr_scheduler, 'constant');
  assert.equal(app.form.lr_warmup_steps, 0);
  assert.equal(app._lockStash.lr_scheduler.value, 'cosine');
  assert.equal(app._lockStash.lr_warmup_steps.value, 100);

  // Switch ScheduleFree -> Automagic3: full_bf16 locks false (stashing true), scheduler/warmup still locked.
  toasts.length = 0;
  app.setField('optimizer_type', 'vendor.automagic_optimizer.integration.Automagic3');
  assert.equal(app.form.full_bf16, false);
  assert.equal(app._lockStash.full_bf16.value, true);
  assert.ok(toasts.some(item => item.tone === 'warning' && item.msg.includes('field.full_bf16_automagicLocked')));

  // Switch back to AdamW8bit: all stashed fields restore original values, sources, and baseline formDefaults.
  app.setField('optimizer_type', 'AdamW8bit');
  assert.equal(app.form.full_bf16, true);
  assert.equal(app._fieldSources.full_bf16, 'user');
  assert.equal(app.form.lr_scheduler, 'cosine');
  assert.equal(app._fieldSources.lr_scheduler, 'user');
  assert.equal(app.form.lr_warmup_steps, 100);
  assert.equal(app._fieldSources.lr_warmup_steps, 'user');
  assert.equal(app.formDefaults.lr_scheduler, 'constant');
  assert.deepEqual({ ...app._lockStash }, {});

  // No warning when target already equals lock value (full_bf16 is already false).
  app.setField('full_bf16', false);
  toasts.length = 0;
  app.setField('optimizer_type', 'vendor.automagic_optimizer.integration.Automagic3');
  assert.equal(toasts.filter(item => item.tone === 'warning').length, 0);
});

test('unlock restores original source before applying soft recommendations and honors lock sub-conditions', () => {
  // SDXL default ('default') -> ScheduleFree (locked) -> Prodigy (soft recommendation applies -> cosine)
  const defApp = application('sdxl-lora');
  defApp._reconcileTrainingForm({ mode: 'init' });
  assert.equal(defApp.form.lr_scheduler, 'cosine_with_restarts');
  defApp.setField('optimizer_type', 'AdamWScheduleFree');
  assert.equal(defApp.form.lr_scheduler, 'constant');
  defApp.setField('optimizer_type', 'Prodigy');
  assert.equal(defApp.form.lr_scheduler, 'cosine');
  assert.equal(defApp._fieldSources.lr_scheduler, 'auto');
  defApp.setField('optimizer_type', 'AdamW8bit');
  assert.equal(defApp.form.lr_scheduler, 'cosine_with_restarts');
  assert.equal(defApp._fieldSources.lr_scheduler, 'default');

  // SDXL user ('user') -> ScheduleFree (locked) -> Prodigy (user value preserved -> linear)
  const userApp = application('sdxl-lora');
  userApp._reconcileTrainingForm({ mode: 'init' });
  userApp.setField('lr_scheduler', 'linear');
  userApp.setField('optimizer_type', 'AdamWScheduleFree');
  assert.equal(userApp.form.lr_scheduler, 'constant');
  userApp.setField('optimizer_type', 'Prodigy');
  assert.equal(userApp.form.lr_scheduler, 'linear');
  assert.equal(userApp._fieldSources.lr_scheduler, 'user');

  // Lock sub-condition release: ProdigyPlus use_stableadamw off restores max_grad_norm; workers 0->2 restores persistent_data_loader_workers; xformers->torch restores split_attn.
  const subApp = application('anima-lora');
  subApp._reconcileTrainingForm({ mode: 'init' });
  subApp.setField('max_grad_norm', 0.5);
  subApp.setField('optimizer_type', 'prodigyplus.ProdigyPlusScheduleFree');
  assert.equal(subApp.form.max_grad_norm, 0);
  subApp.setField('prodigyplus_use_stableadamw', false);
  assert.equal(subApp.form.max_grad_norm, 0.5);

  subApp.setField('max_data_loader_n_workers', 4);
  subApp.setField('persistent_data_loader_workers', true);
  subApp.setField('max_data_loader_n_workers', 0);
  assert.equal(subApp.form.persistent_data_loader_workers, false);
  subApp.setField('max_data_loader_n_workers', 2);
  assert.equal(subApp.form.persistent_data_loader_workers, true);

  subApp.setField('attn_mode', 'torch');
  subApp.setField('split_attn', false);
  subApp.setField('attn_mode', 'xformers');
  assert.equal(subApp.form.split_attn, true);
  subApp.setField('attn_mode', 'torch');
  assert.equal(subApp.form.split_attn, false);
});

test('automagic_fused disables after Stage 2 unlocks conflicting grad_acc or max_grad_norm', () => {
  const am3 = 'vendor.automagic_optimizer.integration.Automagic3';
  const emosens = 'vendor.emo_optimizer.emosens.EmoSens';
  const toasts = [];
  const app = application('anima-lora');
  app.toast = (msg, tone) => toasts.push({ msg, tone });
  app._reconcileTrainingForm({ mode: 'init' });

  // Build an Automagic3 draft with automagic_fused=true.
  app.setField('optimizer_type', am3);
  app.setField('gradient_accumulation_steps', 1);
  app.setField('max_grad_norm', 0);
  app.setField('automagic_fused', true);
  assert.equal(app.form.automagic_fused, true);

  // Switch to AdamW8bit with grad_acc=4, then pass through EmoSens (locks grad_acc=1 in stash), then back to Automagic3.
  app.setField('optimizer_type', 'AdamW8bit');
  app.setField('gradient_accumulation_steps', 4);
  app.setField('optimizer_type', emosens);
  assert.equal(app.form.gradient_accumulation_steps, 1);
  toasts.length = 0;
  app.setField('optimizer_type', am3);
  assert.equal(app.form.gradient_accumulation_steps, 4);
  assert.equal(app.form.automagic_fused, false);
  assert.ok(toasts.some(item => item.tone === 'warning' && item.msg.includes('field.automagic_fusedAutoDisabled')));

  // Same check via AdaFactor (locks max_grad_norm=0 in stash) -> Automagic3.
  app.setField('gradient_accumulation_steps', 1);
  app.setField('max_grad_norm', 0);
  app.setField('automagic_fused', true);
  app.setField('optimizer_type', 'AdamW8bit');
  app.setField('max_grad_norm', 1);
  app.setField('optimizer_type', 'AdaFactor');
  assert.equal(app.form.max_grad_norm, 0);
  app.setField('optimizer_type', am3);
  assert.equal(app.form.max_grad_norm, 1);
  assert.equal(app.form.automagic_fused, false);
});

test('MOSS Prodigy keeps text_encoder_lr frozen empty and omits 1.0 placeholder', () => {
  const moss = application('moss-image-lora');
  moss._reconcileTrainingForm({ mode: 'init' });
  moss.setField('optimizer_type', 'Prodigy');
  assert.equal(moss.form.text_encoder_lr, '');
  assert.equal(moss.form.network_train_unet_only, true);
  assert.equal(moss.form.network_train_text_encoder_only, false);
  assert.equal(moss._readonlyReason(moss.findFieldDef('text_encoder_lr')), 'field.mossTextEncoderFrozen');
  assert.deepEqual({ ...moss._optimizerAutoValueMap(moss.findFieldDef('text_encoder_lr'), 'moss-image-lora') }, {});

  // Anima & SDXL placeholder maps read valued locks (with or) and defaultRules (including model_train_type AND groups).
  const anima = application('anima-lora');
  const lrField = anima.findFieldDef('learning_rate');
  const lrMap = anima._optimizerAutoValueMap(lrField, 'anima-lora');
  assert.equal(lrMap.Prodigy, '1.0');
  assert.equal(lrMap['prodigyplus.ProdigyPlusScheduleFree'], '1.0');
  assert.equal(lrMap.Lion, '5e-6');
  assert.equal(lrMap['vendor.emo_optimizer.emosens.EmoSens'], '0.1');
  const sdxlLrMap = anima._optimizerAutoValueMap(lrField, 'sdxl-lora');
  assert.equal(sdxlLrMap['vendor.emo_optimizer.emosens.EmoSens'], '1.0');
});

test('Krea 2 preserves text-number decimals, applies LoRA-Muon soft default, bypass_mode/dora_wd quant locks, and resetLycorisFields', async () => {
  const app = application('krea2-lora');
  app._reconcileTrainingForm({ mode: 'init' });

  // Krea 2 LoRA-Muon max_grad_norm soft default = 0; switching back to AdamW8bit restores 1.
  app.setField('optimizer_type', 'vendor.lora_muon.LoRA_Muon');
  assert.equal(app.form.max_grad_norm, 0);
  assert.equal(app._fieldSources.max_grad_norm, 'auto');
  app.setField('optimizer_type', 'AdamW8bit');
  assert.equal(app.form.max_grad_norm, 1);

  // Typing decimals/scientific notation in text+valueType:number fields must never coerce or drop characters.
  for (const raw of ['0.', '0.0', '0.0001', '1e-4']) {
    app.setField('learning_rate', raw);
    assert.strictEqual(app.form.learning_rate, raw);
  }
  app.setField('lr_scheduler', 'cosine');
  app.setField('lr_warmup_steps', 0.05);
  assert.strictEqual(app.form.lr_warmup_steps, 0.05);

  // Switching to an internal-scheduler optimizer locks lr_scheduler='constant' and stashes 'cosine';
  // returning to AdamW8bit restores 'cosine'.
  app.setField('optimizer_type', 'vendor.automagic_optimizer.integration.Automagic5');
  assert.equal(app.form.lr_scheduler, 'constant');
  app.setField('optimizer_type', 'AdamW8bit');
  assert.equal(app.form.lr_scheduler, 'cosine');

  // Krea 2 quantization pure readonly locks on LyCORIS bypass_mode / dora_wd + resetLycorisFields.
  app.setField('network_module', 'lycoris.kohya');
  app.setField('lycoris_algo', 'lora');
  app.setField('dora_wd', true);
  app.setField('fp8_scaled', true);
  assert.equal(app.form.bypass_mode, true);
  assert.equal(app.form.dora_wd, false);
  assert.equal(app._readonlyReason(app.findFieldDef('bypass_mode')), 'field.kreaQuantLycorisLocked');
  assert.equal(app._readonlyReason(app.findFieldDef('dora_wd')), 'field.kreaQuantLycorisLocked');

  // resetLycorisFields under external fp8_scaled lock keeps bypass_mode=true and dora_wd=false without polluting stash.
  app.setField('rank_dropout', 0.2);
  app.resetLycorisFields();
  assert.equal(app.form.rank_dropout, '');
  assert.equal(app.form.bypass_mode, true);
  assert.equal(app.form.dora_wd, false);
  assert.equal(app._lockStash.bypass_mode, undefined);
  app.setField('fp8_scaled', false);
  assert.equal(app._readonlyReason(app.findFieldDef('bypass_mode')), '');
  assert.equal(app._readonlyReason(app.findFieldDef('dora_wd')), '');
});

test('lockStash persists cleanly without polluting profiles, isolates across profiles, and survives import/history-undo', async () => {
  const storage = createMemoryStorage();
  const sourcesKey = 'anima-form-profile-sources-v1-train-basic';
  const emosens = 'vendor.emo_optimizer.emosens.EmoSens';

  const makePersistedApp = () => application('anima-lora', {}, { localStorage: storage }, { persist: true });

  // Start fresh, edit grad_acc=4, switch to EmoSens -> persists lockStashes sibling key without touching profiles[trainType].
  const a = makePersistedApp();
  a._initializeTrainingFormState('train-basic', false);
  a.setField('gradient_accumulation_steps', 4);
  a.setField('optimizer_type', emosens);
  a._captureProfileDraft('anima-lora', a.form);
  a._persistProfileDrafts('train-basic');
  a._persistProfileFieldSources('train-basic');
  a._persistActiveTrainingForm('train-basic');

  const stored = JSON.parse(storage.getItem(sourcesKey));
  assert.equal(stored.profiles['anima-lora'].gradient_accumulation_steps, 'auto');
  assert.deepEqual(stored.lockStashes['anima-lora'].gradient_accumulation_steps, { value: 4, source: 'user' });

  // Switching trainType isolates lockStash per profile.
  a.switchTrainType('sdxl-lora');
  assert.equal(a.form.gradient_accumulation_steps, 1);
  assert.deepEqual({ ...a._lockStash }, {});
  a.switchTrainType('anima-lora');
  assert.equal(a.form.optimizer_type, emosens);
  assert.equal(a._lockStash.gradient_accumulation_steps.value, 4);

  // Page reload restores persisted lockStash; leaving EmoSens restores 4 and omits empty lockStashes key on persist.
  const reloaded = makePersistedApp();
  reloaded._initializeTrainingFormState('train-basic', false);
  assert.equal(reloaded.form.optimizer_type, emosens);
  assert.equal(reloaded.form.gradient_accumulation_steps, 1);
  assert.equal(reloaded._lockStash.gradient_accumulation_steps.value, 4);
  reloaded.setField('optimizer_type', 'AdamW8bit');
  assert.equal(reloaded.form.gradient_accumulation_steps, 4);
  assert.equal(reloaded._fieldSources.gradient_accumulation_steps, 'user');
  reloaded._persistProfileFieldSources('train-basic');
  const storedAfterUnlock = JSON.parse(storage.getItem(sourcesKey));
  assert.equal(Object.hasOwn(storedAfterUnlock, 'lockStashes'), false);

  // Config import with violating values forces legal lock value, reports adjustments, and never stashes invalid value.
  await reloaded._applyImportedFlatConfig({
    model_train_type: 'anima-lora',
    optimizer_type: emosens,
    gradient_accumulation_steps: 4,
    mixed_precision: 'fp16',
  });
  assert.equal(reloaded.form.gradient_accumulation_steps, 1);
  assert.equal(reloaded.form.mixed_precision, 'bf16');
  assert.deepEqual({ ...reloaded._lockStash }, {});
  assert.ok(reloaded._lastConfigImportAdjustedFields.some(i => i.key === 'gradient_accumulation_steps' && i.to === 1));
  assert.ok(reloaded._lastConfigImportAdjustedFields.some(i => i.key === 'mixed_precision' && i.to === 'bf16'));
  reloaded.setField('optimizer_type', 'AdamW8bit');
  assert.equal(reloaded.form.gradient_accumulation_steps, 1);

  // undoHistoryReuse restores _profileLockStashes and _lockStash.
  reloaded.setField('gradient_accumulation_steps', 6);
  reloaded.setField('optimizer_type', emosens);
  assert.equal(reloaded._lockStash.gradient_accumulation_steps.value, 6);
  reloaded.currentRoute = 'history';
  await reloaded.reuseConfig('output/old', { reuse_params: { model_train_type: 'anima-lora', gradient_accumulation_steps: 2 } });
  assert.deepEqual({ ...reloaded._lockStash }, {});
  await reloaded.undoHistoryReuse();
  assert.equal(reloaded.form.optimizer_type, emosens);
  assert.equal(reloaded._lockStash.gradient_accumulation_steps.value, 6);
  reloaded.setField('optimizer_type', 'AdamW8bit');
  assert.equal(reloaded.form.gradient_accumulation_steps, 6);
});

test('pure DOM projection in updateReadonlyStates never mutates form and preserves static readonly rows', () => {
  const makeRow = key => {
    const attrs = new Map([['data-field-row', key]]);
    const classes = new Set();
    const control = { disabled: false };
    const row = {
      children: [],
      getAttribute: k => attrs.get(k) ?? null,
      setAttribute: (k, v) => attrs.set(k, String(v)),
      removeAttribute: k => attrs.delete(k),
      hasAttribute: k => attrs.has(k),
      classList: {
        add: c => classes.add(c),
        remove: c => classes.delete(c),
        contains: c => classes.has(c),
      },
      querySelector: () => null,
      querySelectorAll: sel => {
        if (sel === '.field-readonly-warn') return row.children.filter(c => c.className === 'field-readonly-warn');
        if (sel.includes('input')) return [control];
        return [];
      },
      appendChild(node) { node.parentNode = row; row.children.push(node); },
      control,
    };
    return row;
  };

  const gradRow = makeRow('gradient_accumulation_steps');
  const cacheDirRow = makeRow('dataset_cache_dir');
  cacheDirRow.classList.add('field-readonly');
  const rows = [gradRow, cacheDirRow];

  const app = application('krea2-lora', {}, {
    document: {
      getElementById: () => null,
      querySelectorAll: sel => (sel === '[data-field-row]' ? rows : []),
      createElement: () => ({ className: '', textContent: '', remove() {
        if (this.parentNode) this.parentNode.children = this.parentNode.children.filter(c => c !== this);
      } }),
    },
  });
  // Directly mutate form without reconciling: updateReadonlyStates must NOT mutate form values!
  app.form.optimizer_type = 'vendor.emo_optimizer.emosens.EmoSens';
  app.form.gradient_accumulation_steps = 4;
  app.updateReadonlyStates(false);
  assert.equal(app.form.gradient_accumulation_steps, 4, 'updateReadonlyStates must be pure DOM projection');
  assert.equal(gradRow.getAttribute('data-readonly-if-active'), '1');
  assert.equal(gradRow.getAttribute('data-readonly-if-reason'), 'field.gradient_accumulation_steps_emosensLocked');
  assert.equal(gradRow.classList.contains('field-readonly'), true);
  assert.equal(gradRow.control.disabled, true);
  assert.equal(cacheDirRow.classList.contains('field-readonly'), true, 'static readonly row keeps class');

  // Unlocking clears dynamic attrs/warn while leaving static readonly intact.
  app.form.optimizer_type = 'AdamW8bit';
  app.updateReadonlyStates(false);
  assert.equal(gradRow.hasAttribute('data-readonly-if-active'), false);
  assert.equal(gradRow.hasAttribute('data-readonly-if-reason'), false);
  assert.equal(gradRow.control.disabled, false);
  assert.equal(cacheDirRow.classList.contains('field-readonly'), true);

  // _evalShowIfCond handles gt edge cases and array AND groups.
  for (const val of ['', null, undefined, false, '0', 0, 'abc']) {
    app.form.dropout = val;
    assert.equal(app._evalShowIfCond({ key: 'dropout', gt: 0 }), false, String(val));
  }
  for (const val of ['0.05', 0.1, 1]) {
    app.form.dropout = val;
    assert.equal(app._evalShowIfCond({ key: 'dropout', gt: 0 }), true, String(val));
  }
  app.form.lycoris_algo = 'lora';
  assert.equal(app._evalShowIfCond([{ key: 'lycoris_algo', eq: 'lora' }, { key: 'dropout', gt: 0 }]), true);
  app.form.lycoris_algo = 'lokr';
  assert.equal(app._evalShowIfCond([{ key: 'lycoris_algo', eq: 'lora' }, { key: 'dropout', gt: 0 }]), false);
});

test('already-locked fields from init/import/reset do not pollute lockStash on unrelated edits', async () => {
  const storage = createMemoryStorage();
  const sourcesKey = 'anima-form-profile-sources-v1-train-basic';

  // 1. Krea 2 init already locks lr_warmup_steps=0 under default lr_scheduler='constant'.
  const krea = application('krea2-lora', {}, { localStorage: storage }, { persist: true });
  krea._reconcileTrainingForm({ mode: 'init' });
  assert.deepEqual({ ...krea._lockStash }, {});
  krea.setField('output_name', 'my_krea_run');
  krea._persistProfileFieldSources('train-basic');
  assert.deepEqual({ ...krea._lockStash }, {});
  const storedKrea = JSON.parse(storage.getItem(sourcesKey));
  assert.equal(Object.hasOwn(storedKrea, 'lockStashes'), false);

  // 2. Imported locked config (EmoSens) stays free of stash even after unrelated edits.
  const emosens = 'vendor.emo_optimizer.emosens.EmoSens';
  const anima = application('anima-lora');
  await anima._applyImportedFlatConfig({ model_train_type: 'anima-lora', optimizer_type: emosens });
  assert.deepEqual({ ...anima._lockStash }, {});
  anima.setField('output_name', 'imported_run');
  assert.deepEqual({ ...anima._lockStash }, {});

  // 3. External lock after resetLycorisFields() does not pollute lockStash on unrelated edits.
  krea.setField('network_module', 'lycoris.kohya');
  krea.setField('fp8_scaled', true);
  krea.resetLycorisFields();
  assert.equal(krea.form.bypass_mode, true);
  assert.deepEqual({ ...krea._lockStash }, {});
  krea.setField('output_name', 'after_lycoris_reset');
  assert.deepEqual({ ...krea._lockStash }, {});
});

test('resetField preserves collaterally locked user values and surfaces post-rule conflict warnings', () => {
  // 1. Krea 2 resetField('optimizer_type') restores stashed lr_scheduler locked by Automagic5.
  const krea = application('krea2-lora');
  krea._reconcileTrainingForm({ mode: 'init' });
  krea.setField('lr_scheduler', 'cosine');
  krea.setField('optimizer_type', 'vendor.automagic_optimizer.integration.Automagic5');
  assert.equal(krea.form.lr_scheduler, 'constant');
  assert.equal(krea._lockStash.lr_scheduler.value, 'cosine');
  krea.resetField('optimizer_type');
  assert.equal(krea.form.optimizer_type, 'AdamW8bit');
  assert.equal(krea.form.lr_scheduler, 'cosine');

  // 2. ProdigyPlus resetField('prodigyplus_use_stableadamw') stashes user max_grad_norm=0.5.
  const anima = application('anima-lora');
  anima._reconcileTrainingForm({ mode: 'init' });
  anima.setField('optimizer_type', 'prodigyplus.ProdigyPlusScheduleFree');
  anima.setField('prodigyplus_use_stableadamw', false);
  anima.setField('max_grad_norm', 0.5);
  anima.resetField('prodigyplus_use_stableadamw');
  assert.equal(anima.form.max_grad_norm, 0);
  assert.equal(anima._lockStash.max_grad_norm.value, 0.5);
  anima.setField('optimizer_type', 'AdamW8bit');
  assert.equal(anima.form.max_grad_norm, 0.5);

  // 3. Automagic3 resetField('max_grad_norm') disables automagic_fused and shows warning toast.
  const toasts = [];
  anima.toast = (msg, tone) => toasts.push({ msg, tone });
  anima.setField('optimizer_type', 'vendor.automagic_optimizer.integration.Automagic3');
  anima.setField('gradient_accumulation_steps', 1);
  anima.setField('max_grad_norm', 0);
  anima.setField('automagic_fused', true);
  toasts.length = 0;
  anima.resetField('max_grad_norm');
  assert.equal(anima.form.max_grad_norm, 1);
  assert.equal(anima.form.automagic_fused, false);
  assert.ok(toasts.some(item => item.tone === 'warning' && item.msg.includes('field.automagic_fusedAutoDisabled')));
});

test('Prodigy scope toggles and hidden fields never trigger spurious warnings or import adjustments', async () => {
  const toasts = [];
  const anima = application('anima-lora');
  anima.toast = (msg, tone) => toasts.push({ msg, tone });
  anima._reconcileTrainingForm({ mode: 'init' });
  anima.setField('optimizer_type', 'Prodigy');
  toasts.length = 0;

  // Scope toggles under Prodigy must not ping-pong text_encoder_lr/unet_lr or fire cross-section warnings.
  anima.setField('network_train_unet_only', false);
  anima.setField('network_train_unet_only', true);
  anima.setField('cache_text_encoder_outputs', true);
  anima.setField('network_train_text_encoder_only', true);
  assert.equal(toasts.filter(item => item.tone === 'warning').length, 0);

  // Importing legal Prodigy config with excluded empty text_encoder_lr reports 0 adjustments.
  await anima._applyImportedFlatConfig({
    model_train_type: 'anima-lora',
    optimizer_type: 'Prodigy',
    network_train_unet_only: true,
    learning_rate: '1.0',
    unet_lr: '1.0',
    text_encoder_lr: '',
  });
  assert.equal(anima._lastConfigImportAdjustedFields.length, 0);

  // Legitimate Krea 2 quantized LyCORIS import adjustment is reported.
  const krea = application('krea2-lora');
  await krea._applyImportedFlatConfig({
    model_train_type: 'krea2-lora',
    network_module: 'lycoris.kohya',
    fp8_scaled: true,
    dora_wd: true,
    bypass_mode: false,
  });
  assert.ok(krea._lastConfigImportAdjustedFields.some(i => i.key === 'bypass_mode' && i.to === true));
  assert.ok(krea._lastConfigImportAdjustedFields.some(i => i.key === 'dora_wd' && i.to === false));

  // Hidden full_bf16 (mixed_precision='fp16') and hidden enable_loraplus (lycoris lokr) do not emit cross-section warnings.
  const hiddenApp = application('anima-lora');
  const hiddenToasts = [];
  hiddenApp.toast = (msg, tone) => hiddenToasts.push({ msg, tone });
  hiddenApp._reconcileTrainingForm({ mode: 'init' });
  hiddenApp.setField('full_bf16', true);
  hiddenApp.setField('mixed_precision', 'fp16');
  hiddenToasts.length = 0;
  hiddenApp.setField('optimizer_type', 'vendor.automagic_optimizer.integration.Automagic3');
  assert.equal(hiddenToasts.filter(item => item.tone === 'warning').length, 0);

  hiddenApp.setField('optimizer_type', 'AdamW8bit');
  hiddenApp.setField('enable_loraplus', true);
  hiddenApp.setField('network_module', 'lycoris.kohya');
  hiddenApp.setField('lycoris_algo', 'lokr');
  hiddenToasts.length = 0;
  hiddenApp.setField('optimizer_type', 'Prodigy');
  assert.equal(hiddenToasts.filter(item => item.tone === 'warning').length, 0);
});

test('AdaFactor turning off relative_step clears user warmup_init, unlocks enable_loraplus, and keeps Krea valid', async () => {
  // Anima AdaFactor
  const anima = application('anima-lora');
  anima._reconcileTrainingForm({ mode: 'init' });
  anima.setField('enable_loraplus', true);
  anima.setField('optimizer_type', 'AdaFactor');
  anima.setField('adafactor_relative_step', true);
  anima.setField('adafactor_warmup_init', true);
  assert.equal(anima.form.enable_loraplus, false);
  anima.setField('adafactor_relative_step', false);
  assert.equal(anima.form.adafactor_warmup_init, false);
  assert.equal(anima.form.enable_loraplus, true);
  assert.equal(anima._readonlyReason(anima.findFieldDef('enable_loraplus')), '');
  assert.equal(
    anima._resolveFieldHintOverrideKey(anima.findFieldDef('learning_rate'), anima.form),
    'field.learning_rateHint_adafactor_manual',
  );

  // Krea 2 unified AdaFactor toggle and broken import normalization
  const krea = application('krea2-lora');
  krea._reconcileTrainingForm({ mode: 'init' });
  krea.setField('optimizer_type', 'AdaFactor');
  krea.setField('adafactor_relative_step', true);
  krea.setField('adafactor_warmup_init', true);
  krea.setField('adafactor_relative_step', false);
  assert.equal(krea.form.adafactor_warmup_init, false);

  await krea._applyImportedFlatConfig({
    model_train_type: 'krea2-lora',
    optimizer_type: 'AdaFactor',
    adafactor_relative_step: false,
    adafactor_warmup_init: true,
  });
  assert.equal(krea.form.adafactor_warmup_init, false);
  assert.ok(krea._lastConfigImportAdjustedFields.some(i => i.key === 'adafactor_warmup_init' && i.to === false));
});

test('Krea 2 timestep preview renders krea2_shift, logsnr, and preserve_distribution_shape cleanly', () => {
  const { window: tsWin } = loadFrontend(['training/timestep-model']);
  const kreaShift = tsWin.TrainingTimestepPreview.build({
    model_train_type: 'krea2-lora',
    timestep_sampling: 'krea2_shift',
    sigmoid_scale: 1.0,
    resolution: '1024,1024',
  });
  assert.ok(Number(kreaShift.derivedShiftCard) > 1);
  assert.equal(kreaShift.rangeCard, null);
  assert.ok(kreaShift.noteKeys.includes('timestepPreview.resolutionShiftNote'));

  const scaledRange = tsWin.TrainingTimestepPreview.build({
    model_train_type: 'krea2-lora',
    timestep_sampling: 'logsnr',
    logit_mean: 0,
    logit_std: 1,
    min_timestep: 200,
    max_timestep: 800,
    preserve_distribution_shape: false,
    resolution: '1024,1024',
  });
  assert.equal(scaledRange.rangeCard, '200–800');
  assert.ok(scaledRange.noteKeys.includes('timestepPreview.rangeScaleNote'));
  assert.ok(scaledRange.percentile10 >= 200 && scaledRange.percentile90 <= 800);

  const preservedRange = tsWin.TrainingTimestepPreview.build({
    model_train_type: 'krea2-lora',
    timestep_sampling: 'logsnr',
    logit_mean: 0,
    logit_std: 1,
    min_timestep: 200,
    max_timestep: 800,
    preserve_distribution_shape: true,
    resolution: '1024,1024',
  });
  assert.equal(preservedRange.rangeCard, '200–800');
  assert.ok(preservedRange.noteKeys.includes('timestepPreview.rangePreserveNote'));
  assert.ok(preservedRange.percentile10 >= 200 && preservedRange.percentile90 <= 800);
});

test('preview header step summary reflects states and focusStepEstimate expands collapsed section and highlights panel', () => {
  const classes = new Set();
  const scrollCalls = [];
  const focusCalls = [];
  const listeners = {};
  const card = {
    dataset: { section: 'training' },
    querySelector: () => null,
    scrollIntoView: opts => scrollCalls.push(opts),
  };
  const panel = {
    isConnected: true,
    offsetWidth: 320,
    closest: selector => (selector === '.card[data-section]' ? card : null),
    getClientRects: () => [{ width: 320, height: 80 }],
    scrollIntoView: opts => scrollCalls.push(opts),
    focus: opts => focusCalls.push(opts),
    classList: {
      add: name => classes.add(name),
      remove: name => classes.delete(name),
      contains: name => classes.has(name),
    },
    addEventListener: (type, fn) => { listeners[type] = fn; },
  };
  const storage = createMemoryStorage();
  const app = application('anima-lora', {}, {
    localStorage: storage,
    document: {
      getElementById: () => null,
      querySelector: selector => (selector === '#trainFormContent .step-estimate-panel' ? panel : null),
      querySelectorAll: () => [],
    },
  });
  app.t = stepEstimateT;
  app.locale = 'zh-CN';

  // Idle empty dataset hides header entry.
  app._setStepEstimateError('stepEstimate.selectDataset');
  assert.equal(app.stepEstimateHeaderVisible(), false);

  // Loading state displays calculating status.
  app.stepEstimateLoading = true;
  app.stepEstimateError = null;
  assert.equal(app.stepEstimateHeaderVisible(), true);
  assert.equal(app.stepEstimateHeaderStatusText(), 'stepEstimate.headerCalculating');

  // Warning error displays error state.
  app.stepEstimateLoading = false;
  app._setStepEstimateError('stepEstimate.errors.noValidImageFolder');
  assert.equal(app.stepEstimateHeaderVisible(), true);
  assert.equal(app.stepEstimateHeaderStatusText(), 'stepEstimate.headerError');
  assert.equal(app.stepEstimateHeaderTooltip(), 'stepEstimate.errors.noValidImageFolder\nstepEstimate.headerJumpHint');

  // Ready estimate formats numbers and adapts tooltip to duration_mode.
  app.stepEstimateError = null;
  app.stepEstimate = {
    total_steps: 12480,
    steps_per_epoch: 416,
    epochs: 30,
    duration_mode: 'epochs',
  };
  assert.equal(app.stepEstimateHeaderVisible(), true);
  assert.equal(app.stepEstimateHeaderStepsNum(), '12,480');
  assert.equal(app.stepEstimateHeaderEpochsNum(), '30');
  assert.equal(
    app.stepEstimateHeaderTooltip(),
    'headerTooltip(stepsValue(12,480),stepsValue(416),epochsValue(30))\nstepEstimate.headerJumpHint',
  );

  app.stepEstimate.duration_mode = 'steps';
  assert.equal(
    app.stepEstimateHeaderTooltip(),
    'headerTooltipStepsMode(stepsValue(12,480),stepsValue(416),epochsValue(30))\nstepEstimate.headerJumpHint',
  );

  // Jumping expands collapsed training section, scrolls, focuses and highlights panel.
  app._sectionCollapsed = { training: true };
  app.sectionNavList = [{ key: 'training', collapsed: true }];
  app.focusStepEstimate();
  assert.equal(app._sectionCollapsed.training, false);
  assert.equal(storage.getItem('anima-section-collapsed-training'), '0');
  assert.equal(app.sectionNavList[0].collapsed, false);
  assert.equal(scrollCalls.length, 1);
  assert.equal(scrollCalls[0].block, 'start');
  assert.equal(focusCalls.length, 1);
  assert.equal(classes.has('step-estimate-located'), true);
  listeners.animationend();
  assert.equal(classes.has('step-estimate-located'), false);
});

test('Krea 2 hides invalid fields, removes wandb, and hides inline preview fields when sample_prompts is set', () => {
  const krea = application('krea2-lora');
  krea._reconcileTrainingForm({ mode: 'init' });

  const kreaFields = krea._allSections().flatMap(s => s.fields);
  const kreaByKey = new Map(kreaFields.map(f => [f.key, f]));
  assert.equal(kreaByKey.has('lowram'), false, 'krea2 should hide lowram');
  assert.equal(kreaByKey.has('train_norm'), false, 'krea2 should hide train_norm');

  const logWith = kreaByKey.get('log_with');
  assert.deepEqual(logWith.options.map(o => o.v), ['tensorboard']);

  // Inline preview inputs are visible when enable_preview=true and sample_prompts is empty or whitespace.
  krea.form.enable_preview = true;
  const inlineKeys = [
    'positive_prompts',
    'negative_prompts',
    'sample_cfg',
    'sample_width',
    'sample_height',
    'sample_seed',
    'sample_steps',
    'sample_flow_shift',
  ];
  for (const emptyVal of ['', '   ', null, undefined]) {
    krea.form.sample_prompts = emptyVal;
    for (const key of inlineKeys) {
      const def = kreaByKey.get(key);
      assert.equal(def.layoutParent, 'enable_preview', `${key} layoutParent`);
      assert.equal(krea._evalShowIfCond(def.showIf), true, `${key} should show when sample_prompts=${JSON.stringify(emptyVal)}`);
    }
  }

  // Setting an external sample_prompts file hides all overridden inline preview fields.
  krea.form.sample_prompts = '/path/to/prompts.toml';
  for (const key of inlineKeys) {
    const def = kreaByKey.get(key);
    assert.equal(krea._evalShowIfCond(def.showIf), false, `${key} should hide when sample_prompts is set`);
  }
});

test('numeric fields defer min clamping until commit while still enforcing max', () => {
  const { window } = loadFrontend(['training/field-relations']);
  const app = composeMixins(window.trainingFieldRelations, {
    form: { min_bucket_reso: 512 },
    findFieldDef: () => ({ key: 'min_bucket_reso', type: 'number', min: 64, max: 2048, step: 64 }),
    _numberConstraints: field => field,
    _fieldReadonlyState: () => ({ locked: false, reasonKey: '' }),
  });

  // Live typing preserves intermediate values below min
  assert.equal(app._normalizeTrainingFieldEdit('min_bucket_reso', '5', 512, { commit: false }).value, 5);
  assert.equal(app._normalizeTrainingFieldEdit('min_bucket_reso', '51', 5, { commit: false }).value, 51);
  assert.equal(app._normalizeTrainingFieldEdit('min_bucket_reso', '512', 51, { commit: false }).value, 512);
  // Max is still enforced while typing
  assert.equal(app._normalizeTrainingFieldEdit('min_bucket_reso', '9999', 512, { commit: false }).value, 2048);
  // Commit (blur / programmatic) enforces min
  assert.equal(app._normalizeTrainingFieldEdit('min_bucket_reso', '5', 512, { commit: true }).value, 64);
  assert.equal(app._normalizeTrainingFieldEdit('min_bucket_reso', '5', 512).value, 64);
});

test('number field blur with onlyIfChanged does not overwrite field source when value is unchanged', () => {
  const { window } = loadFrontend(['training/field-relations']);
  const markedSources = [];
  const app = composeMixins(window.trainingFieldRelations, {
    form: { lr_scheduler_timescale: 100 },
    findFieldDef: () => ({ key: 'lr_scheduler_timescale', type: 'number', min: 1, max: 10000, step: 1 }),
    _numberConstraints: field => field,
    _fieldReadonlyState: () => ({ locked: false, reasonKey: '' }),
    _setFieldSource: (k, s) => markedSources.push([k, s]),
    _persistProfileFieldSources() { markedSources.push(['persist', true]); },
    _reconcileTrainingForm() { markedSources.push(['reconcile', true]); },
  });
  app.setField('lr_scheduler_timescale', '100', { commit: true, onlyIfChanged: true });
  assert.equal(markedSources.length, 0);
  // Numeric-string equivalence must also be treated as unchanged
  app.form.lr_scheduler_timescale = '100';
  app.setField('lr_scheduler_timescale', '100', { commit: true, onlyIfChanged: true });
  assert.equal(markedSources.length, 0);
});

test('field-renderer prevents template expression and attribute injection', () => {
  const { window: win } = loadFrontend(['shared/utils', 'training/field-renderer'], {
    btoa,
    window: {
      TRAIN_GROUP_MAP: { 'anima-lora': 'anima' },
      DEFAULT_DIM_KEYS: new Set(['test_dim']),
      FILLED_INDICATOR_KEYS: new Set(['test_dim']),
    },
  });
  const payload = "');window.__xss=1;('";
  const scope = Object.assign(Object.create(null), win.utilsMixin, win.trainingFieldRenderer, {
    form: { model_train_type: 'anima-lora', test_sel: payload, test_dim: "a'\"\\b" },
    formDefaults: { test_sel: '', test_dim: "a'\"\\b" },
    t: k => k,
    trainingText: k => k,
    trainingI18nAttrs: () => '',
    _resolveFieldHintText: () => '',
    _resolveFieldHintKey: () => '',
    _lycorisMainFormConditions: () => null,
    _fieldLayoutParentKey: () => null,
    _renderOutputNameQuickAction: () => '',
    _renderFieldQuickActions: () => '',
    _getEnvHint: () => '',
    _getOutputPathHint: () => '',
    _numberConstraints: () => ({}),
    _optimizerAutoValueMap: () => ({}),
    _trainingSelectConfig: () => ({ options: [{ v: '', l: 'empty' }] }),
  });
  const html = scope.renderField({
    key: 'test_sel',
    type: 'select',
    docSlug: "a'\"b",
    docAnchor: "c\\d'",
    default: '',
  });
  const xData = html.match(/x-data="([^"]+)"/)[1]
    .replaceAll('&quot;', '"').replaceAll('&#39;', "'").replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&');
  let capturedSelectValue = null;
  let xssRan = false;
  const runXData = new Function('animaSelect', 'window', `return (${xData});`);
  runXData((_cfg, value) => { capturedSelectValue = value; }, { set __xss(_) { xssRan = true; } });
  assert.equal(xssRan, false);
  assert.equal(capturedSelectValue, payload);
  const docClick = html.match(/@click\.stop="([^"]+)"/)[1]
    .replaceAll('&quot;', '"').replaceAll('&#39;', "'").replaceAll('&amp;', '&');
  let capturedDocArgs = null;
  new Function('openFieldDoc', docClick)((slug, anchor) => { capturedDocArgs = [slug, anchor]; });
  assert.deepEqual(capturedDocArgs, ["a'\"b", "c\\d'"]);

  // Verify test_dim actually renders and evaluates :class with a dangerous default payload.
  const dimHtml = scope.renderField({ key: 'test_dim', type: 'text', default: payload });
  assert.match(dimHtml, /data-field-row="test_dim"/);
  const dimClassExpr = dimHtml.match(/:class="([^"]+)"/)[1]
    .replaceAll('&quot;', '"').replaceAll('&#39;', "'").replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&');
  let dimXssRan = false;
  const dimClassResult = new Function('form', 'formDefaults', 'window', `return (${dimClassExpr});`)(
    { test_dim: payload },
    { test_dim: payload },
    {
      FILLED_INDICATOR_KEYS: new Set(['test_dim']),
      DEFAULT_DIM_KEYS: new Set(['test_dim']),
      set __xss(_) { dimXssRan = true; },
    },
  );
  assert.equal(dimXssRan, false);
  assert.equal(typeof dimClassResult, 'object');
  assert.equal(dimClassResult['field-filled'], false);
  assert.equal(dimClassResult['field-changed'], false);
});
