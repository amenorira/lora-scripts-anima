const test = require('node:test');
const assert = require('node:assert/strict');
const { TRAINING_CORE_SCRIPTS, loadFrontend, readRepo, trainingFieldSections } = require('./helpers.cjs');

function application(profile, values = {}) {
  const context = loadFrontend(['shared/constants', 'shared/utils', 'app/config', ...TRAINING_CORE_SCRIPTS, 'training/toml', 'training/dataset-repeat', 'training/config-io'], {
    window: { TRAIN_SECTIONS: trainingFieldSections() }, document: { getElementById: () => null, querySelectorAll: () => [] }, btoa, TextEncoder, clearTimeout,
    requestAnimationFrame: callback => setTimeout(callback, 0), cancelAnimationFrame: clearTimeout,
  });
  const w = context.window;
  context.ROUTE_CONFIG = w.ROUTE_CONFIG;
  w.t = key => key;
  const app = Object.assign({}, w.utilsMixin, w.trainingCoreMixin, w.trainingTomlMixin, w.datasetRepeatMixin, w.trainingConfigIoMixin, {
    t: key => key, toast() {}, pushHistory() {}, _persistProfileFieldSources() {},
    _persistProfileDrafts() {}, _scheduleProfileFieldWatchers() {},
    _allShowIfKeys: () => [], updateTomlDebounced() {}, updateToml() {},
    renderTrainingForm() {}, $nextTick: callback => callback(),
  });
  app.formDefaults = app._buildFormDefaults(profile);
  app.form = { ...app.formDefaults, model_train_type: profile, ...values };
  app.formErrors = {};
  app.currentRoute = 'train-basic';
  app._activeTrainType = profile;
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

function watchAutoValues(app) {
  // Load the shipped Alpine reactivity/watch implementation without starting
  // its DOM scan. Microtasks are enabled before registering production watchers.
  const context = loadFrontend(['vendor/alpine.min', ...TRAINING_CORE_SCRIPTS], {
    window: { Element: class {} },
    document: { createElement: () => ({}), addEventListener() {} },
    MutationObserver: class {}, queueMicrotask() {}, setTimeout, clearTimeout,
  });
  context.queueMicrotask = queueMicrotask;
  const alpine = context.window.Alpine;
  const triggered = { calls: 0 };
  app.form = alpine.reactive(app.form);
  app.$nextTick = alpine.nextTick;
  app._watchTrainingState = (getter, callback) => context.window.trainingCoreMixin._watchTrainingState.call(app,
    getter, (...args) => { triggered.calls++; callback(...args); });
  app.setupAutoValueWatchers();
  return triggered;
}

test('optimizer drafts survive Alpine dependency watchers and later edits still trigger constraints', async () => {
  const app = application('anima-lora', { optimizer_type: 'AdamW8bit', adafactor_relative_step: true });
  app._profileFieldSources = {};
  app._replaceProfileFieldSources('anima-lora', app.formDefaults, ['optimizer_type', 'adafactor_relative_step']);
  const triggered = watchAutoValues(app);
  const settle = () => app.$nextTick();
  try {
    await settle();
    app.setField('optimizer_type', 'AdaFactor');
    // Resolve against restored relative_step=false before asynchronous watchers
    // can mask a one-pass reset using the old relative_step=true state.
    assert.equal(app.form.learning_rate, '2e-5');
    assert.equal(app.form.adafactor_scale_parameter, false);
    await settle();
    assert.equal(app.form.learning_rate, '2e-5');
    app.setField('adafactor_relative_step', true);
    await settle();
    assert.ok(triggered.calls > 0);
    assert.equal(app.form.adafactor_scale_parameter, true);
    app.setField('adafactor_relative_step', false);
    await settle();
    assert.equal(app.form.adafactor_scale_parameter, false);
    app.setField('adafactor_warmup_init', true);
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
    assert.equal(app.form.adafactor_scale_parameter, false);
    assert.equal(app.form.adafactor_warmup_init, true);
    assert.equal(app._fieldSources.learning_rate, 'user');
    assert.equal(app.form.lr_scheduler, 'cosine');
    app.setField('adafactor_relative_step', true);
    await settle();
    assert.equal(app.form.lr_scheduler, 'constant');
    assert.equal(app.form.lr_warmup_steps, 0);
  } finally {
    app._autoValueWatchers.forEach(dispose => dispose());
  }
});

test('Krea imported preview conflicts retain editable paths and can be resolved in either direction', () => {
  for (const [clear, keep] of [['turbo_dit', 'turbo_lora'], ['turbo_lora', 'turbo_dit']]) {
    const app = application('krea2-lora', { enable_krea_samples: true,
      turbo_dit: './turbo.safetensors', turbo_lora: './turbo-lora.safetensors' });
    app._applyInitialAutoValues();
    const keptPath = app.form[keep];
    assert.ok(app.formErrors.turbo_lora);
    assert.equal(app._readonlyReason(app.findFieldDef(clear)), '');
    app.setField(clear, '');
    assert.equal(app.form[keep], keptPath);
    assert.equal(Object.keys(app._kreaOptionErrors()).length, 0);
  }
  const app = application('krea2-lora', { enable_krea_samples: true,
    convrot_int8: true, blocks_to_swap: 2, turbo_dit: './turbo.safetensors' });
  app._applyInitialAutoValues();
  app.setField('convrot_int8', false);
  app.setField('blocks_to_swap', 0);
  assert.equal(app.form.turbo_dit, './turbo.safetensors');
  assert.equal(Object.keys(app._kreaOptionErrors()).length, 0);
});

test('step estimate rows, total batch size and warning states handle single, reg, multi-GPU, max-steps and Krea modes', () => {
  const dict = JSON.parse(readRepo('frontend/i18n/zh-CN.json'));
  const lookup = key => key.split('.').reduce((node, part) => (node ? node[part] : undefined), dict) || key;
  const app = application('anima-lora');
  app.t = lookup;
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
  assert.equal(app.stepEstimateTotalText(), '1,020 步');
  assert.equal(app.stepEstimateTotalBatchText(), '4');
  assert.equal(app.stepEstimateTotalBatchHint(), '批次大小 2 × 梯度累积 2 = 4');
  const standardRows = app.stepEstimateRows();
  assert.deepEqual(Array.from(standardRows, row => row.key), ['train', 'batches', 'epoch', 'total']);
  assert.equal(standardRows[0].expr, '训练图 17 张 × 重复 12 次');
  assert.equal(standardRows[1].expr, '204 样本按宽高比分 15 个桶，每桶按批次大小 2 划分（向上取整）');
  assert.equal(standardRows[1].op, '=');
  assert.equal(standardRows[3].isTotal, true);
  assert.equal(standardRows[3].result, '1,020 步');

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
  assert.equal(app.stepEstimateEpochsLabel(), '约合轮数');
  assert.equal(app.stepEstimateTotalBatchText(), '8（2 张 GPU）');
  const regRows = app.stepEstimateRows();
  assert.deepEqual(Array.from(regRows, row => row.key), ['train', 'reg', 'batches', 'epoch', 'total']);
  assert.match(regRows[1].expr, /另有 10 张未使用/);
  assert.match(regRows[2].expr, /^合计 400 样本/);
  assert.match(regRows[3].expr, /÷ 2 张 GPU ÷ 梯度累积 2/);
  assert.match(regRows[4].expr, /按最大训练步数停止/);

  // Krea 2 uses approximate batch operator.
  app.stepEstimate = {
    engine_id: 'musubi_tuner',
    subsets: [{ name: 'dir_a', image_count: 32, repeats: 6, sample_count: 192, is_reg: false }],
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
  assert.equal(kreaRows[1].op, '≈');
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
