const { test } = require('node:test');
const assert = require('node:assert/strict');
const { TRAINING_CORE_SCRIPTS, loadFrontend, composeMixins, deferred, trainingFieldSections } = require('./helpers.cjs');

function importApplication(fields = [{ key: 'learning_rate' }], dictionary = null) {
  const readers = [], requests = [], toasts = [], ticks = [], persisted = [];
  const { window } = loadFrontend(['shared/utils', 'training/profiles', 'training/config-io'], {
    window: { getVisibleSections: () => [{ fields }], TRAIN_GROUP_MAP: { 'anima-lora': 'anima', 'sdxl-lora': 'sdxl' } },
    FileReader: class {
      constructor() { readers.push(this); }
      readAsText() {}
    },
    fetch: async (_url, options) => {
      const pending = deferred();
      requests.push({ ...pending, body: JSON.parse(options.body) });
      return pending.promise;
    },
    localStorage: { setItem: (_key, value) => persisted.push(JSON.parse(value)) },
  });
  const app = Object.assign({}, window.utilsMixin, window.trainingProfiles, window.trainingConfigIoMixin, {
    trainTypes: ['anima-lora', 'sdxl-lora'].map(v => ({ v })),
    form: { model_train_type: 'anima-lora', learning_rate: 'original' },
    currentRoute: 'train-basic', _routeTransitionSeq: 0, _optimizerDrafts: {},
    loadSystemCapabilities: async () => ({backend: 'cuda', capabilities: {}}),
    _buildFormDefaults: type => ({ model_train_type: type, learning_rate: 'default' }),
    _replaceProfileFieldSources() {}, _normalizeProfileSelectValues() {}, _captureProfileDraft() {},
    _persistProfileDrafts() {}, _persistProfileFieldSources() {}, updateToml() {}, rebuildForm() {},
    _persistActiveTrainingForm() { persisted.push(JSON.parse(JSON.stringify(this.form))); },
    switchTrainType(type) { this.form = { model_train_type: type }; },
    $nextTick: callback => ticks.push(callback),
    toast: (...args) => toasts.push(args),
    t: key => (dictionary ? key.split('.').reduce((v, part) => v?.[part], dictionary) ?? key : key),
  });
  const select = name => app.handleConfigFileImport({ target: { files: [{ name }], value: name } });
  const read = index => readers[index].onload({ target: { result: String(index) } });
  const respond = (index, value, type = 'anima-lora') => requests[index].resolve({ json: async () => ({
    status: 'success', data: { data: { model_train_type: type, learning_rate: value }, document_id: value },
  }) });
  return { app, readers, requests, toasts, ticks, persisted, select, read, respond };
}

test('unsupported imported selections reject before changing the form, profile or document', async () => {
  const fields = [{ key: 'network_module', type: 'select', options: [
    { v: 'networks.lora_anima', group: 'anima' }, { v: 'networks.lora', group: 'sdxl' },
    { v: 'lycoris.kohya', group: ['anima', 'sdxl'] },
  ] }];
  for (const type of ['anima-lora', 'sdxl-lora']) {
    for (const value of ['networks.legacy_lora', type === 'anima-lora' ? 'networks.lora' : 'networks.lora_anima', null]) {
      const h = importApplication(fields);
      h.app.t = key => key === 'common.unsupportedConfigOption' ? 'Unsupported {field}: {value}' : key;
      h.app._trainingDocumentId = 'original-document';
      h.app._lastConfigImportIgnoredFields = ['previous-import'];
      const original = h.app.form;
      h.select('invalid.yaml');
      const pending = h.read(0);
      h.requests[0].resolve({ json: async () => ({ status: 'success', data: {
        data: { model_train_type: type, network_module: value }, document_id: 'replacement-document',
      } }) });
      await pending;
      assert.equal(h.app.form, original);
      assert.equal(h.app._trainingDocumentId, 'original-document');
      assert.deepEqual(h.app._lastConfigImportIgnoredFields, ['previous-import']);
      assert.equal(h.persisted.length, 0);
      assert.equal(h.ticks.length, 0);
      assert.deepEqual(h.toasts, [[`common.parseError: Unsupported network_module: ${JSON.stringify(value)}`, 'error']]);
    }
  }
  const h = importApplication(fields);
  h.app.currentRoute = 'monitor';
  h.app._ensureTrainingSession = () => assert.fail('invalid history import must not initialize a session');
  const original = h.app.form;
  assert.throws(() => h.app._applyImportedFlatConfig({ network_module: 'networks.legacy_lora' }));
  assert.equal(h.app.form, original);
});

test('newest selected file wins for out-of-order reads and parse responses', async () => {
  for (const delayRead of [false, true]) {
    const h = importApplication();
    h.select('A');
    const pendingA = delayRead ? null : h.read(0);
    h.select('B');
    const pendingB = h.read(1);
    h.respond(delayRead ? 0 : 1, 'B');
    await pendingB;
    if (delayRead) await h.read(0);
    else { h.respond(0, 'A'); await pendingA; }
    assert.equal(h.app.form.learning_rate, 'B');
    assert.equal(h.app._trainingDocumentId, 'B');
    assert.equal(h.toasts.length, 1);
    assert.equal(h.persisted.length, 1);
    assert.equal(h.app.formHistory.length, 1);
  }
});

test('replaced forms and route transitions invalidate pending imports, including stale errors', async () => {
  for (const change of [h => { h.app.form = { model_train_type: 'anima-lora', learning_rate: 'reset' }; },
    h => { h.app.form.model_train_type = 'sdxl-lora'; },
    h => { h.app._routeTransitionSeq++; }]) {
    for (const fail of [false, true]) {
      const h = importApplication();
      h.select('A');
      const pending = h.read(0);
      change(h);
      if (fail) h.requests[0].reject(new Error('obsolete'));
      else h.respond(0, 'A');
      await pending;
      assert.equal(h.app._trainingDocumentId, null);
      assert.equal(h.toasts.length, 0);
      assert.equal(h.persisted.length, 0);
    }
  }
});

test('pending capability checks cannot overwrite edits, reset, navigation or newer imports', async () => {
  for (const interrupt of [
    a => { a.form.learning_rate = 'edited'; a._setFieldSource('learning_rate', 'user'); },
    a => { a.form = {...a.form}; }, a => { a._routeTransitionSeq++; },
    a => { a.form.model_train_type = 'sdxl-lora'; }, a => a._beginConfigImport(),
  ]) {
    const h = importApplication(), probe = deferred();
    h.app.loadSystemCapabilities = () => probe.promise;
    h.select('first');
    const pending = h.read(0);
    h.respond(0, 'obsolete', 'sdxl-lora');
    await new Promise(setImmediate);
    interrupt(h.app);
    probe.resolve({backend: 'rocm', capabilities: {}});
    await pending;
    assert.equal(h.ticks.length + h.persisted.length + h.toasts.length, 0);
    assert.equal(h.app._trainingDocumentId, null);
  }
});

test('cross-profile file import survives the real Alpine training type watcher', async () => {
  const context = {
    window: { Element: class {}, t: key => key,
      getVisibleSections: () => [{ fields: [{ key: 'learning_rate' }, { key: 'network_module' }] }] },
    document: { createElement: () => ({}) }, MutationObserver: class {},
    queueMicrotask() {}, setTimeout, clearTimeout,
  };
  loadFrontend(['vendor/alpine.min', ...TRAINING_CORE_SCRIPTS, 'training/config-io'], context);
  context.queueMicrotask = queueMicrotask;
  const alpine = context.window.Alpine;
  let renders = 0;
  const app = alpine.reactive(Object.assign({}, context.window.trainingCoreMixin, context.window.trainingConfigIoMixin, {
    currentRoute: 'train-basic', form: { model_train_type: 'anima-lora', learning_rate: 'original' },
    _activeTrainType: 'anima-lora', trainTypes: ['anima-lora', 'sdxl-lora'].map(v => ({ v })),
    _buildFormDefaults: type => ({ model_train_type: type, learning_rate: 'default', network_module: 'networks.lora' }),
    _profileFormFromDraft: (_type, defaults) => ({ ...defaults }),
    _invalidateTrainingPickers() {}, _clearProfileFieldWatchers() {}, _destroyTrainTypePanel() {},
    _captureProfileDraft() {}, _captureProfileFieldSources() {}, _activateProfileFieldSources() {},
    _normalizeProfileSelectValues() {}, _defaultNetworkModule: () => 'networks.lora', _syncKrea2CacheDir() {},
    _persistProfileDrafts() {}, _persistProfileFieldSources() {}, _refreshTrainingOptionErrors() {},
    renderTrainingForm() { renders++; }, _scheduleProfileFieldWatchers() {},
    updateToml() {}, rebuildForm() {}, _replaceProfileFieldSources() {},
    $nextTick: callback => alpine.nextTick(callback),
  }));
  app._setupTrainTypeWatcher();
  try {
    const applied = await app._applyImportedFlatConfig({ model_train_type: 'sdxl-lora', learning_rate: 'imported' }, () => true);
    assert.notEqual(applied, false);
    assert.equal(app.form.learning_rate, 'imported');
    assert.equal(renders, 1);
  } finally { app._trainTypeWatcher(); }
});

test('select fields canonicalize valueAliases and accept legacyValues without exposing them in dropdown options', async () => {
  const fields = [
    {
      key: 'optimizer_type',
      type: 'select',
      default: 'adamw8bit',
      groups: [{ label: 'Baseline', options: [{ v: 'adamw8bit', l: 'AdamW8bit' }, { v: 'prodigyopt.Prodigy', l: 'Prodigy' }, { v: 'pytorch_optimizer.CAME', l: 'CAME' }] }],
      legacyValues: ['torch.optim.Adam', 'torch.optim.NAdam', 'torch.optim.RAdam', 'torch.optim.SGD'],
      valueAliases: { adamw8bit: 'adamw8bit', prodigy: 'prodigyopt.Prodigy', came: 'pytorch_optimizer.CAME' },
    },
    { key: 'learning_rate' },
  ];
  const h = importApplication(fields);
  const { window: profileWin } = loadFrontend(['training/profiles'], {
    window: { getVisibleSections: () => [{ fields }], TRAIN_GROUP_MAP: { 'krea2-lora': 'krea2' } },
  });
  h.app.trainTypes = [{ v: 'krea2-lora' }];
  h.app.form = { model_train_type: 'krea2-lora', optimizer_type: 'adamw8bit', learning_rate: '1e-4' };
  h.app._buildFormDefaults = () => ({ model_train_type: 'krea2-lora', optimizer_type: 'adamw8bit', learning_rate: '1e-4' });
  h.app._normalizeProfileSelectValues = profileWin.trainingProfiles._normalizeProfileSelectValues;
  h.app._syncKrea2CacheDir = () => false;

  // Visible dropdown options must exclude hidden legacy values.
  assert.deepEqual(
    h.app._selectFieldOptions(fields[0]).map(o => o.v),
    ['adamw8bit', 'prodigyopt.Prodigy', 'pytorch_optimizer.CAME'],
  );

  // Import accepts case-insensitive aliases and canonicalizes before storing.
  for (const [raw, expected] of [['AdamW8bit', 'adamw8bit'], ['Prodigy', 'prodigyopt.Prodigy'], [' CAME ', 'pytorch_optimizer.CAME']]) {
    const applied = await h.app._applyImportedFlatConfig({ model_train_type: 'krea2-lora', optimizer_type: raw }, () => true);
    assert.equal(applied.optimizer_type, expected);
  }

  // Import accepts all 4 hidden legacy torch optimizers and retains them past _normalizeProfileSelectValues.
  for (const legacy of ['torch.optim.Adam', 'torch.optim.RAdam', 'torch.optim.NAdam', 'torch.optim.SGD']) {
    const applied = await h.app._applyImportedFlatConfig({ model_train_type: 'krea2-lora', optimizer_type: legacy }, () => true);
    assert.equal(applied.optimizer_type, legacy);
  }

  // Draft recovery (_normalizeProfileSelectValues) canonicalizes aliases, retains legacy values, and resets unknown values.
  const draftAlias = { optimizer_type: 'Prodigy' };
  h.app._normalizeProfileSelectValues('krea2-lora', { optimizer_type: 'adamw8bit' }, draftAlias);
  assert.equal(draftAlias.optimizer_type, 'prodigyopt.Prodigy');

  const draftLegacy = { optimizer_type: 'torch.optim.SGD' };
  h.app._normalizeProfileSelectValues('krea2-lora', { optimizer_type: 'adamw8bit' }, draftLegacy);
  assert.equal(draftLegacy.optimizer_type, 'torch.optim.SGD');

  const draftInvalid = { optimizer_type: 'BogusOptimizer' };
  h.app._normalizeProfileSelectValues('krea2-lora', { optimizer_type: 'adamw8bit' }, draftInvalid);
  assert.equal(draftInvalid.optimizer_type, 'adamw8bit');

  // Import still rejects unknown values and prototype property names.
  for (const invalid of ['BogusOptimizer', 'toString', 'constructor']) {
    assert.throws(() => h.app._applyImportedFlatConfig({ model_train_type: 'krea2-lora', optimizer_type: invalid }, () => true));
  }
});

test('Krea 2 validation accepts cleared empty max_timestep as default 1000', () => {
  const { window } = loadFrontend(['training/validation']);
  const app = composeMixins(window.trainingValidation, {
    form: { model_train_type: 'krea2-lora', min_timestep: 0, max_timestep: '' },
    t: k => k,
  });
  const errors = app._kreaOptionErrors();
  assert.equal(errors.max_timestep, undefined);
});

test('frontend validation matches backend contract for timestep, resolution, base_weights, lokr_factor and loraplus', () => {
  const { window } = loadFrontend(['training/validation'], {
    window: { TRAIN_GROUP_MAP: { 'anima-lora': 'anima', 'sdxl-lora': 'sdxl', 'moss-image-lora': 'moss', 'krea2-lora': 'krea2' } },
  });
  const makeApp = form => composeMixins(window.trainingValidation, {
    form: { vae: 'v.safetensors', qwen3: 'q.safetensors', ...form },
    formErrors: {},
    _allSections: () => [],
    t: k => (k === 'common.resolutionStepError' ? 'step:{step}' : k),
    $nextTick: () => {},
    focusTrainingField: () => {},
  });

  // SDXL min_timestep >= max_timestep blocked; empty string and min < max allowed.
  let app = makeApp({ model_train_type: 'sdxl-lora', min_timestep: 500, max_timestep: 500 });
  assert.equal(app.validateForm(), false);
  assert.equal(app.formErrors.min_timestep, 'common.minTimestepError');
  app = makeApp({ model_train_type: 'sdxl-lora', min_timestep: '', max_timestep: 500 });
  assert.equal(app.validateForm(), true);
  app = makeApp({ model_train_type: 'sdxl-lora', min_timestep: 200, max_timestep: 600 });
  assert.equal(app.validateForm(), true);

  // Resolution step: 16 for Anima/MOSS/Krea2, 32 for SDXL.
  app = makeApp({ model_train_type: 'anima-lora', resolution: '1000,1024' });
  assert.equal(app.validateForm(), false);
  assert.equal(app.formErrors.resolution, 'step:16');
  app = makeApp({ model_train_type: 'moss-image-lora', resolution: '1008,1024' });
  assert.equal(app.validateForm(), true);
  app = makeApp({ model_train_type: 'krea2-lora', resolution: '1000,1024' });
  assert.equal(app.validateForm(), false);
  assert.equal(app.formErrors.resolution, 'step:16');
  app = makeApp({ model_train_type: 'krea2-lora', resolution: '1024' });
  assert.equal(app.validateForm(), true);
  app = makeApp({ model_train_type: 'krea2-lora', resolution: '1024,1024' });
  assert.equal(app.validateForm(), true);
  app = makeApp({ model_train_type: 'sdxl-lora', resolution: '1008,1024' });
  assert.equal(app.validateForm(), false);
  assert.equal(app.formErrors.resolution, 'step:32');

  // base_weights_multiplier alignment and finite numeric check.
  app = makeApp({ model_train_type: 'sdxl-lora', base_weights: 'a.safetensors, b.safetensors', base_weights_multiplier: '0.5' });
  assert.equal(app.validateForm(), false);
  assert.equal(app.formErrors.base_weights_multiplier, 'common.baseWeightsMultiplierError');
  app = makeApp({ model_train_type: 'sdxl-lora', base_weights: 'a.safetensors, b.safetensors', base_weights_multiplier: '0.5, nan' });
  assert.equal(app.validateForm(), false);
  assert.equal(app.formErrors.base_weights_multiplier, 'common.invalidNumericValue');
  app = makeApp({ model_train_type: 'sdxl-lora', base_weights: '', base_weights_multiplier: 'abc' });
  assert.equal(app.validateForm(), true);
  app = makeApp({ model_train_type: 'sdxl-lora', base_weights: 'a.safetensors, b.safetensors', base_weights_multiplier: '0.5, 0.8' });
  assert.equal(app.validateForm(), true);
  app = makeApp({ model_train_type: 'sdxl-lora', base_weights: ['a.safetensors', 'b.safetensors'], base_weights_multiplier: [0.5] });
  assert.equal(app.validateForm(), false);
  assert.equal(app.formErrors.base_weights_multiplier, 'common.baseWeightsMultiplierError');
  app = makeApp({ model_train_type: 'sdxl-lora', base_weights: ['a.safetensors', 'b.safetensors'], base_weights_multiplier: [0.5, 1.0] });
  assert.equal(app.validateForm(), true);

  // LoKr factor rejects 0/-2/1.5/bool across native and LyCORIS modules.
  for (const modCfg of [
    { network_module: 'networks.lokr' },
    { network_module: 'lycoris.kohya', lycoris_algo: 'lokr' },
  ]) {
    for (const bad of [0, -2, '1.5', true]) {
      app = makeApp({ model_train_type: 'sdxl-lora', ...modCfg, lokr_factor: bad });
      assert.equal(app.validateForm(), false);
      assert.equal(app.formErrors.lokr_factor, 'field.krea_factorRangeError');
    }
    app = makeApp({ model_train_type: 'sdxl-lora', ...modCfg, lokr_factor: -1 });
    assert.equal(app.validateForm(), true);
  }

  // LoRA+: applicable module without ratio is blocked; MOSS ignores hidden TE ratio; Krea 2 checks enable_loraplus.
  app = makeApp({ model_train_type: 'anima-lora', network_module: 'networks.lora_anima', enable_loraplus: true });
  assert.equal(app.validateForm(), false);
  assert.equal(app.formErrors.loraplus_lr_ratio, 'common.loraplusRatioRequired');
  app = makeApp({ model_train_type: 'moss-image-lora', network_module: 'networks.lora_generic', enable_loraplus: true, loraplus_text_encoder_lr_ratio: 4 });
  assert.equal(app.validateForm(), false);
  assert.equal(app.formErrors.loraplus_lr_ratio, 'common.loraplusRatioRequired');
  app = makeApp({ model_train_type: 'krea2-lora', network_module: 'amecore.lora_krea2', enable_loraplus: true });
  assert.equal(app.validateForm(), false);
  assert.equal(app.formErrors.loraplus_lr_ratio, 'common.loraplusRatioRequired');
  app = makeApp({ model_train_type: 'anima-lora', network_module: 'lycoris.kohya', lycoris_algo: 'loha', enable_loraplus: true });
  assert.equal(app.validateForm(), true);
  app = makeApp({ model_train_type: 'anima-lora', network_module: 'lycoris.kohya', lycoris_algo: 'lora', enable_loraplus: true });
  assert.equal(app.validateForm(), false);
  assert.equal(app.formErrors.loraplus_lr_ratio, 'common.loraplusRatioRequired');

  // Verify 4 profiles against real backend schema exported by trainingFieldSections() with real _fieldShowIfMet.
  const realSections = trainingFieldSections();
  const realCtx = loadFrontend(['app/config', 'training/conditions', 'training/validation'], {
    window: {
      TRAIN_SECTIONS: realSections,
      TRAIN_GROUP_MAP: { 'sdxl-lora': 'sdxl', 'anima-lora': 'anima', 'moss-image-lora': 'moss_image', 'krea2-lora': 'krea2' },
    },
  });
  const realApp = form => composeMixins(realCtx.window.trainingConditions, realCtx.window.trainingValidation, {
    form: {
      pretrained_model_name_or_path: 'm.safetensors',
      dit: 'd.safetensors',
      vae: 'v.safetensors',
      qwen3: 'q.safetensors',
      text_encoder: 'te.safetensors',
      train_data_dir: 'train',
      dataset_cache_dir: './cache',
      caption_extension: '.txt',
      network_module: form.model_train_type === 'krea2-lora' ? 'amecore.lora_krea2' : 'networks.lora',
      learning_rate: '1e-4',
      output_name: 'test',
      output_dir: './output',
      ...form,
    },
    formErrors: {},
    _allSections: () => realCtx.window.getVisibleSections(form.model_train_type),
    _numberConstraints: field => field,
    t: k => (k === 'common.resolutionStepError' ? 'step:{step}' : k),
    $nextTick: () => {},
    focusTrainingField: () => {},
  });
  for (const [profile, badRes, okRes] of [
    ['sdxl-lora', '1008,1024', '1024,1024'],
    ['anima-lora', '1000,1024', '1008,1024'],
    ['moss-image-lora', '1000,1024', '1008,1024'],
    ['krea2-lora', '1000,1024', '1024,1024'],
  ]) {
    let ra = realApp({ model_train_type: profile, resolution: badRes });
    assert.equal(ra.validateForm(), false, profile);
    assert.ok(ra.formErrors.resolution, profile);
    ra = realApp({ model_train_type: profile, resolution: okRes });
    assert.equal(ra.validateForm(), true, profile);
  }
  const realKreaLoraPlus = realApp({ model_train_type: 'krea2-lora', network_module: 'amecore.lora_krea2', enable_loraplus: true });
  assert.equal(realKreaLoraPlus.validateForm(), false);
  assert.equal(realKreaLoraPlus.formErrors.loraplus_lr_ratio, 'common.loraplusRatioRequired');
  const realKreaRatioMin = realApp({
    model_train_type: 'krea2-lora',
    network_module: 'amecore.lora_krea2',
    enable_loraplus: true,
    loraplus_lr_ratio: 0,
  });
  assert.equal(realKreaRatioMin.validateForm(), false);
  assert.equal(realKreaRatioMin.formErrors.loraplus_lr_ratio, 'common.invalidNumericValue');

  // block_swap_h2d_only requires gradient checkpointing on Anima/MOSS; Muon filters use_scalar by algo/profile.
  const h2dMissingCp = realApp({
    model_train_type: 'anima-lora',
    blocks_to_swap: 4,
    block_swap_h2d_only: true,
    gradient_checkpointing: false,
  });
  assert.equal(h2dMissingCp.validateForm(), false);
  assert.equal(h2dMissingCp.formErrors.block_swap_h2d_only, 'field.blockSwapH2dRequiresCheckpoint');
  const h2dWithCp = realApp({
    model_train_type: 'anima-lora',
    blocks_to_swap: 4,
    block_swap_h2d_only: true,
    gradient_checkpointing: true,
  });
  assert.equal(Boolean(h2dWithCp.formErrors.block_swap_h2d_only), false);
  const muonIgnoredScalar = makeApp({
    model_train_type: 'anima-lora',
    optimizer_type: 'Muon',
    network_module: 'lycoris.kohya',
    lycoris_algo: 'boft',
    use_scalar: true,
  });
  assert.equal(Object.keys(muonIgnoredScalar._muonOptionErrors()).length, 0);
  const muonCheckedScalar = makeApp({
    model_train_type: 'anima-lora',
    optimizer_type: 'Muon',
    network_module: 'lycoris.kohya',
    lycoris_algo: 'lora',
    use_scalar: true,
  });
  assert.equal(muonCheckedScalar._muonOptionErrors().use_scalar, 'field.muonNonMatrixConflict');
  const muonSdxl = makeApp({
    model_train_type: 'sdxl-lora',
    optimizer_type: 'Muon',
    network_module: 'lycoris.kohya',
    lycoris_algo: 'lora',
    use_scalar: true,
    train_norm: true,
  });
  assert.equal(Object.keys(muonSdxl._muonOptionErrors()).length, 0);

  // Krea 2 enforces block_swap_h2d_only -> gradient_checkpointing, checks train_norm under Muon/paired optimizers,
  // and uses Krea-specific base_weights quantization conflict key (no MOSS convrot_int8_text_encoder leak).
  const kreaH2dMissingCp = realApp({
    model_train_type: 'krea2-lora',
    blocks_to_swap: 4,
    block_swap_h2d_only: true,
    gradient_checkpointing: false,
  });
  assert.equal(kreaH2dMissingCp.validateForm(), false);
  assert.equal(kreaH2dMissingCp.formErrors.block_swap_h2d_only, 'field.blockSwapH2dRequiresCheckpoint');
  const kreaMuonNorm = makeApp({
    model_train_type: 'krea2-lora',
    optimizer_type: 'torch.optim.Muon',
    network_module: 'lycoris.kohya',
    lycoris_algo: 'lora',
    train_norm: true,
  });
  assert.equal(kreaMuonNorm._muonOptionErrors().train_norm, 'field.muonNonMatrixConflict');
  const kreaPairedNorm = makeApp({
    model_train_type: 'krea2-lora',
    optimizer_type: 'vendor.lora_muon.LoRA_Muon',
    network_module: 'lycoris.kohya',
    lycoris_algo: 'lora',
    train_norm: true,
  });
  assert.equal(kreaPairedNorm._kreaOptionErrors().optimizer_type, 'field.krea_paired_optimizerHint');
  const kreaBaseWeightsQuant = makeApp({
    model_train_type: 'krea2-lora',
    base_weights: 'a.safetensors',
    fp8_scaled: true,
  });
  assert.equal(kreaBaseWeightsQuant._kreaOptionErrors().base_weights, 'field.base_weightsKreaQuantConflict');
  const kreaMuonScalar = makeApp({
    model_train_type: 'krea2-lora',
    optimizer_type: 'torch.optim.Muon',
    network_module: 'lycoris.kohya',
    lycoris_algo: 'lora',
    use_scalar: true,
  });
  assert.equal(kreaMuonScalar._muonOptionErrors().use_scalar, 'field.muonNonMatrixConflict');

  // Non-numeric min_timestep must not attach range error to max_timestep; valid reversed bounds still flag max_timestep.
  const kreaNanMinTs = makeApp({
    model_train_type: 'krea2-lora',
    min_timestep: 'abc',
    max_timestep: 800,
  });
  assert.equal(kreaNanMinTs._kreaOptionErrors().max_timestep, undefined);
  const kreaReversedTs = makeApp({
    model_train_type: 'krea2-lora',
    min_timestep: 600,
    max_timestep: 400,
  });
  assert.equal(kreaReversedTs._kreaOptionErrors().max_timestep, 'field.kreaTimestepRangeError');

  // Specialized semantic error takes precedence over generic numeric validation.
  const specializedPrecedence = realApp({
    model_train_type: 'anima-lora',
    optimizer_type: 'Muon',
    muon_momentum: 1.5,
  });
  assert.equal(specializedPrecedence.validateForm(), false);
  assert.equal(specializedPrecedence.formErrors.muon_momentum, 'field.muonMomentumRangeError');
});

test('invalid output names block training and focus the field', async () => {
  const requests = [], focused = [];
  const { window } = loadFrontend(['shared/utils', ...TRAINING_CORE_SCRIPTS, 'training/toml'], {
    window: { TRAIN_GROUP_MAP: {} }, fetch: url => requests.push(url),
  });
  const app = composeMixins(window.utilsMixin, window.trainingCoreMixin, window.trainingTomlMixin, {
    form: { model_train_type: 'sdxl-lora', output_name: 'my_lora' },
    formErrors: {}, formDefaults: { output_name: 'my_lora' },
    _allSections: () => [], t: key => key, scheduleStepEstimate() {},
    $nextTick: fn => fn(), focusTrainingField: key => focused.push(key), toast() {},
  });

  const invalidValues = [...'<>:"/\\|?*', '\x00', '\x1f'].map(ch => 'portraits' + ch + 'v2');
  invalidValues.push('.', '..', ' .. ');
  for (const invalid of invalidValues) {
    app.form.output_name = invalid;
    app._refreshTrainingOptionErrors();
    assert.equal(app.formErrors.output_name, 'field.outputNameCharacterError');
    await app.startTraining();
    assert.equal(app.formErrors.output_name, 'field.outputNameCharacterError');
  }
  assert.deepEqual(focused, invalidValues.map(() => 'output_name'));
  assert.deepEqual(requests, []);
  for (const name of ['portrait_v2', 'my.lora', '人像 portraits_v2.1']) {
    app.form.output_name = name;
    app._refreshTrainingOptionErrors();
    assert.ok(!app.formErrors.output_name, name);
    assert.equal(app.validateForm(), true, name);
  }
});

test('resetAllParams prompts with openConfirm before resetting form (cancelled vs confirmed)', () => {
  const confirms = [];
  let performed = 0;
  const { window } = loadFrontend(['shared/utils', ...TRAINING_CORE_SCRIPTS], { window: {} });
  const app = composeMixins(window.utilsMixin, window.trainingCoreMixin, {
    form: { model_train_type: 'anima-lora', learning_rate: '9e-4' },
    currentTrainTypeLabel: 'Anima LoRA',
    t: key => key,
    openConfirm(opts) { confirms.push(opts); },
    _performResetAllParams() { performed++; this.form.learning_rate = '1e-4'; },
  });

  // Cancelled path: dialog opened without calling onConfirm -> form remains untouched.
  app.resetAllParams();
  assert.equal(performed, 0);
  assert.equal(app.form.learning_rate, '9e-4');
  assert.equal(confirms.length, 1);
  assert.equal(confirms[0].tone, 'warning');

  // Confirmed path: invoking onConfirm runs reset.
  confirms[0].onConfirm();
  assert.equal(performed, 1);
  assert.equal(app.form.learning_rate, '1e-4');
});
