const { test } = require('node:test');
const assert = require('node:assert/strict');
const { TRAINING_CORE_SCRIPTS, loadFrontend, deferred } = require('./helpers.cjs');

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
