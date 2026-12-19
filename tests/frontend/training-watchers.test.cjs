const test = require('node:test');
const assert = require('node:assert/strict');
const { TRAINING_CORE_SCRIPTS, loadFrontend, readRepo } = require('./helpers.cjs');

function runtime(overrides = {}) {
  const microtasks = [];
  const timers = new Map();
  const frames = new Map();
  let nextTimer = 0;
  const context = loadFrontend(['vendor/alpine.min', ...TRAINING_CORE_SCRIPTS], {
    window: { Element: class {}, t: (_key, fallback) => fallback,
      addEventListener() {}, removeEventListener() {} },
    document: { createElement: () => ({}), getElementById: () => null, querySelectorAll: () => [] },
    MutationObserver: class {}, queueMicrotask() {},
    setTimeout(callback) { const id = ++nextTimer; timers.set(id, callback); return id; },
    clearTimeout(id) { timers.delete(id); },
    requestAnimationFrame(callback) { const id = ++nextTimer; frames.set(id, callback); return id; },
    cancelAnimationFrame(id) { frames.delete(id); },
  });
  // Keep the real shipped Alpine reactivity and scheduler, without its DOM scan.
  // Controlling microtasks lets us stop either side of the effect/callback gap.
  context.queueMicrotask = callback => microtasks.push(callback);
  const app = context.window.Alpine.reactive(Object.assign({}, context.window.trainingCoreMixin, overrides));
  const flush = () => {
    let iterations = 0;
    while (microtasks.length) {
      assert.ok(++iterations < 100, 'watchers should settle');
      microtasks.shift()();
    }
  };
  const flushFrames = () => {
    for (const [id, callback] of [...frames]) {
      if (!frames.delete(id)) continue;
      callback();
    }
  };
  return { app, microtasks, timers, frames, flush, flushFrames };
}

test('training unsubscribe cancels queued effects and already queued callbacks', () => {
  for (const afterEffect of [false, true]) {
    const h = runtime({ form: { value: 0 } });
    const seen = [];
    const stop = h.app._watchTrainingState(() => h.app.form.value, (...args) => seen.push(args));
    h.app.form.value = 1;
    h.flush();
    assert.deepEqual(seen, [[1, 0]], 'the real listener runs while active');
    h.app.form.value = 2;
    assert.equal(h.microtasks.length, 1);
    if (afterEffect) {
      h.microtasks.shift()();
      assert.equal(h.microtasks.length, 1, 'callback is queued after its effect flushes');
    }
    stop();
    stop();
    h.flush();
    h.app.form.value = 3;
    h.flush();
    assert.deepEqual(seen, [[1, 0]], `no stale callback after stopping ${afterEffect ? 'after' : 'before'} effect flush`);
  }
});

test('conditional updates reuse panel rules but read current values in DOM order after panel replacement', () => {
  const row = (name, attrs) => ({
    name, getAttribute: key => attrs[key.slice('data-show-if-'.length)] ?? null,
    classList: { contains: key => key === 'field-hidden' },
  });
  const panel = rows => ({
    isConnected: true, scans: 0,
    querySelectorAll() { this.scans++; return rows; },
    set innerHTML(next) { rows = next; },
  });
  const form = panel([
    row('single', { key: 'mode', eq: 'a', or: 'b,c' }),
    row('all', { all: JSON.stringify([{ key: 'mode', eq: 'b' }, { key: 'extra', eq: true }]) }),
    row('other', { key: 'extra', neq: 'false' }),
    row('broken', { all: '{' }),
  ]);
  const dialog = panel([row('any', { any: JSON.stringify([[{ key: 'mode', eq: 'a' }], [{ key: 'mode', eq: 'b' }]]) })]);
  const { window } = loadFrontend(TRAINING_CORE_SCRIPTS, {
    window: {}, document: { getElementById: id => id === 'lycorisConfigContent' ? dialog : null },
  });
  const changes = [];
  const app = Object.assign({}, window.trainingCoreMixin, {
    form: { mode: 'a', extra: true }, _trainTypePanel: form,
    _setConditionalState(row, match) { changes.push([row.name, match]); },
    _queueConditionalMotion(items) { items.forEach(({ row, match }) => changes.push([row.name, match])); },
    updateToml() {},
  });
  app._syncAllConditionalFields();
  assert.deepEqual(changes.splice(0), [['single', true], ['all', false], ['other', true], ['broken', false], ['any', true]]);
  app.form.mode = 'b';
  app.showConditionalFields('mode');
  assert.deepEqual(changes.splice(0), [['all', true]]);
  app._visitConditionalRows('mode', (row, match) => changes.push([row.name, match]));
  assert.deepEqual(changes.splice(0), [['single', true], ['all', true], ['any', true]]);
  app.form.mode = 'd';
  app.showConditionalFields('mode');
  assert.deepEqual(changes.splice(0), [['single', false], ['all', false], ['any', false]]);
  app._replaceTrainingFormHtml(dialog, [row('new', { key: 'mode', neq: 'b' })]);
  app._syncAllConditionalFields();
  assert.deepEqual(changes, [['single', false], ['all', false], ['other', true], ['broken', false], ['new', true]]);
  assert.deepEqual([form.scans, dialog.scans], [1, 2]);
});

test('disposing the training form stops save and type listeners and clears pending saves', () => {
  const calls = { estimates: 0, switches: 0, saves: 0, scans: 0 };
  const h = runtime({
    currentRoute: 'train-basic', locale: 'en-US',
    _resumeTrainForm: () => false,
    _initializeTrainingFormState() {
      this.form = { model_train_type: 'anima-lora', learning_rate: 'initial' };
      this._activeTrainType = 'anima-lora';
      return { trainType: 'anima-lora', defaults: { ...this.form } };
    },
    _persistProfileDrafts() {}, _persistProfileFieldSources() {}, _captureProfileDraft() {},
    _persistActiveTrainingForm() { calls.saves++; },
    buildSectionNav() {}, renderTrainingForm() {},
    setupAutoValueWatchers() {}, setupShowIfWatchers() {}, setupReadonlyWatchers() {}, setupKreaDitFormatWatcher() {},
    scheduleShapeEstimate() { calls.estimates++; }, scheduleStepEstimate() {}, scheduleOutputPathInfo() {},
    switchTrainType() { calls.switches++; },
    refreshTrainingRealtimeState() {}, xfRefresh: async () => {},
    _invalidateTrainingPickers() {}, _cancelTrainingPreflight() {}, stopSectionScroll() {}, _destroyTrainTypePanel() {},
    _syncReadonlyDom() { calls.scans++; },
  });
  const app = h.app;
  app.buildTrainForm();
  app.form.learning_rate = 'edited';
  h.flush();
  assert.equal(h.timers.size, 1, 'editing schedules the production delayed save');
  app.form.model_train_type = 'sdxl-lora';
  h.microtasks.shift()();
  app.updateReadonlyStates(true);
  assert.equal(h.frames.size, 1);
  app._disposeTrainForm();
  assert.equal(h.timers.size, 0);
  const disposed = { ...calls };
  h.flush();
  h.flushFrames();
  app.form.learning_rate = 'after disposal';
  app.form.model_train_type = 'krea2-lora';
  h.flush();
  assert.deepEqual(calls, disposed);
  assert.equal(app._formWatcher, null);
  assert.equal(app._trainTypeWatcher, null);
  assert.equal(h.timers.size, 0);
  assert.equal(h.frames.size, 0);
});

test('split _formWatcher tracks shallowly without JSON.stringify and only triggers affected estimators', () => {
  const microtasks = [];
  const timers = new Map();
  let nextTimer = 0;
  let stringifyCalls = 0;
  const origStringify = JSON.stringify;
  const trackedJSON = Object.create(JSON);
  trackedJSON.stringify = (...args) => { stringifyCalls++; return origStringify(...args); };

  const sections = [
    { key: 'model', fields: [{ key: 'model_train_type' }, { key: 'pretrained_model_name_or_path' }, { key: 'mixed_precision' }] },
    { key: 'network', fields: [{ key: 'network_module' }, { key: 'network_dim' }] },
    { key: 'performance', fields: [{ key: 'full_bf16', showIf: { key: 'mixed_precision', eq: 'bf16' } }] },
    { key: 'save', fields: [{ key: 'output_dir' }] },
    { key: 'optimizer', fields: [{ key: 'learning_rate' }] },
  ];
  const context = loadFrontend(['vendor/alpine.min', ...TRAINING_CORE_SCRIPTS, 'training/shape-preview'], {
    window: {
      Element: class {},
      TRAIN_SECTIONS: sections,
      getVisibleSections: () => sections,
      t: (_k, fallback) => fallback,
      addEventListener() {},
      removeEventListener() {},
    },
    document: { createElement: () => ({}), getElementById: () => null, querySelectorAll: () => [] },
    MutationObserver: class {},
    queueMicrotask() {},
    JSON: trackedJSON,
    setTimeout(callback) { const id = ++nextTimer; timers.set(id, callback); return id; },
    clearTimeout(id) { timers.delete(id); },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
  });
  context.queueMicrotask = cb => microtasks.push(cb);
  const flush = () => {
    let n = 0;
    while (microtasks.length) {
      assert.ok(++n < 100);
      microtasks.shift()();
    }
  };
  const calls = { shape: 0, step: 0, output: 0, saves: 0 };
  const app = context.window.Alpine.reactive(Object.assign({}, context.window.trainingCoreMixin, context.window.trainingShapePreviewMixin, {
    currentRoute: 'train-basic',
    locale: 'en-US',
    _resumeTrainForm: () => false,
    _initializeTrainingFormState() {
      this.form = {
        model_train_type: 'anima-lora',
        pretrained_model_name_or_path: './m.safetensors',
        mixed_precision: 'bf16',
        network_module: 'networks.lora_anima',
        network_dim: 16,
        full_bf16: true,
        output_dir: './output',
        learning_rate: '1e-4',
        train_data_dir: './data',
        train_batch_size: 1,
        gpu_ids: ['0'],
      };
      this._activeTrainType = 'anima-lora';
      return { trainType: 'anima-lora', defaults: { ...this.form } };
    },
    _persistProfileDrafts() {}, _persistProfileFieldSources() {}, _captureProfileDraft() {},
    _persistActiveTrainingForm() { calls.saves++; },
    buildSectionNav() {}, renderTrainingForm() {},
    setupAutoValueWatchers() {}, setupShowIfWatchers() {}, setupReadonlyWatchers() {}, setupKreaDitFormatWatcher() {},
    scheduleShapeEstimate() { calls.shape++; },
    scheduleStepEstimate() { calls.step++; },
    scheduleOutputPathInfo() { calls.output++; },
    refreshTrainingRealtimeState() {}, xfRefresh: async () => {},
    _invalidateTrainingPickers() {}, _cancelTrainingPreflight() {}, stopSectionScroll() {}, _destroyTrainTypePanel() {},
  }));

  app.buildTrainForm();
  calls.shape = calls.step = calls.output = calls.saves = 0;
  stringifyCalls = 0;

  // Editing an unrelated field triggers autosave only, with zero JSON.stringify overhead.
  app.form.learning_rate = '2e-4';
  flush();
  assert.equal(stringifyCalls, 0, 'shallow form watcher never calls JSON.stringify');
  assert.equal(timers.size, 1, 'autosave timer scheduled');
  assert.deepEqual(calls, { shape: 0, step: 0, output: 0, saves: 0 });
  [...timers.values()].forEach(fn => fn());
  timers.clear();
  assert.equal(calls.saves, 1);

  // Editing output_dir triggers only output path check (+ autosave).
  app.form.output_dir = './out2';
  flush();
  assert.equal(calls.output, 1);
  assert.equal(calls.step, 0);
  assert.equal(calls.shape, 0);

  // Every key accessed by _stepEstimatePayload must trigger scheduleStepEstimate.
  const stepKeys = new Set();
  const probe = new Proxy({}, {
    get(_t, prop) { if (typeof prop === 'string') stepKeys.add(prop); return 'x'; },
  });
  app._stepEstimatePayload(probe);
  assert.ok(stepKeys.size >= 15);
  for (const key of stepKeys) {
    if (key === 'model_train_type') continue;
    const before = calls.step;
    app.form[key] = key === 'gpu_ids' ? ['0', '1'] : `val-${key}`;
    flush();
    assert.equal(calls.step, before + 1, `_stepEstimatePayload key "${key}" triggers scheduleStepEstimate`);
  }

  // Editing network_dim or a showIf dependency of a shape field (mixed_precision -> full_bf16) triggers shapeEstimate.
  const shapeBefore = calls.shape;
  app.form.network_dim = 32;
  flush();
  assert.equal(calls.shape, shapeBefore + 1);
  app.form.mixed_precision = 'fp16';
  flush();
  assert.equal(calls.shape, shapeBefore + 2, 'external showIf dependency (mixed_precision) triggers scheduleShapeEstimate');

  app._disposeTrainForm();
});

test('showConditionalFields skips redundant updateToml when visibility is unchanged and caches _allShowIfKeys', () => {
  let tomlCalls = 0;
  let sectionReads = 0;
  const row = {
    getAttribute: key => ({ 'data-show-if-key': 'mode', 'data-show-if-eq': 'b' }[key] ?? null),
    classList: { contains: cls => cls === 'field-hidden' },
  };
  const panel = { isConnected: true, querySelectorAll: () => [row] };
  const sectionsA = [{ key: 'a', fields: [{ key: 'child', showIf: { key: 'mode', eq: 'b' } }] }];
  const sectionsB = [{ key: 'b', fields: [{ key: 'other', showIf: { key: 'flag', eq: true } }] }];
  const { window } = loadFrontend(TRAINING_CORE_SCRIPTS, {
    window: {
      TRAIN_SECTIONS: sectionsA,
      getVisibleSections: type => {
        sectionReads++;
        return type === 'sdxl-lora' ? sectionsB : sectionsA;
      },
    },
    document: { getElementById: () => null },
  });
  const app = Object.assign({}, window.trainingCoreMixin, {
    form: { model_train_type: 'anima-lora', mode: 'a' },
    _trainTypePanel: panel,
    _setConditionalState() {},
    _queueConditionalMotion() {},
    updateToml() { tomlCalls++; },
  });
  app._syncAllConditionalFields();
  // No visibility change: updateToml must NOT be called.
  app.showConditionalFields('mode');
  assert.equal(tomlCalls, 0);
  // Visibility changes: updateToml MUST be called synchronously.
  app.form.mode = 'b';
  app.showConditionalFields('mode');
  assert.equal(tomlCalls, 1);
  // Second call with same value (e.g. from _showIfWatchers): no change -> no duplicate updateToml.
  app.showConditionalFields('mode');
  assert.equal(tomlCalls, 1);

  // _allShowIfKeys caches by (TRAIN_SECTIONS, trainType).
  assert.deepEqual(Array.from(app._allShowIfKeys()), ['mode']);
  assert.deepEqual(Array.from(app._allShowIfKeys()), ['mode']);
  assert.equal(sectionReads, 1);
  app.form.model_train_type = 'sdxl-lora';
  assert.deepEqual(Array.from(app._allShowIfKeys()), ['flag']);
  assert.equal(sectionReads, 2);
});

test('closed lycorisDialog does not recompute preview bindings and renders panel lazily on open', () => {
  const indexHtml = readRepo('frontend/index.html');
  const dialogMatch = indexHtml.match(/<dialog id="lycorisDialog"[\s\S]*?<\/dialog>/);
  assert.ok(dialogMatch, 'lycorisDialog exists in index.html');
  const dialogHtml = dialogMatch[0];
  assert.ok(dialogHtml.includes('x-effect="if (lycorisModalOpen) { lycorisModalMounted = true; _ensureLycorisPanel(); }"'));
  assert.ok(dialogHtml.includes('@dialog-after-close="if (!lycorisModalOpen) lycorisModalMounted = false"'));
  assert.ok(dialogHtml.includes('x-html="lycorisModalMounted ? lycorisSummaryHtml({ includeRankAlpha: true, panelOnly: true }) : \'\'"'));
  assert.ok(dialogHtml.includes('x-html="lycorisModalMounted ? lycorisConfigPreviewHtml() : \'\'"'));
  assert.ok(dialogHtml.includes('x-show="lycorisModalMounted && lycorisConfigNotes()"'));
  assert.ok(dialogHtml.includes('x-html="lycorisModalMounted ? shapeEstimateMetricsHtml() : \'\'"'));
  assert.ok(dialogHtml.includes('<div class="lycoris-form-scroll" id="lycorisConfigContent"></div>'),
    '#lycorisConfigContent stays outside x-if to preserve scroll and exit animation');

  // Verify with real Alpine reactivity that closed lycorisDialog never recomputes on form edits.
  const microtasks = [];
  let lycorisContent = {
    children: [],
    firstElementChild: null,
    innerHTML: '',
    replaceChildren() { this.children = []; this.firstElementChild = null; this.innerHTML = ''; },
    querySelectorAll: () => [],
  };
  let formRoot = {
    children: [],
    appendChild(el) { this.children.push(el); },
  };
  const destroyed = [];
  const context = loadFrontend(['vendor/alpine.min', ...TRAINING_CORE_SCRIPTS], {
    window: {
      Element: class {},
      TRAIN_SECTIONS: [{ key: 'network', fields: [
        { key: 'network_module', type: 'text', default: 'lycoris.kohya' },
        { key: 'lycoris_algo', type: 'text', default: 'lora', lycorisGroup: 'basic', lycorisOrder: 1 },
      ] }],
      getVisibleSections: () => context.window.TRAIN_SECTIONS,
      t: (_k, fb) => fb || _k,
      addEventListener() {},
      removeEventListener() {},
    },
    document: {
      createElement: () => ({
        className: '',
        dataset: {},
        children: [],
        setAttribute() {},
        getAttribute: () => null,
        remove() {},
        querySelectorAll: () => [],
        contains: () => false,
      }),
      getElementById: id => (id === 'lycorisConfigContent' ? lycorisContent : id === 'trainFormContent' ? formRoot : null),
      querySelector: () => null,
      querySelectorAll: () => [],
    },
    MutationObserver: class {},
    queueMicrotask() {},
    setTimeout,
    clearTimeout,
  });
  context.queueMicrotask = cb => microtasks.push(cb);
  const flush = () => { while (microtasks.length) microtasks.shift()(); };
  const alpine = context.window.Alpine;
  alpine.destroyTree = node => destroyed.push(node);
  alpine.initTree = () => {};
  alpine.mutateDom = fn => fn();

  const evalCounts = { summary: 0, preview: 0, notes: 0, metrics: 0, renderLycoris: 0, readonly: 0 };
  const app = alpine.reactive(Object.assign({}, context.window.trainingCoreMixin, {
    form: { model_train_type: 'anima-lora', network_module: 'lycoris.kohya', lycoris_algo: 'lora' },
    formDefaults: { model_train_type: 'anima-lora', network_module: 'lycoris.kohya', lycoris_algo: 'lora' },
    locale: 'en-US',
    t: key => key,
    esc: s => String(s),
    $nextTick: cb => cb(),
    buildSectionNav() {},
    _initCollapseState() {},
    _orderFieldsByDependencies: fields => fields,
    renderField: f => `<div data-field-row="${f.key}"></div>`,
    _renderLycorisConfigRow: () => '',
    _syncAllConditionalFields() {},
    updateReadonlyStates() { evalCounts.readonly++; },
    shapePreviewSupported() { return true; },
    lycorisSummaryHtml() { evalCounts.summary++; return String(this.form.lycoris_algo); },
    lycorisConfigPreviewHtml() { evalCounts.preview++; return String(this.form.lycoris_algo); },
    lycorisConfigNotes() { evalCounts.notes++; return String(this.form.lycoris_algo); },
    shapeEstimateMetricsHtml() { evalCounts.metrics++; return String(this.form.lycoris_algo); },
  }));
  const origRenderLycoris = context.window.trainingNetworkPanel.renderLycorisPanel;
  app.renderLycorisPanel = function() {
    evalCounts.renderLycoris++;
    origRenderLycoris.call(this);
    lycorisContent.firstElementChild = { nodeType: 1 };
    lycorisContent.children = [lycorisContent.firstElementChild];
  };

  // Initial renderTrainingForm must NOT pre-render #lycorisConfigContent.
  app.renderTrainingForm('anima-lora', null);
  assert.equal(evalCounts.renderLycoris, 0, 'renderTrainingForm does not pre-render LyCORIS panel');

  // Wire the exact dialog expressions into Alpine effects.
  const stops = [
    alpine.effect(() => { if (app.lycorisModalOpen) { app.lycorisModalMounted = true; app._ensureLycorisPanel(); } }),
    alpine.effect(() => (app.lycorisModalMounted ? app.lycorisSummaryHtml({ includeRankAlpha: true, panelOnly: true }) : '')),
    alpine.effect(() => (app.lycorisModalMounted ? app.lycorisConfigPreviewHtml() : '')),
    alpine.effect(() => (app.lycorisModalMounted ? app.lycorisConfigNotes() : '')),
    alpine.effect(() => (app.lycorisModalMounted ? app.shapeEstimateMetricsHtml() : '')),
  ];
  assert.deepEqual([evalCounts.summary, evalCounts.preview, evalCounts.notes, evalCounts.metrics], [0, 0, 0, 0]);

  // Editing form while dialog is closed causes 0 recomputations.
  app.form.lycoris_algo = 'lokr';
  flush();
  assert.deepEqual([evalCounts.summary, evalCounts.preview, evalCounts.notes, evalCounts.metrics], [0, 0, 0, 0]);

  // Opening dialog mounts lazily, syncs readonly states, and activates bindings.
  app.openLycorisConfig();
  flush();
  assert.equal(evalCounts.renderLycoris, 1);
  assert.equal(evalCounts.readonly, 1);
  assert.equal(app.lycorisModalMounted, true);
  assert.deepEqual([evalCounts.summary, evalCounts.preview, evalCounts.notes, evalCounts.metrics], [1, 1, 1, 1]);

  // Editing while open updates bindings.
  app.form.lycoris_algo = 'loha';
  flush();
  assert.deepEqual([evalCounts.summary, evalCounts.preview, evalCounts.notes, evalCounts.metrics], [2, 2, 2, 2]);

  // Closing keeps mounted until @dialog-after-close, then stops recomputing.
  app.closeLycorisConfig();
  flush();
  assert.equal(app.lycorisModalMounted, true, 'stays mounted during exit animation');
  if (!app.lycorisModalOpen) app.lycorisModalMounted = false;
  flush();
  app.form.lycoris_algo = 'lora';
  flush();
  assert.deepEqual([evalCounts.summary, evalCounts.preview, evalCounts.notes, evalCounts.metrics], [2, 2, 2, 2]);

  // Reopening reuses existing #lycorisConfigContent without re-rendering.
  app.openLycorisConfig();
  flush();
  assert.equal(evalCounts.renderLycoris, 1);

  // Clearing panel destroys tree and empties container; direct lycorisModalOpen = true still lazy-renders.
  app.lycorisModalOpen = false;
  app.lycorisModalMounted = false;
  flush();
  app._clearLycorisPanel();
  assert.equal(destroyed.length, 1);
  assert.equal(lycorisContent.children.length, 0);
  app.lycorisModalOpen = true;
  flush();
  assert.equal(app.lycorisModalMounted, true);
  assert.equal(evalCounts.renderLycoris, 2, 'direct lycorisModalOpen = true triggers lazy panel render');

  stops.forEach(s => alpine.release(s));
});

test('auto-value changes and unmounted LyCORIS showIf parents still trigger updateToml, and in-place gpu_ids edits trigger step estimate', () => {
  let tomlCalls = 0;
  const sections = [
    {
      key: 'network',
      fields: [
        { key: 'network_module', default: 'lycoris.kohya' },
        { key: 'lycoris_preset', default: 'full', lycorisGroup: 'basic', lycorisOrder: 1 },
        { key: 'lycoris_custom_preset', default: '', lycorisGroup: 'basic', lycorisOrder: 2, showIf: { key: 'lycoris_preset', eq: 'custom' } },
      ],
    },
    {
      key: 'optimizer',
      fields: [
        { key: 'optimizer_type', default: 'Prodigy' },
        { key: 'lr_scheduler', default: 'cosine', autoValue: [{ watch: 'optimizer_type', when: 'Prodigy', set: 'constant' }] },
        { key: 'lr_scheduler_power', default: '1.0', showIf: { key: 'lr_scheduler', eq: 'polynomial' } },
      ],
    },
  ];
  const { window } = loadFrontend(TRAINING_CORE_SCRIPTS, {
    window: { TRAIN_SECTIONS: sections, getVisibleSections: () => sections },
    document: { getElementById: () => null },
  });
  const app = Object.assign({}, window.trainingCoreMixin, {
    form: {
      model_train_type: 'anima-lora',
      network_module: 'lycoris.kohya',
      lycoris_preset: 'full',
      optimizer_type: 'Prodigy',
      lr_scheduler: 'cosine',
    },
    formDefaults: { lr_scheduler: 'cosine' },
    _fieldSources: {},
    _trainTypePanel: { isConnected: true, querySelectorAll: () => [] },
    _setConditionalState() {},
    _queueConditionalMotion() {},
    _syncLrTimescaleDefault() {},
    _enforceDataLoaderUiConstraints() {},
    _enforceImageAugmentationUiConstraints() {},
    _enforceMossTextEncoderFreeze() {},
    _enforceSharedTrainingUiConstraints() {},
    _enforceAutomagicFusedUiConstraints() {},
    _refreshTrainingOptionErrors() {},
    updateToml() { tomlCalls++; },
  });
  app._autoValueRules = app._collectAutoValueRules(sections);
  app._applyInitialAutoValues();
  assert.equal(app.form.lr_scheduler, 'constant');
  assert.equal(tomlCalls, 1, '_applyInitialAutoValues updates TOML even when 0 conditional rows animate');

  // Changing an unmounted LyCORIS parent key still refreshes TOML.
  app.form.lycoris_preset = 'custom';
  app.showConditionalFields('lycoris_preset');
  assert.equal(tomlCalls, 2, 'unmounted LyCORIS showIf parent still updates TOML');

  // Verify in-place array element mutation on gpu_ids triggers step estimate effect in real Alpine.
  const microtasks = [];
  const timers = new Map();
  let nextTimerId = 1;
  const alpineCtx = loadFrontend(['vendor/alpine.min', ...TRAINING_CORE_SCRIPTS, 'training/shape-preview'], {
    window: {
      Element: class {},
      TRAIN_SECTIONS: sections,
      getVisibleSections: () => sections,
      t: (_k, fb) => fb || _k,
      addEventListener() {},
      removeEventListener() {},
    },
    document: { createElement: () => ({}), getElementById: () => null, querySelectorAll: () => [] },
    MutationObserver: class {},
    queueMicrotask() {},
    setTimeout: cb => { const id = nextTimerId++; timers.set(id, cb); return id; },
    clearTimeout: id => { timers.delete(id); },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
  });
  alpineCtx.queueMicrotask = cb => microtasks.push(cb);
  let stepCalls = 0;
  let saveCalls = 0;
  const rApp = alpineCtx.window.Alpine.reactive(Object.assign({}, alpineCtx.window.trainingCoreMixin, alpineCtx.window.trainingShapePreviewMixin, {
    currentRoute: 'train-basic',
    locale: 'en-US',
    _resumeTrainForm: () => false,
    _initializeTrainingFormState() {
      this.form = { model_train_type: 'anima-lora', train_data_dir: './data', train_batch_size: 1, gpu_ids: ['0'] };
      this._activeTrainType = 'anima-lora';
      return { trainType: 'anima-lora', defaults: { ...this.form } };
    },
    _persistProfileDrafts() { saveCalls++; }, _persistProfileFieldSources() {}, _captureProfileDraft() {}, _persistActiveTrainingForm() {},
    buildSectionNav() {}, renderTrainingForm() {},
    setupAutoValueWatchers() {}, setupShowIfWatchers() {}, setupReadonlyWatchers() {}, setupKreaDitFormatWatcher() {},
    scheduleShapeEstimate() {},
    scheduleStepEstimate() { stepCalls++; },
    scheduleOutputPathInfo() {},
    refreshTrainingRealtimeState() {}, xfRefresh: async () => {},
    _invalidateTrainingPickers() {}, _cancelTrainingPreflight() {}, stopSectionScroll() {}, _destroyTrainTypePanel() {},
  }));
  rApp.buildTrainForm();
  while (microtasks.length) microtasks.shift()();
  timers.clear();
  stepCalls = 0;
  saveCalls = 0;
  rApp.form.gpu_ids[0] = '1';
  while (microtasks.length) microtasks.shift()();
  assert.equal(stepCalls, 1, 'in-place gpu_ids element replacement triggers scheduleStepEstimate');
  assert.equal(timers.size, 1, 'in-place gpu_ids element replacement also schedules form auto-save');
  for (const cb of Array.from(timers.values())) cb();
  assert.equal(saveCalls, 1, 'scheduled form auto-save persists after in-place gpu_ids mutation');
  rApp._disposeTrainForm();
});

test('real Alpine reactive proxy does not infinite-loop between _effectTrainingState and unstubbed scheduleShapeEstimate or break _allShowIfKeys cache', () => {
  const microtasks = [];
  let sectionReads = 0;
  const sections = [
    { key: 'model', fields: [{ key: 'model_train_type' }, { key: 'pretrained_model_name_or_path' }, { key: 'mixed_precision' }] },
    { key: 'network', fields: [{ key: 'network_module' }, { key: 'network_dim', showIf: { key: 'network_module', eq: 'networks.lora_anima' } }] },
    { key: 'save', fields: [{ key: 'output_dir' }] },
  ];
  const ctx = loadFrontend(['vendor/alpine.min', ...TRAINING_CORE_SCRIPTS, 'training/shape-preview'], {
    window: {
      Element: class {},
      TRAIN_SECTIONS: sections,
      getVisibleSections: () => { sectionReads++; return sections; },
      t: (_k, fb) => fb || _k,
      addEventListener() {},
      removeEventListener() {},
    },
    document: { createElement: () => ({}), getElementById: () => null, querySelectorAll: () => [] },
    MutationObserver: class {},
    queueMicrotask() {},
    setTimeout: () => 1,
    clearTimeout() {},
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
  });
  ctx.queueMicrotask = cb => microtasks.push(cb);

  let scheduleCount = 0;
  const origScheduleShape = ctx.window.trainingShapePreviewMixin.scheduleShapeEstimate;
  const app = ctx.window.Alpine.reactive(Object.assign({}, ctx.window.trainingCoreMixin, ctx.window.trainingShapePreviewMixin, {
    currentRoute: 'train-basic',
    locale: 'en-US',
    _resumeTrainForm: () => false,
    _initializeTrainingFormState() {
      this.form = {
        model_train_type: 'anima-lora',
        pretrained_model_name_or_path: './m.safetensors',
        mixed_precision: 'bf16',
        network_module: 'networks.lora_anima',
        network_dim: 16,
        output_dir: './output',
        gpu_ids: ['0'],
      };
      this._activeTrainType = 'anima-lora';
      return { trainType: 'anima-lora', defaults: { ...this.form } };
    },
    _persistProfileDrafts() {}, _persistProfileFieldSources() {}, _captureProfileDraft() {}, _persistActiveTrainingForm() {},
    buildSectionNav() {}, renderTrainingForm() {},
    setupAutoValueWatchers() {}, setupShowIfWatchers() {}, setupReadonlyWatchers() {}, setupKreaDitFormatWatcher() {},
    scheduleStepEstimate() {}, scheduleOutputPathInfo() {},
    refreshTrainingRealtimeState() {}, xfRefresh: async () => {},
    _invalidateTrainingPickers() {}, _cancelTrainingPreflight() {}, stopSectionScroll() {}, _destroyTrainTypePanel() {},
    _fieldShowIfMet: () => true,
    scheduleShapeEstimate(force = false) {
      scheduleCount++;
      return origScheduleShape.call(this, force);
    },
  }));

  // Unstubbed buildTrainForm() calls scheduleShapeEstimate() right after registering effects.
  // If spec cache lived on reactive `this`, Proxy !== Raw would trigger an infinite microtask loop.
  app.buildTrainForm();
  let drained = 0;
  while (microtasks.length) {
    assert.ok(++drained < 20, 'microtask loop detected after buildTrainForm');
    microtasks.shift()();
  }
  assert.equal(scheduleCount, 1, 'initial scheduleShapeEstimate runs once with zero reactive feedback loop');

  // Verify _allShowIfKeys and _shapeEstimateSpec actually hit cache on Alpine.reactive(app).
  const readsBefore = sectionReads;
  assert.deepEqual(Array.from(app._allShowIfKeys()), ['network_module']);
  assert.deepEqual(Array.from(app._allShowIfKeys()), ['network_module']);
  assert.equal(sectionReads, readsBefore + 1, '_allShowIfKeys hits cache under Alpine.reactive');

  const readsBeforeSpec = sectionReads;
  app._shapeEstimateSpec('anima-lora');
  app._shapeEstimateSpec('anima-lora');
  assert.equal(sectionReads, readsBeforeSpec, '_shapeEstimateSpec stays cached under Alpine.reactive');

  app._disposeTrainForm();
});
