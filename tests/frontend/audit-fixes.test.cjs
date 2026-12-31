const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins, createMemoryStorage, trainingFieldSections, deferred, readRepo } = require('./helpers.cjs');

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

test('regularization numeric fields defer min clamping until commit', () => {
  const { window } = loadFrontend(['regularization/index'], {
    window: {},
    localStorage: createMemoryStorage(),
  });
  const app = composeMixins(window.regularizationMixin, {
    regRunning: false,
    regBusy: false,
    regDefaults: { width: 1024 },
    regSettings: { width: 1024 },
    _regFields: { width: { key: 'width', type: 'number', min: 256, max: 2048, step: 64 } },
    _regUndo: {},
    regChanged() {},
    regNormalizeModelSettings() {},
    _regLoaded: false,
  });

  app.regSetField('width', '5', { commit: false });
  assert.equal(app.regSettings.width, 5);
  app.regSetField('width', '51', { commit: false });
  assert.equal(app.regSettings.width, 51);
  app.regSetField('width', '512', { commit: false });
  assert.equal(app.regSettings.width, 512);
  app.regSetField('width', '5', { commit: true });
  assert.equal(app.regSettings.width, 256);
});

test('weak-network preview thumbnails cap retries with exponential backoff', async () => {
  const observed = new Set();
  const delays = [];
  let fetched = 0;
  let nextRetry = null;
  const { window } = loadFrontend(['monitor/previews'], {
    window: {},
    URL: { createObjectURL: () => 'blob:ok', revokeObjectURL() {} },
    AbortController,
    IntersectionObserver: class {
      constructor(cb) { this.cb = cb; }
      observe(el) { if (observed.has(el)) return; observed.add(el); queueMicrotask(() => this.cb([{ target: el, isIntersecting: true }])); }
      unobserve(el) { observed.delete(el); }
      disconnect() { observed.clear(); }
    },
    fetch: async () => { fetched++; throw new Error('404'); },
    setTimeout: (cb, ms) => { delays.push(ms); nextRetry = cb; return delays.length; },
    clearTimeout() {},
  });
  const app = composeMixins(window.monitorPreviewsMixin, {
    weakNetworkMode: true,
    _previewMediaQueue: [],
    _previewMediaObjectUrls: [],
    _previewMediaGeneration: 0,
    _previewMediaLoading: false,
    _previewMediaPaused: false,
    currentRoute: 'monitor-dashboard',
    monitorTab: 'samples',
  });
  const image = { isConnected: true, dataset: { previewUrl: '/missing.png?v=1' }, closest: () => ({ classList: { add() {}, remove() {} } }) };
  const root = { querySelectorAll: () => [image] };
  app.schedulePreviewMediaLoads(root);
  for (let i = 0; i < 6; i++) {
    await new Promise(resolve => setImmediate(resolve));
    if (!nextRetry) break;
    const fn = nextRetry;
    nextRetry = null;
    app._previewMediaRetryNeeded = false;
    fn();
    app.schedulePreviewMediaLoads(root);
  }
  assert.equal(fetched, 4);
  assert.deepEqual(delays, [1000, 2000, 4000]);
});

test('AnimaImages.display clears request cache when element disconnects before completion', async () => {
  let resolveDecode;
  let createCalls = 0;
  const { window } = loadFrontend(['shared/image-loading'], {
    window: {},
    document: { addEventListener() {} },
    Image: class {
      constructor() { createCalls++; }
      set src(v) { this._src = v; }
      get src() { return this._src; }
      decode() { return new Promise(resolve => { resolveDecode = resolve; }); }
    },
    CustomEvent: class { constructor(type, opts) { this.type = type; this.detail = opts?.detail; } },
  });
  const el = {
    isConnected: true,
    decoding: '',
    removeAttribute() { delete this.src; },
    dispatchEvent() {},
  };
  const first = window.AnimaImages.display(el, '/a.png');
  el.isConnected = false;
  resolveDecode();
  assert.equal(await first, false);

  el.isConnected = true;
  const second = window.AnimaImages.display(el, '/a.png');
  resolveDecode();
  assert.equal(await second, true);
  assert.equal(createCalls, 2);
});

test('animaSelect cleans up on cancelled exit animation and selects last option on ArrowUp with no active index', () => {
  let activeAnim = null;
  let capturedMenu = null;
  let factory = null;
  const listeners = {};
  loadFrontend(['shared/anima-select'], {
    window: {
      matchMedia: () => ({ matches: false }),
      getComputedStyle: () => ({ opacity: '1', transform: 'none', getPropertyValue: () => '' }),
      AnimaUI: { unregisterPopup() {}, settleDialog() {}, registerPopup() {} },
    },
    Alpine: { data: (name, fn) => { if (name === 'animaSelect') factory = fn; } },
    document: { activeElement: null, addEventListener: (ev, cb) => { listeners[ev] = cb; } },
    getComputedStyle: () => ({ opacity: '1', transform: 'none', getPropertyValue: () => '' }),
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
  });
  listeners['alpine:init']();
  const sel = factory({ options: [{ v: 'a', l: 'A' }, { v: 'b', l: 'B' }, { v: 'c', l: 'C' }] }, '');
  capturedMenu = {
    inert: false,
    animate() {
      activeAnim = { onfinish: null, oncancel: null, cancel() { this.oncancel?.(); } };
      return activeAnim;
    },
  };
  sel._rootElement = {
    querySelector: s => (s.includes('menu') ? capturedMenu : { setAttribute() {}, focus() {} }),
  };
  sel.open = true;
  sel.close();
  assert.equal(sel.open, true);
  activeAnim.oncancel();
  assert.equal(sel.open, false);
  assert.equal(sel._closeAnimation, null);

  sel.open = true;
  sel.activeIndex = -1;
  sel.positioned = false;
  sel.onKeydown({
    key: 'ArrowUp',
    isComposing: false,
    target: { disabled: false, closest: s => s.includes('trigger') },
    preventDefault() {},
    stopPropagation() {},
  });
  assert.equal(sel.activeIndex, 2);
});

test('grouped select fields like optimizer_type validate against field.groups', () => {
  const sections = [{
    key: 'optimizer',
    fields: [{
      key: 'optimizer_type',
      type: 'select',
      groups: [{ label: 'Basic', options: [{ v: 'AdamW', l: 'AdamW' }, { v: 'Lion', l: 'Lion' }] }],
    }],
  }];
  const { window } = loadFrontend(['training/profiles'], {
    window: {
      TRAIN_GROUP_MAP: { 'anima-lora': 'anima' },
      getVisibleSections: () => sections,
    },
  });
  const app = composeMixins(window.trainingProfiles, {});
  assert.deepEqual(Array.from(app._profileSelectValues(sections[0].fields[0], 'anima-lora')), ['AdamW', 'Lion']);
  const target = { optimizer_type: 'BogusOptimizer' };
  app._normalizeProfileSelectValues('anima-lora', { optimizer_type: 'AdamW' }, target);
  assert.equal(target.optimizer_type, 'AdamW');
});

test('_isOutputRunActive normalizes Windows backslashes and trailing slashes', () => {
  const { window } = loadFrontend(['monitor/outputs']);
  const app = composeMixins(window.monitorOutputsMixin, {
    selectedRunDir: 'output/run_1/',
    runDetailData: { state: 'FINISHED' },
    trainingActive: true,
    monitorData: { run_dir: 'output\\run_1' },
  });
  assert.equal(app._isOutputRunActive(), true);
});

test('resource-bar safely formats partial sys payloads without throwing', () => {
  const { window } = loadFrontend(['monitor/resource-bar']);
  const app = composeMixins(window.resourceBar, {
    esc: s => String(s ?? ''),
    _resMeterHtml: (_k, _l, _p, _id, text) => text || '',
  });
  const html = app._sysChip({ cpu_name: 'CPU', cpu_pct: 12, ram_pct: 50 }, k => k);
  assert.match(html, /—/);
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

test('triggerSafeDownload keeps concurrent iframes alive instead of removing the previous one', () => {
  const appended = [];
  let removedCount = 0;
  const { window } = loadFrontend(['shared/net'], {
    window: { location: { protocol: 'http:', host: '127.0.0.1:12333', hostname: '127.0.0.1', pathname: '/' } },
    document: {
      baseURI: 'http://127.0.0.1:12333/',
      createElement: () => ({
        contentDocument: { URL: 'about:blank' },
        remove() { removedCount++; },
      }),
      body: { appendChild: el => appended.push(el) },
    },
    URL,
    setTimeout: () => 1,
    clearTimeout() {},
  });
  const f1 = window.triggerSafeDownload('/api/a', { frameId: 'dl' });
  const f2 = window.triggerSafeDownload('/api/b', { frameId: 'dl' });
  assert.equal(appended.length, 2);
  assert.notEqual(f1.id, f2.id);
  assert.equal(removedCount, 0);
  // about:blank initial load must NOT remove the iframe before the real response arrives
  f1.onload();
  assert.equal(removedCount, 0);
  f1.contentDocument.URL = 'http://127.0.0.1:12333/api/a';
  f1.onload();
  assert.equal(removedCount, 1);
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

test('caption-workspace bounds polling, provides UUID fallback, and supports O(1) item image lookup', async () => {
  let stateCalls = 0;
  let cancelCalls = 0;
  const { window } = loadFrontend(['tagger/caption-workspace'], {
    window: { location: { protocol: 'http:', host: '192.168.1.10:12333', hostname: '192.168.1.10', pathname: '/' } },
    document: { baseURI: 'http://192.168.1.10:12333/' },
    URL,
    URLSearchParams,
    crypto: {},
    setTimeout: cb => { cb(); return 1; },
    fetch: async url => {
      if (String(url).includes('preview-state')) {
        stateCalls++;
        return { ok: false, status: 502, json: async () => { throw new Error('HTML error page'); } };
      }
      cancelCalls++;
      return { ok: false, status: 503, json: async () => { throw new Error('HTML error page'); } };
    },
  });
  const app = composeMixins(window.captionWorkspaceMixin, {
    captionPreviewRequestId: 'req-1',
    captionPreviewStatus: 'preparing',
    captionPreviewError: '',
    get captionPreviewBusy() { return this.captionPreviewStatus !== 'idle'; },
    get captionPreviewCancelling() { return this.captionPreviewStatus === 'cancelling'; },
    t: k => k,
    captionBatchState: () => ({ source: { source_token: 'tok' } }),
    captionOverviewItems: [{ index: 7, path: '/img.png', image_version: 'v2' }],
    captionOverviewDetail: null,
  });

  // Fallback ID works without crypto.randomUUID
  assert.match(app._captionPreviewId(), /^caption-[a-z0-9]+-[a-z0-9]+$/);

  // waitCaptionPreviewSettled exits after 8 consecutive errors and resets state
  await app.waitCaptionPreviewSettled();
  assert.equal(stateCalls, 8);
  assert.equal(app.captionPreviewStatus, 'idle');
  assert.equal(app.captionPreviewError, 'common.requestFailed');

  // cancelCaptionPreview exits after 8 consecutive errors instead of spinning forever
  app.captionPreviewStatus = 'preparing';
  await app.cancelCaptionPreview();
  assert.equal(cancelCalls, 8);

  // captionOverviewImage accepts item object directly AND numeric index
  const byItem = app.captionOverviewImage({ index: 9, path: '/direct.png', image_version: 'v9' });
  assert.match(byItem, /index=9/);
  assert.match(byItem, /identity=%2Fdirect\.png/);
  assert.match(byItem, /version=v9/);
  const byIndex = app.captionOverviewImage(7);
  assert.match(byIndex, /identity=%2Fimg\.png/);

  // Long-running preview stays active past 120s when API timeout is 600s, exiting after 630s
  let fakeNow = 0;
  let longPolls = 0;
  const { window: longWin } = loadFrontend(['tagger/caption-workspace'], {
    window: { location: { protocol: 'http:', host: '127.0.0.1:12333', hostname: '127.0.0.1', pathname: '/' } },
    document: { baseURI: 'http://127.0.0.1:12333/' },
    Date: { now: () => fakeNow },
    setTimeout: (cb, ms) => { fakeNow += ms; cb(); return 1; },
    fetch: async () => {
      longPolls++;
      return { ok: true, status: 200, json: async () => ({ status: 'success', data: { active: true, request_id: 'req-1' } }) };
    },
  });
  const longApp = composeMixins(longWin.captionWorkspaceMixin, {
    captionPreviewRequestId: 'req-1',
    captionPreviewStatus: 'preparing',
    captionPreviewError: '',
    taggerApiSettings: { timeout: 600 },
    get captionPreviewBusy() { return this.captionPreviewStatus !== 'idle'; },
    get captionPreviewCancelling() { return this.captionPreviewStatus === 'cancelling'; },
    t: k => k,
  });
  await longApp.waitCaptionPreviewSettled();
  assert.ok(longPolls > 150 && fakeNow >= 630000);
  assert.equal(longApp.captionPreviewStatus, 'idle');
  assert.equal(longApp.captionPreviewError, 'common.requestFailed');
});

test('tagger releases blob previews on source switch/reset and never writes "null" storage key', () => {
  const revoked = [];
  const storage = createMemoryStorage();
  let releaseCalls = 0;
  const { window } = loadFrontend(['tagger/sources', 'tagger/tasks'], {
    window: {},
    URL: { revokeObjectURL: url => revoked.push(url), createObjectURL: () => 'blob:new' },
    localStorage: storage,
  });
  const app = composeMixins(window.taggerSourcesMixin, window.taggerTasksMixin, {
    taggerRunning: false,
    taggerSourceMode: 'api-single',
    taggerSource: null,
    taggerSourcePath: '',
    taggerItems: [],
    taggerSelectedIndex: 0,
    taggerResultText: '',
    taggerResultCategories: {},
    taggerCategoryState: {},
    _taggerLoadedResultKey: '',
    _taggerTasks: {},
    _taggerModeStates: { single: { previewObjectUrl: 'blob:mode-old', source: {}, items: [] } },
    taggerViewport: { reset() {} },
    _releaseTaggerPreview() { releaseCalls++; },
    _clearTaggerTask() {},
    _clearStoredTaggerResult() {},
    _setTaggerRealtimeTask() {},
    _pruneTaggerTasks() {},
    _taggerTaskStorageKey: mode => (mode === 'api-single' ? null : 'anima-tagger-task-id'),
    saveTaggerSettings() {},
    taggerHasActiveTask: () => false,
  });

  app.setTaggerSource({ path: '/a.png', items: [] }, { preservePreview: true });
  assert.equal(releaseCalls, 0);
  app.setTaggerSource({ path: '/b.png', items: [] });
  assert.equal(releaseCalls, 1);

  app.attachTaggerTask('task-1', 'api-single');
  assert.equal(storage.getItem('null'), null);

  app.resetRealtimeTaggerState();
  assert.equal(releaseCalls, 2);
  assert.deepEqual(revoked, ['blob:mode-old']);
  assert.equal(app._taggerModeStates.single.previewObjectUrl, '');
});

test('monitor logs delegate gutter clicks and pause auto-scroll on wheel-up only when scrollable', () => {
  const { window } = loadFrontend(['monitor/logs']);
  const pinned = [];
  let paused = 0;
  let wheelHandler = null;
  const container = {
    scrollHeight: 100,
    clientHeight: 200,
    scrollTop: 0,
    onclick: null,
    onscroll: null,
    addEventListener(type, fn) { if (type === 'wheel') wheelHandler = fn; },
  };
  const contentEl = { querySelector: sel => (sel === '#monitorDashboardLogs' ? container : null) };
  const app = composeMixins(window.monitorLogCoreMixin, window.monitorLogRenderMixin, {
    _setPinnedLine: n => pinned.push(n),
    _clearLogJumpFlash() {},
    _logJumpFlashLine: null,
    isLogLiveMode: () => true,
    logAutoScroll: true,
    logFullOffset: 0,
    _pauseLogFollow() { paused++; },
    _logEdgeLoading: false,
    logFullLoading: false,
  });
  app._bindLogScroll(contentEl);

  // Delegated gutter click pins line number
  const lineEl = { dataset: { lineNo: '42' } };
  const gutterEl = { closest: sel => (sel === '.log-line' ? lineEl : null) };
  let stopped = false;
  container.onclick({
    target: { closest: sel => (sel === '.log-gutter' ? gutterEl : null) },
    stopPropagation() { stopped = true; },
  });
  assert.deepEqual(pinned, [42]);
  assert.equal(stopped, true);

  // Short unscrollable container does NOT pause follow on wheel-up
  wheelHandler({ deltaY: -100 });
  assert.equal(paused, 0);

  // Scrollable container DOES pause follow immediately on wheel-up
  container.scrollHeight = 800;
  wheelHandler({ deltaY: -100 });
  assert.equal(paused, 1);
});

test('overview ResizeObservers register on panel and disconnect cleanly alongside _ddBindCtrl', () => {
  let disconnected = 0;
  let aborted = 0;
  const observers = [];
  class FakeRO {
    constructor(cb) { this.cb = cb; observers.push(this); }
    observe() {}
    disconnect() { disconnected++; }
  }
  const panel = { _overviewROs: [], querySelector: () => null };
  const stage = { addEventListener() {}, querySelector: () => null, closest: () => null };
  const card = {
    _diagnosticBound: false,
    addEventListener() {},
    querySelectorAll: () => [],
    closest: sel => (sel === '.m-tab-panel[data-tab="overview"]' ? panel : null),
    querySelector: sel => (sel === '[data-hero-chart-wrap]' ? { querySelector: () => null } : sel === '[data-hero-chart-stage]' ? stage : null),
  };
  const grid = { _vizBound: false, addEventListener() {}, querySelector: () => ({}) };
  const summaryRoot = { _overviewROs: [], querySelector: sel => (sel === '.m-live-metrics' ? grid : null) };
  const modal = { _ddModalROs: [], _ddBindCtrl: { abort() { aborted++; } } };
  const { window } = loadFrontend(['monitor/render'], {
    window: { composeAppMixins() {} },
    ResizeObserver: FakeRO,
    document: {
      querySelector: sel => (sel === '.m-tab-panel[data-tab="overview"]' ? panel : null),
      getElementById: id => (id === 'datasetDiagModalRight' ? modal : null),
    },
  });
  const app = composeMixins(
    window.monitorDiagnosticsMixin,
    window.monitorSummaryMixin,
    window.monitorRenderMixin,
    { _pauseDatasetDiagCharts() {}, _clearDatasetDiagImagesMarquee() {}, _releaseDatasetDiagImagesSlot() {} },
  );
  app._bindDiagnosticInteractions(card);
  app._bindSummaryVizInteractions(summaryRoot);
  assert.equal(panel._overviewROs.length, 1);
  assert.equal(summaryRoot._overviewROs.length, 1);
  app._disconnectOverviewROs();
  app._disconnectDatasetDiagUI();
  assert.equal(disconnected, 1);
  assert.equal(aborted, 1);
  assert.equal(modal._ddBindCtrl, null);
  app._disconnectOverviewROs(summaryRoot);
  assert.equal(disconnected, 2);
});

test('overlapping handleTaskCompletion title flashes preserve original document.title', () => {
  const intervals = [];
  const cleared = [];
  const doc = { title: 'Dashboard | lora-scripts-anima' };
  const { window } = loadFrontend(['monitor/core'], {
    window: {},
    document: doc,
    setInterval: cb => { const id = intervals.length + 1; intervals.push({ id, cb }); return id; },
    clearInterval: id => cleared.push(id),
  });
  const app = composeMixins(window.monitorCoreMixin, {
    selectedRunDir: 'output/run',
    t: k => (k === 'monitor.trainCompleted' ? 'DONE' : k),
    toast() {},
    desktopNotifications: false,
  });
  app.handleTaskCompletion('RUNNING', 'FINISHED');
  intervals[0].cb(); // doc.title is now 'DONE'
  assert.equal(doc.title, 'DONE');
  // Second completion while title reads 'DONE' must keep original title
  app.handleTaskCompletion('RUNNING', 'FINISHED');
  assert.ok(cleared.includes(1));
  app._clearTitleFlash();
  assert.equal(doc.title, 'Dashboard | lora-scripts-anima');
  // Natural completion clears _titleFlashOrig so a later route title is preserved
  app.handleTaskCompletion('RUNNING', 'FINISHED');
  for (let i = 0; i < 6; i++) intervals[2].cb();
  assert.equal(doc.title, 'Dashboard | lora-scripts-anima');
  doc.title = 'Settings | lora-scripts-anima';
  app.handleTaskCompletion('RUNNING', 'FINISHED');
  for (let i = 0; i < 6; i++) intervals[3].cb();
  assert.equal(doc.title, 'Settings | lora-scripts-anima');
});

test('previewConnector removes dialog-after-open listener from captured dialog after detach', () => {
  const listeners = new Map();
  let removed = 0;
  let factory = null;
  const dialog = {
    addEventListener(type, fn) { listeners.set(type, fn); },
    removeEventListener(type, fn) { if (listeners.get(type) === fn) { removed++; listeners.delete(type); } },
  };
  let attached = true;
  const root = {
    append() {},
    addEventListener() {},
    removeEventListener() {},
    closest: sel => (attached && sel === 'dialog' ? dialog : null),
  };
  const docListeners = {};
  loadFrontend(['shared/ui-interactions'], {
    window: { addEventListener() {}, matchMedia: () => ({ matches: false }) },
    document: {
      addEventListener: (ev, cb) => { docListeners[ev] = cb; },
      createElement: () => ({ className: '', setAttribute() {}, remove() {} }),
      getElementById: () => null,
      readyState: 'loading',
    },
    Alpine: { data: (name, fn) => { if (name === 'previewConnector') factory = fn; }, directive() {} },
    ResizeObserver: class { observe() {} disconnect() {} },
    MutationObserver: class { observe() {} disconnect() {} },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
  });
  docListeners['alpine:init']();
  const instance = factory();
  instance.$el = root;
  instance.init();
  assert.equal(listeners.has('dialog-after-open'), true);
  attached = false; // Simulate DOM detach before Alpine destroy()
  instance.destroy();
  assert.equal(removed, 1);
  assert.equal(listeners.size, 0);
});

test('realtime skips freshness check when hidden and clears disconnectedTimer on auth expiry', () => {
  const cleared = [];
  const doc = { hidden: true, baseURI: 'http://127.0.0.1:12333/' };
  const { window } = loadFrontend(['shared/realtime'], {
    window: { location: { protocol: 'http:', host: '127.0.0.1:12333', hostname: '127.0.0.1', pathname: '/' } },
    document: doc,
    URL,
    WebSocket: { OPEN: 1, CONNECTING: 0 },
    clearInterval: id => cleared.push(id),
    clearTimeout() {},
  });
  let stateChanged = 0;
  const app = composeMixins(window.realtimeMixin, {
    realtimeReady: true,
    _realtimeAuthBlocked: false,
    _realtimeLastMessageAt: 0,
    _disconnectedTimer: 77,
    _setRealtimeState() { stateChanged++; },
    _stopRealtimePing() {},
    setPreviewMediaPaused() {},
    toast() {},
    t: k => k,
  });
  app._checkRealtimeFreshness();
  assert.equal(stateChanged, 0);
  app._handleRealtimeAuthRequired();
  assert.ok(cleared.includes(77));
  assert.equal(app._disconnectedTimer, null);
});

test('lora-resize memoizes presets and Distribution SVG while syncing selection in place', () => {
  let simCalls = 0;
  let distCalls = 0;
  const { window } = loadFrontend(['lora-resize/settings', 'lora-resize/interactions', 'lora-resize/simulation'], {
    window: {
      loraResizeMath: {
        simulateModel() { simCalls++; return { sizeReductionPercent: 25, avgFroRetained: 0.98 }; },
      },
      loraResizeCharts: {
        renderDistributionChart() { distCalls++; return '<svg><g data-layer-name="a"></g><g data-layer-name="b"></g></svg>'; },
      },
    },
    localStorage: createMemoryStorage(),
  });
  const app = composeMixins(window.loraResizeSettingsMixin, window.loraResizeInteractionsMixin, window.loraResizeSimulationMixin, {
    loraResizeAnalysis: { analysis_id: 'aid-1', path: '/m.safetensors', layers: [{ name: 'a' }, { name: 'b' }] },
    loraResizeSettings: { dynamic_method: 'sv_fro', dynamic_param: 0.98, new_rank: 16, new_conv_rank: 0, save_precision: 'fp16', model: '/m.safetensors' },
    loraResizeSimulation: { estimatedSizeBytes: 1000, avgFroRetained: 0.98 },
    loraResizeTradeoffSweep: null,
    loraResizeDistView: 'rank',
    loraResizeDistSort: 'index',
    loraResizeSelectedLayerName: 'a',
    loraResizeTradeoffDragging: false,
    locale: 'zh-CN',
    localeRevision: 0,
    _loraResizeEffectiveNumericSettings: () => ({ new_rank: 16, new_conv_rank: 0 }),
    loraResizeT: k => k,
    loraResizeFormatPct: v => `${(v * 100).toFixed(1)}%`,
    loraResizeSortedDistLayers: () => [{ name: 'a' }, { name: 'b' }],
    _loraResizeMatchesCurrentModel: () => true,
    t: k => k,
    loraResizeGroupLabel: g => g,
  });

  app.loraResizePresetItems();
  app.loraResizePresetItems();
  assert.equal(simCalls, 3); // mild/balanced/compact computed once

  app.loraResizeDistributionHtml();
  app.loraResizeSelectedLayerName = 'b';
  app.loraResizeDistributionHtml();
  assert.equal(distCalls, 1);

  const nodes = [
    { dataset: { layerName: 'a' }, active: true, classList: { toggle(_, v) { this.owner.active = v; } } },
    { dataset: { layerName: 'b' }, active: false, classList: { toggle(_, v) { this.owner.active = v; } } },
  ];
  nodes[0].classList.owner = nodes[0];
  nodes[1].classList.owner = nodes[1];
  app.loraResizeSyncDistSelection({ querySelectorAll: () => nodes });
  assert.equal(nodes[0].active, false);
  assert.equal(nodes[1].active, true);

  // Re-analysis invalidates both caches
  app.loraResizeSetAnalysis({ analysis_id: 'aid-2', path: '/m.safetensors', layers: [{ name: 'a' }, { name: 'b' }] });
  app.loraResizePresetItems();
  app.loraResizeDistributionHtml();
  assert.equal(simCalls, 6);
  assert.equal(distCalls, 2);
});

test('regularization picker target provides localized label and invalidates on value change', () => {
  const { window } = loadFrontend(['regularization/index'], { window: {}, localStorage: createMemoryStorage() });
  const app = composeMixins(window.regularizationMixin, {
    currentRoute: 'regularization',
    regRunning: false,
    regSettings: { source_dir: '/old' },
    t: k => `tr:${k}`,
    regSetField(k, v) { this.regSettings[k] = v; },
  });
  const target = app.regPickerTarget('source_dir');
  assert.equal(target.label, 'tr:regularization.source_dir');
  assert.equal(target.getValue(), '/old');
  assert.equal(target.isCurrent(), true);
  app.regSettings.source_dir = '/changed';
  assert.equal(target.isCurrent(), false);
  target.setValue('/picked');
  assert.equal(app.regSettings.source_dir, '/picked');
});

test('mossAccelInstall guards duplicate clicks and disallowed installs', async () => {
  let fetches = 0;
  const { window } = loadFrontend(['environment/components'], {
    window: {},
    fetch: async () => { fetches++; return { ok: true, json: async () => ({ success: true, job_id: 'j1' }) }; },
  });
  const app = composeMixins(window.environmentComponentsMixin, {
    mossAccelBusy: true,
    mossAccelStatus: { can_install: true },
    _envForceOpen() {},
    startProgress() {},
    renderEnvironment() {},
  });
  await app.mossAccelInstall();
  assert.equal(fetches, 0);
  app.mossAccelBusy = false;
  app.mossAccelStatus = { can_install: false };
  await app.mossAccelInstall();
  assert.equal(fetches, 0);
});

test('non-Krea TOML preview skips non-finite numbers and escapes newlines', () => {
  let capturedLines = [];
  const { window } = loadFrontend(['training/toml'], {
    window: {
      getVisibleSections: () => [{
        key: 'general',
        fields: [
          { key: 'bad_num', type: 'number' },
          { key: 'inf_num', type: 'number' },
          { key: 'note', type: 'text' },
        ],
      }],
    },
  });
  const app = composeMixins(window.trainingTomlMixin, {
    form: { model_train_type: 'anima-lora', bad_num: NaN, inf_num: Infinity, str_inf: 'Infinity', note: 'line1\r\nline2' },
    _allSections: () => [{ key: 'general', fields: [{ key: 'bad_num', type: 'number' }, { key: 'inf_num', type: 'number' }, { key: 'str_inf', type: 'number' }, { key: 'note', type: 'text' }] }],
    _fieldShowIfMet: () => true,
    _coerceNum: v => (v === 'Infinity' ? Infinity : v),
    t: k => k,
    _renderTomlPreview(lines) { capturedLines = lines; },
  });
  app.updateToml();
  const joined = capturedLines.join('\n');
  assert.doesNotMatch(joined, /bad_num/);
  assert.doesNotMatch(joined, /inf_num/);
  assert.doesNotMatch(joined, /str_inf/);
  assert.match(joined, /note = "line1\\r\\nline2"/);
});

test('file picker filter matches subdirectory path and docs dialog clears HTML only after close', () => {
  const fp = loadFrontend(['training/file-picker']).window.trainingFilePicker;
  const fpApp = composeMixins(fp, {
    _pickerFilter: 'sdxl/',
    _pickerFiles: [
      { name: 'a.safetensors', path: 'models/sdxl/a.safetensors' },
      { name: 'b.safetensors', path: 'models/anima/b.safetensors' },
    ],
  });
  assert.deepEqual(Array.from(fpApp.filteredPickerFiles, f => f.name), ['a.safetensors']);

  const docs = loadFrontend(['docs/index']).window.docsMixin;
  const docsApp = composeMixins(docs, {
    parameterDocOpen: true,
    parameterDocHtml: '<p>Guide</p>',
    parameterDocError: '',
    _parameterDocRequestId: 0,
    _parameterDocAbortController: null,
    parameterDocLoading: false,
  });
  docsApp.closeParameterDoc();
  assert.equal(docsApp.parameterDocHtml, '<p>Guide</p>');
  docsApp.parameterDocOpen = true;
  docsApp.clearParameterDocContent();
  assert.equal(docsApp.parameterDocHtml, '<p>Guide</p>');
  docsApp.parameterDocOpen = false;
  docsApp.clearParameterDocContent();
  assert.equal(docsApp.parameterDocHtml, '');
});

test('i18n startup fetches only the active locale JSON without preloading unused locales', async () => {
  const fetched = [];
  const storage = createMemoryStorage();
  storage.setItem('anima-locale', 'zh-CN');
  const { window } = loadFrontend(['shared/i18n'], {
    window: { dispatchEvent() {} },
    document: { documentElement: { lang: 'zh-CN' } },
    navigator: { language: 'zh-CN' },
    localStorage: storage,
    CustomEvent: class { constructor(type, opts) { this.type = type; this.detail = opts?.detail; } },
    fetch: async url => {
      fetched.push(url);
      return { ok: true, json: async () => ({ common: { ok: 'OK' } }) };
    },
  });
  await window.I18N.ready;
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(fetched, ['/anima-ui/i18n/zh-CN.json']);
  await window.I18N.setLocale('en-US');
  assert.deepEqual(fetched, ['/anima-ui/i18n/zh-CN.json', '/anima-ui/i18n/en-US.json']);
});

test('training _cancelPendingPreviewTimers and tagEditorCleanup release timers and ResizeObserver', async () => {
  const clearedTimers = [];
  const cancelledIdle = [];
  const { window: trWin } = loadFrontend([
    'training/field-relations', 'training/network-panel', 'training/field-renderer',
    'training/preview-loras', 'training/timestep-preview', 'training/conditions',
    'training/sections', 'training/validation', 'training/profiles',
    'training/preflight', 'training/file-picker', 'training/shape-preview', 'training/core',
  ], {
    window: { cancelIdleCallback: id => cancelledIdle.push(id) },
    document: { getElementById: id => id === 'trainFormContent' ? { childElementCount: 1 } : null },
    clearTimeout: id => clearedTimers.push(id),
    AbortController,
  });
  let shapeRescheduled = 0;
  let aborted = 0;
  const trApp = composeMixins(trWin.trainingShapePreviewMixin, trWin.trainingCoreMixin, {
    _shapeEstimateTimer: 11,
    _shapeEstimateSignature: '{"dim":16}',
    _shapeEstimateBusy: false,
    shapeEstimateLoading: true,
    _tomlDebounceTimer: 22,
    _tomlPreviewIdleHandle: 33,
    _trainFormMountedRoute: 'train-basic',
    _trainFormLocale: 'en-US',
    locale: 'en-US',
    form: {},
    systemCapabilities: {},
    buildSectionNav() {},
    refreshTrainingRealtimeState() {},
    scheduleStepEstimate() {},
    scheduleShapeEstimate() { shapeRescheduled++; },
    scheduleOutputPathInfo() {},
    $nextTick() {},
    scheduleKreaDitFormatCheck() {},
  });
  trApp._cancelPendingPreviewTimers();
  assert.deepEqual(clearedTimers, [11, 22]);
  assert.deepEqual(cancelledIdle, [33]);
  assert.equal(trApp._shapeEstimateSignature, '');
  assert.equal(trApp.shapeEstimateLoading, false);
  trApp._shapeEstimateTimer = 44;
  trApp._shapeEstimateBusy = true;
  trApp.shapeEstimateLoading = true;
  trApp._shapeEstimateSignature = '{"dim":32}';
  trApp._shapeEstimateAbort = { abort() { aborted++; } };
  trApp._cancelPendingPreviewTimers();
  assert.equal(aborted, 1);
  assert.equal(trApp._shapeEstimateAbort, null);
  assert.equal(trApp._shapeEstimateSignature, '');
  assert.equal(trApp.shapeEstimateLoading, false);
  assert.equal(trApp._resumeTrainForm('train-basic'), true);
  assert.equal(shapeRescheduled, 1);

  // Full cancellation race: req1 in flight + second edit + suspendTrainForm must never send an empty-body follow-up.
  const fetchCalls = [];
  let resolveFirst;
  const { window: raceWin } = loadFrontend([
    'training/field-relations', 'training/network-panel', 'training/field-renderer',
    'training/preview-loras', 'training/timestep-preview', 'training/conditions',
    'training/sections', 'training/validation', 'training/profiles',
    'training/preflight', 'training/file-picker', 'training/shape-preview', 'training/core',
  ], {
    window: { animaUrl: p => p },
    document: { getElementById: () => null },
    AbortController,
    setTimeout: (cb, ms) => (ms === 15000 ? 999 : 123),
    clearTimeout() {},
    fetch: async (_url, opts) => {
      fetchCalls.push({ body: opts.body, signal: opts.signal });
      if (fetchCalls.length === 1) {
        await new Promise(resolve => { resolveFirst = resolve; });
        return { ok: true, json: async () => ({ status: 'success', data: { groups: [] } }) };
      }
      return { ok: true, json: async () => ({ status: 'success', data: { groups: [{ id: 'g1', name: 'blocks.*.self_attn.q_proj' }] } }) };
    },
  });
  const raceApp = composeMixins(raceWin.trainingShapePreviewMixin, raceWin.trainingCoreMixin, {
    form: { model_train_type: 'anima-lora', network_dim: 16 },
    _shapeEstimatePayload() { return { model_train_type: this.form.model_train_type, network_dim: this.form.network_dim }; },
    t: k => k,
  });
  raceApp.scheduleShapeEstimate(true);
  const req1 = raceApp.refreshShapeEstimate();
  assert.equal(fetchCalls.length, 1);
  assert.equal(raceApp._shapeEstimateBusy, true);
  // Second edit queues a newer revision while req1 is still in flight.
  raceApp.form.network_dim = 32;
  raceApp.scheduleShapeEstimate();
  assert.equal(raceApp._shapeEstimateRevision, 2);
  // Leaving the page cancels the pending timer and aborts req1.
  raceApp._cancelPendingPreviewTimers();
  assert.equal(fetchCalls[0].signal.aborted, true);
  assert.equal(raceApp.shapeEstimateLoading, false);
  assert.equal(raceApp._shapeEstimateSignature, '');
  // Settling req1 must NOT spawn an empty-body follow-up or set an error.
  resolveFirst();
  await req1;
  assert.equal(fetchCalls.length, 1);
  assert.equal(raceApp.shapeEstimateError, '');
  assert.equal(raceApp.shapeEstimateLoading, false);
  // Returning to the training page reschedules cleanly with the valid payload.
  raceApp.scheduleShapeEstimate();
  await raceApp.refreshShapeEstimate();
  assert.equal(fetchCalls.length, 2);
  assert.equal(fetchCalls[1].body, JSON.stringify({ model_train_type: 'anima-lora', network_dim: 32 }));
  assert.equal(raceApp.shapeEstimateError, '');
  assert.equal(raceApp.shapeEstimateLoading, false);

  let roDisconnected = 0;
  let layoutInited = 0;
  const teCleared = [];
  const { window: teWin } = loadFrontend(['tag-editor/session', 'tag-editor/index'], {
    window: {},
    clearTimeout: id => teCleared.push(id),
  });
  const teApp = composeMixins(teWin.tagEditorMixin, {
    _teLoadEpoch: 0,
    tagEditorSessionId: '',
    tagEditorDir: '',
    _teGridResizeObserver: { disconnect() { roDisconnected++; } },
    _tagEditorSnapshotRefreshFeedbackTimer: 99,
    tagEditorInitLayout() { layoutInited++; },
    _teClearInlineLookupTimer() {},
    tagEditorCancelQuickRemove() {},
    tagEditorClosePanelMenu() {},
    finishProgress() {},
    _teStopExternalRefresh() {},
    _teCancelPageFetch() {},
    _teCloseSession() {},
    tagEditorStopResize() {},
    tagEditorStopPreviewResize() {},
    tagEditorCloseLightbox() {},
    _teStopAutoSave() {},
    _teCloseSuggestions() {},
    _teDiscardPendingTextEdits() {},
    tagDictionaryCleanup() {},
  });
  teApp.tagEditorCleanup();
  assert.equal(roDisconnected, 1);
  assert.equal(teApp._teGridResizeObserver, null);
  assert.ok(teCleared.includes(99));
  await teApp.tagEditorLoad('');
  assert.equal(layoutInited, 1);
});

test('field-renderer, components-render and settings restore prevent template expression and attribute injection', () => {
  const storage = {
    getItem(key) {
      if (key === 'anima-lora-resize-settings') return JSON.stringify({ dynamic_method: "');alert(1);//", save_precision: 'bf16', device: 'cuda:9' });
      if (key === 'anima-reg-settings') return JSON.stringify({ model_type: "');alert(1);//", sampler: 'euler_a' });
      if (key === 'anima-reg-prompt-defaults-v1') return '1';
      return null;
    },
    setItem() {},
  };
  const { window: win } = loadFrontend([
    'shared/utils',
    'training/field-renderer',
    'lora-resize/settings',
    'regularization/index',
    'environment/components-render',
  ], {
    btoa,
    localStorage: storage,
    window: {
      TRAIN_GROUP_MAP: { 'anima-lora': 'anima' },
      DEFAULT_DIM_KEYS: new Set(['test_dim']),
      FILLED_INDICATOR_KEYS: new Set(['test_dim']),
      localStorage: storage,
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

  const lrz = composeMixins(win.loraResizeSettingsMixin, {
    loraResizeSettingsDefaults: { dynamic_method: 'sv_fro', save_precision: '', device: 'cpu', model: '', output_filename: '', output_dir: '', new_rank: 16 },
    loraResizeSettings: {},
  });
  lrz._loraResizeRestoreSettings({ gpu_available: true, devices: [{ id: 'cpu' }, { id: 'cuda:0' }] });
  assert.equal(lrz.loraResizeSettings.dynamic_method, 'sv_fro');
  assert.equal(lrz.loraResizeSettings.save_precision, 'bf16');
  assert.equal(lrz.loraResizeSettings.device, 'cpu');
  assert.equal(lrz.loraResizeSettings.new_rank, 16);

  const env = composeMixins(win.utilsMixin, win.environmentComponentsRenderMixin);
  const details = env._renderCoreRepositoryDetails(k => k, { repo: 'org/repo" onmouseover="alert(1)', local_commit: 'abc1234' }, 'org/repo');
  assert.doesNotMatch(details, /onmouseover="alert/);
  assert.match(details, /https:\/\/github\.com\/org\/repo%22%20onmouseover%3D%22alert\(1\)/);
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

test('regularization and lora-resize settings restore enforce types, enums and reject array JSON', () => {
  const storage = createMemoryStorage();
  const { window } = loadFrontend(['shared/utils', 'regularization/index', 'lora-resize/settings'], { window: {}, localStorage: storage });
  const initWith = raw => {
    storage.clear();
    storage.setItem('anima-reg-prompt-defaults-v1', '1');
    if (raw !== undefined) storage.setItem('anima-reg-settings', raw);
    const app = composeMixins(window.regularizationMixin, {
      regMetadata: {
        defaults: { model_type: 'anima', sampler: 'euler', caption_candidate: '', extra_positive: '', steps: 20 },
        fields: { model_type: { enum: ['anima', 'sdxl'] }, sampler: { enum: ['euler', 'euler_a'] } },
      },
      regSettings: {},
    });
    app.regInitSettings();
    return app.regSettings;
  };
  const valid = initWith('{"model_type":"sdxl","sampler":"euler_a","caption_candidate":"long","steps":28}');
  assert.deepEqual(
    { model_type: valid.model_type, sampler: valid.sampler, caption_candidate: valid.caption_candidate, steps: valid.steps },
    { model_type: 'sdxl', sampler: 'euler_a', caption_candidate: 'long', steps: 28 },
  );
  const badTypes = initWith('{"extra_positive":123,"steps":true,"unknown":"x"}');
  assert.equal(badTypes.extra_positive, 'masterpiece, best quality, score_7');
  assert.equal(badTypes.steps, 20);
  assert.equal('unknown' in badTypes, false);
  const emptyNumber = initWith('{"steps":""}');
  assert.equal(emptyNumber.steps, '');
  const badEnum = initWith('{"model_type":"invalid","sampler":"bad","caption_candidate":"nope"}');
  assert.equal(badEnum.model_type, 'anima');
  assert.equal(badEnum.sampler, 'euler');
  assert.equal(badEnum.caption_candidate, '');
  const arrayJson = initWith('["not","an","object"]');
  assert.equal(arrayJson.model_type, 'anima');
  assert.equal(arrayJson.sampler, 'euler');
  const corrupt = initWith('{broken json');
  assert.equal(corrupt.model_type, 'anima');
  assert.equal(corrupt.sampler, 'euler');

  storage.clear();
  storage.setItem('anima-lora-resize-settings', '["bad"]');
  const lrz = composeMixins(window.loraResizeSettingsMixin, {
    loraResizeSettingsDefaults: { dynamic_method: 'sv_fro', new_rank: 16, device: 'cpu', model: '', output_filename: '', output_dir: '' },
    loraResizeSettings: {},
  });
  lrz._loraResizeRestoreSettings({ gpu_available: true, devices: [{ id: 'cpu' }] });
  assert.equal(lrz.loraResizeSettings.new_rank, 16);
  storage.setItem('anima-lora-resize-settings', '{"new_rank":"oops"}');
  lrz._loraResizeRestoreSettings({ gpu_available: true, devices: [{ id: 'cpu' }] });
  assert.equal(lrz.loraResizeSettings.new_rank, 16);
});

test('tag-dictionary lib builds index, searches exact/prefix/alias/contains and formats counts', () => {
  const { window } = loadFrontend(['tag-dictionary/lib']);
  const dict = window.TagDictionary;
  const records = [
    ['long_hair', '长发', 0, 3600000, 'longhair|flowing_hair'],
    ['long_sleeves', '长袖', 0, 580000, ''],
    ['silver_hair', '银发', 0, 187000, 'white-ish_hair'],
    ['foo_artist', '某画师', 1, 12000, ''],
  ];
  const index = dict.createIndex(records);

  const exact = dict.search(index, 'long hair', 5);
  assert.equal(exact[0].canonical, 'long_hair');
  assert.equal(exact[0].match, 'canonical');
  assert.equal(exact[0].animaTag, 'long hair');

  const prefix = dict.search(index, 'long_', 5);
  assert.deepEqual(Array.from(prefix.map(r => r.canonical)), ['long_hair', 'long_sleeves']);

  const alias = dict.search(index, 'flowing hair', 5);
  assert.equal(alias[0].canonical, 'long_hair');
  assert.equal(alias[0].match, 'alias');

  const contains = dict.search(index, 'lver', 5);
  assert.equal(contains[0].canonical, 'silver_hair');
  assert.equal(contains[0].match, 'contains');

  const artist = dict.search(index, '@foo_artist', 5);
  assert.equal(artist[0].animaTag, '@foo artist');

  assert.equal(dict.formatCount(3600000), '3.6M');
  assert.equal(dict.formatCount(580000), '580K');
  assert.equal(dict.formatCount(12500), '12.5K');
  assert.equal(dict.formatCount(187), '187');
  assert.equal(dict.formatCount(0), '');
});

test('formatBytes modes, syncRealtimeTopic owner forwarding and previewSelectHtml bindings', () => {
  const { window } = loadFrontend(['shared/utils', 'shared/anima-select'], {
    window: { Alpine: { data() {} } },
    document: { addEventListener() {} },
  });
  assert.equal(window.formatBytes(-5, { mode: 'fixed1' }), '0 B');
  assert.equal(window.formatBytes(1536, { mode: 'fixed1' }), '1.5 KB');
  assert.equal(window.formatBytes(5, { mode: 'adaptive' }), '5.00 B');
  assert.equal(window.formatBytes(512.4, { mode: 'adaptive' }), '512 B');
  assert.equal(window.formatBytes(0, { mode: 'compact' }), '');
  assert.equal(window.formatBytes(100, { mode: 'compact' }), '1 KB');
  assert.equal(window.formatBytes(1048576, { mode: 'dict' }), '1.0 MB');
  assert.equal(window.formatBytes(0), '0 B');
  assert.equal(window.formatBytes(-1), '—');

  const events = [];
  const ctx = {
    realtimeSubscribe: (...args) => events.push(['sub', ...args]),
    realtimeUnsubscribe: (...args) => events.push(['unsub', ...args]),
  };
  window.syncRealtimeTopic(ctx, '_topic', 'task:1');
  window.syncRealtimeTopic(ctx, '_topic', 'task:2', null, 'ownerA');
  assert.deepEqual(events, [['sub', 'task:1'], ['unsub', 'task:1', 'ownerA'], ['sub', 'task:2', 'ownerA']]);

  const validZeroArg = window.previewSelectHtml([{ value: 'a', label: 'A' }], 'a', 'lbl', 'id', 'mode', '_sampleLossOptions()');
  assert.match(validZeroArg, /\$watch\('mode'/);
  assert.match(validZeroArg, /\$watch\('_sampleLossOptions\(\)'/);
  const injected = window.previewSelectHtml([{ value: 'a', label: 'A' }], 'a', 'lbl', 'id', "x');alert(1);//", 'bad(1)');
  assert.doesNotMatch(injected, /\$watch\(/);
  assert.doesNotMatch(injected, /alert\(1\)/);
});

test('logs collapse handles non-animated removal order and disconnected burst animation guard', async () => {
  const order = [];
  let paused = false;
  const box = {
    scrollHeight: 100,
    style: {},
    remove() { order.push('remove'); },
  };
  const container = {
    scrollTop: 20,
    clientHeight: 100,
    get scrollHeight() { order.push('read'); return order.includes('remove') ? 100 : 220; },
  };
  const { window } = loadFrontend(['monitor/logs'], {
    window: { matchMedia: () => ({ matches: true }) },
    document: { getElementById: id => (id === 'monitorDashboardLogs' ? container : null) },
  });
  const app = composeMixins(window.monitorLogRenderMixin, {
    logAutoScroll: true,
    isLogLiveMode: () => true,
    _setLogScrollTop: (el, v) => { el.scrollTop = v; },
    _pauseLogFollow: () => { paused = true; },
    _updateLogScrollFlags: () => {},
    tMonitor: k => k,
  });
  app._toggleBurstGroup({
    isConnected: true,
    classList: { toggle() {} },
    offsetTop: 10,
    offsetHeight: 140,
    querySelector: sel => sel === '.log-burst-lines' ? box : { offsetHeight: 20, classList: { toggle() {} }, setAttribute() {}, querySelector: () => null },
  }, { startLineNo: 1, entries: [] }, false);
  assert.equal(order[0], 'remove');
  assert.equal(paused, false);

  let finishedCalled = false;
  const detachedGroup = { isConnected: false, _burstAnim: null };
  app._runBurstHeightAnim(detachedGroup, { style: {}, animate: () => ({ finished: Promise.resolve() }) }, [], {}, () => {
    finishedCalled = true;
  });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(finishedCalled, false);
});

test('monitor _outputRowHtml safely escapes data-path and numeric ckpt_step', () => {
  const { window } = loadFrontend(['shared/utils', 'monitor/artifacts/render'], {
    window: { Alpine: { data() {} } },
    document: { addEventListener() {} },
  });
  const renderer = composeMixins(window.utilsMixin, window.monitorArtifactsRenderMixin, {
    outputFilesSelected: {},
    outputCanReveal: true,
    selectedRunDir: '/run',
    _fileIconSvg: () => '',
    _formatFileTime: () => '',
    t: k => k,
  });
  const rowHtml = renderer._outputRowHtml(
    { path: "a'b.safetensors", name: "a'b", size: 10, mtime: 1, category: 'state', resumable: true, ckpt_step: "1);alert(1)//" },
    false, k => k, '',
  );
  assert.match(rowHtml, /data-path="a&#39;b\.safetensors"/);
  assert.match(rowHtml, /\$el\.closest\('\.output-item'\)\.dataset\.path,null\)/);
  assert.doesNotMatch(rowHtml, /alert\(1\)/);
});

test('docsMixin supports section search ranking, hash sync, and modal history navigation', async () => {
  const pushed = [];
  const replaced = [];
  const navigated = [];
  const loc = { hash: '#docs?doc=timesteps&anchor=compatibility' };
  const { window } = loadFrontend(['docs/index'], {
    window: {
      location: loc,
      history: {
        state: {},
        pushState(state, _title, url) { pushed.push({ state, url }); loc.hash = url; },
        replaceState(state, _title, url) { replaced.push({ state, url }); loc.hash = url; },
      },
      animaUrl: p => p,
    },
    URLSearchParams,
    AbortController,
  });

  const app = composeMixins(window.docsMixin, {
    locale: 'zh-CN',
    currentRoute: 'docs',
    _historyIndex: 2,
    t: (key, fallback) => ({
      'docs.documents.optimizers.title': '优化器',
      'docs.documents.timesteps.title': '时间步',
      'docs.documents.lora-plus.title': 'LoRA+',
      'docs.documents.optimizers.summary': '优化器选择与默认值',
      'docs.documents.timesteps.summary': '时间步采样与权重',
    }[key] || fallback || key),
    navigate(route, params) { navigated.push({ route, params }); },
    $nextTick() {},
  });

  // 1. Parse and sync URL hash
  assert.deepEqual({ ...app._parseDocsHash() }, { doc: 'timesteps', anchor: 'compatibility' });
  app._syncDocsHash('optimizers', 'prodigy-options', 'push');
  assert.equal(loc.hash, '#docs?doc=optimizers&anchor=prodigy-options');
  assert.equal(pushed.length, 1);
  assert.equal(app._historyIndex, 3);

  // 2. Search ranks exact code token ahead of body text mentions
  app._docsSearchIndexLocale = 'zh-CN';
  app._docsSearchIndex = [
    { slug: 'timesteps', anchor: 'quick', level: 2, heading: '概览', codes: [], text: '正文顺带提到 d_coef 参数' },
    { slug: 'optimizers', anchor: 'prodigy-options', level: 3, heading: 'Prodigy 专用参数', codes: ['d_coef', 'safeguard_warmup'], text: '控制步长尺度增长幅度' },
  ];
  app.onDocsSearchInput('d_coef');
  assert.equal(app.docsSearchResults.length, 2);
  assert.equal(app.docsSearchResults[0].slug, 'optimizers');
  assert.equal(app.docsSearchResults[0].anchor, 'prodigy-options');

  // 3. Modal history stack & open in full page
  app.currentRoute = 'train-anima';
  app._docsContentCache['zh-CN:optimizers'] = { slug: 'optimizers', locale: 'zh-CN', html: '<h3 id="prodigy-options">Prodigy</h3><p>Body</p>' };
  app._docsContentCache['zh-CN:lora-plus'] = { slug: 'lora-plus', locale: 'zh-CN', html: '<h1 id="guide-title">LoRA+</h1><p>Body</p>' };
  app._parameterDocSection = html => html;
  await app.openParameterDoc('optimizers', 'prodigy-options');
  assert.equal(app.parameterDocHistory.length, 0);
  await app.openParameterDoc('lora-plus', 'guide-title', { pushHistory: true });
  assert.deepEqual(JSON.parse(JSON.stringify(app.parameterDocHistory)), [{ slug: 'optimizers', anchor: 'prodigy-options' }]);
  assert.equal(app.parameterDocSlug, 'lora-plus');
  app.backParameterDoc();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.parameterDocSlug, 'optimizers');
  assert.equal(app.parameterDocAnchor, 'prodigy-options');
  assert.equal(app.parameterDocHistory.length, 0);

  app.openParameterDocInFullPage();
  assert.equal(app.parameterDocOpen, false);
  assert.deepEqual(JSON.parse(JSON.stringify(navigated)), [{ route: 'docs', params: { doc: 'optimizers', anchor: 'prodigy-options' } }]);
});

test('docsMixin clears stale search index on locale change and retries after failure', async () => {
  let calls = 0;
  const { window } = loadFrontend(['docs/index'], {
    window: { animaUrl: p => p },
    fetch: async () => {
      calls += 1;
      if (calls === 1) throw new Error('offline');
      return {
        ok: true,
        json: async () => ({
          status: 'success',
          data: { locale: 'en-US', sections: [{ slug: 'optimizers', anchor: 'prodigy', level: 2, heading: 'Prodigy', codes: ['d_coef'], text: 'Auto step' }] },
        }),
      };
    },
    URLSearchParams,
    AbortController,
  });
  const app = composeMixins(window.docsMixin, {
    locale: 'en-US',
    t: (_k, fb) => fb || '',
  });
  app._docsSearchIndexLocale = 'zh-CN';
  app._docsSearchIndex = [{ slug: 'optimizers', anchor: 'old', level: 2, heading: '旧索引', codes: [], text: '旧语言' }];
  await app.ensureDocsSearchIndex();
  assert.equal(app._docsSearchIndexLocale, '');
  assert.equal(app._docsSearchIndex.length, 0);
  await app.ensureDocsSearchIndex();
  assert.equal(app._docsSearchIndexLocale, 'en-US');
  assert.equal(app._docsSearchIndex.length, 1);
});

test('updaterMixin opens modal immediately while preflighting, blocks stale apply on failure, and guards close/reopen races', async () => {
  const pending = [];
  const fetchUrls = [];
  const { window } = loadFrontend(['app/updater'], {
    window: { animaUrl: p => p },
    fetch: (url) => {
      fetchUrls.push(url);
      const d = deferred();
      pending.push(d);
      return d.promise;
    },
    URLSearchParams,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
  });
  const app = composeMixins(window.updaterMixin, {
    locale: 'zh-CN',
    updateCheckInterval: '6h',
    t: k => k,
    toast: () => {},
  });
  app.updaterStatus = { has_update: true, can_apply: true, is_git: true, current_version: 'v1', target_version: 'v2' };

  // 1) Opening modal immediately opens dialog and hides stale confirm via updaterPreflighting
  const p1 = app.openUpdaterModal();
  assert.equal(app.updaterModalOpen, true);
  assert.equal(app.updaterPreflighting, true);
  assert.equal(app.updaterPreflightError, '');
  // Background non-preflight status refresh is skipped while preflighting
  assert.equal(await app.refreshUpdaterStatus({ handleNotices: false, preflight: false }), 'stale');
  // Applying while preflighting is blocked
  await app.confirmApplyUpdate();
  assert.equal(fetchUrls.length, 1);
  assert.match(fetchUrls[0], /preflight=1/);

  // 2) Closing and immediately reopening invalidates the first preflight even if it later fails
  app.closeUpdaterModal();
  assert.equal(app.updaterModalOpen, false);
  assert.equal(app.updaterPreflighting, false);
  const p2 = app.openUpdaterModal();
  assert.equal(app.updaterModalOpen, true);
  assert.equal(app.updaterPreflighting, true);
  assert.equal(fetchUrls.length, 2);

  // First preflight rejects late: must NOT poison the second open session
  pending[0].reject(new Error('stale network failure'));
  await p1;
  assert.equal(app.updaterPreflighting, true);
  assert.equal(app.updaterPreflightError, '');

  // Second preflight returns dirty worktree
  pending[1].resolve({
    ok: true,
    json: async () => ({
      status: 'success',
      data: { has_update: true, can_apply: false, is_git: true, dirty_files: ['backend/gui.py'], apply_block_reason: 'dirty_worktree' },
    }),
  });
  await p2;
  assert.equal(app.updaterPreflighting, false);
  assert.equal(app.updaterPreflightError, '');
  assert.equal(app.updaterStatus.can_apply, false);

  // 3) Preflight failure sets updaterPreflightError and blocks confirmApplyUpdate even if prior status had can_apply=true
  app.updaterStatus = { has_update: true, can_apply: true, is_git: true };
  const p3 = app.openUpdaterModal();
  pending[2].resolve({ ok: false, status: 500, json: async () => ({}) });
  await p3;
  assert.equal(app.updaterModalOpen, true);
  assert.equal(app.updaterPreflighting, false);
  assert.equal(app.updaterPreflightError, 'updater.preflightFailed');
  await app.confirmApplyUpdate();
  assert.equal(fetchUrls.length, 3); // no /api/updater/apply fired

  // 4) Template gates confirm button on !updaterPreflighting && !updaterPreflightError and all 3 locales define keys
  const html = readRepo('frontend/index.html');
  assert.match(html, /x-show="updaterStatus\?\.can_apply && !updaterPreflighting && !updaterPreflightError"/);
  assert.match(html, /x-show="updaterPreflighting" x-text="t\('updater\.preflighting'\)"/);
  for (const locale of ['zh-CN', 'en-US', 'ja-JP']) {
    const dict = JSON.parse(readRepo(`frontend/i18n/${locale}.json`));
    assert.ok(dict.updater.preflighting, `${locale} missing updater.preflighting`);
    assert.ok(dict.updater.preflightFailed, `${locale} missing updater.preflightFailed`);
  }
});
