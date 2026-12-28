const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, deferred, response } = require('./helpers.cjs');

function router(dirty) {
  let factory, confirm, cleaned = false;
  const window = { location: { hash: '#tagEditor' }, history: { state: {}, pushState() {} } };
  const document = { addEventListener(_event, callback) { callback(); }, getElementById: () => null };
  loadFrontend('app/index', {
    window, document, Alpine: { data(_name, callback) { factory = callback; } },
    ROUTE_CONFIG: { settings: { title: 'Settings' } }, setTimeout, clearTimeout,
  });
  window.composeAppMixins = () => {};
  const app = factory();
  Object.assign(app, {
    currentRoute: 'tagEditor', _teHasUnsavedEdits: () => dirty,
    _teConfirmUnsaved(_message, callback) { confirm = callback; },
    cancelHistoryInteractions() {}, startProgress() {}, t: key => key,
    tagEditorCleanup() { cleaned = true; }, buildRouteContent() {}, $nextTick() {},
  });
  return { app, confirmed: () => confirm?.(), cleaned: () => cleaned };
}

test('leaving a clean tag editor commits in the same turn as the unsaved check', () => {
  const { app, cleaned } = router(false);
  app.navigate('settings');
  assert.equal(app.currentRoute, 'settings');
  assert.equal(cleaned(), true);
});

test('leaving a dirty tag editor still waits for confirmation', () => {
  const { app, confirmed, cleaned } = router(true);
  app.navigate('settings');
  assert.equal(app.currentRoute, 'tagEditor');
  assert.equal(cleaned(), false);
  confirmed();
  assert.equal(app.currentRoute, 'settings');
  assert.equal(cleaned(), true);
});

test('dashboard refresh restores the server instance before loading its details', async () => {
  const detail = deferred(), applied = [];
  let alpineInit, factory;
  const window = {
    location: { hash: '#monitor-dashboard', href: 'http://localhost/#monitor-dashboard' },
    history: { state: {}, replaceState() {} }, TRAIN_SECTIONS: [],
    addEventListener() {}, matchMedia: () => ({ addEventListener() {} }),
  };
  const document = {
    documentElement: {}, getElementById: () => null,
    addEventListener(event, callback) { if (event === 'alpine:init') alpineInit = callback; },
  };
  loadFrontend(['shared/realtime', 'monitor/core', 'app/index'], {
    window, document, Alpine: { data(_name, callback) { factory = callback; } },
    I18N: { getLocale: () => 'en-US' }, ROUTE_CONFIG: { 'monitor-dashboard': { title: 'Monitor' } },
    sessionStorage: { getItem: () => 'instance-1' }, localStorage: { getItem: () => null },
    URLSearchParams, AbortController, setTimeout, clearTimeout, setInterval: () => 1,
    fetch: url => url === '/api/realtime/monitor-detail' ? detail.promise : Promise.resolve(response({})),
  });
  alpineInit();
  window.composeAppMixins = (target, sources) => {
    for (const source of [sources.realtime, sources.monitorCore]) Object.defineProperties(target, Object.getOwnPropertyDescriptors(source));
  };
  const app = factory();
  Object.assign(app, {
    t: key => key, resolveTheme() {}, loadUISettings() {}, _initPanelResizer() {},
    _connectRealtimeNow() {}, _scheduleTrainingStatePoll() {}, stopHistoryRefresh() {},
    stopTaggerWorkspace() {}, stopRegularizationWorkspace() {}, stopMonitorRealtime() {},
    _startMonitorClock() {}, startProgress() {}, renderDashboard() {},
    applyRealtimeMonitorSnapshot: data => applied.push(data),
  });
  app.init();
  detail.resolve(response({ server_instance_id: 'instance-1', monitor: { detail: true } }));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.realtimeInstanceId, 'instance-1');
  assert.equal(applied.length, 1);
});

test('panel resizer caches geometry on mousedown, throttles mousemove via rAF, and pagehide saves training scroll', () => {
  let alpineInit, factory;
  const winListeners = new Map();
  const docListeners = new Map();
  const resizerListeners = new Map();
  const frames = new Map();
  const stored = new Map();
  const styleProps = new Map();
  let nextFrame = 0;
  let rectReads = 0;
  const resizer = {
    attrs: {},
    setAttribute(k, v) { this.attrs[k] = v; },
    addEventListener(type, fn) { resizerListeners.set(type, fn); },
  };
  const rightPanel = {
    getBoundingClientRect() { rectReads++; return { right: 1200, width: 380 }; },
  };
  const bodyClasses = new Set();
  const windowObj = {
    innerWidth: 1400,
    location: { hash: '#train-basic', href: 'http://localhost/#train-basic' },
    history: { state: {}, replaceState() {} },
    addEventListener(type, fn) { winListeners.set(type, fn); },
    removeEventListener(type, fn) { if (winListeners.get(type) === fn) winListeners.delete(type); },
    matchMedia: () => ({ addEventListener() {} }),
  };
  const document = {
    documentElement: {
      style: {
        setProperty(k, v) { styleProps.set(k, v); },
        removeProperty(k) { styleProps.delete(k); },
      },
    },
    body: { classList: { add: c => bodyClasses.add(c), remove: c => bodyClasses.delete(c) } },
    getElementById: id => (id === 'panelResizer' ? resizer : id === 'rightPanel' ? rightPanel : null),
    addEventListener(type, fn) {
      if (type === 'alpine:init') alpineInit = fn;
      else docListeners.set(type, fn);
    },
    removeEventListener(type, fn) {
      if (docListeners.get(type) === fn) docListeners.delete(type);
    },
  };
  loadFrontend('app/index', {
    window: windowObj,
    document,
    Alpine: { data(_name, callback) { factory = callback; } },
    I18N: { getLocale: () => 'en-US' },
    ROUTE_CONFIG: { 'train-basic': { title: 'Train' } },
    localStorage: {
      getItem: k => (stored.has(k) ? stored.get(k) : null),
      setItem: (k, v) => stored.set(k, String(v)),
      removeItem: k => stored.delete(k),
    },
    getComputedStyle: () => ({ getPropertyValue: k => styleProps.get(k) || '' }),
    requestAnimationFrame(cb) { const id = ++nextFrame; frames.set(id, cb); return id; },
    cancelAnimationFrame(id) { frames.delete(id); },
    fetch: async () => response({}),
    setTimeout,
    clearTimeout,
  });
  alpineInit();
  windowObj.composeAppMixins = () => {};
  const savedRoutes = [];
  const app = factory();
  Object.assign(app, {
    t: key => key,
    resolveTheme() {},
    loadUISettings() {},
    startRealtime() {},
    buildRouteContent() {},
    _saveTrainingScrollPosition(route) { savedRoutes.push(route); },
  });
  app.init();

  // pagehide saves training scroll position synchronously.
  assert.ok(winListeners.has('pagehide'), 'pagehide listener registered');
  winListeners.get('pagehide')();
  assert.deepEqual(savedRoutes, ['train-basic']);

  // mousedown caches rightPanel rect once; mousemove does not re-read rect and coalesces into 1 rAF.
  const beforeDragReads = rectReads;
  resizerListeners.get('mousedown')({ preventDefault() {} });
  assert.equal(rectReads, beforeDragReads + 1);
  docListeners.get('mousemove')({ clientX: 780 });
  docListeners.get('mousemove')({ clientX: 740 });
  assert.equal(rectReads, beforeDragReads + 1, 'mousemove does not re-read panel rect');
  assert.equal(frames.size, 1, 'multiple mousemoves coalesce into one rAF');
  // mouseup cancels pending rAF, commits final width (1200 - 740 = 460), and persists to localStorage.
  docListeners.get('mouseup')({ clientX: 740 });
  assert.equal(frames.size, 0);
  assert.equal(styleProps.get('--panel-w'), '460px');
  assert.equal(stored.get('anima-panel-w'), '460');
  assert.equal(bodyClasses.has('panel-resizing'), false);
  assert.equal(winListeners.has('blur'), false, 'blur listener cleaned up on mouseup');

  // Window blur mid-drag also cleans up listeners, pending rAF, and commits cached position.
  resizerListeners.get('mousedown')({ preventDefault() {} });
  assert.equal(winListeners.has('blur'), true);
  docListeners.get('mousemove')({ clientX: 700 });
  assert.equal(frames.size, 1);
  winListeners.get('blur')({});
  assert.equal(frames.size, 0);
  assert.equal(winListeners.has('blur'), false);
  assert.equal(docListeners.has('mousemove'), false);
  assert.equal(bodyClasses.has('panel-resizing'), false);
  assert.equal(styleProps.get('--panel-w'), '500px');
});

test('progress tokens isolate overlapping routes and immediate progress updates monotonically', () => {
  let factory;
  const timers = new Map();
  let nextId = 0;
  const setTimer = (fn, delay) => { const id = ++nextId; timers.set(id, { fn, delay }); return id; };
  const clearTimer = id => { timers.delete(id); };
  const win = { location: { hash: '#home', origin: 'http://localhost:28000' } };
  loadFrontend('app/index', {
    window: win,
    document: { addEventListener(_event, cb) { cb(); }, getElementById: () => null },
    Alpine: { data(_name, cb) { factory = cb; } },
    ROUTE_CONFIG: { home: { title: 'Home' } },
    setTimeout: setTimer, clearTimeout: clearTimer,
    setInterval: setTimer, clearInterval: clearTimer,
  });
  win.composeAppMixins = () => {};
  const app = factory();

  const oldToken = app.startProgress({ immediate: true });
  assert.equal(app.progressPercent, 8);
  app.setProgress(42, oldToken);
  assert.equal(app.progressPercent, 42);
  // Monotonic: lower targets never regress visible progress.
  app.setProgress(20, oldToken);
  assert.equal(app.progressPercent, 42);

  const newToken = app.startProgress({ immediate: true });
  assert.notEqual(newToken, oldToken);
  assert.equal(app.progressPercent, 8);
  // Stale finish from the previous route cannot complete the active bar.
  app.finishProgress(oldToken);
  assert.equal(app.progressPercent, 8);

  app.setProgress(75, newToken);
  app._progressVisibleAt = Date.now() - 200;
  app.finishProgress(newToken);
  // Flush completion timer -> 100%, then reset timer -> 0%.
  [...timers.values()].forEach(entry => entry.fn());
  assert.equal(app.progressPercent, 100);
  [...timers.values()].forEach(entry => entry.fn());
  assert.equal(app.progressPercent, 0);
});

test('training route mounts synchronously when TRAIN_SECTIONS is already cached', () => {
  let factory;
  const syncCalls = [], asyncCalls = [];
  const win = { TRAIN_SECTIONS: [{ key: 'training', fields: [] }], location: { hash: '#train-basic' } };
  loadFrontend('app/index', {
    window: win,
    document: { addEventListener(_event, cb) { cb(); }, getElementById: () => null },
    Alpine: { data(_name, cb) { factory = cb; } },
    ROUTE_CONFIG: { 'train-basic': { title: 'Train' } },
  });
  win.composeAppMixins = () => {};
  const app = Object.assign(factory(), {
    currentRoute: 'train-basic',
    stopHistoryRefresh() {}, stopMonitorRealtime() {}, stopTaggerWorkspace() {},
    stopRegularizationWorkspace() {}, stopLoraResizeWorkspace() {},
    buildTrainForm() { syncCalls.push(this.currentRoute); this._trainFormMountedRoute = this.currentRoute; },
    loadTrainForm() { asyncCalls.push(this.currentRoute); },
  });
  const managed = app.buildRouteContent({ routeTransition: true });
  assert.equal(managed, false);
  assert.deepEqual(syncCalls, ['train-basic']);
  assert.deepEqual(asyncCalls, []);
});

test('TensorBoard polls backend startup without iframe, then mounts and completes progress on ready message', async () => {
  let factory;
  const timers = new Map();
  let nextId = 0;
  const setTimer = (fn, delay) => { const id = ++nextId; timers.set(id, { fn, delay }); return id; };
  const clearTimer = id => { timers.delete(id); };
  const frames = [];
  const tbContainer = {
    querySelector: sel => (sel === 'iframe' ? frames[0] || null : null),
    appendChild(node) { frames.push(node); },
  };
  let statusCalls = 0;
  const statusSequence = ['starting', 'ready'];
  const win = { location: { hash: '#tensorboard', origin: 'http://localhost:28000' } };
  loadFrontend('app/index', {
    window: win,
    document: {
      addEventListener(_event, cb) { cb(); },
      getElementById: id => (id === 'tensorboardFrame' ? tbContainer : null),
      createElement: tag => ({
        tag, style: {}, listeners: new Map(),
        addEventListener(name, fn) { this.listeners.set(name, fn); },
      }),
    },
    Alpine: { data(_name, cb) { factory = cb; } },
    ROUTE_CONFIG: { tensorboard: { title: 'TensorBoard' } },
    fetch: async () => response({ state: statusSequence[Math.min(statusCalls++, statusSequence.length - 1)], error: '' }),
    setTimeout: setTimer, clearTimeout: clearTimer,
    setInterval: setTimer, clearInterval: clearTimer,
  });
  win.composeAppMixins = () => {};
  const app = factory();
  app.currentRoute = 'tensorboard';

  const token = app.startProgress({ immediate: true });
  const managed = app.renderTensorBoardPage(token);
  assert.equal(managed, true);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.tbState, 'starting');
  assert.equal(frames.length, 0, 'no iframe is mounted while backend TB is still starting');
  assert.ok(app.progressPercent >= 24);

  // Trigger poll timer -> backend reports ready -> iframe mounts.
  const pollTimer = [...timers.entries()].find(([, t]) => t.delay === 800);
  assert.ok(pollTimer, 'status poll scheduled');
  timers.delete(pollTimer[0]);
  pollTimer[1].fn();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.tbState, 'loading');
  assert.equal(frames.length, 1);
  assert.equal(frames[0].style.opacity, '0');

  app._handleTensorBoardMessage({ origin: 'http://localhost:28000', data: { type: 'anima-tb-lifecycle', stage: 'script-loaded' } });
  assert.ok(app.progressPercent >= 78);
  assert.equal(app.tbState, 'loading');

  app._progressVisibleAt = Date.now() - 200;
  app._handleTensorBoardMessage({ origin: 'http://localhost:28000', data: { type: 'anima-tb-lifecycle', stage: 'ready' } });
  assert.equal(app.tbState, 'ready');
  assert.equal(frames[0].style.opacity, '1');
  // Re-entering once ready is instant and does not manage progress.
  assert.equal(app.renderTensorBoardPage(999), false);

  // Failing removes the stale iframe so re-entering can recover cleanly.
  frames[0].remove = () => { frames.length = 0; };
  app._markTensorBoardFailed('crash');
  assert.equal(app.tbState, 'failed');
  assert.equal(frames.length, 0);
  // A delayed ready message from a removed iframe must not blank the starting overlay.
  app.tbState = 'starting';
  app._handleTensorBoardMessage({ origin: 'http://localhost:28000', data: { type: 'anima-tb-lifecycle', stage: 'ready' } });
  assert.equal(app.tbState, 'starting');
  const retryToken = app.startProgress({ immediate: true });
  assert.equal(app.renderTensorBoardPage(retryToken), true);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.tbState, 'loading');
  assert.equal(frames.length, 1);

  // Leaving while TB still loads detaches its progress token (null) so background
  // boot/load/script-loaded/ready events cannot resurrect or alter another route's bar.
  app._leaveTensorBoardRoute();
  app.progressPercent = 0;
  app._handleTensorBoardMessage({ origin: 'http://localhost:28000', data: { type: 'anima-tb-lifecycle', stage: 'boot' } });
  frames[0].listeners.get('load')?.();
  app._handleTensorBoardMessage({ origin: 'http://localhost:28000', data: { type: 'anima-tb-lifecycle', stage: 'script-loaded' } });
  assert.equal(app.progressPercent, 0, 'detached null token must not pop up progress bar on another route');
  const otherToken = app.startProgress({ immediate: true });
  app._handleTensorBoardMessage({ origin: 'http://localhost:28000', data: { type: 'anima-tb-lifecycle', stage: 'ready' } });
  assert.equal(app.tbState, 'ready');
  assert.equal(app.progressPercent, 8, 'detached ready must not finish another route progress bar');
  app.finishProgress(null);
  assert.equal(app.progressPercent, 8, 'explicit null token must not finish active progress bar');
  app._progressVisibleAt = Date.now() - 200;
  app.finishProgress(otherToken);
});

test('stale View Transition commit callback is ignored after a newer route supersedes it', async () => {
  let factory;
  const vtCallbacks = [];
  const win = {
    location: { hash: '#home', origin: 'http://localhost:28000' },
    matchMedia: () => ({ matches: false }),
  };
  loadFrontend('app/index', {
    window: win,
    document: {
      hidden: false,
      documentElement: { setAttribute() {}, removeAttribute() {} },
      addEventListener(_event, cb) { cb(); },
      getElementById: () => null,
      startViewTransition(cb) {
        vtCallbacks.push(cb);
        return { finished: Promise.resolve(), skipTransition() {} };
      },
    },
    Alpine: { data(_name, cb) { factory = cb; } },
    ROUTE_CONFIG: { home: { title: 'Home' }, settings: { title: 'Settings' }, history: { title: 'History' } },
  });
  win.composeAppMixins = () => {};
  const built = [];
  const app = Object.assign(factory(), {
    currentRoute: 'home',
    buildRouteContent() { built.push(this.currentRoute); return false; },
    finishProgress() {},
    $nextTick(fn) { fn(); },
  });

  app._routeTransitionSeq = 1;
  app._commitRoute('settings', 'home', 1);
  // Newer route supersedes before the first View Transition callback runs.
  app._routeTransitionSeq = 2;
  app._commitRoute('history', 'home', 2);
  assert.equal(vtCallbacks.length, 2);
  await vtCallbacks[0]();
  assert.equal(app.currentRoute, 'home', 'stale callback must not overwrite currentRoute');
  assert.deepEqual(built, []);
  await vtCallbacks[1]();
  assert.equal(app.currentRoute, 'history');
  assert.deepEqual(built, ['history']);
});

test('navigating back during View Transition capture cancels the pending route and skips transition', async () => {
  let factory;
  const vtCallbacks = [];
  let skipped = 0;
  const timers = [];
  const win = {
    location: { hash: '#settings', origin: 'http://localhost:28000' },
    history: { state: { animaRoute: 'home', animaIndex: 0 } },
    matchMedia: () => ({ matches: false }),
  };
  loadFrontend('app/index', {
    window: win,
    document: {
      hidden: false,
      documentElement: { setAttribute() {}, removeAttribute() {} },
      addEventListener(_event, cb) { cb(); },
      getElementById: () => null,
      startViewTransition(cb) {
        vtCallbacks.push(cb);
        return { finished: Promise.resolve(), skipTransition() { skipped++; } };
      },
    },
    Alpine: { data(_name, cb) { factory = cb; } },
    ROUTE_CONFIG: { home: { title: 'Home' }, settings: { title: 'Settings' } },
    setTimeout: fn => { timers.push(fn); return timers.length; },
    clearTimeout() {},
  });
  win.composeAppMixins = () => {};
  const app = Object.assign(factory(), {
    currentRoute: 'home',
    cancelHistoryInteractions() {},
    startProgress() { return 1; },
    finishProgress() {},
    buildRouteContent() { return false; },
    $nextTick(fn) { fn(); },
  });

  app._scheduleRoute('settings');
  timers.shift()(); // enters _commitRoute -> startViewTransition queued, _pendingRoute still 'settings'
  assert.equal(vtCallbacks.length, 1);
  assert.equal(app._pendingRoute, 'settings');

  // User presses Back to #home before startViewTransition invokes its callback.
  win.location.hash = '#home';
  app.handleRoute();
  assert.equal(app._pendingRoute, '');
  assert.equal(skipped, 1);

  await vtCallbacks[0]();
  assert.equal(app.currentRoute, 'home', 'cancelled transition must not commit settings');
});

test('cancelling an in-flight outputPathInfo check does not retain the unresolved signature', async () => {
  const timers = [];
  const { window } = loadFrontend('training/preflight', {
    window: {},
    setTimeout: fn => { timers.push(fn); return timers.length; },
    clearTimeout() {},
  });
  const ctx = Object.assign({}, window.trainingPreflight, {
    form: { output_dir: './dir-a' },
    outputPathInfo: { available: true, writable: true, free_bytes: 1e11, is_default: true },
    outputPathInfoError: '',
    _outputPathInfoSignature: JSON.stringify({ path: './dir-a' }),
  });

  // Switch to dir-b (starts debounce -> loading = true), then leave before it fires.
  ctx.form.output_dir = './dir-b';
  ctx.scheduleOutputPathInfo();
  assert.equal(ctx.outputPathInfoLoading, true);
  ctx._cancelTrainingPreflight(true);
  assert.equal(ctx.outputPathInfoLoading, false);
  assert.equal(ctx._outputPathInfoSignature, '', 'unresolved dir-b signature must be cleared');

  // Returning must re-schedule the check for dir-b.
  const before = timers.length;
  ctx.scheduleOutputPathInfo();
  assert.equal(timers.length, before + 1);
});
