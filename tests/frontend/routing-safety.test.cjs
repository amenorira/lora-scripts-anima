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
