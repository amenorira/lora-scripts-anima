const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, deferred } = require('./helpers.cjs');

function makeStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    get length() { return map.size; },
    key(i) { return Array.from(map.keys())[i] ?? null; },
    getItem(k) { return map.has(k) ? map.get(k) : null; },
    setItem(k, v) { map.set(String(k), String(v)); },
    removeItem(k) { map.delete(String(k)); },
    clear() { map.clear(); },
    _map: map,
  };
}

function createHarness({ initialStorage = {}, isRemote = false, fetchHandler } = {}) {
  const storage = makeStorage(initialStorage);
  const requests = [];
  const winListeners = new Map();
  const attrs = new Map();
  const styles = new Map();
  const timers = [];
  let nextTimerId = 1;

  const win = {
    location: { hostname: isRemote ? 'demo.trycloudflare.com' : '127.0.0.1', pathname: '/' },
    matchMedia: () => ({ matches: false }),
    addEventListener(type, fn) { winListeners.set(type, fn); },
  };
  const doc = {
    documentElement: {
      lang: 'en',
      setAttribute: (k, v) => attrs.set(k, v),
      style: {
        setProperty: (k, v) => styles.set(k, v),
        removeProperty: k => styles.delete(k),
      },
    },
  };

  const context = loadFrontend(['shared/ui-state'], {
    window: win,
    document: doc,
    localStorage: storage,
    setTimeout(fn, delay) {
      const id = nextTimerId++;
      timers.push({ id, fn, delay, cleared: false });
      return id;
    },
    clearTimeout(id) {
      const item = timers.find(t => t.id === id);
      if (item) item.cleared = true;
    },
    fetch(url, options = {}) {
      const rec = {
        url,
        method: options.method || 'GET',
        body: options.body ? JSON.parse(options.body) : null,
        keepalive: !!options.keepalive,
      };
      requests.push(rec);
      return fetchHandler(rec, options);
    },
  });

  return {
    context,
    storage,
    requests,
    attrs,
    styles,
    timers,
    winListeners,
    uiState: context.window.ANIMA_UI_STATE,
    activeTimers() { return timers.filter(t => !t.cleared); },
    fireNextTimer() {
      const next = timers.find(t => !t.cleared);
      assert.ok(next, 'expected active timer');
      next.cleared = true;
      return next.fn();
    },
  };
}

test('fresh origin hydrates from server without PATCH echo and preserves local apiKey', async () => {
  const h = createHarness({
    initialStorage: {
      'anima-moss-workflow': JSON.stringify({ options: { mode: 'edit' }, api: { apiKey: 'sk-local-keep' } }),
      'anima-panel-w': '500',
    },
    fetchHandler(req) {
      assert.equal(req.method, 'GET');
      return Promise.resolve({
        ok: true,
        status: 200,
        json: async () => ({
          status: 'success',
          data: {
            exists: true,
            corrupt: false,
            entries: {
              'anima-theme': 'dark',
              'anima-locale': 'zh-CN',
              'anima-form-train-basic': JSON.stringify({ network_dim: 24 }),
              'anima-moss-workflow': JSON.stringify({
                options: { mode: 'generate' },
                api: { baseUrl: 'https://api.example.com' },
              }),
            },
          },
        }),
      });
    },
  });

  await h.uiState.ready;
  assert.equal(h.storage.getItem('anima-theme'), 'dark');
  assert.equal(h.storage.getItem('anima-panel-w'), null);
  assert.equal(h.storage.getItem('anima-form-train-basic'), JSON.stringify({ network_dim: 24 }));
  const mergedWf = JSON.parse(h.storage.getItem('anima-moss-workflow'));
  assert.equal(mergedWf.options.mode, 'generate');
  assert.equal(mergedWf.api.baseUrl, 'https://api.example.com');
  assert.equal(mergedWf.api.apiKey, 'sk-local-keep');
  assert.equal(h.attrs.get('data-theme'), 'dark');
  assert.equal(h.requests.length, 1);
});

test('existing localStorage migrates via serialized PUT only_if_missing and skips when server file is corrupt', async () => {
  const putDeferred = deferred();
  const h = createHarness({
    initialStorage: {
      'anima-theme': 'comfy',
      'anima-panel-w': '440',
      'anima-moss-workflow': JSON.stringify({ options: {}, api: { baseUrl: 'https://x', apiKey: 'sk-secret' } }),
      'anima-tagger-task-id': 'ephemeral',
      'tagEditor_draft_/data': '{"items":[]}',
    },
    fetchHandler(req) {
      if (req.method === 'GET') {
        return Promise.resolve({ ok: true, status: 200, json: async () => ({ status: 'success', data: { exists: false, corrupt: false, entries: {} } }) });
      }
      if (req.method === 'PUT') return putDeferred.promise;
      if (req.method === 'PATCH') return Promise.resolve({ ok: true, status: 200, json: async () => ({ status: 'success', data: { exists: true } }) });
      throw new Error('Unexpected ' + req.method);
    },
  });

  await h.uiState.ready;
  assert.equal(h.requests.length, 2);
  const putReq = h.requests[1];
  assert.equal(putReq.method, 'PUT');
  assert.equal(putReq.body.only_if_missing, true);
  assert.equal(putReq.body.entries['anima-theme'], 'comfy');
  assert.equal(Object.hasOwn(putReq.body.entries, 'anima-tagger-task-id'), false);
  assert.equal(Object.hasOwn(putReq.body.entries, 'tagEditor_draft_/data'), false);
  assert.equal(Object.hasOwn(JSON.parse(putReq.body.entries['anima-moss-workflow']).api, 'apiKey'), false);

  // User edit during PUT waits until PUT finishes before sending PATCH.
  h.storage.setItem('anima-theme', 'dark');
  const flushPromise = h.uiState.flush();
  await Promise.resolve();
  assert.equal(h.requests.length, 2);
  putDeferred.resolve({ ok: true, status: 200, json: async () => ({ status: 'success', data: { exists: true, entries: putReq.body.entries } }) });
  await flushPromise;
  assert.equal(h.requests.length, 3);
  assert.equal(h.requests[2].method, 'PATCH');
  assert.equal(h.requests[2].body.set['anima-theme'], 'dark');

  // Corrupt server file must NOT trigger automatic PUT migration.
  const corruptHarness = createHarness({
    initialStorage: { 'anima-theme': 'dark' },
    fetchHandler() {
      return Promise.resolve({ ok: true, status: 200, json: async () => ({ status: 'success', data: { exists: false, corrupt: true, entries: {} } }) });
    },
  });
  await corruptHarness.uiState.ready;
  assert.equal(corruptHarness.requests.length, 1);
});

test('remote debounce, 4xx drops without retry, 5xx uses bounded backoff, and pagehide merges in-flight delta', async () => {
  const responses = [
    { ok: true, status: 200, json: async () => ({ status: 'success', data: { exists: true, entries: { 'anima-theme': 'dark', 'anima-panel-w': '400' } } }) },
    // 400 error -> must NOT reschedule
    { ok: false, status: 400, json: async () => ({ status: 'error' }) },
    // 503 errors -> bounded backoff (2000, 6000, 15000) then stop!
    { ok: false, status: 503, json: async () => ({ status: 'error' }) },
    { ok: false, status: 503, json: async () => ({ status: 'error' }) },
    { ok: false, status: 503, json: async () => ({ status: 'error' }) },
    { ok: false, status: 503, json: async () => ({ status: 'error' }) },
  ];
  let idx = 0;
  const h = createHarness({
    isRemote: true,
    fetchHandler() {
      const next = responses[idx++];
      if (typeof next === 'function') return next();
      return Promise.resolve(next);
    },
  });

  await h.uiState.ready;

  // Same value and excluded keys do not schedule a PATCH.
  h.storage.setItem('anima-theme', 'dark');
  h.storage.setItem('anima-tagger-task-id', 't-1');
  assert.equal(h.activeTimers().length, 0);

  // Remote origin uses 1500ms debounce.
  h.storage.setItem('anima-theme', 'light');
  assert.equal(h.activeTimers().length, 1);
  assert.equal(h.activeTimers()[0].delay, 1500);

  // 400 drops batch and schedules NO retry timer.
  await h.uiState.flush();
  assert.equal(h.activeTimers().length, 0);

  // 503 retries with bounded backoff: 2000 -> 6000 -> 15000 -> stop.
  h.storage.setItem('anima-theme', 'comfy');
  await h.uiState.flush();
  assert.deepEqual(h.activeTimers().map(t => t.delay), [2000]);
  await h.fireNextTimer();
  assert.deepEqual(h.activeTimers().map(t => t.delay), [6000]);
  await h.fireNextTimer();
  assert.deepEqual(h.activeTimers().map(t => t.delay), [15000]);
  await h.fireNextTimer();
  assert.equal(h.activeTimers().length, 0);

  // pagehide merges in-flight PATCH + newer pending edit into one keepalive PATCH.
  const inFlight = deferred();
  responses.push(() => inFlight.promise);
  responses.push({ ok: true, status: 200, json: async () => ({ status: 'success' }) });
  h.storage.setItem('anima-theme', 'light');
  const p = h.uiState.flush();
  await Promise.resolve();
  h.storage.removeItem('anima-panel-w');
  h.winListeners.get('pagehide')();
  const beaconReq = h.requests[h.requests.length - 1];
  assert.equal(beaconReq.keepalive, true);
  assert.equal(beaconReq.body.set['anima-theme'], 'light');
  assert.deepEqual(beaconReq.body.remove, ['anima-panel-w']);
  inFlight.resolve({ ok: true, status: 200, json: async () => ({ status: 'success' }) });
  await p;
});

test('multi-tab storage event updates _lastSynced and failed initial GET still forwards removeItem', async () => {
  const h = createHarness({
    fetchHandler(req) {
      if (req.method === 'GET') {
        return Promise.resolve({ ok: true, status: 200, json: async () => ({ status: 'success', data: { exists: true, entries: { 'anima-theme': 'dark' } } }) });
      }
      return Promise.resolve({ ok: true, status: 200, json: async () => ({ status: 'success', data: { exists: true } }) });
    },
  });
  await h.uiState.ready;

  // Another tab changes theme to light; setting back to dark here must send PATCH.
  h.winListeners.get('storage')({ key: 'anima-theme', newValue: 'light', storageArea: h.storage });
  h.storage.setItem('anima-theme', 'dark');
  await h.uiState.flush();
  assert.equal(h.requests.length, 2);
  assert.equal(h.requests[1].body.set['anima-theme'], 'dark');

  // When initial GET fails, removeItem must still sync to server.
  const offline = createHarness({
    initialStorage: { 'anima-panel-w': '460' },
    fetchHandler(req) {
      if (req.method === 'GET') return Promise.reject(new Error('offline'));
      return Promise.resolve({ ok: true, status: 200, json: async () => ({ status: 'success', data: { exists: true } }) });
    },
  });
  await offline.uiState.ready;
  offline.storage.removeItem('anima-panel-w');
  await offline.uiState.flush();
  assert.equal(offline.requests.length, 2);
  assert.deepEqual(offline.requests[1].body.remove, ['anima-panel-w']);
});

test('bootstrap waits for both ANIMA_UI_STATE.ready and I18N.ready before loading Alpine', async () => {
  const uiReady = deferred();
  const i18nReady = deferred();
  const appended = [];

  loadFrontend(['app/bootstrap'], {
    window: {
      animaUrl: p => p,
      ANIMA_UI_STATE: { ready: uiReady.promise },
      I18N: { ready: i18nReady.promise },
    },
    document: {
      createElement: () => ({}),
      head: { appendChild: el => appended.push(el) },
    },
  });

  i18nReady.resolve();
  await new Promise(setImmediate);
  assert.equal(appended.length, 0);

  uiReady.resolve();
  await new Promise(setImmediate);
  assert.equal(appended.length, 1);
  assert.equal(appended[0].src, '/anima-ui/js/vendor/alpine.min.js');
});
