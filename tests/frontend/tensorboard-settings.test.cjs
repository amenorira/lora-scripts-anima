const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const {readRepo, deferred} = require('./helpers.cjs');

const KEY = 'anima-tensorboard-settings';
const uiSource = readRepo('frontend/js/shared/ui-state.js');
const bootstrap = readRepo('frontend/tensorboard/bootstrap.js');
const settle = () => new Promise(setImmediate);
const ok = data => ({ok: true, status: 200, json: async () => ({status: 'success', data})});

// Each document gets its own Storage prototype, sharing only the origin's data.
function realm({map = new Map(), parent, fetchHandler, prefix = '/proxy/7860'} = {}) {
  const requests = [], scripts = [], snapshots = [], listeners = new Map(), timers = new Map();
  let timerId = 0;
  const context = vm.createContext({
    map, console, TextEncoder, AbortController,
    location: {hostname: 'new-address.trycloudflare.com'},
    isRemoteOrigin: () => true,
    setTimeout(fn, delay) { const id = ++timerId; timers.set(id, {fn, delay}); return id; },
    clearTimeout(id) { timers.delete(id); },
    addEventListener(name, fn) { listeners.set(name, fn); },
    fetch(url, options = {}) {
      const req = {url, method: options.method || 'GET', body: options.body && JSON.parse(options.body), keepalive: options.keepalive};
      requests.push(req);
      return fetchHandler ? fetchHandler(req) : Promise.resolve(ok({exists: true, entries: {}}));
    },
    document: {
      currentScript: {dataset: {
        mainSrc: 'index.js?_file_hash=test', apiUrl: prefix + '/api/ui-state',
        uiStateSrc: prefix + '/anima-ui/js/shared/ui-state.js',
      }},
      createElement: () => ({}),
      head: {appendChild(el) {
        scripts.push(el.src);
        if (el.src.endsWith('/shared/ui-state.js')) vm.runInContext(uiSource, context);
        else snapshots.push(Object.fromEntries(map));
        el.onload();
      }},
    },
  });
  vm.runInContext(`
    window = globalThis;
    class Storage {
      constructor(data) { this.data = data; }
      get length() { return this.data.size; }
      key(i) { return [...this.data.keys()][i] ?? null; }
      getItem(k) { return this.data.get(String(k)) ?? null; }
      setItem(k, v) { this.data.set(String(k), String(v)); }
      removeItem(k) { this.data.delete(String(k)); }
      clear() { this.data.clear(); }
    }
    window.Storage = Storage;
    localStorage = new Storage(map);
    sessionStorage = new Storage(new Map());
  `, context);
  context.parent = parent || context;
  return {
    context, requests, scripts, snapshots, listeners, timers, map,
    initUi() { vm.runInContext(uiSource, context); return context.ANIMA_UI_STATE.ready; },
    start() { vm.runInContext(bootstrap, context); return settle(); },
  };
}

test('iframe waits for restored preferences, shares parent queue, and restores on a new origin', async () => {
  let server = {[KEY]: JSON.stringify({'_tb_global_settings': '{"scalarSmoothing":0.8}', 'tb-saved-scalar-pins': '["loss"]'})};
  const initial = deferred();
  const parent = realm({fetchHandler(req) {
    if (req.method === 'GET') return initial.promise;
    Object.assign(server, req.body.set);
    return Promise.resolve(ok({exists: true}));
  }});
  const ready = parent.initUi();
  const frame = realm({map: parent.map, parent: parent.context});
  await frame.start();
  assert.equal(frame.scripts.length, 0, 'TensorBoard must not read defaults before hydration');
  initial.resolve(ok({exists: true, entries: server}));
  await ready;
  await settle();
  assert.equal(frame.snapshots[0]._tb_global_settings, '{"scalarSmoothing":0.8}');
  assert.equal(frame.requests.length, 0, 'iframe reuses parent instead of fetching settings again');
  assert.equal(parent.requests.length, 1, 'restoration does not echo writes');
  assert.equal(parent.timers.size, 0, 'no polling or idle timers');

  frame.context.localStorage.setItem('_tb_global_settings', '{"scalarSmoothing":0.2}');
  frame.context.localStorage.setItem('_tb_global_settings', '{"scalarSmoothing":0.4}');
  frame.context.localStorage.setItem('tb_feature_flag_storage_key', '{"defaultEnableDarkMode":true}');
  frame.context.sessionStorage.setItem('tb-saved-scalar-pins', '["session-only"]');
  frame.context.localStorage.setItem('vaadin.statistics', 'ignored');
  assert.equal(parent.timers.size, 1);
  assert.equal([...parent.timers.values()][0].delay, 1500);
  await parent.context.ANIMA_UI_STATE.flush();
  assert.equal(parent.requests.length, 2);
  const stored = JSON.parse(server[KEY]);
  assert.equal(stored._tb_global_settings, '{"scalarSmoothing":0.4}');
  assert.equal(stored['tb-saved-scalar-pins'], '["loss"]');
  assert.equal(stored['vaadin.statistics'], undefined);

  const fresh = realm({fetchHandler: () => Promise.resolve(ok({exists: true, entries: server}))});
  await fresh.start();
  assert.equal(fresh.requests[0].url, '/proxy/7860/api/ui-state');
  assert.equal(fresh.snapshots[0]._tb_global_settings, stored._tb_global_settings);
  assert.equal(fresh.snapshots[0]['tb_feature_flag_storage_key'], stored['tb_feature_flag_storage_key']);
  assert.equal(fresh.requests.length, 1);
  assert.equal(fresh.timers.size, 0);
});

test('existing browser preferences migrate even when the main UI already has a file', async () => {
  const parent = realm({map: new Map([
    ['_tb_global_settings', '{"theme":"dark"}'],
    ['tb-saved-scalar-pins', '["loss/train"]'],
    ['_markdownEnabled', 'false'],
    ['vaadin.developmentmode.force', 'true'],
  ])});
  await parent.initUi();
  const frame = realm({map: parent.map, parent: parent.context});
  await frame.start();
  await parent.context.ANIMA_UI_STATE.flush();
  const migrated = JSON.parse(parent.requests[1].body.set[KEY]);
  assert.deepEqual(migrated, {
    '_tb_global_settings': '{"theme":"dark"}', 'tb-saved-scalar-pins': '["loss/train"]', '_markdownEnabled': 'false',
  });
  frame.context.localStorage.removeItem('tb-saved-scalar-pins');
  frame.listeners.get('pagehide')();
  assert.equal(parent.requests.at(-1).keepalive, true);
  assert.equal(JSON.parse(parent.requests.at(-1).body.set[KEY])['tb-saved-scalar-pins'], undefined);
});

test('standalone scope preserves unrelated drafts and an explicit reset survives reload', async () => {
  const map = new Map([
    ['anima-form-train-basic', 'unsynced main form'],
    ['_tb_global_settings', '{"theme":"dark"}'],
    ['tb-saved-scalar-pins', '["obsolete"]'],
  ]);
  let server = {[KEY]: '{}', 'anima-form-train-basic': 'server form'};
  const h = realm({map, fetchHandler(req) {
    if (req.method === 'GET') return Promise.resolve(ok({exists: true, entries: server}));
    Object.assign(server, req.body.set);
    return Promise.resolve(ok({exists: true}));
  }});
  await h.start();
  assert.equal(map.get('anima-form-train-basic'), 'unsynced main form');
  assert.equal(map.has('_tb_global_settings'), false);
  assert.equal(map.has('tb-saved-scalar-pins'), false);
  assert.equal(h.requests.length, 1);
  h.context.localStorage.setItem('_tb_global_settings', '{"theme":"light"}');
  h.context.localStorage.clear();
  await h.context.ANIMA_UI_STATE.flush();
  assert.deepEqual(h.requests.at(-1).body, {set: {[KEY]: '{}'}});
  assert.equal(server['anima-form-train-basic'], 'server form');
});

test('failed settings fetch starts TensorBoard with local preferences without automatic overwrite', async () => {
  const h = realm({map: new Map([['_tb_global_settings', '{"theme":"dark"}']]),
    fetchHandler: () => Promise.reject(new Error('offline'))});
  await h.start();
  assert.equal(h.snapshots[0]._tb_global_settings, '{"theme":"dark"}');
  assert.equal(h.requests.length, 1);
  assert.equal(h.timers.size, 0);
  assert.equal(h.map.has(KEY), false);
});

const RUN_KEY = 'tb-run-selection';
const runId = name => `default/${name}`;
function fetchRunSelection(h, names, previous = new Map(), experiment = 'default') {
  const runs = names.map(name => ({id: `${experiment}/${name}`}));
  const defaults = new Map(previous);
  for (const {id} of runs) if (!defaults.has(id)) defaults.set(id, runs.length <= 500);
  return h.context.ANIMA_TB_RUN_SELECTION.restore(previous, defaults, {[experiment]: {runs}});
}
const selectedIds = selection => [...selection].filter(([, selected]) => selected).map(([id]) => id);
const savedRuns = h => JSON.parse(h.map.get(RUN_KEY)).experiments;

test('run selection survives iframe reload and origin changes, selects new runs, and prunes deleted runs', async () => {
  let server = {};
  const parent = realm({fetchHandler(req) {
    if (req.method === 'GET') return Promise.resolve(ok({exists: true, entries: server}));
    Object.assign(server, req.body.set);
    return Promise.resolve(ok({exists: true}));
  }});
  await parent.initUi();
  const frame = realm({map: parent.map, parent: parent.context});
  await frame.start();
  const first = fetchRunSelection(frame, ['A', 'B', 'deleted']);
  assert.deepEqual(selectedIds(first), ['A', 'B', 'deleted'].map(runId));
  first.set(runId('B'), false);
  frame.context.ANIMA_TB_RUN_SELECTION.save(first);
  assert.equal(parent.timers.size, 1, 'selection shares the existing debounced queue');
  frame.listeners.get('pagehide')();
  await settle();
  assert.equal(parent.requests.at(-1).keepalive, true);

  const fresh = realm({fetchHandler: () => Promise.resolve(ok({exists: true, entries: server}))});
  await fresh.start();
  const restored = fetchRunSelection(fresh, ['A', 'B', 'new']);
  assert.deepEqual(selectedIds(restored), ['A', 'new'].map(runId));
  assert.deepEqual(savedRuns(fresh).default, {'default/A': true, 'default/B': false, 'default/new': true});
  assert.equal(restored.has(runId('deleted')), false);
  await fresh.context.ANIMA_UI_STATE.flush();
  assert.equal(fresh.timers.size, 0);
  fetchRunSelection(fresh, ['A', 'B', 'new'], restored);
  assert.equal(fresh.timers.size, 0, 'unchanged refresh does not schedule writes');
});

test('all deselected and empty lists survive reload while later new runs are selected', async () => {
  const h = realm();
  await h.start();
  const first = fetchRunSelection(h, ['A', 'B']);
  first.forEach((_, id) => first.set(id, false));
  h.context.ANIMA_TB_RUN_SELECTION.save(first);
  const reloaded = realm({map: h.map, parent: h.context});
  await reloaded.start();
  const restored = fetchRunSelection(reloaded, ['A', 'B']);
  assert.deepEqual(selectedIds(restored), []);
  const added = fetchRunSelection(reloaded, ['B', 'C'], restored);
  assert.deepEqual(selectedIds(added), [runId('C')]);
  assert.equal(added.has(runId('A')), false);
  const empty = fetchRunSelection(reloaded, [], added);
  assert.equal(empty.size, 0);
  assert.deepEqual(savedRuns(reloaded).default, {});
  assert.deepEqual(selectedIds(fetchRunSelection(reloaded, ['A'], empty)), [runId('A')]);
});

test('first visit retains the upstream large-list default, but subsequent additions are selected', async () => {
  const h = realm();
  await h.start();
  const names = Array.from({length: 501}, (_, i) => `run-${i}`);
  const first = fetchRunSelection(h, names);
  assert.deepEqual(selectedIds(first), []);
  const second = fetchRunSelection(h, [...names, 'new'], first);
  assert.deepEqual(selectedIds(second), [runId('new')]);
});

test('refresh only prunes successfully fetched experiments and keeps in-page choices', async () => {
  const h = realm();
  await h.start();
  let state = fetchRunSelection(h, ['A']);
  state = fetchRunSelection(h, ['B'], state, 'other');
  state.set('other/B', false);
  h.context.ANIMA_TB_RUN_SELECTION.save(state);
  state = h.context.ANIMA_TB_RUN_SELECTION.restore(state, state, {});
  assert.equal(state.get('other/B'), false);
  state = fetchRunSelection(h, [], state);
  assert.deepEqual(Object.fromEntries(state), {'other/B': false});
  assert.deepEqual(savedRuns(h).other, {'other/B': false});
});

test('malformed or unavailable selection storage never prevents selecting and fetching runs', async () => {
  const h = realm({map: new Map([[RUN_KEY, '{invalid']])});
  const warnings = [];
  h.context.console = {warn: (...args) => warnings.push(args)};
  await h.start();
  assert.equal(h.scripts.at(-1), 'index.js?_file_hash=test');
  let state = fetchRunSelection(h, ['A']);
  h.context.localStorage.setItem = () => { throw new Error('storage full'); };
  state.set(runId('A'), false);
  assert.doesNotThrow(() => h.context.ANIMA_TB_RUN_SELECTION.save(state));
  state = fetchRunSelection(h, ['A', 'new'], state);
  assert.deepEqual(selectedIds(state), [runId('new')]);
  assert.equal(warnings.length, 3);
});
