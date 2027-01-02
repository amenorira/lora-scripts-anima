const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, createMemoryStorage, readRepo } = require('./helpers.cjs');

function createSettingsApp() {
  const storage = createMemoryStorage();
  const toasts = [];
  let factory;
  let flushCalls = 0;
  const windowObj = {
    location: { hostname: '127.0.0.1', pathname: '/' },
    isRemoteOrigin: () => false,
    ANIMA_UI_STATE: { flush() { flushCalls++; return Promise.resolve(); } },
  };
  loadFrontend('app/index', {
    window: windowObj,
    document: { addEventListener: (e, cb) => { if (e === 'alpine:init') cb(); }, getElementById: () => null },
    Alpine: { data: (_name, cb) => { factory = cb; } },
    localStorage: storage,
    navigator: {},
  });
  windowObj.composeAppMixins = () => {};
  const app = Object.assign(factory(), {
    t: key => key,
    resolveTheme() {},
    toast(message) { toasts.push(message); },
  });
  return { app, storage, toasts, getFlushCalls: () => flushCalls };
}

test('downloadSource defaults to auto, restores valid values, and falls back on invalid/corrupt input', () => {
  const { app, storage } = createSettingsApp();
  assert.equal(app.downloadSource, 'auto');

  for (const source of ['auto', 'huggingface', 'modelscope', 'hf-mirror']) {
    storage.setItem('anima-ui-settings', JSON.stringify({ downloadSource: source }));
    app.loadUISettings();
    assert.equal(app.downloadSource, source);
  }

  for (const raw of [JSON.stringify({ downloadSource: 'hf-custom' }), JSON.stringify({ downloadSource: 123 })]) {
    app.downloadSource = 'modelscope';
    storage.setItem('anima-ui-settings', raw);
    app.loadUISettings();
    assert.equal(app.downloadSource, 'auto');
  }

  const corrupt = createSettingsApp();
  corrupt.storage.setItem('anima-ui-settings', '{bad');
  corrupt.app.loadUISettings();
  assert.equal(corrupt.app.downloadSource, 'auto');
});

test('setDownloadSource persists valid values, flushes ui-state immediately, normalizes invalid input, and skips redundant saves', () => {
  const { app, storage, toasts, getFlushCalls } = createSettingsApp();
  app.setDownloadSource('auto');
  assert.equal(toasts.length, 0);
  assert.equal(getFlushCalls(), 0);

  app.setDownloadSource('hf-mirror');
  assert.equal(app.downloadSource, 'hf-mirror');
  assert.equal(JSON.parse(storage.getItem('anima-ui-settings')).downloadSource, 'hf-mirror');
  assert.deepEqual(toasts, ['common.saved']);
  assert.equal(getFlushCalls(), 1);

  app.setDownloadSource('invalid');
  assert.equal(app.downloadSource, 'auto');
  assert.equal(JSON.parse(storage.getItem('anima-ui-settings')).downloadSource, 'auto');
  assert.equal(getFlushCalls(), 2);
});

test('unset theme defaults to comfy in boot script and app state', () => {
  const { app } = createSettingsApp();
  assert.equal(app.theme, 'comfy');
  assert.equal(app.resolvedTheme, 'comfy');
  const attrs = {}, script = readRepo('frontend/index.html').match(/<head>[\s\S]*?<script>([\s\S]*?)<\/script>/i)?.[1];
  require('node:vm').runInNewContext(script, { window: { matchMedia: () => ({ matches: true }) }, document: { documentElement: { lang: '', setAttribute: (k, v) => { attrs[k] = v; }, style: { setProperty() {} } } }, localStorage: createMemoryStorage(), navigator: { language: 'en-US' } });
  assert.equal(attrs['data-theme'], 'comfy');
});
