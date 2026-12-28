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

test('Settings page uses animaSelect with reactive options, external sync, and backend option values', () => {
  const html = readRepo('frontend/index.html');
  const sectionMatch = html.match(/<section aria-labelledby="settingsDownloadsTitle">[\s\S]*?<\/section>/);
  assert.ok(sectionMatch, 'expected settingsDownloadsTitle section');
  const section = sectionMatch[0];
  assert.match(section, /<label[^>]*for="downloadSourceSelect"[^>]*@click\.stop[^>]*x-text="t\('settings\.downloadSource'\)"/);
  assert.match(section, /<div class="anima-select"/);
  assert.match(section, /x-data="animaSelect\(\(\) => \(\{ options: \[[\s\S]*?\] \}\), downloadSource, \{ align: 'right', minWidth: 168 \}\)"/);
  assert.match(section, /x-effect="value = downloadSource"/);
  assert.match(section, /@anima-select-change="setDownloadSource\(\$event\.detail\.value\)"/);
  assert.match(section, /id="downloadSourceSelect"[^>]*class="anima-select-trigger"[^>]*:aria-label="t\('settings\.downloadSource'\) \+ '：' \+ selectedLabel"[^>]*aria-describedby="downloadSourceSettingDesc"[^>]*aria-haspopup="listbox"/);
  assert.match(section, /<template x-if="open" x-workspace-part="select-menu"><\/template>/);
  assert.deepEqual(
    [...section.matchAll(/\{\s*v:\s*'([^']+)'/g)].map(m => m[1]),
    ['auto', 'huggingface', 'modelscope', 'hf-mirror'],
  );
  assert.doesNotMatch(section, /<select\b/);
});

test('unset theme defaults to comfy in boot script and app state', () => {
  const { app } = createSettingsApp();
  assert.equal(app.theme, 'comfy');
  assert.equal(app.resolvedTheme, 'comfy');

  const html = readRepo('frontend/index.html');
  assert.match(html, /localStorage\.getItem\('anima-theme'\)\s*\|\|\s*'comfy'/);
});
