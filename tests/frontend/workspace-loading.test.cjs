const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins, deferred } = require('./helpers.cjs');

test('concurrent template mounts share a request and retry after failure', async () => {
  const pending = deferred(), initialized = [], children = [{}, {}];
  const host = { dataset: {}, children, innerHTML: '' };
  let reads = 0;
  const { window } = loadFrontend('shared/utils', {
    window: {}, Alpine: { initTree: node => initialized.push(node) },
    fetch: () => ++reads === 1 ? pending.promise : Promise.resolve({ ok: true, text: async () => '<div></div>' }),
  });
  const first = window.mountWorkspaceTemplate(host, '/template', 'failed', true);
  const second = window.mountWorkspaceTemplate(host, '/template', 'failed', true);
  pending.resolve({ ok: false });
  assert.deepEqual((await Promise.allSettled([first, second])).map(result => result.status), ['rejected', 'rejected']);
  assert.equal(reads, 1);
  await window.mountWorkspaceTemplate(host, '/template', 'failed', true);
  await window.mountWorkspaceTemplate(host, '/template', 'failed', true);
  assert.equal(reads, 2);
  assert.deepEqual(initialized, children);
  assert.equal(host.dataset.mounted, '1');
});

test('caption downloads with its parent, but only mounts once and after the parent', async () => {
  const parent = deferred(), caption = deferred(), urls = [], initialized = [];
  const child = {}, mount = { dataset: {}, children: [child] };
  const host = { dataset: {}, querySelector() { return this.dataset.mounted === '1' ? mount : null; } };
  const { window } = loadFrontend('tagger/index', {
    window: {}, document: { getElementById: () => host },
    Alpine: { initTree: node => initialized.push(node) },
    fetch(url) { urls.push(url); return url.includes('caption') ? caption.promise : parent.promise; },
  });
  const app = composeMixins(window.taggerMixin, { t: key => key });
  const first = app._mountTaggerWorkspace('ai-captioning');
  const second = app._mountTaggerWorkspace('ai-captioning');
  assert.deepEqual(urls, ['/anima-ui/templates/tagger-workspace.html', '/anima-ui/templates/caption-workspace.html']);
  caption.resolve({ ok: true, text: async () => 'caption' });
  await new Promise(setImmediate);
  assert.equal(mount.innerHTML, undefined);
  assert.deepEqual(initialized, []);
  parent.resolve({ ok: true, text: async () => 'parent' });
  await Promise.all([first, second]);
  await app._mountTaggerWorkspace('ai-captioning');
  assert.equal(mount.innerHTML, 'caption');
  assert.deepEqual(initialized, [host, child]);
  assert.equal(urls.length, 2);
});

test('a failed caption download cannot take over a successful retry while the parent is loading', async () => {
  const parent = deferred(), mount = { dataset: {}, children: [] };
  const host = { dataset: {}, querySelector: () => mount };
  let downloads = 0;
  const { window } = loadFrontend('tagger/index', {
    window: {}, document: { getElementById: () => host }, Alpine: { initTree() {} },
    fetch: async url => {
      if (!url.includes('caption')) return parent.promise;
      if (++downloads === 1) return { ok: false };
      return { ok: true, text: async () => 'retry' };
    },
  });
  const app = composeMixins(window.taggerMixin, { t: key => key, currentRoute: 'ai-captioning' });
  const first = app.buildTaggerForm();
  await new Promise(setImmediate);
  app._taggerFormVersion++;
  const retry = app._mountTaggerWorkspace('ai-captioning');
  await new Promise(setImmediate);
  parent.resolve({ ok: true, text: async () => 'parent' });
  await Promise.all([first, retry]);
  assert.equal(downloads, 2);
  assert.equal(mount.innerHTML, 'retry');
  assert.equal(mount.dataset.mounted, '1');
});

test('a stale workspace cannot mount its template while waiting for settings, and retry is possible', async () => {
  const host = { dataset: {} }, metadata = deferred();
  let downloads = 0;
  const { window } = loadFrontend('regularization/index', {
    window: {}, document: { getElementById: () => host }, Alpine: { initTree() {} },
    fetch: async () => {
      if (++downloads === 1) throw new Error('failed download');
      return {ok: true, text: async () => 'retry'};
    },
  });
  const app = composeMixins(window.regularizationMixin, {
    currentRoute: 'regularization', regRequest: () => metadata.promise, regInitSettings() {},
    regRenderControls() {}, realtimeSubscribe() {}, renderRegularizationResourceBar() {},
    regRefreshRuns: async () => false, t: key => key,
  });
  const first = app.buildRegularizationForm();
  assert.equal(downloads, 1);
  app.currentRoute = 'home';
  await new Promise(setImmediate);
  metadata.resolve({});
  await first;
  assert.equal(host.innerHTML, undefined);
  assert.equal(app.regWorkspaceError, '');
  app.currentRoute = 'regularization';
  await app.buildRegularizationForm();
  assert.equal(host.innerHTML, 'retry');
  assert.equal(downloads, 2);
});

function regularizationRestoreHarness() {
  const requests = [], detailPaths = [], storage = new Map(), results = [], host = { dataset: { mounted: '1' } };
  const { window } = loadFrontend('regularization/index', {
    window: {}, document: { getElementById: () => host }, clearTimeout, clearInterval,
    localStorage: { getItem: key => storage.get(key) || null, setItem: (key, value) => storage.set(key, value), removeItem: key => storage.delete(key) },
  });
  const app = composeMixins(window.regularizationMixin, {
    currentRoute: 'regularization', _regLoaded: true, regDefaults: {}, regSettings: {},
    regRequest(path) {
      if (path === '/runs') { const pending = deferred(); requests.push(pending); return pending.promise; }
      detailPaths.push(path);
      return Promise.resolve({ settings: { seed: '1', source_dir: 'new-source' } });
    },
    regRenderControls() {}, regSyncTimer() {},
    realtimeSubscribe() {}, realtimeUnsubscribe() {}, renderRegularizationResourceBar() {}, regLoadLogs: async () => {},
    regLoadResults: async () => results.push('loaded'), regReportError: error => assert.fail(error),
  });
  return { app, requests, detailPaths, storage, results, loadResults: window.regularizationMixin.regLoadResults };
}

test('an earlier regularization build cannot replace a newer restored run', async () => {
  const { app, requests, storage } = regularizationRestoreHarness();
  const oldBuild = app.buildRegularizationForm();
  app.currentRoute = 'home';
  app.stopRegularizationWorkspace();
  app.currentRoute = 'regularization';
  const newBuild = app.buildRegularizationForm();
  requests[1].resolve([{ run_key: 'new', task_id: 'new-task', status: 'running' }]);
  await newBuild;
  requests[0].resolve([{ run_key: 'old', task_id: 'old-task', status: 'running' }]);
  await oldBuild;
  assert.equal(app.regRunKey, 'new');
  assert.equal(app.regSettings.source_dir, 'new-source');
  assert.equal(storage.get('anima-reg-run'), 'new');
  assert.equal(app.regRuns[0].run_key, 'new');
});

test('switching tabs during restore claims the active run and loads results once', async () => {
  const { app, requests, results } = regularizationRestoreHarness();
  const build = app.buildRegularizationForm(), inspect = app.regInspect();
  assert.equal(requests.length, 1);
  requests[0].resolve([{ run_key: 'active', task_id: 'job', status: 'running' }]);
  await Promise.all([build, inspect]);
  assert.equal(app.regRunKey, 'active');
  assert.equal(app.regTask.task_id, 'job');
  assert.deepEqual(results, ['loaded']);
});

test('a late inspect request cannot load results after leaving the workspace', async () => {
  const { app, requests, results } = regularizationRestoreHarness();
  app.regRunKey = 'active';
  const inspect = app.regInspect();
  app.currentRoute = 'home';
  app.stopRegularizationWorkspace();
  requests[0].resolve([{ run_key: 'active', task_id: 'job', status: 'running' }]);
  await inspect;
  assert.deepEqual(results, []);
});

test('re-entering an already-mounted regularization workspace keeps it visible without flashing loading state', async () => {
  const { app, requests } = regularizationRestoreHarness();
  const seenLoading = [];
  const finishedTokens = [];
  let loading = false;
  Object.defineProperty(app, 'regWorkspaceLoading', {
    get: () => loading,
    set(value) { loading = value; seenLoading.push(value); },
  });
  app.finishProgress = token => finishedTokens.push(token);

  const build = app.buildRegularizationForm(42);
  requests[0].resolve([]);
  await build;

  assert.deepEqual(seenLoading, [], 'mounted workspace must not toggle loading back to true');
  assert.deepEqual(finishedTokens, [42]);
});

test('re-entering a workspace whose initial mount finished in the background clears stale loading state', async () => {
  const { app, requests } = regularizationRestoreHarness();
  app.regWorkspaceLoading = true;
  const build = app.buildRegularizationForm(7);
  requests[0].resolve([]);
  await build;
  assert.equal(app.regWorkspaceLoading, false);
});

test('fetchWorkspaceTemplate caches successful downloads for preload reuse while evicting failures', async () => {
  let reads = 0;
  const { window } = loadFrontend('shared/utils', {
    window: {},
    fetch: async () => (++reads === 1 ? { ok: false } : { ok: true, text: async () => '<div>ok</div>' }),
  });
  assert.equal(await window.fetchWorkspaceTemplate('/tpl'), null);
  assert.equal(await window.fetchWorkspaceTemplate('/tpl'), '<div>ok</div>');
  assert.equal(await window.fetchWorkspaceTemplate('/tpl'), '<div>ok</div>');
  assert.equal(reads, 2);
});
