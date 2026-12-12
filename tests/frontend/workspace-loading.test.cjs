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
