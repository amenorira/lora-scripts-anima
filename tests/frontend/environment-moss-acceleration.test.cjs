const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins, deferred } = require('./helpers.cjs');

function application(fetch = async () => { throw new Error('Unexpected request'); }) {
  const context = loadFrontend(['environment/core', 'environment/render'], { window: {}, fetch });
  return Object.assign({}, context.window.environmentCoreMixin, context.window.environmentRenderMixin, {
    esc: value => String(value).replaceAll('<', '&lt;'),
    escapeAttr: value => String(value).replaceAll('"', '&quot;'),
    t: key => key,
    _envCardOpen: () => false,
    _refreshIconHtml: () => '',
    renderEnvironment() {}, scheduleEnvironmentRender() {}, startProgress() {}, finishProgress() {},
    realtimeSubscribe() {}, realtimeUnsubscribe() {},
  });
}

test('a MOSS status requested before or during a toggle cannot revert the change', async () => {
  for (const readFirst of [true, false]) {
    const read = deferred(), write = deferred();
    const app = application(url => url.endsWith('/enabled') ? write.promise : read.promise);
    const first = readFirst && app.mossAccelRefresh(true);
    const toggle = app.mossAccelSetEnabled(true);
    const pending = first || app.mossAccelRefresh(true);
    write.resolve({ok:true, json:async () => ({success:true, data:{enabled:true}})});
    await toggle;
    read.resolve({ok:true, json:async () => ({enabled:false})});
    await pending;
    assert.equal(app.mossAccelStatus.enabled, true);
  }
});

test('overview and component rows exclude unsupported packages but count bundled Triton', () => {
  const app = application();
  const T = key => key === 'overview.accelCount' ? '{count}/{total}' : key;
  const residual = {supported:false, installed:true, can_install:false, version:'3.7'};
  app.faStatus = {...residual, reason:'gpu_arch_unsupported'};
  app.xfStatus = {...residual, reason:'rocm_unsupported'};
  app.tritonStatus = {...residual, reason:'rocm_windows_unsupported'};
  app.mossAccelStatus = {installed:true, can_install:false, reason:'rocm_unsupported'};
  assert.match(app._renderOverview(T), /accelNoneApplicable/);
  assert.match(app._renderFaRow(T), /notApplicable/);
  assert.doesNotMatch(app._renderTritonRow(T), /env-row-version[^>]*>v3\.7/);
  app.tritonStatus = {...residual, supported:true, reason:'bundled_with_rocm'};
  assert.match(app._renderOverview(T), /1\/1/);
  app.faStatus = {supported:true, installed:false, can_install:true};
  assert.match(app._renderOverview(T), /1\/2/);
});

test('reconnect applies the tracked job completion and ignores an older job in the same slot', async () => {
  const app = application(async () => ({ ok: true, json: async () => ({ installed: true, enabled: true }) }));
  const unsubscribed = [];
  app.realtimeUnsubscribe = topic => unsubscribed.push(topic);
  const previous = { kind: 'moss-acceleration-install', task_id: 'old', status: 'FAILED', data: { error: 'Old failure' } };
  const active = { kind: 'moss-acceleration-install', task_id: 'job', status: 'RUNNING', data: { lines: 'Verifying CUDA' } };
  const apply = tracked => app.applyRealtimeEnvironmentSnapshot({ tasks: { tracked } });
  apply([active]);
  apply([previous, active]);
  assert.equal(app.mossAccelBusy, true);
  assert.deepEqual(unsubscribed, []);

  apply([previous, { ...active, status: 'FINISHED', data: { done: true } }]);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.mossAccelBusy, false);
  assert.equal(app.mossAccelInstallJobId, null);
  assert.equal(app.mossAccelStatus.enabled, true);
  assert.equal(app.mossAccelError, null);
  assert.deepEqual(unsubscribed, ['task:job']);
});

test('environment load runs in parallel, refreshes without waiting on dict update, and prevents reentry', async () => {
  const requested = [], pending = new Map();
  let immediate = false;
  const bodyFor = url => url.endsWith('/training/cores') ? { status: 'success', data: { engines: [] } }
    : url.endsWith('/anima-model/status') ? { files: [], dest_dir: 'models/' }
    : url.endsWith('/storage/space') ? { volumes: [] } : { installed: true, supported: true };
  const ctx = loadFrontend(['environment/loading', 'environment/core'], {
    window: { animaUrl: p => p }, document: { getElementById: () => ({}) },
    localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    fetch: url => {
      requested.push(url);
      if (immediate) return Promise.resolve({ ok: true, json: async () => bodyFor(url) });
      const d = deferred(); pending.set(url, d); return d.promise;
    },
  });
  const app = Object.assign(composeMixins(ctx.window.environmentCoreMixin), {
    currentRoute: 'environment', t: k => k, toast() {}, tagDictionaryInit() {},
    renderEnvironment() {}, scheduleEnvironmentRender() {}, finishProgress() {},
    loadSystemCapabilities: async () => ({ backend: 'cuda', capabilities: {} }),
    xfRefresh: async () => {}, faRefresh: async () => {}, tritonRefresh: async () => {}, mossAccelRefresh: async () => {},
  });
  const build = app.buildEnvironmentPage();
  assert.equal(requested.length, 8);
  await app._envRefreshAll(); // blocked while build is in flight
  for (const [url, d] of pending) d.resolve({ ok: true, json: async () => bodyFor(url) });
  await build;
  assert.equal(app.environmentLoading, false);

  immediate = true;
  const dictCheck = deferred();
  app.animaModelProgress = { phase: 'done' };
  app.tagDictionaryRefreshStatus = async () => ({ installed: true, status: 'ready' });
  app.tagDictionaryCheckUpdate = () => dictCheck.promise;
  await app._envRefreshAll();
  assert.equal(app.environmentLoading, false);
  assert.equal(app.animaModelProgress, null);
  dictCheck.resolve();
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
