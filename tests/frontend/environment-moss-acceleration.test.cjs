const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, deferred } = require('./helpers.cjs');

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
