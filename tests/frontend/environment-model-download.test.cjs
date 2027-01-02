const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins } = require('./helpers.cjs');

const TOTAL = 1000 * 1024 * 1024;

function createEnvApp(fetch = async () => ({ ok: true, json: async () => ({ files: [], dest_dir: 'models/' }) })) {
  const { window } = loadFrontend(['environment/core', 'environment/render'], { window: {}, fetch });
  const unsubscribed = [];
  let finished = 0;
  const app = composeMixins(window.environmentCoreMixin, window.environmentRenderMixin, {
    esc: v => String(v).replaceAll('<', '&lt;'),
    escapeAttr: v => String(v).replaceAll('"', '&quot;'),
    t: key => key,
    _envCardOpen: () => true,
    _refreshIconHtml: () => '',
    renderEnvironment() {},
    scheduleEnvironmentRender() {},
    startProgress() {},
    finishProgress() { finished++; },
    realtimeSubscribe() {},
    realtimeUnsubscribe: topic => unsubscribed.push(topic),
  });
  return { app, unsubscribed, getFinished: () => finished };
}

function statusTasks(tracked) {
  const { window } = loadFrontend('shared/backend-status', { window: {}, setTimeout, clearTimeout });
  const app = composeMixins(window.backendStatusMixin, {
    t: key => key, realtimeState: 'online', trainingActive: false, regularizationActive: false,
  });
  app.applyRealtimeBackendStatusSnapshot({ server_now: 100, tasks: { tracked } });
  return Object.fromEntries(app.backendStatusTasks.map(item => [item.key, item]));
}

test('99.6% downloading clamps to 99% across file, aggregate, and backend-status views', () => {
  const { app } = createEnvApp();
  const downloaded = Math.round(TOTAL * 0.996);
  app.animaModelBusy = true;
  app.animaModelStatus = [{ filename: 'anima.safetensors', group: 'Anima', exists: false, component_type: 'model' }];
  app.animaModelProgress = {
    group: 'Anima', filename: 'anima.safetensors', batch: ['anima.safetensors'],
    phase: 'downloading', downloaded, total: TOTAL, speed: 12.5, source: 'huggingface.co', file_index: 0, file_total: 1,
  };
  assert.equal(app._computeAnimaAggregate(app.animaModelProgress).pct, 99);
  assert.equal(app._computeAnimaAggregate({ file_index: 1, file_total: 2, downloaded, total: TOTAL, phase: 'downloading' }).pct, 99);
  assert.equal(app._computeAnimaAggregate({ file_index: 0, file_total: 1, downloaded: TOTAL, total: TOTAL, phase: 'done' }).pct, 100);

  const html = app._renderModelGroup(k => k, 'Anima');
  assert.match(html, /class="env-progress-pct">99%</);
  assert.doesNotMatch(html, /class="env-progress-pct">100%</);

  const tasks = statusTasks([{
    task_id: 'dl-99', kind: 'model-download', status: 'RUNNING',
    data: { progress: { filename: 'models/anima.safetensors', phase: 'downloading', downloaded, total: TOTAL, speed: 12.5 } },
  }]);
  assert.equal(tasks['dl-99'].pct, 99);
  assert.equal(tasks['dl-99'].pctText, '99%');
});

test('assembling (with/without byte progress) and retrying render distinct states cleanly', () => {
  const { app } = createEnvApp();
  app.animaModelBusy = true;
  app.animaModelStatus = [{ filename: 'krea.safetensors', group: 'Krea 2', exists: false, component_type: 'model' }];
  const base = { group: 'Krea 2', filename: 'krea.safetensors', batch: ['krea.safetensors'], downloaded: TOTAL, total: TOTAL };

  app.animaModelProgress = { ...base, phase: 'assembling', assembled: Math.round(TOTAL * 0.64), speed: 180.5 };
  let html = app._renderModelGroup(k => k, 'Krea 2');
  assert.match(html, /class="env-progress-pct">64%[\s\S]*class="env-progress-stage">animaModel\.assembling</);
  assert.match(html, /180\.5 MB\/s/);
  assert.doesNotMatch(html, /0\.0 MB\/s|·/);

  app.animaModelProgress = { ...base, phase: 'assembling', assembled: 0, speed: 0 };
  html = app._renderModelGroup(k => k, 'Krea 2');
  assert.match(html, /env-progress-indeterminate[\s\S]*class="env-progress-stage">animaModel\.assembling</);
  assert.doesNotMatch(html, /class="env-progress-pct">100%|0\.0 MB\/s/);

  app.animaModelProgress = { ...base, phase: 'retrying', source: 'hf-mirror.com' };
  html = app._renderModelGroup(k => k, 'Krea 2');
  assert.match(html, /env-progress-indeterminate[\s\S]*class="env-progress-stage">animaModel\.retrying</);
  assert.doesNotMatch(html, /class="env-progress-pct">/);

  const tasks = statusTasks([
    { task_id: 'asm-1', kind: 'model-download', status: 'RUNNING', data: { progress: { ...base, phase: 'assembling', assembled: Math.round(TOTAL * 0.64), speed: 180.5 } } },
    { task_id: 'asm-0', kind: 'model-download', status: 'RUNNING', data: { progress: { ...base, phase: 'assembling', assembled: 0, speed: 0 } } },
    { task_id: 'retry-1', kind: 'model-download', status: 'RUNNING', data: { progress: { ...base, phase: 'retrying', speed: 0 } } },
  ]);
  assert.equal(tasks['asm-1'].pct, 64);
  assert.equal(tasks['asm-1'].detailRight, 'environment.animaModel.assembling 180.5 MB/s');
  assert.equal(tasks['asm-0'].pct, null);
  assert.equal(tasks['asm-0'].detailRight, 'environment.animaModel.assembling');
  assert.equal(tasks['retry-1'].pct, null);
  assert.equal(tasks['retry-1'].detailRight, 'environment.animaModel.retrying');

  // Compact WS server.tracked_task payload (no batch/group) must preserve assembling pct and ring progress.
  const { window: bsWin } = loadFrontend('shared/backend-status', { window: {}, setTimeout, clearTimeout });
  const wsApp = composeMixins(bsWin.backendStatusMixin, {
    t: key => key, realtimeState: 'online', trainingActive: false, regularizationActive: false,
  });
  wsApp.handleRealtimeBackendStatusEvent({
    type: 'server.tracked_task',
    emitted_at: 100,
    payload: {
      task_id: 'asm-ws',
      kind: 'model-download',
      status: 'RUNNING',
      data: {
        progress: {
          filename: 'krea.safetensors',
          file_index: 0,
          file_total: 1,
          downloaded: TOTAL,
          assembled: Math.round(TOTAL * 0.64),
          total: TOTAL,
          speed: 180.5,
          phase: 'assembling',
        },
      },
    },
  });
  assert.equal(wsApp.backendStatusTasks[0].pct, 64);
  assert.equal(wsApp.backendStatusTasks[0].pctText, '64%');
  assert.equal(wsApp.backendPrimaryProgress, 64);
});

test('stale animaModelJobId survives unrelated partial resync and clears + refreshes on full snapshot reconnect', async () => {
  let refreshes = 0;
  const { app, unsubscribed, getFinished } = createEnvApp(async () => {
    refreshes++;
    return { ok: true, json: async () => ({ files: [{ filename: 'anima.safetensors', exists: true }], dest_dir: 'models/' }) };
  });
  app.animaModelBusy = true;
  app.animaModelJobId = 'dl-expired';
  app.animaModelProgress = { filename: 'anima.safetensors', phase: 'assembling', downloaded: 100, total: 100 };
  app._setEnvironmentRealtimeTask('animaModel', 'dl-expired');

  app.applyRealtimeEnvironmentSnapshot({ tasks: { tracked: [] } }, { topics: ['task:train-1'] });
  assert.equal(app.animaModelBusy, true);
  assert.equal(refreshes, 0);

  app.applyRealtimeEnvironmentSnapshot({ tasks: { tracked: [] } });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.animaModelBusy, false);
  assert.equal(app.animaModelJobId, null);
  assert.equal(app.animaModelProgress, null);
  assert.deepEqual(unsubscribed, ['task:dl-expired']);
  assert.equal(getFinished(), 1);
  assert.equal(refreshes, 1);
});

test('pip component installs render active mirror source, progress bar, and warning color for failover', () => {
  const { window } = loadFrontend(['environment/core', 'environment/render', 'environment/components-render'], { window: {} });
  const app = composeMixins(window.environmentCoreMixin, window.environmentRenderMixin, window.environmentComponentsRenderMixin, {
    esc: v => String(v).replaceAll('<', '&lt;'),
    escapeAttr: v => String(v).replaceAll('"', '&quot;'),
    t: key => key,
    _envCardOpen: () => true,
    _refreshIconHtml: () => '',
    _humanBytes: b => `${(b / 1048576).toFixed(1)} MB`,
  });

  app.xfBusy = true;
  app.xfInstallElapsed = 12;
  app.xfProgress = {
    stage: 'downloading', source: 'mirrors.nju.edu.cn',
    downloaded: 58 * 1048576, total: 85 * 1048576, speed: 12.4 * 1048576, pct: 68,
  };
  app.xfInstallLog = '! Retry / 切换源  mirrors.nju.edu.cn -> download.pytorch.org  (2/3)\nERROR: HTTPSConnectionPool RetryError max retries exceeded\n› PyTorch (cu130) / 源  mirrors.nju.edu.cn  12.4 MB/s\n✗ All PyPI sources are unreachable.';
  const html = app._renderXfRow(k => k);
  assert.match(html, /class="env-progress-pct">68%</);
  assert.match(html, /class="env-progress-source">mirrors\.nju\.edu\.cn</);
  assert.match(html, /class="env-log-line env-log-warn">! Retry \/ 切换源/);
  assert.match(html, /class="env-log-line env-log-err">ERROR: HTTPSConnectionPool RetryError/);
  assert.match(html, /class="env-log-line env-log-ok">› PyTorch/);
  assert.match(html, /class="env-log-line env-log-err">✗ All PyPI/);

  app.xfProgress = { stage: 'retrying', source: 'download.pytorch.org', attempt: 2, total_attempts: 3 };
  const retryHtml = app._renderXfRow(k => k);
  assert.match(retryHtml, /stageRetrying \(2\/3\)/);
  assert.match(retryHtml, /class="env-progress-source">download\.pytorch\.org</);
});

test('model rows render component subfolder dest_path and fallback to rel_path', () => {
  const { app } = createEnvApp();
  app.animaModelDestDir = 'models/';
  app.animaModelStatus = [
    {
      filename: 'anima-base-v1.0.safetensors',
      rel_path: 'diffusion_models/anima-base-v1.0.safetensors',
      dest_path: 'models/diffusion_models/anima-base-v1.0.safetensors',
      group: 'Anima',
      component_type: 'model',
      exists: false,
    },
    {
      filename: 'qwen_image_vae.safetensors',
      rel_path: 'vae/qwen_image_vae.safetensors',
      group: 'Anima',
      component_type: 'vae',
      exists: true,
      size_bytes: 1024,
    },
  ];
  const html = app._renderModelGroup(k => k, 'Anima');
  assert.match(html, /class="env-file-dest">models\/diffusion_models\/anima-base-v1\.0\.safetensors</);
  assert.match(html, /class="env-file-dest">models\/vae\/qwen_image_vae\.safetensors</);
});

test('components-render escapes repository attributes to prevent attribute injection', () => {
  const { window } = loadFrontend(['shared/utils', 'environment/components-render'], { window: {} });
  const env = composeMixins(window.utilsMixin, window.environmentComponentsRenderMixin);
  const details = env._renderCoreRepositoryDetails(k => k, { repo: 'org/repo" onmouseover="alert(1)', local_commit: 'abc1234' }, 'org/repo');
  assert.doesNotMatch(details, /onmouseover="alert/);
  assert.match(details, /https:\/\/github\.com\/org\/repo%22%20onmouseover%3D%22alert\(1\)/);
});
