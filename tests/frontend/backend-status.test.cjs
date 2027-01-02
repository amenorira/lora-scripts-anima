const { test } = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins, deferred } = require('./helpers.cjs');

function makeT() {
  return (key, _fallback, params) => {
    if (params && typeof params === 'object') {
      return key + ':' + JSON.stringify(params);
    }
    return key;
  };
}

test('backendConnectionMode handles local, remote origin, env flag, headless, WSL2, OS mismatch, and darwin detection', () => {
  const { window } = loadFrontend('shared/backend-status', {
    window: { isRemoteOrigin: () => false },
    navigator: { platform: 'Win32' },
    setTimeout,
    clearTimeout,
  });

  const app = composeMixins(window.backendStatusMixin, {
    t: makeT(),
    realtimeServerPlatform: 'win32',
    realtimeServerRemoteEnv: false,
    realtimeServerHeadless: false,
    realtimeServerWsl: false,
    localPickerAvailable: false,
  });
  assert.equal(app.backendConnectionMode, 'local');

  // OS mismatch (Windows browser -> Linux server via SSH -L)
  app.realtimeServerPlatform = 'linux';
  assert.equal(app.backendConnectionMode, 'remote');

  // WSL2 accessed via Windows localhost is treated as local (not false-positive OS mismatch)
  app.realtimeServerWsl = true;
  assert.equal(app.backendConnectionMode, 'local');

  // Explicit remote env flag still wins over WSL2
  app.realtimeServerRemoteEnv = true;
  assert.equal(app.backendConnectionMode, 'remote');

  // Headless Linux flag -> remote
  app.realtimeServerRemoteEnv = false;
  app.realtimeServerWsl = false;
  app.realtimeServerHeadless = true;
  const linuxBrowser = loadFrontend('shared/backend-status', {
    window: { isRemoteOrigin: () => false },
    navigator: { platform: 'Linux x86_64' },
    setTimeout,
    clearTimeout,
  });
  const linuxApp = composeMixins(linuxBrowser.window.backendStatusMixin, {
    t: makeT(),
    realtimeServerPlatform: 'linux',
    realtimeServerRemoteEnv: false,
    realtimeServerHeadless: true,
    realtimeServerWsl: false,
    localPickerAvailable: false,
  });
  assert.equal(linuxApp.backendConnectionMode, 'remote');

  // Local Linux desktop without native picker (localPickerAvailable: false) is still local when not headless
  linuxApp.realtimeServerHeadless = false;
  assert.equal(linuxApp.backendConnectionMode, 'local');

  // Darwin browser platform must NOT match 'win' inside 'darwin'
  const darwinBrowser = loadFrontend('shared/backend-status', {
    window: { isRemoteOrigin: () => false },
    navigator: { platform: 'Darwin' },
    setTimeout,
    clearTimeout,
  });
  const darwinApp = composeMixins(darwinBrowser.window.backendStatusMixin, {
    t: makeT(),
    realtimeServerPlatform: 'darwin',
    realtimeServerRemoteEnv: false,
    realtimeServerHeadless: false,
    realtimeServerWsl: false,
  });
  assert.equal(darwinApp.backendConnectionMode, 'local');
  darwinApp.realtimeServerPlatform = 'linux';
  assert.equal(darwinApp.backendConnectionMode, 'remote');

  // Remote origin (e.g. Colab proxy or cloud tunnel) wins even over WSL2
  const colab = loadFrontend('shared/backend-status', {
    window: { location: { protocol: 'https:', host: 'abc.colab.googleusercontent.com', hostname: 'abc.colab.googleusercontent.com', pathname: '/' } },
    navigator: { platform: 'Linux x86_64' },
    setTimeout,
    clearTimeout,
  });
  const colabApp = composeMixins(colab.window.backendStatusMixin, {
    t: makeT(),
    realtimeServerPlatform: 'linux',
    realtimeServerRemoteEnv: false,
    realtimeServerHeadless: false,
    realtimeServerWsl: true,
  });
  assert.equal(colabApp.backendConnectionMode, 'remote');
});

test('reference-counted subscriptions handle multiple owners, double-unsubscribe, legacy topics, pre-ready guard, and reconnect/restart', () => {
  const sent = [];
  const { window } = loadFrontend('shared/realtime', {
    window: {},
    WebSocket: { OPEN: 1 },
    setTimeout,
    clearTimeout,
  });
  const app = Object.assign({}, window.realtimeMixin, {
    realtimeReady: true,
    _realtimeTopics: new Set(),
    _realtimeTopicOwners: new Map(),
    _realtimeCursors: {},
    _sendRealtime(msg) { sent.push(msg); return true; },
  });

  app.realtimeSubscribe('server', 'backend-status');
  app.realtimeSubscribe('hardware');
  app.realtimeSubscribe('hardware', 'backend-status-popover');
  assert.equal(sent.length, 2);
  assert.deepEqual(sent.map(m => m.topics[0]), ['server', 'hardware']);

  // Double-unsubscribe of one owner must NOT remove the other owner
  app.realtimeUnsubscribe('hardware', 'backend-status-popover');
  app.realtimeUnsubscribe('hardware', 'backend-status-popover');
  assert.equal(sent.length, 2);
  assert.equal(app._realtimeTopics.has('hardware'), true);

  // Removing last owner unsubscribes once; repeated unsubscribe is a no-op
  app.realtimeUnsubscribe('hardware');
  app.realtimeUnsubscribe('hardware');
  assert.equal(sent.length, 3);
  assert.equal(sent[2].op, 'unsubscribe');
  assert.deepEqual(Array.from(sent[2].topics), ['hardware']);
  assert.equal(app._realtimeTopics.has('hardware'), false);

  // Legacy _realtimeTopics entry without _realtimeTopicOwners cannot be unsubscribed by non-default owner
  app._realtimeTopics.add('hardware');
  app.realtimeUnsubscribe('hardware', 'backend-status-popover');
  assert.equal(app._realtimeTopics.has('hardware'), true);
  assert.equal(sent.length, 3);

  // Pre-ready unsubscribe removes local topic without sending hello_required-triggering frame
  app.realtimeReady = false;
  app.realtimeUnsubscribe('hardware', 'default');
  assert.equal(app._realtimeTopics.has('hardware'), false);
  assert.equal(sent.length, 3);

  // Reconnect/restart retains 'server' and active popover 'hardware' subscriptions
  app.realtimeSubscribe('hardware', 'backend-status-popover');
  app.realtimeReady = true;
  app._sendRealtimeSubscriptions();
  assert.equal(sent.length, 4);
  assert.equal(sent[3].op, 'subscribe');
  assert.deepEqual(Array.from(sent[3].topics).sort(), ['hardware', 'server']);
});

test('RTT measurement handles ping_id matching, overlapping pings, inbound-chain delay, FIFO fallback, degraded state, stale pong, and instance change', async () => {
  let fakeNow = 1000;
  let fakePerfNow = 5000;
  const FakeDate = { now: () => fakeNow };
  const sent = [];
  let resyncArgs = null;
  const { window } = loadFrontend(['shared/realtime', 'shared/backend-status'], {
    window: {},
    Date: FakeDate,
    performance: { now: () => fakePerfNow },
    WebSocket: { OPEN: 1 },
    setTimeout,
    clearTimeout,
  });
  const socket = { readyState: 1 };
  const app = composeMixins(window.realtimeMixin, window.backendStatusMixin, {
    t: makeT(),
    realtimeSocket: socket,
    realtimeReady: true,
    realtimeState: 'online',
    realtimeInstanceId: 'srv-1',
    _realtimeLastMessageAt: 1000,
    _realtimeTiming: () => ({ degradedAgeMs: 5000, pingIntervalMs: 1000 }),
    _sendRealtime(msg) { sent.push(msg); return true; },
    async _handleRealtimeResync(msg) { resyncArgs = msg; return true; },
    setPreviewMediaPaused() {},
    toast() {},
    scheduleRender() {},
  });

  // Overlapping pings: ping #1 sent at 5000, ping #2 sent at 6000 (e.g. high RTT > interval or wake probe)
  assert.equal(app._sendRealtimePing(), true);
  assert.equal(sent[0].op, 'ping');
  const id1 = sent[0].ping_id;
  fakePerfNow = 6000;
  assert.equal(app._sendRealtimePing(), true);
  const id2 = sent[1].ping_id;
  assert.notEqual(id1, id2);

  // Pong #1 arrives at 6200 -> RTT must be 1200ms (not 200ms against ping #2!)
  // Simulate pong queued behind slow snapshot: receivedAt captured at 6200, processed at 9500
  const capturedAt = 6200;
  fakePerfNow = 9500;
  await app._handleRealtimeMessage({ op: 'pong', server_instance_id: 'srv-1', ping_id: id1 }, socket, capturedAt);
  assert.equal(app.realtimeRttMs, 1200);
  assert.equal(app.backendRttGrade, 'danger');
  assert.equal(app.backendSignalLitCount, 1);
  assert.equal(app.backendHeaderRttText, '1200 ms');

  // Stale/duplicate pong with already-consumed ping_id is ignored
  fakePerfNow = 9900;
  await app._handleRealtimeMessage({ op: 'pong', server_instance_id: 'srv-1', ping_id: id1 }, socket, 9900);
  assert.equal(app.realtimeRttMs, 1200);

  // Pong #2 arrives at 6180 -> 180ms (warn / 2 bars)
  await app._handleRealtimeMessage({ op: 'pong', server_instance_id: 'srv-1', ping_id: id2 }, socket, 6180);
  assert.equal(app.realtimeRttMs, 180);
  assert.equal(app.backendRttGrade, 'warn');
  assert.equal(app.backendSignalLitCount, 2);

  // FIFO fallback when server omits ping_id
  fakePerfNow = 7000;
  app._sendRealtimePing();
  fakePerfNow = 7004;
  await app._handleRealtimeMessage({ op: 'pong', server_instance_id: 'srv-1' }, socket, 7004);
  assert.equal(app.realtimeRttMs, 4);
  assert.equal(app.backendRttGrade, 'ok');
  assert.equal(app.backendSignalLitCount, 3);
  assert.equal(app.backendHeaderRttText, '4 ms');

  // Transition to degraded clears stale RTT and shows '--' with neutral grade (while keeping pending pings)
  fakePerfNow = 8000;
  app._sendRealtimePing();
  const idDegraded = sent[sent.length - 1].ping_id;
  app._setRealtimeState('degraded');
  assert.equal(app.realtimeRttMs, null);
  assert.equal(app.backendRttGrade, '');
  assert.equal(app.backendSignalLitCount, 0);
  assert.equal(app.backendHeaderRttText, '--');

  // Online before first pong also uses neutral grade '' (not red 'offline')
  app.realtimeState = 'online';
  app.realtimeRttMs = null;
  assert.equal(app.backendRttGrade, '');
  assert.equal(app.backendSignalLitCount, 0);
  assert.equal(app.backendHeaderRttText, '--');

  // True offline state keeps 'offline' grade and formats compact elapsed time when disconnectedAt is set
  app.realtimeState = 'offline';
  const prevFakeNow = fakeNow;
  fakeNow = 1000000;
  app.backendDisconnectedAt = fakeNow - 758000; // 12m 38s ago
  assert.equal(app.backendRttGrade, 'offline');
  assert.equal(app.backendSignalLitCount, 0);
  assert.equal(app.backendHeaderRttText, '12m 38s');
  app.backendDisconnectedAt = null;
  app.backendDisconnectedDuration = '';
  assert.equal(app.backendHeaderRttText, 'common.backendReconnecting');
  fakeNow = prevFakeNow;

  // Restore degraded -> delayed pong finally arrives -> records real high RTT and recovers online
  app.realtimeState = 'degraded';
  fakeNow = 10500;
  app._realtimeLastMessageAt = 10500;
  await app._handleRealtimeMessage({ op: 'pong', server_instance_id: 'srv-1', ping_id: idDegraded }, socket, 10500);
  assert.equal(app.realtimeRttMs, 2500);
  assert.equal(app.realtimeState, 'online');

  // Pong with changed server_instance_id triggers resync and does NOT update RTT
  fakePerfNow = 11000;
  app._sendRealtimePing();
  await app._handleRealtimeMessage({ op: 'pong', server_instance_id: 'srv-2', ping_id: sent[sent.length - 1].ping_id }, socket, 11005);
  assert.equal(resyncArgs?.reason, 'server_instance_changed');
  assert.equal(app.realtimeRttMs, 2500);

  // Pre-ready ping does not enqueue RTT tracking
  app.realtimeReady = false;
  app._sendRealtimePing();
  assert.equal(app._realtimePendingPings.length, 0);
});

test('backendStatusTasks formats all 6 task kinds, unknown kind, training priority, and edge cases accurately', () => {
  let fakeNow = 100000;
  const FakeDate = { now: () => fakeNow };
  const timers = [];
  const { window } = loadFrontend('shared/backend-status', {
    window: {},
    Date: FakeDate,
    setTimeout(fn, ms) { timers.push({ fn, ms }); return timers.length; },
    clearTimeout() {},
  });
  const app = composeMixins(window.backendStatusMixin, {
    t: makeT(),
    realtimeState: 'online',
    trainingActive: false,
    regularizationActive: false,
    liveTaskId: 'train-2',
    controlTask: 'train-2',
    controlState: null,
    monitorData: null,
  });

  // Idle state
  assert.equal(app.backendStatusTasks.length, 0);
  assert.equal(app.backendActiveTaskCount, 0);
  assert.equal(app.backendPrimaryProgress, 0);
  assert.equal(app.backendStatusTriggerClass.connected, true);

  // Active training: monitorData ahead of HTTP-polled controlState -> uses fresher monitorData
  app.trainingActive = true;
  app.controlState = { state: 'running', progress: { step: 1500, total_steps: 3000, percent: 50, eta: '10:00', loss: 0.0842 } };
  app.monitorData = { step: 1560, total_steps: 3000, percent: 52, eta: '09:30', loss: 0.0811 };
  let items = app.backendStatusTasks;
  assert.equal(items[0].stepText, '1560/3000');
  assert.equal(items[0].pct, 52);
  assert.equal(items[0].etaText, '09:30');
  assert.equal(items[0].lossText, '0.0811');

  // Empty-string loss/percent must not coerce to 0; initial total_steps=0 yields pct=null
  app.controlState = null;
  app.monitorData = { step: 0, total_steps: 0, percent: '', loss: '' };
  items = app.backendStatusTasks;
  assert.equal(items[0].pct, null);
  assert.equal(items[0].stepText, '--');
  assert.equal(items[0].lossText, '--');

  // Paused training uses owned controlState only
  app.controlState = { state: 'paused', progress: { step: 1500, total_steps: 3000, percent: 50, eta: '10:00', loss: 0.0842 } };
  app.monitorData = null;
  assert.equal(app.backendStatusTriggerClass.paused, true);
  assert.equal(app.backendStatusLabel, 'control.paused');
  assert.equal(app.backendStatusTasks[0].etaText, 'control.paused');

  // Stale controlTask for a different task must be ignored
  app.controlTask = 'train-1';
  assert.equal(app.backendStatusTriggerClass.paused, false);
  assert.equal(app.backendStatusLabel, 'common.backendStatusTraining');
  assert.equal(app.backendPopoverTitle, 'common.trainingInProgress');
  app.controlTask = 'train-2';
  app.controlState.state = 'running';

  // Snapshot with all remaining task kinds using real backend payload shapes
  app.applyRealtimeBackendStatusSnapshot({
    server_now: 100, // 100s == fakeNow
    tasks: {
      tracked: [
        {
          task_id: 'dl-1',
          kind: 'model-download',
          status: 'RUNNING',
          // Real downloader.py emits speed in MB/s!
          data: { progress: { filename: 'models/qwen_3_06b.safetensors', file_index: 0, file_total: 2, downloaded: 50, total: 100, speed: 42.36 } },
        },
        {
          task_id: 'dl-connecting',
          kind: 'model-download',
          status: 'CREATED',
          data: { progress: { filename: 'models/vae.safetensors', total: 0, downloaded: 0, speed: 0.5 } },
        },
        {
          task_id: 'reg-1',
          kind: 'regularization',
          status: 'RUNNING',
          data: { completed: 2, excluded: 1, total: 10, step: 10, steps: 20 },
        },
        {
          task_id: 'tag-1',
          kind: 'tagger',
          status: 'RUNNING',
          data: { current: 25, total: 100, model_id: 'wd-eva02-v3' },
        },
        {
          task_id: 'tag-legacy',
          kind: 'tagger',
          status: 'RUNNING',
          data: { current: 1, total: 4 },
        },
        {
          task_id: 'rs-analyze',
          kind: 'lora_resize_analyze',
          status: 'RUNNING',
          data: { model_path: 'output/lora_a.safetensors', progress: { current: 3, total: 10 } },
        },
        {
          task_id: 'rs-done',
          kind: 'lora_resize_execute',
          status: 'FINISHED',
          terminal_at: 90,
          data: { model_path: 'output/lora_src.safetensors', result: { save_to: 'output/char_rank32.safetensors' } },
        },
        {
          task_id: 'rs-old',
          kind: 'lora_resize_execute',
          status: 'FINISHED',
          terminal_at: 1, // expired (>90s ago)
          data: { model_path: 'output/old.safetensors' },
        },
        {
          task_id: 'fa-dl',
          kind: 'flash-attn-install',
          status: 'RUNNING',
          data: { progress: { stage: 'downloading', downloaded: 25, total: 100, speed: 10 * 1024 * 1024 } },
        },
        {
          task_id: 'moss-inst',
          kind: 'moss-acceleration-install',
          status: 'RUNNING',
          // Old downloaded===total persists during 'installing'; must NOT show 100%
          data: { progress: { stage: 'installing', downloaded: 100, total: 100 } },
        },
        {
          task_id: 'custom-1',
          kind: 'custom-kind',
          status: 'RUNNING',
          data: {},
        },
      ],
    },
  });

  const byKey = Object.fromEntries(app.backendStatusTasks.map(item => [item.key, item]));
  assert.equal(byKey['rs-old'], undefined);

  assert.equal(byKey['dl-1'].pct, 25); // (0*100 + 50) / 2
  assert.equal(byKey['dl-1'].detailLeft, 'qwen_3_06b.safetensors');
  assert.equal(byKey['dl-1'].detailRight, '42.4 MB/s');

  assert.equal(byKey['dl-connecting'].pct, null);
  assert.equal(byKey['dl-connecting'].detailRight, '512 KB/s');

  assert.equal(byKey['reg-1'].pct, 35); // (2 + 1 + 0.5) / 10 = 35%
  assert.equal(byKey['reg-1'].detailLeft, '3 / 10');
  assert.equal(byKey['reg-1'].detailRight, 'common.backendTaskGenerating');

  assert.equal(byKey['tag-1'].pct, 25);
  assert.equal(byKey['tag-1'].detailLeft, 'wd-eva02-v3');
  assert.equal(byKey['tag-1'].detailRight, '25 / 100');
  assert.equal(byKey['tag-1'].detailLeftMono, false);
  assert.equal(byKey['tag-1'].detailRightMono, true);
  assert.equal(byKey['tag-legacy'].detailLeft, '1 / 4');
  assert.equal(byKey['tag-legacy'].detailRight, 'common.backendTaskProcessing');

  assert.equal(byKey['rs-analyze'].pct, 30);
  assert.equal(byKey['rs-analyze'].detailLeft, 'lora_a.safetensors');

  assert.equal(byKey['rs-done'].done, true);
  assert.equal(byKey['rs-done'].detailLeft, 'char_rank32.safetensors');
  assert.equal(byKey['rs-done'].detailRight, 'common.backendTaskJustFinished');

  assert.equal(byKey['fa-dl'].pct, 25);
  assert.equal(byKey['fa-dl'].detailLeft, 'FlashAttention');
  assert.equal(byKey['fa-dl'].detailRight, '10.0 MB/s');

  assert.equal(byKey['moss-inst'].pct, null);
  assert.equal(byKey['moss-inst'].detailLeft, 'MOSS Acceleration');
  assert.equal(byKey['moss-inst'].detailRight, 'common.backendTaskInstalling');

  assert.equal(byKey['custom-1'].title, 'custom-kind');
  assert.equal(byKey['custom-1'].detailRight, 'common.backendTaskProcessing');

  // Training progress takes priority in ring progress
  assert.equal(app.backendPrimaryProgress, 50);
  assert.ok(Math.abs(app.backendRingDashoffset - Math.PI * 9) < 0.01);

  // Multi-task popover title when not training
  app.trainingActive = false;
  assert.equal(app.backendActiveTaskCount, 9);
  assert.equal(app.backendPopoverTitle, 'common.backendTaskInProgress');
  assert.equal(app.backendTasksSectionMeta, 'common.backendTasksRunning:{"n":9}');

  // Regularization active fallback without tracked entry keeps label & active count consistent
  app.backendTrackedTasks = {};
  app.regularizationActive = true;
  assert.equal(app.backendActiveTaskCount, 1);
  assert.equal(app.backendStatusLabel, 'common.backendStatusRegularization');
  assert.equal(app.backendPopoverTitle, 'common.regularizationInProgress');
  assert.equal(app.backendStatusTriggerClass.training, true);
  assert.equal(app.backendStatusTasks.length, 1);

  // Single tracked task uses compact sidebar label while preserving full popover title
  app.regularizationActive = false;
  for (const [kind, shortKey, fullKey] of [
    ['model-download', 'common.backendStatusModelDownload', 'common.backendTaskModelDownload'],
    ['regularization', 'common.backendStatusRegularization', 'common.backendTaskRegularization'],
    ['tagger', 'common.backendStatusTagger', 'common.backendTaskTagger'],
    ['lora_resize_analyze', 'common.backendStatusLoraResize', 'common.backendTaskLoraResize'],
    ['lora_resize_execute', 'common.backendStatusLoraResize', 'common.backendTaskLoraResize'],
    ['flash-attn-install', 'common.backendStatusEnvInstall', 'common.backendTaskEnvInstall'],
    ['custom-kind', 'custom-kind', 'custom-kind'],
  ]) {
    app.backendTrackedTasks = {
      t1: { taskId: 't1', kind, status: 'RUNNING', data: {} },
    };
    assert.equal(app.backendStatusLabel, shortKey);
    assert.equal(app.backendPopoverTitle, fullKey);
  }

  // Only FINISHED tracked tasks fall back to connected label & title
  app.backendTrackedTasks = {
    done1: { taskId: 'done1', kind: 'model-download', status: 'FINISHED', data: {} },
  };
  assert.equal(app.backendStatusLabel, 'common.backendStatusConnected');
  assert.equal(app.backendPopoverTitle, 'common.backendConnected');

  // Idle / delayed / connecting / offline compact sidebar labels vs full popover titles
  app.backendTrackedTasks = {};
  assert.equal(app.backendStatusLabel, 'common.backendStatusConnected');
  assert.equal(app.backendPopoverTitle, 'common.backendConnected');
  app.realtimeState = 'degraded';
  assert.equal(app.backendStatusLabel, 'common.backendStatusDelayed');
  assert.equal(app.backendPopoverTitle, 'common.backendDelayed');
  app.realtimeState = 'connecting';
  assert.equal(app.backendStatusLabel, 'common.backendStatusDelayed');
  assert.equal(app.backendPopoverTitle, 'common.backendDelayed');
  app.realtimeState = 'offline';
  assert.equal(app.backendStatusLabel, 'common.backendStatusDisconnected');
  assert.equal(app.backendPopoverTitle, 'common.backendDisconnected');
});

test('handleRealtimeBackendStatusEvent ignores task.* replay, handles clock skew & CANCELLED, cleans up on timer, and clears stale training completion', () => {
  let fakeNow = 1000000;
  const FakeDate = { now: () => fakeNow };
  const scheduled = [];
  let cleared = 0;
  const { window } = loadFrontend('shared/backend-status', {
    window: {},
    Date: FakeDate,
    setTimeout(fn, ms) {
      const id = scheduled.length + 1;
      scheduled.push({ id, fn, ms, active: true });
      return id;
    },
    clearTimeout(id) {
      const item = scheduled.find(t => t.id === id);
      if (item) { item.active = false; cleared++; }
    },
  });
  const app = composeMixins(window.backendStatusMixin, {
    t: makeT(),
    realtimeState: 'online',
    trainingActive: false,
    regularizationActive: false,
  });

  // Replayed task.status / task.progress must be ignored (no zombie resurrection!)
  app.handleRealtimeBackendStatusEvent({
    type: 'task.status',
    payload: { task_id: 'old-tag', kind: 'tagger', status: 'FINISHED', data: { current: 5, total: 5 } },
  });
  assert.equal(Object.keys(app.backendTrackedTasks).length, 0);

  // server.tracked_task with kind=training is ignored
  app.handleRealtimeBackendStatusEvent({
    type: 'server.tracked_task',
    emitted_at: 1000,
    payload: { task_id: 'tr-1', kind: 'training', status: 'RUNNING', data: {} },
  });
  assert.equal(Object.keys(app.backendTrackedTasks).length, 0);

  // Clock skew: server is 5 minutes behind browser (server time = 700s, browser = 1000s)
  // Task finished 10s ago on server (terminal_at = 690, emitted_at = 700) -> MUST be kept!
  app.handleRealtimeBackendStatusEvent({
    type: 'server.tracked_task',
    emitted_at: 700,
    payload: { task_id: 'skew-keep', kind: 'tagger', status: 'FINISHED', terminal_at: 690, data: { current: 10, total: 10 } },
  });
  assert.ok(app.backendTrackedTasks['skew-keep']);

  // Server 5 minutes ahead of browser (server time = 1300s): task finished 120s ago (1180) -> MUST be dropped!
  app.handleRealtimeBackendStatusEvent({
    type: 'server.tracked_task',
    emitted_at: 1300,
    payload: { task_id: 'skew-drop', kind: 'tagger', status: 'FINISHED', terminal_at: 1180, data: { current: 10, total: 10 } },
  });
  assert.equal(app.backendTrackedTasks['skew-drop'], undefined);

  // CANCELLED / FAILED / TERMINATED / STOPPED remove active task
  app.handleRealtimeBackendStatusEvent({
    type: 'server.tracked_task',
    emitted_at: 1000,
    payload: { task_id: 'job-1', kind: 'xformers-install', status: 'RUNNING', data: {} },
  });
  assert.ok(app.backendTrackedTasks['job-1']);
  app.handleRealtimeBackendStatusEvent({
    type: 'server.tracked_task',
    emitted_at: 1001,
    payload: { task_id: 'job-1', kind: 'xformers-install', status: 'CANCELLED', data: {} },
  });
  assert.equal(app.backendTrackedTasks['job-1'], undefined);

  // Timer callback prunes expired item automatically
  const activeTimer = scheduled.find(t => t.active);
  assert.ok(activeTimer);
  assert.ok(activeTimer.ms >= 80000 && activeTimer.ms <= 81000);
  fakeNow += 81000;
  activeTimer.fn();
  assert.equal(app.backendTrackedTasks['skew-keep'], undefined);

  // Recent training completion is cleared when a new training starts or fails
  app.recordRecentTrainingCompletion();
  assert.equal(app.backendStatusTasks.length, 1);
  assert.equal(app.backendStatusTasks[0].key, 'training:recent-done');
  assert.equal(app.backendStatusTasks[0].pct, null);
  app.clearRecentTrainingCompletion();
  assert.equal(app.backendStatusTasks.length, 0);

  // Server restart resets tracked tasks, recent completion, and cancels timers
  app.recordRecentTrainingCompletion();
  app.backendTrackedTasks = { x: { taskId: 'x', kind: 'tagger', status: 'RUNNING', data: {}, terminalAtMs: null } };
  const beforeClear = cleared;
  app.resetRealtimeBackendStatusState();
  assert.equal(Object.keys(app.backendTrackedTasks).length, 0);
  assert.equal(app._backendRecentTrainingDone, null);
  assert.ok(cleared > beforeClear);
});

test('popover lifecycle handles native beforetoggle/toggle, hardware fetch deduplication/guards, and fallback listeners', async () => {
  let fakeNow = 50000;
  const FakeDate = { now: () => fakeNow };
  const timers = [];
  const docListeners = new Map();
  const popoverListeners = new Map();
  const triggerListeners = new Map();
  const insidePopoverTarget = { id: 'inside-popover' };
  const insideTriggerTarget = { id: 'inside-trigger' };
  const popoverEl = {
    addEventListener(type, fn) {
      const list = popoverListeners.get(type) || [];
      list.push(fn);
      popoverListeners.set(type, list);
    },
    contains: (node) => node === insidePopoverTarget,
  };
  const triggerEl = {
    addEventListener(type, fn) { triggerListeners.set(type, fn); },
    contains: (node) => node === insideTriggerTarget,
  };
  const fakeDocument = {
    getElementById(id) {
      if (id === 'backendStatusPopover') return popoverEl;
      if (id === 'backendStatusBtn') return triggerEl;
      return null;
    },
    addEventListener(type, fn) {
      const list = docListeners.get(type) || [];
      list.push(fn);
      docListeners.set(type, list);
    },
    removeEventListener(type, fn) {
      const list = docListeners.get(type) || [];
      docListeners.set(type, list.filter(x => x !== fn));
    },
  };

  let fetchCalls = 0;
  let currentFetchDeferred = deferred();
  const FakeHTMLElement = function () {};
  FakeHTMLElement.prototype = { popover: null, showPopover() {} };

  const { window } = loadFrontend('shared/backend-status', {
    window: {},
    Date: FakeDate,
    HTMLElement: FakeHTMLElement,
    document: fakeDocument,
    fetch: () => { fetchCalls++; return currentFetchDeferred.promise; },
    setTimeout(fn, ms) { const entry = { id: timers.length + 1, fn, ms, active: true }; timers.push(entry); return entry.id; },
    clearTimeout(id) { const t = timers.find(x => x.id === id); if (t) t.active = false; },
  });

  const subs = [];
  const unsubs = [];
  const hwApplied = [];
  const app = composeMixins(window.backendStatusMixin, {
    t: makeT(),
    realtimeState: 'online',
    realtimeInstanceId: 'srv-1',
    gpuInfo: null,
    _hardwareSampledAt: 0,
    _hardwareReceived: false,
    realtimeSubscribe(topic, owner) { subs.push([topic, owner]); },
    realtimeUnsubscribe(topic, owner) { unsubs.push([topic, owner]); },
    handleRealtimeHardware(hw) {
      hwApplied.push(hw);
      this.gpuInfo = hw.gpu || null;
      this._hardwareSampledAt = fakeNow;
      this._hardwareReceived = true;
    },
  });

  app.backendTrackedTasks = {
    expired: { taskId: 'expired', kind: 'tagger', status: 'FINISHED', data: {}, terminalAtMs: fakeNow - 120000 },
    fresh: { taskId: 'fresh', kind: 'tagger', status: 'FINISHED', data: {}, terminalAtMs: fakeNow - 1000 },
  };
  app.initBackendStatusPopover();
  app.initBackendStatusPopover(); // idempotent binding
  assert.equal(app._backendPopoverNativeSupported, true);
  assert.equal(triggerListeners.size, 0);
  assert.equal((popoverListeners.get('beforetoggle') || []).length, 1);
  assert.equal((popoverListeners.get('toggle') || []).length, 1);

  // Native beforetoggle prunes expired tasks before toggle without fetching hardware
  popoverListeners.get('beforetoggle')[0]({ newState: 'open' });
  assert.equal(app.backendTrackedTasks.expired, undefined);
  assert.ok(app.backendTrackedTasks.fresh);
  assert.equal(app.backendStatusPopoverOpen, false);
  assert.equal(fetchCalls, 0);

  // Native toggle open subscribes hardware and triggers a single stale fetch
  popoverListeners.get('toggle')[0]({ newState: 'open' });
  assert.equal(app.backendStatusPopoverOpen, true);
  assert.equal(app.backendStatusPopoverFallbackOpen, false); // NEVER set .is-open on native popover
  assert.deepEqual(subs, [['hardware', 'backend-status-popover']]);
  assert.equal(fetchCalls, 1);

  // Concurrent fetch is deduplicated
  const inflight = app._fetchBackendStatusHardwareOnce();
  assert.equal(fetchCalls, 1);

  // Resolve hardware fetch with CPU-only (gpu: null) -> subsequent reopens must NOT spam fetch
  currentFetchDeferred.resolve({ ok: true, json: async () => ({ status: 'success', data: { server_instance_id: 'srv-1', hardware: { gpu: null, system: {} } } }) });
  await inflight;
  assert.equal(hwApplied.length, 1);

  // Native close unsubscribes hardware without scheduling any unmount timer
  popoverListeners.get('beforetoggle')[0]({ newState: 'closed' });
  popoverListeners.get('toggle')[0]({ newState: 'closed' });
  assert.equal(app.backendStatusPopoverOpen, false);
  assert.deepEqual(unsubs, [['hardware', 'backend-status-popover']]);
  assert.equal(timers.length, 0);

  // Reopen after stale window on confirmed CPU-only host does not refetch
  fakeNow += 10000;
  popoverListeners.get('beforetoggle')[0]({ newState: 'open' });
  popoverListeners.get('toggle')[0]({ newState: 'open' });
  assert.equal(fetchCalls, 1);
  popoverListeners.get('toggle')[0]({ newState: 'closed' });

  // Hardware response arriving after popover closed is ignored
  app._hardwareReceived = false;
  app._hardwareSampledAt = 0;
  currentFetchDeferred = deferred();
  popoverListeners.get('toggle')[0]({ newState: 'open' });
  assert.equal(fetchCalls, 2);
  const lateFetch = app._backendHardwareFetchInFlight;
  popoverListeners.get('toggle')[0]({ newState: 'closed' });
  currentFetchDeferred.resolve({
    ok: true,
    json: async () => ({
      status: 'success',
      data: { server_instance_id: 'srv-1', hardware: { gpu: { name: 'RTX 4090' }, system: {} } },
    }),
  });
  await lateFetch;
  assert.equal(hwApplied.length, 1);
  assert.equal(app.gpuInfo, null);

  // Fallback mode (browser without Popover API): click, Escape, outside click clean up listeners
  const fb = loadFrontend('shared/backend-status', {
    window: {},
    Date: FakeDate,
    document: fakeDocument,
    setTimeout(fn, ms) { const entry = { id: timers.length + 1, fn, ms, active: true }; timers.push(entry); return entry.id; },
    clearTimeout(id) { const t = timers.find(x => x.id === id); if (t) t.active = false; },
  });
  const fbSubs = [];
  const fbUnsubs = [];
  const fbApp = composeMixins(fb.window.backendStatusMixin, {
    t: makeT(),
    realtimeState: 'online',
    realtimeSubscribe(topic, owner) { fbSubs.push([topic, owner]); },
    realtimeUnsubscribe(topic, owner) { fbUnsubs.push([topic, owner]); },
  });
  fbApp.backendTrackedTasks = {
    expired: { taskId: 'expired', kind: 'tagger', status: 'FINISHED', data: {}, terminalAtMs: fakeNow - 120000 },
  };
  fbApp.initBackendStatusPopover();
  assert.equal(fbApp._backendPopoverNativeSupported, false);
  fbApp.onBackendStatusTriggerClick({ stopPropagation() {} });
  assert.equal(fbApp.backendStatusPopoverOpen, true);
  assert.equal(fbApp.backendStatusPopoverFallbackOpen, true);
  assert.equal(fbApp.backendTrackedTasks.expired, undefined);
  assert.deepEqual(fbSubs, [['hardware', 'backend-status-popover']]);
  assert.equal((docListeners.get('click') || []).length, 1);
  assert.equal((docListeners.get('keydown') || []).length, 1);

  // Clicking inside popover or trigger keeps fallback popover open
  docListeners.get('click')[0]({ target: insidePopoverTarget });
  docListeners.get('click')[0]({ target: insideTriggerTarget });
  assert.equal(fbApp.backendStatusPopoverOpen, true);

  // Escape closes, unsubscribes, and detaches both document listeners
  docListeners.get('keydown')[0]({ key: 'Escape' });
  assert.equal(fbApp.backendStatusPopoverOpen, false);
  assert.equal(fbApp.backendStatusPopoverFallbackOpen, false);
  assert.deepEqual(fbUnsubs, [['hardware', 'backend-status-popover']]);
  assert.equal((docListeners.get('click') || []).length, 0);
  assert.equal((docListeners.get('keydown') || []).length, 0);

  // Reopen and verify outside click closes and detaches listeners
  fbApp.onBackendStatusTriggerClick({ stopPropagation() {} });
  assert.equal(fbApp.backendStatusPopoverOpen, true);
  docListeners.get('click')[0]({ target: {} });
  assert.equal(fbApp.backendStatusPopoverOpen, false);
  assert.equal((docListeners.get('click') || []).length, 0);
  assert.equal((docListeners.get('keydown') || []).length, 0);
});

test('backendStatusGpu handles multi-GPU labels, single GPU, negative indices, null/empty payloads, and empty-string fields', () => {
  const { window } = loadFrontend('shared/backend-status', {
    window: {},
    setTimeout,
    clearTimeout,
  });
  const app = composeMixins(window.backendStatusMixin, {
    t: makeT(),
    selectedGpuIndex: 1,
    gpuInfo: null,
  });

  // Null / empty / invalid shapes return null
  assert.equal(app.backendStatusGpu, null);
  app.gpuInfo = {};
  assert.equal(app.backendStatusGpu, null);
  app.gpuInfo = { gpus: [] };
  assert.equal(app.backendStatusGpu, null);
  app.gpuInfo = { gpus: [null, {}] };
  assert.equal(app.backendStatusGpu, null);

  // Multi-GPU selects matching index and prefixes 'GPU <index>: '
  app.gpuInfo = {
    gpus: [
      { index: 0, name: 'RTX 4090', vram_used_mb: 16384, vram_total_mb: 24576, gpu_load_pct: 95, temperature_c: 74, power_w: 320 },
      { index: 1, name: 'RTX 3090', vram_used_mb: 22528, vram_total_mb: 24576, gpu_load_pct: 88, temperature_c: 86, power_w: 300.4 },
    ],
  };
  let gpu = app.backendStatusGpu;
  assert.equal(gpu.name, 'GPU 1: RTX 3090');
  assert.equal(gpu.shortLabel, 'GPU 1');
  assert.equal(gpu.vramPct, 92);
  assert.equal(gpu.vramPctText, '92%');
  assert.equal(gpu.vramGrade, 'danger');
  assert.equal(gpu.temp, 86);
  assert.equal(gpu.tempText, '86°');
  assert.equal(gpu.tempGrade, 'danger');
  assert.equal(gpu.power, 300);
  assert.equal(gpu.powerText, '300W');
  assert.equal(gpu.loadPctText, '88%');
  assert.equal(gpu.hasMeta, true);
  assert.equal(gpu.hasMeters, true);

  // Unmatched selectedGpuIndex falls back to first valid GPU; null index gets negative fallback without 'GPU -1:' prefix
  app.selectedGpuIndex = 99;
  app.gpuInfo = {
    gpus: [
      null,
      { index: null, name: 'AMD RX 7900 XTX', vram_used_mb: 8192, vram_total_mb: 24576, gpu_load_pct: '', temperature_c: '', power_w: null },
      { index: 0, name: 'RTX 4090', vram_used_mb: 1024, vram_total_mb: 24576, gpu_load_pct: 10 },
    ],
  };
  gpu = app.backendStatusGpu;
  assert.equal(gpu.name, 'AMD RX 7900 XTX');
  assert.equal(gpu.shortLabel, 'GPU');
  assert.equal(gpu.hasLoad, false);
  assert.equal(gpu.loadPctText, '');
  assert.equal(gpu.temp, null);
  assert.equal(gpu.tempText, '');
  assert.equal(gpu.power, null);
  assert.equal(gpu.powerText, '');
  assert.equal(gpu.hasMeta, true);
  assert.equal(gpu.hasVram, true);
  assert.equal(gpu.hasMeters, true);

  // Single GPU has unprefixed name and shortLabel 'GPU'
  app.gpuInfo = {
    gpus: [{ index: 0, name: 'RTX 4090', vram_used_mb: 4096, vram_total_mb: 24576, gpu_load_pct: 40 }],
  };
  gpu = app.backendStatusGpu;
  assert.equal(gpu.name, 'RTX 4090');
  assert.equal(gpu.shortLabel, 'GPU');
  assert.equal(gpu.vramGrade, 'ok');
});

test('realtime skips freshness check when hidden and clears disconnectedTimer on auth expiry', () => {
  const cleared = [];
  const doc = { hidden: true, baseURI: 'http://127.0.0.1:12333/' };
  const { window } = loadFrontend(['shared/realtime'], {
    window: { location: { protocol: 'http:', host: '127.0.0.1:12333', hostname: '127.0.0.1', pathname: '/' } },
    document: doc,
    URL,
    WebSocket: { OPEN: 1, CONNECTING: 0 },
    clearInterval: id => cleared.push(id),
    clearTimeout() {},
  });
  let stateChanged = 0;
  const app = composeMixins(window.realtimeMixin, {
    realtimeReady: true,
    _realtimeAuthBlocked: false,
    _realtimeLastMessageAt: 0,
    _disconnectedTimer: 77,
    _setRealtimeState() { stateChanged++; },
    _stopRealtimePing() {},
    setPreviewMediaPaused() {},
    toast() {},
    t: k => k,
  });
  app._checkRealtimeFreshness();
  assert.equal(stateChanged, 0);
  app._handleRealtimeAuthRequired();
  assert.ok(cleared.includes(77));
  assert.equal(app._disconnectedTimer, null);
});

test('formatBytes modes and syncRealtimeTopic owner forwarding behave consistently', () => {
  const { window } = loadFrontend(['shared/utils']);
  assert.equal(window.formatBytes(-5, { mode: 'fixed1' }), '0 B');
  assert.equal(window.formatBytes(1536, { mode: 'fixed1' }), '1.5 KB');
  assert.equal(window.formatBytes(5, { mode: 'adaptive' }), '5.00 B');
  assert.equal(window.formatBytes(512.4, { mode: 'adaptive' }), '512 B');
  assert.equal(window.formatBytes(0, { mode: 'compact' }), '');
  assert.equal(window.formatBytes(100, { mode: 'compact' }), '1 KB');
  assert.equal(window.formatBytes(1048576, { mode: 'dict' }), '1.0 MB');
  assert.equal(window.formatBytes(0), '0 B');
  assert.equal(window.formatBytes(-1), '—');

  const events = [];
  const ctx = {
    realtimeSubscribe: (...args) => events.push(['sub', ...args]),
    realtimeUnsubscribe: (...args) => events.push(['unsub', ...args]),
  };
  window.syncRealtimeTopic(ctx, '_topic', 'task:1');
  window.syncRealtimeTopic(ctx, '_topic', 'task:2', null, 'ownerA');
  assert.deepEqual(events, [['sub', 'task:1'], ['unsub', 'task:1', 'ownerA'], ['sub', 'task:2', 'ownerA']]);
});
