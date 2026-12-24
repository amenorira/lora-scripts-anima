const { test } = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins, deferred, response } = require('./helpers.cjs');

test('fresh load and reconnect subscribe from a snapshot without persisting event cursors', async () => {
  const sent = [], delivered = [], storageKeys = [];
  let snapshotSeq = 7;
  const { window } = loadFrontend('shared/realtime', {
    window: {}, WebSocket: { OPEN: 1 }, AbortController, URLSearchParams, setTimeout, clearTimeout,
    sessionStorage: {
      getItem(key) { storageKeys.push(key); return 'instance-1'; },
      setItem(key) { storageKeys.push(key); },
    },
    fetch: async () => ({ ok: true, json: async () => ({ status: 'success', data: {
      server_instance_id: 'instance-1', cursors: { 'task:train-1': snapshotSeq },
    } }) }),
  });
  const socket = { readyState: 1 };
  const app = Object.assign({}, window.realtimeMixin, {
    realtimeSocket: socket, _realtimeTopics: new Set(['task:train-1']),
    _setRealtimeState() {}, _startRealtimePing() {}, _applyRealtimeSnapshot() {}, handleRealtimeResyncRequired() {},
    _sendRealtime(message) { sent.push(message); },
    _dispatchRealtimeEvent(event) { delivered.push(event.seq); },
  });
  app._loadRealtimeState();
  const connect = app._handleRealtimeReady({ server_instance_id: 'instance-1' }, socket);
  assert.equal(sent.length, 0);
  await connect;
  assert.equal(sent[0].resume['task:train-1'], 7);
  const deliver = seq => app._handleRealtimeMessage({ op: 'event', topic: 'task:train-1', seq }, socket);
  await deliver(8);
  await deliver(8);
  snapshotSeq = 9;
  await app._handleRealtimeReady({ server_instance_id: 'instance-1' }, socket);
  assert.equal(sent[1].resume['task:train-1'], 9);
  await deliver(10);
  snapshotSeq = 11;
  await deliver(12); // A sequence gap must refresh the snapshot before dispatch.
  assert.deepEqual(delivered, [8, 10, 12]);
  assert.equal(app._realtimeCursors['task:train-1'], 12);
  assert.ok(storageKeys.length > 0);
  assert.ok(storageKeys.every(key => key === 'anima-realtime-instance-id'));
});

test('a delayed state poll cannot replace a newer server instance', async () => {
  const pending = deferred(), applied = [];
  const { window } = loadFrontend('monitor/core', {
    window: {}, AbortController, setTimeout, clearTimeout, fetch: () => pending.promise,
  });
  const app = composeMixins(window.monitorCoreMixin, {
    realtimeInstanceId: 'old', realtimeReady: true,
    _recordRealtimeHttpResult() {}, _saveRealtimeInstanceId() {},
    _handleRealtimeServerRestart() { applied.push('restart'); },
    applyRegularizationActivity() { applied.push('regularization'); },
    _applyManagedTrainingState() { applied.push('training'); },
  });
  const poll = app._pollTrainingState();
  app.realtimeInstanceId = 'new';
  pending.resolve(response({ server_instance_id: 'old', tasks: { managed: [{ id: 'old-task', status: 'RUNNING' }] } }));
  await poll;
  assert.equal(app.realtimeInstanceId, 'new');
  assert.deepEqual(applied, []);
});

test('snapshot timeout remains active while the response body is being read', async () => {
  let deadline, signal, cleared = false;
  const reading = deferred();
  const { window } = loadFrontend('shared/realtime', {
    window: {}, AbortController,
    setTimeout(callback) { deadline = callback; return 1; }, clearTimeout() { cleared = true; },
    fetch: async (_url, options) => {
      signal = options.signal;
      return { ok: true, json: () => { reading.resolve(); return new Promise((_, reject) => signal.addEventListener('abort', () => reject(new Error('aborted')))); } };
    },
  });
  const app = composeMixins(window.realtimeMixin, { realtimeInstanceId: 'server-1' });
  const snapshot = app._refreshRealtimeSnapshot('server-1', null);
  await reading.promise;
  assert.equal(cleared, false);
  deadline();
  assert.equal(await snapshot, false);
  assert.equal(signal.aborted, true);
  assert.equal(cleared, true);
});

test('snapshot processing errors are reported without advancing cursors', async () => {
  const errors = [];
  const { window } = loadFrontend(['shared/realtime', 'monitor/core'], {
    window: {}, WebSocket: { OPEN: 1 }, AbortController, setTimeout, clearTimeout,
    console: { error: (...args) => errors.push(args) },
    fetch: async () => response({ server_instance_id: 'server-1', cursors: { 'task:a': 9 }, monitor: { detail: true } }),
  });
  const app = composeMixins(window.realtimeMixin, window.monitorCoreMixin, {
    currentRoute: 'monitor-dashboard', realtimeInstanceId: 'server-1', liveTaskId: 'task-a',
    monitorData: { active_task: { id: 'task-a' } }, _saveRealtimeInstanceId() {},
    _applyRealtimeSnapshot() { throw new Error('snapshot bug'); },
    applyRealtimeMonitorSnapshot() { throw new Error('detail bug'); },
  });
  assert.equal(await app._refreshRealtimeSnapshot('server-1', null), false);
  assert.equal(app._realtimeCursors?.['task:a'], undefined);
  assert.match(errors[0][1].message, /snapshot bug/);
  await assert.rejects(app.refreshMonitorRealtimeDetail(), /detail bug/);
  assert.equal(app._realtimeSnapshotController, null);
  assert.equal(app._monitorRealtimeDetailRequest, null);
});

for (const transition of ['server restart', 'socket closing']) {
  test(`a snapshot from before ${transition} is ignored`, async () => {
    const pending = deferred(), socket = { readyState: 1 }, applied = [];
    let reads = 0;
    const { window } = loadFrontend('shared/realtime', {
      window: {}, WebSocket: { OPEN: 1 }, AbortController, setTimeout, clearTimeout,
      fetch: () => { reads++; return pending.promise; },
    });
    const app = composeMixins(window.realtimeMixin, {
      realtimeSocket: socket, realtimeInstanceId: 'server-1', _realtimeCursors: { 'task:a': 5 },
      _applyRealtimeSnapshot: data => applied.push(data),
    });
    const request = app._refreshRealtimeSnapshot('server-1', socket);
    if (transition === 'server restart') app.realtimeInstanceId = 'server-2';
    else socket.readyState = 2;
    pending.resolve(response({ server_instance_id: 'server-1', cursors: { 'task:a': 7 } }));
    assert.equal(await request, false);
    assert.equal(await app._refreshRealtimeSnapshot('server-1', socket), false);
    assert.equal(reads, 1);
    assert.equal(app.realtimeInstanceId, transition === 'server restart' ? 'server-2' : 'server-1');
    assert.equal(app._realtimeCursors['task:a'], 5);
    assert.deepEqual(applied, []);
  });
}

test('a gap during an in-flight monitor read schedules one fresh follow-up', async () => {
  const requests = [];
  const { window } = loadFrontend('monitor/core', {
    window: {}, document: { getElementById: () => null }, WebSocket: { OPEN: 1 }, AbortController,
    setTimeout, clearTimeout,
    fetch(url) { const pending = deferred(); requests.push(pending); return pending.promise; },
  });
  const app = composeMixins(window.monitorCoreMixin, {
    currentRoute: 'monitor-dashboard', liveTaskId: 'task-a', realtimeInstanceId: 'server-1',
    monitorData: { state: 'RUNNING', active_task: { id: 'task-a' } }, applyRealtimeMonitorSnapshot() {},
  });
  const first = app.refreshMonitorRealtimeDetail();
  const follow1 = app.refreshMonitorRealtimeDetail(true), follow2 = app.refreshMonitorRealtimeDetail(true);
  assert.equal(requests.length, 1);
  requests[0].resolve(response({ server_instance_id: 'server-1', monitor: { detail: true } }));
  await first;
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requests.length, 2);
  requests[1].resolve(response({ server_instance_id: 'server-1', monitor: { detail: true } }));
  await Promise.all([follow1, follow2]);
  assert.equal(requests.length, 2);
});

test('a failed resync stops applying events until a fresh bootstrap succeeds', async () => {
  const { window } = loadFrontend('shared/realtime', { window: {}, WebSocket: { OPEN: 1 }, setTimeout, clearTimeout });
  let closed = 0;
  const socket = { close() { closed++; } }, delivered = [];
  const app = composeMixins(window.realtimeMixin, {
    realtimeSocket: socket, realtimeReady: true, realtimeInstanceId: 'server-1',
    _realtimeCursors: { 'task:a': 1 }, _realtimeTopics: new Set(['task:a', 'task:b']),
    _refreshRealtimeSnapshot: async () => false, _setRealtimeState() {}, _wakeTrainingStatePoll() {},
    handleRealtimeResyncRequired() {}, _dispatchRealtimeEvent: event => delivered.push(event),
  });
  const frame = seq => ({ op: 'event', topic: 'task:a', type: 'task.log', seq });
  await app._handleRealtimeMessage(frame(3), socket);
  await app._handleRealtimeMessage(frame(4), socket);
  assert.equal(app.realtimeReady, false);
  assert.deepEqual(delivered, []);
  assert.equal(app._realtimeCursors['task:a'], 1);
  assert.equal(app._realtimeReplayTopics.has('task:a'), true);
  assert.equal(app._realtimeReplayTopics.has('task:b'), true);
  assert.equal(closed, 1);
});

test('a failed task event replays on a new socket before later events', async () => {
  let closed = 0;
  const oldSocket = { readyState: 1, close() { this.readyState = 2; closed++; } }, socket = { readyState: 1 };
  const sent = [], delivered = [], states = [], errors = [];
  let fail = true;
  const { window } = loadFrontend('shared/realtime', {
    window: {}, WebSocket: { OPEN: 1 }, AbortController, setTimeout, clearTimeout,
    console: { error: (...args) => errors.push(args) }, fetch: async () => response({ server_instance_id: 'server-1', cursors: { 'task:a': 7, 'task:b': 9 } }),
  });
  const app = composeMixins(window.realtimeMixin, {
    currentRoute: 'home', realtimeSocket: oldSocket, realtimeReady: true, realtimeInstanceId: 'server-1',
    _realtimeTopics: new Set(['task:a', 'task:b']), _realtimeCursors: { 'task:a': 5, 'task:b': 8 },
    _setRealtimeState: state => states.push(state), _wakeTrainingStatePoll() {}, _applyRealtimeSnapshot() {}, _startRealtimePing() {},
    _sendRealtime: message => sent.push(message),
    _dispatchRealtimeEvent(event) { if (fail) { fail = false; throw new Error('temporary'); } delivered.push(event.seq); },
  });
  const event = { op: 'event', topic: 'task:a', seq: 6, type: 'task.log' };
  await app._handleRealtimeMessage(event, oldSocket);
  assert.equal(oldSocket.readyState, 2);
  assert.equal(app.realtimeReady, false);
  assert.deepEqual(states, ['degraded']);
  assert.equal(closed, 1);
  assert.match(errors[0][1].message, /temporary/);
  await app._handleRealtimeMessage({ op: 'resync_required', topics: ['task:a'] }, oldSocket);
  assert.equal(app._realtimeCursors['task:a'], 5);
  app.realtimeSocket = socket;
  assert.equal(await app._refreshRealtimeSnapshot('server-1', socket), true);
  app._finishRealtimeBootstrap('server-1', socket);
  assert.equal(sent[0].resume['task:a'], 5);
  assert.equal(sent[0].resume['task:b'], 8);
  await app._handleRealtimeMessage({ op: 'event', topic: 'task:a', seq: 7, type: 'task.log' }, oldSocket);
  await app._handleRealtimeMessage(event, socket);
  await app._handleRealtimeMessage({ op: 'event', topic: 'task:a', seq: 7, type: 'task.log' }, socket);
  await app._handleRealtimeMessage({ op: 'event', topic: 'task:b', seq: 9, type: 'task.log' }, socket);
  assert.deepEqual(delivered, [6, 7, 9]);
  assert.equal(app._realtimeCursors['task:a'], 7);
  assert.equal(app._realtimeReplayTopics.has('task:a'), false);
});

test('partial resync preserves backendTrackedTasks for non-server topics and restores them for server topic', async () => {
  const snapshotData = {
    server_instance_id: 'server-1',
    server_now: 200,
    server: { platform: 'linux', remote_env: false, headless: false, wsl: true },
    cursors: { server: 12, 'task:train-1': 5 },
    tasks: {
      tracked: [
        { task_id: 'dl-1', kind: 'model-download', status: 'RUNNING', data: { progress: { filename: 'a.safetensors', downloaded: 50, total: 100, speed: 12 } } },
      ],
    },
  };
  const { window } = loadFrontend(['shared/realtime', 'shared/backend-status'], {
    window: {}, WebSocket: { OPEN: 1 }, AbortController, setTimeout, clearTimeout,
    fetch: async () => response(snapshotData),
  });
  const socket = { readyState: 1 };
  const app = composeMixins(window.realtimeMixin, window.backendStatusMixin, {
    realtimeSocket: socket, realtimeInstanceId: 'server-1',
    _realtimeTopics: new Set(['server', 'task:train-1']),
    _realtimeCursors: { server: 10, 'task:train-1': 3 },
    applyRealtimeMonitorSnapshot() {},
    applyRealtimeTaggerSnapshot() {},
    applyRealtimeRegularizationSnapshot() {},
    applyRealtimeEnvironmentSnapshot() {},
  });

  // Existing tracked task must survive a partial resync for task:train-1
  app.backendTrackedTasks = {
    'tag-existing': { taskId: 'tag-existing', kind: 'tagger', status: 'RUNNING', data: { current: 1, total: 5 }, terminalAtMs: null },
  };
  assert.equal(await app._refreshRealtimeSnapshot('server-1', socket, { topics: ['task:train-1'] }), true);
  assert.ok(app.backendTrackedTasks['tag-existing']);
  assert.equal(app.backendTrackedTasks['dl-1'], undefined);
  assert.equal(app.realtimeServerPlatform, 'linux');
  assert.equal(app.realtimeServerWsl, true);

  // Partial resync for 'server' MUST restore full tracked tasks from snapshot
  assert.equal(await app._refreshRealtimeSnapshot('server-1', socket, { topics: ['server'] }), true);
  assert.equal(app.backendTrackedTasks['tag-existing'], undefined);
  assert.ok(app.backendTrackedTasks['dl-1']);
  assert.equal(app._realtimeCursors.server, 12);
});

test('state poll applies server platform/env/headless/wsl metadata when WS has not bootstrapped', async () => {
  const { window } = loadFrontend(['shared/realtime', 'monitor/core'], {
    window: {}, AbortController, setTimeout, clearTimeout,
    fetch: async () => response({
      server_instance_id: 'srv-1',
      server: { platform: 'linux', remote_env: true, headless: true, wsl: false, regularization_active: false },
      tasks: { managed: [] },
    }),
  });
  const app = composeMixins(window.realtimeMixin, window.monitorCoreMixin, {
    realtimeInstanceId: 'srv-1',
    realtimeReady: false,
    _recordRealtimeHttpResult() {},
    _saveRealtimeInstanceId() {},
    applyRegularizationActivity() {},
    _applyManagedTrainingState() {},
  });
  await app._pollTrainingState();
  assert.equal(app.realtimeServerPlatform, 'linux');
  assert.equal(app.realtimeServerRemoteEnv, true);
  assert.equal(app.realtimeServerHeadless, true);
  assert.equal(app.realtimeServerWsl, false);
});
