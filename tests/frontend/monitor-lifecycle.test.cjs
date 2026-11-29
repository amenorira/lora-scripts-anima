const { test } = require('node:test');
const assert = require('node:assert/strict');
const { loadGlobalFrontend, response, deferred } = require('./helpers.cjs');
global.document = { getElementById: () => null };
global.WebSocket = { OPEN: 1 };
loadGlobalFrontend(['monitor/logs', 'monitor/core', 'monitor/artifacts-render', 'shared/realtime', 'training/run-control']);

function app(overrides = {}) {
  const value = Object.create(window.monitorCoreMixin);
  Object.assign(value, window.realtimeMixin, {
    currentRoute: 'monitor-dashboard', liveTaskId: 'A',
    monitorData: { state: 'RUNNING', active_task: { id: 'A' }, step: 12, detail: true },
    lossSeries: [], previews: [], logFullLines: [],
    _previewMediaObjectUrls: [], _realtimeTopics: new Set(),
    t: key => key, renderDashboard() {}, scheduleRender() {},
    startProgress() {}, finishProgress() {}, toast() {}, closePreviewLightbox() {},
    _sendRealtimeSubscriptions() {},
    _saveRealtimeInstanceId() {}, _applyRealtimeSnapshotCursors() {},
  }, overrides);
  return value;
}
const snapshot = (id = 'A') => ({
  tasks: { managed: [{ id, status: 'RUNNING' }] },
  monitor: { detail: true, state: 'RUNNING', active_task: { id }, step: 15 },
});

test('only training log rows supply speed samples and control polling preserves log timing', () => {
  const a = app();
  const row = 'steps: 10%|##| 60/600 [02:36<23:29, 2.61s/it, avr_loss=0.0657]';
  a.applyRealtimeMonitorSnapshot({monitor: {...snapshot().monitor, step: 60, total_steps: 600,
    speed: '2.61s/it', eta: '23:29', elapsed: '02:36', log_lines: [row], log_total: 336}});
  window.trainingControlMixin.applyTrainingControl.call(a, 'A', {updated_at: 1,
    progress: {step: 61, speed: '1.64s/it', eta: '14:44', elapsed: '03:00'}});
  assert.deepEqual([a.monitorData.step, a.monitorData.speed, a.monitorData.eta, a.monitorData.elapsed],
    [61, '2.61s/it', '23:29', '02:36']);
  assert.deepEqual(a.monitorPerfSamples.map(s => [s.step, s.speed]), [[60, '2.61s/it']]);
  a.handleRealtimeTaskLog({data: {offset: 336, log_total: 338, lines: [
    'downloading: 80%|#| 8/10 [00:40<00:10, 5.00s/it]',
    'steps: 10%|##| 61/600 [02:37<04:29, 2.00it/s]',
  ]}});
  assert.deepEqual(a.monitorPerfSamples.map(s => [s.step, s.speed, s.speedSec]),
    [[60, '2.61s/it', 2.61], [61, '2.00it/s', 0.5]]);
});

test('page switches retain the task subscription and history does not overwrite live curves', () => {
  const a = app({ refreshMonitorRealtimeDetail() {} });
  a._setMonitorRealtimeTask('A');
  assert.ok(a._realtimeTopics.has('artifacts'));
  a.stopMonitorRealtime();
  a.currentRoute = 'settings';
  assert.equal(a._monitorRealtimeTopic, 'task:A');
  assert.ok(!a._realtimeTopics.has('artifacts'));
  a.handleRealtimeMonitorEvent({ topic: 'task:A', type: 'task.progress', payload: { data: { step: 98 } } });
  a.selectedRunDir = 'output/history';
  a.runDetailData = { tensorboard_loss: [{ tag: 'history' }] };
  a.handleRealtimeTaskMetrics({ points: { 'loss/current': [{ step: 98, value: .2 }] } });
  assert.equal(a.lossSeries[0].latest, .2);
  assert.equal(a.monitorLossSeries[0].tag, 'history');
  a.resetRunDetailState();
  assert.equal(a.monitorLossSeries[0].latest, .2);
  a.currentRoute = 'monitor-dashboard';
  a.startMonitorRealtime();
  assert.equal(a._monitorRealtimeTopic, 'task:A');
  assert.ok(a._realtimeTopics.has('task:A'));
  assert.ok(a._realtimeTopics.has('artifacts'));
  a.handleRealtimeMonitorEvent({ topic: 'task:A', type: 'task.progress', payload: { data: { step: 99 } } });
  assert.equal(a.monitorData.step, 99);
  a._setMonitorRealtimeTask(null);
  a._applyManagedTrainingState(snapshot());
  assert.equal(a._monitorRealtimeTopic, 'task:A');
  a.stopMonitorRealtime();
});

test('dashboard loads details even if the socket has never produced a snapshot', () => {
  let reads = 0;
  const a = app({ refreshMonitorRealtimeDetail() { reads++; } });
  a.startMonitorRealtime();
  assert.equal(reads, 1);
  a.stopMonitorRealtime();
});

test('opening the dashboard does not replace newer hardware with an old bootstrap sample', async () => {
  const a = app({ currentRoute: 'home', realtimeInstanceId: 'server', monitorData: { state: 'IDLE' },
    applyRealtimeTaggerSnapshot() {}, applyRealtimeRegularizationSnapshot() {},
    applyRealtimeEnvironmentSnapshot() {}, refreshMonitorRealtimeDetail() {} });
  global.fetch = async () => response({ server_instance_id: 'server',
    hardware: { gpu: { sample: 1 } }, monitor: { detail: false } });
  assert.equal(await a._refreshRealtimeSnapshot('server'), true);
  a.handleRealtimeHardware({ gpu: { sample: 2 } });
  a.currentRoute = 'monitor-dashboard';
  a.startMonitorRealtime();
  assert.equal(a.gpuInfo.sample, 2);
  a.stopMonitorRealtime();
});

test('realtime logs detect a gap independently of the HTTP page total', () => {
  const a = app({_logFullSourceKey: 'task:A', _liveLogEnd: 100, logTotal: 105,
    logFullOffset: 0, logFullLines: ['page one'], logAutoScroll: false});
  a._setMonitorRealtimeTask('A');
  a.handleRealtimeTaskLog({data: {offset: 105, log_total: 106, lines: ['new']}});
  assert.equal(a._logFullNeedsResync, true);
  assert.equal(a._liveLogEnd, 106);
  assert.deepEqual(a.logFullLines, ['page one']);
});

test('truncated metric events refresh details without advancing transport cursors', () => {
  let refreshes = 0;
  const a = app({ refreshMonitorRealtimeDetail() { refreshes++; }, _realtimeCursors: { 'task:A': 4 } });
  a.handleRealtimeTaskMetrics({ points: {}, truncated: true });
  assert.equal(refreshes, 1);
  assert.equal(a._realtimeCursors['task:A'], 4);
  a.currentRoute = 'home';
  a.handleRealtimeTaskMetrics({ points: {}, truncated: true });
  assert.equal(refreshes, 1);
});

test('monitor detail started before task switch cannot overwrite the new task', async () => {
  const pending = deferred();
  global.fetch = () => pending.promise;
  const a = app();
  const request = a.refreshMonitorRealtimeDetail();
  a.claimLiveTask('B');
  a.monitorData = { state: 'RUNNING', active_task: { id: 'B' }, step: 2 };
  pending.resolve(response(snapshot('A')));
  await request;
  assert.equal(a.monitorData.active_task.id, 'B');
  assert.equal(a.monitorData.step, 2);
});

test('live epoch loss retains the oldest sample value beyond 5000 points while step curves stay bounded', () => {
  const epochTags = ['loss/epoch', 'loss/epoch_average', 'loss/timestep/epoch/low',
    'loss/timestep/epoch/mid', 'loss/timestep/epoch/high'];
  const tags = [...epochTags, 'loss/current', 'lr/unet'];
  const a = app({lossSeries: tags.map(tag => ({tag,
    points: Array.from({length: 5000}, (_, index) => ({step: index + 1, value: .1})),
  }))});
  a.handleRealtimeTaskMetrics({points: Object.fromEntries(tags.map(tag => [tag, [{step: 5001, value: .09}]]))});
  const index = a._sampleEpochLossIndex();
  for (const series of a.lossSeries) {
    const epoch = epochTags.includes(series.tag);
    if (epoch) assert.equal(series.points.length, 5001, series.tag);
    else assert.ok(series.points.length <= 5000, series.tag);
    assert.equal(series.points[0].step, 1, series.tag);
    assert.equal(series.points.at(-1).step, 5001, series.tag);
    assert.equal(series.latest, .09);
    if (epoch) assert.equal(index.get(series.tag).get(1), .1, 'the first sample still resolves its epoch loss');
  }
});

test('leaving the dashboard cancels retained grid motion before exit callbacks can restart media loading', async () => {
  const exit = deferred();
  let cancelled = 0, mediaUpdates = 0;
  const animation = {finished: exit.promise, cancel() {cancelled++; exit.reject(new Error('cancelled'));}};
  const ghost = {style: {}, isConnected: false,
    classList: {remove() {}, add() {}, contains: name => name === 'm-sample-motion-ghost'},
    removeAttribute() {}, setAttribute() {}, querySelectorAll: () => [],
    animate: () => animation, getAnimations: () => [animation], remove() {this.isConnected = false;}};
  const rect = left => ({left, top: 0, right: left + 100, bottom: 120, width: 100, height: 120});
  const cover = {node: {}, visual: {animate() {throw new Error('the unchanged cover visual must remain still');}}, batchId: 'batch', rect: rect(0)};
  const grid = {scrollTop: 0, scrollLeft: 0,
    getBoundingClientRect: () => ({left: 0, top: 0, right: 600, bottom: 400}),
    append(node) {node.isConnected = true;}, querySelectorAll: () => ghost.isConnected ? [ghost] : [], closest: () => ({})};
  const a = app({...window.monitorArtifactsRenderMixin,
    _sampleLayoutAction: 7, _sampleOverviewPanel: () => ({querySelector: () => grid}),
    _captureSampleLayout: () => new Map([['cover', cover]]), closePreviewLightbox() {},
    _updateSampleExpansionMedia() {mediaUpdates++;},
  });
  a._animateSampleLayout(grid, new Map([['cover', cover], ['child', {
    node: {animate() {}, cloneNode: () => ghost}, batchId: 'batch', rect: rect(112),
  }]]));
  assert.equal(ghost.isConnected, true);
  a.stopMonitorRealtime();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(a._sampleLayoutAction, 8, 'pending sidebar layout callbacks become stale');
  assert.equal(cancelled, 1);
  assert.equal(ghost.isConnected, false);
  assert.equal(mediaUpdates, 0, 'cancelled exits cannot restart the stopped media queue');
});
