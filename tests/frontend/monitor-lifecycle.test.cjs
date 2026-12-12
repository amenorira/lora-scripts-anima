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
