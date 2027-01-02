const { test } = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, loadGlobalFrontend, composeMixins, response, deferred } = require('./helpers.cjs');
global.document = { getElementById: () => null };
global.WebSocket = { OPEN: 1 };
loadGlobalFrontend(['monitor/logs', 'monitor/core', 'monitor/artifacts/render', 'shared/realtime', 'training/run-control']);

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

test('handleRealtimeHardware refreshes resource bars directly without scheduling full dashboard renders', () => {
  const prevHidden = global.document.hidden;
  try {
    global.document.hidden = false;
    const calls = { schedule: 0, monitor: 0, tagger: 0, reg: 0, lora: 0 };
    const a = app({
      currentRoute: 'monitor-dashboard',
      selectedRunDir: null,
      scheduleRender() { calls.schedule++; },
      renderMonitorResourceBar() { calls.monitor++; },
      renderTaggerResourceBar() { calls.tagger++; },
      renderRegularizationResourceBar() { calls.reg++; },
      renderLoraResizeResourceBar() { calls.lora++; },
    });

    const gpu1 = { devices: [{ name: 'RTX', util: 88 }] };
    const sys1 = { cpu_percent: 42 };
    a.handleRealtimeHardware({ gpu: gpu1, system: sys1 });
    assert.deepEqual(a.gpuInfo, gpu1);
    assert.deepEqual(a.sysInfo, sys1);
    assert.equal(calls.monitor, 1);
    assert.equal(calls.schedule, 0);

    // History view skips live resource bar refresh and still avoids scheduleRender.
    a.selectedRunDir = 'output/history';
    a.handleRealtimeHardware({ gpu: { devices: [] }, system: { cpu_percent: 10 } });
    assert.equal(calls.monitor, 1);
    assert.equal(calls.schedule, 0);
    a.selectedRunDir = null;

    // Hidden tabs still update gpuInfo/sysInfo state without touching any DOM resource bar.
    global.document.hidden = true;
    const gpu2 = { devices: [{ name: 'RTX', util: 55 }] };
    const sys2 = { cpu_percent: 25 };
    for (const route of ['monitor-dashboard', 'tagger', 'ai-captioning', 'regularization', 'lora-resize']) {
      a.currentRoute = route;
      a.handleRealtimeHardware({ gpu: gpu2, system: sys2 });
    }
    assert.deepEqual(a.gpuInfo, gpu2);
    assert.deepEqual(a.sysInfo, sys2);
    assert.equal(a._hardwareBarDirty, true);
    assert.deepEqual(calls, { schedule: 0, monitor: 1, tagger: 0, reg: 0, lora: 0 });

    // Flushing while still hidden is a no-op and preserves the dirty flag.
    a.flushDeferredHardwareResourceBar();
    assert.equal(a._hardwareBarDirty, true);
    assert.deepEqual(calls, { schedule: 0, monitor: 1, tagger: 0, reg: 0, lora: 0 });

    // Returning to foreground flushes the deferred resource bar update once.
    global.document.hidden = false;
    a.currentRoute = 'lora-resize';
    a.flushDeferredHardwareResourceBar();
    assert.equal(a._hardwareBarDirty, false);
    assert.deepEqual(calls, { schedule: 0, monitor: 1, tagger: 0, reg: 0, lora: 1 });
    a.flushDeferredHardwareResourceBar();
    assert.deepEqual(calls, { schedule: 0, monitor: 1, tagger: 0, reg: 0, lora: 1 });

    // Visible tool routes refresh only their own resource bar.
    a.currentRoute = 'tagger';
    a.handleRealtimeHardware({ gpu: gpu2, system: sys2 });
    a.currentRoute = 'ai-captioning';
    a.handleRealtimeHardware({ gpu: gpu2, system: sys2 });
    a.currentRoute = 'regularization';
    a.handleRealtimeHardware({ gpu: gpu2, system: sys2 });
    a.currentRoute = 'lora-resize';
    a.handleRealtimeHardware({ gpu: gpu2, system: sys2 });
    assert.deepEqual(calls, { schedule: 0, monitor: 1, tagger: 2, reg: 1, lora: 2 });

    // Missing render methods on partial harnesses (core-only) do not throw.
    const partial = app({ currentRoute: 'monitor-dashboard', selectedRunDir: null });
    assert.doesNotThrow(() => partial.handleRealtimeHardware({ gpu: gpu1, system: sys1 }));
  } finally {
    if (prevHidden === undefined) delete global.document.hidden;
    else global.document.hidden = prevHidden;
  }
});

test('resource-bar safely formats partial sys payloads without throwing', () => {
  const { window: isolatedWindow } = loadFrontend(['monitor/resource-bar']);
  const bar = composeMixins(isolatedWindow.resourceBar, {
    esc: s => String(s ?? ''),
    _resMeterHtml: (_k, _l, _p, _id, text) => text || '',
  });
  const html = bar._sysChip({ cpu_name: 'CPU', cpu_pct: 12, ram_pct: 50 }, k => k);
  assert.match(html, /—/);
});

test('overlapping handleTaskCompletion title flashes preserve original document.title', () => {
  const intervals = [];
  const cleared = [];
  const doc = { title: 'Dashboard | lora-scripts-anima' };
  const { window: isolatedWindow } = loadFrontend(['monitor/core'], {
    window: {},
    document: doc,
    setInterval: cb => { const id = intervals.length + 1; intervals.push({ id, cb }); return id; },
    clearInterval: id => cleared.push(id),
  });
  const a = composeMixins(isolatedWindow.monitorCoreMixin, {
    selectedRunDir: 'output/run',
    t: k => (k === 'monitor.trainCompleted' ? 'DONE' : k),
    toast() {},
    desktopNotifications: false,
  });
  a.handleTaskCompletion('RUNNING', 'FINISHED');
  intervals[0].cb(); // doc.title is now 'DONE'
  assert.equal(doc.title, 'DONE');
  // Second completion while title reads 'DONE' must keep original title
  a.handleTaskCompletion('RUNNING', 'FINISHED');
  assert.ok(cleared.includes(1));
  a._clearTitleFlash();
  assert.equal(doc.title, 'Dashboard | lora-scripts-anima');
  // Natural completion clears _titleFlashOrig so a later route title is preserved
  a.handleTaskCompletion('RUNNING', 'FINISHED');
  for (let i = 0; i < 6; i++) intervals[2].cb();
  assert.equal(doc.title, 'Dashboard | lora-scripts-anima');
  doc.title = 'Settings | lora-scripts-anima';
  a.handleTaskCompletion('RUNNING', 'FINISHED');
  for (let i = 0; i < 6; i++) intervals[3].cb();
  assert.equal(doc.title, 'Settings | lora-scripts-anima');
});
