const { test } = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, loadGlobalFrontend, composeMixins } = require('./helpers.cjs');

global.document = { hidden: false, getElementById: () => null, querySelector: () => null };
loadGlobalFrontend(['shared/utils', 'training/lr-preview', 'monitor/metrics', 'monitor/diagnostics', 'monitor/summary']);

function makeOverview(overrides = {}) {
  return Object.assign(
    Object.create(window.monitorSummaryMixin),
    window.utilsMixin,
    window.monitorDiagnosticsMixin,
    window.monitorMetricsMixin,
    {
      monitorLossSeries: [],
      trainParams: [],
      monitorChartMode: 'window',
      monitorChartShowLr: false,
      monitorData: { gpu_processes: 1 },
      monitorTab: 'overview',
      setMonitorTab(tab) { this.monitorTab = tab; },
    },
    overrides
  );
}

test('cosine LR schedule projects future decay for deterministic optimizers and skips adaptive ones', () => {
  const deterministic = makeOverview({
    trainParams: [
      { key: 'optimizer_type', value: 'AdamW8bit' },
      { key: 'lr_scheduler', value: 'cosine' },
      { key: 'lr_warmup_steps', value: 100 },
      { key: 'learning_rate', value: 1e-4 },
    ],
  });
  const future = deterministic._projectLrSchedule(
    [{ step: 100, value: 1e-4 }, { step: 550, value: 5e-5 }],
    1000
  );
  assert.ok(future.length > 5);
  assert.equal(future[0].step, 550);
  assert.equal(future[0].value, 5e-5);
  assert.equal(future.at(-1).step, 1000);
  assert.ok(future.at(-1).value < 1e-6);

  for (const optimizer of ['automagic4', 'automagic5']) {
    const adaptive = makeOverview({
      trainParams: [
        { key: 'optimizer_type', value: optimizer },
        { key: 'lr_scheduler', value: 'cosine' },
      ],
    });
    assert.deepEqual(adaptive._projectLrSchedule([{ step: 500, value: 4e-4 }], 1000), [], optimizer);
  }
});

test('hero chart downsampling keeps endpoints and extrema while the diagnostic window compares two sets of 40 points', () => {
  const longSeries = Array.from({ length: 1200 }, (_, i) => ({
    step: i + 1,
    value: i === 599 ? 0.005 : i === 899 ? 0.95 : 0.1 + Math.sin(i / 20) * 0.02,
  }));
  const view = makeOverview({
    monitorLossSeries: [{ tag: 'loss/average', points: longSeries }],
  });
  const compressed = view._downsampleMonitorPoints(longSeries, 160);
  assert.ok(compressed.length <= 180);
  assert.equal(compressed[0].step, 1);
  assert.equal(compressed.at(-1).step, 1200);
  assert.ok(compressed.some(p => p.step === 600 && p.value === 0.005));
  assert.ok(compressed.some(p => p.step === 900 && p.value === 0.95));

  const windowPts = view._trainingDiagnosticPoints();
  assert.equal(windowPts.length, 80);
  const diag = view._trainingDiagnostics(windowPts);
  assert.equal(diag.windowSize, 40);
  assert.equal(diag.previousStartStep, 1121);
  assert.equal(diag.recentEndStep, 1200);
});

test('full chart spans a long live run after repeated compaction and keeps the raw diagnostic window', () => {
  const svg = { setAttribute() {}, querySelector: () => null, querySelectorAll: () => [] };
  const wrap = { dataset: {}, querySelector: selector => ({
    '[data-hero-chart-stage]': { clientWidth: 500 }, '[data-hero-chart-svg]': svg,
  })[selector] };
  const card = { dataset: {}, querySelectorAll: () => [], querySelector: selector => selector === '[data-hero-chart-wrap]' ? wrap : null };
  const series = { tag: 'loss/average', points: [] };
  const view = makeOverview({ monitorChartMode: 'full', monitorLossSeries: [series], esc: String,
    _bindDiagnosticInteractions() {}, _patchDiagnosticGauges() {} });
  const points = Array.from({ length: 16000 }, (_, i) => ({ step: i + 1, value: i === 199 ? 2 : 1 - i / 16000 }));
  for (let i = 0; i < points.length; i += 100) {
    view._appendMonitorMetricPoints(series, points.slice(i, i + 100));
  }
  view._patchTrainingDiagnostics({ dataset: {}, querySelector: () => card }, key => key, { state: 'RUNNING', detail: true }, false);
  const steps = wrap._chartState.coords.map(point => point.step);
  assert.equal(steps[0], 1);
  assert.ok(steps.includes(200), 'the early spike stays on the displayed curve');
  assert.equal(steps.at(-1), 15999);
  assert.ok(series.points.length <= 5000);
  assert.deepEqual(view._trainingDiagnosticPoints(), points.slice(-80));
});

test('live Loss corrections and HTTP snapshots yield the same distinct-step window', () => {
  const tag = 'loss/average';
  const series = {tag, points: []};
  const pendingLoss = new Map();
  const view = makeOverview({lossSeries: [series], monitorLossSeries: [series], _monitorRealtimeDetailRequest: {pendingLoss}});
  const canonical = Array.from({length: 175}, (_, i) => ({step: i * 3, value: .1 + i / 1000}));
  const batch = canonical.flatMap(point => [{...point, value: 1}, point, {...point, value: NaN}]);
  view._appendMonitorMetricPoints(series, batch);
  assert.deepEqual(series.diagnostic_points, canonical.slice(-160));
  const snapshot = {tag, points: series.points.slice(), diagnostic_points: series.diagnostic_points.slice()};
  const updates = [canonical.at(-5), canonical.at(-1)].map(point => ({...point, value: .05}));
  view.handleRealtimeTaskMetrics({points: {[tag]: updates}});
  view.monitorLossSeries = view._mergeMonitorMetricSnapshot([snapshot], pendingLoss);
  const expected = canonical.slice(-80);
  expected[75] = updates[0];
  expected[79] = updates[1];
  assert.deepEqual(view._trainingDiagnosticPoints(), expected);
  assert.deepEqual(view._trainingDiagnostics(), view._trainingDiagnostics(expected));
});

test('LR projections use the recorded process count, inverse sqrt timescale and polynomial end rate', () => {
  const project = (scheduler, args, processes = 1) => makeOverview({
    monitorData: { gpu_processes: processes },
    trainParams: Object.entries({ lr_scheduler: scheduler, learning_rate: 1e-4, ...args }).map(([key, value]) => ({key, value})),
  })._projectLrSchedule([{step: 100, value: 1e-4}], 1000);
  for (const processes of [1, 2]) {
    const curve = project('inverse_sqrt', {lr_warmup_steps: 100 * processes, lr_scheduler_timescale: 10000}, processes);
    assert.ok(Math.abs(curve.at(-1).value - 1e-4 / Math.sqrt(1 + 900 * processes / 10000)) < 1e-12);
  }
  const polynomial = project('polynomial', {lr_warmup_steps: 100, 'lr_scheduler_args.lr_end': 1e-6});
  assert.ok(Math.abs(polynomial.at(-1).value - 1e-6) < 1e-12);
  assert.deepEqual(project('inverse_sqrt', {}, null), []);
  assert.deepEqual(project('cosine', {lr_scheduler_type: 'StepLR'}), []);
});

test('speed samples use the latest log row per step and retain resumed tqdm step numbers', () => {
  const view = makeOverview({ monitorData: { total_steps: 800 } });
  const initial = view._mergeMonitorPerfSamples([], [
    { step: 65, line: 0, speed: '2.27s/it', speedSec: 2.27 },
    { step: 66, line: 1, speed: '1.44s/it', speedSec: 1.44 },
  ]);
  const updated = view._mergeMonitorPerfSamples(initial, [
    { step: 66, line: 2, speed: '2.25s/it', speedSec: 2.25 },
  ]);
  assert.equal(updated.length, 2);
  assert.deepEqual(updated.map(s => [s.step, s.speedSec]), [[65, 2.27], [66, 2.25]]);

  const resumed = view._parseMonitorPerfLogs([
    'steps:   1%| | 5/600 [00:11<21:50,  2.20s/it, avr_loss=0.06]',
    'Denoising steps:  40%|####------| 12/30 [00:02<00:03, 6.0it/s]',
    'steps:   1%| | 6/600 [00:13<21:48,  2.22s/it, avr_loss=0.05]',
  ]);
  assert.equal(resumed.length, 2);
  assert.deepEqual(resumed.map(s => [s.step, s.speed, s.speedSec]), [[5, '2.20s/it', 2.2], [6, '2.22s/it', 2.22]]);

  assert.equal(view._mergeMonitorPerfSamples(updated, initial), updated);
});

test('live Loss sparkline advances per batch sample, deduplicates float precision jitter and restores pulse on resume', () => {
  const makeEl = () => {
    const attrs = {};
    return {
      attrs,
      dataset: {},
      style: {},
      children: [],
      setAttribute(k, v) { attrs[k] = String(v); },
      getAttribute(k) { return attrs[k]; },
      remove() {},
      getAnimations() { return []; },
      animate() { return { cancel() {} }; },
    };
  };
  const line = makeEl();
  const area = makeEl();
  const mean = makeEl();
  const tip = makeEl();
  const pulse = makeEl();
  const dot = makeEl();
  const hits = {
    children: [],
    lastElementChild: null,
    insertAdjacentHTML() {
      const item = { dataset: {}, children: [makeEl(), makeEl(), makeEl()], remove() {
        const i = hits.children.indexOf(item);
        if (i >= 0) hits.children.splice(i, 1);
      } };
      hits.children.push(item);
      hits.lastElementChild = item;
    },
  };
  const svg = makeEl();
  const nodes = {
    '.m-loss-profile-svg': svg,
    '.m-loss-tip': tip,
    '.m-loss-pulse': pulse,
    '.m-loss-dot': dot,
    '.m-loss-line': line,
    '.m-loss-area': area,
    '.m-loss-mean-line': mean,
    '[data-loss-hits]': hits,
  };
  let hasSvg = false;
  const host = {
    hidden: true,
    isConnected: true,
    set innerHTML(v) { hasSvg = v.includes('m-loss-profile-svg'); },
    querySelector(sel) { return hasSvg ? (nodes[sel] || null) : null; },
    closest() { return null; },
  };
  const root = {
    dataset: { motionContext: 'task-1|false|zh-CN:0' },
    querySelector(sel) { return sel === '[data-summary-viz="loss"]' ? host : null; },
  };

  let traceCalls = 0;
  const traces = [];
  const view = makeOverview({
    _shellLocale: 'zh-CN:0',
    _restoreSummaryVizHover() {},
    _transitionLossTrace(_host, coords, meanY, _live, paint) {
      traceCalls++;
      traces.push(coords);
      paint(coords, meanY);
    },
  });
  const t = key => key;
  const ctx = root.dataset.motionContext;

  // Initial render at step 3 (3 samples -> ids 1, 2, 3).
  const pts3a = [{ step: 1, value: 0.2 }, { step: 2, value: 0.1 }, { step: 3, value: 0.3, wall_time: 100 }];
  let tape = view._syncLiveLossTape(root, ctx, pts3a, { step: 3, value: 0.3, wall_time: 100 });
  view._patchSummaryLossProfile(root, { points: pts3a }, 0.2, true, t, false, tape);
  assert.equal(traceCalls, 1);
  assert.equal(traces.at(-1).at(-1).id, 3);
  assert.ok(tip.attrs.transform.startsWith('translate(188 '));

  // Another micro-batch within the same step 3 advances the tape by one slot instead of wobbling in place.
  const pts3b = [{ step: 1, value: 0.2 }, { step: 2, value: 0.1 }, { step: 3, value: 0.18, wall_time: 101 }];
  tape = view._syncLiveLossTape(root, ctx, pts3b, { step: 3, value: 0.18, wall_time: 101 });
  view._patchSummaryLossProfile(root, { points: pts3b }, 0.21, true, t, true, tape);
  assert.equal(traceCalls, 2);
  assert.equal(traces.at(-1).at(-1).id, 4);
  assert.deepEqual(traces.at(-1).map(p => [p.id, p.step]), [[1, 1], [2, 2], [3, 3], [4, 3]]);
  // Distinct DOM hit targets exist for both micro-batches of step 3.
  assert.equal(hits.children.length, 4);

  // Float32/float64 precision jitter or older wall_time for the same sample must not double-advance.
  tape = view._syncLiveLossTape(root, ctx, pts3b, { step: 3, value: 0.1800004, wall_time: 101.1 });
  view._patchSummaryLossProfile(root, { points: pts3b }, 0.22, true, t, true, tape);
  assert.equal(traceCalls, 2);
  tape = view._syncLiveLossTape(root, ctx, pts3b, { step: 3, value: 0.3, wall_time: 100 });
  view._patchSummaryLossProfile(root, { points: pts3b }, 0.22, true, t, true, tape);
  assert.equal(traceCalls, 2);

  // Ahead reported loss at step 4 advances synchronously before TensorBoard catches up.
  tape = view._syncLiveLossTape(root, ctx, pts3b, { step: 4, value: 0.15, wall_time: 102 });
  view._patchSummaryLossProfile(root, { points: pts3b }, 0.2, true, t, true, tape);
  assert.equal(traceCalls, 3);
  assert.equal(traces.at(-1).at(-1).id, 5);
  assert.equal(traces.at(-1).at(-1).step, 4);

  // Late TensorBoard arrival for the exact same step 4 sample does not replay a second redraw.
  const pts4 = [...pts3b, { step: 4, value: 0.1500002, wall_time: 102.05 }];
  tape = view._syncLiveLossTape(root, ctx, pts4, { step: 4, value: 0.1500002, wall_time: 102.05 });
  view._patchSummaryLossProfile(root, { points: pts4 }, 0.19, true, t, true, tape);
  assert.equal(traceCalls, 3);

  // Pausing hides the pulse ring; resuming restores it even before a new sample arrives.
  view._patchSummaryLossProfile(root, { points: pts4 }, 0.19, false, t, false, tape);
  assert.equal(traceCalls, 4);
  assert.equal(pulse.style.display, 'none');
  view._patchSummaryLossProfile(root, { points: pts4 }, 0.19, true, t, true, tape);
  assert.equal(traceCalls, 5);
  assert.equal(pulse.style.display, '');

  // Refresh backfill: control progress arrives before HTTP snapshot, then earlier steps prepend without moving tail id.
  const ctx2 = 'task-2|false|zh-CN:0';
  root.dataset.motionContext = ctx2;
  tape = view._syncLiveLossTape(root, ctx2, [], { step: 50, value: 0.12, wall_time: 200 });
  view._patchSummaryLossProfile(root, null, null, true, t, false, tape);
  assert.equal(host.hidden, true);
  const fullSnap = [{ step: 48, value: 0.2 }, { step: 49, value: 0.16 }, { step: 50, value: 0.12, wall_time: 200 }];
  tape = view._syncLiveLossTape(root, ctx2, fullSnap, { step: 50, value: 0.12, wall_time: 200 });
  view._patchSummaryLossProfile(root, { points: fullSnap }, 0.16, true, t, true, tape);
  assert.equal(host.hidden, false);
  assert.deepEqual(traces.at(-1).map(p => p.step), [48, 49, 50]);
  assert.ok(traces.at(-1)[0].id < traces.at(-1)[1].id && traces.at(-1)[1].id < traces.at(-1)[2].id);

  // Fallback to avgLossSeries when live loss/current is absent (liveTape is null),
  // then transitioning to a live tape with colliding ids (1, 2) updates dataset.vizNum.
  const ctx3 = 'task-3|false|zh-CN:0';
  root.dataset.motionContext = ctx3;
  const avgOnly = [{ step: 1, value: 0.25 }, { step: 2, value: 0.2 }];
  view._patchSummaryLossProfile(root, { points: avgOnly }, 0.2, true, t, false, null);
  assert.equal(host.hidden, false);
  assert.deepEqual(traces.at(-1).map(p => p.step), [1, 2]);
  const tapeLater = view._syncLiveLossTape(root, ctx3, [{ step: 50, value: 0.14 }, { step: 51, value: 0.11 }], { step: 51, value: 0.11 });
  view._patchSummaryLossProfile(root, { points: [{ step: 50, value: 0.14 }, { step: 51, value: 0.11 }] }, 0.12, true, t, true, tapeLater);
  assert.deepEqual(hits.children.map(node => node.dataset.vizNum), ['50', '51']);

  // Shared easing matches CSS --ease-out endpoints and fast-out profile.
  assert.equal(view._easeOutMonitor(0), 0);
  assert.equal(view._easeOutMonitor(1), 1);
  assert.ok(view._easeOutMonitor(0.5) > 0.9);
});

test('overview ResizeObservers register on panel and disconnect cleanly alongside _ddBindCtrl', () => {
  let disconnected = 0;
  let aborted = 0;
  const observers = [];
  class FakeRO {
    constructor(cb) { this.cb = cb; observers.push(this); }
    observe() {}
    disconnect() { disconnected++; }
  }
  const panel = { _overviewROs: [], querySelector: () => null };
  const stage = { addEventListener() {}, querySelector: () => null, closest: () => null };
  const card = {
    _diagnosticBound: false,
    addEventListener() {},
    querySelectorAll: () => [],
    closest: sel => (sel === '.m-tab-panel[data-tab="overview"]' ? panel : null),
    querySelector: sel => (sel === '[data-hero-chart-wrap]' ? { querySelector: () => null } : sel === '[data-hero-chart-stage]' ? stage : null),
  };
  const grid = { _vizBound: false, addEventListener() {}, querySelector: () => ({}) };
  const summaryRoot = { _overviewROs: [], querySelector: sel => (sel === '.m-live-metrics' ? grid : null) };
  const modal = { _ddModalROs: [], _ddBindCtrl: { abort() { aborted++; } } };
  const { window: isolatedWindow } = loadFrontend(['monitor/render'], {
    window: { composeAppMixins() {} },
    ResizeObserver: FakeRO,
    document: {
      querySelector: sel => (sel === '.m-tab-panel[data-tab="overview"]' ? panel : null),
      getElementById: id => (id === 'datasetDiagModalRight' ? modal : null),
    },
  });
  const app = composeMixins(
    isolatedWindow.monitorDiagnosticsMixin,
    isolatedWindow.monitorSummaryMixin,
    isolatedWindow.monitorRenderMixin,
    { _pauseDatasetDiagCharts() {}, _clearDatasetDiagImagesMarquee() {}, _releaseDatasetDiagImagesSlot() {} },
  );
  app._bindDiagnosticInteractions(card);
  app._bindSummaryVizInteractions(summaryRoot);
  assert.equal(panel._overviewROs.length, 1);
  assert.equal(summaryRoot._overviewROs.length, 1);
  app._disconnectOverviewROs();
  app._disconnectDatasetDiagUI();
  assert.equal(disconnected, 1);
  assert.equal(aborted, 1);
  assert.equal(modal._ddBindCtrl, null);
  app._disconnectOverviewROs(summaryRoot);
  assert.equal(disconnected, 2);
});
