const { test } = require('node:test');
const assert = require('node:assert/strict');
const { loadGlobalFrontend } = require('./helpers.cjs');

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
  ]);
  assert.equal(resumed.length, 1);
  assert.equal(resumed[0].step, 5);
  assert.equal(resumed[0].speedSec, 2.2);

  assert.equal(view._mergeMonitorPerfSamples(updated, initial), updated);
});
