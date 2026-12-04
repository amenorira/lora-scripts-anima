const test = require('node:test');
const assert = require('node:assert/strict');
const { makeLoraResizeHarness } = require('./lora-resize-helpers.cjs');

test('getTradeoffMarker uses exact current simulation metrics instead of nearest sweep sample', () => {
  const { ctx } = makeLoraResizeHarness();
  const { getTradeoffMarker } = ctx.window.loraResizeCharts;

  const sweep = {
    method: 'sv_ratio',
    minX: 1.2,
    maxX: 30,
    points: [
      { x: 1.2, avgFro: 0.7, minFro: 0.6, sizePercent: 25, estimatedBytes: 1024 },
      { x: 10.0, avgFro: 0.99, minFro: 0.98, sizePercent: 90, estimatedBytes: 4096 },
    ],
  };
  const currentSim = {
    avgFroRetained: 0.885,
    minFroRetained: 0.812,
    sizeRatio: 0.5,
    estimatedSizeBytes: 2048,
  };
  const marker = getTradeoffMarker(sweep, 3.0, currentSim);
  assert.equal(marker.values[0], '3.0x');
  assert.equal(marker.values[1], '88.5%');
  assert.equal(marker.values[2], '81.2%');
  assert.equal(marker.values[3], '50.0% (2.0 KB)');
});

test('buildSpectrumData keeps positive bars visible on log axis when max singular value < 1e-6', () => {
  const { ctx } = makeLoraResizeHarness();
  const { buildSpectrumData } = ctx.window.loraResizeCharts;

  const tinySpec = buildSpectrumData({
    singularValues: [5e-7, 2.5e-7, 5e-8, 5e-11],
    newRank: 2,
  }, true);
  assert.equal(tinySpec.normS[0], 1);
  assert.ok(tinySpec.normS[1] > 0.9, `expected second bar > 0.9, got ${tinySpec.normS[1]}`);
  assert.ok(tinySpec.normS[2] > 0.7, `expected third bar > 0.7, got ${tinySpec.normS[2]}`);
  assert.equal(tinySpec.normS[3], 0);

  const zeroSpec = buildSpectrumData({ singularValues: [0, 0, 0], newRank: 1 }, true);
  assert.deepEqual(zeroSpec.normS, [0, 0, 0]);
});

test('fixed-mode spectrum click on conv2d layer updates new_conv_rank when set independently', () => {
  const { app, toasts } = makeLoraResizeHarness();
  app.loraResizeSettings.dynamic_method = 'fixed';
  app.loraResizeSettings.new_rank = 16;
  app.loraResizeSettings.new_conv_rank = 8;
  app._loraResizeFields = {
    new_rank: { min: 1, max: 256 },
    new_conv_rank: { min: 0, max: 256 },
  };
  app.loraResizeSetAnalysis({
    analysis_id: 'conv-test',
    file_size_bytes: 10000,
    other_fixed_bytes: 4096,
    primary_dtype: 'fp16',
    max_old_rank: 16,
    layers: [
      {
        name: 'lora_unet_conv_in',
        kind: 'conv2d',
        module_group: 'conv',
        old_rank: 16,
        in_dim: 16,
        out_dim: 32,
        kernel_size: 3,
        alpha: 16,
        scale: 1,
        param_count_per_rank: 176,
        singular_values: [5, 4, 3, 2, 1, 0.5],
      },
    ],
  });
  app.loraResizeSelectedLayerName = 'lora_unet_conv_in';

  const fakeEvent = { target: { closest: () => ({ dataset: { svIndex: '4' } }) } };
  app.loraResizeSpectrumClick(fakeEvent);
  assert.equal(app.loraResizeSettings.new_conv_rank, 4);
  assert.equal(app.loraResizeSettings.new_rank, 16);
  assert.equal(toasts[toasts.length - 1].msg, 'loraResize.spectrumAppliedConvRank');

  // When new_conv_rank is 0 (follows linear), clicking conv2d spectrum updates new_rank
  app.loraResizeSettings.new_conv_rank = 0;
  app.loraResizeSpectrumClick({ target: { closest: () => ({ dataset: { svIndex: '3' } }) } });
  assert.equal(app.loraResizeSettings.new_rank, 3);
  assert.equal(app.loraResizeSettings.new_conv_rank, 0);
});

test('single-rank trade-off chart and n=1 spectrum render visible paths without NaN', () => {
  const { ctx } = makeLoraResizeHarness();
  const { computeTradeoffSweep } = ctx.window.loraResizeMath;
  const { renderTradeoffChart, buildSpectrumData, renderSpectrumChart } = ctx.window.loraResizeCharts;

  const analysis = {
    analysis_id: 'rank-1',
    file_size_bytes: 8192,
    other_fixed_bytes: 4096,
    primary_dtype: 'fp16',
    max_old_rank: 1,
    layers: [
      {
        name: 'lora_unet_r1',
        kind: 'linear',
        module_group: 'self_attn',
        old_rank: 1,
        in_dim: 32,
        out_dim: 32,
        param_count_per_rank: 64,
        singular_values: [2.5],
      },
    ],
  };

  const sweep = computeTradeoffSweep(analysis, { dynamic_method: 'fixed', new_rank: 1, save_precision: '' });
  const html = renderTradeoffChart(sweep, k => k);
  assert.ok(!html.includes('NaN'));
  assert.ok(html.includes(' L '), 'single-point tradeoff curve should render as a visible segment');
  assert.equal((html.match(/class="lrz-xtick/g) || []).length, 1);

  const spec = buildSpectrumData({ singularValues: [2.5], newRank: 1 }, false);
  const specHtml = renderSpectrumChart(spec, k => k);
  assert.ok(!specHtml.includes('NaN'));
  assert.ok(specHtml.includes('M 0,0.00 L 100,0.00'));
});

test('Chart A drag skips localStorage writes and flushes final position on pointerup', () => {
  const { app, localStorage } = makeLoraResizeHarness();
  app.loraResizeSetAnalysis({
    analysis_id: 'drag-test',
    file_size_bytes: 16000,
    other_fixed_bytes: 4096,
    primary_dtype: 'fp16',
    max_old_rank: 16,
    layers: [{ name: 'l0', kind: 'linear', module_group: 'mlp', old_rank: 16, in_dim: 32, out_dim: 32, param_count_per_rank: 64, singular_values: Array.from({ length: 16 }, (_, i) => 16 - i) }],
  });
  app.loraResizeSettings.dynamic_method = 'fixed';
  app.loraResizeSettings.new_rank = 16;

  // Prime Chart B cache
  const initialDist = app.loraResizeDistributionHtml();
  assert.ok(initialDist.length > 0);
  const savedBefore = localStorage.getItem('anima-lora-resize-settings');

  // Simulate pointerdown at 50% -> dragging starts, no localStorage write, Chart B reuses cache
  const fakePlot = { getBoundingClientRect: () => ({ left: 0, width: 100 }) };
  app.loraResizeTradeoffPointerDown({
    button: 0,
    pointerId: 1,
    clientX: 50,
    target: { closest: () => fakePlot },
    currentTarget: { setPointerCapture: () => {} },
  });
  assert.equal(app.loraResizeTradeoffDragging, true);
  assert.equal(localStorage.getItem('anima-lora-resize-settings'), savedBefore);
  assert.equal(app.loraResizeDistributionHtml(), initialDist);

  // Move pointer to 25% (queues rAF) and release before rAF runs -> pointerup must flush it & persist
  app.loraResizeTradeoffPointerMove({ clientX: 25 });
  assert.notEqual(app._loraResizeTradeoffRaf, null);
  app.loraResizeTradeoffPointerUp();
  assert.equal(app.loraResizeTradeoffDragging, false);
  assert.equal(app.loraResizeSettings.new_rank, 5);
  assert.ok(localStorage.getItem('anima-lora-resize-settings').includes('"new_rank":5'));

  // Single click without moving (no pending rAF) must still persist on pointerup
  app.loraResizeTradeoffPointerDown({
    button: 0,
    pointerId: 2,
    clientX: 75,
    target: { closest: () => fakePlot },
    currentTarget: { setPointerCapture: () => {} },
  });
  assert.equal(app._loraResizeTradeoffRaf, null);
  app.loraResizeTradeoffPointerUp();
  assert.equal(app.loraResizeTradeoffDragging, false);
  assert.equal(app.loraResizeSettings.new_rank, 12);
  assert.ok(localStorage.getItem('anima-lora-resize-settings').includes('"new_rank":12'));
});
