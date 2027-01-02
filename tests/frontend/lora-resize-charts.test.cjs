const test = require('node:test');
const assert = require('node:assert/strict');
const { makeLoraResizeHarness } = require('./lora-resize-helpers.cjs');
const { loadFrontend, composeMixins, createMemoryStorage } = require('./helpers.cjs');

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

test('lora-resize memoizes presets and Distribution SVG while syncing selection in place', () => {
  let simCalls = 0;
  let distCalls = 0;
  const { window } = loadFrontend(['lora-resize/settings', 'lora-resize/interactions', 'lora-resize/simulation'], {
    window: {
      loraResizeMath: {
        simulateModel() { simCalls++; return { sizeReductionPercent: 25, avgFroRetained: 0.98 }; },
      },
      loraResizeCharts: {
        renderDistributionChart() { distCalls++; return '<svg><g data-layer-name="a"></g><g data-layer-name="b"></g></svg>'; },
      },
    },
    localStorage: createMemoryStorage(),
  });
  const app = composeMixins(window.loraResizeSettingsMixin, window.loraResizeInteractionsMixin, window.loraResizeSimulationMixin, {
    loraResizeAnalysis: { analysis_id: 'aid-1', path: '/m.safetensors', layers: [{ name: 'a' }, { name: 'b' }] },
    loraResizeSettings: { dynamic_method: 'sv_fro', dynamic_param: 0.98, new_rank: 16, new_conv_rank: 0, save_precision: 'fp16', model: '/m.safetensors' },
    loraResizeSimulation: { estimatedSizeBytes: 1000, avgFroRetained: 0.98 },
    loraResizeTradeoffSweep: null,
    loraResizeDistView: 'rank',
    loraResizeDistSort: 'index',
    loraResizeSelectedLayerName: 'a',
    loraResizeTradeoffDragging: false,
    locale: 'zh-CN',
    localeRevision: 0,
    _loraResizeEffectiveNumericSettings: () => ({ new_rank: 16, new_conv_rank: 0 }),
    loraResizeT: k => k,
    loraResizeFormatPct: v => `${(v * 100).toFixed(1)}%`,
    loraResizeSortedDistLayers: () => [{ name: 'a' }, { name: 'b' }],
    _loraResizeMatchesCurrentModel: () => true,
    t: k => k,
    loraResizeGroupLabel: g => g,
  });

  app.loraResizePresetItems();
  app.loraResizePresetItems();
  assert.equal(simCalls, 3); // mild/balanced/compact computed once

  app.loraResizeDistributionHtml();
  app.loraResizeSelectedLayerName = 'b';
  app.loraResizeDistributionHtml();
  assert.equal(distCalls, 1);

  const nodes = [
    { dataset: { layerName: 'a' }, active: true, classList: { toggle(_, v) { this.owner.active = v; } } },
    { dataset: { layerName: 'b' }, active: false, classList: { toggle(_, v) { this.owner.active = v; } } },
  ];
  nodes[0].classList.owner = nodes[0];
  nodes[1].classList.owner = nodes[1];
  app.loraResizeSyncDistSelection({ querySelectorAll: () => nodes });
  assert.equal(nodes[0].active, false);
  assert.equal(nodes[1].active, true);

  // Re-analysis invalidates both caches
  app.loraResizeSetAnalysis({ analysis_id: 'aid-2', path: '/m.safetensors', layers: [{ name: 'a' }, { name: 'b' }] });
  app.loraResizePresetItems();
  app.loraResizeDistributionHtml();
  assert.equal(simCalls, 6);
  assert.equal(distCalls, 2);
});
