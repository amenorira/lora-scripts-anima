const test = require('node:test');
const assert = require('node:assert/strict');
const { makeLoraResizeHarness } = require('./lora-resize-helpers.cjs');

test('buildSuggestedFilename matches backend formatting for integer ratios like 20 and decimals', () => {
  const { ctx } = makeLoraResizeHarness();
  const { buildSuggestedFilename } = ctx.window.loraResizeMath;

  assert.equal(
    buildSuggestedFilename('A.safetensors', { dynamic_method: 'sv_ratio', dynamic_param: 20, new_rank: 32, save_precision: '' }),
    'A_ratio20_max32.safetensors',
  );
  assert.equal(
    buildSuggestedFilename('A.safetensors', { dynamic_method: 'sv_ratio', dynamic_param: 10, new_rank: 16, save_precision: 'fp16' }),
    'A_ratio10_max16_fp16.safetensors',
  );
  assert.equal(
    buildSuggestedFilename('A.safetensors', { dynamic_method: 'sv_fro', dynamic_param: 0.98, new_rank: 32, save_precision: '' }),
    'A_fro0p98_max32.safetensors',
  );
  assert.equal(
    buildSuggestedFilename('A.safetensors', { dynamic_method: 'sv_cumulative', dynamic_param: 0.9500, new_rank: 16, save_precision: 'bf16' }),
    'A_cum0p95_max16_bf16.safetensors',
  );
  assert.equal(
    buildSuggestedFilename('A.safetensors', { dynamic_method: 'fixed', new_rank: 8, save_precision: '' }),
    'A_r8.safetensors',
  );
});

test('simulateModel estimates FP8 and FP64 keep-original exports using FP32 target bytes', () => {
  const { ctx } = makeLoraResizeHarness();
  const { simulateModel } = ctx.window.loraResizeMath;

  const baseLayer = {
    name: 'lora_unet_blocks_0_mlp_fc1',
    kind: 'linear',
    module_group: 'mlp',
    old_rank: 8,
    in_dim: 64,
    out_dim: 64,
    kernel_size: 1,
    alpha: 8,
    scale: 1,
    param_count_per_rank: 128,
    singular_values: [4, 3, 2, 1, 0.5, 0.25, 0.1, 0.05],
  };

  const fp8Analysis = {
    analysis_id: 'a-fp8',
    file_size_bytes: 5120,
    other_float_elems: 0,
    other_fixed_bytes: 4096,
    source_dtype: 'fp8_e4m3',
    source_dtype_bytes: 1,
    primary_dtype: null,
    resolved_preserve_precision: 'float',
    max_old_rank: 8,
    layers: [baseLayer],
  };
  const simFp8 = simulateModel(fp8Analysis, { dynamic_method: 'fixed', new_rank: 8, new_conv_rank: 0, save_precision: '' });
  assert.equal(simFp8.precision, 'float');
  assert.equal(simFp8.perLayer[0].oldBytes, 128 * 8 * 1);
  assert.equal(simFp8.perLayer[0].newBytes, 128 * 8 * 4);
  assert.equal(simFp8.estimatedSizeBytes, 4096 + 128 * 8 * 4);

  const fp64Analysis = {
    ...fp8Analysis,
    analysis_id: 'a-fp64',
    file_size_bytes: 12288,
    source_dtype: 'fp64',
    source_dtype_bytes: 8,
  };
  const simFp64 = simulateModel(fp64Analysis, { dynamic_method: 'fixed', new_rank: 8, new_conv_rank: 0, save_precision: '' });
  assert.equal(simFp64.precision, 'float');
  assert.equal(simFp64.perLayer[0].oldBytes, 128 * 8 * 8);
  assert.equal(simFp64.perLayer[0].newBytes, 128 * 8 * 4);
  assert.equal(simFp64.precisionSavedBytes, 128 * 8 * 4);
});

test('weak layers (0 < S[0] <= 1e-6) keep finite froRetained matching backend while all-zero layers yield null', () => {
  const { ctx } = makeLoraResizeHarness();
  const { simulateModel } = ctx.window.loraResizeMath;
  const { buildSpectrumData, renderSpectrumChart } = ctx.window.loraResizeCharts;

  const analysis = {
    analysis_id: 'weak-vs-zero',
    file_size_bytes: 20000,
    other_fixed_bytes: 4096,
    primary_dtype: 'fp32',
    max_old_rank: 4,
    layers: [
      {
        name: 'lora_unet_weak',
        kind: 'linear',
        module_group: 'mlp',
        old_rank: 4,
        in_dim: 16,
        out_dim: 16,
        param_count_per_rank: 32,
        singular_values: [5e-7, 5e-7, 5e-7, 5e-7],
      },
      {
        name: 'lora_unet_zero',
        kind: 'linear',
        module_group: 'mlp',
        old_rank: 4,
        in_dim: 16,
        out_dim: 16,
        param_count_per_rank: 32,
        singular_values: [0, 0, 0, 0],
      },
    ],
  };

  const sim = simulateModel(analysis, { dynamic_method: 'sv_fro', dynamic_param: 0.95, new_rank: 4, save_precision: '' });
  // Weak layer falls back to rank=1, retaining sqrt(1/4) = 0.5 Frobenius norm (matches svd.py)
  assert.equal(sim.perLayer[0].zeroFallback, true);
  assert.ok(Math.abs(sim.perLayer[0].froRetained - 0.5) < 1e-6);
  assert.equal(sim.perLayer[1].froRetained, null);
  assert.ok(Math.abs(sim.avgFroRetained - 0.5) < 1e-6);
  assert.ok(Math.abs(sim.minFroRetained - 0.5) < 1e-6);

  // All-zero spectrum must report null cumFro and omit cumFro curve instead of claiming 100%
  const zeroSpec = buildSpectrumData(sim.perLayer[1], false);
  assert.deepEqual([...zeroSpec.cumFro], [null, null, null, null]);
  const zeroHtml = renderSpectrumChart(zeroSpec, k => k);
  assert.ok(!zeroHtml.includes('lrz-curve-cumfro'));
  assert.ok(zeroHtml.includes('data-default-value="—"'));
});

test('size breakdown reports zero savings when precision upgrade prevents net size reduction', () => {
  const { ctx } = makeLoraResizeHarness();
  const { simulateModel } = ctx.window.loraResizeMath;

  const analysis = {
    analysis_id: 'fp16-to-fp32',
    file_size_bytes: 4096 + 1000 * 16 * 2,
    other_fixed_bytes: 4096,
    source_dtype: 'fp16',
    source_dtype_bytes: 2,
    primary_dtype: 'fp16',
    resolved_preserve_precision: 'fp16',
    max_old_rank: 16,
    layers: [
      {
        name: 'lora_unet_a',
        kind: 'linear',
        module_group: 'mlp',
        old_rank: 16,
        in_dim: 500,
        out_dim: 500,
        param_count_per_rank: 1000,
        singular_values: Array.from({ length: 16 }, (_, i) => 16 - i),
      },
    ],
  };

  // FP16 -> FP32 + halving rank yields identical total size (net savings = 0)
  const sim = simulateModel(analysis, { dynamic_method: 'fixed', new_rank: 8, save_precision: 'float' });
  assert.equal(sim.estimatedSizeBytes, analysis.file_size_bytes);
  assert.equal(sim.precisionSavedBytes, 0);
  assert.equal(sim.rankSavedBytes, 0);
});

test('sv_ratio sweep domain stays stable across [1.1, 1.2) and buildSuggestedFilename normalizes extensions', () => {
  const { app, ctx } = makeLoraResizeHarness();
  const { buildSuggestedFilename } = ctx.window.loraResizeMath;
  assert.equal(buildSuggestedFilename('Foo.SAFETENSORS', { dynamic_method: 'fixed', new_rank: 8 }), 'Foo_r8.safetensors');
  assert.equal(buildSuggestedFilename('model.v2', { dynamic_method: 'fixed', new_rank: 8 }), 'model_r8.safetensors');

  app.loraResizeSetAnalysis({
    analysis_id: 'ratio-domain',
    file_size_bytes: 16000,
    other_fixed_bytes: 4096,
    primary_dtype: 'fp16',
    max_old_rank: 8,
    layers: [{ name: 'l0', kind: 'linear', module_group: 'mlp', old_rank: 8, in_dim: 32, out_dim: 32, param_count_per_rank: 64, singular_values: [8, 4, 2, 1, 0.5, 0.25, 0.1, 0.05] }],
  });
  app.loraResizeSettings.dynamic_method = 'sv_ratio';
  app.loraResizeSettings.dynamic_param = 1.19;
  const sweep1 = app.loraResizeTradeoffSweep;
  app.loraResizeSettings.dynamic_param = 1.10;
  const sweep2 = app.loraResizeTradeoffSweep;
  assert.equal(sweep1.minX, 1.1);
  assert.equal(sweep2.minX, 1.1);
  assert.equal(app.loraResizeTradeoffMarker.pct, 0);
});

test('formatBytes returns dash for null or empty string instead of 0 B', () => {
  const { ctx } = makeLoraResizeHarness();
  assert.equal(ctx.window.formatBytes(null), '—');
  assert.equal(ctx.window.formatBytes(undefined), '—');
  assert.equal(ctx.window.formatBytes(''), '—');
  assert.equal(ctx.window.formatBytes(0), '0 B');
});
