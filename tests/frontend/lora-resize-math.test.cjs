const test = require('node:test');
const assert = require('node:assert/strict');
const { makeLoraResizeHarness } = require('./lora-resize-helpers.cjs');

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
