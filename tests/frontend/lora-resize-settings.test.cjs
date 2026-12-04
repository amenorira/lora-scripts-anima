const test = require('node:test');
const assert = require('node:assert/strict');
const { makeLoraResizeHarness } = require('./lora-resize-helpers.cjs');

test('form steppers respect rank limits and the convolution follow setting', () => {
  const { app } = makeLoraResizeHarness();
  const controls = app.loraResizeFormControls();
  controls.stepField('new_rank', 300);
  assert.equal(app.loraResizeSettings.new_rank, 256);
  controls.stepField('new_rank', -300);
  assert.equal(app.loraResizeSettings.new_rank, 1);
  controls.stepField('new_conv_rank', -1);
  assert.equal(app.loraResizeSettings.new_conv_rank, 0);
});

test('loraResizePresetItems exposes base presets and appends recommended only when analysis has a recommendation', () => {
  const { app } = makeLoraResizeHarness();
  assert.deepEqual(
    [...app.loraResizePresetItems().map(item => item.key)],
    ['mild', 'balanced', 'compact'],
  );

  app.loraResizeSetAnalysis({
    analysis_id: 'preset-test',
    file_size_bytes: 20000,
    other_fixed_bytes: 4096,
    primary_dtype: 'fp16',
    max_old_rank: 8,
    layers: [
      {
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
        singular_values: [8, 4, 2, 1, 0.5, 0.25, 0.1, 0.05],
      },
    ],
  });
  const withAnalysis = app.loraResizePresetItems();
  assert.deepEqual([...withAnalysis.map(item => item.key)], ['mild', 'balanced', 'compact', 'recommended']);
  assert.equal(withAnalysis[3].recommended, true);
  assert.ok(withAnalysis[0].preview.includes('%'));
});

test('loraResizeApplyPreset persists dynamic_method even when dynamic_param already matches default', () => {
  const { app, localStorage } = makeLoraResizeHarness();
  app.loraResizeSetField('dynamic_method', 'sv_ratio');
  app.loraResizeSetField('dynamic_param', 6);
  assert.ok(localStorage.getItem('anima-lora-resize-settings').includes('"dynamic_method":"sv_ratio"'));

  // Switching to balanced (sv_fro, 0.98) resets dynamic_param to 0.98 inside dynamic_method handler,
  // so the second setField sees Object.is(0.98, 0.98); preset helper must still persist sv_fro.
  app.loraResizeApplyPreset('balanced');
  const saved = JSON.parse(localStorage.getItem('anima-lora-resize-settings'));
  assert.equal(saved.dynamic_method, 'sv_fro');
  assert.equal(saved.dynamic_param, 0.98);
});

test('output directory survives reload unless legacy settings explicitly request the source directory', async () => {
  async function load(saved) {
    const { app, localStorage } = makeLoraResizeHarness();
    app.loraResizeRequest = async path => path === '/defaults'
      ? { default_device: 'cpu', default_output_dir: './output' } : null;
    if (saved) localStorage.setItem('anima-lora-resize-settings', JSON.stringify(saved));
    await app.buildLoraResizeForm();
    return { app, localStorage };
  }
  const { app, localStorage } = await load();
  for (const output_dir of ['./output', '', 'D:/custom_out']) {
    app.loraResizeSetField('output_dir', output_dir);
    const saved = JSON.parse(localStorage.getItem('anima-lora-resize-settings'));
    assert.equal((await load(saved)).app.loraResizeSettings.output_dir, output_dir);
  }
  const legacy = { output_dir: './output', new_rank: 16 };
  assert.equal((await load(legacy)).app.loraResizeSettings.output_dir, './output');
  const sameDir = (await load({ ...legacy, same_dir_as_source: true })).app.loraResizeSettings;
  assert.equal(sameDir.output_dir, '');
  assert.equal(sameDir.new_rank, 16);
});
