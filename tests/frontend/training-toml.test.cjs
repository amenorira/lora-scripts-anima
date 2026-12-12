const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { ROOT, TRAINING_CORE_SCRIPTS, loadFrontend, trainingFieldSections } = require('./helpers.cjs');

function preview(profile, module, overrides = {}) {
  const context = loadFrontend(['shared/constants', 'shared/utils', 'app/config', ...TRAINING_CORE_SCRIPTS, 'training/toml'], {
    window: { TRAIN_SECTIONS: trainingFieldSections() }, document: { getElementById: () => null, querySelector: () => null }, setTimeout, clearTimeout,
  });
  const w = context.window;
  const form = Object.fromEntries(w.getVisibleSections(profile).flatMap(s => s.fields).map(f => [f.key, f.default]));
  Object.assign(form, { model_train_type: profile, network_module: module, lycoris_algo: 'lokr',
    rank_dropout: 0.2, conv_dim: 8, conv_alpha: 4, lokr_factor: 4, use_tucker: true }, overrides);
  const app = Object.assign({}, w.utilsMixin, w.trainingCoreMixin, w.trainingTomlMixin, {
    form, t: key => key, _renderTomlPreview() {},
  });
  app.updateToml();
  const match = app.tomlRaw.match(/^network_args = (.*)$/m);
  return { app, context, text: app.tomlRaw, args: match ? JSON.parse(match[1]) : [] };
}


test('only preview keys navigate and selecting TOML text does not move form focus', () => {
  const { app, context } = preview('anima-lora', 'networks.lora_anima');
  const events = {}, jumps = [];
  const panel = { addEventListener(type, callback) { events[type] = callback; } };
  app.focusTrainingField = (key, options) => jumps.push([key, options.highlight]);
  const lines = ['# training', 'max_train_epochs = 20'];
  assert.doesNotMatch(app._highlightToml(lines), /<button/);
  assert.match(app._highlightToml(lines, true), /<button [^>]+aria-label="max_train_epochs"/);
  app._bindTomlPreviewInteraction(panel);
  let selection = '';
  context.window.getSelection = () => selection;
  const click = paramKey => events.click({ target: {
    closest: () => paramKey && { closest: () => ({ dataset: { paramKey } }) },
  } });
  click(null);
  click('max_train_epochs');
  click('network_args');
  selection = 'learning_rate = 1e-4';
  click('learning_rate');
  assert.deepEqual(jumps, [['max_train_epochs', false], ['network_module', false]]);
});

test('AdaLN preview merges the registry rule with custom patterns once', () => {
  const { context, args } = preview('anima-lora', 'networks.lora_anima', {
    train_adaln: true, network_args_custom: "include_patterns=['custom']",
  });
  const field = context.window.getVisibleSections('anima-lora').flatMap(s => s.fields).find(f => f.key === 'train_adaln');
  assert.deepEqual(args.filter(a => a.startsWith('include_patterns=')), ["include_patterns=['custom', '" + field.includePattern + "']"]);
});

test('train_mlp defaults on before train_adaln and emits exclusions only when disabled', () => {
  const enabled = preview('anima-lora', 'networks.lora_anima');
  const fields = enabled.context.window.getVisibleSections('anima-lora').find(s => s.key === 'network').fields;
  const mlpIdx = fields.findIndex(f => f.key === 'train_mlp');
  const adalnIdx = fields.findIndex(f => f.key === 'train_adaln');
  assert.ok(mlpIdx >= 0 && mlpIdx < adalnIdx);
  assert.equal(fields[mlpIdx].default, true);
  assert.equal(enabled.args.some(a => a.startsWith('exclude_patterns=')), false);
  assert.doesNotMatch(enabled.text, /^train_mlp\s*=/m);

  const disabled = preview('anima-lora', 'networks.lora_anima', {
    train_mlp: false, network_args_custom: "exclude_patterns=['^custom\\\\.layer$']",
  });
  assert.deepEqual(
    disabled.args.filter(a => a.startsWith('exclude_patterns=')),
    ["exclude_patterns=['^custom\\\\.layer$', '^blocks\\\\.\\\\d+\\\\.mlp\\\\..*']"],
  );
  assert.equal(disabled.app._tomlPreviewOutputKey('train_mlp'), 'network_args');

  const mossDisabled = preview('moss-image-lora', 'networks.lora_generic', { train_mlp: false });
  assert.deepEqual(
    mossDisabled.args.filter(a => a.startsWith('exclude_patterns=')),
    ["exclude_patterns=['^layers\\\\.\\\\d+\\\\.proj\\\\.ffn_.*']"],
  );

  const lycoDisabled = preview('anima-lora', 'lycoris.kohya', {
    lycoris_preset: 'full', train_mlp: false,
  });
  const lycoLine = lycoDisabled.app.lycorisConfigPreview().split('\n').find(s => s.startsWith('exclude_name = '));
  assert.ok(lycoLine && lycoDisabled.text.includes('# ' + lycoLine));
  assert.deepEqual(JSON.parse(lycoLine.split(' = ')[1]), ['^blocks\\.\\d+\\.mlp(\\.|$)']);
  assert.equal(lycoDisabled.args.some(a => a.startsWith('exclude_patterns=')), false);
});

test('LyCORIS previews share registry exclusions without changing network_args', () => {
  for (const adaln of [false, true]) {
    const { app, text, args } = preview('anima-lora', 'lycoris.kohya', {
      lycoris_preset: 'attn-mlp', lycoris_anima_sd_default: true, lycoris_anima_train_adaln: adaln,
    });
    const line = app.lycorisConfigPreview().split('\n').find(s => s.startsWith('exclude_name = '));
    assert.ok(line && text.includes('# ' + line));
    const patterns = JSON.parse(line.split(' = ')[1]);
    assert.deepEqual(patterns, ['^x_embedder\\.', '^t_embedder\\.', '^final_layer\\.', ...(adaln ? [] : ['.*_modulation.*'])]);
    assert.equal(args.some(item => item.startsWith('exclude_name=')), false);
  }
});

test('all profiles submit raw form fields through the common launch boundary', async () => {
  for (const profile of ['anima-lora', 'sdxl-lora', 'krea2-lora']) {
    const { app, context } = preview(profile, 'networks.lora_anima', { weight_decay: 0.04 });
    let submitted, accepted;
    context.fetch = async (url, request) => {
      assert.equal(url, '/api/run');
      submitted = JSON.parse(request.body);
      return { ok: true, json: async () => ({ status: 'success', data: { task_id: 'owned-task' } }) };
    };
    Object.assign(app, {
      validateForm: () => true, refreshOutputPathInfo: async () => ({ available: true, writable: true }),
      refreshStepEstimate: async () => ({ total_steps: 10 }), ensureKreaDitFormat: async () => true, toast() {},
      _acceptTrainingStart: data => { accepted = data.task_id; },
    });
    await app.startTraining();
    assert.equal(submitted.model_train_type, profile);
    assert.deepEqual(submitted._form_state, JSON.parse(JSON.stringify(app.form)));
    assert.equal(accepted, 'owned-task');
    assert.equal(app.trainingStarting, false);
    if (profile !== 'krea2-lora') {
      assert.equal(submitted.weight_decay, app.form.weight_decay);
      assert.equal(submitted.optimizer_args, undefined);
    }
  }
});

test('vram_limit_fraction sits last in performance, steps safely from empty, and exports TOML floats', () => {
  for (const [profile, module] of [
    ['sdxl-lora', 'networks.lora'],
    ['anima-lora', 'networks.lora_anima'],
    ['moss-image-lora', 'networks.lora_generic'],
  ]) {
    const { app, context } = preview(profile, module, {
      pretrained_model_name_or_path: './models/base.safetensors',
      vae: './models/vae.safetensors',
      text_encoder: './models/te.safetensors',
    });
    Object.assign(app, { $nextTick: fn => fn(), focusTrainingField() {} });
    const perfFields = context.window.getVisibleSections(profile).find(s => s.key === 'performance').fields;
    assert.equal(perfFields.at(-1).key, 'vram_limit_fraction');
    assert.doesNotMatch(app.tomlRaw, /^vram_limit_fraction\s*=/m);

    app.stepField('vram_limit_fraction', -0.05);
    assert.equal(app.form.vram_limit_fraction, '');

    app.stepField('vram_limit_fraction', 0.05);
    assert.equal(app.form.vram_limit_fraction, 0.9);

    app.form.vram_limit_fraction = '';
    app.applyFieldQuickAction('vram_limit_fraction', 0);
    assert.equal(app.form.vram_limit_fraction, 0.9);
    app.updateToml();
    assert.match(app.tomlRaw, /^vram_limit_fraction = 0\.9$/m);

    app.stepField('vram_limit_fraction', 0.05);
    app.stepField('vram_limit_fraction', 0.05);
    assert.equal(app.form.vram_limit_fraction, 1);
    app.updateToml();
    assert.match(app.tomlRaw, /^vram_limit_fraction = 1\.0$/m);
    assert.equal(app.validateForm(), true);

    for (const invalid of [0, -0.05, 1.05]) {
      app.form.vram_limit_fraction = invalid;
      assert.equal(app.validateForm(), false);
      assert.ok(app.formErrors.vram_limit_fraction);
    }
  }

  const krea = preview('krea2-lora', 'networks.lora_krea2');
  const kreaPerfKeys = krea.context.window.getVisibleSections('krea2-lora')
    .find(s => s.key === 'performance').fields.map(f => f.key);
  assert.ok(!kreaPerfKeys.includes('vram_limit_fraction'));
});
