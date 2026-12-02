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
