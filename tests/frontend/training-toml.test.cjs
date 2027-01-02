const test = require('node:test');
const assert = require('node:assert/strict');
const { TRAINING_CORE_SCRIPTS, loadFrontend, composeMixins, trainingFieldSections } = require('./helpers.cjs');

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

test('train_mlp defaults on and emits exclusions only when disabled', () => {
  const enabled = preview('anima-lora', 'networks.lora_anima');
  const fields = enabled.context.window.getVisibleSections('anima-lora').find(s => s.key === 'network').fields;
  const mlpField = fields.find(f => f.key === 'train_mlp');
  assert.ok(mlpField);
  assert.equal(mlpField.default, true);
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

test('_flashTomlLine uses WAAPI without leaving persistent classes and cancels prior flashes', () => {
  const { app, context } = preview('anima-lora', 'networks.lora_anima');
  const calls = [];
  let reduce = false;
  context.window.matchMedia = () => ({ matches: reduce });
  const content = {
    classList: {
      add() { assert.fail('must not leave persistent flash class on DOM'); },
    },
    animate(keyframes, options) {
      const anim = { keyframes, options, cancelled: false, cancel() { this.cancelled = true; this.oncancel?.(); } };
      calls.push(anim);
      return anim;
    },
  };
  const line = { querySelector: sel => sel === '.toml-line-content' ? content : null };

  app._flashTomlLine(line);
  assert.equal(calls.length, 1);
  assert.ok(calls[0].options.duration > 0);
  assert.equal(content._tomlFlashAnim, calls[0]);

  reduce = true;
  app._flashTomlLine(line);
  assert.equal(calls.length, 2);
  assert.equal(calls[0].cancelled, true);
  assert.ok(calls[1].options.duration > 0 && calls[1].options.duration < calls[0].options.duration);

  calls[1].onfinish();
  assert.equal(content._tomlFlashAnim, null);
});

test('non-Krea TOML preview skips non-finite numbers and escapes newlines', () => {
  let capturedLines = [];
  const { window } = loadFrontend(['training/toml'], {
    window: {
      getVisibleSections: () => [{
        key: 'general',
        fields: [
          { key: 'bad_num', type: 'number' },
          { key: 'inf_num', type: 'number' },
          { key: 'note', type: 'text' },
        ],
      }],
    },
  });
  const app = composeMixins(window.trainingTomlMixin, {
    form: { model_train_type: 'anima-lora', bad_num: NaN, inf_num: Infinity, str_inf: 'Infinity', note: 'line1\r\nline2' },
    _allSections: () => [{ key: 'general', fields: [{ key: 'bad_num', type: 'number' }, { key: 'inf_num', type: 'number' }, { key: 'str_inf', type: 'number' }, { key: 'note', type: 'text' }] }],
    _fieldShowIfMet: () => true,
    _coerceNum: v => (v === 'Infinity' ? Infinity : v),
    t: k => k,
    _renderTomlPreview(lines) { capturedLines = lines; },
  });
  app.updateToml();
  const joined = capturedLines.join('\n');
  assert.doesNotMatch(joined, /bad_num/);
  assert.doesNotMatch(joined, /inf_num/);
  assert.doesNotMatch(joined, /str_inf/);
  assert.match(joined, /note = "line1\\r\\nline2"/);
});
