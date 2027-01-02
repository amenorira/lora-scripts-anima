const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const { TRAINING_CORE_SCRIPTS, ROOT, loadFrontend, composeMixins, trainingFieldSections } = require('./helpers.cjs');

function application(profile, values = {}) {
  const { window: w } = loadFrontend(['shared/constants', 'shared/utils', 'app/config', ...TRAINING_CORE_SCRIPTS,
    'training/toml', 'training/shape-preview', 'training/config-io'], {
    window: { TRAIN_SECTIONS: trainingFieldSections() }, document: { getElementById: () => null }, btoa, TextEncoder,
  });
  const app = Object.assign({}, w.utilsMixin, w.trainingCoreMixin, w.trainingTomlMixin,
    w.trainingShapePreviewMixin, w.trainingConfigIoMixin, {
      t: key => key, _renderTomlPreview() {}, rebuildForm() {},
      _captureProfileDraft() {}, _persistProfileDrafts() {}, _persistProfileFieldSources() {},
      trainTypes: ['anima-lora', 'moss-image-lora', 'sdxl-lora'].map(v => ({ v })),
    });
  app.form = { ...app._buildFormDefaults(profile), model_train_type: profile, ...values };
  return app;
}

function python(code, input) {
  const executable = path.join(ROOT, 'venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  const result = spawnSync(executable, ['-B', '-X', 'utf8', '-c', `
import json, sys
from tools.runtime_paths import configure_test_paths
configure_test_paths()
from backend.training.config.adapter import adapt_config
from backend.training.config.network_config import extract_network_form
data = json.load(sys.stdin)
${code}`], { cwd: ROOT, input: JSON.stringify(input), encoding: 'utf8', timeout: 30000 });
  assert.equal(result.status, 0, result.stderr || String(result.error));
  return result.stdout.trim() ? JSON.parse(result.stdout) : null;
}

test('imported prompt files survive drafts, native export, and launch without changing inline defaults', async () => {
  const file = './captions/Preview.TXT';
  for (const [key, schedule] of [['prompt_file', {sample_at_first: true}], ['sample_prompts', {}]]) {
    const raw = { model_train_type: 'moss-image-lora', [key]: file, ...schedule };
    const imported = python('from backend.training.config.config_import import import_native_training_form\nprint(json.dumps(import_native_training_form(data)))', raw);
    const app = application(raw.model_train_type);
    assert.equal(app._collectTrainingPayload().sample_prompts, undefined);
    await app._applyImportedFlatConfig(imported);
    assert.deepEqual(Array.from(app._lastConfigImportIgnoredFields), []);
    const draft = app._profileFormFromDraft(raw.model_train_type, app._buildFormDefaults(raw.model_train_type), app.form);
    assert.equal(draft.sample_prompts, file);
    app.form = draft;
    app.updateToml();
    assert.ok(app.tomlRaw.includes('sample_prompts = "./captions/Preview.TXT"'));
    const launch = app._collectTrainingPayload();
    assert.equal(launch.sample_prompts, file);
    assert.equal(launch.sample_at_first === true, !!schedule.sample_at_first);
    assert.equal(launch.sample_every_n_epochs, undefined);
    assert.equal(launch.prompt_file, undefined);
    python(`
from backend.training.config.training_config import build_training_config, extract_training_form
restored = extract_training_form(build_training_config(data, profile_id=data['model_train_type']))
assert restored['sample_prompts'] == data['sample_prompts'] == adapt_config(data)[0]['sample_prompts']
`, launch);
  }
});

test('Anima preview shares estimates across opens and retries failed estimates on reopen', async () => {
  let depth = 28;
  let requests = 0;
  let responseReady;
  let failNext = false;
  const q = { id: 'q', name: 'blocks.*.self_attn.q_proj' };
  const mlp = { id: 'mlp', name: 'blocks.*.mlp' };
  let groups = [q, mlp];
  const { window } = loadFrontend('training/shape-preview', {
    window: {}, setTimeout, clearTimeout, AbortController,
    fetch: async () => {
      requests++;
      if (responseReady) await responseReady;
      if (failNext) {
        failNext = false;
        return { ok: false, json: async () => ({ status: 'error', message: 'boom' }) };
      }
      return { ok: true, json: async () => ({ status: 'success', data: { depth, estimatedBytes: depth * 1024, groups } }) };
    },
  });
  const app = Object.assign({}, window.trainingShapePreviewMixin, {
    form: { model_train_type: 'anima-lora', network_dim: 8 },
    _openManagedModal(key) { this[key] = true; }, _closeManagedModal(key) { this[key] = false; }, $nextTick() {},
    _shapeEstimatePayload() { return { pretrained_model_name_or_path: './models/current.safetensors', network_dim: this.form.network_dim }; },
  });
  app.scheduleShapeEstimate(); // The file size estimate starts before the dialog opens.
  app.openShapePreview();
  assert.equal(app.shapePreviewMounted, true);
  await app.refreshShapeEstimate();
  assert.equal(app.shapePreviewSelected, 'q');
  app.selectShapePreview('mlp');
  app.closeShapePreview();
  app.openShapePreview();
  assert.equal(app.shapeEstimateLoading, false);
  assert.equal(app.shapeEstimate.estimatedBytes, 28 * 1024);
  app.form.network_dim = 16;
  app.scheduleShapeEstimate();
  await app.refreshShapeEstimate();
  app.form.network_dim = 8;
  app.scheduleShapeEstimate();
  assert.equal(app.shapeEstimateLoading, false);
  assert.equal(app.shapePreviewSelected, 'mlp');
  assert.equal(requests, 2);
  app.closeShapePreview();
  depth = 40;
  groups = [q];
  failNext = true;
  app.form.network_dim = 32;
  app.scheduleShapeEstimate();
  await app.refreshShapeEstimate();
  assert.equal(app.shapeEstimateError, 'boom');
  let finishRequest;
  responseReady = new Promise(resolve => { finishRequest = resolve; });
  app.openShapePreview();
  assert.equal(app.shapePreviewOpen, true);
  assert.equal(app.shapeEstimateLoading, true);
  assert.equal(app.shapeEstimateError, '');
  const pending = app.refreshShapeEstimate();
  finishRequest();
  await pending;
  assert.equal(app.shapeEstimate.estimatedBytes, 40 * 1024);
  assert.equal(app.shapePreviewSelected, 'q');
  assert.equal(requests, 4);
  app.form.network_dim = 16;
  app.scheduleShapeEstimate();
  assert.equal(app.shapeEstimateLoading, false);
});

test('native argument import survives frontend defaults, TOML export, and launch', async () => {
  const originals = [
    { model_train_type: 'anima-lora', network_module: 'lycoris.kohya', network_args:
      ['algo=lokr', 'preset=attn-mlp', 'factor=8', 'train_llm_adapter=true', 'network_reg_dims=blocks.*=8'] },
    ...['networks.lora_anima', 'networks.loha', 'networks.lokr'].map(network_module => ({
      model_train_type: 'anima-lora', network_module, network_args:
        ['train_llm_adapter=true', 'rank_dropout=0.2', 'loraplus_unet_lr_ratio=4'],
    })),
    { model_train_type: 'moss-image-lora', network_module: 'networks.lokr', network_args:
      ['factor=8', 'train_text_embedder=true', 'rank_dropout=0.2', 'network_reg_dims=layers.*=4'] },
    { model_train_type: 'sdxl-lora', network_module: 'lycoris.kohya', network_args:
      ['algo=loha', 'preset=attn-only', 'conv_dim=8', 'use_tucker=true'] },
  ];
  const forms = python('print(json.dumps([extract_network_form(form) for form in data]))', originals);
  const roundtrips = [];
  for (const form of forms) {
    const app = application(form.model_train_type);
    await app._applyImportedFlatConfig(form);
    assert.deepEqual(Array.from(app._lastConfigImportIgnoredFields), []);
    app.updateToml();
    const rawArgs = JSON.parse(app.tomlRaw.match(/^network_args = (.+)$/m)[1]);
    roundtrips.push({ launch: app._collectTrainingPayload(), tomlArgs: rawArgs });
  }
  python(`
def args(items):
    return {k: v.lower() for k, v in (item.split('=', 1) for item in items)}
for original, result in zip(data['originals'], data['roundtrips']):
    config, _ = adapt_config(result['launch'])
    actual = args(config['network_args'])
    assert actual == args(result['tomlArgs']), (actual, result)
    expected = args(original['network_args'])
    if 'train_text_embedder' in expected:
        expected['train_llm_adapter'] = expected.pop('train_text_embedder')
    assert all(actual.get(k) == v for k, v in expected.items()), (expected, actual)
`, { originals, roundtrips });
});

test('focused _shapeEstimatePayload matches _collectTrainingPayload subset across profiles without full collection', () => {
  const cases = [
    ['anima-lora', { network_module: 'networks.lora_anima', network_dim: 16, mixed_precision: 'bf16', full_bf16: true, pretrained_model_name_or_path: './dit.safetensors' }],
    ['anima-lora', { network_module: 'lycoris.kohya', lycoris_algo: 'lokr', lycoris_preset: 'attn-mlp', lokr_factor: 8, dora_wd: true, mixed_precision: 'fp16', full_bf16: true }],
    ['moss-image-lora', { network_module: 'networks.lokr', network_dim: 32, train_text_embedder: false, network_train_unet_only: false }],
    ['sdxl-lora', { network_module: 'lycoris.kohya', lycoris_algo: 'loha', conv_dim: 8, use_tucker: true, cache_text_encoder_outputs: true }],
    ['krea2-lora', { network_module: 'lycoris.kohya', lycoris_algo: 'lokr', fp8_scaled: true, convrot_int8: false, krea_target_mode: 'custom', krea_target_include: 'attn' }],
  ];
  for (const [profile, overrides] of cases) {
    const app = application(profile, overrides);
    const full = app._collectTrainingPayload();
    const expectedKeys = app._allSections()
      .filter(section => section.key === 'network')
      .flatMap(section => section.fields.map(field => field.key));
    expectedKeys.push('model_train_type', 'qwen3', 'save_precision', 'save_model_as',
      'full_bf16', 'full_fp16', 'cache_text_encoder_outputs', 'optimizer_type', 'fp8_base', 'fp8_scaled', 'convrot_int8');
    if (profile === 'anima-lora') expectedKeys.push('pretrained_model_name_or_path');
    const expected = Object.fromEntries(expectedKeys.filter(key => key in full).map(key => [key, full[key]]));

    // Ensure _shapeEstimatePayload does not call _collectTrainingPayload at all.
    app._collectTrainingPayload = () => { throw new Error('_shapeEstimatePayload must not call _collectTrainingPayload'); };
    const actual = app._shapeEstimatePayload();
    assert.deepEqual({ ...actual }, expected, `${profile} payload mismatch`);
    assert.equal(JSON.stringify(actual), JSON.stringify(expected), `${profile} signature mismatch`);
  }
});

test('training _cancelPendingPreviewTimers releases timers, aborts in-flight shape estimate, and avoids empty follow-up on leave', async () => {
  const clearedTimers = [];
  const cancelledIdle = [];
  const { window: trWin } = loadFrontend([
    ...TRAINING_CORE_SCRIPTS, 'training/shape-preview',
  ], {
    window: { cancelIdleCallback: id => cancelledIdle.push(id) },
    document: { getElementById: id => id === 'trainFormContent' ? { childElementCount: 1 } : null },
    clearTimeout: id => clearedTimers.push(id),
    AbortController,
  });
  let shapeRescheduled = 0;
  let aborted = 0;
  const trApp = composeMixins(trWin.trainingShapePreviewMixin, trWin.trainingCoreMixin, {
    _shapeEstimateTimer: 11,
    _shapeEstimateSignature: '{"dim":16}',
    _shapeEstimateBusy: false,
    shapeEstimateLoading: true,
    _tomlDebounceTimer: 22,
    _tomlPreviewIdleHandle: 33,
    _trainFormMountedRoute: 'train-basic',
    _trainFormLocale: 'en-US',
    locale: 'en-US',
    form: {},
    systemCapabilities: {},
    buildSectionNav() {},
    refreshTrainingRealtimeState() {},
    scheduleStepEstimate() {},
    scheduleShapeEstimate() { shapeRescheduled++; },
    scheduleOutputPathInfo() {},
    $nextTick() {},
    scheduleKreaDitFormatCheck() {},
  });
  trApp._cancelPendingPreviewTimers();
  assert.deepEqual(clearedTimers, [11, 22]);
  assert.deepEqual(cancelledIdle, [33]);
  assert.equal(trApp._shapeEstimateSignature, '');
  assert.equal(trApp.shapeEstimateLoading, false);
  trApp._shapeEstimateTimer = 44;
  trApp._shapeEstimateBusy = true;
  trApp.shapeEstimateLoading = true;
  trApp._shapeEstimateSignature = '{"dim":32}';
  trApp._shapeEstimateAbort = { abort() { aborted++; } };
  trApp._cancelPendingPreviewTimers();
  assert.equal(aborted, 1);
  assert.equal(trApp._shapeEstimateAbort, null);
  assert.equal(trApp._shapeEstimateSignature, '');
  assert.equal(trApp.shapeEstimateLoading, false);
  assert.equal(trApp._resumeTrainForm('train-basic'), true);
  assert.equal(shapeRescheduled, 1);

  // Full cancellation race: req1 in flight + second edit + suspendTrainForm must never send an empty-body follow-up.
  const fetchCalls = [];
  let resolveFirst;
  const { window: raceWin } = loadFrontend([
    ...TRAINING_CORE_SCRIPTS, 'training/shape-preview',
  ], {
    window: { animaUrl: p => p },
    document: { getElementById: () => null },
    AbortController,
    setTimeout: (cb, ms) => (ms === 15000 ? 999 : 123),
    clearTimeout() {},
    fetch: async (_url, opts) => {
      fetchCalls.push({ body: opts.body, signal: opts.signal });
      if (fetchCalls.length === 1) {
        await new Promise(resolve => { resolveFirst = resolve; });
        return { ok: true, json: async () => ({ status: 'success', data: { groups: [] } }) };
      }
      return { ok: true, json: async () => ({ status: 'success', data: { groups: [{ id: 'g1', name: 'blocks.*.self_attn.q_proj' }] } }) };
    },
  });
  const raceApp = composeMixins(raceWin.trainingShapePreviewMixin, raceWin.trainingCoreMixin, {
    form: { model_train_type: 'anima-lora', network_dim: 16 },
    _shapeEstimatePayload() { return { model_train_type: this.form.model_train_type, network_dim: this.form.network_dim }; },
    t: k => k,
  });
  raceApp.scheduleShapeEstimate(true);
  const req1 = raceApp.refreshShapeEstimate();
  assert.equal(fetchCalls.length, 1);
  assert.equal(raceApp._shapeEstimateBusy, true);
  // Second edit queues a newer revision while req1 is still in flight.
  raceApp.form.network_dim = 32;
  raceApp.scheduleShapeEstimate();
  assert.equal(raceApp._shapeEstimateRevision, 2);
  // Leaving the page cancels the pending timer and aborts req1.
  raceApp._cancelPendingPreviewTimers();
  assert.equal(fetchCalls[0].signal.aborted, true);
  assert.equal(raceApp.shapeEstimateLoading, false);
  assert.equal(raceApp._shapeEstimateSignature, '');
  // Settling req1 must NOT spawn an empty-body follow-up or set an error.
  resolveFirst();
  await req1;
  assert.equal(fetchCalls.length, 1);
  assert.equal(raceApp.shapeEstimateError, '');
  assert.equal(raceApp.shapeEstimateLoading, false);
  // Returning to the training page reschedules cleanly with the valid payload.
  raceApp.scheduleShapeEstimate();
  await raceApp.refreshShapeEstimate();
  assert.equal(fetchCalls.length, 2);
  assert.equal(fetchCalls[1].body, JSON.stringify({ model_train_type: 'anima-lora', network_dim: 32 }));
  assert.equal(raceApp.shapeEstimateError, '');
  assert.equal(raceApp.shapeEstimateLoading, false);
});
