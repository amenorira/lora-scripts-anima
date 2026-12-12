const test = require('node:test');
const assert = require('node:assert/strict');
const { TRAINING_CORE_SCRIPTS, loadFrontend, composeMixins, response, readRepo } = require('./helpers.cjs');

const dictionary = JSON.parse(readRepo('frontend/i18n/en-US.json'));

function t(key) {
  return key.split('.').reduce((value, part) => value?.[part], dictionary) ?? key;
}

test('invalid output names block training and focus the field', async () => {
  const requests = [], focused = [];
  const { window } = loadFrontend(['shared/utils', ...TRAINING_CORE_SCRIPTS, 'training/toml'], {
    window: { TRAIN_GROUP_MAP: {} }, fetch: url => requests.push(url),
  });
  const app = composeMixins(window.utilsMixin, window.trainingCoreMixin, window.trainingTomlMixin, {
    form: { model_train_type: 'sdxl-lora', output_name: 'my_lora' },
    formErrors: {}, formDefaults: { output_name: 'my_lora' },
    _allSections: () => [], t,
    _enforceCheckpointingUiConstraints() {}, _enforceMossTextEncoderFreeze() {}, scheduleStepEstimate() {},
    $nextTick: fn => fn(), focusTrainingField: key => focused.push(key), toast() {},
  });

  const invalidValues = [...'<>:"/\\|?*', '\x00', '\x1f'].map(ch => 'portraits' + ch + 'v2');
  invalidValues.push('.', '..', ' .. ');
  for (const invalid of invalidValues) {
    app.form.output_name = invalid;
    app._refreshTrainingOptionErrors();
    assert.equal(app.formErrors.output_name, app.t('field.outputNameCharacterError'));
    await app.startTraining();
    assert.equal(app.formErrors.output_name, app.t('field.outputNameCharacterError'));
  }
  assert.deepEqual(focused, invalidValues.map(() => 'output_name'));
  assert.deepEqual(requests, []);
  for (const name of ['portrait_v2', 'my.lora', '人像 portraits_v2.1']) {
    app.form.output_name = name;
    app._refreshTrainingOptionErrors();
    assert.ok(!app.formErrors.output_name, name);
    assert.equal(app.validateForm(), true, name);
  }
});

function outputFixture() {
  const confirms = [];
  const fetchCalls = [];
  const toasts = [];
  const downloads = [];
  const errors = [];
  const files = [
    { name: 'a.safetensors', path: 'a.safetensors', category: 'model', size: 2 * 1024 ** 3 },
    { name: 'b.safetensors', path: 'b.safetensors', category: 'model', size: 1024 ** 3 },
    { name: 'task_meta.json', path: 'task_meta.json', category: 'config', size: 512 * 1024 ** 2, deletable: false },
  ];
  let remaining = files;
  const { window } = loadFrontend(['shared/utils', 'monitor/outputs', 'monitor/artifacts-render'], {
    window: { location: { protocol: 'https:', host: 'host', hostname: 'host', pathname: '/p/' } },
    URL, URLSearchParams, AbortController, setTimeout, clearTimeout,
    document: { baseURI: 'https://host/p/' },
    fetch: async (url, opts) => {
      fetchCalls.push({ url, method: opts?.method || 'GET', body: opts?.body });
      if (url.includes('/outputs/delete')) {
        const deleted = JSON.parse(opts.body).files.filter(path => !errors.some(e => e.file === path));
        remaining = remaining.filter(f => !deleted.includes(f.path));
        return { ok: true, json: async () => ({ status: 'success', deleted, errors }) };
      }
      return response(remaining);
    },
  });
  window.triggerSafeDownload = url => downloads.push(url);
  const app = composeMixins(window.utilsMixin, window.monitorOutputsMixin, window.monitorArtifactsRenderMixin, {
    selectedRunDir: null,
    monitorData: { state: 'RUNNING', run_dir: 'output/run_1', artifact_available: true },
    trainingActive: true,
    outputFiles: files, outputFilesSelected: {},
    _outputFilesRunDir: 'output/run_1', _outputFilesRequestSeq: 0,
    _outputCountVersion: 0, outputFilesVersion: 0,
    _outputFilesLoaded: true,
    outputFilesLoading: false,
    outputFilesError: '',
    outputSearch: '',
    outputFilter: 'all',
    escapeJsString: s => String(s || ''),
    get currentOutputRunDir() { return 'output/run_1'; },
    currentArtifactData() { return this.runDetailData || this.monitorData; },
    renderDashboard() {},
    t,
    toast: (msg, type, opts) => toasts.push({ msg, type, opts }),
    openConfirm(opts) { confirms.push(opts); },
  });
  return { app, confirms, fetchCalls, downloads, toasts, errors };
}

test('running outputs are protected and confirmed deletion refreshes the file list', async () => {
  const { app, confirms, fetchCalls, toasts, errors } = outputFixture();
  app.outputFilesSelected = { 'a.safetensors': true };
  app.deleteSelectedOutputs();
  assert.equal(confirms.length, 0);

  // While RUNNING: selected bytes shown, delete button hidden.
  const runningHtml = app._renderOutputsTab(k => app.t('monitor.' + k));
  assert.match(runningHtml, /2\.0 GB/);
  assert.doesNotMatch(runningHtml, /id="outputDeleteSelected"/);

  // When FINISHED: delete button appears and invokes openConfirm; cancelling leaves outputs untouched, confirming POSTs delete.
  app.trainingActive = false;
  app.monitorData.state = 'FINISHED';
  const finishedHtml = app._renderOutputsTab(k => app.t('monitor.' + k));
  assert.match(finishedHtml, /id="outputDeleteSelected"/);

  // Cancelled path: openConfirm called, onConfirm NOT invoked -> no delete fetch, selection intact.
  app.deleteSelectedOutputs();
  assert.equal(confirms.length, 1);
  assert.equal(confirms[0].tone, 'danger');
  assert.match(confirms[0].message, /2\.0 GB/);
  assert.equal(confirms[0].details, undefined);
  assert.deepEqual(JSON.parse(JSON.stringify(confirms[0].fields)), [{ label: 'Files to delete', items: ['a.safetensors'] }]);
  assert.equal(fetchCalls.length, 0);
  assert.equal(app.outputFilesSelected['a.safetensors'], true);

  // Confirmed path: invoking onConfirm sends POST delete and clears selection.
  await confirms[0].onConfirm();

  const delCall = fetchCalls.find(c => c.url === '/p/api/monitor/outputs/delete');
  assert.ok(delCall);
  assert.deepEqual(JSON.parse(delCall.body), { run_dir: 'output/run_1', files: ['a.safetensors'] });
  assert.equal(app.outputFilesSelected['a.safetensors'], undefined);
  assert.equal(toasts.at(-1).type, 'success');
  assert.equal(app.outputFilesLoading, false);
  assert.deepEqual(app.outputFiles.map(f => f.path), ['b.safetensors', 'task_meta.json']);

  // Verify all selected files (>20) are passed without truncation via fields[].items.
  const manyFiles = Array.from({ length: 25 }, (_, i) => ({
    name: `ckpt_${i}.safetensors`, path: `ckpt_${i}.safetensors`, category: 'model', size: 1024 * 1024,
  }));
  app.outputFiles = manyFiles;
  app.outputFilesSelected = Object.fromEntries(manyFiles.map(f => [f.path, true]));
  app.deleteSelectedOutputs();
  assert.equal(confirms.length, 2);
  assert.equal(confirms[1].details, undefined);
  assert.equal(confirms[1].fields[0].label, 'Files to delete');
  assert.equal(confirms[1].fields[0].items.length, 25);
  assert.deepEqual(Array.from(confirms[1].fields[0].items), manyFiles.map(f => f.path));

  errors.push({ file: 'b.safetensors', error: 'Permission denied' });
  await app._performDeleteOutputs('output/run_1', ['b.safetensors']);
  assert.equal(toasts.at(-1).type, 'warning');
  assert.equal(toasts.at(-1).opts.details, 'b.safetensors: Permission denied');
});

test('select-all includes task_meta.json in downloads but excludes it from deletion', async () => {
  const { app, confirms, fetchCalls, downloads } = outputFixture();
  app.trainingActive = false;
  app.selectedRunDir = 'output/run_1';
  app.runDetailData = { state: 'FINISHED', run_dir: app.selectedRunDir, artifact_available: true };
  app.monitorData = { state: 'IDLE', run_dir: '' };

  app.selectAllOutputFiles();
  assert.deepEqual(Array.from(app.selectedOutputFiles), ['a.safetensors', 'b.safetensors', 'task_meta.json']);
  assert.equal(app.selectedOutputBytes, (3 * 1024 + 512) * 1024 * 1024);

  // Download selected still includes all selected items including task_meta.json.
  await app.downloadSelectedOutputs();
  assert.equal(downloads.length, 1);
  assert.match(downloads[0], /path=task_meta\.json/);
  assert.match(downloads[0], /path=a\.safetensors/);
  assert.match(downloads[0], /path=b\.safetensors/);

  // Deletable getters exclude task_meta.json.
  assert.deepEqual(Array.from(app.deletableSelectedOutputFiles), ['a.safetensors', 'b.safetensors']);
  assert.equal(app.deletableSelectedOutputBytes, 3 * 1024 * 1024 * 1024);

  const mixedHtml = app._renderOutputsTab(k => app.t('monitor.' + k));
  const mixedDeleteBtn = mixedHtml.match(/<button[^>]*id="outputDeleteSelected"[^>]*>/);
  assert.ok(mixedDeleteBtn);
  assert.doesNotMatch(mixedDeleteBtn[0], /\sdisabled(?:\s|>)/);

  // Confirm dialog and POST payload only include deletable files and their total size.
  app.deleteSelectedOutputs();
  assert.equal(confirms.length, 1);
  assert.match(confirms[0].message, /2/);
  assert.match(confirms[0].message, /3\.0 GB/);
  assert.deepEqual(
    JSON.parse(JSON.stringify(confirms[0].fields)),
    [{ label: 'Files to delete', items: ['a.safetensors', 'b.safetensors'] }],
  );
  await confirms[0].onConfirm();

  const delCall = fetchCalls.find(c => c.url === '/p/api/monitor/outputs/delete');
  assert.ok(delCall);
  assert.deepEqual(JSON.parse(delCall.body), {
    run_dir: 'output/run_1',
    files: ['a.safetensors', 'b.safetensors'],
  });

  // When ONLY task_meta.json is selected (including fallback without explicit deletable flag):
  // #outputDeleteSelected is disabled, #outputDownload stays enabled, and no delete request is sent.
  app.outputFiles = [
    { name: 'task_meta.json', path: 'task_meta.json', category: 'config', size: 1024 },
  ];
  app.outputFilesSelected = { 'task_meta.json': true };
  assert.equal(app._isOutputItemDeletable({ rel_path: 'task_meta.json' }), false);
  assert.deepEqual(Array.from(app.selectedOutputFiles), ['task_meta.json']);
  assert.deepEqual(Array.from(app.deletableSelectedOutputFiles), []);
  assert.equal(app.deletableSelectedOutputBytes, 0);

  const metaOnlyHtml = app._renderOutputsTab(k => app.t('monitor.' + k));
  const metaOnlyDeleteBtn = metaOnlyHtml.match(/<button[^>]*id="outputDeleteSelected"[^>]*>/);
  const metaOnlyDownloadBtn = metaOnlyHtml.match(/<button[^>]*id="outputDownload"[^>]*>/);
  assert.ok(metaOnlyDeleteBtn);
  assert.match(metaOnlyDeleteBtn[0], /\sdisabled(?:\s|>)/);
  assert.match(metaOnlyDeleteBtn[0], /:disabled="outputFilesLoading \|\| outputFilesDeleting \|\| !deletableSelectedOutputFiles\.length"/);
  assert.ok(metaOnlyDownloadBtn);
  assert.doesNotMatch(metaOnlyDownloadBtn[0], /\sdisabled(?:\s|>)/);

  const fetchCountBefore = fetchCalls.length;
  app.deleteSelectedOutputs();
  assert.equal(confirms.length, 1);
  assert.equal(fetchCalls.length, fetchCountBefore);
});

test('resetAllParams prompts with openConfirm before resetting form (cancelled vs confirmed)', () => {
  const confirms = [];
  let performed = 0;
  const { window } = loadFrontend(['shared/utils', ...TRAINING_CORE_SCRIPTS], { window: {} });
  const app = composeMixins(window.utilsMixin, window.trainingCoreMixin, {
    form: { model_train_type: 'anima-lora', learning_rate: '9e-4' },
    currentTrainTypeLabel: 'Anima LoRA',
    t,
    openConfirm(opts) { confirms.push(opts); },
    _performResetAllParams() { performed++; this.form.learning_rate = '1e-4'; },
  });

  // Cancelled path: dialog opened without calling onConfirm -> form remains untouched.
  app.resetAllParams();
  assert.equal(performed, 0);
  assert.equal(app.form.learning_rate, '9e-4');
  assert.equal(confirms.length, 1);
  assert.equal(confirms[0].tone, 'warning');

  // Confirmed path: invoking onConfirm runs reset.
  confirms[0].onConfirm();
  assert.equal(performed, 1);
  assert.equal(app.form.learning_rate, '1e-4');
});
