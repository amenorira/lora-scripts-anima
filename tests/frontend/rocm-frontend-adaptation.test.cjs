const test = require('node:test');
const assert = require('node:assert/strict');
const {
  TRAINING_CORE_SCRIPTS,
  loadFrontend,
  readRepo,
  trainingFieldSections,
  composeMixins,
  deferred,
  createMemoryStorage,
} = require('./helpers.cjs');

function makeTranslator(locale = 'zh-CN') {
  const dict = JSON.parse(readRepo(`frontend/i18n/${locale}.json`));
  return key => {
    const value = String(key).split('.').reduce((node, part) => (node ? node[part] : undefined), dict);
    return typeof value === 'string' ? value : key;
  };
}

function makeTrainingApp(profile, { capabilities = null, locale = 'zh-CN', values = {}, globals = {} } = {}) {
  const context = loadFrontend(['shared/constants', 'shared/utils', 'app/config', ...TRAINING_CORE_SCRIPTS, 'training/config-io', 'monitor/history-render'], {
    window: { TRAIN_SECTIONS: trainingFieldSections() },
    document: { getElementById: () => null, querySelectorAll: () => [] },
    btoa,
    TextEncoder,
    clearTimeout,
    requestAnimationFrame: callback => setTimeout(callback, 0),
    cancelAnimationFrame: clearTimeout,
    AbortController, AbortSignal, ...globals,
  });
  const w = context.window;
  context.ROUTE_CONFIG = w.ROUTE_CONFIG;
  const t = makeTranslator(locale);
  w.t = t;
  const app = Object.assign({}, w.utilsMixin, w.trainingCoreMixin, w.trainingConfigIoMixin, w.monitorHistoryRenderMixin, {
    _reuseRequestSeq: 0, startProgress() {}, finishProgress() {}, navigate() {}, tMonitor: t,
    t,
    toast() {},
    pushHistory() {},
    _persistProfileFieldSources() {},
    _persistProfileDrafts() {},
    _scheduleProfileFieldWatchers() {},
    _allShowIfKeys: () => [],
    updateTomlDebounced() {},
    updateToml() {},
    renderTrainingForm() {},
    rebuildForm() {},
    $nextTick: callback => callback(),
  });
  app.systemCapabilities = capabilities;
  app.formDefaults = app._buildFormDefaults(profile);
  app.form = { ...app.formDefaults, model_train_type: profile, ...values };
  app.formErrors = {};
  app.currentRoute = 'train-basic';
  app._activeTrainType = profile;
  app._replaceProfileFieldSources(profile, app.formDefaults);
  return app;
}

test('training defaults adapt to ROCm capabilities without overwriting imported configs or user edits', () => {
  const rocmCaps = {
    vendor: 'amd',
    backend: 'rocm',
    backend_version: '7.2.1',
    backend_label: 'ROCm 7.2.1',
    capabilities: {
      bitsandbytes_8bit: { supported: false, available: false, reason: 'rocm_unavailable' },
    },
  };

  // SDXL defaults: sdpa=true, xformers=false, AdamW
  const sdxl = makeTrainingApp('sdxl-lora', { capabilities: rocmCaps });
  assert.equal(sdxl.form.sdpa, true);
  assert.equal(sdxl.form.xformers, false);
  assert.equal(sdxl.form.optimizer_type, 'AdamW');

  // Anima defaults: cuda_allow_tf32=false, cuda_cudnn_benchmark=false, AdamW
  const anima = makeTrainingApp('anima-lora', { capabilities: rocmCaps });
  assert.equal(anima.form.cuda_allow_tf32, false);
  assert.equal(anima.form.cuda_cudnn_benchmark, false);
  assert.equal(anima.form.optimizer_type, 'AdamW');

  // MOSS defaults: cuda_allow_tf32=false, cuda_cudnn_benchmark=false, AdamW
  const moss = makeTrainingApp('moss-image-lora', { capabilities: rocmCaps });
  assert.equal(moss.form.cuda_allow_tf32, false);
  assert.equal(moss.form.cuda_cudnn_benchmark, false);
  assert.equal(moss.form.optimizer_type, 'AdamW');

  // Krea 2 default adamw8bit -> AdamW when bitsandbytes_8bit is unavailable
  const krea = makeTrainingApp('krea2-lora', { capabilities: rocmCaps });
  assert.equal(krea.form.optimizer_type, 'AdamW');

  // Importing unsupported CUDA options on ROCm auto-adjusts them and records adjustment details
  // while leaving supported imported values (e.g. learning_rate, network_dim) intact.
  anima._applyImportedFlatConfig({
    model_train_type: 'anima-lora',
    cuda_allow_tf32: true,
    optimizer_type: 'AdamW8bit',
    network_dim: 64,
  });
  assert.equal(anima.form.cuda_allow_tf32, false);
  assert.equal(anima.form.optimizer_type, 'AdamW');
  assert.equal(anima.form.network_dim, 64);
  assert.deepEqual(
    JSON.parse(JSON.stringify(anima._lastConfigImportAdjustedFields.map(item => [item.key, item.to]))),
    [['optimizer_type', 'AdamW'], ['cuda_allow_tf32', false]],
  );

  // Late-arriving capabilities update still-default fields, persist updated draft,
  // sync formDefaults even for user-edited fields, and refresh optimizer UI state.
  let persistedDrafts = 0;
  let persistedActive = 0;
  let showCondKeys = [];
  let readonlyRefreshes = 0;
  let optionErrorRefreshes = 0;
  const late = makeTrainingApp('anima-lora', { capabilities: null });
  late._persistProfileDrafts = () => { persistedDrafts++; };
  late._persistActiveTrainingForm = () => { persistedActive++; };
  late.showConditionalFields = key => { showCondKeys.push(key); };
  late.updateReadonlyStates = () => { readonlyRefreshes++; };
  late._refreshTrainingOptionErrors = () => { optionErrorRefreshes++; };
  assert.equal(late.form.optimizer_type, 'AdamW8bit');
  late.form.cuda_allow_tf32 = true;
  late._setFieldSource('cuda_allow_tf32', 'user');
  late.systemCapabilities = rocmCaps;
  assert.equal(late._applyLateCapabilityDefaults(), true);
  assert.equal(late.form.cuda_allow_tf32, true); // user edit preserved
  assert.equal(late.formDefaults.cuda_allow_tf32, false); // default baseline still updated to ROCm
  assert.equal(late.form.cuda_cudnn_benchmark, false);
  assert.equal(late.formDefaults.cuda_cudnn_benchmark, false);
  assert.equal(late.form.optimizer_type, 'AdamW'); // untouched default adapted
  assert.equal(late.formDefaults.optimizer_type, 'AdamW');
  assert.equal(persistedDrafts, 1);
  assert.equal(persistedActive, 1);
  assert.deepEqual(showCondKeys, ['optimizer_type']);
  assert.equal(readonlyRefreshes, 1);
  assert.equal(optionErrorRefreshes, 1);

  // Session-2 reload with an already-saved ROCm draft before capabilities arrive:
  // form already holds ROCm values while pre-capability formDefaults held CUDA values.
  // Late capability arrival must reconcile formDefaults so fields are not mis-flagged as modified.
  const reloadSdxl = makeTrainingApp('sdxl-lora', {
    capabilities: null,
    values: { sdpa: true, xformers: false, optimizer_type: 'AdamW' },
  });
  assert.equal(reloadSdxl.formDefaults.sdpa, false);
  assert.equal(reloadSdxl.formDefaults.xformers, true);
  assert.equal(reloadSdxl.formDefaults.optimizer_type, 'AdamW8bit');
  reloadSdxl.systemCapabilities = rocmCaps;
  assert.equal(reloadSdxl._applyLateCapabilityDefaults(), true);
  assert.equal(reloadSdxl.form.sdpa, true);
  assert.equal(reloadSdxl.form.xformers, false);
  assert.equal(reloadSdxl.form.optimizer_type, 'AdamW');
  assert.equal(reloadSdxl.formDefaults.sdpa, true);
  assert.equal(reloadSdxl.formDefaults.xformers, false);
  assert.equal(reloadSdxl.formDefaults.optimizer_type, 'AdamW');
});

test('single-field reset and reset-all respect GPU backend capabilities across CUDA, ROCm, and CPU', () => {
  const cudaCaps = {
    vendor: 'nvidia',
    backend: 'cuda',
    capabilities: {
      xformers: { supported: true, installed: true, can_install: true },
      bitsandbytes_8bit: { supported: true, available: true },
    },
  };
  const winRocmCaps = {
    vendor: 'amd',
    backend: 'rocm',
    capabilities: {
      xformers: { supported: false, installed: false, can_install: false },
      bitsandbytes_8bit: { supported: false, available: false },
    },
  };
  const linuxRocmWithBnbCaps = {
    vendor: 'amd',
    backend: 'rocm',
    capabilities: {
      xformers: { supported: false, installed: false, can_install: false },
      bitsandbytes_8bit: { supported: true, available: true },
    },
  };
  const cpuCaps = {
    vendor: 'cpu',
    backend: 'cpu',
    capabilities: {
      xformers: { supported: false, installed: false, can_install: false },
      bitsandbytes_8bit: { supported: false, available: false },
    },
  };

  // 1. Windows ROCm SDXL: single-field reset and reset-all restore sdpa=true, xformers=false, AdamW.
  const rocmSdxl = makeTrainingApp('sdxl-lora', { capabilities: winRocmCaps });
  rocmSdxl.setField('sdpa', false);
  assert.equal(rocmSdxl.form.sdpa, false);
  rocmSdxl.resetField('sdpa');
  assert.equal(rocmSdxl.form.sdpa, true);
  assert.equal(rocmSdxl.form.xformers, false);

  rocmSdxl.setField('optimizer_type', 'Prodigy');
  rocmSdxl.resetField('optimizer_type');
  assert.equal(rocmSdxl.form.optimizer_type, 'AdamW');
  assert.equal(rocmSdxl.formDefaults.optimizer_type, 'AdamW');

  rocmSdxl.setField('sdpa', false);
  rocmSdxl.setField('optimizer_type', 'Lion');
  rocmSdxl._performResetAllParams();
  assert.equal(rocmSdxl.form.sdpa, true);
  assert.equal(rocmSdxl.form.xformers, false);
  assert.equal(rocmSdxl.form.optimizer_type, 'AdamW');
  assert.equal(rocmSdxl.formDefaults.sdpa, true);
  assert.equal(rocmSdxl.formDefaults.xformers, false);
  assert.equal(rocmSdxl.formDefaults.optimizer_type, 'AdamW');

  // 2. NVIDIA CUDA SDXL: reset-all keeps xformers=true, sdpa=false, AdamW8bit.
  const cudaSdxl = makeTrainingApp('sdxl-lora', { capabilities: cudaCaps });
  cudaSdxl.setField('sdpa', true);
  cudaSdxl.setField('optimizer_type', 'AdamW');
  cudaSdxl._performResetAllParams();
  assert.equal(cudaSdxl.form.xformers, true);
  assert.equal(cudaSdxl.form.sdpa, false);
  assert.equal(cudaSdxl.form.optimizer_type, 'AdamW8bit');

  // 3. Linux ROCm with bitsandbytes installed: keeps AdamW8bit while still using SDPA and disabling TF32/cuDNN.
  const linuxRocmAnima = makeTrainingApp('anima-lora', { capabilities: linuxRocmWithBnbCaps });
  assert.equal(linuxRocmAnima.form.optimizer_type, 'AdamW8bit');
  assert.equal(linuxRocmAnima.form.cuda_allow_tf32, false);
  assert.equal(linuxRocmAnima.form.cuda_cudnn_benchmark, false);
  linuxRocmAnima.setField('cuda_allow_tf32', true);
  linuxRocmAnima.resetField('cuda_allow_tf32');
  assert.equal(linuxRocmAnima.form.cuda_allow_tf32, false);

  // 4. Windows ROCm Krea 2: reset-all restores AdamW (not adamw8bit).
  const rocmKrea = makeTrainingApp('krea2-lora', { capabilities: winRocmCaps });
  rocmKrea.setField('optimizer_type', 'AdaFactor');
  rocmKrea._performResetAllParams();
  assert.equal(rocmKrea.form.optimizer_type, 'AdamW');
  assert.equal(rocmKrea.formDefaults.optimizer_type, 'AdamW');

  // 5. NVIDIA CUDA Krea 2: reset-all restores adamw8bit.
  const cudaKrea = makeTrainingApp('krea2-lora', { capabilities: cudaCaps });
  cudaKrea.setField('optimizer_type', 'AdamW');
  cudaKrea._performResetAllParams();
  assert.equal(cudaKrea.form.optimizer_type, 'adamw8bit');

  // 6. CPU-only environment: avoids xformers, TF32/cuDNN, and 8-bit AdamW.
  const cpuSdxl = makeTrainingApp('sdxl-lora', { capabilities: cpuCaps });
  assert.equal(cpuSdxl.form.sdpa, true);
  assert.equal(cpuSdxl.form.xformers, false);
  assert.equal(cpuSdxl.form.optimizer_type, 'AdamW');
  const cpuAnima = makeTrainingApp('anima-lora', { capabilities: cpuCaps });
  assert.equal(cpuAnima.form.cuda_allow_tf32, false);
  assert.equal(cpuAnima.form.cuda_cudnn_benchmark, false);
  assert.equal(cpuAnima.form.optimizer_type, 'AdamW');
});

const winRocmCaps = {
  vendor: 'amd',
  backend: 'rocm',
  capabilities: {
    flash_attn: { supported: false, installed: false, can_install: false, reason: 'rocm_use_sdpa' },
    xformers: { supported: false, installed: false, can_install: false, reason: 'rocm_unsupported' },
    triton: { supported: false, installed: false, can_install: false, reason: 'rocm_windows_unsupported' },
    bitsandbytes_8bit: { supported: false, available: false, reason: 'rocm_windows_unsupported' },
  },
};

test('file and history wait for the same capability snapshot before replacing a draft', async () => {
  for (const history of [false, true]) for (const explicit of [false, true]) {
    const data = { model_train_type: 'anima-lora', attn_mode: 'flash', optimizer_type: 'AdamW8bit',
      compile: true, cuda_allow_tf32: true, cuda_cudnn_benchmark: true };
    if (explicit) data.compile_backend = 'inductor';
    const probe = deferred(), storage = createMemoryStorage(), messages = [];
    let read;
    const app = makeTrainingApp('anima-lora', { globals: {
      localStorage: storage,
      FileReader: class { readAsText() { read = this.onload({target: {result: 'config'}}); } },
      fetch: url => url.endsWith('/parse-config')
        ? {json: async () => ({status: 'success', data: {data}})} : probe.promise,
    }});
    const original = app.form;
    app.toast = (...args) => messages.push(args);
    const startup = app.loadSystemCapabilities().then(() => app._applyLateCapabilityDefaults());
    if (history) {
      app.currentRoute = 'history';
      read = app.reuseConfig('run', {reuse_params: data});
    } else app.handleConfigFileImport({target: {files: [{}]}});
    await new Promise(setImmediate);
    assert.equal(app.form, original);
    assert.equal(messages.length, 0);
    probe.resolve({ok: true, json: async () => winRocmCaps});
    await Promise.all([startup, read]);
    const expected = makeTrainingApp('anima-lora', {capabilities: winRocmCaps});
    await expected._applyImportedFlatConfig(data);
    assert.deepEqual(JSON.parse(storage.getItem('anima-form-train-basic')), JSON.parse(JSON.stringify(expected.form)));
    assert.equal(app.form.compile, false);
    assert.equal(app._lastConfigImportAdjustedFields.length, 5);
    assert.equal(app._fieldSources.optimizer_type, 'default');
    assert.equal(messages[0][1], 'warning');
  }
});

test('history can retry a failed probe, undo preserves the draft and cancellation discards the result', async () => {
  let response = {ok:false};
  const a = makeTrainingApp('anima-lora', {globals: {fetch: async () => response}, values: {attn_mode:'flash'}});
  a._trainingSessionRoute = 'train-basic';
  const messages = [];
  a.toast = (...args) => messages.push(args);
  const snapshot = {reuse_params: {attn_mode:'flash'}}, original = a.form;
  await a.reuseConfig('run', snapshot);
  assert.equal(a.form, original);
  assert.equal(messages[0][1], 'error');
  const probe = deferred();
  response = probe.promise;
  const pending = a.reuseConfig('run', snapshot);
  a.cancelHistoryInteractions();
  probe.resolve({ok:true, json: async () => winRocmCaps});
  await pending;
  assert.equal(a.form, original);
  assert.equal(messages.length, 1);
  await a.reuseConfig('run', snapshot);
  assert.equal(a.form.attn_mode, 'torch');
  assert.equal(a._historyReuseUndo.form.attn_mode, 'flash');
  await a.undoHistoryReuse();
  assert.equal(a.form.attn_mode, 'flash');
});

test('failed refresh reports failure but preserves the last verified snapshot for UI and imports', async () => {
  let response;
  const a = makeTrainingApp('anima-lora', {capabilities:winRocmCaps, globals:{fetch:async () => response}});
  for (response of [{ok:false}, {ok:true, json:async () => ({})}, {ok:true, json:async () => {throw new Error('timeout');}}]) {
    const refresh = a.loadSystemCapabilities(true);
    const importing = a._beginConfigImport().ready();
    assert.equal(await refresh, null);
    assert.equal(await importing, true);
    assert.equal(a.systemCapabilities, winRocmCaps);
    assert.ok(a._capabilityOptionDisabledReason('optimizer_type','AdamW8bit'));
  }
  response = {ok:true, json:async () => ({backend:'cuda', capabilities:{bitsandbytes_8bit:{available:true}}})};
  assert.equal((await a.loadSystemCapabilities(true)).backend, 'cuda');
  assert.equal(a._capabilityOptionDisabledReason('optimizer_type','AdamW8bit'), '');
});

test('installation wins over late component refresh and queued initialization', async () => {
  const requests = [];
  let currentSlot = null, mossLinkedAfterTriton = false;
  const {window:w} = loadFrontend(['environment/core', ...TRAINING_CORE_SCRIPTS], {
    window:{}, fetch: url => {
      if (url.includes('/capabilities')) return {ok:true, json:async () => ({backend:'cuda', capabilities:{}})};
      if (currentSlot === 'triton' && url.includes('/moss-acceleration/status')) {
        mossLinkedAfterTriton = true;
        return {ok:true, json:async () => ({installed:false, can_install:true})};
      }
      const d = deferred();
      requests.push(d);
      return d.promise;
    },
  });
  const app = Object.assign(composeMixins(w.trainingCoreMixin, w.environmentCoreMixin), {
    t:k=>k, scheduleEnvironmentRender(){}, finishProgress(){}, updateReadonlyStates(){}, _setEnvironmentRealtimeTask(){},
  });
  for (const slot of ['fa','xf','triton','mossAccel']) {
    currentSlot = slot;
    const queued = app._componentStatusLoader(slot);
    const old = app[slot+'Refresh'](true);
    const install = app._finalizeEnvironmentRealtimeTask(slot, {}, false);
    const [first, second] = requests.splice(0);
    second.resolve({ok:true, json:async () => ({installed:true})});
    await install;
    first.resolve({ok:true, json:async () => ({installed:false})});
    await old;
    queued.fail(new Error('old'));
    assert.equal(app[slot+'Status'].installed, true);
    assert.equal(app[slot+'Error'], null);
  }
  assert.equal(mossLinkedAfterTriton, true);
  assert.equal(requests.length, 0);
});

test('unsupported packages cannot enable compile, attention or ROCm LyCORIS kernels', async () => {
  const caps = structuredClone(winRocmCaps);
  for (const name of ['triton', 'flash_attn', 'xformers']) caps.capabilities[name].installed = true;
  const a = makeTrainingApp('anima-lora', {capabilities: caps});
  a.tritonStatus = {installed:true, can_install:false};
  for (const [key, value] of [['compile_backend','inductor'], ['attn_mode','flash'], ['attn_mode','xformers'],
    ['convrot_int8_bwd','int8'], ['lycoris_kernel_backend','compile'], ['lycoris_kernel_backend','triton']]) {
    assert.ok(a._capabilityOptionDisabledReason(key, value), value);
  }
  await a._applyImportedFlatConfig({compile:true, compile_backend:'inductor', lycoris_kernel_backend:'triton'});
  assert.equal(a.form.compile, false);
  assert.equal(a.form.lycoris_kernel_backend, 'auto');
  await a._applyImportedFlatConfig({compile:true, compile_backend:'eager', lycoris_kernel_backend:'compile'});
  assert.equal(a.form.compile, true);
  assert.equal(a.form.lycoris_kernel_backend, 'auto');
});

test('UI foolproofing disables unsupported select options and one-way locks toggles without trapping imported configs', () => {
  const linuxRocmCaps = {
    vendor: 'amd',
    backend: 'rocm',
    capabilities: {
      flash_attn: { supported: false, installed: false, can_install: false, reason: 'rocm_use_sdpa' },
      xformers: { supported: false, installed: false, can_install: false, reason: 'rocm_unsupported' },
      triton: { supported: true, installed: true, can_install: false, reason: 'bundled_with_rocm' },
      bitsandbytes_8bit: { supported: true, available: true, reason: null },
    },
  };
  const cudaUninstalledCaps = {
    vendor: 'nvidia',
    backend: 'cuda',
    capabilities: {
      flash_attn: { supported: true, installed: false, can_install: true, reason: null },
      xformers: { supported: true, installed: false, can_install: true, reason: null },
      triton: { supported: true, installed: false, can_install: true, reason: null },
      bitsandbytes_8bit: { supported: true, available: true, reason: null },
    },
  };

  // 1. Windows ROCm Anima: attn_mode flash/xformers, 8-bit optimizers, and lycoris tilelang are disabled.
  const rocmAnima = makeTrainingApp('anima-lora', { capabilities: winRocmCaps });
  const attnCfg = rocmAnima._trainingSelectConfig(rocmAnima.findFieldDef('attn_mode'));
  const attnByVal = Object.fromEntries(attnCfg.options.map(o => [o.v, o]));
  assert.equal(!!attnByVal.torch.disabled, false);
  assert.equal(attnByVal.flash.disabled, true);
  assert.equal(attnByVal.xformers.disabled, true);

  const optCfg = rocmAnima._trainingSelectConfig(rocmAnima.findFieldDef('optimizer_type'));
  const optByVal = Object.fromEntries(optCfg.groups.flatMap(g => g.options).map(o => [o.v, o]));
  assert.equal(!!optByVal.AdamW.disabled, false);
  assert.equal(optByVal.AdamW8bit.disabled, true);
  assert.equal(optByVal.PagedAdamW8bit.disabled, true);
  assert.equal(optByVal.Lion8bit.disabled, true);

  const lycCfg = rocmAnima._trainingSelectConfig(rocmAnima.findFieldDef('lycoris_kernel_backend'));
  const lycByVal = Object.fromEntries(lycCfg.options.map(o => [o.v, o]));
  assert.equal(!!lycByVal.auto.disabled, false);
  assert.equal(!!lycByVal.torch.disabled, false);
  assert.equal(lycByVal.tilelang.disabled, true);

  // Compile toggle stays usable for non-Triton backends (eager/cudagraphs), while inductor is disabled and default falls back to eager.
  assert.equal(rocmAnima._capabilityReadonlyReasonKey('compile'), '');
  assert.equal(rocmAnima.form.compile_backend, 'eager');
  const compileBackendCfg = rocmAnima._trainingSelectConfig(rocmAnima.findFieldDef('compile_backend'));
  const compileBackendByVal = Object.fromEntries(compileBackendCfg.options.map(o => [o.v, o]));
  assert.equal(compileBackendByVal.inductor.disabled, true);
  assert.equal(!!compileBackendByVal.eager.disabled, false);
  assert.equal(!!compileBackendByVal.cudagraphs.disabled, false);

  // Turning compile ON when compile_backend is stale 'inductor' auto-switches to 'eager'.
  rocmAnima.form.compile_backend = 'inductor';
  rocmAnima.setField('compile', true);
  assert.equal(rocmAnima.form.compile, true);
  assert.equal(rocmAnima.form.compile_backend, 'eager');
  assert.equal(rocmAnima._envHintKey('compile'), '');
  rocmAnima.setField('compile', false);

  // Importing inductor compile (explicit or omitted default) on Windows ROCm auto-disables compile,
  // while importing eager/cudagraphs compile preserves compile=true.
  rocmAnima._applyImportedFlatConfig({
    model_train_type: 'anima-lora',
    compile: true,
    attn_mode: 'flash',
    optimizer_type: 'AdamW8bit',
    lycoris_kernel_backend: 'tilelang',
    cuda_allow_tf32: true,
    cuda_cudnn_benchmark: true,
  });
  assert.equal(rocmAnima.form.compile, false);
  assert.equal(rocmAnima.form.attn_mode, 'torch');
  assert.equal(rocmAnima.form.optimizer_type, 'AdamW');
  assert.equal(rocmAnima.form.lycoris_kernel_backend, 'auto');
  assert.equal(rocmAnima.form.cuda_allow_tf32, false);
  assert.equal(rocmAnima.form.cuda_cudnn_benchmark, false);
  assert.match(rocmAnima._formatImportCapabilityAdjustments(), /compile → false/);
  assert.match(rocmAnima._formatImportCapabilityAdjustments(), /attn_mode → torch/);
  assert.match(rocmAnima._formatImportCapabilityAdjustments(), /optimizer_type → AdamW/);
  assert.match(rocmAnima._formatImportCapabilityAdjustments(), /lycoris_kernel_backend → auto/);

  // Importing eager compile preserves compile=true and compile_backend='eager' with zero adjustments.
  rocmAnima._applyImportedFlatConfig({
    model_train_type: 'anima-lora',
    compile: true,
    compile_backend: 'eager',
  });
  assert.equal(rocmAnima.form.compile, true);
  assert.equal(rocmAnima.form.compile_backend, 'eager');
  assert.equal(rocmAnima._lastConfigImportAdjustedFields.length, 0);

  // Stale draft with compile=true and compile_backend='inductor' shows warning and stays editable to turn off.
  rocmAnima.form.compile = true;
  rocmAnima.form.compile_backend = 'inductor';
  assert.equal(rocmAnima._envHintKey('compile'), 'environment.envHintTritonUnsupported');
  rocmAnima.setField('compile', false);
  assert.equal(rocmAnima.form.compile, false);

  // 2. Windows ROCm SDXL: xformers one-way locked; dynamo_backend=inductor disabled while eager/cudagraphs remain usable.
  const rocmSdxl = makeTrainingApp('sdxl-lora', { capabilities: winRocmCaps });
  assert.equal(rocmSdxl._capabilityReadonlyReasonKey('xformers'), 'environment.envHintXformersUnsupported');
  assert.equal(rocmSdxl._capabilityReadonlyReasonKey('torch_compile'), '');
  assert.equal(rocmSdxl.form.dynamo_backend, 'eager');
  const dynamoCfg = Object.fromEntries(rocmSdxl._trainingSelectConfig(rocmSdxl.findFieldDef('dynamo_backend')).options.map(o => [o.v, o]));
  assert.equal(dynamoCfg.inductor.disabled, true);
  assert.equal(!!dynamoCfg.eager.disabled, false);
  assert.equal(!!dynamoCfg.cudagraphs.disabled, false);
  rocmSdxl.setField('xformers', true);
  assert.equal(rocmSdxl.form.xformers, false);
  rocmSdxl._applyImportedFlatConfig({ model_train_type: 'sdxl-lora', xformers: true, sdpa: false, torch_compile: true });
  assert.equal(rocmSdxl.form.xformers, false);
  assert.equal(rocmSdxl.form.sdpa, true);
  assert.equal(rocmSdxl.form.torch_compile, false);
  assert.match(rocmSdxl._formatImportCapabilityAdjustments(), /xformers → false/);
  assert.match(rocmSdxl._formatImportCapabilityAdjustments(), /sdpa → true/);
  assert.match(rocmSdxl._formatImportCapabilityAdjustments(), /torch_compile → false/);
  rocmSdxl._applyImportedFlatConfig({ model_train_type: 'sdxl-lora', torch_compile: true, dynamo_backend: 'eager' });
  assert.equal(rocmSdxl.form.torch_compile, true);
  assert.equal(rocmSdxl.form.dynamo_backend, 'eager');
  assert.equal(rocmSdxl._lastConfigImportAdjustedFields.length, 0);

  // Stale draft safety net for SDXL xformers=true
  rocmSdxl.form.xformers = true;
  assert.equal(rocmSdxl._capabilityReadonlyReasonKey('xformers'), '');
  rocmSdxl.setField('xformers', false);
  assert.equal(rocmSdxl.form.xformers, false);
  assert.equal(rocmSdxl._capabilityReadonlyReasonKey('xformers'), 'environment.envHintXformersUnsupported');

  // 3. Windows ROCm Krea 2: krea_attention_backend flash_attn/xformers, convrot_int8_bwd int8, compile_backend inductor disabled; import auto-adjusts them.
  const rocmKrea = makeTrainingApp('krea2-lora', { capabilities: winRocmCaps });
  const kreaAttn = Object.fromEntries(rocmKrea._trainingSelectConfig(rocmKrea.findFieldDef('krea_attention_backend')).options.map(o => [o.v, o]));
  assert.equal(!!kreaAttn.sdpa.disabled, false);
  assert.equal(kreaAttn.flash_attn.disabled, true);
  assert.equal(kreaAttn.xformers.disabled, true);
  const kreaBwd = Object.fromEntries(rocmKrea._trainingSelectConfig(rocmKrea.findFieldDef('convrot_int8_bwd')).options.map(o => [o.v, o]));
  assert.equal(!!kreaBwd.bf16.disabled, false);
  assert.equal(kreaBwd.int8.disabled, true);
  assert.equal(rocmKrea._capabilityReadonlyReasonKey('compile'), '');
  const kreaCompileBackend = Object.fromEntries(rocmKrea._trainingSelectConfig(rocmKrea.findFieldDef('compile_backend')).options.map(o => [o.v, o]));
  assert.equal(kreaCompileBackend.inductor.disabled, true);
  assert.equal(!!kreaCompileBackend.eager.disabled, false);
  rocmKrea._applyImportedFlatConfig({
    model_train_type: 'krea2-lora',
    krea_attention_backend: 'xformers',
    convrot_int8: true,
    convrot_int8_bwd: 'int8',
    compile: true,
  });
  assert.equal(rocmKrea.form.krea_attention_backend, 'sdpa');
  assert.equal(rocmKrea.form.convrot_int8_bwd, 'bf16');
  assert.equal(rocmKrea.form.compile, false);

  // Verify the formatted adjustment toast text translates cleanly.
  const toastMsg = rocmKrea.t('common.importedWithCapabilityAdjustments')
    .replace('{items}', rocmKrea._formatImportCapabilityAdjustments());
  assert.match(toastMsg, /自动调整/);
  assert.match(toastMsg, /krea_attention_backend → sdpa/);
  assert.match(toastMsg, /compile → false/);
  assert.match(toastMsg, /convrot_int8_bwd → bf16/);

  // 4. Linux ROCm with bundled Triton: compile and convrot_int8_bwd=int8 are NOT locked/disabled and survive import intact.
  const linuxKrea = makeTrainingApp('krea2-lora', { capabilities: linuxRocmCaps });
  assert.equal(linuxKrea._capabilityReadonlyReasonKey('compile'), '');
  const linuxBwd = Object.fromEntries(linuxKrea._trainingSelectConfig(linuxKrea.findFieldDef('convrot_int8_bwd')).options.map(o => [o.v, o]));
  assert.equal(!!linuxBwd.int8.disabled, false);
  linuxKrea._applyImportedFlatConfig({
    model_train_type: 'krea2-lora',
    compile: true,
    convrot_int8: true,
    convrot_int8_bwd: 'int8',
  });
  assert.equal(linuxKrea.form.compile, true);
  assert.equal(linuxKrea.form.convrot_int8_bwd, 'int8');
  assert.equal(linuxKrea._lastConfigImportAdjustedFields.length, 0);

  // 5. NVIDIA CUDA where optional packages are not installed yet (can_install=true): NOT locked, disabled, or stripped on import.
  const cudaSdxl = makeTrainingApp('sdxl-lora', { capabilities: cudaUninstalledCaps });
  assert.equal(cudaSdxl._capabilityReadonlyReasonKey('xformers'), '');
  assert.equal(cudaSdxl._capabilityReadonlyReasonKey('torch_compile'), '');
  cudaSdxl._applyImportedFlatConfig({ model_train_type: 'sdxl-lora', xformers: true, torch_compile: true });
  assert.equal(cudaSdxl.form.xformers, true);
  assert.equal(cudaSdxl.form.torch_compile, true);
  assert.equal(cudaSdxl._lastConfigImportAdjustedFields.length, 0);
  const cudaAnima = makeTrainingApp('anima-lora', { capabilities: cudaUninstalledCaps });
  const cudaAttn = Object.fromEntries(cudaAnima._trainingSelectConfig(cudaAnima.findFieldDef('attn_mode')).options.map(o => [o.v, o]));
  assert.equal(!!cudaAttn.flash.disabled, false);
  assert.equal(!!cudaAttn.xformers.disabled, false);

  // 6. Automagic5 automagic_use_triton: ROCm/CPU one-way lock + import downgrade; CUDA without Triton soft-hints without locking.
  const am5 = 'vendor.automagic_optimizer.integration.Automagic5';
  const cpuCaps = { vendor: 'cpu', backend: 'cpu', capabilities: { triton: { supported: false, installed: false, can_install: false } } };
  for (const caps of [winRocmCaps, linuxRocmCaps, cpuCaps]) {
    const app = makeTrainingApp('anima-lora', { capabilities: caps, values: { optimizer_type: am5 } });
    assert.equal(app._capabilityReadonlyReasonKey('automagic_use_triton'), 'environment.envHintAutomagicTritonCudaOnly');
    app.setField('automagic_use_triton', true);
    assert.equal(app.form.automagic_use_triton, false);
    // Stale ON draft stays editable to turn off, then locks again.
    app.form.automagic_use_triton = true;
    assert.equal(app._capabilityReadonlyReasonKey('automagic_use_triton'), '');
    app.setField('automagic_use_triton', false);
    assert.equal(app.form.automagic_use_triton, false);
    assert.equal(app._capabilityReadonlyReasonKey('automagic_use_triton'), 'environment.envHintAutomagicTritonCudaOnly');
    app._applyImportedFlatConfig({ model_train_type: 'anima-lora', optimizer_type: am5, automagic_use_triton: true });
    assert.equal(app.form.automagic_use_triton, false);
    assert.match(app._formatImportCapabilityAdjustments(), /automagic_use_triton → false/);
  }
  const cudaAm5 = makeTrainingApp('anima-lora', { capabilities: cudaUninstalledCaps, values: { optimizer_type: am5 } });
  assert.equal(cudaAm5._capabilityReadonlyReasonKey('automagic_use_triton'), '');
  cudaAm5.setField('automagic_use_triton', true);
  assert.equal(cudaAm5.form.automagic_use_triton, true);
  assert.equal(cudaAm5._envHintKey('automagic_use_triton'), 'environment.envHintTritonNotInstalled');
  cudaAm5._applyImportedFlatConfig({ model_train_type: 'anima-lora', optimizer_type: am5, automagic_use_triton: true });
  assert.equal(cudaAm5.form.automagic_use_triton, true);
  assert.equal(cudaAm5._lastConfigImportAdjustedFields.length, 0);
});

test('loadSystemCapabilities(true) ignores stale out-of-order responses', async () => {
  const resolvers = [], urls = [];
  const context = loadFrontend(['shared/utils', ...TRAINING_CORE_SCRIPTS], {
    window: { animaUrl: p => p },
    fetch: url => { urls.push(url); return new Promise(resolve => resolvers.push(resolve)); },
  });
  const app = composeMixins(context.window.utilsMixin, context.window.trainingCoreMixin);

  const staleReq = app.loadSystemCapabilities(true);
  const freshReq = app.loadSystemCapabilities(true);
  assert.deepEqual(urls, ['/api/system/capabilities?refresh_packages=true', '/api/system/capabilities?refresh_packages=true']);

  // Newer forced refresh resolves first with Triton installed.
  resolvers[1]({
    ok: true,
    json: async () => ({
      vendor: 'nvidia',
      backend: 'cuda',
      capabilities: { triton: { installed: true, can_install: true } },
    }),
  });
  await freshReq;
  assert.equal(app.systemCapabilities.capabilities.triton.installed, true);

  // Older request resolves later with Triton uninstalled -> must NOT overwrite newer state.
  resolvers[0]({
    ok: true,
    json: async () => ({
      vendor: 'nvidia',
      backend: 'cuda',
      capabilities: { triton: { installed: false, can_install: true } },
    }),
  });
  await staleReq;
  assert.equal(app.systemCapabilities.capabilities.triton.installed, true);

  // Cold start: if a newer request fails while an older request succeeded, keep the valid snapshot.
  app.systemCapabilities = null;
  const r1 = app.loadSystemCapabilities(false), r2 = app.loadSystemCapabilities(true);
  resolvers[3]({ ok: false, json: async () => ({}) });
  resolvers[2]({ ok: true, json: async () => ({ vendor: 'nvidia', backend: 'cuda', capabilities: { bf16: true } }) });
  assert.equal((await r1)?.backend, 'cuda');
  assert.equal(app.systemCapabilities?.backend, 'cuda');
  await r2;
});
