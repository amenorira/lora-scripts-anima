const test = require('node:test');
const assert = require('node:assert/strict');
const {
  TRAINING_CORE_SCRIPTS,
  loadFrontend,
  readRepo,
  trainingFieldSections,
  composeMixins,
  createMemoryStorage,
} = require('./helpers.cjs');

function makeTranslator(locale = 'zh-CN') {
  const dict = JSON.parse(readRepo(`frontend/i18n/${locale}.json`));
  return key => {
    const value = String(key).split('.').reduce((node, part) => (node ? node[part] : undefined), dict);
    return typeof value === 'string' ? value : key;
  };
}

// ── Minimal DOM helper for resource-bar.js rendering & incremental patching ──
function createResbarDom() {
  const fields = new Map();
  const meters = new Map();
  const present = new Set();
  let html = '';
  let rebuildCount = 0;

  function parseHtml(raw) {
    fields.clear();
    meters.clear();
    present.clear();
    if (raw.includes('data-res="gpu"')) present.add('[data-res="gpu"]');
    if (raw.includes('data-res="sys"')) present.add('[data-res="sys"]');
    if (raw.includes('data-meter="gpu"')) present.add('[data-meter="gpu"]');
    if (raw.includes('data-meter="vram"')) present.add('[data-meter="vram"]');
    for (const match of raw.matchAll(/class="([^"]*)"\s+data-field="([^"]+)">([^<]*)</g)) {
      const [, cls, key, text] = match;
      const classes = new Set(cls.split(/\s+/).filter(Boolean));
      fields.set(key, {
        textContent: text,
        get className() { return Array.from(classes).join(' '); },
        set className(v) {
          classes.clear();
          String(v).split(/\s+/).filter(Boolean).forEach(c => classes.add(c));
        },
        classList: { contains: c => classes.has(c) },
      });
    }
    for (const match of raw.matchAll(/data-field="([^"]+)">([^<]*)</g)) {
      const [, key, text] = match;
      if (!fields.has(key)) {
        fields.set(key, {
          textContent: text,
          className: '',
          classList: { contains: () => false },
        });
      }
    }
    for (const match of raw.matchAll(/data-meter-fill="([^"]+)"\s+style="width:([^"]+)"/g)) {
      const [, key, width] = match;
      meters.set(key, { style: { width } });
    }
  }

  const bar = {
    dataset: {},
    get firstElementChild() { return html ? {} : null; },
    get innerHTML() { return html; },
    set innerHTML(next) {
      rebuildCount++;
      html = String(next || '');
      parseHtml(html);
    },
    querySelector(selector) {
      if (present.has(selector)) return {};
      const fieldMatch = selector.match(/^\[data-field="([^"]+)"\]$/);
      if (fieldMatch) return fields.get(fieldMatch[1]) || null;
      const meterMatch = selector.match(/^\[data-meter-fill="([^"]+)"\]$/);
      if (meterMatch) return meters.get(meterMatch[1]) || null;
      return null;
    },
  };

  return {
    bar,
    fields,
    meters,
    get rebuildCount() { return rebuildCount; },
    document: { getElementById: id => (id === 'monitorResbar' ? bar : null) },
  };
}

test('resource-bar defaults to the first GPU and preserves explicit PyTorch index zero', () => {
  const dom = createResbarDom();
  const { window } = loadFrontend(['shared/utils', 'monitor/resource-bar'], { window: {}, document: dom.document });
  const gpu = { gpus: [{ index: 1, name: 'RX' }, { index: 0, name: 'iGPU' }, { index: null, name: 'Other' }] };
  const render = selectedGpuIndex => window.resourceBar.render('monitorResbar', { gpu, t: key => key, selectedGpuIndex });
  render();
  assert.match(dom.bar.innerHTML, /value="1" selected>GPU 1 · RX/);
  assert.match(dom.bar.innerHTML, />Other<\/option>/);
  render(0);
  assert.match(dom.bar.innerHTML, /value="0" selected>GPU 0 · iGPU/);
});

test('resource-bar hides GPU load slot when gpu_load_pct is null, guards vram_total_mb<=0, and patches incrementally', () => {
  const dom = createResbarDom();
  const { window } = loadFrontend(['shared/utils', 'monitor/resource-bar'], {
    window: {},
    document: dom.document,
  });
  const t = key => key;

  // 1. Windows AMD fallback: gpu_load_pct/temperature_c/power_w are null, VRAM is valid.
  window.resourceBar.render('monitorResbar', {
    gpu: {
      index: 0,
      name: 'AMD Radeon RX 7900 XTX',
      gpu_load_pct: null,
      vram_used_mb: 6144,
      vram_total_mb: 24576,
      temperature_c: null,
      power_w: null,
    },
    sys: null,
    t,
    locale: 'zh-CN',
  });
  assert.equal(dom.rebuildCount, 1);
  assert.doesNotMatch(dom.bar.innerHTML, /data-meter="gpu"/);
  assert.doesNotMatch(dom.bar.innerHTML, /data-field="load-pct"/);
  assert.match(dom.bar.innerHTML, /AMD Radeon RX 7900 XTX/);
  assert.match(dom.bar.innerHTML, /data-meter="vram"/);
  assert.equal(dom.fields.get('vram-pct').textContent, '25%');
  assert.equal(dom.fields.get('vram-text').textContent, '6.0/24.0G');

  // Incremental VRAM update with gpu_load_pct still null does not rebuild DOM.
  window.resourceBar.render('monitorResbar', {
    gpu: {
      index: 0,
      name: 'AMD Radeon RX 7900 XTX',
      gpu_load_pct: null,
      vram_used_mb: 12288,
      vram_total_mb: 24576,
      temperature_c: null,
      power_w: null,
    },
    sys: null,
    t,
    locale: 'zh-CN',
  });
  assert.equal(dom.rebuildCount, 1);
  assert.equal(dom.fields.get('vram-pct').textContent, '50%');
  assert.equal(dom.meters.get('vram').style.width, '50%');

  // 2. Normal telemetry with gpu_load_pct present rebuilds once and then patches incrementally.
  window.resourceBar.render('monitorResbar', {
    gpu: {
      index: 0,
      name: 'NVIDIA RTX 4090',
      gpu_load_pct: 42,
      vram_used_mb: 8192,
      vram_total_mb: 24576,
      temperature_c: 64,
      power_w: 220,
    },
    sys: null,
    t,
    locale: 'zh-CN',
  });
  assert.equal(dom.rebuildCount, 2);
  assert.match(dom.bar.innerHTML, /data-meter="gpu"/);
  assert.equal(dom.fields.get('load-pct').textContent, '42%');
  assert.equal(dom.meters.get('gpu').style.width, '42%');

  window.resourceBar.render('monitorResbar', {
    gpu: {
      index: 0,
      name: 'NVIDIA RTX 4090',
      gpu_load_pct: 78,
      vram_used_mb: 18432,
      vram_total_mb: 24576,
      temperature_c: 72,
      power_w: 310,
    },
    sys: null,
    t,
    locale: 'zh-CN',
  });
  assert.equal(dom.rebuildCount, 2);
  assert.equal(dom.fields.get('load-pct').textContent, '78%');
  assert.equal(dom.meters.get('gpu').style.width, '78%');
  assert.equal(dom.fields.get('vram-pct').textContent, '75%');
  assert.equal(dom.fields.get('temp-val').textContent, '72°');
  assert.equal(dom.fields.get('power-text').textContent, '310W');

  // 3. vram_total_mb <= 0 hides VRAM slot safely with no NaN%.
  window.resourceBar.render('monitorResbar', {
    gpu: {
      index: 0,
      name: 'Unknown GPU',
      gpu_load_pct: null,
      vram_used_mb: 0,
      vram_total_mb: 0,
      temperature_c: null,
      power_w: null,
    },
    sys: null,
    t,
    locale: 'zh-CN',
  });
  assert.doesNotMatch(dom.bar.innerHTML, /NaN/);
  assert.doesNotMatch(dom.bar.innerHTML, /data-meter="vram"/);
  assert.doesNotMatch(dom.bar.innerHTML, /data-meter="gpu"/);
});

function makeEnvironmentApp(locale = 'zh-CN', fetchImpl = async () => { throw new Error('Unexpected fetch'); }) {
  const { window } = loadFrontend(['shared/utils', 'environment/core', 'environment/render'], {
    window: {},
    fetch: fetchImpl,
  });
  const t = makeTranslator(locale);
  return composeMixins(window.utilsMixin, window.environmentCoreMixin, window.environmentRenderMixin, {
    t,
    _envCardOpen: () => true,
    _refreshIconHtml: () => '',
    renderEnvironment() {},
    scheduleEnvironmentRender() {},
    startProgress() {},
    finishProgress() {},
    realtimeSubscribe() {},
    realtimeUnsubscribe() {},
  });
}

test('environment page gates ROCm rows, displays ROCm backend labels, and filters Hero acceleration count', async () => {
  let fetchCalled = false;
  const app = makeEnvironmentApp('zh-CN', async () => {
    fetchCalled = true;
    return { ok: true, json: async () => ({}) };
  });
  const T = key => app.t('environment.' + key);

  // Windows ROCm: xformers, FA, Triton, MOSS all unavailable and cannot be installed.
  app.xfStatus = {
    installed: false,
    can_install: false,
    reason: 'rocm_unsupported',
    backend: 'rocm',
    backend_label: 'ROCm 7.2.1',
    env: { python_tag: 'cp312', torch_ver: '2.7.0+rocm7.2', backend_label: 'ROCm 7.2.1' },
  };
  app.faStatus = {
    installed: false,
    can_install: false,
    reason: 'rocm_unsupported',
    env: { python: '3.12', torch: '2.7.0+rocm7.2', backend: 'rocm', backend_label: 'ROCm 7.2.1', hip: '7.2.1' },
  };
  app.tritonStatus = {
    installed: false,
    can_install: false,
    reason: 'rocm_windows_unsupported',
    backend: 'rocm',
    backend_label: 'ROCm 7.2.1',
  };
  app.mossAccelStatus = {
    installed: false,
    available: false,
    enabled: false,
    can_install: false,
    reason: 'unsupported_backend',
    env: { python: '3.12', torch: '2.7.0+rocm7.2', backend: 'rocm', backend_label: 'ROCm 7.2.1', hip: '7.2.1' },
  };

  const xfHtml = app._renderXfRow(T);
  assert.doesNotMatch(xfHtml, /data-env-action="xf"/);
  assert.match(xfHtml, /ROCm 7\.2\.1/);
  assert.doesNotMatch(xfHtml, /CUDA/);
  assert.match(xfHtml, /无需安装/);
  assert.match(xfHtml, /SDPA/);

  const faHtml = app._renderFaRow(T);
  assert.doesNotMatch(faHtml, /data-env-action="fa-install"/);
  assert.match(faHtml, /ROCm 7\.2\.1/);
  assert.match(faHtml, /已内置 SDPA/);
  assert.match(faHtml, /AOTriton/);

  const tritonWinHtml = app._renderTritonRow(T);
  assert.doesNotMatch(tritonWinHtml, /data-env-action="triton"/);
  assert.match(tritonWinHtml, /ROCm 7\.2\.1/);
  assert.match(tritonWinHtml, /当前后端不适用/);

  const mossHtml = app._renderMossAccelRow(T);
  assert.doesNotMatch(mossHtml, /data-env-action="moss-accel-/);
  assert.match(mossHtml, /ROCm 7\.2\.1/);
  assert.match(mossHtml, /当前后端不适用/);

  // Defense-in-depth: install methods refuse when can_install === false.
  await app.xfInstall();
  await app.tritonInstall();
  assert.equal(fetchCalled, false);

  // Windows ROCm Hero overview: 0 applicable optional packages -> shows "已使用内置加速" instead of "0/4".
  const winOverview = app._renderOverview(T);
  assert.match(winOverview, /已使用内置加速/);
  assert.doesNotMatch(winOverview, /0\/4/);

  // Linux ROCm: Triton bundled with ROCm (installed: true, can_install: false).
  app.tritonStatus = {
    installed: true,
    can_install: false,
    package: 'pytorch-triton-rocm',
    version: '3.2.0',
    reason: 'bundled_with_rocm',
    backend: 'rocm',
    backend_label: 'ROCm 7.2.1',
  };
  const tritonLinuxHtml = app._renderTritonRow(T);
  assert.match(tritonLinuxHtml, /已安装 · ROCm 内置/);
  assert.match(tritonLinuxHtml, /pytorch-triton-rocm/);
  assert.doesNotMatch(tritonLinuxHtml, /data-env-action="triton"/);

  // Linux ROCm Hero overview: only Triton is applicable -> 1/1 (CUDA-only packages excluded).
  const linuxOverview = app._renderOverview(T);
  assert.match(linuxOverview, /已启用 1\/1 项/);

  // Linux ROCm where bundled pytorch-triton-rocm is missing (installed: false, reason: bundled_with_rocm)
  // still renders the specific bundled_with_rocm guidance rather than generic backendNotApplicable.
  app.tritonStatus = {
    installed: false,
    can_install: false,
    reason: 'bundled_with_rocm',
    backend: 'rocm',
    backend_label: 'ROCm 7.2.1',
  };
  const tritonMissingBundledHtml = app._renderTritonRow(T);
  assert.doesNotMatch(tritonMissingBundledHtml, /data-env-action="triton"/);
  assert.match(tritonMissingBundledHtml, /pytorch-triton-rocm/);

  // MOSS baseline reason interpolates baseline_torch dynamically and reads PyTorch version from env.packages.torch.
  app.mossAccelStatus = {
    installed: false,
    available: false,
    enabled: false,
    can_install: false,
    reason: 'baseline',
    baseline_torch: '2.99.0+cu130',
    env: { python: '3.12', packages: { torch: '2.7.0+rocm7.2' }, backend_label: 'ROCm 7.2.1' },
  };
  const mossBaselineHtml = app._renderMossAccelRow(T);
  assert.match(mossBaselineHtml, /PyTorch 2\.99\.0\+cu130/);
  assert.match(mossBaselineHtml, /PyTorch 2\.7\.0\+rocm7\.2/);
  assert.match(mossBaselineHtml, /ROCm 7\.2\.1/);
});

test('lora-resize uses gpu_available fallback and displays ROCm/CUDA/generic GPU device labels accurately', async () => {
  const localStorage = createMemoryStorage();
  const capturedSelects = [];
  const host = {
    dataset: {},
    innerHTML: '',
    closest: () => null,
  };
  const { window } = loadFrontend(['shared/utils', 'shared/realtime', 'lora-resize/index'], {
    window: {},
    localStorage,
    Alpine: { destroyTree() {}, initTree() {} },
    document: {
      getElementById: id => (id === 'loraResizeControls' ? host : null),
      createElement: () => ({
        firstElementChild: null,
        set innerHTML(v) { this._html = v; },
        get innerHTML() { return this._html || ''; },
      }),
    },
    requestAnimationFrame: fn => fn(),
  });
  const t = makeTranslator('zh-CN');
  const app = composeMixins(window.utilsMixin, window.realtimeMixin, window.loraResizeMixin, {
    t,
    locale: 'zh-CN',
    localeRevision: 1,
    currentRoute: 'lora-resize',
    renderField(def) {
      if (def.key === 'device') capturedSelects.push(def.options);
      return `<div data-field-row="${def.key}"></div>`;
    },
    realtimeSubscribe() {},
    realtimeUnsubscribe() {},
    renderLoraResizeResourceBar() {},
    _loraResizeRestoreTask: async () => {},
    loraResizeSyncTimer() {},
  });

  // 1. ROCm defaults with gpu_available: true (without cuda_available)
  app.loraResizeRequest = async path => path === '/defaults'
    ? {
        gpu_available: true,
        backend: 'rocm',
        backend_label: 'ROCm 7.2.1',
        devices: [
          { id: 'cuda', name: 'AMD Radeon RX 7900 XTX', backend: 'rocm' },
          { id: 'cpu', label: 'CPU' },
        ],
      }
    : null;
  await app.buildLoraResizeForm();
  assert.equal(app.loraResizeSettings.device, 'cuda');
  assert.equal(capturedSelects.length, 1);
  assert.deepEqual({ ...capturedSelects[0][0] }, {
    v: 'cuda',
    l: 'GPU（ROCm）',
    d: 'AMD Radeon RX 7900 XTX',
  });
  assert.doesNotMatch(capturedSelects[0][0].l, /CUDA/);

  // 2. Restore settings falls back to CPU only when both gpu_available and cuda_available are falsy.
  localStorage.setItem('anima-lora-resize-settings', JSON.stringify({ device: 'cuda' }));
  app._loraResizeRestoreSettings({ gpu_available: true, cuda_available: false });
  assert.equal(app.loraResizeSettings.device, 'cuda');
  app._loraResizeRestoreSettings({ gpu_available: false, cuda_available: true });
  assert.equal(app.loraResizeSettings.device, 'cpu');

  // 3. Legacy mock without backend renders generic "GPU" instead of "GPU（CUDA）".
  app.loraResizeDefaults = {
    cuda_available: true,
    devices: [{ id: 'cuda', label: 'GPU (Generic Card)' }, { id: 'cpu', label: 'CPU' }],
  };
  app.loraResizeRenderControls(true);
  assert.equal(capturedSelects[1][0].l, 'GPU');
  assert.equal(capturedSelects[1][0].d, 'Generic Card');
});

function makeTrainingApp(profile, { capabilities = null, locale = 'zh-CN', values = {} } = {}) {
  const context = loadFrontend(['shared/constants', 'shared/utils', 'app/config', ...TRAINING_CORE_SCRIPTS, 'training/config-io'], {
    window: { TRAIN_SECTIONS: trainingFieldSections() },
    document: { getElementById: () => null, querySelectorAll: () => [] },
    btoa,
    TextEncoder,
    clearTimeout,
    requestAnimationFrame: callback => setTimeout(callback, 0),
    cancelAnimationFrame: clearTimeout,
  });
  const w = context.window;
  context.ROUTE_CONFIG = w.ROUTE_CONFIG;
  const t = makeTranslator(locale);
  w.t = t;
  const app = Object.assign({}, w.utilsMixin, w.trainingCoreMixin, w.trainingConfigIoMixin, {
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

test('UI foolproofing disables unsupported select options and one-way locks toggles without trapping imported configs', () => {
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
});

test('training _getEnvHint distinguishes backend unsupported from not installed on ROCm vs CUDA', () => {
  // 1. ROCm Windows: flash, xformers, triton all unsupported (can_install: false); bitsandbytes unavailable.
  const rocm = makeTrainingApp('anima-lora', {
    capabilities: {
      vendor: 'amd',
      backend: 'rocm',
      capabilities: {
        flash_attn: { supported: false, installed: false, can_install: false, reason: 'rocm_unsupported' },
        xformers: { supported: false, installed: false, can_install: false, reason: 'rocm_unsupported' },
        triton: { supported: false, installed: false, can_install: false, reason: 'rocm_windows_unsupported' },
        bitsandbytes_8bit: { supported: false, available: false, reason: 'rocm_unavailable' },
      },
    },
  });
  rocm.faStatus = { installed: false, can_install: false, reason: 'rocm_unsupported' };
  rocm.xfStatus = { installed: false, can_install: false, reason: 'rocm_unsupported' };
  rocm.tritonStatus = { installed: false, can_install: false, reason: 'rocm_windows_unsupported' };

  rocm.form.attn_mode = 'flash';
  assert.equal(rocm._envHintKey('attn_mode'), 'environment.envHintFlashUnsupported');
  assert.doesNotMatch(rocm.envHintText('attn_mode'), /环境管理/);
  assert.match(rocm._getEnvHint('attn_mode'), /SDPA/);

  rocm.form.attn_mode = 'xformers';
  assert.equal(rocm._envHintKey('attn_mode'), 'environment.envHintXformersUnsupported');
  assert.doesNotMatch(rocm.envHintText('attn_mode'), /环境管理/);

  rocm.form.xformers = true;
  assert.equal(rocm._envHintKey('xformers'), 'environment.envHintXformersUnsupported');

  rocm.form.compile = true;
  rocm.form.compile_backend = 'inductor';
  assert.equal(rocm._envHintKey('compile'), 'environment.envHintTritonUnsupported');
  assert.doesNotMatch(rocm.envHintText('compile'), /环境管理/);
  rocm.form.compile_backend = 'eager';
  assert.equal(rocm._envHintKey('compile'), '');
  rocm.form.compile_backend = 'inductor';

  rocm.form.optimizer_type = 'AdamW8bit';
  assert.equal(rocm._envHintKey('optimizer_type'), 'environment.envHintBitsandbytesUnavailable');
  rocm.form.optimizer_type = 'AdamW';
  assert.equal(rocm._envHintKey('optimizer_type'), '');

  rocm.form.lycoris_kernel_backend = 'tilelang';
  assert.equal(rocm._envHintKey('lycoris_kernel_backend'), 'environment.envHintTilelangRocmUnsupported');
  rocm.form.lycoris_kernel_backend = 'torch';
  assert.equal(rocm._envHintKey('lycoris_kernel_backend'), '');

  rocm.form.convrot_int8_bwd = 'int8';
  assert.equal(rocm._envHintKey('convrot_int8_bwd'), 'environment.envHintConvrotInt8BwdUnsupported');

  // 2. Linux ROCm bundled Triton (installed: true, can_install: false) produces no compile/convrot warning.
  rocm.tritonStatus = { installed: true, can_install: false, reason: 'bundled_with_rocm' };
  assert.equal(rocm._envHintKey('compile'), '');
  assert.equal(rocm._envHintKey('convrot_int8_bwd'), '');

  // 3. NVIDIA CUDA where components are not installed yet (can_install: true) guides user to Environment.
  const cuda = makeTrainingApp('anima-lora', { capabilities: null });
  cuda.faStatus = { installed: false, can_install: true };
  cuda.xfStatus = { installed: false }; // legacy mock without can_install defaults to true
  cuda.tritonStatus = { installed: false };

  cuda.form.attn_mode = 'flash';
  assert.equal(cuda._envHintKey('attn_mode'), 'environment.envHintFlashNotInstalled');
  assert.match(cuda.envHintText('attn_mode'), /环境管理/);

  cuda.form.attn_mode = 'xformers';
  assert.equal(cuda._envHintKey('attn_mode'), 'environment.envHintXformersNotInstalled');

  cuda.form.compile = true;
  cuda.form.compile_backend = 'inductor';
  assert.equal(cuda._envHintKey('compile'), 'environment.envHintTritonNotInstalled');
  cuda.form.compile_backend = 'eager';
  assert.equal(cuda._envHintKey('compile'), '');

  cuda.form.convrot_int8_bwd = 'int8';
  assert.equal(cuda._envHintKey('convrot_int8_bwd'), 'environment.envHintConvrotInt8BwdTritonNotInstalled');
});

test('loadSystemCapabilities caches successful response and gracefully degrades to null on error', async () => {
  let calls = 0;
  let shouldFail = true;
  const context = loadFrontend(['shared/utils', ...TRAINING_CORE_SCRIPTS], {
    window: { animaUrl: p => p },
    fetch: async () => {
      calls++;
      if (shouldFail) throw new Error('offline');
      return {
        ok: true,
        json: async () => ({
          vendor: 'amd',
          backend: 'rocm',
          backend_label: 'ROCm 7.2.1',
          capabilities: { sdpa: true },
        }),
      };
    },
  });
  const app = composeMixins(context.window.utilsMixin, context.window.trainingCoreMixin);

  // Failure degrades to null without throwing.
  assert.equal(await app.loadSystemCapabilities(), null);
  assert.equal(app.systemCapabilities, null);
  assert.equal(calls, 1);

  // Subsequent success is cached; force=true re-fetches updated capabilities.
  shouldFail = false;
  const first = await app.loadSystemCapabilities();
  assert.equal(first.backend, 'rocm');
  const second = await app.loadSystemCapabilities();
  assert.equal(second, first);
  assert.equal(calls, 2);

  const forced = await app.loadSystemCapabilities(true);
  assert.equal(forced.backend, 'rocm');
  assert.equal(calls, 3);
});

test('loadSystemCapabilities(true) ignores stale out-of-order responses', async () => {
  const resolvers = [];
  const context = loadFrontend(['shared/utils', ...TRAINING_CORE_SCRIPTS], {
    window: { animaUrl: p => p },
    fetch: () => new Promise(resolve => resolvers.push(resolve)),
  });
  const app = composeMixins(context.window.utilsMixin, context.window.trainingCoreMixin);

  const staleReq = app.loadSystemCapabilities(true);
  const freshReq = app.loadSystemCapabilities(true);
  assert.equal(resolvers.length, 2);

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
});

test('environment task completion force-refreshes systemCapabilities for acceleration components', async () => {
  const context = loadFrontend(['shared/utils', 'environment/tasks'], {
    window: { animaUrl: p => p },
  });
  let loadForceArgs = [];
  let readonlyRefreshed = 0;
  const app = composeMixins(context.window.utilsMixin, context.window.environmentTasksMixin, {
    form: { compile: false },
    t: k => k,
    tritonRefresh: async () => {},
    faRefresh: async () => {},
    xfRefresh: async () => {},
    mossAccelRefresh: async () => {},
    loadSystemCapabilities: async force => { loadForceArgs.push(force); },
    updateReadonlyStates: () => { readonlyRefreshed++; },
    finishProgress: () => {},
    scheduleEnvironmentRender: () => {},
    realtimeUnsubscribe: () => {},
  });

  await app._finalizeEnvironmentRealtimeTask('triton', { done: true, success: true }, false);
  assert.deepEqual(loadForceArgs, [true]);
  assert.equal(readonlyRefreshed, 1);

  await app._finalizeEnvironmentRealtimeTask('xf', { done: true, success: true }, false);
  await app._finalizeEnvironmentRealtimeTask('fa', { done: true, success: true }, false);
  await app._finalizeEnvironmentRealtimeTask('mossAccel', { done: true, success: true }, false);
  assert.deepEqual(loadForceArgs, [true, true, true, true]);
  assert.equal(readonlyRefreshed, 4);
});
