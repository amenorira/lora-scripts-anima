const { test } = require('node:test');
const assert = require('node:assert/strict');
const { loadGlobalFrontend, loadFrontend, composeMixins, createMemoryStorage, response, deferred, readRepo } = require('./helpers.cjs');

global.localStorage = createMemoryStorage();
const zhDict = JSON.parse(readRepo('frontend/i18n/zh-CN.json'));

global.requestAnimationFrame = () => 0;
global.document = {
  hidden: false,
  getElementById: () => null,
  querySelector: () => null,
  querySelectorAll: () => [],
};
global.window = {};
loadGlobalFrontend(['training/timestep-model', 'shared/utils', 'monitor/logs', 'monitor/core', 'monitor/render']);

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    _set: set,
    add: (...cs) => cs.forEach(c => String(c).split(/\s+/).filter(Boolean).forEach(cls => set.add(cls))),
    remove: (...cs) => cs.forEach(c => String(c).split(/\s+/).filter(Boolean).forEach(cls => set.delete(cls))),
    toggle(c, force) {
      const on = force === undefined ? !set.has(c) : Boolean(force);
      if (on) set.add(c);
      else set.delete(c);
      return on;
    },
    contains: c => set.has(c),
  };
}

function makeEl(tag = 'div', attrs = {}) {
  const listeners = new Map();
  const classList = makeClassList(attrs.class ? String(attrs.class).split(/\s+/) : []);
  const dataset = {};
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith('data-')) {
      dataset[k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase())] = String(v);
    }
  }
  const el = {
    tagName: tag,
    tag,
    nodeType: 1,
    isConnected: true,
    hidden: false,
    attrs: { ...attrs },
    style: {},
    dataset,
    children: [],
    parentNode: null,
    clientWidth: 420,
    clientHeight: 220,
    offsetWidth: 244,
    offsetHeight: 256,
    _html: '',
    _text: '',
    _parsed: [],
    classList,
    setAttribute(k, v) {
      this.attrs[k] = String(v);
      if (k === 'class') {
        classList._set.clear();
        String(v).split(/\s+/).filter(Boolean).forEach(c => classList._set.add(c));
      }
      if (k.startsWith('data-')) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
        this.dataset[camel] = String(v);
      }
    },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : undefined; },
    removeAttribute(k) { delete this.attrs[k]; },
    appendChild(child) {
      child.parentNode = this;
      this.children.push(child);
      return child;
    },
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx >= 0) this.children.splice(idx, 1);
      child.parentNode = null;
    },
    remove() {
      this.removed = true;
      this.parentNode?.removeChild?.(this);
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    removeEventListener(type, fn) {
      if (!listeners.has(type)) return;
      listeners.set(type, listeners.get(type).filter(f => f !== fn));
    },
    emit(type, ev = {}) {
      for (const fn of (listeners.get(type) || [])) fn(ev);
    },
    closest() { return null; },
    getBoundingClientRect() { return { left: 0, top: 0, right: el.clientWidth, bottom: el.clientHeight, width: el.clientWidth, height: el.clientHeight }; },
    querySelector(sel) {
      if (sel === 'text') return this.children.find(c => c.tagName === 'text') || null;
      return this.querySelectorAll(sel)[0] || null;
    },
    querySelectorAll(sel) {
      const parts = String(sel).split(',').map(s => s.trim()).filter(Boolean);
      const matchesOne = (node, s) => {
        if (s === 'rect') return node.tagName === 'rect';
        if (s.startsWith('.')) return node.classList.contains(s.slice(1));
        const exact = /^\[([^=\]]+)="([^"]+)"\]$/.exec(s);
        if (exact) return node.getAttribute(exact[1]) === exact[2];
        const pres = /^\[([^=\]]+)\]$/.exec(s);
        if (pres) return node.getAttribute(pres[1]) !== undefined;
        return false;
      };
      const out = [];
      const walk = list => {
        for (const c of list) {
          if (parts.some(p => matchesOne(c, p))) out.push(c);
          if (c.children?.length) walk(c.children);
        }
      };
      walk(this.children);
      walk(this._parsed);
      return out;
    },
  };
  Object.defineProperty(el, 'innerHTML', {
    get() { return el._html; },
    set(val) {
      el._html = String(val);
      el.children.length = 0;
      el._parsed = [];
      const tagRe = /<(circle|g|line|rect|path|text|button|div|span)\b([^>]*)>/g;
      let m;
      while ((m = tagRe.exec(el._html)) !== null) {
        const node = makeEl(m[1]);
        const attrRe = /([a-zA-Z0-9_-]+)(?:="([^"]*)")?/g;
        let am;
        while ((am = attrRe.exec(m[2])) !== null) {
          if (am[1]) node.setAttribute(am[1], am[2] ?? '');
        }
        el._parsed.push(node);
        if (el.tagName === 'g' && (el.attrs['data-dd-grid-lines'] !== undefined || el.attrs['data-dd-ag'] !== undefined || m[1] === 'line')) {
          el.children.push(node);
        }
      }
    },
  });
  Object.defineProperty(el, 'textContent', {
    get() { return el._text; },
    set(val) { el._text = String(val); },
  });
  return el;
}

function makeWrapStage(mode = 'quadrant', stageW = 680, stageH = 0) {
  const resetBtn = { hidden: true, closest: () => null };
  const svg = makeEl('svg');
  svg.clientWidth = stageW;
  const stage = makeEl('div');
  stage.clientWidth = stageW;
  stage.clientHeight = stageH || 0;
  const wrap = makeEl('div');
  wrap.dataset = { mode };
  wrap.querySelector = sel => (
    sel === '[data-dd-zoom-reset]' ? resetBtn
      : sel === '[data-dd-hero-stage]' ? stage
        : sel === '[data-dd-hero-svg]' ? svg
          : null
  );
  return { wrap, stage, svg, resetBtn };
}

function withMockEnv(env, fn) {
  const prev = {
    document: global.document,
    requestAnimationFrame: global.requestAnimationFrame,
    cancelAnimationFrame: global.cancelAnimationFrame,
    setTimeout: global.setTimeout,
    clearTimeout: global.clearTimeout,
    performance: global.performance,
    fetch: global.fetch,
    innerWidth: global.window.innerWidth,
    innerHeight: global.window.innerHeight,
  };
  const restore = () => {
    global.document = prev.document;
    global.requestAnimationFrame = prev.requestAnimationFrame;
    global.cancelAnimationFrame = prev.cancelAnimationFrame;
    global.setTimeout = prev.setTimeout;
    global.clearTimeout = prev.clearTimeout;
    global.performance = prev.performance;
    global.fetch = prev.fetch;
    global.window.innerWidth = prev.innerWidth;
    global.window.innerHeight = prev.innerHeight;
  };
  if ('document' in env) global.document = env.document;
  if ('requestAnimationFrame' in env) global.requestAnimationFrame = env.requestAnimationFrame;
  if ('cancelAnimationFrame' in env) global.cancelAnimationFrame = env.cancelAnimationFrame;
  if ('setTimeout' in env) global.setTimeout = env.setTimeout;
  if ('clearTimeout' in env) global.clearTimeout = env.clearTimeout;
  if ('performance' in env) global.performance = env.performance;
  if ('fetch' in env) global.fetch = env.fetch;
  if ('innerWidth' in env) global.window.innerWidth = env.innerWidth;
  if ('innerHeight' in env) global.window.innerHeight = env.innerHeight;
  try {
    const out = fn();
    if (out && typeof out.then === 'function') {
      return out.then(
        res => { restore(); return res; },
        err => { restore(); throw err; },
      );
    }
    restore();
    return out;
  } catch (err) {
    restore();
    throw err;
  }
}

function makeApp(overrides = {}) {
  const base = composeMixins(window.utilsMixin, window.monitorCoreMixin, window.monitorRenderMixin);
  return Object.assign(base, {
    currentRoute: 'monitor-dashboard',
    monitorTab: 'overview',
    selectedRunDir: 'output/demo',
    liveTaskId: '',
    locale: 'zh-CN',
    localeRevision: 0,
    logTotal: 0,
    previews: [],
    t(key) { return key.split('.').reduce((v, part) => v?.[part], zhDict) ?? key; },
    escapeJsString(s) { return String(s ?? '').replace(/\\/g, '\\\\').replace(/'/g, "\\'"); },
    toast() {},
    navigate() {},
    renderDashboard() {},
    _patchDatasetDiagModal() {},
    _syncDatasetDiagImageStyle() {},
  }, overrides);
}

const SAMPLE_DATA = {
  available: true,
  profile: 'anima-lora',
  run_id: 'r1',
  available_runs: ['r0', 'r1'],
  timestep_scale: 'unit',
  thresholds: { high_residual: 0.2, low_residual: -0.2, converging_slope: -0.02, min_count: 3, num_bins: 10 },
  summary: {
    samples: 30, non_finite_total: 1, images_total: 4, images_qualified: 4, images_skipped: 0,
    step_from: 1, step_to: 30, epoch_from: 1, epoch_to: 5, mean_loss: 0.24,
    has_slope: true, has_reg_images: true, multi_gpu_partial: false, num_processes: 1,
    counts: { attention: 1, learning: 1, easy: 1, normal: 0, non_finite: 1, insufficient: 0 },
  },
  noise_zones: {
    high: { count: 12, share: 0.4, mean_loss: 0.36, mean_residual: 0.12 },
    mid: { count: 9, share: 0.3, mean_loss: 0.22, mean_residual: 0.01 },
    low: { count: 9, share: 0.3, mean_loss: 0.12, mean_residual: -0.08 },
  },
  by_timestep: [
    { bin: 0, timestep_from: 0.0, timestep_to: 0.5, count: 15, comparable_count: 15, mean_loss: 0.14 },
    { bin: 1, timestep_from: 0.5, timestep_to: 1.0, count: 15, comparable_count: 15, mean_loss: 0.34 },
  ],
  by_resolution: [
    { key: '768x1024', label: '768x1024', count: 15, comparable_count: 15, images: 2, mean_loss: 0.28, mean_residual: 0.28 },
    { key: '1024x1024', label: '1024x1024', count: 15, comparable_count: 15, images: 2, mean_loss: 0.18, mean_residual: -0.25 },
  ],
  by_batch_size: [{ key: '2', label: 'bs 2', count: 30, comparable_count: 30, images: 4, mean_loss: 0.24, mean_residual: 0.0 }],
  by_subset: [
    { key: '0-0', label: '10_char', is_reg: false, count: 22, comparable_count: 22, images: 3, mean_loss: 0.25, mean_residual: 0.08 },
    { key: '0-1', label: '1_reg', is_reg: true, count: 8, comparable_count: 8, images: 1, mean_loss: 0.19, mean_residual: -0.18 },
  ],
  by_directory: [
    { key: 'D:/ds/char', label: 'ds/char', full_path: 'D:/ds/char', count: 22, comparable_count: 22, images: 3, mean_loss: 0.25, mean_residual: 0.08 },
  ],
  by_image: [
    {
      image_id: 'aaaaaaaaaaaaaaaa', image: 'D:/ds/char/bad.png', name: 'bad.png',
      directory: 'D:/ds/char', dir_label: 'ds/char', resolution: '768x1024', subset: '0-0', subset_label: '10_char',
      is_reg: false, count: 8, comparable_count: 8, non_finite_count: 0, epochs: 4, mean_loss: 0.32, mean_residual: 0.42, slope: 0.03,
      noise_zones: { high: { count: 4, comparable_count: 4, mean_residual: 0.52 }, mid: { count: 2, comparable_count: 2, mean_residual: 0.35 }, low: { count: 2, comparable_count: 2, mean_residual: 0.20 } },
      status: 'attention', thumb_url: '/api/image-preview?path=aaaaaaaaaaaaaaaa', preview_url: '',
    },
    {
      image_id: 'bbbbbbbbbbbbbbbb', image: 'D:/ds/char/learn.png', name: 'learn.png',
      directory: 'D:/ds/char', dir_label: 'ds/char', resolution: '768x1024', subset: '0-0', subset_label: '10_char',
      is_reg: false, count: 8, comparable_count: 8, non_finite_count: 0, epochs: 4, mean_loss: 0.29, mean_residual: 0.25, slope: -0.06,
      noise_zones: { high: { count: 3, comparable_count: 3, mean_residual: 0.28 }, mid: { count: 3, comparable_count: 3, mean_residual: 0.24 }, low: { count: 2, comparable_count: 2, mean_residual: 0.21 } },
      status: 'learning', thumb_url: '', preview_url: '',
    },
    {
      image_id: 'cccccccccccccccc', image: 'D:/ds/char/nan.png', name: 'nan.png',
      directory: 'D:/ds/char', dir_label: 'ds/char', resolution: '1024x1024', subset: '0-0', subset_label: '10_char',
      is_reg: false, count: 6, comparable_count: 6, non_finite_count: 1, epochs: 3, mean_loss: 0.21, mean_residual: 0.05, slope: -0.01,
      noise_zones: { high: { count: 2, comparable_count: 2, mean_residual: 0.08 }, mid: { count: 2, comparable_count: 2, mean_residual: 0.05 }, low: { count: 2, comparable_count: 2, mean_residual: 0.02 } },
      status: 'non_finite', thumb_url: '', preview_url: '',
    },
    {
      image_id: 'dddddddddddddddd', image: 'D:/ds/reg/reg1.png', name: 'reg1.png',
      directory: 'D:/ds/reg', dir_label: 'ds/reg', resolution: '1024x1024', subset: '0-1', subset_label: '1_reg',
      is_reg: true, count: 8, comparable_count: 8, non_finite_count: 0, epochs: 4, mean_loss: 0.14, mean_residual: -0.32, slope: -0.02,
      noise_zones: { high: { count: 3, comparable_count: 3, mean_residual: -0.30 }, mid: { count: 3, comparable_count: 3, mean_residual: -0.34 }, low: { count: 2, comparable_count: 2, mean_residual: -0.31 } },
      status: 'easy', thumb_url: '', preview_url: '',
    },
  ],
};

test('dashboard overview, images view, smart groups deduplication, folding, filtering, and sorting', async () => {
  const seenUrls = [];
  await withMockEnv({
    fetch: async url => {
      seenUrls.push(String(url));
      if (String(url).includes('/api/monitor/dataset-diagnostics?')) return response(SAMPLE_DATA);
      throw new Error('Unexpected fetch: ' + url);
    },
  }, async () => {
    const a = makeApp();
    await a.loadDatasetDiagnostics();
    assert.equal(a.datasetDiagSubTab, 'overview');
    assert.equal(a.datasetDiagPreset, 'all');
    assert.equal(a.datasetDiagRegMode, 'exclude');
    assert.equal(a._datasetDiagHasActiveFilter(), false);
    assert.deepEqual(a._ddRegOptions().map(o => o.value), ['exclude', 'only', 'all']);
    assert.equal(a._datasetDiagFilteredImages().length, 3);
    assert.equal(a._datasetDiagFilteredImages({ ignoreReg: true }).length, 4);

    a.openDatasetDiagPreset('non_finite');
    assert.equal(a.datasetDiagSubTab, 'images');
    assert.deepEqual(a._datasetDiagFilteredImages().map(i => i.name), ['nan.png']);

    const runOpts = a._ddRunOptions();
    assert.equal(runOpts[0].value, 'all');
    assert.equal(runOpts.length, 3);

    a.setDatasetDiagPreset('attention');
    assert.deepEqual(a._datasetDiagFilteredImages().map(i => i.name), ['bad.png']);

    const withNormal = structuredClone(SAMPLE_DATA);
    withNormal.by_image.push({
      image_id: 'eeeeeeeeeeeeeeee', image: 'D:/ds/char/ok.png', name: 'ok.png',
      directory: 'D:/ds/char', dir_label: 'ds/char', resolution: '1024x1024', subset: '0-0', subset_label: '10_char',
      is_reg: false, count: 6, comparable_count: 6, non_finite_count: 0, epochs: 4, mean_loss: 0.24, mean_residual: 0.02, slope: -0.01,
      status: 'normal', thumb_url: '', preview_url: '',
    });
    const normApp = makeApp({ datasetDiagData: withNormal });
    normApp.setDatasetDiagPreset('normal');
    assert.deepEqual(normApp._datasetDiagFilteredImages().map(i => i.name), ['ok.png']);
    const bd = normApp._ddStatusBreakdown(withNormal);
    assert.equal(bd.total, 5);
    assert.equal(
      bd.counts.non_finite + bd.counts.attention + bd.counts.learning + bd.counts.normal + bd.counts.easy + bd.counts.unqualified,
      5,
    );

    a.setDatasetDiagPreset('easy');
    assert.deepEqual(a._datasetDiagFilteredImages(), []);
    a.setDatasetDiagRegMode('all');
    assert.deepEqual(a._datasetDiagFilteredImages().map(i => i.name), ['reg1.png']);

    a.setDatasetDiagPreset('all');
    a.toggleDatasetDiagGroupFilter('resolution', '768x1024', '768 × 1024');
    assert.deepEqual(a._datasetDiagFilteredImages().map(i => i.name), ['bad.png', 'learn.png']);

    a.clearDatasetDiagGroupFilter();
    a.setDatasetDiagRegMode('only');
    assert.deepEqual(a._datasetDiagFilteredImages().map(i => i.name), ['reg1.png']);

    a.setDatasetDiagRegMode('all');
    a.setDatasetDiagSearch('learn');
    assert.deepEqual(a._datasetDiagFilteredImages().map(i => i.name), ['learn.png']);

    a.resetDatasetDiagFilters();
    assert.equal(a.datasetDiagRegMode, 'all');
    a.setDatasetDiagSort('slope_asc');
    assert.equal(a._datasetDiagFilteredImages()[0].name, 'learn.png');

    // Overview shell & inline notices
    a.setDatasetDiagSubTab('overview');
    const overviewHtml = a._renderDatasetDiagTab(k => a.tMonitor(k));
    assert.ok(overviewHtml.includes('id="ddViewTabOverview"'));
    assert.ok(overviewHtml.includes('id="ddViewTabImages"'));
    assert.ok(overviewHtml.includes('id="ddInfoBtn"') && overviewHtml.includes("openParameterDoc('dataset-diagnostics')"));
    assert.ok(overviewHtml.includes('data-dd-unknown-ts-note hidden'));

    const inlineHintsData = structuredClone(SAMPLE_DATA);
    inlineHintsData.summary.multi_gpu_partial = true;
    inlineHintsData.summary.unknown_timestep_count = 4;
    inlineHintsData.summary.has_slope = false;
    a.datasetDiagData = inlineHintsData;
    const inlineHtml = a._renderDatasetDiagTab(k => a.tMonitor(k));
    assert.ok(inlineHtml.includes(`data-dd-multi-gpu-note>${a.tMonitor('ddMultiGpuNotice')}</span>`));
    assert.ok(inlineHtml.includes('data-dd-unknown-ts-note><span data-dd-unknown-ts-text>'));
    assert.ok(inlineHtml.includes('data-dd-early-slope-note>'));
    a.datasetDiagData = SAMPLE_DATA;

    // Live indicator pill states
    const liveApp = makeApp({
      datasetDiagData: SAMPLE_DATA, selectedRunDir: '', liveTaskId: 'task-1', controlTask: 'task-1',
      monitorData: { state: 'RUNNING' }, controlState: { state: 'running' },
    });
    assert.ok(liveApp._renderDatasetDiagHeading(k => liveApp.tMonitor(k), SAMPLE_DATA).includes('data-dd-live-state data-phase="running"'));
    liveApp.controlState = { state: 'paused' };
    assert.ok(liveApp._renderDatasetDiagHeading(k => liveApp.tMonitor(k), SAMPLE_DATA).includes('data-phase="paused"'));

    // Active filter pill on overview
    a.setDatasetDiagPreset('attention');
    const filteredOverviewHtml = a._renderDatasetDiagTab(k => a.tMonitor(k));
    assert.ok(filteredOverviewHtml.includes('openDatasetDiagFilteredImages()'));
    assert.ok(filteredOverviewHtml.includes('resetDatasetDiagFilters()'));
    a.setDatasetDiagPreset('all');

    // Images view (grid + sortable table)
    a.setDatasetDiagSubTab('images');
    const imagesHtml = a._renderDatasetDiagTab(k => a.tMonitor(k));
    assert.ok(imagesHtml.includes('id="datasetDiagImagesSection"'));
    assert.ok(imagesHtml.includes('bad.png') && imagesHtml.includes('768 × 1024'));
    a.setDatasetDiagViewMode('table');
    const tableHtml = a._renderDatasetDiagTab(k => a.tMonitor(k));
    assert.equal((tableHtml.match(/class="output-table-sort m-dd-th-sort/g) || []).length, 5);
    a.setDatasetDiagViewMode('grid');

    // Residual color thresholds & gauge width scaling
    assert.match(a._ddResidualColor(0.25), /^color-mix\(/);
    assert.equal(a._ddResidualColor(0.0, { kind: 'graphic' }), 'var(--text-tertiary)');
    assert.ok(a._ddResidualColor(0.15, { scale: 'group' }).includes('var(--danger)'));
    assert.ok(a._ddResidualColor(0.15).includes('var(--warning)') && !a._ddResidualColor(0.15).includes('var(--danger)'));
    const grpGauge = a._ddGaugeMetrics(0.026, 0.20, { scale: 'group' });
    const imgGauge = a._ddGaugeMetrics(0.026, 0.45);
    assert.ok(grpGauge.width > imgGauge.width * 1.8);

    // Smart groups: deduplicate directory ONLY on true 1-to-1 bijection over by_image
    const smartGroupsData = structuredClone(SAMPLE_DATA);
    smartGroupsData.summary = { ...smartGroupsData.summary, bucket_ar_error: 0.068 };
    smartGroupsData.by_directory = [
      { key: 'D:/ds/char', label: 'ds/char', full_path: 'D:/ds/char', count: 22, comparable_count: 22, images: 3, mean_loss: 0.25, mean_residual: 0.08, attention_count: 1, non_finite_count: 0, slope: -0.025 },
      { key: 'D:/ds/reg', label: 'ds/reg', full_path: 'D:/ds/reg', count: 8, comparable_count: 8, images: 1, mean_loss: 0.19, mean_residual: -0.18, attention_count: 0, non_finite_count: 0, slope: 0.012 },
    ];
    smartGroupsData.by_batch_size = [
      { key: '2', label: 'bs 2', count: 24, comparable_count: 12, images: 3, mean_loss: 0.23, mean_residual: -0.02 },
      { key: '1', label: 'bs 1', count: 6, comparable_count: 6, images: 1, mean_loss: 0.30, mean_residual: 0.14 },
    ];
    smartGroupsData.by_subset[0] = {
      ...smartGroupsData.by_subset[0],
      comparable_count: 22, expected_images: 10, num_repeats: 2, loss_weight: 0.5,
      attention_count: 2, non_finite_count: 0, slope: -0.025, aug_flags: ['flip_aug'],
    };
    const dedupedGroupsHtml = a._renderDatasetDiagGroupsCard(k => a.tMonitor(k), smartGroupsData);
    assert.ok(!dedupedGroupsHtml.includes('data-dd-group-dim="directory"'));
    assert.ok(dedupedGroupsHtml.includes('data-dd-group-dim="batch_size"'));
    const batchSection = dedupedGroupsHtml.slice(dedupedGroupsHtml.indexOf('data-dd-group-dim="batch_size"'));
    assert.ok(!batchSection.includes('is-clickable'), 'Batch rows stay non-clickable');
    assert.ok(dedupedGroupsHtml.includes('-2.5%/ep'));
    assert.ok(dedupedGroupsHtml.includes('6.8%'));
    assert.ok(dedupedGroupsHtml.includes('0.2500'));

    // Stats collision WITHOUT matching image membership must NOT hide directory
    const statsCollisionData = structuredClone(SAMPLE_DATA);
    statsCollisionData.by_directory = SAMPLE_DATA.by_subset.map((r, i) => ({
      key: `D:/ds/other_${i}`, label: `other_${i}`, count: r.count, comparable_count: r.count, images: r.images, mean_loss: r.mean_loss, mean_residual: r.mean_residual,
    }));
    assert.ok(a._renderDatasetDiagGroupsCard(k => a.tMonitor(k), statsCollisionData).includes('data-dd-group-dim="directory"'));

    // Dimensions with >5 items fold excess items inside data-dd-group-fold
    smartGroupsData.by_subset = Array.from({ length: 7 }, (_, i) => ({
      key: `0-${i}`, label: `sub_${i}`, count: 5, comparable_count: 5, images: 2, mean_loss: 0.25, mean_residual: (i === 6 ? 0.65 : (i - 3) * 0.04),
    }));
    const fullGroupsHtml = a._renderDatasetDiagGroupsCard(k => a.tMonitor(k), smartGroupsData);
    assert.ok(fullGroupsHtml.includes('data-dd-group-fold="subset"'));

    // Resolution order vs residual sort toggle
    smartGroupsData.by_resolution = [
      { key: '192x256', label: '192x256', count: 5, comparable_count: 5, images: 2, mean_loss: 0.24, mean_residual: 0.01 },
      { key: '224x224', label: '224x224', count: 5, comparable_count: 5, images: 2, mean_loss: 0.24, mean_residual: 0.45 },
      { key: '256x192', label: '256x192', count: 5, comparable_count: 5, images: 2, mean_loss: 0.24, mean_residual: 0.05 },
      { key: '320x320', label: '320x320', count: 5, comparable_count: 5, images: 2, mean_loss: 0.24, mean_residual: -0.05 },
    ];
    a.datasetDiagResoSort = 'residual';
    const sortedResoHtml = a._renderDatasetDiagGroupsCard(k => a.tMonitor(k), smartGroupsData);
    assert.ok(sortedResoHtml.indexOf('data-dd-group-row-key="resolution::224x224"') < sortedResoHtml.indexOf('data-dd-group-row-key="resolution::192x256"'));
    a.datasetDiagResoSort = 'order';

    // Hovering batch_size overlays noise comparison
    assert.equal(a._ddResolveActiveNoiseComparison(smartGroupsData, null), null);
    a._datasetDiagHoverPreview = { kind: 'group', dim: 'batch_size', key: '2' };
    assert.equal(a._ddResolveActiveNoiseComparison(smartGroupsData, null).dim, 'batch_size');
    a._datasetDiagHoverPreview = null;

    // Omit group comparison when no dimension has >= 2 groups
    const singleGroup = structuredClone(SAMPLE_DATA);
    singleGroup.by_resolution = [SAMPLE_DATA.by_resolution[0]];
    singleGroup.by_subset = [SAMPLE_DATA.by_subset[0]];
    singleGroup.by_directory = [SAMPLE_DATA.by_directory[0]];
    assert.equal(a._renderDatasetDiagGroupsCard(k => a.tMonitor(k), singleGroup), '');

    // Switching run_id forwards run_id parameter
    await a.setDatasetDiagRunId('all');
    assert.ok(seenUrls.some(u => u.includes('run_id=all')));
    await a.setDatasetDiagRunId('r0');
    assert.ok(seenUrls.some(u => u.includes('run_id=r0')));
  });
});

test('zone clicks select images by status when the same slope has different per-image thresholds', () => {
  const data = structuredClone(SAMPLE_DATA);
  data.thresholds.converging_slope = -0.10 / 19;
  const [late, full] = data.by_image;
  Object.assign(late, { slope: -0.01, converging_slope: -0.02 });
  Object.assign(full, { slope: -0.01, converging_slope: data.thresholds.converging_slope });
  const app = makeApp({ datasetDiagData: data, datasetDiagShowZones: true, datasetDiagPreset: 'all' });
  const { wrap, stage, svg } = makeWrapStage('quadrant', 680, 440);
  const panel = makeEl();
  panel.querySelectorAll = sel => sel === '[data-dd-hero-wrap]' ? [wrap] : [];
  withMockEnv({document: panel}, () => app._bindDatasetDiagCharts(panel));
  const chart = wrap._ddChartState;
  const attention = svg.querySelector('[data-dd-zone-preset="attention"]');
  const learning = svg.querySelector('[data-dd-zone-preset="learning"]');
  const attentionBottom = Number(attention.getAttribute('y')) + Number(attention.getAttribute('height'));
  const learningTop = Number(learning.getAttribute('y'));
  assert.ok(Math.abs(attentionBottom - chart.toY(full.converging_slope)) < 0.2);
  assert.ok(Math.abs(learningTop - chart.toY(late.converging_slope)) < 0.2);
  for (const dot of chart.coords.filter(dot => dot.image_id === late.image_id || dot.image_id === full.image_id)) {
    assert.ok(dot.cy > attentionBottom && dot.cy < learningTop);
  }

  const click = y => stage.emit('click', {clientX: chart.toX(0.35), clientY: y});
  const selected = () => app._datasetDiagFilteredImages().map(img => img.image_id);
  click(chart.toY(late.slope));
  assert.equal(app.datasetDiagPreset, 'all');
  click((chart.padT + attentionBottom) / 2);
  assert.deepEqual(selected(), [late.image_id]);
  click((learningTop + chart.padT + chart.plotH) / 2);
  assert.deepEqual(selected(), [full.image_id]);
  const modal = image => app._renderDatasetDiagModalRightHtml(key => app.t('monitor.' + key), { image });
  assert.doesNotMatch(modal(late), /m-dd-group-trend-pill is-good/);
  assert.match(modal(full), /m-dd-group-trend-pill is-good/);
});

test('a late response after leaving and returning to a dot preserves the new request', async () => {
  const requests = [];
  await withMockEnv({
    setTimeout: fn => fn,
    clearTimeout() {},
    fetch: () => {
      const gate = deferred();
      requests.push(gate);
      return gate.promise;
    },
  }, async () => {
    const app = makeApp();
    app.previewDatasetDiagImage('image');
    const first = app._datasetDiagPreviewFetchTimer();
    app.clearDatasetDiagPreview();
    app.previewDatasetDiagImage('image');
    const second = app._datasetDiagPreviewFetchTimer();
    const key = app._datasetDiagPreviewFetchKey;
    requests[0].resolve(response({ trajectory: [] }));
    await first;
    assert.equal(app._datasetDiagPreviewFetchKey, key);
    assert.ok(!app._datasetDiagDetailCache?.has(key));
    const trajectory = [{ epoch: 3 }, { epoch: 4 }];
    requests[1].resolve(response({ trajectory }));
    await second;
    assert.deepEqual(app._datasetDiagDetailCache.get(key).trajectory, trajectory);
  });
});

test('modal detail, NaN row, first_non_finite truncation, epoch/timestep charts, linked hover, viewport zoom, and Tag Editor handoff', async () => {
  let navigated = null;
  const makeDetail = (imageObj, extraSamples = []) => ({
    run_id: 'r1',
    timestep_scale: 'unit',
    thresholds: { high_residual: 0.20 },
    subset_meta: { num_repeats: 2, aug_flags: ['flip_aug'] },
    image: imageObj,
    epoch_series: [
      { epoch: 1, count: 2, mean_residual: 0.4, mean_loss: 0.3, non_finite_count: 0 },
      { epoch: 2, count: 2, mean_residual: 0.44, mean_loss: 0.34, non_finite_count: extraSamples.some(s => s.non_finite) ? 1 : 0 },
      { epoch: 3, count: 1, mean_residual: 0.25, mean_loss: 0.32, non_finite_count: 0 },
    ],
    timestep_profile: {
      num_bins: 18,
      bins: Array.from({ length: 18 }, (_, bin) => ({
        bin, t_from: bin * (1000 / 18), t_to: (bin + 1) * (1000 / 18),
        count: 4, images: 3, comparable: true, mean_loss: 0.25, p25: 0.18, p75: 0.32,
      })),
    },
    samples: [{ step: 1, epoch: 1, timestep: 0.5, loss: 0.3, residual: 0.4, width: 768, height: 1024 }, ...extraSamples],
    samples_total: 1 + extraSamples.length,
    caption: { exists: true, filename: 'bad.txt', text: '1girl, solo', error: '', editor_safe: true },
    file_info: { exists: true, abs_path: 'D:/ds/char/bad.png', dir_path: 'D:/ds/char', size: 1234, width: 768, height: 1024 },
  });

  await withMockEnv({
    fetch: async url => {
      const s = String(url);
      if (s.includes('image_id=aaaaaaaaaaaaaaaa')) return response(makeDetail(SAMPLE_DATA.by_image[0], [{ step: 3, epoch: 2, timestep: 0.5, loss: 0.301, residual: 0.4 }]));
      if (s.includes('image_id=cccccccccccccccc')) return response(makeDetail(SAMPLE_DATA.by_image[2], [{ step: 2, epoch: 2, timestep: 0.85, loss: null, residual: null, non_finite: true }]));
      throw new Error('Unexpected fetch: ' + url);
    },
  }, async () => {
    const a = makeApp({ datasetDiagData: SAMPLE_DATA, navigate(route) { navigated = route; } });
    a.openDatasetDiagModal('aaaaaaaaaaaaaaaa');
    await new Promise(resolve => setTimeout(resolve, 15));
    assert.equal(a.datasetDiagModalOpen, true);

    // Cards/rows omit removed data-dialog-opens while keeping data-dd-image-id and aria-haspopup="dialog"
    const cardHtml = a._ddImageCardHtml(k => a.tMonitor(k), SAMPLE_DATA.by_image[0]);
    assert.ok(cardHtml.includes('data-dd-image-id="aaaaaaaaaaaaaaaa"') && cardHtml.includes('aria-haspopup="dialog"'));
    assert.ok(!cardHtml.includes('data-dialog-opens'));
    const rowHtml = a._ddImageTableRowHtml(k => a.tMonitor(k), SAMPLE_DATA.by_image[0], 0.5);
    assert.ok(rowHtml.includes('data-dd-image-id="aaaaaaaaaaaaaaaa"') && rowHtml.includes('aria-haspopup="dialog"'));
    assert.ok(!rowHtml.includes('data-dialog-opens'));

    const cropDiff = a._ddComputeBucketDiff(1024, 768, '512x512', k => a.tMonitor(k));
    assert.equal(cropDiff.cropPct, 25);
    assert.equal(cropDiff.warn, true);

    // Right panel + Tag Editor handoff + footer actions
    const rightHtml = a._renderDatasetDiagModalRightHtml(k => a.tMonitor(k), a.datasetDiagModalDetail);
    assert.ok(rightHtml.indexOf('m-dd-caption-sec') < rightHtml.indexOf(a.tMonitor('ddEpochTrendTitle')));
    a.openDatasetDiagInTagEditor();
    assert.equal(navigated, 'tagEditor');
    assert.equal(a.tagEditorSearchQuery, '^bad\\.png$');

    // Truncated logs still show first_non_finite coordinates
    const nanDetail = makeDetail(SAMPLE_DATA.by_image[2], [{ step: 505, epoch: 5, timestep: 0.85, loss: null, residual: null, non_finite: true }]);
    nanDetail.image = { ...nanDetail.image, non_finite_count: 2 };
    nanDetail.first_non_finite = { step: 1, epoch: 1, timestep: 0.25, non_finite: true };
    nanDetail.samples_truncated = true;
    const truncNanHtml = a._renderDatasetDiagModalRightHtml(k => a.tMonitor(k), nanDetail);
    assert.ok(truncNanHtml.includes('t = 250'));

    // Linked hover between modal epoch & timestep charts + zone header hover
    const epStage = makeEl('div'); epStage.clientHeight = 180;
    const epSvg = makeEl('svg'); const epTip = makeEl('div'); epTip.hidden = true;
    const tsStage = makeEl('div'); tsStage.clientHeight = 220;
    const tsSvg = makeEl('svg'); const tsTip = makeEl('div'); tsTip.hidden = true;
    const zoneHigh = makeEl('div'); zoneHigh.dataset.ddZoneKey = 'high';
    const zoneMid = makeEl('div'); zoneMid.dataset.ddZoneKey = 'mid';
    const zoneLow = makeEl('div'); zoneLow.dataset.ddZoneKey = 'low';
    const rightEl = {
      querySelector: sel => ({
        '[data-dd-epoch-stage]': epStage, '[data-dd-epoch-svg]': epSvg, '[data-dd-ep-tooltip]': epTip,
        '[data-dd-ts-stage]': tsStage, '[data-dd-ts-svg]': tsSvg, '[data-dd-ts-tooltip]': tsTip,
      })[sel] || null,
      querySelectorAll: sel => (sel === '.m-dd-modal-zone[data-dd-zone-key]' ? [zoneHigh, zoneMid, zoneLow] : []),
    };
    const linkedDetail = makeDetail(SAMPLE_DATA.by_image[0], [
      { step: 20, epoch: 2, timestep: 0.5, loss: 0.301, residual: 0.2 },
      { step: 30, epoch: 1, timestep: 0.65, loss: 0.50, residual: 0.45 },
      { step: 40, epoch: 2, timestep: 0.654, loss: 0.501, residual: 0.46 },
      { step: 50, epoch: 3, timestep: 0.80, loss: 0.42, residual: 0.30 },
    ]);
    withMockEnv({ requestAnimationFrame: undefined, cancelAnimationFrame: undefined }, () => {
      a._bindDatasetDiagModalCharts(rightEl, linkedDetail, k => a.tMonitor(k), { immediate: true });
      const c500 = tsStage._ddState.clusters.find(c => c.items.length === 2 && Math.round(c.t1000) === 500);
      tsStage.emit('pointermove', { clientX: c500.cx, clientY: c500.cy });
      const epDots = epSvg.querySelectorAll('[data-dd-ep-dot]');
      assert.equal(epDots.find(n => n.getAttribute('data-dd-ep-dot') === '1').classList.contains('is-ts-linked'), true);
      assert.equal(epDots.find(n => n.getAttribute('data-dd-ep-dot') === '2').classList.contains('is-ts-linked'), true);
      assert.equal(zoneMid.classList.contains('is-zone-hover'), true);
      assert.ok(tsTip.innerHTML.includes('t = 500'));

      const c650 = tsStage._ddState.clusters.find(c => c.items.length === 2 && c.t1000 > 640 && c.t1000 < 660);
      tsStage.emit('pointermove', { clientX: c650.cx, clientY: c650.cy });
      assert.ok(tsTip.innerHTML.includes('650–654'));

      zoneHigh.emit('pointerenter');
      const tsZoneNodes = tsSvg.querySelectorAll('[data-dd-zone]');
      assert.ok(tsZoneNodes.filter(n => n.getAttribute('data-dd-zone') === 'high').every(n => n.classList.contains('is-zone-hot')));
      zoneHigh.emit('pointerleave');

      const ep2 = epStage._ddState.allCoords.find(c => c.epoch === 2);
      epStage.emit('pointermove', { clientX: ep2.x, clientY: ep2.y });
      assert.equal(tsSvg.classList.contains('is-ep-linking'), true);
      epStage.emit('pointerleave');
      assert.equal(tsSvg.classList.contains('is-ep-linking'), false);
    });

    // Modal continuous wheel zoom & reset animation via AnimaImageViewport
    const vpRafQueue = [];
    let vpNow = 0;
    const vpContext = loadFrontend(['shared/image-viewport', 'shared/utils', 'monitor/core', 'monitor/render'], {
      window: {},
      performance: { now: () => vpNow },
      requestAnimationFrame: cb => { vpRafQueue.push(cb); return vpRafQueue.length; },
      cancelAnimationFrame: () => {},
      document: { hidden: false, getElementById: () => null, querySelector: () => null, querySelectorAll: () => [] },
    });
    vpContext.window.matchMedia = () => ({ matches: false });
    const modalApp = Object.assign(composeMixins(vpContext.window.utilsMixin, vpContext.window.monitorCoreMixin, vpContext.window.monitorRenderMixin), {
      t(key) { return key.split('.').reduce((v, part) => v?.[part], zhDict) ?? key; },
      _syncDatasetDiagImageStyle() {},
    });
    modalApp.datasetDiagViewport.zoom({ deltaY: -12, deltaX: 0, deltaMode: 0, preventDefault() {}, stopPropagation() {} });
    assert.ok(modalApp.datasetDiagViewport.scale > 1.01 && modalApp.datasetDiagViewport.scale < 1.03);
    modalApp.datasetDiagViewport.reset(false);
    modalApp.datasetDiagViewport.zoom({ deltaY: -120, deltaX: 0, deltaMode: 0, preventDefault() {}, stopPropagation() {} });
    assert.ok(modalApp.datasetDiagViewport.scale > 1.17 && modalApp.datasetDiagViewport.scale < 1.20);
    modalApp.datasetDiagViewport.reset(true);
    assert.equal(modalApp.datasetDiagViewport.animating, true);
    vpRafQueue.shift()(0);
    vpRafQueue.shift()(100);
    assert.equal(modalApp.datasetDiagViewport.animating, false);
    assert.equal(modalApp.datasetDiagViewport.scale, 1);

    // Modal footer omits Copy Path and retains Open Original & Tag Editor
    const footEl = { innerHTML: '' };
    withMockEnv({
      document: { getElementById: id => (id === 'datasetDiagModal' ? {} : id === 'datasetDiagModalFoot' ? footEl : null) },
    }, () => {
      a.datasetDiagModalOpen = true;
      a.datasetDiagModalImageId = 'aaaaaaaaaaaaaaaa';
      a.datasetDiagModalDetail = {
        ...linkedDetail,
        image: { ...linkedDetail.image, preview_url: '/preview/bad.png' },
        caption: { exists: true, editor_safe: true, text: '1girl' },
        file_info: { exists: true, abs_path: 'D:/ds/char/bad.png', width: 768, height: 1024, size: 1024 },
      };
      window.monitorRenderMixin._patchDatasetDiagModal.call(a);
      assert.ok(!footEl.innerHTML.includes('ddCopyPath'));
      assert.ok(footEl.innerHTML.includes('href="/preview/bad.png"'));
      assert.ok(footEl.innerHTML.includes('openDatasetDiagInTagEditor()'));
    });
  });
});

// ── High-Value Regression & Boundary Tests ────────────────────────────────────

test('scatter picks live positions and prioritizes matches within 22px over dimmed dots within 14px', () => {
  const app = makeApp();
  const match = { image_id: 'match', cx: 95, cy: 50 };
  const dim = { image_id: 'dim', cx: 50, cy: 50 };
  const state = {
    coords: [dim, match], padL: 0, padT: 0, plotW: 100, plotH: 100,
    filterActive: true, matchedIds: new Set(['match']),
  };
  const live = new Map([['match', { cx: 72, cy: 50 }]]);
  assert.equal(app._ddHitTestScatterDot(state, 50, 50, live), match);
  assert.equal(app._ddHitTestScatterDot(state, 36, 50), dim);
  assert.equal(app._ddHitTestScatterDot(state, 35, 50), null);
  state.filterActive = false;
  assert.equal(app._ddHitTestScatterDot(state, 50, 50, live), dim);
});

test('1s live push updates dashboard in-place without full SVG rebuild or interrupting active scatter animations', () => {
  const analysisSlot = makeEl('div');
  const headingSlot = makeEl('div');
  const imagesSlot = makeEl('div');
  const shell = {
    querySelector: sel => ({
      '[data-dd-slot="heading"]': headingSlot,
      '[data-dd-slot="analysis"]': analysisSlot,
      '[data-dd-slot="images"]': imagesSlot,
    })[sel] || null,
  };
  const panel = makeEl('div');
  panel.dataset = { tab: 'dataset' };
  panel.querySelector = sel => (sel === '[data-dd-shell="1"]' ? shell : null);
  Object.defineProperty(panel, 'firstElementChild', { get: () => shell });
  const contentEl = {
    querySelectorAll: () => [panel],
    querySelector: sel => (sel === '.m-tab-panel[data-tab="dataset"]' ? panel : null),
  };

  let scatterRenderCalls = 0;
  let filterSyncCalls = 0;
  const app = makeApp({
    _builtTab: 'dataset',
    runDetailData: {},
    _datasetDiagSourceKey: 'run:output/demo',
    _datasetDiagLoaded: true,
    datasetDiagData: structuredClone(SAMPLE_DATA),
    _renderDatasetDiagHeading: () => '<div class="m-dd-topbar"></div>',
    _renderDatasetDiagAnalysisCard: () => {
      scatterRenderCalls += 1;
      return '<div data-dd-analysis><div data-dd-hero-wrap data-mode="quadrant"></div></div>';
    },
    _bindDatasetDiagCharts() {},
  });

  // Prime DOM with shell + initial analysis
  withMockEnv({
    document: {
      activeElement: null,
      getElementById: id => (id === 'monitorTabContent' ? contentEl : null),
      querySelector: sel => (sel === '.m-tab-panel[data-tab="dataset"]' ? panel : null),
    },
  }, () => {
    const analysisEl = { dataset: {} };
    const scatterWrap = makeEl('div');
    scatterWrap.dataset = { mode: 'quadrant' };
    analysisSlot.querySelector = sel => (sel === '[data-dd-analysis]' ? analysisEl : sel === '[data-dd-hero-wrap][data-mode="quadrant"]' ? scatterWrap : null);
    headingSlot.querySelector = () => null;

    // Override _syncDatasetDiagScatterFilter to count calls
    app._syncDatasetDiagScatterFilter = () => { filterSyncCalls += 1; };

    app._renderTab('dataset', {}, null, null, k => app.tMonitor(k), true);
    assert.equal(scatterRenderCalls, 1);
    assert.equal(filterSyncCalls, 1);

    // 1s live push bumps snapshot version -> patches in-place without rebuilding analysisCard DOM
    app.datasetDiagData = {
      ...structuredClone(SAMPLE_DATA),
      summary: { ...SAMPLE_DATA.summary, samples: 35 },
    };
    app._datasetDiagSnapshotVersion += 1;
    app._renderTab('dataset', {}, null, null, k => app.tMonitor(k), true);
    assert.equal(scatterRenderCalls, 1, 'Live snapshot push must patch in-place without rebuilding analysis HTML');

    // Active scatter zoom/choreo rAF suppresses filter sync so animation is never interrupted
    scatterWrap._ddZoomAnimRaf = 42;
    const prevSyncCalls = filterSyncCalls;
    app.datasetDiagPreset = 'attention';
    app._renderTab('dataset', {}, null, null, k => app.tMonitor(k), true);
    assert.equal(filterSyncCalls, prevSyncCalls, 'Active scatter rAF must suppress _syncDatasetDiagScatterFilter');
  });
});

test('0-sample datasets and all-NaN images render safely without NaN/Infinity coordinates or errors', () => {
  const zeroData = {
    available: true,
    profile: 'anima-lora',
    run_id: 'r0',
    timestep_scale: 'unit',
    thresholds: { min_count: 3, high_residual: 0.2, low_residual: -0.2, converging_slope: -0.02 },
    summary: { samples: 0, non_finite_total: 0, images_total: 0, images_qualified: 0, has_slope: true, counts: {} },
    by_image: [],
    by_timestep: [],
    by_resolution: [],
    by_subset: [],
    by_directory: [],
  };
  const zeroApp = makeApp({ datasetDiagData: zeroData });
  const q0 = makeWrapStage('quadrant');
  zeroApp._renderDatasetDiagHeroSvg(q0.wrap, q0.stage, q0.svg);
  assert.ok(q0.svg.innerHTML.includes(zeroApp.tMonitor('ddNoQuadrantPoints')));

  const noSlopeZeroApp = makeApp({ datasetDiagData: { ...zeroData, summary: { ...zeroData.summary, has_slope: false } } });
  const qNoSlope = makeWrapStage('quadrant');
  noSlopeZeroApp._renderDatasetDiagHeroSvg(qNoSlope.wrap, qNoSlope.stage, qNoSlope.svg);
  assert.ok(qNoSlope.svg.innerHTML.includes(noSlopeZeroApp.tMonitor('ddNoReferencePoints')));

  const ts0 = makeWrapStage('timestep');
  zeroApp._renderDatasetDiagHeroSvg(ts0.wrap, ts0.stage, ts0.svg);
  assert.ok(ts0.svg.innerHTML.includes(zeroApp.tMonitor('ddTimestepOverlayEmpty')));
  assert.equal(zeroApp._renderDatasetDiagGroupsCard(k => zeroApp.tMonitor(k), zeroData), '');
  assert.ok(zeroApp._renderDatasetDiagImagesBodyHtml(k => zeroApp.tMonitor(k), zeroData).includes(zeroApp.tMonitor('ddNoMatchingImages')));

  // All-NaN image + dataset renders safely with no NaN/Infinity coordinates
  const allNanData = {
    ...structuredClone(zeroData),
    summary: { samples: 0, non_finite_total: 4, images_total: 1, images_qualified: 0, has_slope: false, counts: { non_finite: 1 } },
    by_image: [{
      image_id: 'nan_only', image: 'D:/ds/nan_only.png', name: 'nan_only.png',
      resolution: '1024x1024', subset: '0-0', is_reg: false,
      count: 0, comparable_count: 0, non_finite_count: 4, epochs: 2,
      mean_loss: null, mean_residual: null, slope: null, status: 'non_finite',
    }],
  };
  const nanApp = makeApp({ datasetDiagData: allNanData });
  const nanOverview = nanApp._renderDatasetDiagTab(k => nanApp.tMonitor(k));
  assert.ok(!nanOverview.includes('NaN%') && !nanOverview.includes('Infinity'));
  const nanDetail = {
    run_id: 'r0',
    timestep_scale: 'unit',
    image: allNanData.by_image[0],
    epoch_series: [{ epoch: 1, count: 0, mean_residual: null, mean_loss: null, non_finite_count: 4 }],
    samples: [{ step: 1, epoch: 1, timestep: 0.5, loss: null, residual: null, non_finite: true }],
    caption: { exists: false },
    file_info: { exists: true },
  };
  const nanRight = nanApp._renderDatasetDiagModalRightHtml(k => nanApp.tMonitor(k), nanDetail);
  assert.ok(nanRight.includes('m-dd-nan-row'));
  const tsModalSvg = makeEl('svg');
  const tsModalStage = makeEl('div');
  nanApp._renderDatasetDiagModalTimestepSvg(tsModalStage, tsModalSvg, nanDetail, k => nanApp.tMonitor(k));
  assert.ok(!tsModalSvg.innerHTML.includes('cx="NaN"') && !tsModalSvg.innerHTML.includes('cy="NaN"'));
  assert.ok(tsModalSvg.innerHTML.includes('m-dd-nan-lane'));
});

test('malicious filenames, directory paths, and captions are escaped across cards, table, groups, and modal', () => {
  const xssName = 'bad"><script>alert(1)</script>\'.png';
  const xssDir = 'D:/ds/<img src=x onerror="alert(2)">\'dir';
  const xssCap = '<script>steal()</script> & "quoted"';
  const xssImg = {
    image_id: 'id\'"><script>',
    image: `${xssDir}/${xssName}`,
    name: xssName,
    directory: xssDir,
    dir_label: '<svg onload=alert(3)>',
    resolution: '1024x1024',
    subset: '0-0\'"><b/>',
    subset_label: '<b onclick="xss()">sub</b>',
    is_reg: false,
    count: 5,
    comparable_count: 5,
    non_finite_count: 0,
    epochs: 2,
    mean_loss: 0.3,
    mean_residual: 0.25,
    slope: -0.01,
    status: 'attention',
    thumb_url: '/api/image-preview?path=x" onclick="alert(4)',
  };
  const xssData = {
    ...structuredClone(SAMPLE_DATA),
    summary: { ...SAMPLE_DATA.summary, images_total: 1, has_reg_images: false },
    by_directory: [
      { key: xssDir, label: '<img onerror=1>', full_path: xssDir, count: 5, comparable_count: 5, images: 1, mean_residual: 0.25 },
      { key: 'D:/safe', label: 'safe', full_path: 'D:/safe', count: 5, comparable_count: 5, images: 1, mean_residual: 0.0 },
    ],
    by_subset: [
      { key: xssImg.subset, label: xssImg.subset_label, is_reg: false, count: 5, comparable_count: 5, images: 1, mean_residual: 0.25 },
      { key: '0-1', label: 'safe', is_reg: false, count: 5, comparable_count: 5, images: 1, mean_residual: 0.0 },
    ],
    by_image: [xssImg],
  };

  const app = makeApp({ datasetDiagData: xssData });
  const outputs = [
    app._ddImageCardHtml(k => app.tMonitor(k), xssImg),
    app._ddImageTableRowHtml(k => app.tMonitor(k), xssImg, 0.5),
    app._renderDatasetDiagGroupsCard(k => app.tMonitor(k), xssData),
    app._renderDatasetDiagModalRightHtml(k => app.tMonitor(k), {
      run_id: 'r1',
      timestep_scale: 'unit',
      image: xssImg,
      epoch_series: [],
      samples: [{ step: 1, epoch: 1, timestep: 0.5, loss: 0.3, residual: 0.25 }],
      caption: { exists: true, filename: xssName + '.txt', text: xssCap, path: xssDir + '/a.txt', editor_safe: false },
      file_info: { exists: true, abs_path: xssImg.image, dir_path: xssDir },
    }),
    app._renderDatasetDiagSamplesBodyHtml(k => app.tMonitor(k), {
      timestep_scale: 'unit',
      samples: [{ step: 1, epoch: 1, timestep: 0.5, loss: 0.3, residual: 0.25 }],
    }, 'all'),
  ];

  for (const html of outputs) {
    assert.ok(!html.includes('<script>'), 'Unescaped <script> tag found');
    assert.ok(!html.includes('<img src=x'), 'Unescaped <img src=x found');
    assert.ok(!html.includes('<svg onload='), 'Unescaped <svg onload= found');
    assert.ok(!html.includes('" onclick="alert(4)'), 'Attribute breakout via double quote found');
  }
  assert.ok(outputs[0].includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
  assert.ok(outputs[3].includes('&lt;script&gt;steal()&lt;/script&gt; &amp; &quot;quoted&quot;'));
});

test('pan defers new snapshot until pointerup and reconciles residuals cleanly without stale cache', () => {
  let fakeNow = 3000;
  let rafId = 1;
  const rafQueue = new Map();
  const flushRaf = () => {
    const entries = Array.from(rafQueue.entries());
    rafQueue.clear();
    for (const [, cb] of entries) cb();
  };

  const mkPanDom = () => {
    const bandsGroup = makeEl('g', { 'data-dd-compressed-bands': '' });
    const gridGroup = makeEl('g', { 'data-dd-grid-lines': '' });
    const zoneRects = { attention: makeEl('rect', { 'data-dd-zone-preset': 'attention' }), learning: makeEl('rect', { 'data-dd-zone-preset': 'learning' }) };
    const zonesGroup = makeEl('g', { 'data-dd-zones': '' });
    zonesGroup.appendChild(zoneRects.attention);
    zonesGroup.appendChild(zoneRects.learning);
    const axisXGroup = makeEl('g', { 'data-dd-axis-x-group': '' });
    const axisYGroup = makeEl('g', { 'data-dd-axis-y-group': '' });
    const axisXTicks = makeEl('g', { 'data-dd-axis-x-ticks': '' });
    const axisYTicks = makeEl('g', { 'data-dd-axis-y-ticks': '' });
    const axesGroup = makeEl('g', { class: 'm-chart-axes' });
    const axisOrigin = makeEl('g', { 'data-dd-axis-origin': '' });
    axisOrigin.appendChild(makeEl('text'));
    const labelsGroup = makeEl('g', { class: 'm-dd-quad-labels' });
    const dotsGroup = makeEl('g', { class: 'm-dd-dots' });
    const pulsesGroup = makeEl('g', { class: 'm-dd-pulses' });
    const trailsGroup = makeEl('g', { class: 'm-dd-trails' });
    const historyGroup = makeEl('g', { 'data-dd-history': '' });
    const crosshair = makeEl('g', { 'data-dd-crosshair': '' });
    const focusRing = makeEl('circle', { 'data-dd-dot-focus': '' });
    const tether = makeEl('line', { 'data-dd-pin-tether': '' });
    const svg = makeEl('svg', {
      'data-dd-svg-kind': 'quadrant',
      'data-dd-svg-width': '700',
      'data-dd-svg-height': '436',
    });
    svg.getBoundingClientRect = () => ({ left: 0, top: 0, right: 700, bottom: 436, width: 700, height: 436 });
    const selMap = {
      '.m-dd-dots': dotsGroup,
      '.m-dd-pulses': pulsesGroup,
      '.m-dd-trails': trailsGroup,
      '[data-dd-history]': historyGroup,
      '[data-dd-compressed-bands]': bandsGroup,
      '[data-dd-grid-lines]': gridGroup,
      '[data-dd-zones]': zonesGroup,
      '[data-dd-axis-x-group]': axisXGroup,
      '[data-dd-axis-y-group]': axisYGroup,
      '[data-dd-axis-x-ticks]': axisXTicks,
      '[data-dd-axis-y-ticks]': axisYTicks,
      '.m-chart-axes': axesGroup,
      '[data-dd-axis-origin]': axisOrigin,
      '.m-dd-quad-labels': labelsGroup,
      '[data-dd-crosshair]': crosshair,
      '[data-dd-dot-focus]': focusRing,
      '[data-dd-pin-tether]': tether,
    };
    svg.querySelector = sel => selMap[sel] || null;

    const stage = makeEl('div');
    stage.clientWidth = 700;
    stage.clientHeight = 440;
    stage.getBoundingClientRect = () => ({ left: 0, top: 0, right: 700, bottom: 440, width: 700, height: 440 });
    const resetBtn = { hidden: true, closest: () => null };
    const wrap = makeEl('div');
    wrap.dataset = { mode: 'quadrant' };
    wrap.querySelector = sel => ({
      '[data-dd-hero-stage]': stage,
      '[data-dd-hero-svg]': svg,
      '[data-dd-zoom-reset]': resetBtn,
    })[sel] || null;
    const panel = makeEl('div');
    panel.querySelectorAll = sel => (sel === '[data-dd-hero-wrap]' ? [wrap] : []);
    panel.querySelector = sel => (sel === '[data-dd-hero-wrap][data-mode="quadrant"]' ? wrap : null);
    return { panel, wrap, stage, svg, dotsGroup };
  };

  const makeSnapshot = (rev, residualShift) => ({
    ...structuredClone(SAMPLE_DATA),
    revision: rev,
    summary: { ...SAMPLE_DATA.summary, images_total: 40, images_qualified: 40 },
    by_image: Array.from({ length: 40 }, (_, i) => ({
      image_id: `img_${String(i).padStart(4, '0')}`,
      image: `D:/ds/char/img_${i}.png`,
      name: `img_${i}.png`,
      directory: 'D:/ds/char',
      dir_label: 'ds/char',
      resolution: '768x1024',
      subset: '0-0',
      subset_label: '10_char',
      is_reg: false,
      count: 8,
      comparable_count: 8,
      non_finite_count: 0,
      epochs: 4,
      mean_loss: 0.25,
      mean_residual: -0.35 + i * 0.02 + residualShift,
      slope: -0.05 + (i % 7) * 0.015,
      status: i % 3 === 0 ? 'attention' : (i % 3 === 1 ? 'learning' : 'normal'),
      thumb_url: '',
      preview_url: '',
    })),
  });

  const data1 = makeSnapshot('rev1', 0);
  const data2 = makeSnapshot('rev2', 0.12);
  const dom = mkPanDom();

  withMockEnv({
    document: {
      createElementNS: (_ns, tag) => makeEl(tag),
      querySelector: sel => (sel === '.m-tab-panel[data-tab="dataset"]' ? dom.panel : null),
      addEventListener() {},
      removeEventListener() {},
    },
    performance: { now: () => fakeNow },
    requestAnimationFrame: cb => { const id = rafId++; rafQueue.set(id, cb); return id; },
    cancelAnimationFrame: id => rafQueue.delete(id),
    setTimeout: undefined,
    clearTimeout: undefined,
  }, () => {
    const app = makeApp({ datasetDiagData: data1, _monitorMotionAllowed: () => true });
    app._bindDatasetDiagCharts(dom.panel);
    for (const pt of dom.wrap._ddChartState.coords) {
      dom.dotsGroup.appendChild(makeEl('circle', {
        class: pt.cls || 'm-dd-dot',
        'data-dd-image-id': pt.image_id,
        cx: pt.cx.toFixed(1),
        cy: pt.cy.toFixed(1),
        r: pt.r.toFixed(1),
      }));
    }
    dom.wrap._ddDotBindings = null;
    assert.equal(dom.wrap._ddRenderedData, data1);

    // Zoom in so panning is active, then start dragging
    app.setDatasetDiagScatterZoom({ xMin: -0.4, xMax: 0.5, yMin: -0.06, yMax: 0.06 }, { animate: false });
    dom.stage.emit('pointerdown', { button: 0, isPrimary: true, pointerId: 7, clientX: 350, clientY: 220, target: dom.svg });
    dom.stage.emit('pointermove', { pointerId: 7, buttons: 1, clientX: 310, clientY: 220 });
    flushRaf();
    assert.equal(dom.wrap._ddPan?.active, true);
    assert.equal(dom.stage.classList.contains('is-panning'), true);

    // New snapshot arrives mid-pan (via render path + pan move) -> deferred without jumping dots
    app.datasetDiagData = data2;
    app._renderDatasetDiagHeroSvg(dom.wrap, dom.stage, dom.svg, { animate: true });
    assert.equal(dom.wrap._ddPendingDataRefresh, true);
    assert.equal(dom.wrap._ddRenderedData, data1);
    assert.equal(dom.wrap._ddDotBindings.data, data1);

    dom.stage.emit('pointermove', { pointerId: 7, buttons: 1, clientX: 280, clientY: 220 });
    flushRaf();
    assert.equal(dom.wrap._ddPendingDataRefresh, true);
    assert.equal(dom.wrap._ddRenderedData, data1);

    // Release pan -> pending refresh is consumed immediately with 0 residual/coord mismatches
    dom.stage.emit('pointerup', { pointerId: 7, clientX: 280, clientY: 220 });
    assert.equal(dom.wrap._ddPan, null);
    assert.equal(dom.stage.classList.contains('is-panning'), false);
    assert.equal(dom.wrap._ddPendingDataRefresh, false);
    assert.equal(dom.wrap._ddRenderedData, data2);
    assert.equal(dom.wrap._ddDotBindings.data, data2);

    const byNewId = new Map(data2.by_image.map(p => [p.image_id, p]));
    const st = dom.wrap._ddChartState;
    let mismatches = 0;
    for (const pt of st.coords) {
      const expected = byNewId.get(pt.image_id);
      const dotEl = dom.wrap._ddDotBindings.dotMap.get(pt.image_id);
      if (!expected || !dotEl) { mismatches++; continue; }
      if (Math.abs(pt.mean_residual - expected.mean_residual) > 1e-9) mismatches++;
      if (Math.abs(Number(dotEl.getAttribute('cx')) - st.toX(expected.mean_residual)) > 0.2) mismatches++;
    }
    assert.equal(mismatches, 0, 'All dots must reflect the latest snapshot after pointerup');

    // Non-pan _rerenderDatasetDiagScatter with new data bypasses camera fast path and refreshes autoBounds & bindings
    const data3 = makeSnapshot('rev3', 0.45);
    app.datasetDiagData = data3;
    app._rerenderDatasetDiagScatter({ animate: false });
    assert.equal(dom.wrap._ddRenderedData, data3);
    assert.equal(dom.wrap._ddDotBindings.data, data3);
    assert.ok(dom.wrap._ddAutoBounds.xMax > 0.8);
  });
});

test('scatter hover trajectory and filter sync use O(1)/O(k) bindings, parent .is-filtered, and DocumentFragment reorder without querySelectorAll scans', () => {
  const css = readRepo('frontend/css/dataset-diagnostics.css');
  assert.match(css, /\.m-dd-dots\.is-filtered\s+\.m-dd-dot:not\(\.is-matched\)/);
  assert.match(css, /\[data-theme="light"\]\s+\.m-dd-dots\.is-filtered\s+\.m-dd-dot:not\(\.is-matched\)/);
  assert.match(css, /\.m-dd-dots\.is-filtered\s+\.m-dd-dot-nan-ring:not\(\.is-matched\)/);
  assert.match(css, /\.m-dd-hero-svg\.has-traj-focus\s+\.m-dd-dots\.is-filtered\s+\.m-dd-dot:not\(\.is-matched\):not\(\.is-traj-active\)/);

  const makeDomNode = (tag, attrs = {}) => {
    const el = makeEl(tag, attrs);
    const appendSingle = child => {
      if (child.parentNode && child.parentNode !== el) {
        child.parentNode.removeChild(child);
      } else if (child.parentNode === el) {
        const idx = el.children.indexOf(child);
        if (idx >= 0) el.children.splice(idx, 1);
      }
      child.parentNode = el;
      el.children.push(child);
      return child;
    };
    el.appendChild = child => {
      if (child && child._isFragment) {
        for (const fragChild of child.children.slice()) {
          appendSingle(fragChild);
        }
        child.children.length = 0;
        return child;
      }
      return appendSingle(child);
    };
    return el;
  };

  const dotsGroup = makeDomNode('g', { class: 'm-dd-dots' });
  const historyGroup = makeDomNode('g', { 'data-dd-history': '' });
  const crosshair = makeDomNode('g', { 'data-dd-crosshair': '' });
  const focusRing = makeDomNode('circle', { 'data-dd-dot-focus': '' });
  const zoneAttention = makeDomNode('rect', { 'data-dd-zone-preset': 'attention' });

  const dot0 = makeDomNode('circle', { class: 'm-dd-dot is-alert', 'data-dd-image-id': 'img_0' });
  const dot1 = makeDomNode('circle', { class: 'm-dd-dot is-learning', 'data-dd-image-id': 'img_1' });
  const dot2 = makeDomNode('circle', { class: 'm-dd-dot is-alert', 'data-dd-image-id': 'img_2' });
  const ring2 = makeDomNode('circle', { class: 'm-dd-dot-nan-ring', 'data-dd-image-id': 'img_2' });
  const dot3 = makeDomNode('circle', { class: 'm-dd-dot', 'data-dd-image-id': 'img_3' });
  [dot0, dot1, dot2, ring2, dot3].forEach(node => dotsGroup.appendChild(node));

  const qsaSelectors = [];
  const svg = makeDomNode('svg', { 'data-dd-svg-kind': 'quadrant' });
  svg.querySelector = sel => ({
    '.m-dd-dots': dotsGroup,
    '[data-dd-history]': historyGroup,
    '[data-dd-crosshair]': crosshair,
    '[data-dd-dot-focus]': focusRing,
  })[sel] || null;
  svg.querySelectorAll = sel => {
    qsaSelectors.push(sel);
    if (sel === '[data-dd-zone-preset]') return [zoneAttention];
    throw new Error('unexpected full-graph querySelectorAll: ' + sel);
  };

  const wrap = makeDomNode('div', { 'data-dd-hero-wrap': '', 'data-mode': 'quadrant' });
  wrap.matches = sel => sel === '[data-dd-hero-wrap]';
  wrap.querySelector = sel => (sel === '[data-dd-hero-svg]' ? svg : null);
  wrap._ddChartState = {
    kind: 'scatter',
    padL: 12,
    padT: 8,
    plotW: 600,
    plotH: 300,
    toX: v => 100 + v * 100,
    toY: v => 100 - v * 100,
    coords: [
      { image_id: 'img_0', mean_residual: 0.4, slope: 0.02, cx: 140, cy: 98, r: 4, fill: '#f00' },
      { image_id: 'img_1', mean_residual: 0.1, slope: -0.02, cx: 110, cy: 102, r: 4, fill: '#08f' },
      { image_id: 'img_2', mean_residual: 0.5, slope: Number.NaN, cx: 150, cy: 100, r: 4, fill: '#f00' },
      { image_id: 'img_3', mean_residual: -0.2, slope: -0.01, cx: 80, cy: 101, r: 4, fill: '#888' },
    ],
  };

  const data = {
    ...structuredClone(SAMPLE_DATA),
    by_image: [
      { image_id: 'img_0', status: 'attention', directory: 'D:/ds/char_a', mean_residual: 0.4, slope: 0.02, count: 4, comparable_count: 4, non_finite_count: 0 },
      { image_id: 'img_1', status: 'learning', directory: 'D:/ds/char_b', mean_residual: 0.1, slope: -0.02, count: 4, comparable_count: 4, non_finite_count: 0 },
      { image_id: 'img_2', status: 'non_finite', directory: 'D:/ds/char_a', mean_residual: 0.5, slope: null, count: 4, comparable_count: 3, non_finite_count: 1 },
      { image_id: 'img_3', status: 'normal', directory: 'D:/ds/char_b', mean_residual: -0.2, slope: -0.01, count: 4, comparable_count: 4, non_finite_count: 0 },
    ],
  };

  let fragmentCount = 0;
  let appendChildCalls = 0;
  const origAppend = dotsGroup.appendChild;
  dotsGroup.appendChild = child => {
    appendChildCalls++;
    return origAppend(child);
  };

  withMockEnv({
    document: {
      createDocumentFragment() {
        fragmentCount++;
        const frag = { _isFragment: true, children: [] };
        frag.appendChild = child => { frag.children.push(child); return child; };
        return frag;
      },
      querySelector: () => null,
    },
  }, () => {
    const app = makeApp({ datasetDiagData: data });

    // 1. Hover trajectory switches O(1) without scanning all dots.
    wrap._ddHoverDot = { image_id: 'img_2' };
    app._syncDatasetDiagScatterTrajectory(wrap);
    assert.equal(svg.classList.contains('has-traj-focus'), true);
    assert.equal(dot2.classList.contains('is-traj-active'), true);
    assert.equal(ring2.classList.contains('is-traj-active'), true);
    assert.equal(dot0.classList.contains('is-traj-active'), false);

    wrap._ddHoverDot = { image_id: 'img_0' };
    app._syncDatasetDiagScatterTrajectory(wrap);
    assert.equal(dot2.classList.contains('is-traj-active'), false);
    assert.equal(ring2.classList.contains('is-traj-active'), false);
    assert.equal(dot0.classList.contains('is-traj-active'), true);

    wrap._ddHoverDot = null;
    app._syncDatasetDiagScatterTrajectory(wrap);
    assert.equal(svg.classList.contains('has-traj-focus'), false);
    assert.equal(dot0.classList.contains('is-traj-active'), false);

    // 2. Sidebar filter sets parent .is-filtered, updates only matched dots/rings, and reorders via one DocumentFragment append.
    app.datasetDiagGroupFilter = { dim: 'directory', key: 'D:/ds/char_a', label: 'char_a' };
    app._syncDatasetDiagScatterFilter(wrap);
    assert.equal(dotsGroup.classList.contains('is-filtered'), true);
    assert.equal(dot0.classList.contains('is-matched'), true);
    assert.equal(dot2.classList.contains('is-matched'), true);
    assert.equal(ring2.classList.contains('is-matched'), true);
    assert.equal(dot1.classList.contains('is-matched'), false);
    assert.equal(dot1.classList.contains('is-dimmed'), false, 'non-matched dots rely on parent .is-filtered instead of per-dot .is-dimmed');
    assert.equal(dot3.classList.contains('is-dimmed'), false);
    assert.equal(fragmentCount, 1);
    assert.equal(appendChildCalls, 1, 'DocumentFragment reorder should perform a single appendChild on dotsGroup');
    assert.deepEqual(
      dotsGroup.children.map(el => (el.classList.contains('m-dd-dot-nan-ring') ? 'ring:' : 'dot:') + el.dataset.ddImageId),
      ['dot:img_1', 'dot:img_3', 'dot:img_0', 'dot:img_2', 'ring:img_2'],
    );

    // 3. Switching to another filter updates only the diff and moves matched node to the tail.
    app.datasetDiagGroupFilter = null;
    app.datasetDiagPreset = 'learning';
    app._syncDatasetDiagScatterFilter(wrap);
    assert.equal(dotsGroup.classList.contains('is-filtered'), true);
    assert.equal(dot0.classList.contains('is-matched'), false);
    assert.equal(dot2.classList.contains('is-matched'), false);
    assert.equal(ring2.classList.contains('is-matched'), false);
    assert.equal(dot1.classList.contains('is-matched'), true);
    assert.equal(dotsGroup.children.at(-1), dot1);

    // 4. Clearing filter removes parent .is-filtered and clears remaining .is-matched classes.
    app.datasetDiagPreset = 'all';
    app._syncDatasetDiagScatterFilter(wrap);
    assert.equal(dotsGroup.classList.contains('is-filtered'), false);
    assert.equal(dot1.classList.contains('is-matched'), false);

    // Verify no dot/ring/traj querySelectorAll scan ever occurred.
    assert.ok(qsaSelectors.every(sel => sel === '[data-dd-zone-preset]'), 'unexpected selectors: ' + qsaSelectors.join(', '));
  });

  // 5. Fallback reorder works when document.createDocumentFragment is unavailable (mock DOM compatibility).
  withMockEnv({
    document: { querySelector: () => null },
  }, () => {
    const app = makeApp({
      datasetDiagData: data,
      datasetDiagGroupFilter: { dim: 'directory', key: 'D:/ds/char_a', label: 'char_a' },
    });
    app._syncDatasetDiagScatterFilter(wrap);
    assert.equal(dotsGroup.classList.contains('is-filtered'), true);
    assert.deepEqual(
      dotsGroup.children.slice(-3).map(el => (el.classList.contains('m-dd-dot-nan-ring') ? 'ring:' : 'dot:') + el.dataset.ddImageId),
      ['dot:img_0', 'dot:img_2', 'ring:img_2'],
    );
  });
});

test('scatter choreo appearance sync prevents ghost NaN ring resurrection and stuck ring focus/match classes', () => {
  const makeEl = (id, cls) => {
    const classes = new Set(String(cls || '').split(/\s+/).filter(Boolean));
    const el = {
      dataset: { ddImageId: id },
      style: {},
      parentNode: null,
      classList: {
        add: (...names) => names.forEach(n => classes.add(n)),
        remove: (...names) => names.forEach(n => classes.delete(n)),
        contains: name => classes.has(name),
        toggle: (name, force) => (force === undefined ? (classes.has(name) ? (classes.delete(name), false) : (classes.add(name), true)) : (force ? (classes.add(name), true) : (classes.delete(name), false))),
      },
      setAttribute(k, v) {
        if (k === 'class') {
          classes.clear();
          String(v || '').split(/\s+/).filter(Boolean).forEach(n => classes.add(n));
        } else if (k === 'data-dd-image-id') {
          this.dataset.ddImageId = String(v);
        }
      },
      remove() {
        if (this.parentNode) {
          const idx = this.parentNode.children.indexOf(this);
          if (idx >= 0) this.parentNode.children.splice(idx, 1);
          this.parentNode = null;
        }
      },
    };
    return el;
  };

  const dotsGroup = {
    children: [],
    classList: makeEl('', 'm-dd-dots').classList,
    appendChild(child) {
      if (child && child._isFragment) {
        child.children.forEach(c => dotsGroup.appendChild(c));
        return child;
      }
      child.remove();
      child.parentNode = dotsGroup;
      dotsGroup.children.push(child);
      return child;
    },
  };
  const dotA = makeEl('img_a', 'm-dd-dot m-dd-dot--attention');
  const dotB = makeEl('img_b', 'm-dd-dot m-dd-dot--non-finite');
  const ringB = makeEl('img_b', 'm-dd-dot-nan-ring');
  const dotC = makeEl('img_c', 'm-dd-dot m-dd-dot--non-finite');
  const ringC = makeEl('img_c', 'm-dd-dot-nan-ring');
  [dotA, dotB, dotC, ringB, ringC].forEach(el => dotsGroup.appendChild(el));

  const historyGroup = { innerHTML: '', children: [] };
  const svg = {
    classList: makeEl('', '').classList,
    getAttribute: k => (k === 'data-dd-svg-kind' ? 'quadrant' : null),
    querySelector: sel => ({
      '.m-dd-dots': dotsGroup,
      '[data-dd-history]': historyGroup,
    })[sel] || null,
    querySelectorAll: sel => (sel === '.is-traj-active' ? dotsGroup.children.filter(el => el.classList.contains('is-traj-active')) : []),
  };
  const wrap = {
    matches: sel => sel === '[data-dd-hero-wrap]',
    _ddSvgRefs: { svg, dotsGroup },
    _ddDotBindings: {
      group: dotsGroup,
      dotMap: new Map([['img_a', dotA], ['img_b', dotB], ['img_c', dotC]]),
      ringMap: new Map([['img_b', ringB], ['img_c', ringC]]),
      entries: [
        { id: 'img_a', dotEl: dotA, ringEl: null },
        { id: 'img_b', dotEl: dotB, ringEl: ringB },
        { id: 'img_c', dotEl: dotC, ringEl: ringC },
      ],
    },
    _ddChartState: {
      svg,
      kind: 'scatter',
      toX: v => v * 100,
      toY: v => v * 100,
      coords: [
        { image_id: 'img_a', mean_residual: 0.4, slope: 0.02, cx: 100, cy: 100, r: 4, fill: '#f00' },
        { image_id: 'img_b', mean_residual: 0.5, slope: 0.01, cx: 110, cy: 100, r: 4, fill: '#f00' },
        { image_id: 'img_c', mean_residual: 0.6, slope: Number.NaN, cx: 120, cy: 100, r: 4, fill: '#f00' },
      ],
    },
    querySelector: sel => (sel === '[data-dd-hero-svg]' || sel === 'svg' ? svg : null),
    querySelectorAll: () => [],
  };

  const data = {
    ...structuredClone(SAMPLE_DATA),
    by_image: [
      { image_id: 'img_a', status: 'attention', directory: 'D:/ds/char_a', mean_residual: 0.4, slope: 0.02, count: 4, comparable_count: 4, non_finite_count: 0 },
      { image_id: 'img_b', status: 'attention', directory: 'D:/ds/char_a', mean_residual: 0.5, slope: 0.01, count: 4, comparable_count: 4, non_finite_count: 0 },
      { image_id: 'img_c', status: 'non_finite', directory: 'D:/ds/char_b', mean_residual: 0.6, slope: null, count: 4, comparable_count: 3, non_finite_count: 1 },
    ],
  };

  withMockEnv({
    document: {
      createDocumentFragment() {
        const frag = { _isFragment: true, children: [] };
        frag.appendChild = child => { frag.children.push(child); return child; };
        return frag;
      },
      createElementNS: (_ns, _tag) => makeEl('', ''),
      querySelector: () => null,
    },
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
  }, () => {
    const app = makeApp({ datasetDiagData: data });

    // Activate filter + trajectory on img_c (retained NaN ring) and filter on img_b (about to lose NaN ring).
    app.datasetDiagPreset = 'all';
    wrap._ddFilterMatchedIds = new Set(['img_b', 'img_c']);
    wrap._ddFilterGroup = dotsGroup;
    dotsGroup.classList.add('is-filtered');
    ringC.classList.add('is-matched');
    wrap._ddHoverDot = { image_id: 'img_c' };
    app._syncDatasetDiagScatterTrajectory(wrap);
    assert.equal(ringC.classList.contains('is-traj-active'), true);

    // Choreo commits: img_b transitions non_finite -> attention (ringB removed); img_c stays non_finite (ringC kept).
    const existingRings = new Map([['img_b', ringB], ['img_c', ringC]]);
    const liveCoords = new Map([
      ['img_b', { cx: 110, cy: 100 }],
      ['img_c', { cx: 120, cy: 100 }],
    ]);
    app._ddStartScatterDotChoreo(
      svg, wrap,
      [
        { d: { image_id: 'img_b', status: 'attention', cls: 'm-dd-dot m-dd-dot--attention', r: 4, fill: '#f00', cx: 110, cy: 100 }, dot: dotB, ring: ringB },
        { d: { image_id: 'img_c', status: 'non_finite', cls: 'm-dd-dot m-dd-dot--non-finite', r: 4, fill: '#f00', cx: 120, cy: 100 }, dot: dotC, ring: ringC },
      ],
      existingRings, dotsGroup, new Set(), liveCoords,
    );
    wrap._ddDotChoreoCommit();

    // 1. Retained ringC must have stale is-matched & is-traj-active cleared.
    assert.equal(ringC.classList.contains('is-matched'), false, 'retained NaN ring clears stale is-matched');
    assert.equal(ringC.classList.contains('is-traj-active'), false, 'retained NaN ring clears stale is-traj-active');

    // 2. Removed ringB must stay gone even after multi-match filter reorders matched dots via bindings.entries.
    assert.equal(dotsGroup.children.includes(ringB), false);
    app.datasetDiagGroupFilter = { dim: 'directory', key: 'D:/ds/char_a', label: 'char_a' };
    app._syncDatasetDiagScatterFilter(wrap);
    assert.equal(dotsGroup.children.includes(ringB), false, 'deleted NaN ring must not be resurrected into SVG DOM');

    // 3. Even if prevActive is null while has-traj-focus is set, switching hover clears stray .is-traj-active.
    ringC.classList.add('is-traj-active');
    wrap._ddTrajActiveEls = null;
    wrap._ddHoverDot = { image_id: 'img_a' };
    app._syncDatasetDiagScatterTrajectory(wrap);
    assert.equal(ringC.classList.contains('is-traj-active'), false, 'hadFocus fallback cleans stray is-traj-active');
    assert.equal(dotA.classList.contains('is-traj-active'), true);

    // 4. Interrupting choreo via _ddStopScatterDotChoreo (pan or wheel zoom) restores active filter & pinned trajectory
    //    via a single trajectory sync with skipPopReposition: true (no duplicate rebuild or premature pop reposition).
    wrap._ddHoverDot = null;
    wrap._ddPinnedDot = { image_id: 'img_a' };
    app.datasetDiagGroupFilter = { dim: 'directory', key: 'D:/ds/char_a', label: 'char_a' };
    app._syncDatasetDiagScatterFilter(wrap);
    assert.equal(dotA.classList.contains('is-matched'), true);
    assert.equal(dotA.classList.contains('is-traj-active'), true);
    const trajCalls = [];
    const origSyncTraj = app._syncDatasetDiagScatterTrajectory.bind(app);
    app._syncDatasetDiagScatterTrajectory = (w, o) => {
      trajCalls.push(o);
      return origSyncTraj(w, o);
    };
    app._ddStartScatterDotChoreo(
      svg, wrap,
      [{ d: { image_id: 'img_a', status: 'attention', cls: 'm-dd-dot m-dd-dot--attention', r: 4, fill: '#f00', cx: 105, cy: 102 }, dot: dotA, ring: null }],
      existingRings, dotsGroup, new Set(), new Map([['img_a', { cx: 105, cy: 102 }]]),
    );
    assert.equal(trajCalls.length, 1, 'startStage3 runs trajectory sync once through _syncDatasetDiagScatterFilter');
    assert.equal(trajCalls[0]?.skipPopReposition, true, 'startStage3 passes skipPopReposition: true to trajectory sync');
    trajCalls.length = 0;
    app._ddStopScatterDotChoreo(wrap, svg);
    assert.equal(dotA.classList.contains('is-matched'), true, 'choreo interrupt preserves matched highlight on moving dot');
    assert.equal(dotA.classList.contains('is-traj-active'), true, 'choreo interrupt preserves pinned trajectory focus');
    assert.equal(wrap._ddFilterMatchedIds.has('img_a'), true);
    assert.equal(trajCalls.length, 1, 'choreo interrupt runs trajectory sync once through _syncDatasetDiagScatterFilter without duplicate call');
    assert.equal(trajCalls[0]?.skipPopReposition, true, 'choreo interrupt passes skipPopReposition: true to trajectory sync');
  });
});
