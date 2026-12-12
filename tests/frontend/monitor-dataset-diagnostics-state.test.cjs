const { test } = require('node:test');
const assert = require('node:assert/strict');
const { loadGlobalFrontend, composeMixins, createMemoryStorage, response, deferred, readRepo } = require('./helpers.cjs');

global.localStorage = createMemoryStorage();
const zhDict = JSON.parse(readRepo('frontend/i18n/zh-CN.json'));

loadGlobalFrontend(['shared/utils', 'shared/loop-marquee', 'monitor/core', 'monitor/render']);

function makeApp(overrides = {}) {
  return Object.assign(composeMixins(window.utilsMixin, window.monitorCoreMixin, window.monitorRenderMixin), {
    currentRoute: 'monitor-dashboard',
    monitorTab: 'dataset',
    selectedRunDir: 'output/example',
    t(key) { return key.split('.').reduce((v, part) => v?.[part], zhDict) ?? key; },
    renderDashboard() {},
    _patchDatasetDiagModal() {},
    _syncDatasetDiagImageStyle() {},
  }, overrides);
}

function snapshot(revision, options = {}) {
  return {
    available: true, revision, run_id: 'old', available_runs: ['old', 'new'],
    summary: { images_total: 1, counts: {} },
    by_image: [{ image_id: 'image', name: 'item.png', count: 4, mean_residual: 0.25 }],
    ...options,
  };
}

const flush = () => new Promise(resolve => setImmediate(resolve));
const paramsFrom = url => new URL(url, 'http://localhost').searchParams;

test('initial selection follows the latest run and failed segment selection keeps committed data together', async () => {
  const requests = [];
  let next = response(snapshot('r1'));
  global.fetch = async url => {
    requests.push(paramsFrom(url));
    return next;
  };
  const app = makeApp();
  await app.loadDatasetDiagnostics();
  assert.equal(app.datasetDiagRunId, 'old');

  next = { ok: false, json: async () => ({ status: 'error' }) };
  await app.setDatasetDiagRunId('new');
  assert.equal(app.datasetDiagRunId, 'old');
  assert.equal(app.datasetDiagData.run_id, 'old');
  assert.equal(app.datasetDiagError, 'loadFailed');

  next = response(snapshot('r2', { run_id: 'new' }));
  await app.loadDatasetDiagnostics({ silent: true });
  assert.equal(requests.at(-1).get('run_id'), null);
  assert.equal(app.datasetDiagRunId, 'new');

  next = response({ available: false, reason: 'empty', run_id: 'old', available_runs: ['old', 'new'], revision: 'r3' });
  await app.setDatasetDiagRunId('old');
  assert.equal(app.datasetDiagRunId, 'old');
  assert.equal(app.datasetDiagData.reason, 'empty');
  assert.deepEqual(app._ddRunOptions().map(option => option.value), ['all', 'new', 'old']);

  next = response(snapshot('r4', { run_id: 'new' }));
  await app.setDatasetDiagRunId('new');
  assert.equal(app.datasetDiagData.run_id, 'new');
  assert.equal(app.datasetDiagData.available, true);
});

test('an in-flight task request cannot block a run-directory request or overwrite its result', async () => {
  const requests = [];
  const delays = [deferred(), deferred()];
  global.fetch = (url, { signal }) => {
    requests.push({ params: paramsFrom(url), signal });
    return delays[requests.length - 1].promise;
  };
  const panel = {
    classList: { add() {}, remove() {} },
    dataset: {},
    firstElementChild: null,
  };
  global.document = { getElementById: () => ({ querySelector: () => panel }) };
  const app = makeApp({
    selectedRunDir: null, liveTaskId: null, monitorData: { state: 'FINISHED' }, _builtTab: 'dataset',
    _renderDatasetDiagTab: () => '',
    renderDashboard() { this._renderTab('dataset', {}, null, null, k => this.tMonitor(k), false); },
  });
  app.renderDashboard();
  assert.equal(requests.length, 0);
  assert.equal(app._datasetDiagLoaded, true);

  app.liveTaskId = 'task';
  app.renderDashboard();
  assert.equal(requests[0].params.get('task_id'), 'task');
  app.monitorData.run_dir = 'output/example';
  app.renderDashboard();
  assert.equal(requests[0].signal.aborted, true);
  assert.equal(requests[1].params.get('run_dir'), 'output/example');
  delays[1].resolve(response({ available: false, reason: 'empty', revision: 'new' }));
  await flush();
  delays[0].resolve(response({ available: false, reason: 'waiting', revision: 'old' }));
  await flush();
  assert.equal(app.datasetDiagData.revision, 'new');
  assert.equal(app.datasetDiagLoading, false);
  assert.equal(requests.length, 2);
});

test('a late image response cannot overwrite a newly selected cached detail', async () => {
  const slow = deferred();
  const first = { image_id: 'first' };
  const second = { image_id: 'second' };
  global.fetch = (url, { signal }) => {
    if (paramsFrom(url).get('image_id') === 'first') {
      slow.signal = signal;
      return slow.promise;
    }
    return Promise.resolve(response({ revision: 'r1', image: second }));
  };
  const app = makeApp({ datasetDiagData: snapshot('r1', { by_image: [first, second] }) });
  app.openDatasetDiagModal('second');
  await flush();
  app.openDatasetDiagModal('first');
  app.openDatasetDiagModal('second');
  assert.equal(slow.signal.aborted, true);
  assert.equal(app.datasetDiagModalLoading, false);
  slow.resolve(response({ revision: 'r1', image: first }));
  await flush();
  assert.equal(app.datasetDiagModalDetail.image.image_id, 'second');
});

test('Tag Editor handoff requires explicit confirmation of the caption target', () => {
  const routes = [];
  const detail = {
    file_info: { exists: true, dir_path: 'D:/dataset', abs_path: 'D:/dataset/person.png' },
    image: { name: 'person.png' },
  };
  const app = makeApp({ datasetDiagModalOpen: true, navigate: route => routes.push(route) });
  for (const caption of [undefined, {}, { editor_safe: false }, { editor_safe: 'true' }]) {
    app.datasetDiagModalDetail = { ...detail, caption };
    app.openDatasetDiagInTagEditor();
    assert.equal(app.datasetDiagModalOpen, true);
    assert.equal(app.tagEditorOpenPath, undefined);
  }
  assert.deepEqual(routes, []);

  app.datasetDiagModalDetail = { ...detail, caption: { editor_safe: true } };
  app.openDatasetDiagInTagEditor();
  assert.deepEqual(routes, ['tagEditor']);
  assert.equal(app.tagEditorOpenPath, 'D:/dataset/person.png');
});

test('datasetDiagRegMode persists via localStorage, isolates overview from images scope, and falls back without overwriting on runs without reg images', () => {
  const { loadFrontend } = require('./helpers.cjs');
  const store = new Map();
  const localStorage = {
    getItem: key => (store.has(key) ? store.get(key) : null),
    setItem: (key, value) => { store.set(key, String(value)); },
  };
  const createIsolatedApp = (overrides = {}) => {
    const context = loadFrontend(['shared/utils', 'monitor/core', 'monitor/render'], {
      window: {},
      localStorage,
      requestAnimationFrame: () => 0,
      document: { hidden: false, getElementById: () => null, querySelector: () => null, querySelectorAll: () => [] },
      setTimeout,
      clearTimeout,
    });
    return Object.assign(composeMixins(context.window.utilsMixin, context.window.monitorCoreMixin, context.window.monitorRenderMixin), {
      currentRoute: 'monitor-dashboard',
      monitorTab: 'dataset',
      selectedRunDir: 'output/example',
      t(key) { return key.split('.').reduce((v, part) => v?.[part], zhDict) ?? key; },
      renderDashboard() {},
      _patchDatasetDiagModal() {},
      _syncDatasetDiagImageStyle() {},
    }, overrides);
  };

  const withReg = snapshot('r1', {
    summary: { images_total: 2, has_reg_images: true, counts: {} },
    by_image: [
      { image_id: 't1', name: 'train.png', status: 'attention', is_reg: false, mean_residual: 0.4, count: 6 },
      { image_id: 'reg1', name: 'reg.png', status: 'attention', is_reg: true, mean_residual: 0.3, count: 6 },
    ],
  });
  const withoutReg = snapshot('r2', {
    summary: { images_total: 1, has_reg_images: false, counts: {} },
    by_image: [
      { image_id: 't1', name: 'train.png', status: 'normal', is_reg: false, mean_residual: 0.05, count: 6 },
    ],
  });

  // Defaults to 'exclude' and does not flag overview as having an active filter
  const first = createIsolatedApp({ datasetDiagData: withReg });
  assert.equal(first.datasetDiagRegMode, 'exclude');
  assert.equal(first._datasetDiagHasActiveFilter(), false);
  assert.deepEqual(first._datasetDiagFilteredImages().map(img => img.image_id), ['t1']);
  assert.deepEqual(first._datasetDiagFilteredImages({ ignoreReg: true }).map(img => img.image_id), ['t1', 'reg1']);
  assert.deepEqual(Array.from(first._datasetDiagFilteredIdSet({ ignoreReg: true })), ['t1', 'reg1']);

  // Switching to 'only' persists to localStorage and still does not trigger active filter
  first.setDatasetDiagRegMode('only');
  assert.equal(store.get('anima_dataset_diag_reg_mode'), 'only');
  assert.equal(first._datasetDiagHasActiveFilter(), false);
  assert.deepEqual(first._datasetDiagFilteredImages().map(img => img.image_id), ['reg1']);
  assert.deepEqual(first._datasetDiagFilteredImages({ ignoreReg: true }).map(img => img.image_id), ['t1', 'reg1']);

  // Fresh reload restores 'only'; switching to a run without reg images falls back at read time without overwriting preference
  const reloaded = createIsolatedApp({ datasetDiagData: withoutReg });
  assert.equal(reloaded.datasetDiagRegMode, 'only');
  reloaded._applyDatasetDiagDefaults('run:output/no-reg', withoutReg);
  assert.equal(reloaded.datasetDiagRegMode, 'only');
  assert.equal(store.get('anima_dataset_diag_reg_mode'), 'only');
  assert.deepEqual(reloaded._datasetDiagFilteredImages().map(img => img.image_id), ['t1']);

  // Resetting for another run preserves persisted reg mode
  reloaded._resetDatasetDiagForRun('run:output/next');
  assert.equal(reloaded.datasetDiagRegMode, 'only');
});

test('P0-5: 90ms modal opening race with 6s poll cancels on missing/segment change, refreshes when valid, and resets loading in finally', async () => {
  const prevFetch = global.fetch;
  const imgA = { image_id: 'imgA', name: 'a.png', count: 4, comparable_count: 4, mean_residual: 0.25, is_reg: false };
  const imgB = { image_id: 'imgB', name: 'b.png', count: 4, comparable_count: 4, mean_residual: 0.15, is_reg: false };
  const detailOf = (id, rev, residual = 0.25) => ({
    revision: rev,
    samples_total: 4,
    image: { image_id: id, name: `${id}.png`, mean_residual: residual, slope: -0.01, non_finite_count: 0 },
    caption: { exists: true, text: '1girl' },
    file_info: { exists: true, size: 512, width: 512, height: 512 },
  });

  let detailGate = deferred();
  let mainGate = deferred();
  const detailCalls = [];
  global.fetch = url => {
    const s = String(url);
    if (s.includes('/image?')) {
      const id = paramsFrom(s).get('image_id');
      detailCalls.push(id);
      return detailGate.promise;
    }
    return mainGate.promise;
  };

  try {
    // 1. Slow detail (>90ms) commits dialog open via 90ms settle timer while loading, then finishes cleanly
    const app = makeApp({ datasetDiagData: snapshot('r1', { by_image: [imgA, imgB] }) });
    app.openDatasetDiagModal('imgA');
    assert.equal(app._datasetDiagModalOpening, true);
    assert.equal(app.datasetDiagModalOpen, false);
    assert.equal(app.datasetDiagModalLoading, true);
    await new Promise(resolve => setTimeout(resolve, 110));
    assert.equal(app._datasetDiagModalOpening, false);
    assert.equal(app.datasetDiagModalOpen, true);
    assert.equal(app.datasetDiagModalLoading, true);
    detailGate.resolve(response(detailOf('imgA', 'r1')));
    await flush();
    assert.equal(app.datasetDiagModalLoading, false);
    assert.equal(app.datasetDiagModalDetail.image.image_id, 'imgA');
    app.closeDatasetDiagModal();
    app.clearDatasetDiagModal();
    app._datasetDiagDetailCache.clear();

    // 2. 6s poll removes pending image during 90ms opening window -> aborts opening cleanly
    detailGate = deferred();
    mainGate = deferred();
    app.openDatasetDiagModal('imgA');
    assert.equal(app._datasetDiagModalOpening, true);
    const pollDrop = app.loadDatasetDiagnostics({ silent: true, force: true });
    mainGate.resolve(response(snapshot('r2', { by_image: [imgB] })));
    await pollDrop;
    assert.equal(app._datasetDiagModalOpening, false);
    assert.equal(app.datasetDiagModalOpen, false);
    detailGate.resolve(response(detailOf('imgA', 'r1')));
    await flush();
    assert.equal(app.datasetDiagModalOpen, false);
    app.clearDatasetDiagModal();
    assert.equal(app.datasetDiagModalLoading, false);

    // 2b. Failed/aborted detail fetch resets datasetDiagModalLoading and controller in finally
    detailGate = deferred();
    app.datasetDiagModalOpen = true;
    app.datasetDiagModalImageId = 'imgB';
    const failFetch = app.loadDatasetDiagImageDetail('imgB', true);
    assert.equal(app.datasetDiagModalLoading, true);
    assert.ok(app._datasetDiagModalController);
    detailGate.reject(new Error('network error'));
    await failFetch;
    assert.equal(app.datasetDiagModalLoading, false);
    assert.equal(app._datasetDiagModalController, null);
    assert.equal(app.datasetDiagModalError, 'loadFailed');
    app.closeDatasetDiagModal();
    app.clearDatasetDiagModal();

    // 3. 6s poll updates same-segment snapshot while image stays present during 90ms window -> re-fetches detail
    detailGate = deferred();
    mainGate = deferred();
    detailCalls.length = 0;
    app.datasetDiagData = snapshot('r1', { by_image: [imgA, imgB] });
    app.openDatasetDiagModal('imgA');
    assert.equal(detailCalls.length, 1);
    const pollKeep = app.loadDatasetDiagnostics({ silent: true, force: true });
    mainGate.resolve(response(snapshot('r2', { by_image: [{ ...imgA, count: 5 }, imgB] })));
    await pollKeep;
    assert.equal(detailCalls.length, 2);
    detailGate.resolve(response(detailOf('imgA', 'r2', 0.12)));
    await flush();
    assert.equal(app.datasetDiagModalOpen, true);
    assert.equal(app.datasetDiagModalLoading, false);
    assert.equal(app.datasetDiagModalDetail.image.mean_residual, 0.12);
    app.closeDatasetDiagModal();
  } finally {
    global.fetch = prevFetch;
  }
});

test('no-reg datasets align overview/detail revision, keep poll stability, cache grouped images, and avoid stack overflow', async () => {
  const prevFetch = global.fetch;
  const requests = [];
  const trainImg = { image_id: 't1', name: 'train.png', directory: 'D:/ds/big', dir_label: 'ds/big', count: 5, comparable_count: 5, mean_residual: 0.2, mean_loss: 0.25, is_reg: false, status: 'attention' };

  global.fetch = async url => {
    const s = String(url);
    const p = paramsFrom(s);
    requests.push({ url: s, params: p });
    if (s.includes('/image?')) {
      return response({
        revision: 'rev-noreg',
        reg_mode: 'all',
        samples_total: 5,
        image: trainImg,
        samples: [{ step: 1, epoch: 1, timestep: 0.5, loss: 0.25, residual: 0.0 }],
        trajectory: [],
      });
    }
    return response(snapshot('rev-noreg', {
      reg_mode: 'all',
      summary: { images_total: 1, has_reg_images: false, counts: {} },
      by_image: [trainImg],
    }));
  };

  try {
    const app = makeApp({ datasetDiagRegMode: 'exclude' });
    await app.loadDatasetDiagnostics();
    assert.equal(requests[0].params.get('reg_mode'), 'exclude');
    assert.equal(app.datasetDiagEffectiveRegMode, 'all');

    let syncedOverlay = 0;
    let syncedTrajectory = 0;
    app._syncDatasetDiagNoiseOverlay = () => { syncedOverlay += 1; };
    app._syncDatasetDiagScatterTrajectory = () => { syncedTrajectory += 1; };
    app.previewDatasetDiagImage('t1');
    await new Promise(resolve => setTimeout(resolve, 75));

    const cacheKey = app._datasetDiagDetailCacheKey(app._datasetDiagSource(), 't1');
    assert.equal(app._datasetDiagDetailCache.has(cacheKey), true);
    assert.equal(syncedOverlay, 2);
    assert.equal(syncedTrajectory, 2);

    // Next poll preserves user preference ('exclude') and forwards known_revision
    await app.loadDatasetDiagnostics({ silent: true });
    const pollReq = requests.filter(r => !r.url.includes('/image?')).at(-1);
    assert.equal(pollReq.params.get('reg_mode'), 'exclude');
    assert.equal(pollReq.params.get('known_revision'), 'rev-noreg');
  } finally {
    global.fetch = prevFetch;
  }

  // No-reg -> has-reg transition keeps stored 'only' preference and allows re-selecting 'only' if effective reg_mode was 'all'
  const regTransitionReqs = [];
  let hasRegNow = false;
  global.fetch = async url => {
    const p = paramsFrom(String(url));
    regTransitionReqs.push(p);
    const reqMode = p.get('reg_mode') || 'exclude';
    return response(snapshot(hasRegNow ? `rev-${reqMode}` : 'rev-empty', {
      reg_mode: hasRegNow ? reqMode : 'all',
      summary: { images_total: hasRegNow ? 1 : 2, has_reg_images: hasRegNow, counts: {} },
      by_image: [trainImg],
    }));
  };
  try {
    const regApp = makeApp({ datasetDiagRegMode: 'only' });
    await regApp.loadDatasetDiagnostics();
    assert.equal(regApp.datasetDiagEffectiveRegMode, 'all');
    hasRegNow = true;
    await regApp.refreshDatasetDiagnostics();
    assert.equal(regTransitionReqs.at(-1).get('reg_mode'), 'only');
    assert.equal(regApp.datasetDiagEffectiveRegMode, 'only');

    // Manual refresh while modal is open must not double-increment local_generation on the follow-up /image fetch
    const raceReqs = [];
    global.fetch = async url => {
      const s = String(url);
      raceReqs.push({ url: s, params: paramsFrom(s) });
      if (s.includes('/image?')) {
        return response({ revision: 'rev-refresh', reg_mode: 'all', samples_total: 1, image: trainImg, samples: [], trajectory: [] });
      }
      return response(snapshot('rev-refresh', {
        reg_mode: 'all',
        summary: { images_total: 1, has_reg_images: false, counts: {} },
        by_image: [trainImg],
      }));
    };
    const raceApp = makeApp({ datasetDiagRegMode: 'exclude' });
    await raceApp.loadDatasetDiagnostics();
    raceApp.datasetDiagModalOpen = true;
    raceApp.datasetDiagModalImageId = 't1';
    await raceApp.refreshDatasetDiagnostics();
    await flush();
    const followUpImgReq = raceReqs.filter(r => r.url.includes('/image?')).at(-1);
    assert.ok(followUpImgReq);
    assert.equal(followUpImgReq.params.get('refresh_local'), null);
  } finally {
    global.fetch = prevFetch;
  }

  // _datasetDiagGroupedImages hits cache when passed filtered array, and _datasetDiagModalNavList avoids spread overflow
  const hugeItems = Array.from({ length: 130000 }, (_, i) => ({
    image_id: `id${i}`, name: `img${i}.png`, directory: 'D:/ds/huge', dir_label: 'ds/huge',
    subset: '0-0', subset_label: '0-0', is_reg: false, count: 3, mean_residual: 0.1, mean_loss: 0.2, slope: 0.0,
  }));
  const hugeData = snapshot('rev-huge', {
    summary: { images_total: hugeItems.length, has_reg_images: false, counts: {} },
    by_image: [
      ...hugeItems,
      { image_id: 'other', name: 'other.png', directory: 'D:/ds/other', dir_label: 'ds/other', subset: '0-1', subset_label: '0-1', is_reg: false, count: 3, mean_residual: 0.1, mean_loss: 0.2, slope: 0.0 },
    ],
  });
  const navApp = makeApp({
    datasetDiagData: hugeData,
    datasetDiagSubTab: 'images',
    datasetDiagGroupByFolder: true,
    datasetDiagModalImageId: 'id0',
  });
  const filtered = navApp._datasetDiagFilteredImages();
  const g1 = navApp._datasetDiagGroupedImages(filtered);
  const g2 = navApp._datasetDiagGroupedImages(filtered);
  assert.strictEqual(g1, g2);
  const navList = navApp._datasetDiagModalNavList();
  assert.equal(navList.length, hugeData.by_image.length);
});

function createMiniDomElement(tag = 'div') {
  const classSet = new Set();
  const listeners = new Map();
  const styleObj = {
    setProperty(k, v) { this[k] = String(v); },
  };
  const el = {
    tagName: tag.toUpperCase(),
    attrs: {},
    dataset: {},
    children: [],
    parentNode: null,
    style: styleObj,
    hidden: false,
    inert: false,
    scrollTop: 0,
    scrollLeft: 0,
    _text: '',
    _html: '',
    classList: {
      add(...cs) { cs.forEach(c => String(c).split(/\s+/).filter(Boolean).forEach(x => classSet.add(x))); },
      remove(...cs) { cs.forEach(c => String(c).split(/\s+/).filter(Boolean).forEach(x => classSet.delete(x))); },
      toggle(c, force) {
        const on = force === undefined ? !classSet.has(c) : Boolean(force);
        if (on) classSet.add(c);
        else classSet.delete(c);
        return on;
      },
      contains: c => classSet.has(c),
    },
    setAttribute(k, v) {
      const str = String(v);
      this.attrs[k] = str;
      if (k === 'class') {
        classSet.clear();
        str.split(/\s+/).filter(Boolean).forEach(c => classSet.add(c));
      } else if (k === 'style') {
        for (const decl of str.split(';')) {
          const idx = decl.indexOf(':');
          if (idx > 0) styleObj[decl.slice(0, idx).trim()] = decl.slice(idx + 1).trim();
        }
      } else if (k.startsWith('data-')) {
        const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
        this.dataset[camel] = str;
      }
    },
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; },
    hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); },
    removeAttribute(k) { delete this.attrs[k]; },
    appendChild(child) {
      child.parentNode = this;
      this.children.push(child);
      return child;
    },
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx >= 0) this.children.splice(idx, 1);
      if (child) child.parentNode = null;
      return child;
    },
    get lastElementChild() { return this.children.at(-1) || null; },
    get nextElementSibling() {
      const siblings = this.parentNode?.children;
      return siblings?.[siblings.indexOf(this) + 1] || null;
    },
    insertBefore(child, anchor) {
      child.remove();
      child.parentNode = this;
      this.children.splice(anchor ? this.children.indexOf(anchor) : this.children.length, 0, child);
    },
    insertAdjacentHTML(position, markup) {
      assert.equal(position, 'beforeend');
      parseHtmlInto(this, markup);
    },
    remove() {
      if (this.parentNode) this.parentNode.removeChild(this);
    },
    replaceWith(other) {
      if (!this.parentNode || !other) return;
      const idx = this.parentNode.children.indexOf(this);
      if (idx >= 0) {
        other.parentNode = this.parentNode;
        this.parentNode.children.splice(idx, 1, other);
        this.parentNode = null;
      }
    },
    contains(target) {
      let cur = target;
      while (cur) {
        if (cur === this) return true;
        cur = cur.parentNode;
      }
      return false;
    },
    closest(sel) {
      let cur = this;
      while (cur) {
        if (matchesSimple(cur, sel)) return cur;
        cur = cur.parentNode;
      }
      return null;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(ev) {
      for (const fn of (listeners.get(ev.type) || [])) fn(ev);
    },
    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; },
    querySelectorAll(sel) {
      const branches = String(sel).split(',').map(s => s.trim()).filter(Boolean);
      const out = [];
      const seen = new Set();
      const visit = node => {
        for (const child of node.children) {
          for (const branch of branches) {
            const parts = branch.split(/\s+/).filter(Boolean);
            if (matchesDescendant(child, parts, this)) {
              if (!seen.has(child)) {
                seen.add(child);
                out.push(child);
              }
              break;
            }
          }
          visit(child);
        }
      };
      visit(this);
      return out;
    },
  };
  Object.defineProperty(el, 'className', {
    get() { return Array.from(classSet).join(' '); },
    set(val) { el.setAttribute('class', val); },
  });
  Object.defineProperty(el, 'textContent', {
    get() {
      if (!el.children.length) return el._text;
      return el._text + el.children.map(c => c.textContent).join('');
    },
    set(val) {
      el.children.length = 0;
      el._text = String(val);
    },
  });
  Object.defineProperty(el, 'innerHTML', {
    get() { return el._html; },
    set(val) {
      el._html = String(val);
      el.children.length = 0;
      el._text = '';
      parseHtmlInto(el, el._html);
    },
  });
  return el;
}

function matchesSimple(node, sel) {
  if (!node || !node.tagName) return false;
  let rest = sel.trim();
  const tagMatch = /^([a-zA-Z0-9_-]+)/.exec(rest);
  if (tagMatch) {
    if (node.tagName !== tagMatch[1].toUpperCase()) return false;
    rest = rest.slice(tagMatch[1].length);
  }
  while (rest.length) {
    if (rest.startsWith('#')) {
      const m = /^#([a-zA-Z0-9_-]+)/.exec(rest);
      if (!m || node.attrs.id !== m[1]) return false;
      rest = rest.slice(m[0].length);
    } else if (rest.startsWith('.')) {
      const m = /^\.([a-zA-Z0-9_-]+)/.exec(rest);
      if (!m || !node.classList.contains(m[1])) return false;
      rest = rest.slice(m[0].length);
    } else if (rest.startsWith('[')) {
      const m = /^\[([^=\]]+)(?:="([^"]*)")?\]/.exec(rest);
      if (!m) return false;
      const val = node.getAttribute(m[1]);
      if (m[2] !== undefined ? val !== m[2] : val === null) return false;
      rest = rest.slice(m[0].length);
    } else {
      return false;
    }
  }
  return true;
}

function matchesDescendant(node, parts, root) {
  if (!matchesSimple(node, parts[parts.length - 1])) return false;
  let idx = parts.length - 2;
  let cur = node.parentNode;
  while (idx >= 0 && cur && cur !== root) {
    if (matchesSimple(cur, parts[idx])) idx -= 1;
    cur = cur.parentNode;
  }
  return idx < 0;
}

function parseHtmlInto(root, html) {
  const voidTags = new Set(['img', 'input', 'br', 'hr', 'meta', 'link', 'rect', 'circle', 'path', 'line', 'polyline']);
  const stack = [root];
  const tokenRe = /<(\/)?([a-zA-Z0-9-]+)([^>]*?)(\/)?>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(html)) !== null) {
    if (m[5] !== undefined) {
      stack[stack.length - 1]._text += m[5];
      continue;
    }
    const isClose = !!m[1];
    const tag = m[2].toLowerCase();
    const selfClose = !!m[4] || voidTags.has(tag);
    if (isClose) {
      for (let i = stack.length - 1; i > 0; i--) {
        if (stack[i].tagName === tag.toUpperCase()) {
          stack.length = i;
          break;
        }
      }
      continue;
    }
    const node = createMiniDomElement(tag);
    const attrStr = m[3] || '';
    const attrRe = /([@:a-zA-Z0-9_-]+)(?:="([^"]*)")?/g;
    let am;
    while ((am = attrRe.exec(attrStr)) !== null) {
      const rawVal = am[2] !== undefined ? am[2] : '';
      const decodedVal = rawVal
        .replace(/&quot;/g, '"')
        .replace(/&#39;/g, "'")
        .replace(/&lt;/g, '<')
        .replace(/&gt;/g, '>')
        .replace(/&amp;/g, '&');
      node.setAttribute(am[1], decodedVal);
    }
    stack[stack.length - 1].appendChild(node);
    if (!selfClose) stack.push(node);
  }
}

test('Chromium hidden=true zeroing scrollTop/scrollLeft still preserves grid vertical and narrow table scroll across images -> overview -> images', () => {
  const prevDoc = global.document;
  const makeClassList = () => {
    const set = new Set();
    return {
      add(...cs) { cs.forEach(c => set.add(c)); },
      remove(...cs) { cs.forEach(c => set.delete(c)); },
      toggle(cls, force) {
        const on = force === undefined ? !set.has(cls) : Boolean(force);
        if (on) set.add(cls);
        else set.delete(cls);
        return on;
      },
      contains: cls => set.has(cls),
    };
  };
  const toolbarEl = { querySelector: () => null, querySelectorAll: () => [] };
  const makeSlot = () => ({
    innerHTML: '', hidden: false, scrollTop: 0, contains: () => false, classList: makeClassList(), querySelector() { return null; },
  });
  // Emulate Chromium behavior: when imagesSlot.hidden becomes true (display: none), reading scrollTop/scrollLeft returns 0 and resets scroll offsets.
  const imagesSlot = {
    ...makeSlot(),
    _hidden: false,
    get hidden() { return this._hidden; },
    set hidden(val) {
      this._hidden = Boolean(val);
      if (this._hidden && this.body) {
        this.body._scrollTop = 0;
        this.body._scrollLeft = 0;
      }
    },
    set innerHTML(markup) {
      this.markup = markup;
      this.root = { classList: makeClassList() };
      const body = Object.assign(new EventTarget(), {
        classList: makeClassList(),
        _scrollTop: 0,
        _scrollLeft: 0,
        get scrollTop() { return imagesSlot._hidden ? 0 : this._scrollTop; },
        set scrollTop(v) { this._scrollTop = imagesSlot._hidden ? 0 : v; },
        get scrollLeft() { return imagesSlot._hidden ? 0 : this._scrollLeft; },
        set scrollLeft(v) { this._scrollLeft = imagesSlot._hidden ? 0 : v; },
      });
      this.body = body;
    },
    get innerHTML() { return this.markup || ''; },
    querySelector(sel) {
      if (sel === '[data-dd-images-toolbar]' && this.body) return toolbarEl;
      if (sel === '[data-dd-images-body]') return this.body;
      if (sel === '.m-dd-images') return this.root;
      return null;
    },
  };
  const fields = {
    '[data-dd-slot="heading"]': makeSlot(),
    '[data-dd-slot="analysis"]': makeSlot(),
    '[data-dd-slot="images"]': imagesSlot,
  };
  const shell = { querySelector: selector => fields[selector] || null };
  const panel = {
    scrollTop: 0, dataset: {}, firstElementChild: shell,
    querySelector: sel => (sel === '[data-dd-shell="1"]' ? shell : null),
    classList: makeClassList(),
  };
  global.document = {
    activeElement: null,
    getElementById: () => ({ querySelector: () => panel }),
    querySelector: sel => (sel === '.m-tab-panel[data-tab="dataset"]' ? panel : null),
  };

  try {
    const app = makeApp({
      _builtTab: 'dataset',
      _datasetDiagSourceKey: 'run:output/example',
      _datasetDiagLoaded: true,
      datasetDiagSubTab: 'images',
      datasetDiagViewMode: 'grid',
      datasetDiagData: snapshot('r1'),
      runDetailData: {},
      renderDashboard() { this._renderTab('dataset', {}, null, null, k => this.tMonitor(k), true); },
      _renderDatasetDiagAnalysisCard: () => '<div data-dd-analysis></div>',
      _bindDatasetDiagCharts() {},
      _renderDatasetDiagHeading: () => '<div class="m-dd-topbar"></div>',
      _renderDatasetDiagImagesCard: () => '<section class="m-dd-images"><div data-dd-images-toolbar></div><div data-dd-images-body>body</div></section>',
      _patchDatasetDiagImagesToolbar: () => true,
      _renderDatasetDiagImagesBodyHtml: () => 'updated-body',
    });
    app.renderDashboard();

    // 1. Grid vertical scroll preserved across images -> overview -> images
    imagesSlot.body.scrollTop = 320;
    imagesSlot.body.dispatchEvent(new Event('scroll'));
    app.setDatasetDiagSubTab('overview');
    assert.equal(imagesSlot.hidden, true);
    assert.equal(imagesSlot.innerHTML, '');
    app.setDatasetDiagSubTab('images');
    assert.equal(imagesSlot.hidden, false);
    assert.equal(imagesSlot.body.scrollTop, 320);

    // 2. Narrow table vertical + horizontal scroll preserved across images -> overview -> images
    app.setDatasetDiagViewMode('table');
    imagesSlot.body.scrollTop = 260;
    imagesSlot.body.scrollLeft = 88;
    imagesSlot.body.dispatchEvent(new Event('scroll'));
    app.setDatasetDiagSubTab('overview');
    assert.equal(imagesSlot.hidden, true);
    app.setDatasetDiagSubTab('images');
    assert.equal(imagesSlot.hidden, false);
    assert.deepEqual([imagesSlot.body.scrollTop, imagesSlot.body.scrollLeft], [260, 88]);
  } finally {
    global.document = prevDoc;
  }
});

test('compact overview hydration, delta meta token reuse, and hidden-tab polling pause/resume', async () => {
  const requests = [];
  const prevDoc = global.document;
  const prevFetch = global.fetch;
  const fakeDoc = { hidden: false };
  global.document = fakeDoc;

  let callCount = 0;
  global.fetch = async url => {
    const parsed = new URL(url, 'http://localhost');
    requests.push({ url: String(url), params: parsed.searchParams });
    callCount += 1;
    if (callCount === 1) {
      return response({
        available: true,
        revision: 'rev-1',
        run_id: 'r1',
        reg_mode: 'exclude',
        compact: true,
        meta_token: 'meta-tok-1',
        image_meta_unchanged: false,
        image_tables: {
          dirs: [['C:/ds/char', 'ds/char']],
          sub_labels: ['10_char'],
          res: ['512x512'],
          subs: ['0-0'],
          preview_run_dir: 'output%2Fdemo',
        },
        image_meta: [
          ['a.png', 0, 0, 0, 0, 0, '100-2048'],
        ],
        summary: { images_total: 1, has_reg_images: false, counts: { attention: 1 } },
        by_image: [
          ['aaaaaaaaaaaaaaaa', 4, 4, 0.35, 0.25, 0, 4, 0.01, -0.02, 'attention', { high: [4, 4, 0.35, 0.25] }],
        ],
      });
    }
    return response({
      available: true,
      revision: 'rev-2',
      run_id: 'r1',
      reg_mode: 'exclude',
      compact: true,
      meta_token: 'meta-tok-1',
      image_meta_unchanged: true,
      summary: { images_total: 1, has_reg_images: false, counts: { normal: 1 } },
      by_image: [
        ['aaaaaaaaaaaaaaaa', 5, 5, 0.22, 0.05, 0, 5, -0.03, -0.02, 'normal', { high: [5, 5, 0.22, 0.05] }],
      ],
    });
  };

  try {
    const app = makeApp({
      selectedRunDir: '',
      currentRoute: 'monitor-dashboard',
      monitorTab: 'dataset',
      monitorData: { state: 'RUNNING', output_dir: 'output/demo' },
    });
    await app.loadDatasetDiagnostics();
    assert.equal(requests[0].params.get('compact'), '1');
    assert.equal(app.datasetDiagData.by_image[0].image, 'C:/ds/char/a.png');
    assert.equal(app.datasetDiagData.by_image[0].thumb_url, '/api/image-preview?scope=loss_sample&variant=thumb&path=aaaaaaaaaaaaaaaa&run_dir=output%2Fdemo&v=100-2048');
    assert.equal(app.datasetDiagData.by_image[0].preview_url, '/api/image-preview?scope=loss_sample&variant=preview&path=aaaaaaaaaaaaaaaa&run_dir=output%2Fdemo&v=100-2048');
    assert.equal(app.datasetDiagData.by_image[0].noise_zones.high.mean_residual, 0.25);
    assert.equal(app.datasetDiagData.by_image[0].noise_zones.low, null);
    assert.ok(app._datasetDiagPollTimer, 'polling should be active while visible');

    // Hiding the document stops the poll timer and marks refresh needed
    fakeDoc.hidden = true;
    app._handleDatasetDiagVisibilityChange();
    assert.equal(app._datasetDiagPollTimer, null);
    assert.equal(app._datasetDiagNeedsRefresh, true);

    // Becoming visible triggers an immediate silent refresh forwarding known_meta_token
    // even if training already finished while the tab was hidden
    app.monitorData.state = 'FINISHED';
    fakeDoc.hidden = false;
    app._handleDatasetDiagVisibilityChange();
    await flush();
    assert.equal(requests.length, 2);
    assert.equal(requests[1].params.get('known_meta_token'), 'meta-tok-1');
    assert.equal(app.datasetDiagData.by_image[0].image, 'C:/ds/char/a.png');
    assert.equal(app.datasetDiagData.by_image[0].mean_residual, 0.05);
    assert.equal(app.datasetDiagData.by_image[0].status, 'normal');
    assert.equal(app._datasetDiagPollTimer, null, 'finished training should not resume 6s polling after catch-up refresh');
    app._stopDatasetDiagPolling();
  } finally {
    global.document = prevDoc;
    global.fetch = prevFetch;
  }
});

test('hover trajectory survives live refresh, handles revision mismatch + transient retry, and modal openOriginal targets variant=original', async () => {
  const prevFetch = global.fetch;
  const prevDoc = global.document;
  const prevSetTimeout = global.setTimeout;
  const prevClearTimeout = global.clearTimeout;
  const timers = [];
  global.document = { hidden: false };
  global.setTimeout = (fn, ms) => {
    const token = { fn, ms, cleared: false };
    timers.push(token);
    return token;
  };
  global.clearTimeout = token => {
    if (token && typeof token === 'object') token.cleared = true;
  };

  let hoverCalls = 0;
  let overviewCalls = 0;
  global.fetch = async url => {
    const parsed = new URL(url, 'http://localhost');
    if (parsed.pathname.endsWith('/image')) {
      hoverCalls += 1;
      assert.equal(parsed.searchParams.get('detail_mode'), 'hover');
      if (hoverCalls === 1) {
        return { ok: false, status: 503, json: async () => ({ status: 'error' }) };
      }
      return response({
        revision: 'rev-newer',
        compact_hover: true,
        trajectory: [
          { epoch: 3, mean_residual: 0.25, slope: 0.01, status: 'attention' },
          { epoch: 4, mean_residual: 0.22, slope: 0.0, status: 'attention' },
        ],
        samples: [[0.5, 0.3, 0.25]],
      });
    }
    overviewCalls += 1;
    return response({
      available: true,
      revision: overviewCalls === 1 ? 'rev-old' : 'rev-newer',
      run_id: 'r1',
      reg_mode: 'all',
      summary: { images_total: 1, counts: { attention: 1 } },
      by_image: [{ image_id: 'aaaaaaaaaaaaaaaa', name: 'a.png', mean_residual: 0.22, slope: 0.0, status: 'attention' }],
    });
  };

  try {
    const app = makeApp();
    await app.loadDatasetDiagnostics();
    assert.equal(app._datasetDiagPayloadRevision, 'rev-old');

    // Start hover -> first attempt fails with 503 -> schedules retry -> retry succeeds with newer revision
    app.previewDatasetDiagImage('aaaaaaaaaaaaaaaa');
    const initialTimer = timers.find(t => !t.cleared && t.ms === 50);
    assert.ok(initialTimer);
    await initialTimer.fn();
    assert.equal(hoverCalls, 1);

    const retryTimer = timers.find(t => !t.cleared && t.ms === 400);
    assert.ok(retryTimer, 'transient 503 should schedule a bounded retry');
    // Re-calling prefetch during the retry backoff must not cancel the retry or restart at 50ms
    app._prefetchDatasetDiagPreviewDetail('aaaaaaaaaaaaaaaa');
    assert.equal(retryTimer.cleared, false);
    retryTimer.fn();
    const retryRunTimer = timers.at(-1);
    await retryRunTimer.fn();
    assert.equal(hoverCalls, 2);

    // Calling prefetch again before the mismatch overview sync finishes must not spam duplicate hover fetches
    const preSyncKey = app._datasetDiagPreviewMismatchKey;
    assert.ok(preSyncKey);
    app._prefetchDatasetDiagPreviewDetail('aaaaaaaaaaaaaaaa');
    assert.equal(hoverCalls, 2);

    // Even before overview caught up, fallback detail is immediately populated with hydrated samples + trajectory
    const fallback = app._datasetDiagFallbackDetail(app._datasetDiagSource(), 'aaaaaaaaaaaaaaaa');
    assert.ok(fallback);
    assert.equal(fallback.trajectory.length, 2);
    assert.equal(fallback.samples[0].timestep, 0.5);
    assert.equal(fallback.samples[0].non_finite, false);
    assert.equal(overviewCalls, 2, 'revision mismatch should trigger a silent overview sync');

    // _ddOriginalImageUrl converts preview/thumb image-preview URLs to variant=original
    const origFn = window.datasetDiagnosticsModalMixin._ddOriginalImageUrl;
    assert.equal(
      origFn('/api/image-preview?scope=loss_sample&variant=preview&path=aaaa&run_dir=output%2Fdemo&v=1'),
      '/api/image-preview?scope=loss_sample&variant=original&path=aaaa&run_dir=output%2Fdemo&v=1',
    );
    assert.equal(origFn('/custom/image.png'), '/custom/image.png');
  } finally {
    global.fetch = prevFetch;
    global.document = prevDoc;
    global.setTimeout = prevSetTimeout;
    global.clearTimeout = prevClearTimeout;
  }
});
