const test = require('node:test');
const assert = require('node:assert/strict');
const {loadFrontend, composeMixins, deferred, response, readRepo} = require('./helpers.cjs');

function app(fetch, dictionary = null, localStorage = undefined) {
  const document = {addEventListener() {}, querySelector: () => null, getElementById: () => null};
  const grid = {
    async reveal(id) { return document.getElementById(`crop-image-${id}`); },
    returnTo() {},
  };
  const context = loadFrontend(['shared/utils', 'training/preflight', 'training/crop-preview-grid', 'training/crop-preview'], {
    window: {AnimaUI: {setDialogOrigin() {}, settleDialog() {}}},
    AbortController, setTimeout, clearTimeout, document, fetch, localStorage,
  });
  context.getCropPreviewGrid = () => grid;
  return composeMixins(context.window.utilsMixin, context.window.trainingPreflight, context.window.trainingCropPreviewMixin, {
    document, grid, buildCropGridLayout: context.buildCropGridLayout, cropGridRowAt: context.cropGridRowAt,
    t: key => (dictionary ? key.split('.').reduce((v, part) => v?.[part], dictionary) ?? key : key),
    esc: text => String(text).replaceAll('&', '&amp;').replaceAll('"', '&quot;').replaceAll('<', '&lt;'),
    $nextTick: async () => {},
  });
}
const sample = {id:'0',name:'a"<.png',sample_count:5,original:[300,200],bucket:[128,128],resized:[192,128],crop:[32/192,0,128/192,1],crop_percent:100/3,scale:.64,thumb:'/thumb',preview:'/preview'};

function configureDataset(a) {
  a.form = { model_train_type: 'anima-lora' };
  a._trainingDatasetPayload = () => ({ train_data_dir: '/data' });
}

test('geometry appears before pixel checks, which update existing filters and cancel an unreadable detail', async () => {
  const validation = deferred(), started = deferred(), frame = deferred();
  const a = app(async (url, options) => {
    if (url.endsWith('?validate=true')) {
      assert.equal(JSON.parse(options.body).session_id, 'session');
      started.resolve();
      return validation.promise;
    }
    return response({ session_id: 'session', items: [{ ...sample }, { ...sample, id: '1' }], random_crop: false });
  });
  configureDataset(a);
  const opening = a.openCropPreview();
  await started.promise;
  assert.equal(a.cropPreviewLoading, false);
  assert.equal(a.cropPreviewView.items.length, 2);
  assert.equal(a.cropPreviewStats.totals.count, 2);
  a.prepareCropPreviewFrame = () => frame.promise;
  a.document.getElementById = id => id === 'crop-image-1' ? { querySelector: () => null } : null;
  const focusing = a.focusCropPreview(a.cropPreviewItems[1]);
  validation.resolve(response({ errors: [{ id: '1', error: 'broken pixels' }] }));
  await opening;
  frame.resolve(null);
  await focusing;
  assert.equal(a.cropPreviewFocusOpen, false);
  assert.equal(a._cropFocusRequested, null);
  assert.equal(a.cropPreviewStats.totals.count, 1);
  assert.equal(a.cropPreviewStats.errors, 1);
  a.setCropPreviewFilter('errors');
  assert.deepEqual(Array.from(a.cropPreviewView.items, item => item.id), ['1']);
  assert.equal(a.cropPreviewItems[1].thumb, undefined);
});

test('pixel checks from a closed preview cannot change the reopened preview', async () => {
  const checks = [deferred(), deferred()], started = [deferred(), deferred()];
  let openingIndex = 0, validationIndex = 0;
  const a = app(async url => {
    if (url.endsWith('?validate=true')) {
      const index = validationIndex++;
      started[index].resolve();
      return checks[index].promise;
    }
    return response({ session_id: String(openingIndex++), items: [{ ...sample }], random_crop: false });
  });
  configureDataset(a);
  const first = a.openCropPreview();
  await started[0].promise;
  a.closeCropPreview();
  const second = a.openCropPreview();
  await started[1].promise;
  checks[0].resolve(response({ errors: [{ id: '0', error: 'stale error' }] }));
  await first;
  assert.equal(a.cropPreviewItems[0].error, undefined);
  assert.equal(a.cropPreviewError, '');
  checks[1].resolve(response({ errors: [] }));
  await second;
  assert.equal(a.cropPreviewStats.errors, 0);
});

test('pixel check failures use the existing crop error and retry flow', async () => {
  for (const failure of ['network', 'session']) {
    const a = app(async url => {
      if (url.endsWith('?validate=true')) {
        if (failure === 'network') throw new Error('connection lost');
        return { ok: true, json: async () => ({ status: 'fail', message: 'session expired' }) };
      }
      return response({ session_id: 'session', items: [{ ...sample }], random_crop: false });
    });
    configureDataset(a);
    await a.openCropPreview();
    assert.equal(a.cropPreviewLoading, false);
    assert.equal(a.cropPreviewError, 'cropPreview.failed');
    assert.equal(a.cropPreviewView.items.length, 1);
  }
});


test('two navigation steps while decoding advance twice without showing a stale frame', async () => {
  const a = app();
  a.cropPreviewItems = [sample, {...sample, id:'1'}, {...sample, id:'2'}];
  a.cropPreviewFocusOpen = true;
  a.cropPreviewFocus = sample;
  a.document.getElementById = id => id === 'crop-image-2' ? {querySelector: () => null} : null;
  const pending = [];
  a.prepareCropPreviewFrame = item => {
    const ready = deferred();
    pending.push({item, ready});
    return ready.promise;
  };
  const first = a.stepCropPreview(1);
  const second = a.stepCropPreview(1);
  assert.deepEqual(pending.map(({item}) => item.id), ['1', '2']);
  pending[1].ready.resolve();
  await second;
  pending[0].ready.resolve();
  await first;
  assert.equal(a.cropPreviewFocus.id, '2');
});


test('a late thumbnail decode cannot open the detail after the crop window closes', async () => {
  let decoded;
  const ready = new Promise(resolve => { decoded = resolve; });
  const a = app();
  a.prepareCropPreviewFrame = () => ready;
  a.cropPreviewOpen = true;
  const opening = a.focusCropPreview(sample);
  await Promise.resolve();
  assert.equal(a.cropPreviewFocusOpen, false);
  a.closeCropPreview();
  decoded();
  await opening;
  assert.equal(a.cropPreviewFocusOpen, false);
});

test('crop preview localizes API errorCode and per-image error_code in Japanese', async () => {
  const jaDict = JSON.parse(readRepo('frontend/i18n/ja-JP.json'));
  const a = app(async () => ({
    ok: true,
    json: async () => ({
      status: 'fail',
      message: 'Select a valid training dataset directory / 请选择有效的训练数据集目录',
      data: { errorCode: 'cropPreviewInvalidDataset', errorParams: {} },
    }),
  }), jaDict);
  a.form = { model_train_type: 'anima-lora', train_data_dir: '' };
  a._trainingDatasetPayload = () => ({ train_data_dir: '' });

  await a.openCropPreview();
  assert.equal(a.cropPreviewError, jaDict.errors.cropPreviewInvalidDataset);
  assert.ok(!a.cropPreviewError.includes('/'));

  assert.equal(
    a.localizeApiError(
      { status: 'fail', message: 'raw / 原文', data: { errorCode: 'invalidResolution', errorParams: {} } },
      'cropPreview.failed',
      { prefixes: ['errors', 'stepEstimate.errors'] },
    ),
    jaDict.stepEstimate.errors.invalidResolution
  );
  assert.equal(
    a.cropPreviewItemError({ error: 'Image is smaller / 图片小于', error_code: 'cropPreviewImageSmaller' }),
    jaDict.errors.cropPreviewImageSmaller
  );
});

test('crop preview source scope defaults to training-only, persists via localStorage, and falls back when reg is not configured', async () => {
  const store = new Map();
  const storage = {
    getItem: key => (store.has(key) ? store.get(key) : null),
    setItem: (key, value) => { store.set(key, String(value)); },
  };
  const trainItem = { ...sample, id: 't1', name: 'train.png', is_reg: false };
  const regItem = { ...sample, id: 'r1', name: 'reg.png', is_reg: true };
  let regDir = 'D:/reg';
  const fetchMock = async () => ({
    ok: true,
    json: async () => ({
      status: 'success',
      data: { random_crop: false, items: regDir ? [trainItem, regItem] : [trainItem] },
    }),
  });

  const first = app(fetchMock, null, storage);
  first.form = { random_crop: false, cache_latents: false, cache_latents_to_disk: false };
  first._trainingDatasetPayload = () => ({ model_train_type: 'anima-lora', enable_reg_data: true, reg_data_dir: regDir });

  assert.equal(first.cropPreviewSource, 'exclude');
  assert.deepEqual(Array.from(first.cropPreviewSourceOptions(), option => option.value), ['exclude', 'only', 'include']);

  await first.openCropPreview();
  assert.equal(first.cropPreviewRegConfigured, true);
  assert.equal(first.cropPreviewSource, 'exclude');
  assert.deepEqual(Array.from(first.cropPreviewSourceItems, item => item.id), ['t1']);

  first.setCropPreviewSource('only');
  assert.equal(store.get('anima-crop-preview-source'), 'only');
  assert.deepEqual(Array.from(first.cropPreviewSourceItems, item => item.id), ['r1']);

  first.setCropPreviewSource('include');
  assert.equal(store.get('anima-crop-preview-source'), 'include');
  assert.deepEqual(Array.from(first.cropPreviewSourceItems, item => item.id), ['t1', 'r1']);

  // Persist 'only', reopen, and ensure it restores; then disable reg and confirm read-time fallback preserves stored preference
  first.setCropPreviewSource('only');
  const reopened = app(fetchMock, null, storage);
  reopened.form = { random_crop: false, cache_latents: false, cache_latents_to_disk: false };
  reopened._trainingDatasetPayload = () => ({ model_train_type: 'anima-lora', enable_reg_data: true, reg_data_dir: regDir });
  await reopened.openCropPreview();
  assert.equal(reopened.cropPreviewSource, 'only');
  assert.deepEqual(Array.from(reopened.cropPreviewSourceItems, item => item.id), ['r1']);

  regDir = '';
  await reopened.openCropPreview();
  assert.equal(reopened.cropPreviewRegConfigured, false);
  assert.equal(reopened.cropPreviewSource, 'only');
  assert.equal(store.get('anima-crop-preview-source'), 'only');
  assert.deepEqual(Array.from(reopened.cropPreviewSourceItems, item => item.id), ['t1']);
});

test('crop preview buckets compute exact simplified aspect ratios via gcd', () => {
  const a = app();
  a.cropPreviewItems = [
    { ...sample, id: 'b1', bucket: [752, 1328], sample_count: 2 },
    { ...sample, id: 'b2', bucket: [1024, 1024], sample_count: 3 },
    { ...sample, id: 'b3', bucket: [1280, 720], sample_count: 1 },
    { ...sample, id: 'b4', bucket: [768, 1024], sample_count: 1 },
  ];
  assert.deepEqual(
    Array.from(a.cropPreviewBuckets, b => [b.key, b.ratio]),
    [
      ['752 × 1328', '47:83'],
      ['768 × 1024', '3:4'],
      ['1024 × 1024', '1:1'],
      ['1280 × 720', '16:9'],
    ]
  );
});

test('openCropPreview handles non-JSON gateway error responses gracefully', async () => {
  const jaDict = JSON.parse(readRepo('frontend/i18n/ja-JP.json'));
  const a = app(async () => ({
    ok: false,
    status: 504,
    json: async () => { throw new SyntaxError('Unexpected token <'); },
  }), jaDict);
  a.form = { model_train_type: 'anima-lora', train_data_dir: '/data' };
  a._trainingDatasetPayload = () => ({ train_data_dir: '/data' });

  await a.openCropPreview();
  assert.equal(a.cropPreviewLoading, false);
  assert.equal(a.cropPreviewError, jaDict.cropPreview.failed);
});

function createFakeFrameDom(html) {
  const thumbSrcMatch = html.match(/<img\s+([^>]*?)>/);
  const fullSrcMatch = html.match(/data-preview-src="([^"]*)"/);
  const attrs = thumbSrcMatch ? thumbSrcMatch[1] : '';
  const srcMatch = attrs.match(/(?:^|\s)src="([^"]*)"/);
  const deferMatch = attrs.match(/(?:^|\s)data-thumb-src="([^"]*)"/);
  const altMatch = attrs.match(/(?:^|\s)alt="([^"]*)"/);

  const makeImg = ({ src = null, dataset = {}, alt = '', isFull = false }) => {
    const classes = new Set(isFull ? ['cp-full-image'] : []);
    const el = {
      alt,
      dataset: { ...dataset },
      fetchPriority: '',
      _src: src,
      removed: false,
      decodePending: null,
      classList: {
        add: c => classes.add(c),
        contains: c => classes.has(c),
      },
      get src() { return this._src || ''; },
      set src(v) { this._src = v; },
      hasAttribute: name => name === 'src' ? el._src !== null : false,
      removeAttribute: name => { if (name === 'src') el._src = null; },
      remove: () => { el.removed = true; },
      decode: () => {
        if (!el.decodePending) el.decodePending = deferred();
        return el.decodePending.promise;
      },
    };
    return el;
  };

  const thumb = makeImg({
    src: srcMatch ? srcMatch[1] : null,
    dataset: deferMatch ? { thumbSrc: deferMatch[1] } : {},
    alt: altMatch ? altMatch[1] : '',
  });
  const full = fullSrcMatch ? makeImg({ dataset: { previewSrc: fullSrcMatch[1] }, isFull: true }) : null;

  return {
    isConnected: false,
    firstElementChild: thumb,
    thumb,
    full,
    querySelector(sel) {
      if (sel === '.cp-full-image') return full;
      if (sel === '.cp-full-image.is-loaded') return full?.classList.contains('is-loaded') ? full : null;
      if (sel === '.cp-full-image:not(.is-loaded)') return full && !full.classList.contains('is-loaded') ? full : null;
      return null;
    },
    querySelectorAll(sel) {
      if (sel === 'img[src]') return [thumb, full].filter(img => img?.hasAttribute('src'));
      return [];
    },
  };
}

test('detail dialog preloads next neighbor after current detail finishes and reuses it on step', async () => {
  const frames = [];
  const stage = { firstElementChild: null, replaceChildren(node) { this.firstElementChild = node || null; } };
  const tile = { querySelector: () => null };
  const doc = {
    body: { hasAttribute: () => false },
    addEventListener() {},
    querySelector: () => null,
    getElementById: id => id === 'cropFocusOriginal' ? stage : (id.startsWith('crop-image-') ? tile : null),
    createElement: () => ({
      set innerHTML(html) {
        const frame = createFakeFrameDom(html);
        frames.push(frame);
        this.firstElementChild = frame;
      },
    }),
  };
  const grid = { async reveal() { return tile; }, returnTo() {} };
  const context = loadFrontend(['shared/utils', 'training/preflight', 'training/crop-preview-grid', 'training/crop-preview'], {
    window: { AnimaUI: { setDialogOrigin() {}, settleDialog() {} } },
    AbortController, setTimeout, clearTimeout, document: doc,
  });
  context.getCropPreviewGrid = () => grid;
  const a = composeMixins(context.window.utilsMixin, context.window.trainingPreflight, context.window.trainingCropPreviewMixin, {
    t: k => k,
    esc: text => String(text).replaceAll('&', '&amp;').replaceAll('"', '&quot;').replaceAll('<', '&lt;'),
    $nextTick: async () => {},
  });

  const item0 = { ...sample, id: '0', thumb: '/thumb/0', preview: '/preview/0' };
  const item1 = { ...sample, id: '1', thumb: '/thumb/1', preview: '/preview/1' };
  const item2 = { ...sample, id: '2', thumb: '/thumb/2', preview: '/preview/2' };
  a.cropPreviewOpen = true;
  a.cropPreviewItems = [item0, item1, item2];

  // Open item 0: thumb finishes first while detail is still loading.
  const openPromise = a.focusCropPreview(item0);
  assert.equal(frames.length, 1);
  assert.equal(frames[0].thumb.src, '/thumb/0');
  assert.equal(frames[0].full.src, '/preview/0');
  frames[0].thumb.decodePending.resolve();
  await openPromise;
  assert.equal(a.cropPreviewFocusOpen, true);
  assert.equal(a.cropPreviewFocus.id, '0');
  // Neighbor must NOT start preloading until item 0's detail finishes.
  assert.equal(frames.length, 1);

  // Finish item 0 detail -> neighbor item 1 starts preloading (preview only, deferred thumb).
  frames[0].full.decodePending.resolve();
  await new Promise(r => setTimeout(r, 0));
  assert.equal(frames.length, 2);
  assert.equal(frames[1].thumb.hasAttribute('src'), false);
  assert.equal(frames[1].thumb.dataset.thumbSrc, '/thumb/1');
  assert.equal(frames[1].full.src, '/preview/1');
  assert.equal(frames[1].full.fetchPriority, 'low');

  // Finish item 1 preload -> stepping forward reuses frames[1] without creating a duplicate frame for item 1,
  // and immediately kicks off preload for item 2.
  frames[1].full.decodePending.resolve();
  await new Promise(r => setTimeout(r, 0));
  assert.equal(frames[1].full.classList.contains('is-loaded'), true);

  await a.stepCropPreview(1);
  assert.equal(a.cropPreviewFocus.id, '1');
  assert.equal(stage.firstElementChild, frames[1]);
  assert.equal(frames.length, 3);
  assert.equal(frames[2].full.src, '/preview/2');
  assert.equal(frames[2].thumb.hasAttribute('src'), false);

  // Closing detail dialog cancels the in-flight item 2 preload.
  a.unfocusCropPreview();
  assert.equal(frames[2].full.hasAttribute('src'), false);

  // Reopen item 1, let item 2 preload fail, then step to item 2 -> must retry instead of reusing failed warmup.
  const reopen = a.focusCropPreview(item1);
  const f3 = frames[frames.length - 1];
  f3.full.decodePending.resolve();
  await reopen;
  await new Promise(r => setTimeout(r, 0));
  const f4 = frames[frames.length - 1];
  assert.equal(f4.full.src, '/preview/2');
  f4.full.decodePending.reject(new Error('network blip'));
  await new Promise(r => setTimeout(r, 0));

  const stepRetry = a.stepCropPreview(1);
  const f5 = frames[frames.length - 1];
  assert.notEqual(f5, f4);
  assert.equal(f5.full.src, '/preview/2');
  assert.equal(f5.full.fetchPriority, 'high');
  f5.full.decodePending.resolve();
  await stepRetry;
  assert.equal(a.cropPreviewFocus.id, '2');

  // Stepping backward from item 2 to item 1 preloads item 0 (-1 direction).
  const stepBack = a.stepCropPreview(-1);
  const f6 = frames[frames.length - 1];
  f6.full.decodePending.resolve();
  await stepBack;
  await new Promise(r => setTimeout(r, 0));
  const f7 = frames[frames.length - 1];
  assert.equal(a.cropPreviewFocus.id, '1');
  assert.equal(f7.full.src, '/preview/0');
  assert.equal(f7.thumb.hasAttribute('src'), false);

  // Stepping early while item 0 preload is still in flight promotes priority and activates deferred thumb.
  const stepEarly = a.stepCropPreview(-1);
  assert.equal(f7.full.fetchPriority, 'high');
  assert.equal(f7.thumb.src, '/thumb/0');
  f7.thumb.decodePending.resolve();
  await stepEarly;
  assert.equal(stage.firstElementChild, f7);
  assert.equal(a.cropPreviewFocus.id, '0');
  a.unfocusCropPreview();
});

test('crop-grid-row directive cancels incomplete thumbnail img requests on unmount', () => {
  const directives = {};
  const listeners = {};
  const document = {
    addEventListener(name, fn) { listeners[name] = fn; },
    getElementById: () => null,
  };
  const Alpine = {
    data() {},
    directive(name, fn) { directives[name] = fn; },
  };
  loadFrontend(['training/crop-preview-grid'], { window: {}, document, Alpine });
  listeners['alpine:init']();

  const makeImg = complete => ({
    complete,
    removed: false,
    removeAttribute(attr) { if (attr === 'src') this.removed = true; },
  });
  const pendingImg = makeImg(false);
  const doneImg = makeImg(true);
  let cleanupFn = null;
  const rowNode = {
    closest: () => null,
    querySelectorAll: sel => sel === 'img[src]' ? [pendingImg, doneImg] : [],
  };
  directives['crop-grid-row'](rowNode, null, { cleanup: fn => { cleanupFn = fn; } });
  assert.equal(typeof cleanupFn, 'function');
  cleanupFn();
  assert.equal(pendingImg.removed, true);
  assert.equal(doneImg.removed, false);
});
