const test = require('node:test');
const assert = require('node:assert/strict');
const {loadFrontend, composeMixins, deferred, response} = require('./helpers.cjs');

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
