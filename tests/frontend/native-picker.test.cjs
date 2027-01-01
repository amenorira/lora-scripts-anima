const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins, deferred, response, readRepo } = require('./helpers.cjs');

test('duplicate native picker clicks are ignored without invalidating pending pick or toasting', async () => {
  const first = deferred();
  const requests = [];
  const toasts = [];
  const { window } = loadFrontend(['shared/utils', 'training/file-picker'], {
    window: { animaUrl: url => url },
    URLSearchParams,
    fetch: async url => {
      requests.push(url);
      return first.promise;
    },
    document: { getElementById: () => null, querySelector: () => null },
  });

  const app = composeMixins(window.utilsMixin, window.trainingFilePicker, {
    form: { model_train_type: 'anima-lora', train_data_dir: '' },
    currentRoute: 'train-basic',
    setField(key, value) { this.form[key] = value; },
    t: key => key,
    toast(msg, level) { toasts.push({ msg, level }); },
  });

  const pendingPick = app.localFilePicker('train_data_dir', 'file-folder');
  assert.equal(app._nativePickerBusy, true);

  // Repeat click while dialog is open should not send another request or cancel the pending pick.
  await app.localFilePicker('train_data_dir', 'file-folder');
  assert.equal(requests.length, 1);
  assert.equal(toasts.length, 0);

  first.resolve(response({ path: './train/dataset' }));
  await pendingPick;
  assert.equal(app._nativePickerBusy, false);
  assert.equal(app.form.train_data_dir, './train/dataset');
  assert.equal(toasts.length, 0);
});

test('pickNativePath handles busy response from another tab silently', async () => {
  const toasts = [];
  const { window } = loadFrontend('shared/utils', {
    window: { animaUrl: url => url },
    URLSearchParams,
    fetch: async () => ({
      ok: true,
      status: 200,
      async json() { return { status: 'busy' }; },
    }),
  });

  const app = composeMixins(window.utilsMixin, {
    t: key => key,
    toast(msg, level) { toasts.push({ msg, level }); },
  });

  let applied = false;
  await app.pickNativePath('folder', () => true, () => { applied = true; });
  assert.equal(applied, false);
  assert.equal(app._nativePickerBusy, false);
  assert.equal(toasts.length, 0);
});

test('app init hides native picker on remote origin without fetching availability', () => {
  const src = readRepo('frontend/js/app/index.js');
  assert.match(src, /window\.isRemoteOrigin\(\)/);
  assert.match(src, /this\.localPickerAvailable\s*=\s*false/);
});
