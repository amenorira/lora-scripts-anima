const test = require('node:test');
const assert = require('node:assert/strict');
const { TRAINING_CORE_SCRIPTS, loadFrontend, composeMixins, deferred, response, readRepo } = require('./helpers.cjs');

const dictionaries = Object.fromEntries(['zh-CN', 'en-US', 'ja-JP'].map(locale =>
  [locale, JSON.parse(readRepo(`frontend/i18n/${locale}.json`))]));

function application(fetch, document = { getElementById: () => null, querySelector: () => null }) {
  const { window } = loadFrontend(['shared/utils', ...TRAINING_CORE_SCRIPTS], {
    window: {}, fetch, document, URLSearchParams, setTimeout, clearTimeout,
    getComputedStyle: () => ({ paddingLeft: '11px', fontSize: '13px' }),
  });
  return composeMixins(window.utilsMixin, window.trainingCoreMixin, {
    form: {}, locale: 'en-US', $nextTick: callback => callback(),
    t(key) { return key.split('.').reduce((value, part) => value?.[part], dictionaries[this.locale]) ?? key; },
  });
}

test('compact path labels preserve editable values and keep trailing directory names', () => {
  const app = application();
  const input = {
    clientWidth: 150, scrollWidth: 200, clientLeft: 1,
    classList: { toggle(name, on) { input.truncated = on; } },
    style: {
      removeProperty(name) { delete this[name]; },
      setProperty(name, value) { this[name] = value; },
    },
  }, tail = {};
  const label = { previousElementSibling: input, firstElementChild: tail, offsetWidth: 80, offsetLeft: 60 };
  for (const [path, suffix] of [
    ['D:\\models\\anima-base-v1.safetensors', 'anima-base-v1.safetensors'],
    ['./training/项目 A/', '项目 A/'],
    ['./train/a-very-long-directory-name-version-2.train', 'version-2.train'],
  ]) {
    input.value = path;
    app.syncTrainingPathLabel(label);
    assert.equal(input.truncated, true);
    assert.equal(input.value, path);
    assert.equal(input.title, path);
    assert.equal(input.style['--path-tail'], '80px');
    assert.notEqual(tail.textContent, path);
    assert.ok(tail.textContent.endsWith(suffix));
  }
  for (const path of ['D:\\Projects\\Models\\角色 A\\素材\\train', '/data/sets/角色 A/素材/训练/', '/mnt/a/角色 A/素材/自定目录']) {
    input.value = path;
    app.syncTrainingPathLabel(label, true);
    assert.equal(input.title, path);
    assert.equal(input.value, path);
    assert.ok(tail.textContent.includes('角色 A'));
    assert.ok(path.endsWith(tail.textContent));
  }
  label.offsetLeft = 15;
  app.syncTrainingPathLabel(label);
  assert.equal(tail.textContent, input.value);
  // Widening the form, hiding the section, or clearing the field restores native text.
  for (const [width, value] of [[200, input.value], [240, input.value], [0, input.value], [150, '']]) {
    input.clientWidth = width;
    input.value = value;
    app.syncTrainingPathLabel(label);
    assert.equal(input.truncated, false);
    assert.equal(input.style['--path-tail'], undefined);
    assert.equal(input.title, '');
  }
});

test('late picker responses cannot replace a newer selection or reopen a closed browser', async () => {
  const first = deferred(), second = deferred();
  const pending = [first, second];
  const app = application(() => pending.shift().promise);
  const oldRequest = app.builtinFilePicker('vae', 'file-model');
  const newRequest = app.builtinFilePicker('train_data_dir', 'file-folder');
  second.resolve(response({ files: [{ name: 'dataset', path: './train/dataset' }] }));
  await newRequest;
  first.resolve(response({ files: [{ name: 'model', path: './models/model.safetensors' }] }));
  await oldRequest;
  assert.equal(app._pickerKey, 'train_data_dir');
  assert.equal(app.filteredPickerFiles[0].name, 'dataset');
  const last = deferred();
  pending.push(last);
  const closedRequest = app.builtinFilePicker('vae', 'file-model');
  app.closeFilePickerModal();
  last.resolve(response({ files: [{ name: 'closed', path: './models/closed.safetensors' }] }));
  await closedRequest;
  assert.equal(app.showFilePickerModalFlag, false);
  assert.equal(app._pickerFiles.length, 0);
});

test('opening centers the latest target and creating a folder highlights it without stealing focus', async () => {
  const scrolls = [], first = deferred();
  const files = ['one', 'two', 'new'].map(name => ({ name, path: './train/' + name }));
  const requests = [first.promise, response(files[2]), response({ files })];
  let focused = 0, value = files[0].path;
  const app = application(async () => requests.shift(), {
    getElementById: () => ({ focus() { focused++; } }),
    querySelector: selector => selector.startsWith('.picker-row')
      ? { scrollIntoView({ block }) { scrolls.push(block); } } : null,
  });
  app.toast = () => {};
  const opening = app.builtinFilePicker('train_data_dir', 'file-folder', { getValue: () => value });
  assert.equal(focused, 1);
  value = files[1].path;
  first.resolve(response({ files: files.slice(0, 2) }));
  await opening;
  assert.equal(app._pickerIndex, 1);
  app._pickerMkdirName = 'new';
  await app.pickerSubmitMkdir();
  assert.equal(app._pickerIndex, 2);
  assert.equal(focused, 1);
  assert.deepEqual(scrolls, ['center', 'nearest']);
});

test('a late mkdir cannot refresh a reopened picker, show a stale error or unlock a newer mkdir', async () => {
  const first = deferred(), second = deferred(), notifications = [];
  const files = [{ name: 'current', path: './train/current' }];
  const requests = [response({ files }), first.promise, response({ files }), second.promise];
  const app = application(async () => requests.shift());
  app.toast = message => notifications.push(message);
  app.form.train_data_dir = files[0].path;
  await app.builtinFilePicker('train_data_dir', 'file-folder');
  app._pickerMkdirName = 'old';
  const old = app.pickerSubmitMkdir();
  app.closeFilePickerModal();
  await app.builtinFilePicker('train_data_dir', 'file-folder');
  app._pickerMkdirName = 'new';
  const current = app.pickerSubmitMkdir();
  first.resolve(response({ name: 'old', path: './train/old' }));
  await old;
  assert.equal(app._pickerMkdirBusy, true);
  assert.equal(app._pickerMkdirName, 'new');
  assert.equal(app._pickerIndex, 0);
  assert.equal(app._pickerError, '');
  app.closeFilePickerModal();
  second.reject(new Error('late error'));
  await current;
  assert.deepEqual(notifications, []);
});

test('native picker ignores results after the form, profile, route or field changes', async () => {
  for (const change of [
    app => { app.form = { model_train_type: 'krea2-lora', vae: 'krea-vae' }; },
    app => { app.form.model_train_type = 'krea2-lora'; },
    app => { app.currentRoute = 'settings'; },
    app => { app.form.vae = 'manually-selected'; },
    app => app._invalidateTrainingPickers(),
  ]) {
    const pending = deferred();
    const app = application(() => pending.promise);
    app.form = { model_train_type: 'anima-lora', vae: 'original' };
    app.currentRoute = 'train-basic';
    app.setField = () => assert.fail('stale picker must not edit the form');
    const choice = app.localFilePicker('vae', 'file-model');
    change(app);
    pending.resolve(response({ path: 'late-vae' }));
    await choice;
  }
});

test('refreshFilePicker rescans current picker, preserves filter, guards concurrency, and clears feedback on close', async () => {
  const calls = [];
  const second = deferred();
  const app = application(url => {
    calls.push(url);
    if (calls.length === 1) {
      return Promise.resolve(response({
        files: [
          { name: 'alpha_ds', path: './train/alpha_ds', images: 3, captioned: 3 },
          { name: 'beta_ds', path: './train/beta_ds', images: 5, captioned: 2 },
        ],
      }));
    }
    return second.promise;
  });

  app.form = { train_data_dir: './train/alpha_ds' };
  await app.builtinFilePicker('train_data_dir', 'file-folder');
  app._pickerFilter = 'ds';
  assert.equal(app.filteredPickerFiles.length, 2);

  const refreshing = app.refreshFilePicker();
  assert.equal(app._pickerLoading, true);
  assert.equal(app.pickerRefreshFeedback, true);
  // Concurrent click while loading is ignored
  assert.equal(app.refreshFilePicker(), undefined);
  assert.equal(calls.length, 2);

  second.resolve(response({
    files: [
      { name: 'alpha_ds', path: './train/alpha_ds', images: 4, captioned: 4 },
      { name: 'beta_ds', path: './train/beta_ds', images: 5, captioned: 2 },
      { name: 'gamma_ds', path: './train/gamma_ds', images: 10, captioned: 10 },
    ],
  }));
  await refreshing;

  assert.equal(app._pickerLoading, false);
  assert.equal(app._pickerFilter, 'ds');
  assert.deepEqual(Array.from(app.filteredPickerFiles, f => f.name), ['alpha_ds', 'beta_ds', 'gamma_ds']);
  assert.equal(app.filteredPickerFiles[0].images, 4);

  app.closeFilePickerModal();
  assert.equal(app.pickerRefreshFeedback, false);
  assert.equal(app._pickerRefreshFeedbackTimer, null);
});
