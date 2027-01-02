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
  const files = ['alpha', 'beta', 'zeta'].map(name => ({ name, path: './train/' + name }));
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
  assert.equal(app._pickerSelectedPath, files[1].path);
  app._pickerMkdirName = 'zeta';
  await app.pickerSubmitMkdir();
  assert.equal(app._pickerIndex, 2);
  assert.equal(app._pickerSelectedPath, files[2].path);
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

test('built-in browser drills into folders on double-click, folds history runs in output_dir, and fills async stats', async () => {
  const calls = [];
  let statsCalls = 0;
  const statsDeferred = deferred();
  const app = application(async (url, opts) => {
    calls.push({ url, method: (opts && opts.method) || 'GET' });
    if (url.startsWith('/api/fs/list') && url.includes('nonexistent_dir')) {
      return response({ exists: false, current_path: './nonexistent_dir', entries: [] });
    }
    if (url.startsWith('/api/fs/list') && url.includes('path=.%2Foutput')) {
      return response({
        exists: true,
        current_path: './output',
        parent_path: '.',
        breadcrumbs: [{ label: 'output', path: './output' }],
        can_mkdir: true,
        entries: [
          { name: 'commissions', path: './output/commissions', type: 'dir', mtime: 200, is_run_dir: false },
          { name: 'run_20261231_120000_abcdef01', path: './output/run_20261231_120000_abcdef01', type: 'dir', mtime: 300, is_run_dir: true },
        ],
        roots: {
          project_roots: [
            { key: 'models', path: './models', real_path: '/repo/models', exists: true },
            { key: 'train', path: './train', real_path: '/repo/train', exists: true },
            { key: 'output', path: './output', real_path: '/repo/output', exists: true },
            { key: 'config', path: './config', real_path: '/repo/config', exists: true },
          ],
          external_roots: [{ id: 'D:/', label: 'D:/', path: 'D:/' }],
        },
      });
    }
    if (url.startsWith('/api/fs/list') && url.includes('path=.%2Ftrain%2Fchars')) {
      return response({
        exists: true,
        current_path: './train/chars',
        parent_path: './train',
        breadcrumbs: [{ label: 'train', path: './train' }, { label: 'chars', path: './train/chars' }],
        can_mkdir: true,
        entries: [{ name: '10_asuka', path: './train/chars/10_asuka', type: 'dir', mtime: 100, is_subset: true }],
      });
    }
    if (url.startsWith('/api/fs/list') && url.includes('path=.%2Ftrain')) {
      return response({
        exists: true,
        current_path: './train',
        parent_path: '.',
        breadcrumbs: [{ label: 'train', path: './train' }],
        can_mkdir: true,
        entries: [{ name: 'chars', path: './train/chars', type: 'dir', mtime: 100 }],
      });
    }
    if (url === '/api/fs/dir_stats') {
      statsCalls++;
      if (statsCalls === 2) return statsDeferred.promise;
      return response({ stats: { './train/chars': { images: 42, captioned: 40, subsets: 1 } } });
    }
    return response({ exists: true, entries: [] });
  });

  app.form = { output_dir: './output' };
  app.setField = (k, v) => { app.form[k] = v; };

  // 1) output_dir 即使传入 file-folder 也正确识别为 output-dir，左侧不展示 config，历史 run 默认折叠
  await app.builtinFilePicker('output_dir', 'file-folder');
  assert.equal(app._pickerKind, 'output-dir');
  assert.deepEqual(Array.from(app.pickerSidebarRoots(), r => r.label), ['output']);
  assert.deepEqual(Array.from(app.pickerPrimaryEntries(), e => e.name), ['commissions']);
  assert.equal(app.pickerHistoryEntries().length, 1);
  assert.equal(app.pickerEffectiveSelection().path, './output');

  // 选中历史 run 时给出防套娃警告；收起折叠区后底部不再沿用隐藏历史目录
  app._pickerShowHistoryRuns = true;
  app.pickerSelectRow(app.pickerHistoryEntries()[0]);
  assert.equal(app.pickerEffectiveSelection().isHistoryRun, true);
  app._pickerShowHistoryRuns = false;
  assert.equal(app.pickerEffectiveSelection().path, './output');
  assert.equal(app.pickerEffectiveSelection().isHistoryRun, false);

  // 嵌套外部根仅高亮最长前缀（如用户目录与 C:/ 不双高亮）
  app._pickerExternalRoots = [
    { id: 'C:/Users/lou', label: 'lou', path: 'C:/Users/lou' },
    { id: 'C:/', label: 'C:/', path: 'C:/' },
  ];
  app._pickerBrowsePath = 'C:/Users/lou/Desktop';
  assert.equal(app.pickerIsExternalActive('C:/Users/lou'), true);
  assert.equal(app.pickerIsExternalActive('C:/'), false);

  // 加载期间 Ctrl+Enter 不得提交
  app._pickerLoading = true;
  app.pickerConfirmSelection();
  assert.equal(app.showFilePickerModalFlag, true);
  app._pickerLoading = false;

  // 行内新建展开时 Escape 只关闭新建输入而非整个弹窗
  app._pickerSubMode = 'mkdir';
  let escStopped = false;
  app.pickerHandleKeydown({ key: 'Escape', preventDefault() {}, stopPropagation() { escStopped = true; } });
  assert.equal(escStopped, true);
  assert.equal(app._pickerSubMode, 'idle');
  assert.equal(app.showFilePickerModalFlag, true);

  // 手输不存在的路径时弹出错误 toast，留在当前目录且不清空列表、不破坏历史栈，且强制 recursive=false
  const toasts = [];
  app.toast = (msg, level) => toasts.push({ msg, level });
  app._pickerBrowsePath = './output';
  app._pickerRecursive = true;
  const prevFilesCount = app._pickerFiles.length;
  const prevBackLen = app._pickerBackStack.length;
  app._pickerPathDraft = './nonexistent_dir';
  await app.pickerCommitEditPath();
  assert.equal(calls[calls.length - 1].url.includes('recursive=false'), true);
  assert.equal(app._pickerBrowsePath, './output');
  assert.equal(app._pickerFiles.length, prevFilesCount);
  assert.equal(app._pickerBackStack.length, prevBackLen);
  assert.equal(app._pickerError, '');
  assert.equal(toasts.length, 1);
  assert.equal(toasts[0].level, 'error');
  app._pickerRecursive = false;

  // loading / mkdirBusy 期间禁止进入路径编辑与并发导航
  app._pickerLoading = true;
  app.pickerStartEditPath();
  assert.equal(app._pickerSubMode, 'idle');
  app._pickerLoading = false;
  app._pickerMkdirBusy = true;
  app.pickerStartEditPath();
  assert.equal(app._pickerSubMode, 'idle');
  assert.equal(app.pickerNavigate('./train'), undefined);
  app._pickerMkdirBusy = false;

  // state-dir 切到普通目录时不出现空「进度与体积」列
  app._pickerKind = 'state-dir';
  app._pickerBrowsePath = '__SMART_STATES__';
  assert.equal(app.pickerMetaColMode(), 'wide');
  assert.ok(app.pickerMetaColumnTitle());
  app._pickerBrowsePath = './output';
  assert.equal(app.pickerMetaColMode(), 'none');
  assert.equal(app.pickerMetaColumnTitle(), '');

  // 2) 数据集目录双击进入而不关闭弹窗，同时异步补齐统计数据
  await app.builtinFilePicker('train_data_dir', 'file-folder');
  assert.equal(app._pickerKind, 'train-dir');
  assert.deepEqual(Array.from(app.pickerSidebarRoots(), r => r.label), ['train']);
  const dirEntry = app.pickerPrimaryEntries()[0];
  // 单击选中（再次单击保持选中避免双击闪烁），点空白回到当前目录
  app.pickerSelectRow(dirEntry);
  assert.equal(app._pickerSelectedPath, './train/chars');
  app.pickerSelectRow(dirEntry);
  assert.equal(app._pickerSelectedPath, './train/chars');
  app.pickerClearSelectionOnBlank({ target: 'list', currentTarget: 'list' });
  assert.equal(app._pickerSelectedPath, '');
  // 双击目录进入子目录，弹窗保持打开
  await app.pickerActivateRow(dirEntry);
  assert.equal(app.showFilePickerModalFlag, true);
  assert.equal(app._pickerBrowsePath, './train/chars');

  statsDeferred.resolve(response({ stats: { './train/chars/10_asuka': { images: 42, captioned: 40, subsets: 0 } } }));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app._pickerFiles[0].images, 42);
  assert.equal(app._pickerFiles[0].captioned, 40);

  // 数据集按图片数（meta）排序在目录 size_bytes === 0 时正常工作
  app._pickerFiles = [
    { name: 'a_small', path: './train/chars/a_small', type: 'dir', size_bytes: 0, images: 10 },
    { name: 'b_large', path: './train/chars/b_large', type: 'dir', size_bytes: 0, images: 120 },
  ];
  app.pickerToggleSort('meta');
  assert.deepEqual(Array.from(app.filteredPickerFiles, f => f.name), ['b_large', 'a_small']);

  // Backspace 在空搜索框中也可返回上一级；切换目录会清空旧筛选词
  app._pickerFilter = 'asuka';
  app._pickerSelectedPath = '';
  // 筛选无匹配时按 Enter 不误提交父目录
  app._pickerFilter = 'nonexistent';
  app.pickerHandleKeydown({ key: 'Enter', target: { tagName: 'INPUT', id: 'pickerFilterInput' }, preventDefault() {} });
  assert.equal(app.showFilePickerModalFlag, true);
  app._pickerFilter = '';

  let prevented = false;
  await app.pickerHandleKeydown({ key: 'Backspace', target: { tagName: 'INPUT', id: 'pickerFilterInput' }, preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.equal(app._pickerBrowsePath, './train');

  // IME 组合输入按 Enter 不触发导航或确认
  let enterPrevented = false;
  app.pickerHandleKeydown({ key: 'Enter', isComposing: true, target: { tagName: 'INPUT' }, preventDefault() { enterPrevented = true; } });
  assert.equal(enterPrevented, false);

  // 纯函数层：Windows 盘符根与 POSIX 根边界路径解析
  const { window: modelWin } = loadFrontend(['file-picker/model'], { window: {} });
  assert.equal(modelWin.filePickerModel.parentDirOf('C:/a.safetensors'), 'C:/');
  assert.equal(modelWin.filePickerModel.parentDirOf('/a.safetensors'), '/');
  assert.equal(modelWin.filePickerModel.initialBrowsePath('train-dir', 'D:/'), 'D:/');
  assert.equal(modelWin.filePickerModel.formatTitle('选择{field}', 'Anima 训练底模'), '选择 Anima 训练底模');
  assert.equal(modelWin.filePickerModel.formatTitle('选择{field}', '输出目录'), '选择输出目录');
});

test('x-path-label shares one ResizeObserver and batches DOM reads and writes across fields', () => {
  let initAlpine;
  let directiveHandler;
  const observers = [];
  const log = [];
  const frames = [];
  class MockResizeObserver {
    constructor(cb) {
      this.cb = cb;
      this.targets = new Set();
      observers.push(this);
    }
    observe(target) { this.targets.add(target); }
    unobserve(target) { this.targets.delete(target); }
    disconnect() { this.targets.clear(); }
  }
  const { window } = loadFrontend(['shared/utils', 'training/field-renderer'], {
    window: {},
    document: { addEventListener(type, cb) { if (type === 'alpine:init') initAlpine = cb; } },
    Alpine: { directive(name, fn) { if (name === 'path-label') directiveHandler = fn; } },
    ResizeObserver: MockResizeObserver,
    requestAnimationFrame(cb) { frames.push(cb); return frames.length; },
    cancelAnimationFrame() {},
    getComputedStyle: () => ({ paddingLeft: '10px', fontSize: '13px' }),
  });
  initAlpine();

  const makeField = (name, path) => {
    const tail = {
      set textContent(v) { this._text = v; log.push(`write:text:${name}`); },
      get textContent() { return this._text; },
    };
    const input = {
      value: path,
      clientLeft: 1,
      get clientWidth() { log.push(`read:clientWidth:${name}`); return 150; },
      get scrollWidth() { log.push(`read:scrollWidth:${name}`); return 240; },
      classList: {
        toggle(cls, on) { input.truncated = on; log.push(`write:class:${name}`); },
        contains: () => !!input.truncated,
      },
      style: {
        removeProperty(prop) { delete this[prop]; log.push(`write:clearTail:${name}`); },
        setProperty(prop, val) { this[prop] = val; log.push(`write:setTail:${name}`); },
      },
      addEventListener() {},
      removeEventListener() {},
    };
    const label = {
      previousElementSibling: input,
      firstElementChild: tail,
      get offsetLeft() { log.push(`read:offsetLeft:${name}`); return 60; },
      get offsetWidth() { log.push(`read:offsetWidth:${name}`); return 84; },
    };
    return { input, label, tail };
  };

  const f1 = makeField('a', 'D:\\models\\alpha-model-v1.safetensors');
  const f2 = makeField('b', 'D:\\datasets\\beta\\train');
  const cleanups = [];
  directiveHandler(f1.label, { expression: 'form.a', modifiers: [] }, {
    effect: fn => fn(),
    evaluate: () => f1.input.value,
    cleanup: fn => cleanups.push(fn),
  });
  directiveHandler(f2.label, { expression: 'form.b', modifiers: ['directory'] }, {
    effect: fn => fn(),
    evaluate: () => f2.input.value,
    cleanup: fn => cleanups.push(fn),
  });

  assert.equal(observers.length, 1, 'multiple x-path-label controls share one ResizeObserver');
  assert.equal(observers[0].targets.size, 2);
  assert.equal(frames.length, 1, 'multiple effect triggers coalesce into one rAF batch');

  // ResizeObserver callback flushes both entries in batched write -> read -> write -> read -> write order.
  log.length = 0;
  observers[0].cb([{ target: f1.input }, { target: f2.input }]);
  const firstReadIdx = log.findIndex(item => item.startsWith('read:clientWidth'));
  const lastClearIdx = log.findLastIndex(item => item.startsWith('write:clearTail'));
  const lastWidthReadIdx = log.findLastIndex(item => item.startsWith('read:scrollWidth'));
  const firstClassWriteIdx = log.findIndex(item => item.startsWith('write:class'));
  const lastTextWriteIdx = log.findLastIndex(item => item.startsWith('write:text'));
  const firstOffsetReadIdx = log.findIndex(item => item.startsWith('read:offsetLeft'));
  const lastOffsetReadIdx = log.findLastIndex(item => item.startsWith('read:offsetWidth'));
  const firstTailWriteIdx = log.findIndex(item => item.startsWith('write:setTail'));
  assert.ok(lastClearIdx < firstReadIdx, 'clears --path-tail for all items before reading widths');
  assert.ok(lastWidthReadIdx < firstClassWriteIdx, 'reads all clientWidth/scrollWidth before writing classes/text');
  assert.ok(lastTextWriteIdx < firstOffsetReadIdx, 'writes all textContent before reading offsetLeft/offsetWidth');
  assert.ok(lastOffsetReadIdx < firstTailWriteIdx, 'reads all offsetWidth before writing --path-tail');
  assert.equal(f1.input.style['--path-tail'], '84px');
  assert.equal(f2.input.style['--path-tail'], '84px');

  cleanups.forEach(fn => fn());
  assert.equal(observers[0].targets.size, 0, 'cleanup unobserves every input from shared ResizeObserver');
});

test('file picker filter matches subdirectory path', () => {
  const fp = loadFrontend(['file-picker/index']).window.trainingFilePicker;
  const fpApp = composeMixins(fp, {
    _pickerFilter: 'sdxl/',
    _pickerFiles: [
      { name: 'a.safetensors', path: 'models/sdxl/a.safetensors' },
      { name: 'b.safetensors', path: 'models/anima/b.safetensors' },
    ],
  });
  assert.deepEqual(Array.from(fpApp.filteredPickerFiles, f => f.name), ['a.safetensors']);
});
