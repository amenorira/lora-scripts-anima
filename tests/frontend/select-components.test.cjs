const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend } = require('./helpers.cjs');

function runtime() {
  let initialize;
  const factories = {};
  const context = loadFrontend(['shared/utils', 'shared/anima-select'], {
    document: { addEventListener(name, callback) { if (name === 'alpine:init') initialize = callback; } },
    window: {
      AnimaUI: { settleDialog() {}, registerPopup() {}, unregisterPopup() {} },
      matchMedia: () => ({ matches: true }),
    },
    Alpine: { data(name, factory) { factories[name] = factory; } },
    console,
  });
  initialize();
  return { context, factories };
}

test('menu anchors land on device pixels at fractional display scales', () => {
  const { context: { window } } = runtime();
  window.innerHeight = 900;
  const menu = { style: {} };
  for (const dpr of [1, 1.25, 1.5, 1.75, 2]) {
    window.devicePixelRatio = dpr;
    for (const upward of [false, true]) {
      window.AnimaMenu.place(menu, { top: 101, bottom: 133 }, 17, upward);
      assert.equal(parseFloat(menu.style.left), Math.round(17 * dpr) / dpr);
      assert.equal(parseFloat(upward ? menu.style.bottom : menu.style.top), Math.round((upward ? 803 : 137) * dpr) / dpr);
      assert.equal(upward ? menu.style.top : menu.style.bottom, 'auto');
    }
  }
});

test('preview select shares selection behavior while retaining its event and typeahead', () => {
  const { factories } = runtime();
  const select = factories.previewSelect([
    { value: 'one', label: 'Alpha', count: 2 },
    { value: 'two', label: 'Beta', family: 'Group' },
  ], 'one');
  const events = [], trigger = { focus() {}, closest: () => true };
  select.$el = { querySelector: () => trigger };
  select.$nextTick = callback => callback();
  select.$dispatch = (name, value) => events.push([name, value]);
  select._syncOptionA11y = () => {};
  const key = value => select.onKeydown({ key: value, target: trigger, preventDefault() {}, stopPropagation() {} });

  assert.equal(select.selected.label, 'Alpha');
  key('b');
  assert.equal(select.open, true);
  assert.equal(select.active, 1);
  key('Enter');
  assert.equal(select.value, 'two');
  assert.equal(select.open, false);
  assert.deepEqual(events, [['preview-select', 'two']]);

  select.options = [{ value: 'three', label: 'Gamma' }];
  assert.equal(select.flatOptions[0].v, 'three');
  assert.equal(select.selected.label, 'Gamma');
  select.choose(0);
  assert.deepEqual(events.at(-1), ['preview-select', 'three']);
});

test('opening a large preview select resolves its options only once', () => {
  const { factories } = runtime();
  const options = Array.from({ length: 1000 }, (_, index) => ({ value: index, label: `Option ${index}` }));
  const select = factories.previewSelect(options, 999);
  let reads = 0;
  Object.defineProperty(select, 'options', { get() { reads++; return options; } });
  select.$el = {};
  select.$nextTick = () => {};

  select.show();
  assert.equal(select.active, 999);
  assert.equal(reads, 1);
});

test('standard animaSelect supports typeahead, hasGroups, and localized badge translation', () => {
  const { factories } = runtime();
  const select = factories.animaSelect({
    groups: [
      {
        label: 'Group A',
        options: [
          { v: 'adamw8bit', l: 'AdamW8bit', disabled: true, badges: [{ textKey: 'selectBadge.unavailable', tone: '' }] },
          { v: 'adamw', l: 'AdamW', badges: [] },
        ],
      },
      {
        label: 'Group B',
        options: [
          { v: 'muon', l: 'Muon', badges: [{ textKey: 'selectBadge.tuneLr', tone: 'warn' }] },
        ],
      },
    ],
  }, 'adamw');
  select.locale = 'zh-CN';
  select.localeRevision = 0;
  select.t = key => ({ 'selectBadge.unavailable': '不可用', 'selectBadge.tuneLr': '需调 LR' }[key] || key);
  const events = [], trigger = { focus() {}, closest: () => true };
  select.$el = { querySelector: () => trigger };
  select.$refs = {};
  select.$nextTick = cb => cb();
  select.$dispatch = (name, value) => events.push([name, value]);
  select._syncOptionA11y = () => {};
  const key = value => select.onKeydown({ key: value, target: trigger, preventDefault() {}, stopPropagation() {} });

  assert.equal(select.hasGroups, true);
  assert.equal(select.flatOptions[2].badges[0].text, '需调 LR');

  // Typing 'm' jumps to Muon while skipping disabled items
  key('m');
  assert.equal(select.open, true);
  assert.equal(select.activeIndex, 2);
  key('Enter');
  assert.equal(select.value, 'muon');
  assert.equal(events.at(-1)[0], 'anima-select-change');
  assert.equal(events.at(-1)[1].value, 'muon');

  // Locale change updates badge text without losing selection
  select.locale = 'en-US';
  select.t = key => ({ 'selectBadge.unavailable': 'Unavailable', 'selectBadge.tuneLr': 'Tune LR' }[key] || key);
  assert.equal(select.flatOptions[2].badges[0].text, 'Tune LR');

  // Flat select reports hasGroups = false
  const flatSelect = factories.animaSelect({ options: [{ v: 'a', l: 'Alpha' }] }, 'a');
  assert.equal(flatSelect.hasGroups, false);
});

test('trainingFieldRenderer attaches static and dynamic select badges', () => {
  const ctx = loadFrontend(['training/field-renderer'], {
    window: {},
    document: {},
    console,
  });
  const renderer = Object.create(ctx.window.trainingFieldRenderer);
  renderer.form = { model_train_type: 'anima-lora' };
  renderer.t = key => key;
  renderer._envComponentState = comp => ({
    flash_attn: { installed: false, canInstall: true },
    xformers: { installed: true, canInstall: true },
    triton: { installed: false, canInstall: false },
  }[comp]);

  const sig = list => Array.from(list, b => `${b.textKey}:${b.tone}`);

  const optBadges = renderer._resolveSelectBadges('optimizer_type', 'vendor.automagic_optimizer.integration.Automagic4', '');
  assert.deepEqual(sig(optBadges), ['selectBadge.experimental:warn']);

  const pagedBadges = renderer._resolveSelectBadges('optimizer_type', 'bitsandbytes.optim.PagedAdamW8bit', '');
  assert.deepEqual(sig(pagedBadges), ['selectBadge.offloadRam:ok']);

  const weightBadges = renderer._resolveSelectBadges('weighting_scheme', 'logit_normal', '');
  assert.deepEqual(sig(weightBadges), ['selectBadge.samplingDist:accent', 'selectBadge.sigmaOnly:warn']);

  const flashNotInstalled = renderer._resolveSelectBadges('attn_mode', 'flash', '');
  assert.deepEqual(sig(flashNotInstalled), ['selectBadge.notInstalled:warn']);

  const xformersInstalled = renderer._resolveSelectBadges('attn_mode', 'xformers', '');
  assert.deepEqual(sig(xformersInstalled), ['selectBadge.installed:ok']);

  const disabledFallback = renderer._resolveSelectBadges('adamw_fused', 'true', 'conflict');
  assert.deepEqual(sig(disabledFallback), ['selectBadge.unavailable:']);

  const compileNoGraph = renderer._resolveSelectBadges('compile_mode', 'max-autotune-no-cudagraphs', '');
  assert.deepEqual(sig(compileNoGraph), ['selectBadge.slowCompile:warn']);

  const foreachTrue = renderer._resolveSelectBadges('foreach', 'true', '');
  assert.deepEqual(sig(foreachTrue), ['selectBadge.higherPeakVram:warn']);

  const convrotInt8 = renderer._resolveSelectBadges('convrot_int8_bwd', 'int8', '');
  assert.deepEqual(sig(convrotInt8), ['selectBadge.quantNoise:warn', 'selectBadge.requiresTriton:warn']);

  const convrotInt8Disabled = renderer._resolveSelectBadges('convrot_int8_bwd', 'int8', 'missing triton');
  assert.deepEqual(sig(convrotInt8Disabled), ['selectBadge.requiresTriton:']);

  const inductorNeedsTriton = renderer._resolveSelectBadges('compile_backend', 'inductor', '');
  assert.deepEqual(sig(inductorNeedsTriton), ['selectBadge.requiresTriton:warn']);

  const inductorUnsupported = renderer._resolveSelectBadges('compile_backend', 'inductor', 'unsupported');
  assert.deepEqual(sig(inductorUnsupported), ['selectBadge.requiresTriton:']);

  const rendererWithTriton = Object.create(renderer);
  rendererWithTriton._envComponentState = comp => comp === 'triton' ? { installed: true, canInstall: true } : null;
  assert.deepEqual(sig(rendererWithTriton._resolveSelectBadges('convrot_int8_bwd', 'int8', '')), ['selectBadge.quantNoise:warn']);
  assert.deepEqual(sig(rendererWithTriton._resolveSelectBadges('compile_backend', 'inductor', '')), []);

  assert.deepEqual(sig(renderer._resolveSelectBadges('preview_sampler', 'heun', '')), ['selectBadge.secondOrder2x:warn']);
  assert.deepEqual(sig(renderer._resolveSelectBadges('preview_sampler', 'euler_a', '')), []);
  assert.deepEqual(sig(renderer._resolveSelectBadges('sample_sampler', 'dpm_2', '')), ['selectBadge.secondOrder2x:warn']);
  assert.deepEqual(sig(renderer._resolveSelectBadges('sample_sampler', 'dpm_2_a', '')), ['selectBadge.secondOrder2x:warn']);
});

test('resourceBar renders compact anima-select GPU switcher when Alpine is available and falls back to native select otherwise', () => {
  const gpu = {
    index: 0,
    name: 'RTX 4090',
    gpus: [
      { index: 0, name: 'RTX 4090' },
      { index: 1, name: 'RTX 3090' },
    ],
  };
  const withAlpine = loadFrontend(['monitor/resource-bar'], { window: { Alpine: {} }, document: {}, console });
  const alpineHtml = withAlpine.window.resourceBar._gpuChip(gpu, k => k);
  assert.match(alpineHtml, /class="anima-select anima-select--compact m-gpu-select"/);
  assert.match(alpineHtml, /animaSelect\(/);

  const withoutAlpine = loadFrontend(['monitor/resource-bar'], { window: {}, document: {}, console });
  const nativeHtml = withoutAlpine.window.resourceBar._gpuChip(gpu, k => k);
  assert.match(nativeHtml, /<select class="m-gpu-select"/);
});

test('_syncOptionA11y centers off-screen selected option on initial open and clears sticky group header', () => {
  const { factories } = runtime();
  const select = factories.animaSelect({
    options: [
      { v: 'a', l: 'A' },
      { v: 'b', l: 'B' },
    ],
  }, 'b');
  select.activeIndex = 1;
  const trigger = { setAttribute() {}, removeAttribute() {} };
  const scroller = {
    scrollTop: 0,
    clientHeight: 400,
  };
  const makeOpt = (top, height) => ({
    id: '',
    setAttribute() {},
    classList: { toggle() {} },
    closest: () => ({ querySelector: () => ({ offsetHeight: 28 }) }),
    offsetTop: top,
    offsetHeight: height,
  });
  const optElements = [makeOpt(28, 60), makeOpt(520, 60)];
  const menu = {
    id: '',
    setAttribute() {},
    querySelector: sel => sel === '.anima-select-menu-scroll' ? scroller : null,
    querySelectorAll: () => optElements,
  };
  select.$el = {
    querySelector: sel => sel === '.anima-select-trigger' ? trigger : (sel === '.anima-select-menu' ? menu : null),
  };

  // The 28px group header leaves a visible midpoint of 214; the option center is 550.
  select._syncOptionA11y(true, { center: true });
  assert.equal(scroller.scrollTop, 336);

  // The user scrolls away and searches for the same item again.
  scroller.scrollTop = 500;
  select._syncOptionA11y();
  assert.equal(scroller.scrollTop, 492);
});

test('animaSelect remembers in-memory scroll position across reopens and resets when value changes externally', () => {
  const { context, factories } = runtime();
  context.window.innerWidth = 1280;
  context.window.innerHeight = 900;
  context.document.body = {};
  const select = factories.animaSelect({
    options: [
      { v: 'a', l: 'Alpha' },
      { v: 'b', l: 'Beta' },
      { v: 'c', l: 'Gamma' },
    ],
  }, 'a');

  let scroller = { scrollTop: 0, scrollHeight: 800, style: { maxHeight: '' } };
  const trigger = {
    parentElement: context.document.body,
    closest: () => true,
    setAttribute() {},
    removeAttribute() {},
    getBoundingClientRect: () => ({ top: 100, bottom: 132, left: 200, right: 420, width: 220, height: 32 }),
  };
  const menu = {
    id: '',
    style: {},
    scrollHeight: 800,
    setAttribute() {},
    querySelector: sel => sel === '.anima-select-menu-scroll' ? scroller : null,
    querySelectorAll: () => [],
  };
  select.$el = {
    querySelector: sel => sel === '.anima-select-trigger' ? trigger : (sel === '.anima-select-menu' ? menu : null),
  };
  select.$refs = {};
  select.$nextTick = () => {};
  select.$dispatch = () => {};

  const syncCalls = [];
  select._syncOptionA11y = (scroll = true, opts = {}) => { syncCalls.push([scroll, !!opts.center]); };

  // 1. First open centers the selected option
  select.show();
  select.positionMenu();
  assert.deepEqual(syncCalls.at(-1), [true, true]);

  // 2. User scrolls to 260 and closes without changing value -> reopen restores 260
  scroller.scrollTop = 260;
  select.close();
  assert.equal(select._savedScrollTop, 260);
  // Simulate x-if destroying and recreating the scroll element at scrollTop = 0
  scroller = { scrollTop: 0, scrollHeight: 800, style: { maxHeight: '' } };
  select.positioned = false;
  select.show();
  select.positionMenu();
  assert.equal(scroller.scrollTop, 260);
  assert.deepEqual(syncCalls.at(-1), [false, false]);

  // 3. User scrolls to 410 and selects 'b' -> reopen restores 410
  scroller.scrollTop = 410;
  select.select('b');
  scroller = { scrollTop: 0, scrollHeight: 800, style: { maxHeight: '' } };
  select.positioned = false;
  select.show();
  select.positionMenu();
  assert.equal(scroller.scrollTop, 410);
  assert.deepEqual(syncCalls.at(-1), [false, false]);

  // 4. Value changes externally (e.g. reset / config import) -> stale scroll ignored, re-centers
  select.close();
  select.value = 'c';
  scroller = { scrollTop: 0, scrollHeight: 800, style: { maxHeight: '' } };
  select.positioned = false;
  select.show();
  select.positionMenu();
  assert.equal(scroller.scrollTop, 0);
  assert.deepEqual(syncCalls.at(-1), [true, true]);

  // Alpine runs the open watcher after the key handler and mounts x-if before nextTick.
  const ticks = [];
  let watchOpen;
  select.$watch = (_, callback) => { watchOpen = callback; };
  select.$nextTick = callback => ticks.push(callback);
  context.window.addEventListener = context.window.removeEventListener = () => {};
  select.$el.addEventListener = () => {};
  select.init();
  const key = key => select.onKeydown({ key, target: trigger, preventDefault() {} });
  for (const [input, expected] of [['Home', 0], ['End', 2], ['ArrowDown', 2], ['ArrowUp', 2], ['Enter', 2], [' ', 2], ['b', 1], ['a', 0]]) {
    scroller.scrollTop = 320;
    select.close();
    watchOpen(false);
    syncCalls.length = 0;
    key(input);
    assert.equal(select.open, true);
    watchOpen(true);
    scroller = { scrollTop: 0, scrollHeight: 800, style: { maxHeight: '' } };
    while (ticks.length) ticks.shift()();
    assert.equal(select.activeIndex, expected, input);
    assert.equal(scroller.scrollTop, 0, input);
    assert.deepEqual(syncCalls, [[true, true]], input);
  }
  key('Enter');
  assert.equal(select.value, 'a');
});
