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

test('single global outside-click handler respects opt-in popups, runs animated animaSelect.close(), and actionMenu.close() early-exits', () => {
  const docListeners = [];
  const winListeners = [];
  const alpineInit = [];
  const factories = {};
  const document = {
    activeElement: null,
    addEventListener(type, fn, capture) {
      if (type === 'alpine:init') alpineInit.push(fn);
      else docListeners.push({ type, fn, capture: !!capture });
    },
    getElementById: () => null,
    querySelector: () => null,
    querySelectorAll: () => [],
  };
  const windowObj = {
    innerWidth: 1280,
    innerHeight: 800,
    matchMedia: () => ({ matches: false }),
    addEventListener(type, fn, capture) { winListeners.push({ op: 'add', type, fn, capture: !!capture }); },
    removeEventListener(type, fn, capture) { winListeners.push({ op: 'remove', type, fn, capture: !!capture }); },
  };
  const context = loadFrontend(['shared/utils', 'shared/ui-interactions', 'shared/anima-select'], {
    document,
    window: windowObj,
    Alpine: { data(name, factory) { factories[name] = factory; }, directive() {} },
    getComputedStyle: () => ({
      opacity: '1',
      transform: 'none',
      getPropertyValue: name => (name === '--duration-menu-exit' ? '150' : name === '--ease-out' ? 'ease-out' : '.99'),
    }),
    setTimeout,
    clearTimeout,
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
    console,
  });
  alpineInit.forEach(fn => fn());

  const bubbleClickListeners = docListeners.filter(l => l.type === 'click' && !l.capture);
  assert.equal(bubbleClickListeners.length, 1, 'registers exactly one bubble-phase document click handler');
  const dispatchOutsideClick = target => bubbleClickListeners[0].fn({ target });

  // 1. Two-arg popup (e.g. monitor right-click context menu) must NOT be closed by global click handler,
  //    but dismissPopups() still dismisses it.
  let contextMenuDismissed = 0;
  const contextMenuEl = { contains: () => false };
  context.window.AnimaUI.registerPopup(contextMenuEl, () => { contextMenuDismissed++; });
  dispatchOutsideClick({ isConnected: true });
  assert.equal(contextMenuDismissed, 0, 'two-arg popup without onOutsideClick is untouched by global click');

  // 2. animaSelect registers dismiss() for forced teardown and animated close() for outside clicks.
  let animateCalls = 0;
  let lastAnimation = null;
  const menuEl = {
    inert: false,
    animate(frames, opts) {
      animateCalls++;
      lastAnimation = { frames, opts, onfinish: null, cancel() {} };
      return lastAnimation;
    },
  };
  const triggerEl = {
    attrs: {},
    setAttribute(k, v) { this.attrs[k] = v; },
    removeAttribute(k) { delete this.attrs[k]; },
    closest: () => null,
  };
  const insideNode = { isConnected: true };
  const selectRoot = {
    closest: () => null,
    contains: node => node === insideNode || node === triggerEl || node === menuEl,
    querySelector: sel => (sel.includes('menu') ? menuEl : triggerEl),
  };
  const select = factories.animaSelect({ options: [{ v: 'a', l: 'Alpha' }] }, 'a');
  select.$el = selectRoot;
  select.$refs = {};
  select.$nextTick = () => {};
  select.show();
  assert.equal(select.open, true);

  // Clicking inside the select keeps it open.
  dispatchOutsideClick(insideNode);
  assert.equal(select.open, true);
  assert.equal(animateCalls, 0);

  // Clicking a disconnected target is ignored.
  dispatchOutsideClick({ isConnected: false });
  assert.equal(select.open, true);
  assert.equal(animateCalls, 0);

  // Clicking outside triggers animated close() (NOT instant dismiss()).
  dispatchOutsideClick({ isConnected: true });
  assert.equal(animateCalls, 1, 'outside click invokes animated close()');
  assert.equal(select.open, true, 'open remains true until exit animation finishes');
  assert.equal(menuEl.inert, true);
  lastAnimation.onfinish();
  assert.equal(select.open, false);

  // dismissPopups() still invokes instant dismiss() on the two-arg context menu.
  context.window.AnimaUI.dismissPopups();
  assert.equal(contextMenuDismissed, 1);

  // 3. actionMenu registers outside-click close(false) and early-exits when already closed.
  const menu = factories.actionMenu();
  const actionTrigger = { disabled: false, isConnected: true, closest: () => null, focus() {} };
  const actionRoot = {
    contains: node => node === actionTrigger,
    closest: () => null,
  };
  menu.$el = actionRoot;
  menu.$refs = { trigger: actionTrigger, menu: null };
  menu.$nextTick = () => {};
  menu.init();

  // Calling close() while already closed performs no removeEventListener or unregisterPopup work.
  let unregisterCalls = 0;
  const origUnregister = context.window.AnimaUI.unregisterPopup;
  context.window.AnimaUI.unregisterPopup = el => { unregisterCalls++; origUnregister(el); };
  winListeners.length = 0;
  menu.close(false);
  assert.equal(unregisterCalls, 0, 'closed actionMenu.close() early-exits before unregisterPopup');
  assert.equal(winListeners.length, 0, 'closed actionMenu.close() early-exits before removeEventListener');

  // Opening and clicking outside closes the actionMenu.
  menu.show();
  assert.equal(menu.open, true);
  dispatchOutsideClick({ isConnected: true });
  assert.equal(menu.open, false);
  assert.equal(unregisterCalls, 1);
});

test('animaSelect cleans up on cancelled exit animation and selects last option on ArrowUp with no active index', () => {
  let activeAnim = null;
  let capturedMenu = null;
  let factory = null;
  const listeners = {};
  loadFrontend(['shared/anima-select'], {
    window: {
      matchMedia: () => ({ matches: false }),
      getComputedStyle: () => ({ opacity: '1', transform: 'none', getPropertyValue: () => '' }),
      AnimaUI: { unregisterPopup() {}, settleDialog() {}, registerPopup() {} },
    },
    Alpine: { data: (name, fn) => { if (name === 'animaSelect') factory = fn; } },
    document: { activeElement: null, addEventListener: (ev, cb) => { listeners[ev] = cb; } },
    getComputedStyle: () => ({ opacity: '1', transform: 'none', getPropertyValue: () => '' }),
    requestAnimationFrame: () => 1,
    cancelAnimationFrame() {},
  });
  listeners['alpine:init']();
  const sel = factory({ options: [{ v: 'a', l: 'A' }, { v: 'b', l: 'B' }, { v: 'c', l: 'C' }] }, '');
  capturedMenu = {
    inert: false,
    animate() {
      activeAnim = { onfinish: null, oncancel: null, cancel() { this.oncancel?.(); } };
      return activeAnim;
    },
  };
  sel._rootElement = {
    querySelector: s => (s.includes('menu') ? capturedMenu : { setAttribute() {}, focus() {} }),
  };
  sel.open = true;
  sel.close();
  assert.equal(sel.open, true);
  activeAnim.oncancel();
  assert.equal(sel.open, false);
  assert.equal(sel._closeAnimation, null);

  sel.open = true;
  sel.activeIndex = -1;
  sel.positioned = false;
  sel.onKeydown({
    key: 'ArrowUp',
    isComposing: false,
    target: { disabled: false, closest: s => s.includes('trigger') },
    preventDefault() {},
    stopPropagation() {},
  });
  assert.equal(sel.activeIndex, 2);
});

test('previewSelectHtml validates binding expressions and blocks template injection', () => {
  const { window } = loadFrontend(['shared/utils', 'shared/anima-select'], {
    window: { Alpine: { data() {} } },
    document: { addEventListener() {} },
  });
  const validZeroArg = window.previewSelectHtml([{ value: 'a', label: 'A' }], 'a', 'lbl', 'id', 'mode', '_sampleLossOptions()');
  assert.match(validZeroArg, /\$watch\('mode'/);
  assert.match(validZeroArg, /\$watch\('_sampleLossOptions\(\)'/);
  const injected = window.previewSelectHtml([{ value: 'a', label: 'A' }], 'a', 'lbl', 'id', "x');alert(1);//", 'bad(1)');
  assert.doesNotMatch(injected, /\$watch\(/);
  assert.doesNotMatch(injected, /alert\(1\)/);
});
