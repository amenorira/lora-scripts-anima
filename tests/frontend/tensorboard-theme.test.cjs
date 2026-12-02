const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const path = require('node:path');
const {execFileSync} = require('node:child_process');
const {ROOT, readRepo} = require('./helpers.cjs');

const themeSource = readRepo('frontend/tensorboard/theme.js');
// Exercise the exact native-store bridge shipped in the installed TB bundle.
const bridge = execFileSync(path.join(ROOT, 'venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python'),
  ['-B', '-X', 'utf8', '-c', [
    'from tools.runtime_paths import configure_test_paths',
    'configure_test_paths()',
    'from backend.tensorboard.theme import patch_theme_bridge, _REPLACEMENT',
    'from tensorboard import assets',
    'from zipfile import ZipFile',
    'with assets.get_default_assets_zip_provider()() as f, ZipFile(f) as z:',
    '    bundle = patch_theme_bridge(z.read("index.js")).decode()',
    'assert _REPLACEMENT in bundle',
    'print(_REPLACEMENT)',
  ].join('\n')], {cwd: ROOT, encoding: 'utf8', timeout: 30000});

function harness({theme = 'light', standalone = false, crossOrigin = false} = {}) {
  const listeners = new Map(), properties = new Map(), observers = [], actions = [];
  const root = {dataset: {}, style: {
    setProperty: (k, v) => properties.set(k, v), removeProperty: k => properties.delete(k),
  }};
  const source = {getAttribute: () => theme};
  const context = vm.createContext({
    console, Event, queueMicrotask,
    document: {documentElement: root, body: {classList: {toggle: (_, dark) => { context.bodyDark = dark; }}}},
    addEventListener(name, fn) { if (!listeners.has(name)) listeners.set(name, new Set()); listeners.get(name).add(fn); },
    removeEventListener(name, fn) { listeners.get(name)?.delete(fn); },
    dispatchEvent(event) { for (const fn of listeners.get(event.type) || []) fn(event); },
    MutationObserver: class {
      constructor(fn) { this.fn = fn; observers.push(this); }
      observe(target, options) { assert.equal(target, source); assert.deepEqual(Array.from(options.attributeFilter), ['data-theme']); this.active = true; }
      disconnect() { this.active = false; }
    },
    tl: 'native-theme-selector', jE: x => x,
  });
  context.window = context;
  context.parent = standalone ? context : {
    get document() { if (crossOrigin) throw new Error('cross-origin'); return {documentElement: source}; },
    getComputedStyle: () => ({getPropertyValue: token => `${theme}:${token}`}),
  };
  let current = false, subscriber = null;
  const nativeStore = {
    select(selector) {
      assert.equal(selector, 'native-theme-selector');
      return {subscribe(fn) { subscriber = fn; fn(current); return {unsubscribe() { subscriber = null; }}; }};
    },
    dispatch(action) {
      actions.push(action.enableDarkMode);
      if (current !== action.enableDarkMode) { current = action.enableDarkMode; subscriber?.(current); }
    },
  };
  vm.runInContext(themeSource, context);
  const NativeTheme = vm.runInContext(`(${bridge})`, context);
  const native = new NativeTheme(nativeStore);
  return {context, root, properties, observers, actions, native, nativeStore,
    change(next) { theme = next; observers.filter(o => o.active).forEach(o => o.fn()); },
  };
}

test('embedded TB follows light, dark and Comfy themes through its native store without reload', async () => {
  const h = harness({theme: 'comfy'});
  assert.equal(h.context.bodyDark, true);
  assert.equal(h.root.dataset.animaTheme, 'comfy');
  assert.equal(h.properties.get('--anima-theme-header-bg'), 'comfy:--bg-sidebar');
  h.change('light');
  assert.equal(h.context.bodyDark, false);
  assert.equal(h.root.style.colorScheme, 'light');
  h.change('dark');
  assert.equal(h.context.bodyDark, true);
  assert.equal(h.properties.get('--anima-theme-header-accent'), 'dark:--accent');
  // A late TB settings hydration must not undo the embedding app's theme.
  h.nativeStore.dispatch({enableDarkMode: false});
  await new Promise(setImmediate);
  assert.equal(h.context.bodyDark, true);
  h.change('light'); // Same resolved value emitted by the trainer's auto mode.
  assert.equal(h.context.bodyDark, false);
  h.context.dispatchEvent(new Event('pagehide'));
  assert.equal(h.observers[0].active, false);
  h.change('comfy');
  assert.equal(h.context.bodyDark, false);
  h.context.dispatchEvent({type: 'pageshow', persisted: true});
  assert.equal(h.context.bodyDark, true);
  h.native.ngOnDestroy();
  const count = h.actions.length;
  h.change('light');
  assert.equal(h.actions.length, count, 'destroyed native bridge removes its listener');
});

test('standalone and cross-origin TB retain native theme controls', () => {
  for (const options of [{standalone: true}, {crossOrigin: true}]) {
    const h = harness(options);
    assert.equal(h.root.dataset.animaTheme, undefined);
    assert.equal(h.observers.length, 0);
    assert.equal(h.actions.length, 0);
    h.nativeStore.dispatch({enableDarkMode: true});
    assert.equal(h.context.bodyDark, true);
    h.nativeStore.dispatch({enableDarkMode: false});
    assert.equal(h.context.bodyDark, false);
    h.native.ngOnDestroy();
  }
});
