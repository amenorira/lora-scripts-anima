const test = require('node:test');
const assert = require('node:assert/strict');
const {loadFrontend, composeMixins} = require('./helpers.cjs');

function navigation({reduced = false, scrollHeight = 12700} = {}) {
  let now = 0, frameId = 0, position = 0;
  const frames = new Map(), listeners = new Map();
  const scroller = {
    scrollHeight, clientHeight: 700,
    get scrollTop() { return position; },
    set scrollTop(value) { position = Math.max(0, Math.min(scrollHeight - this.clientHeight, value)); },
    getBoundingClientRect: () => ({top: 40}),
    addEventListener(type, callback) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(callback);
    },
    removeEventListener(type, callback) { listeners.get(type)?.delete(callback); },
  };
  const cards = ['model', 'network', 'preview'].map((key, index) => ({
    key, offset: [0, 1000, 10000][index],
    getBoundingClientRect() { return {top: 56 + this.offset - scroller.scrollTop}; },
    getAttribute() { return this.key; },
  }));
  const {window} = loadFrontend(['training/sections'], {
    window: {matchMedia: () => ({matches: reduced})},
    document: {
      querySelector: selector => selector === '.main-content' ? scroller
        : cards.find(card => selector.includes(`data-section="${card.key}"`)),
      querySelectorAll: () => cards,
    },
    performance: {now: () => now},
    requestAnimationFrame(callback) { frames.set(++frameId, callback); return frameId; },
    cancelAnimationFrame(id) { frames.delete(id); },
  });
  const app = composeMixins(window.trainingSections, {
    _sectionCollapsed: {}, activeSection: 'model', escapeAttr: value => value,
  });
  const step = elapsed => {
    now += elapsed;
    const pending = [...frames.values()];
    frames.clear();
    pending.forEach(callback => callback(now));
  };
  const input = type => [...(listeners.get(type) || [])].forEach(callback => callback());
  const listenerCount = () => [...listeners.values()].reduce((count, set) => count + set.size, 0);
  return {app, scroller, cards, frames, step, input, listenerCount};
}

test('manual interaction and leaving the training route cancel a jump', () => {
  for (const type of ['wheel', 'touchstart', 'pointerdown', 'keydown', 'route']) {
    const {app, scroller, step, input, frames, listenerCount} = navigation();
    app.scrollToSection('preview');
    step(64);
    if (type === 'route') app.stopSectionScroll();
    else input(type);
    scroller.scrollTop += 80;
    const stoppedAt = scroller.scrollTop;
    step(300);
    assert.equal(scroller.scrollTop, stoppedAt, type);
    assert.equal(frames.size, 0, type);
    assert.equal(listenerCount(), 0, type);
  }
});

test('training scroll position restores by visible anchor when layout above changes across reload', () => {
  const storage = new Map();
  let position = 0;
  let anchorTopOffset = 900;
  const scroller = {
    scrollHeight: 4000,
    clientHeight: 700,
    get scrollTop() { return position; },
    set scrollTop(value) { position = Math.max(0, Math.min(this.scrollHeight - this.clientHeight, value)); },
    getBoundingClientRect: () => ({ top: 40 }),
  };
  const fieldRow = {
    isConnected: true,
    dataset: { fieldRow: 'max_train_epochs' },
    classList: { contains: () => false },
    closest: () => null,
    matches: () => false,
    getClientRects: () => [{}],
    getBoundingClientRect: () => ({ top: 40 + anchorTopOffset - scroller.scrollTop, bottom: 100 + anchorTopOffset - scroller.scrollTop, height: 60 }),
  };
  const formRoot = {
    querySelectorAll: selector => (selector.includes('[data-field-row]') ? [fieldRow] : []),
    querySelector: () => null,
  };
  const createApp = (trainType = 'anima-lora') => {
    const { window } = loadFrontend(['training/sections'], {
      window: { matchMedia: () => ({ matches: false }) },
      sessionStorage: {
        getItem: key => (storage.has(key) ? storage.get(key) : null),
        setItem: (key, value) => storage.set(key, String(value)),
      },
      document: {
        getElementById: id => (id === 'mainContent' ? scroller : id === 'trainFormContent' ? formRoot : null),
        querySelector: selector => (selector === '.main-content' ? scroller : null),
        querySelectorAll: () => [],
      },
    });
    return composeMixins(window.trainingSections, {
      currentRoute: 'train-basic',
      _trainFormMountedRoute: 'train-basic',
      _activeTrainType: trainType,
      _routeScrollPositions: {},
      form: { model_train_type: trainType },
      $nextTick: cb => cb(),
    });
  };

  scroller.scrollTop = 860;
  createApp('anima-lora')._saveTrainingScrollPosition('train-basic');

  // On reload before async panels above expand, the field sits 140px higher; anchor lands directly on it.
  scroller.scrollTop = 0;
  anchorTopOffset = 760;
  const reloaded = createApp('anima-lora');
  reloaded._restoreTrainingScrollPosition('train-basic', 'anima-lora');
  assert.equal(scroller.scrollTop, 720);
  assert.equal(reloaded._routeScrollPositions['train-basic'], 720);

  scroller.scrollTop = 0;
  createApp('sdxl-lora')._restoreTrainingScrollPosition('train-basic', 'sdxl-lora');
  assert.equal(scroller.scrollTop, 0);
});

test('section scroll debounces sessionStorage anchor saves and stopSectionScroll clears pending save', () => {
  const writes = [];
  const timers = new Map();
  const frames = [];
  const listeners = new Map();
  let nextTimer = 0;
  const scroller = {
    scrollHeight: 3000,
    clientHeight: 600,
    scrollTop: 0,
    getBoundingClientRect: () => ({ top: 40 }),
    addEventListener(type, cb) { listeners.set(type, cb); },
    removeEventListener(type, cb) { if (listeners.get(type) === cb) listeners.delete(type); },
  };
  const fieldRow = {
    isConnected: true,
    dataset: { fieldRow: 'learning_rate' },
    classList: { contains: () => false },
    closest: () => null,
    matches: () => false,
    getClientRects: () => [{}],
    getBoundingClientRect: () => ({ top: 200, bottom: 260, height: 60 }),
  };
  const formRoot = { querySelectorAll: () => [fieldRow] };
  const { window } = loadFrontend(['training/sections'], {
    window: { matchMedia: () => ({ matches: false }) },
    sessionStorage: {
      setItem: (key, value) => writes.push([key, JSON.parse(value)]),
      getItem: () => null,
    },
    document: {
      getElementById: id => (id === 'mainContent' ? scroller : id === 'trainFormContent' ? formRoot : null),
      querySelector: sel => (sel === '.main-content' ? scroller : null),
      querySelectorAll: () => [],
    },
    setTimeout(cb, delay) { const id = ++nextTimer; timers.set(id, { cb, delay }); return id; },
    clearTimeout(id) { timers.delete(id); },
    requestAnimationFrame(cb) { frames.push(cb); return frames.length; },
    cancelAnimationFrame() {},
  });
  const app = composeMixins(window.trainingSections, {
    currentRoute: 'train-basic',
    _trainFormMountedRoute: 'train-basic',
    _activeTrainType: 'anima-lora',
    form: { model_train_type: 'anima-lora' },
  });

  app._bindSectionScroll();
  // Rapid scrolls across multiple animation frames must coalesce into one debounced save.
  scroller.scrollTop = 120;
  listeners.get('scroll')();
  frames.shift()();
  scroller.scrollTop = 340;
  listeners.get('scroll')();
  frames.shift()();
  assert.equal(writes.length, 0, 'scroll frames do not write sessionStorage synchronously');
  assert.equal(timers.size, 1, 'only one debounced scroll save timer is active');
  const [{ cb, delay }] = timers.values();
  assert.ok(delay >= 150 && delay <= 200, `expected 150-200ms debounce, got ${delay}`);
  timers.clear();
  cb();
  assert.equal(writes.length, 1);
  assert.equal(writes[0][1].scrollTop, 340);

  // Leaving the page cancels a pending debounced scroll save so no stale write occurs.
  scroller.scrollTop = 620;
  listeners.get('scroll')();
  frames.shift()();
  assert.equal(timers.size, 1);
  app.stopSectionScroll();
  assert.equal(timers.size, 0, 'stopSectionScroll clears pending debounced save timer');
  assert.equal(listeners.size, 0, 'stopSectionScroll unbinds scroll listener');

  // Direct synchronous _saveTrainingScrollPosition still works immediately and clears any pending timer.
  app._scheduleSaveTrainingScrollPosition('train-basic');
  assert.equal(timers.size, 1);
  app._saveTrainingScrollPosition('train-basic');
  assert.equal(timers.size, 0);
  assert.equal(writes.length, 2);
  assert.equal(writes[1][1].scrollTop, 620);
});
