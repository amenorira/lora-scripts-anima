const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFrontend } = require('./helpers.cjs');

function createTarget() {
  const listeners = new Map();
  return {
    addEventListener(type, fn, opts) {
      const list = listeners.get(type) || [];
      list.push({ fn, once: !!(opts && opts.once) });
      listeners.set(type, list);
    },
    removeEventListener(type, fn) {
      const list = listeners.get(type);
      if (!list) return;
      listeners.set(type, list.filter((entry) => entry.fn !== fn));
    },
    dispatch(type, event = {}) {
      const list = (listeners.get(type) || []).slice();
      for (const entry of list) {
        if (entry.once) this.removeEventListener(type, entry.fn);
        entry.fn(event);
      }
    },
    listenerCount(type) {
      return (listeners.get(type) || []).length;
    },
  };
}

function createMockContext({ rect = { left: 0, top: 0, width: 0, height: 0 }, reducedMotion = false } = {}) {
  let currentRect = { ...rect };
  let nextRafId = 1;
  const rafQueue = new Map();
  let drawCalls = [];
  let fillTextCalls = 0;

  function createCtx() {
    return {
      fillStyle: '#000000',
      textAlign: 'left',
      textBaseline: 'alphabetic',
      letterSpacing: '0px',
      font: '',
      clearRect() {},
      measureText(label) {
        return {
          width: label.length * 10,
          actualBoundingBoxAscent: 24,
          actualBoundingBoxDescent: 6,
        };
      },
      fillText() {
        fillTextCalls += 1;
      },
      drawImage(...args) {
        drawCalls.push(args);
      },
    };
  }

  const hostEvents = createTarget();
  const docEvents = createTarget();
  const fontEvents = createTarget();
  const attrs = new Map();

  const titleEl = { textContent: 'lora-scripts-anima' };
  const canvas = {
    width: 0,
    height: 0,
    getContext() { return createCtx(); },
    getBoundingClientRect() { return { ...currentRect }; },
  };
  const host = {
    dataset: { align: 'left' },
    querySelector(sel) {
      if (sel === '.home-hero-title') return titleEl;
      if (sel === '.home-hero-canvas') return canvas;
      return null;
    },
    getBoundingClientRect() { return { ...currentRect }; },
    getAttribute(name) { return attrs.has(name) ? attrs.get(name) : null; },
    setAttribute(name, value) { attrs.set(name, String(value)); },
    removeAttribute(name) { attrs.delete(name); },
    addEventListener: hostEvents.addEventListener.bind(hostEvents),
    removeEventListener: hostEvents.removeEventListener.bind(hostEvents),
    dispatch: hostEvents.dispatch.bind(hostEvents),
  };

  let intersectionCb = null;
  let resizeCb = null;
  let mutationCb = null;

  class IntersectionObserver {
    constructor(cb) { intersectionCb = cb; }
    observe() {}
    disconnect() { intersectionCb = null; }
  }
  class ResizeObserver {
    constructor(cb) { resizeCb = cb; }
    observe() {}
    disconnect() { resizeCb = null; }
  }
  class MutationObserver {
    constructor(cb) { mutationCb = cb; }
    observe() {}
    disconnect() { mutationCb = null; }
  }

  const documentElement = {};
  const document = {
    readyState: 'interactive',
    hidden: false,
    documentElement,
    fonts: {
      ready: Promise.resolve(),
      addEventListener: fontEvents.addEventListener.bind(fontEvents),
      removeEventListener: fontEvents.removeEventListener.bind(fontEvents),
    },
    querySelector(sel) { return sel === '[data-home-wordmark]' ? host : null; },
    createElement(tag) {
      if (tag === 'canvas') return { width: 0, height: 0, getContext: () => createCtx() };
      return {};
    },
    addEventListener: docEvents.addEventListener.bind(docEvents),
    removeEventListener: docEvents.removeEventListener.bind(docEvents),
  };

  const windowObj = {
    devicePixelRatio: 1,
    matchMedia() {
      return {
        matches: reducedMotion,
        addEventListener() {},
        removeEventListener() {},
      };
    },
    getComputedStyle() {
      return { color: '#eaecef', textAlign: 'left' };
    },
    addEventListener() {},
    removeEventListener() {},
  };

  const context = vm.createContext({
    window: windowObj,
    document,
    Float32Array,
    Math,
    IntersectionObserver,
    ResizeObserver,
    MutationObserver,
    requestAnimationFrame(fn) {
      const id = nextRafId++;
      rafQueue.set(id, fn);
      return id;
    },
    cancelAnimationFrame(id) {
      rafQueue.delete(id);
    },
  });

  vm.runInContext(readFrontend('app/home-wordmark'), context, { filename: 'home-wordmark.js' });

  function flushRaf() {
    const batch = Array.from(rafQueue.entries());
    rafQueue.clear();
    for (const [, fn] of batch) fn();
  }

  return {
    window: windowObj,
    document,
    host,
    docEvents,
    fontEvents,
    setRect(next) { currentRect = { ...next }; },
    flushRaf,
    get rafCount() { return rafQueue.size; },
    get drawCalls() { return drawCalls; },
    resetDrawCalls() { drawCalls = []; },
    get fillTextCalls() { return fillTextCalls; },
    fireIntersection(entries) { intersectionCb && intersectionCb(entries); },
    fireResize() { resizeCb && resizeCb(); },
    fireMutation() { mutationCb && mutationCb([]); },
  };
}

test('activates canvas once layout becomes visible after x-cloak via refresh()', () => {
  const env = createMockContext({ rect: { left: 0, top: 0, width: 0, height: 0 } });
  // Initial stamp while x-cloak hides .route-home bails out cleanly.
  env.flushRaf();
  assert.equal(env.host.getAttribute('data-canvas-active'), null);

  // Once .route-home becomes visible, route entry refresh() activates the canvas.
  env.setRect({ left: 20, top: 28, width: 360, height: 40 });
  env.window.initHomeWordmark().refresh();
  env.flushRaf();

  assert.equal(env.host.getAttribute('data-canvas-active'), 'true');
  assert.ok(env.fillTextCalls >= 1);
});

test('hover displacement still works after batched [false, true] or stale IntersectionObserver on startup', () => {
  const env = createMockContext({ rect: { left: 0, top: 0, width: 0, height: 0 } });
  env.flushRaf();

  // Simulate x-cloak removal coalescing [false, true] in a single IntersectionObserver batch.
  env.setRect({ left: 100, top: 28, width: 360, height: 40 });
  env.fireIntersection([{ isIntersecting: false }, { isIntersecting: true }]);
  env.flushRaf();
  assert.equal(env.host.getAttribute('data-canvas-active'), 'true');

  // Even if a stale false arrived right before hover, pointer movement over host must still animate.
  env.fireIntersection([{ isIntersecting: false }]);
  env.resetDrawCalls();
  env.host.dispatch('pointerenter', { clientX: 120, clientY: 48 });
  env.host.dispatch('pointermove', { clientX: 210, clientY: 48 });

  assert.ok(env.rafCount > 0, 'pointer move should schedule tile-displacement animation frame');
  env.flushRaf();
  assert.ok(env.drawCalls.some((args) => args.length === 9), 'tick should draw displaced tile slices');
});

test('hovering host self-heals when startup missed observer stamp', () => {
  const env = createMockContext({ rect: { left: 0, top: 0, width: 0, height: 0 } });
  env.flushRaf();
  assert.equal(env.host.getAttribute('data-canvas-active'), null);

  // Layout becomes visible without ResizeObserver or alpine:initialized firing.
  env.setRect({ left: 50, top: 20, width: 360, height: 40 });
  env.host.dispatch('pointerenter', { clientX: 70, clientY: 40 });
  assert.equal(env.host.getAttribute('data-canvas-active'), 'true');

  env.host.dispatch('pointermove', { clientX: 160, clientY: 40 });
  assert.ok(env.rafCount > 0);
});

test('respects prefers-reduced-motion and never activates canvas on hover', () => {
  const env = createMockContext({ rect: { left: 0, top: 0, width: 360, height: 40 }, reducedMotion: true });
  env.flushRaf();
  assert.equal(env.host.getAttribute('data-canvas-active'), null);

  env.host.dispatch('pointerenter', { clientX: 40, clientY: 20 });
  env.host.dispatch('pointermove', { clientX: 120, clientY: 20 });
  assert.equal(env.host.getAttribute('data-canvas-active'), null);
  assert.equal(env.rafCount, 0);
});
