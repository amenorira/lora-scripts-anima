const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend } = require('./helpers.cjs');

function makeCanvasStub() {
  const listeners = new Map();
  const calls = [];
  const ctx = {
    fillStyle: '',
    font: '',
    textAlign: '',
    textBaseline: '',
    letterSpacing: '',
    clearRect(...args) { calls.push(['clearRect', ...args]); },
    fillText(...args) { calls.push(['fillText', ...args]); },
    drawImage(...args) { calls.push(['drawImage', ...args]); },
    measureText(text) {
      const match = /(\d+)px/.exec(this.font);
      const size = match ? Number(match[1]) : 48;
      return {
        width: text.length * size * 0.56,
        actualBoundingBoxAscent: size * 0.72,
        actualBoundingBoxDescent: size * 0.14,
      };
    },
  };
  return {
    width: 0,
    height: 0,
    calls,
    ctx,
    getContext(kind) { return kind === '2d' ? ctx : null; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 720, height: 120 }; },
    addEventListener(type, fn) { listeners.set(type, fn); },
    removeEventListener(type) { listeners.delete(type); },
    dispatch(type, event) { const fn = listeners.get(type); if (fn) fn(event); },
  };
}

function makeHarness({ reducedMotion = false } = {}) {
  const canvas = makeCanvasStub();
  const offscreen = makeCanvasStub();
  const attrs = new Map();
  let reduced = reducedMotion;
  let reducedListener = null;
  let themeCallback = null;
  let nextRafId = 1;
  const rafQueue = new Map();

  const host = {
    querySelector(sel) {
      if (sel === '.home-hero-title') return { textContent: 'lora-scripts-anima' };
      if (sel === '.home-hero-canvas') return canvas;
      return null;
    },
    getBoundingClientRect() { return { left: 0, top: 0, width: 720, height: 120 }; },
    setAttribute(k, v) { attrs.set(k, v); },
    getAttribute(k) { return attrs.get(k) ?? null; },
    removeAttribute(k) { attrs.delete(k); },
  };

  let inkColor = 'rgb(209, 228, 250)';
  const { window } = loadFrontend('app/home-wordmark', {
    window: {
      devicePixelRatio: 1,
      matchMedia() {
        return {
          get matches() { return reduced; },
          addEventListener(_, fn) { reducedListener = fn; },
          removeEventListener() { reducedListener = null; },
        };
      },
      getComputedStyle() { return { color: inkColor }; },
      addEventListener() {},
      removeEventListener() {},
    },
    document: {
      readyState: 'complete',
      hidden: false,
      documentElement: {},
      querySelector(sel) { return sel === '[data-home-wordmark]' ? host : null; },
      createElement(tag) { assert.equal(tag, 'canvas'); return offscreen; },
      addEventListener() {},
      removeEventListener() {},
    },
    requestAnimationFrame(fn) {
      const id = nextRafId++;
      rafQueue.set(id, fn);
      return id;
    },
    cancelAnimationFrame(id) {
      rafQueue.delete(id);
    },
    ResizeObserver: class {
      observe() {}
      disconnect() {}
    },
    MutationObserver: class {
      constructor(cb) { themeCallback = cb; }
      observe() {}
      disconnect() {}
    },
  });

  function flushFrames(max = 200) {
    let count = 0;
    while (rafQueue.size > 0 && count < max) {
      const entries = [...rafQueue.entries()];
      rafQueue.clear();
      for (const [, fn] of entries) fn();
      count++;
    }
    return count;
  }

  return {
    window,
    host,
    canvas,
    offscreen,
    rafQueue,
    flushFrames,
    setInk(c) { inkColor = c; },
    triggerTheme() { if (themeCallback) themeCallback(); },
    setReducedMotion(val) { reduced = val; if (reducedListener) reducedListener(); },
  };
}

test('home wordmark activates canvas, displaces on pointer move, and settles to idle', () => {
  const h = makeHarness();
  h.flushFrames(5);

  assert.equal(h.host.getAttribute('data-canvas-active'), 'true');
  assert.ok(h.offscreen.calls.some(([op, text]) => op === 'fillText' && text === 'lora-scripts-anima'));
  assert.equal(h.rafQueue.size, 0, 'idle wordmark must not keep a rAF loop running');

  h.canvas.dispatch('pointermove', { clientX: 200, clientY: 60 });
  h.canvas.dispatch('pointermove', { clientX: 240, clientY: 64 });
  assert.ok(h.rafQueue.size > 0, 'pointer sweep should start the tile spring-back loop');

  const frames = h.flushFrames(200);
  assert.ok(frames > 1 && frames < 150, `expected bounded settle frames, got ${frames}`);
  assert.equal(h.rafQueue.size, 0, 'rAF loop must stop automatically once tiles settle');
});

test('home wordmark respects prefers-reduced-motion and theme switches', () => {
  const h = makeHarness({ reducedMotion: true });
  h.flushFrames(5);

  assert.equal(h.host.getAttribute('data-canvas-active'), null);
  h.canvas.dispatch('pointermove', { clientX: 100, clientY: 50 });
  h.canvas.dispatch('pointermove', { clientX: 160, clientY: 50 });
  assert.equal(h.rafQueue.size, 0);

  // Turning reduced-motion off activates canvas and theme change re-stamps ink color.
  h.setReducedMotion(false);
  h.flushFrames(5);
  assert.equal(h.host.getAttribute('data-canvas-active'), 'true');

  h.setInk('rgb(30, 45, 69)');
  h.triggerTheme();
  h.flushFrames(5);
  assert.equal(h.offscreen.ctx.fillStyle, 'rgb(30, 45, 69)');
});
