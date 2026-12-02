const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend } = require('./helpers.cjs');

function setup() {
  let now = 0;
  let nextTimer = 0;
  const timers = new Map();
  class Element {
    constructor(tagName = '') { this.tagName = tagName; this.className = ''; this.children = []; this.listeners = {}; this.classList = { add() {} }; }
    appendChild(child) { this.children.push(child); child.parent = this; }
    append(...children) { children.forEach(child => this.appendChild(child)); }
    addEventListener(name, callback) { this.listeners[name] = callback; }
    setAttribute() {}
    contains(element) { return this === element || this.children.some(child => child.contains(element)); }
    remove() { this.removed = true; }
    dispatch(name, event = {}) { this.listeners[name](event); }
  }
  const container = new Element('div');
  const context = loadFrontend(['shared/notifications'], {
    window: { AnimaUI: {}, matchMedia: () => ({ matches: true }) },
    document: { createElement: tagName => new Element(tagName), activeElement: null },
    getComputedStyle: () => ({ getPropertyValue: () => '' }),
    Date: { now: () => now },
    setTimeout: (callback, delay) => { const id = ++nextTimer; timers.set(id, { callback, at: now + delay }); return id; },
    clearTimeout: id => timers.delete(id),
  });
  const advance = duration => {
    now += duration;
    for (const [id, timer] of timers) {
      if (timer.at <= now) { timers.delete(id); timer.callback(); }
    }
  };
  return { center: context.window.AnimaUI.createNotifications(container, key => key), advance };
}

test('error notifications expire after eight seconds, pausing while hovered or focused', () => {
  const { center, advance } = setup();
  const node = center.show('No source images found', 'error');
  advance(3000);
  node.dispatch('mouseenter');
  advance(10000);
  assert.equal(node.removed, undefined);
  node.dispatch('mouseleave');
  advance(2000);
  node.dispatch('focusin');
  advance(10000);
  assert.equal(node.removed, undefined);
  node.dispatch('focusout', { relatedTarget: null });
  advance(2999);
  assert.equal(node.removed, undefined);
  advance(1);
  assert.equal(node.removed, true);
});

test('explicit persistence and duration remain available', () => {
  const { center, advance } = setup();
  const persistent = center.show('Persistent', 'error', { persistent: true, key: 'persistent' });
  const timed = center.show('Timed', 'error', { duration: 100 });
  advance(100);
  assert.equal(timed.removed, true);
  advance(10000);
  assert.equal(persistent.removed, undefined);
  center.dismiss('persistent');
  assert.equal(persistent.removed, true);
});

test('toasts use distinct SVG icons, omit copy button, and mark multiline or detailed states', () => {
  const { center } = setup();
  const findAll = (root, predicate, out = []) => {
    for (const child of root.children) {
      if (predicate(child)) out.push(child);
      findAll(child, predicate, out);
    }
    return out;
  };
  const saved = center.show('Saved');
  assert.equal(saved.className, 'toast');
  assert.equal(findAll(saved, node => node.className.includes('toast-copy')).length, 0);
  const closeBtn = findAll(saved, node => node.className.includes('toast-close'))[0];
  assert.ok(closeBtn && closeBtn.className.includes('btn-icon') && closeBtn.innerHTML.includes('<svg'));

  const warning = center.show('Check setting', 'warning');
  const error = center.show('Failed', 'error');
  assert.equal(findAll(error, node => node.className.includes('toast-copy')).length, 0);
  const warnIcon = findAll(warning, node => node.className === 'toast-symbol')[0].innerHTML;
  const errIcon = findAll(error, node => node.className === 'toast-symbol')[0].innerHTML;
  assert.ok(warnIcon.includes('<svg') && errIcon.includes('<svg'));
  assert.notEqual(warnIcon, errIcon);

  const multiline = center.show('Line 1\nLine 2');
  assert.equal(multiline.className, 'toast is-multiline');

  const detailed = center.show('Failed', 'error', { details: 'Traceback...' });
  assert.equal(detailed.className, 'toast error is-multiline has-details');
  assert.equal(findAll(detailed, node => node.className === 'toast-details').length, 1);
  assert.equal(findAll(detailed, node => node.className.includes('toast-copy')).length, 0);
});

test('pre-mounted live regions announce status and alert messages cleanly across container moves', () => {
  class Element {
    constructor(id = '') { this.id = id; this.className = ''; this.children = []; this.listeners = {}; this.classList = { add() {} }; this.textContent = ''; }
    appendChild(child) { this.children.push(child); child.parent = this; child.parentElement = this; }
    append(...children) { children.forEach(child => this.appendChild(child)); }
    addEventListener(name, callback) { this.listeners[name] = callback; }
    setAttribute() {}
    contains(element) { return this === element || this.children.some(child => child.contains(element)); }
    querySelector(sel) {
      const id = sel.startsWith('#') ? sel.slice(1) : '';
      return this.children.find(child => child.id === id) || null;
    }
    remove() { this.removed = true; }
  }
  const container = new Element('toastContainer');
  const statusLive = new Element('toastLiveStatus');
  const alertLive = new Element('toastLiveAlert');
  container.append(statusLive, alertLive);
  const body = new Element('body');
  const dialog = new Element('dialog');
  let activeDialog = null;
  body.appendChild(container);
  const rafQueue = [];
  const context = loadFrontend(['shared/notifications'], {
    window: {
      AnimaUI: { topDialog: () => activeDialog },
      matchMedia: () => ({ matches: true }),
    },
    document: {
      body,
      createElement: () => new Element(),
      getElementById: id => ({ toastContainer: container, toastLiveStatus: statusLive, toastLiveAlert: alertLive }[id] || null),
      activeElement: null,
    },
    getComputedStyle: () => ({ getPropertyValue: () => '' }),
    requestAnimationFrame: fn => rafQueue.push(fn),
    Date: { now: () => 0 },
    setTimeout: () => 1,
    clearTimeout: () => {},
  });
  const flushRaf = () => { while (rafQueue.length) rafQueue.shift()(); };

  context.window.AnimaUI.notify('Saved', '', {}, k => k);
  assert.equal(statusLive.textContent, '');
  flushRaf();
  assert.equal(statusLive.textContent, 'Saved');
  assert.equal(alertLive.textContent, '');

  context.window.AnimaUI.notify('Request failed', 'error', {}, k => k);
  flushRaf();
  assert.equal(statusLive.textContent, '');
  assert.equal(alertLive.textContent, 'Request failed');

  activeDialog = dialog;
  context.window.AnimaUI.placeNotifications();
  assert.equal(container.parentElement, dialog);
  assert.equal(statusLive.textContent, '');
  assert.equal(alertLive.textContent, '');
});
