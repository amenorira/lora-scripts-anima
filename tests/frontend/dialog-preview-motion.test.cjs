const test = require('node:test');
const assert = require('node:assert/strict');
const {loadFrontend, deferred} = require('./helpers.cjs');

function setup({preview = true, reduced = false, failModal = false} = {}) {
  const callbacks = new Map(), animations = [], events = [];
  const document = {activeElement: null, body: {}, addEventListener() {}, querySelector() {return null;}, getElementById() {return null;}};
  const opener = {id: 'opener', isConnected: true, disabled: false, getClientRects: () => [{}], focus() {document.activeElement = this;}};
  const autofocus = {disabled: false, getClientRects: () => [{}], focus() {document.activeElement = this;}};
  document.activeElement = opener;
  const animate = (target, frames, options) => {
    const pending = deferred();
    const animation = {target, frames, options, finished: pending.promise, cancelled: false,
      finish: pending.resolve, cancel() {this.cancelled = true; pending.reject(new Error('cancelled'));}};
    animations.push(animation);
    return animation;
  };
  const modal = {animate(frames, options) {if (failModal) throw new Error('animation unavailable'); return animate('modal', frames, options);}};
  const attrs = new Set();
  const element = {
    classList: {contains(name) {return preview && name === 'preview-lightbox';}},
    open: false, isConnected: true, inert: false, closeCount: 0,
    showModal() {this.open = true;}, close() {this.open = false; this.closeCount++;},
    querySelector(selector) {return selector === '.modal' ? modal : null;},
    querySelectorAll(selector) {return selector === '[data-dialog-autofocus]' ? [autofocus] : [];},
    contains(node) {return node === autofocus;}, getAnimations() {return [];},
    setAttribute(name) {attrs.add(name);}, removeAttribute(name) {attrs.delete(name);}, hasAttribute(name) {return attrs.has(name);},
    addEventListener(name, callback) {callbacks.set(name, callback);}, removeEventListener(name) {callbacks.delete(name);},
    dispatchEvent(event) {events.push(event.type); if (event.type === 'dialog-close') controller.setOpen(false);},
    animate(frames, options) {return animate('overlay', frames, options);},
  };
  const context = loadFrontend(['shared/ui-interactions'], {
    window: {matchMedia: () => ({matches: reduced})}, document,
    getComputedStyle(node) {
      return {opacity: node === element ? '.62' : '1', transform: 'matrix(.97, 0, 0, .97, 0, 0)',
        getPropertyValue(name) {return name === '--duration-dialog-exit' ? '150ms' : name === '--ease-out' ? 'ease-out' : '';}};
    },
    CustomEvent: class {constructor(type) {this.type = type;}},
  });
  const controller = context.window.AnimaUI.bindDialog(element, callback => callback());
  const emit = (name, values = {}) => callbacks.get(name)?.({preventDefault() {}, stopPropagation() {}, stopImmediatePropagation() {}, ...values});
  const nestedDialog = () => {
    const nestedAttrs = new Set();
    const nested = {...element, open: false, closeCount: 0,
      classList: {contains(name) {return name === 'modal-overlay';}},
      querySelectorAll() {return [];},
      setAttribute(name) {nestedAttrs.add(name);}, removeAttribute(name) {nestedAttrs.delete(name);}, hasAttribute(name) {return nestedAttrs.has(name);},
      addEventListener() {}, removeEventListener() {}, dispatchEvent() {},
    };
    return {element: nested, controller: context.window.AnimaUI.bindDialog(nested, callback => callback())};
  };
  return {controller, element, animations, events, document, opener, autofocus, emit, nestedDialog};
}

const tick = () => new Promise(resolve => setImmediate(resolve));

test('reopening during the exit cancels it without closing or restoring stale focus', async () => {
  const {controller, element, animations, events, document, autofocus} = setup();
  controller.setOpen(true);
  controller.setOpen(false);
  controller.setOpen(true);
  await tick();
  assert.equal(animations.every(animation => animation.cancelled), true);
  assert.equal(element.open, true);
  assert.equal(element.inert, false);
  assert.equal(element.closeCount, 0);
  assert.equal(element.hasAttribute('data-dialog-closing'), false);
  assert.deepEqual(events, []);
  assert.equal(document.activeElement, autofocus);
});

test('a backdrop click exits normally while a drag from inside cannot dismiss the dialog', async () => {
  const value = setup();
  value.controller.setOpen(true);
  let stopped = false;
  value.emit('pointerdown', {target: {}});
  value.emit('click', {target: value.element, stopImmediatePropagation() {stopped = true;}});
  assert.equal(stopped, true);
  assert.equal(value.element.open, true);
  stopped = false;
  value.emit('pointerdown', {target: value.element});
  value.emit('click', {target: value.element, stopImmediatePropagation() {stopped = true;}});
  assert.equal(stopped, false);
  // The existing @click.self handler closes the viewer after the capture guard.
  value.controller.setOpen(false);
  assert.equal(value.element.open, true);
  value.animations.forEach(animation => animation.finish());
  await tick();
  assert.equal(value.element.open, false);
});

function makeRect(left, top, width, height) {
  return {left, top, width, height, right: left + width, bottom: top + height};
}

function makeClassList(initial = []) {
  const set = new Set(initial);
  return {
    add(...names) {names.forEach(name => set.add(name));},
    remove(...names) {names.forEach(name => set.delete(name));},
    contains(name) {return set.has(name);},
    toggle(name, force) {
      const next = force === undefined ? !set.has(name) : !!force;
      if (next) set.add(name); else set.delete(name);
      return next;
    },
    [Symbol.iterator]() {return set.values();},
  };
}

function setupMorph({reduced = false, requestAnimationFrame} = {}) {
  const components = {};
  let initAlpine;
  const animations = [];
  const computedMap = new Map();
  const styleReads = new Map();
  const document = {
    activeElement: null, body: {},
    addEventListener(name, callback) {if (name === 'alpine:init') initAlpine = callback;},
    querySelector() {return null;}, getElementById() {return null;},
    querySelectorAll() {return [];},
    createElement(tag) {
      const attrs = new Set();
      const node = {
        tagName: String(tag).toUpperCase(),
        className: '',
        style: {},
        setAttribute(name) {attrs.add(name);},
        removeAttribute(name) {attrs.delete(name);},
        hasAttribute(name) {return attrs.has(name);},
        remove() {
          this.removed = true;
          const idx = this._parentArr?.indexOf(this) ?? -1;
          if (idx >= 0) this._parentArr.splice(idx, 1);
        },
      };
      node.animate = makeAnimator(node, () => (node.className === 'dialog-morph-fill' ? 'fill' : tag));
      return node;
    },
  };
  const context = loadFrontend(['shared/ui-interactions'], {
    window: {innerWidth: 1280, innerHeight: 800, matchMedia: () => ({matches: reduced})},
    Alpine: {data(name, factory) {components[name] = factory;}, directive() {}},
    clearTimeout,
    requestAnimationFrame,
    document,
    getComputedStyle(node) {
      styleReads.set(node, (styleReads.get(node) || 0) + 1);
      const custom = computedMap.get(node) || {};
      const props = custom.props || {};
      const visibility = node?.classList?.contains?.('dialog-morph-origin') ? 'hidden' : (custom.visibility ?? 'visible');
      return {
        transform: custom.transform ?? 'none',
        opacity: custom.opacity ?? '1',
        clipPath: custom.clipPath ?? 'none',
        inset: custom.inset ?? '0px',
        backgroundColor: custom.backgroundColor ?? 'rgb(32, 33, 33)',
        borderRadius: custom.borderRadius ?? '10px',
        borderColor: custom.borderColor ?? 'rgb(60, 61, 66)',
        borderWidth: custom.borderWidth ?? '1px',
        borderTopColor: custom.borderTopColor ?? 'rgb(60, 61, 66)',
        borderTopWidth: custom.borderTopWidth ?? '1px',
        color: custom.color ?? 'rgb(255, 255, 255)',
        font: custom.font ?? '13px Inter',
        letterSpacing: custom.letterSpacing ?? '0px',
        padding: custom.padding ?? '6px 12px',
        display: custom.display ?? 'inline-flex',
        gap: custom.gap ?? '6px',
        alignItems: custom.alignItems ?? 'center',
        justifyContent: custom.justifyContent ?? 'center',
        visibility,
        overflowX: custom.overflowX ?? 'visible',
        overflowY: custom.overflowY ?? 'visible',
        getPropertyValue(name) {return props[name] ?? '';},
      };
    },
    CustomEvent: class {constructor(type) {this.type = type;}},
  });

  const makeAnimator = (node, targetName, shouldFail = () => false) => (frames, options) => {
    const resolvedName = typeof targetName === 'function' ? targetName() : targetName;
    if (shouldFail()) throw new Error(`animate failed on ${resolvedName}`);
    const pending = deferred();
    const animation = {
      targetName: resolvedName, effect: {target: node}, frames: JSON.parse(JSON.stringify(frames)), options: {...options},
      playState: 'running', finished: pending.promise,
      cancelled: false, finishedCount: 0,
      pause() {this.playState = 'paused';},
      play() {this.playState = 'running';},
      finish() {this.playState = 'finished'; this.finishedCount++; pending.resolve();},
      cancel() {this.playState = 'idle'; this.cancelled = true; pending.reject(new Error('cancelled'));},
    };
    animations.push(animation);
    return animation;
  };

  const createOpener = ({id, rect, anchorRect, style = {}} = {}) => {
    let rectReads = 0;
    const anchor = anchorRect ? {
      classList: makeClassList(), isConnected: true, parentElement: document.body,
      getClientRects: () => [anchorRect],
      getBoundingClientRect: () => anchorRect,
    } : null;
    const opener = {
      id, classList: makeClassList(), isConnected: true, disabled: false, parentElement: document.body,
      get rectReads() {return rectReads;},
      anchor,
      querySelector(selector) {return selector === '[data-dialog-anchor]' ? anchor : null;},
      getClientRects: () => [rect],
      getBoundingClientRect: () => {rectReads++; return rect;},
      focus() {document.activeElement = this;},
      getAttribute() {return null;},
      cloneNode() {
        const attrs = new Set(['data-dialog-opens']);
        const copy = {
          classList: makeClassList(opener.classList),
          style: {},
          inert: false,
          querySelectorAll() {return [];},
          setAttribute(name) {attrs.add(name);},
          removeAttribute(name) {attrs.delete(name);},
          hasAttribute(name) {return attrs.has(name);},
          remove() {
            this.removed = true;
            const idx = this._parentArr?.indexOf(this) ?? -1;
            if (idx >= 0) this._parentArr.splice(idx, 1);
          },
        };
        copy.animate = makeAnimator(copy, 'copy');
        return copy;
      },
    };
    computedMap.set(opener, {
      backgroundColor: 'rgb(45, 45, 48)',
      borderRadius: '6px',
      borderTopColor: 'rgb(70, 70, 76)',
      borderTopWidth: '1px',
      ...style,
    });
    return opener;
  };

  const createDialog = ({
    morph = true, hero = false, scalePanel = false,
    modalRect = makeRect(300, 180, 600, 440),
    mediaRect = makeRect(200, 120, 400, 300),
    failTarget = null,
  } = {}) => {
    const attrs = new Set(scalePanel ? ['data-dialog-scale-panel'] : []);
    const events = [];
    const appended = [];
    const classList = makeClassList(morph ? ['modal-overlay', 'modal-overlay--morph'] : ['modal-overlay']);
    const element = {
      classList, open: false, isConnected: true, inert: false, closeCount: 0,
      showModal() {this.open = true;},
      close() {this.open = false; this.closeCount++;},
      setAttribute(name) {attrs.add(name);},
      removeAttribute(name) {attrs.delete(name);},
      hasAttribute(name) {return attrs.has(name);},
      addEventListener() {}, removeEventListener() {},
      dispatchEvent(event) {events.push(event.type);},
      getBoundingClientRect: () => makeRect(0, 0, 1280, 800),
      append(node) {node._parentArr = appended; appended.push(node);},
      getAnimations() {return [];},
    };
    const media = hero ? {getBoundingClientRect: () => mediaRect} : null;
    const surface = hero ? {} : null;
    const header = hero ? {} : null;
    const details = hero ? {} : null;
    const chrome = hero ? [surface, header, details] : [];
    const modal = {
      getBoundingClientRect: () => modalRect,
      closest(selector) {return selector === 'dialog[open]' && element.open ? element : null;},
      querySelector(selector) {
        if (selector === '[data-dialog-anchor="target"]') return media;
        if (selector === '.dialog-morph-surface') return surface;
        return null;
      },
      querySelectorAll(selector) {return selector === '[data-dialog-chrome]' ? chrome : [];},
      getAnimations() {return [];},
    };
    const autofocus = {
      disabled: false, getClientRects: () => [{}],
      focus() {document.activeElement = this;},
      closest(selector) {return selector === '.modal' ? modal : null;},
    };
    element.querySelector = selector => {
      if (selector === '.modal') return modal;
      if (selector === '[data-dialog-anchor="target"]') return media;
      return null;
    };
    element.querySelectorAll = selector => (selector === '[data-dialog-autofocus]' ? [autofocus] : []);
    element.contains = node => node === autofocus || node === modal || node === media;

    element.animate = makeAnimator(element, 'dialog', () => failTarget === 'dialog');
    modal.animate = makeAnimator(modal, 'modal', () => failTarget === 'modal');
    modal.children = ['header', 'body', 'footer'].map(name => {
      const node = {};
      node.animate = makeAnimator(node, name);
      return node;
    });
    if (media) media.animate = makeAnimator(media, 'media', () => failTarget === 'media');
    if (surface) surface.animate = makeAnimator(surface, 'surface', () => failTarget === 'surface');
    if (header) header.animate = makeAnimator(header, 'header', () => failTarget === 'header');
    if (details) details.animate = makeAnimator(details, 'details', () => failTarget === 'details');

    computedMap.set(element, {
      props: {
        '--duration-dialog-enter': '280ms',
        '--duration-dialog-exit': '240ms',
        '--ease-disclosure': 'cubic-bezier(.1, .78, .21, 1)',
      },
    });
    const controller = context.window.AnimaUI.bindDialog(element, callback => callback());
    return {element, modal, media, surface, header, details, autofocus, controller, events, appended};
  };

  initAlpine();
  return {AnimaUI: context.window.AnimaUI, document, animations, computedMap, styleReads, createOpener, createDialog, components};
}

test('mid-flight open-close-open interruption retargets both morph paths without premature close', async () => {
  // Button-to-modal container transform interruption
  const btnEnv = setupMorph();
  const btn = btnEnv.createOpener({id: 'btn', rect: makeRect(40, 20, 120, 32)});
  const btnDialog = btnEnv.createDialog();
  btnEnv.AnimaUI.setDialogOrigin(btnDialog.element, btn);
  btnDialog.controller.setOpen(true);

  const [fillEnterNode, copyEnterNode] = btnDialog.appended;
  btnEnv.computedMap.set(btnDialog.element, {
    props: {
      '--duration-dialog-enter': '280ms',
      '--duration-dialog-exit': '240ms',
      '--ease-disclosure': 'cubic-bezier(.1, .78, .21, 1)',
    },
    clipPath: 'inset(100px 750px 464px 170px round 8px)',
  });
  btnEnv.computedMap.set(fillEnterNode, {
    inset: '100px 750px 464px 170px',
    borderRadius: '8px',
    backgroundColor: 'rgb(38, 39, 40)',
    borderColor: 'rgb(65, 66, 71)',
  });
  btnEnv.computedMap.set(copyEnterNode, {opacity: '0.2'});
  btnEnv.computedMap.set(btnDialog.modal, {transform: 'matrix(0.6, 0, 0, 0.6, -250, -182)', opacity: '0.5'});
  btnDialog.controller.setOpen(false);
  assert.equal(btnEnv.animations.slice(0, 5).every(a => a.cancelled), true);
  assert.equal(fillEnterNode.removed, true);
  assert.equal(copyEnterNode.removed, true);
  assert.equal(btnDialog.element.open, true);
  assert.equal(btnDialog.element.closeCount, 0);

  const [fillExitNode, copyExitNode] = btnDialog.appended;
  const [btnClipExit, btnFillExit, btnModalTExit, btnCopyOExit, btnModalOExit] = btnEnv.animations.slice(5, 10);
  assert.equal(btnClipExit.frames[0].clipPath, 'inset(100px 750px 464px 170px round 8px)');
  assert.equal(btnFillExit.frames[0].inset, '100px 750px 464px 170px');
  assert.equal(btnModalTExit.frames[0].transform, 'matrix(0.6, 0, 0, 0.6, -250, -182)');
  assert.deepEqual(btnCopyOExit.frames, [{opacity: '0.2'}, {opacity: '0.2', offset: 0.72}, {opacity: 1}]);
  assert.deepEqual(btnModalOExit.frames, [{opacity: '0.5'}, {opacity: '0.5', offset: 0.04, easing: 'ease-in-out'}, {opacity: 0, offset: 0.38}, {opacity: 0}]);

  btnEnv.computedMap.set(btnDialog.element, {
    props: {
      '--duration-dialog-enter': '280ms',
      '--duration-dialog-exit': '240ms',
      '--ease-disclosure': 'cubic-bezier(.1, .78, .21, 1)',
    },
    clipPath: 'inset(60px 935px 606px 105px round 7px)',
  });
  btnEnv.computedMap.set(fillExitNode, {
    inset: '60px 935px 606px 105px',
    borderRadius: '7px',
    backgroundColor: 'rgb(41, 42, 44)',
    borderColor: 'rgb(67, 68, 73)',
  });
  btnEnv.computedMap.set(copyExitNode, {opacity: '0.4'});
  btnEnv.computedMap.set(btnDialog.modal, {transform: 'matrix(0.4, 0, 0, 0.4, -360, -260)', opacity: '0.35'});
  btnDialog.controller.setOpen(true);
  assert.equal(btnEnv.animations.slice(5, 10).every(a => a.cancelled), true);
  assert.equal(btnDialog.element.closeCount, 0);
  assert.equal(btnDialog.element.hasAttribute('data-dialog-closing'), false);
  const [btnClipReopen, btnFillReopen, btnModalTReopen, btnCopyOReopen, btnModalOReopen] = btnEnv.animations.slice(10, 15);
  assert.deepEqual(btnClipReopen.frames, [
    {clipPath: 'inset(60px 935px 606px 105px round 7px)'},
    {clipPath: 'inset(180px 380px 180px 300px round 10px)'},
  ]);
  assert.equal(btnFillReopen.frames[0].inset, '60px 935px 606px 105px');
  assert.deepEqual(btnModalTReopen.frames, [
    {transform: 'matrix(0.4, 0, 0, 0.4, -360, -260)'},
    {transform: 'translate(0px, 0px) scale(1)'},
  ]);
  assert.deepEqual(btnCopyOReopen.frames, [{opacity: '0.4'}, {opacity: 0, offset: 0.18}, {opacity: 0}]);
  assert.deepEqual(btnModalOReopen.frames, [
    {opacity: '0.35', easing: 'ease-out'},
    {opacity: 1, offset: 0.56},
    {opacity: 1},
  ]);
  btnEnv.animations.slice(10, 15).forEach(a => a.finish());
  await tick();
  assert.equal(btnDialog.element.open, true);
  assert.equal(btnDialog.element.closeCount, 0);
  assert.equal(btnDialog.appended.length, 0);
  assert.deepEqual(btnDialog.events, ['dialog-after-open']);

  // Media hero interruption (deduplicated node sampling + monotonic chrome reopen)
  const heroEnv = setupMorph();
  const tile = heroEnv.createOpener({id: 'tile', rect: makeRect(50, 30, 120, 110), anchorRect: makeRect(60, 40, 100, 75)});
  const heroDialog = heroEnv.createDialog({hero: true});
  heroEnv.AnimaUI.setDialogOrigin(heroDialog.element, tile);
  heroDialog.controller.setOpen(true);

  heroEnv.computedMap.set(heroDialog.media, {transform: 'matrix(0.6, 0, 0, 0.6, -70, -40)'});
  heroEnv.computedMap.set(heroDialog.surface, {transform: 'matrix(0.985, 0, 0, 0.985, 0, 0)', opacity: '0.55'});
  heroEnv.computedMap.set(heroDialog.header, {opacity: '0.55'});
  heroEnv.computedMap.set(heroDialog.details, {opacity: '0.55'});
  heroEnv.styleReads.clear();

  heroDialog.controller.setOpen(false);
  assert.equal(heroEnv.styleReads.get(heroDialog.surface), 1, 'surface computed style is sampled once across both its animations');
  assert.equal(heroEnv.animations.slice(0, 5).every(a => a.cancelled), true);
  const heroExit = heroEnv.animations.slice(5, 10);
  assert.equal(heroExit[0].frames[0].transform, 'matrix(0.6, 0, 0, 0.6, -70, -40)');
  for (const anim of heroExit.slice(1, 4)) {
    assert.deepEqual(anim.frames, [{opacity: '0.55', easing: 'ease-out'}, {opacity: 0, offset: 0.42}, {opacity: 0}]);
  }
  assert.deepEqual(heroExit[4].frames, [{transform: 'matrix(0.985, 0, 0, 0.985, 0, 0)'}, {transform: 'scale(0.97)'}]);

  heroEnv.computedMap.set(heroDialog.media, {transform: 'matrix(0.4, 0, 0, 0.4, -100, -60)'});
  heroEnv.computedMap.set(heroDialog.surface, {transform: 'matrix(0.978, 0, 0, 0.978, 0, 0)', opacity: '0.32'});
  heroEnv.computedMap.set(heroDialog.header, {opacity: '0.32'});
  heroEnv.computedMap.set(heroDialog.details, {opacity: '0.32'});

  heroDialog.controller.setOpen(true);
  assert.equal(heroExit.every(a => a.cancelled), true);
  assert.equal(heroDialog.element.closeCount, 0);
  assert.equal(heroDialog.element.hasAttribute('data-dialog-closing'), false);
  const heroReopen = heroEnv.animations.slice(10, 15);
  assert.deepEqual(heroReopen[0].frames, [
    {transform: 'matrix(0.4, 0, 0, 0.4, -100, -60)'},
    {transform: 'translate(0px, 0px) scale(1, 1)'},
  ]);
  for (const anim of heroReopen.slice(1, 4)) {
    assert.deepEqual(anim.frames, [{opacity: '0.32', easing: 'ease-out'}, {opacity: 1, offset: 0.72}, {opacity: 1}]);
  }
  assert.deepEqual(heroReopen[4].frames, [{transform: 'matrix(0.978, 0, 0, 0.978, 0, 0)'}, {transform: 'scale(1)'}]);
  heroReopen.forEach(a => a.finish());
  await tick();
  assert.equal(heroDialog.element.open, true);
  assert.equal(heroDialog.element.closeCount, 0);
  assert.deepEqual(heroDialog.events, ['dialog-after-open']);

  // Error during .animate() cancels started animations and cleans up temporary flight nodes cleanly.
  const errEnv = setupMorph();
  const errTile = errEnv.createOpener({id: 'errTile', rect: makeRect(50, 30, 120, 110), anchorRect: makeRect(60, 40, 100, 75)});
  const errDialog = errEnv.createDialog({hero: true, failTarget: 'header'});
  errEnv.AnimaUI.setDialogOrigin(errDialog.element, errTile);
  errDialog.controller.setOpen(true);
  assert.equal(errEnv.animations.length, 2);
  assert.equal(errEnv.animations.every(a => a.cancelled), true);
  assert.equal(errTile.anchor.classList.contains('dialog-morph-origin'), false, 'hero throw does not leave origin hidden');
  assert.deepEqual(errDialog.events, ['dialog-after-open']);

  for (const [failTarget, expectedStarted] of [['dialog', 0], ['modal', 2]]) {
    const errBtnEnv = setupMorph();
    const errBtn = errBtnEnv.createOpener({id: `errBtn_${failTarget}`, rect: makeRect(40, 20, 120, 32)});
    const errBtnDialog = errBtnEnv.createDialog({failTarget});
    errBtnEnv.AnimaUI.setDialogOrigin(errBtnDialog.element, errBtn);
    errBtnDialog.controller.setOpen(true);
    assert.equal(errBtnEnv.animations.length, expectedStarted);
    assert.equal(errBtnEnv.animations.every(a => a.cancelled), true);
    assert.equal(errBtnDialog.appended.length, 0, `${failTarget} throw does not leak flight nodes`);
    assert.equal(errBtnDialog.element.hasAttribute('data-dialog-button-flight'), false);
    assert.deepEqual(errBtnDialog.events, ['dialog-after-open']);
  }
});

test('a menu crossing the pointer cannot settle the dialog, but an explicit click still can', async () => {
  const env = setupMorph();
  const dialog = env.createDialog();
  const opener = env.createOpener({id: 'openBtn', rect: makeRect(40, 20, 200, 34)});
  const menu = env.components.actionMenu();
  menu.$el = {closest: selector => selector === 'dialog' ? dialog.element : null};
  let shows = 0;
  menu.show = () => { shows++; env.AnimaUI.settleDialog(dialog.autofocus); };
  env.AnimaUI.setDialogOrigin(dialog.element, opener);
  dialog.controller.setOpen(true);
  menu.hoverEnter({pointerType: 'mouse'});
  assert.equal(menu._hovered, false);
  assert.equal(shows, 0);
  assert.ok(env.animations.every(a => a.playState === 'running'));
  menu.toggle();
  assert.equal(shows, 1);
  assert.ok(env.animations.every(a => a.finishedCount === 1));
  await tick();
  menu.hoverEnter({pointerType: 'mouse'});
  assert.equal(shows, 2, 'normal hover resumes once the panel is stationary');
  dialog.controller.setOpen(false);
  menu.hoverEnter({pointerType: 'mouse'});
  assert.equal(shows, 2, 'exit must not spawn a menu');
  dialog.controller.destroy();
  await tick();
});

test('scale-panel morph from a circular button cross-fades the rectangular modal before corners appear', async () => {
  const rafs = [];
  const env = setupMorph({requestAnimationFrame: cb => rafs.push(cb)});
  const orb = env.createOpener({id: 'subsetOrbBtn', rect: makeRect(900, 80, 52, 52), style: {borderRadius: '50%'}});
  const dialog = env.createDialog({scalePanel: true});
  env.AnimaUI.setDialogOrigin(dialog.element, orb);

  dialog.controller.setOpen(true);
  assert.ok(rafs.length > 0, 'scale-panel entrance pauses until double-rAF pre-rasterization');
  assert.equal(dialog.element.hasAttribute('data-dialog-button-flight'), false, 'scale-panel keeps live modal surface');
  const openPanelOpacity = env.animations.find(a => a.targetName === 'modal' && 'opacity' in a.frames[0]);
  assert.ok(openPanelOpacity, 'circular scale-panel entrance fades modal from 0');
  assert.equal(openPanelOpacity.frames[0].opacity, 0);
  assert.equal(openPanelOpacity.frames.at(-1).opacity, 1);
  assert.equal(openPanelOpacity.options.fill, 'backwards');
  while (rafs.length) rafs.shift()();
  env.animations.forEach(a => a.finish());
  await tick();

  env.animations.length = 0;
  dialog.controller.setOpen(false);
  const closePanelOpacity = env.animations.find(a => a.targetName === 'modal' && 'opacity' in a.frames[0]);
  const closeCopyOpacity = env.animations.find(a => a.targetName === 'copy' && 'opacity' in a.frames[0]);
  assert.ok(closePanelOpacity, 'circular scale-panel exit fades modal out before reaching orb size');
  assert.equal(closePanelOpacity.frames[0].opacity, 1);
  assert.equal(closePanelOpacity.frames.at(-1).opacity, 0);
  assert.equal(closePanelOpacity.options.fill, 'both');
  assert.equal(closePanelOpacity.frames.find(f => f.opacity === 0)?.offset, 0.44);
  assert.equal(closeCopyOpacity.frames[1]?.offset, 0.44);
  env.animations.forEach(a => a.finish());
  await tick();
  assert.equal(dialog.element.open, false);

  // Rectangular scale-panel opener (e.g. LyCORIS) keeps modal opacity untouched.
  env.animations.length = 0;
  const rectBtn = env.createOpener({id: 'lycorisBtn', rect: makeRect(200, 80, 140, 32), style: {borderRadius: '6px'}});
  env.AnimaUI.setDialogOrigin(dialog.element, rectBtn);
  dialog.controller.setOpen(true);
  assert.equal(env.animations.find(a => a.targetName === 'modal' && 'opacity' in a.frames[0]), undefined);
  while (rafs.length) rafs.shift()();
  env.animations.forEach(a => a.finish());
  await tick();
  dialog.controller.destroy();
});
