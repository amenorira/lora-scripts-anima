const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadFrontend, composeMixins} = require('./helpers.cjs');

function runtime() {
  const bounds = {left: 0, top: 0, right: 800, bottom: 500, width: 800, height: 500};
  const mutations = [];
  const element = () => {
    let hidden = false, html = '';
    return {
      children: [], dataset: {}, offsetWidth: 800,
      get offsetHeight() {return this.className === 'm-sample-loss-overlay' ? 93 : this.parent?.getBoundingClientRect().height || 500;},
      style: new Proxy({}, {set(target, key, value) {mutations.push(['style', key, value]); target[key] = value; return true;}}),
      get hidden() {return hidden;}, set hidden(value) {mutations.push(['hidden', value]); hidden = value;},
      get innerHTML() {return html;}, set innerHTML(value) {mutations.push(['html', value]); html = value;},
      append(child) {if (child.parent) child.parent.children = child.parent.children.filter(item => item !== child);
        this.children.push(child); child.parent = this; mutations.push(['append']);},
      remove() {this.parent.children = this.parent.children.filter(child => child !== this); mutations.push(['remove']);},
      replaceChildren() {this.children = []; mutations.push(['replace']);},
      getBoundingClientRect: () => bounds,
    };
  };
  const layer = element(), stage = element(), viewport = element(), image = {[Symbol.toStringTag]: 'HTMLImageElement',
    dataset: {}, src: '/sample-1.png', getAttribute() {return this.src;}};
  let stageBounds = {...bounds};
  stage.getBoundingClientRect = () => stageBounds;
  const document = {createElement: element, getElementById: id => ({previewLossLayer: layer,
    previewLightboxViewport: viewport, previewCurrentStage: stage, previewLightboxImg: image})[id] || null};
  const microtasks = [];
  const context = loadFrontend(['vendor/alpine.min', 'monitor/artifacts-render'], {
    window: {Element: class {}, AnimaImages: {cancel() {}}}, document,
    MutationObserver: class {}, queueMicrotask() {}, setTimeout, clearTimeout,
  });
  context.queueMicrotask = callback => microtasks.push(callback);
  const alpine = context.window.Alpine;
  const value = alpine.reactive(composeMixins(context.window.monitorArtifactsRenderMixin, {
    previewLightboxOpen: true, previewComparisonWaiting: false, previewCompareActive: false,
    previewImageLoading: false, previewImageAvailable: true, sampleEffectiveLossMode: 'detailed', previewStep: 0,
    lossDataVersion: 1, previews: [{path: 'one', url: '/sample-1.png'}, {path: 'two', url: '/sample-2.png'}],
    _previewItemKey: preview => preview.path,
    _sampleLossOverlayHtml(preview, comparison) {
      assert.equal(comparison, true, 'viewer overlays use comparison-relative deltas');
      return `${preview.path}:${this.sampleEffectiveLossMode}:${this.lossDataVersion}`;
    },
  }));
  image.dataset.previewDisplayedKey = value._previewImageCacheKey(value.previews[0]);
  const effect = alpine.effect(() => value._syncPreviewLossOverlays());
  const flush = () => {
    let iterations = 0;
    while (microtasks.length) {
      assert.ok(++iterations < 100, 'the Alpine effect must settle');
      microtasks.shift()();
    }
  };
  const dispose = () => alpine.release(effect);
  return {value, image, layer, stage, viewport, mutations, flush, dispose, setBounds(next) {stageBounds = {...bounds, ...next};}};
}

test('Alpine keeps the displayed file loss through a pending image swap, mode change, and live scalar update', () => {
  const h = runtime(), {value, image, layer} = h;
  try {
    const node = layer._lossNodes.get('current');
    value.previewStep = 1; value.previewImageLoading = true; value.previewImageAvailable = false; h.flush();
    assert.equal(layer._lossNodes.get('current'), node);
    assert.equal(node.overlay.dataset.previewPath, 'one', 'old visible pixels retain their own epoch');
    assert.equal(node.overlay.innerHTML, 'one:detailed:1');
    value.sampleEffectiveLossMode = 'overall'; h.flush();
    value.lossDataVersion++; h.flush();
    assert.equal(layer._lossNodes.get('current'), node);
    assert.equal(node.overlay.innerHTML, 'one:overall:2');
    image.src = '/sample-2.png'; image.dataset.previewDisplayedKey = value._previewImageCacheKey(value.previews[1]);
    value.previewImageLoading = false; value.previewImageAvailable = true; h.flush();
    assert.equal(layer._lossNodes.get('current'), node, 'committing the new file updates the same overlay');
    assert.equal(node.overlay.dataset.previewPath, 'two');
    assert.equal(node.overlay.innerHTML, 'two:overall:2');
  } finally {h.dispose();}
});

test('reopening the viewer and reusing a decoded fallback thumbnail cannot retain an old displayed identity', () => {
  const h = runtime(), {value, image, layer} = h;
  try {
    const next = value.previews[1];
    next.thumb_url = '/sample-2-thumb.png';
    image.src = ''; image.isConnected = true;
    value.previewStep = 1; value._previewImageRequest = 0;
    value._queuePreviewImage = () => {};
    value._displayPreviewImage(image, next); h.flush();
    assert.equal(image.dataset.previewDisplayedKey, undefined, 'the new placeholder has no previously committed pixels');
    assert.equal(layer._lossNodes.size, 0, 'reopening must not put the last file loss over the new thumbnail');
    image.complete = true; image.naturalWidth = 512;
    const key = value._previewImageCacheKey(next);
    value._failPreviewViewerImage({element: image, preview: next, key, request: value._previewImageRequest}); h.flush();
    assert.equal(image.dataset.previewDisplayedKey, key, 'a reused decoded target thumbnail commits its file identity');
    assert.equal(layer._lossNodes.get('current').overlay.dataset.previewPath, 'two');
    value.previewStep = 0; value.previewImageLoading = true; value.previewImageAvailable = false; h.flush();
    assert.equal(layer._lossNodes.get('current').overlay.dataset.previewPath, 'two', 'the fallback remains stable during the following navigation');
  } finally {h.dispose();}
});
