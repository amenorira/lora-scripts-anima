const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadGlobalFrontend, composeMixins} = require('./helpers.cjs');
const {withAnimationFrames} = require('./helpers-animation.cjs');

loadGlobalFrontend(['shared/utils', 'shared/image-viewport', 'monitor/previews', 'monitor/artifacts-render']);

function fixture({width = 800, height = 500, fit = 1, vertical = false, compare = false} = {}) {
  const group = {style: {setProperty(key, value) {this[key] = value;}}}, extent = {style: {}}, capture = new Set();
  let left = 0, top = 0;
  const viewport = {clientWidth: 1000, clientHeight: 600, offsetWidth: 1000, offsetHeight: 600,
    getBoundingClientRect: () => ({left: 0, top: 0, width: 1000, height: 600}),
    get scrollWidth() {return Math.max(1000, parseFloat(extent.style.width) || 0);},
    get scrollHeight() {return Math.max(600, parseFloat(extent.style.height) || 0);},
    get scrollLeft() {return Math.max(0, Math.min(this.scrollWidth - 1000, left));},
    set scrollLeft(value) {left = Math.max(0, Math.min(this.scrollWidth - 1000, value));},
    get scrollTop() {return Math.max(0, Math.min(this.scrollHeight - 600, top));},
    set scrollTop(value) {top = Math.max(0, Math.min(this.scrollHeight - 600, value));},
    setPointerCapture: id => capture.add(id), hasPointerCapture: id => capture.has(id), releasePointerCapture: id => capture.delete(id)};
  global.document = {getElementById: id => ({previewLightboxViewport: viewport, previewLightboxExtent: extent, previewLightboxGroup: group})[id] || null};
  const value = composeMixins(window.utilsMixin, window.monitorPreviewsMixin, window.monitorArtifactsRenderMixin, {
    previewLightboxOpen: true, previewCompareActive: compare, previewComparisonLayout: vertical ? 'vertical' : 'horizontal',
    previewViewScale: 1, _previewViewFitScale: fit, _previewGroupGeometry: {width, height, count: vertical ? 3 : 2},
    t: key => key,
  });
  value._syncPreviewGroupViewport();
  const bounds = () => {
    const width = parseFloat(group.style.width), height = parseFloat(group.style.height), scale = value.previewViewScale;
    const left = parseFloat(group.style.left) + width * (1 - scale) / 2 - viewport.scrollLeft;
    const top = parseFloat(group.style.top) + height * (1 - scale) / 2 - viewport.scrollTop;
    return {left, top, right: left + width * scale, bottom: top + height * scale, width: width * scale, height: height * scale};
  };
  return {value, viewport, extent, group, capture, bounds};
}

test('side navigation distinguishes a click from a drag and hands dragging to the viewer', () => {
  const {value, viewport} = fixture();
  let captured = null, starts = [], moves = [], clicks = [];
  const button = {setPointerCapture(id) {captured = id;}};
  const down = {currentTarget: button, button: 0, pointerId: 7, clientX: 50, clientY: 100};
  value.previewLightboxNav = direction => clicks.push(direction);
  value.startPreviewSideNavPress(down, viewport);
  assert.equal(captured, 7);
  value.movePreviewSideNavPress({...down, clientX: 54}, start => starts.push(start), move => moves.push(move));
  value.activatePreviewSideNav({detail: 1}, 1);
  assert.deepEqual(clicks, [1]); assert.equal(starts.length, 0);
  value.startPreviewSideNavPress(down, viewport);
  value.movePreviewSideNavPress({...down, clientX: 80}, start => starts.push(start), move => moves.push(move));
  assert.equal(starts[0].currentTarget, viewport); assert.equal(starts[0].clientX, 50);
  assert.equal(moves.length, 1);
  value.activatePreviewSideNav({detail: 1}, -1);
  assert.deepEqual(clicks, [1], 'the click following a drag must not navigate');
  value.startPreviewSideNavPress(down, viewport);
  value.cancelPreviewSideNavPress({pointerId: 7});
  assert.equal(value._previewSideNavPress, null);
});

test('modal interactions, layout changes and closing cancel pending reset writes', () => withAnimationFrames(({tick, frames}) => {
  for (const interrupt of ['zoom', 'pan', 'layout', 'close', 'run']) {
    const {value, viewport, group} = fixture(); value.setPreviewViewScale(3); value.resetPreviewView(true);
    if (interrupt === 'pan') value.previewCompareActive = false;
    tick(0); tick(45);
    const stale = [...frames.values()][0];
    if (interrupt === 'zoom') value.setPreviewViewScale(2);
    if (interrupt === 'pan') value.startPreviewPan({currentTarget: viewport, target: {}, button: 0, pointerId: 7,
      clientX: 500, clientY: 300, preventDefault() {}});
    if (interrupt === 'layout') value.resizePreviewComparisonImages();
    if (interrupt === 'close') value.closePreviewLightbox();
    if (interrupt === 'run') value.resetSampleBrowser();
    const current = {scale: value.previewViewScale, transform: group.style.transform, x: viewport.scrollLeft, y: viewport.scrollTop};
    stale(200); tick(90);
    assert.deepEqual({scale: value.previewViewScale, transform: group.style.transform, x: viewport.scrollLeft, y: viewport.scrollTop}, current, interrupt);
    assert.equal(frames.size, 0, interrupt);
    value.stopPreviewPan();
  }
}));

test('zooming a panned image preserves the pointed image detail and relayout preserves its displacement', () => {
  const {value, viewport, bounds} = fixture();
  viewport.scrollLeft += 150; viewport.scrollTop += 100;
  const before = bounds(), point = {clientX: 250, clientY: 200};
  value.setPreviewViewScale(2, point);
  assert.equal((point.clientX - bounds().left) / 2, point.clientX - before.left);
  assert.equal((point.clientY - bounds().top) / 2, point.clientY - before.top);
  const zoomed = bounds();
  value.constrainPreviewView();
  assert.deepEqual(bounds(), zoomed);
});

test('comparison canvas supports synchronized zoom and pan across compared panes in both layouts', () => {
  for (const vertical of [false, true]) {
    const {value, viewport, bounds} = fixture({vertical, compare: true});
    const captionWidth = vertical ? 160 : 0, captionHeight = vertical ? 0 : 32;
    Object.assign(value._previewGroupGeometry, {captionWidth, captionHeight});
    value._syncPreviewGroupViewport();
    const event = {currentTarget: viewport, target: {closest: () => null}, button: 0, pointerId: 7,
      clientX: 500, clientY: 300, preventDefault() {}};
    // At fit without overflow, canvas stays stationary.
    const atFit = bounds();
    value.startPreviewPan(event);
    assert.equal(value.previewViewPanning, false);
    assert.deepEqual(bounds(), atFit);

    // Zooming in comparison mode scales the group and allows drag panning.
    value.setPreviewViewScale(2);
    assert.equal(value.previewViewScale, 2);
    assert.equal(value.previewViewAtFit(), false);
    const zoomedBefore = bounds();
    value.startPreviewPan(event);
    assert.equal(value.previewViewPanning, true);
    value.movePreviewPan({...event, clientX: 400, clientY: 220});
    value.stopPreviewPan(event);
    assert.notDeepEqual(bounds(), zoomedBefore);
    assert.equal(value.previewViewPanning, false);
  }
});

test('page shortcuts do not escape into the main viewer while a child dialog opens or a dropdown is focused', () => {
  const {value} = fixture();
  let moves = 0;
  value.previewLightboxNav = () => {moves++;};
  const event = {key: 'ArrowRight', target: {closest: () => null}, preventDefault() {}, stopPropagation() {}};
  value.previewInfoOpen = true;
  value.previewLightboxKeydown(event);
  value.previewInfoOpen = false;
  value.previewLightboxKeydown({...event, target: {closest: () => ({role: 'combobox'})}});
  assert.equal(moves, 0);
  value.previewLightboxKeydown(event);
  assert.equal(moves, 1);
});
