const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadGlobalFrontend, composeMixins} = require('./helpers.cjs');
const {withAnimationFrames} = require('./helpers-animation.cjs');
global.document = {getElementById: () => null};
loadGlobalFrontend(['shared/utils', 'monitor/previews', 'monitor/artifacts-render']);

function app() {
  const previews = [1, 2, 3, 4].map(epoch => ({name: `${epoch}.png`, path: `sample/${epoch}.png`, url: `/${epoch}.png`, sample: {
    batch_id: `b${epoch}`, batch_label: `Epoch ${epoch} · Step ${epoch * 400}`, epoch, step: epoch * 400, stage_kind: 'epoch',
    prompt_id: 'fox', prompt_index: 0, seed: 42, condition_key: 'same', comparable: true, metadata_source: 'recorded',
    params: {prompt: 'fox', negative_prompt: '', seed: 42, width: 512, height: 512, sampler: 'euler', cfg_scale: 5},
  }}));
  return composeMixins(window.utilsMixin, window.monitorPreviewsMixin, window.monitorArtifactsRenderMixin, {
    previews, previewsVersion: 1, previewStep: 3, previewImageAvailable: true, lossDataVersion: 1,
    lossSeries: [{tag: 'loss/epoch', points: [{step: 1, value: .1}, {step: 2, value: .09}, {step: 3, value: .08}, {step: 4, value: .07}]}],
    monitorData: {}, t: key => key, renderDashboard() {}, _updatePreviewLightbox() {},
  });
}

test('comparison order preserves the browsing slot while fixed references and the loss baseline move', () => {
  const value = app(); value.pinPreviewReference(0); value.pinPreviewReference(1); value.selectPreviewComparisonCurrent(3);
  assert.deepEqual(value.previewComparisonOrder, ['sample/1.png', 'sample/2.png', null]);
  assert.equal(value.reorderPreviewComparison(['sample/2.png', null, 'sample/1.png']), true);
  assert.equal(value._previewComparisonBaselinePreview(), value.previews[1]);
  value.selectPreviewComparisonCurrent(2);
  assert.deepEqual(value.previewComparisonOrder, ['sample/2.png', null, 'sample/1.png']);
  assert.equal(value.reorderPreviewComparison([null, 'sample/2.png', 'sample/1.png']), true);
  assert.deepEqual(value.previewComparisonOrder, ['sample/3.png', 'sample/2.png', 'sample/1.png', null]);
  assert.equal(value.previewComparisonWaiting, true, 'moving the browsing image to first freezes its file as the baseline');
  value.selectPreviewComparisonCurrent(3);
  assert.equal(value._previewComparisonBaselinePreview(), value.previews[2]);
  assert.equal(value.reorderPreviewComparison(['sample/3.png', 'sample/3.png', 'sample/1.png', null]), false);
});

test('wheel input cancels a captured reorder before scrolling or zooming changes its geometry', () => {
  const value = app(); let cancelled = 0, released = 0, removed = 0;
  value._previewPaneDrag = {pointerId: 7, writer: {cancel() {cancelled++;}},
    handle: {hasPointerCapture: () => true, releasePointerCapture() {released++;}},
    pane: {style: {translate: '100px 0px'}, classList: {remove() {removed++;}}}};
  const pane = value._previewPaneDrag.pane;
  value.zoomPreviewView({deltaY: 0});
  assert.equal(value._previewPaneDrag, null);
  assert.equal(cancelled, 1); assert.equal(released, 1); assert.equal(removed, 1);
  assert.equal(pane.style.translate, '');
});

test('dragging an image across its neighbor previews placement, then commits order on release', () => withAnimationFrames(({tick}) => {
  const value = app(); value.pinPreviewReference(0); value.pinPreviewReference(1); value.selectPreviewComparisonCurrent(3);
  let resetCancelled = 0, captured = false;
  value._previewResetCancel = () => {resetCancelled++;};
  const items = value.previewComparisonOrder.map((key, index) => {
    const pane = {style: {order: String(index)}, offsetWidth: 100, dataset: {previewReferenceKey: key},
      classList: {contains: name => key === null && name === 'preview-current-pane', add() {}, remove() {}},
      querySelector: () => null, getBoundingClientRect() {
        const left = Number(this.style.order) * 100;
        return {left, right: left + 100, top: 0, bottom: 100, width: 100, height: 100};
      }};
    return {key, pane};
  });
  value._previewPaneNodes = () => items;
  const previous = global.document;
  const viewport = {scrollLeft: 0, scrollTop: 0, clientWidth: 300, clientHeight: 100,
    getBoundingClientRect: () => ({left: 0, right: 300, top: 0, bottom: 100})};
  global.document = {getElementById: id => id === 'previewLightboxViewport' ? viewport : null};
  value._previewGroupGeometry = {width: 300, height: 100};
  try {
    const pane = items[1].pane;
    const handle = {closest: () => pane, setPointerCapture() {captured = true;},
      hasPointerCapture: () => captured, releasePointerCapture() {captured = false;}};
    const event = {currentTarget: handle, target: {closest: () => null}, button: 0, pointerId: 9,
      clientX: 150, clientY: 50, preventDefault() {}, stopPropagation() {}};
    value.startPreviewPaneDrag(event);
    assert.equal(resetCancelled, 1); assert.equal(captured, true);
    value.movePreviewPaneDrag({...event, clientX: 40}); tick(0);
    assert.equal(pane.style.order, '0'); assert.equal(items[0].pane.style.order, '1');
    assert.equal(parseFloat(pane.style.translate), -10, 'dragged image remains under the pointer as its layout slot changes');
    assert.equal(value.previewComparisonOrder[0], 'sample/1.png', 'baseline changes only after release');
    value.movePreviewPaneDrag({...event, clientX: 310}); tick(20);
    assert.equal(viewport.scrollLeft, 0, 'holding at the edge cannot scroll a fitted comparison into blank space');
    value.movePreviewPaneDrag({...event, clientX: 40}); tick(40);
    value.endPreviewPaneDrag({...event, clientX: 40});
    assert.equal(value.previewComparisonOrder[0], 'sample/2.png');
    assert.equal(captured, false); assert.equal(pane.style.translate, '');
  } finally {global.document = previous;}
}));
