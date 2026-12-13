const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadGlobalFrontend, composeMixins} = require('./helpers.cjs');

global.document = {getElementById: () => null};
loadGlobalFrontend(['shared/utils', 'monitor/previews', 'monitor/artifacts-render']);

function image(epoch, seed = 42) {
  const params = {prompt: 'fox', negative_prompt: '', seed, architecture: 'anima', width: 512, height: 512,
    steps: 30, cfg_scale: 5, sampler: 'euler', scheduler: 'native'};
  return {name: `${epoch}.png`, path: `sample/${epoch}.png`, url: `/${epoch}.png`, sample: {
    batch_id: `b${epoch}`, batch_label: `Epoch ${epoch}`, batch_status: 'complete',
    prompt_id: 'fox', prompt_index: 0, seed, params, condition_key: 'same-settings',
    comparable: true, metadata_source: 'recorded',
  }};
}

function app(previews = [1, 2, 3, 4, 5].map(epoch => image(epoch))) {
  const value = composeMixins(window.utilsMixin, window.monitorPreviewsMixin, window.monitorArtifactsRenderMixin, {
    previews: [], previewsVersion: 0, previewStep: 0, currentOutputRunDir: 'output/test',
    t: key => key, renderDashboard() {}, _updatePreviewLightbox() {}, _focusPreviewPageNavigation() {},
  });
  value.resetSampleBrowser(); value._replacePreviewItems(previews); value.previewLightboxOpen = true;
  return value;
}

function target(value, index) {
  const preview = value.previews[index];
  return value.previewTimelineMenu = {key: value._previewItemKey(preview), batchId: value._sampleRecord(preview).batch_id,
    metadataKey: value._previewViewerMetadataKey(preview)};
}

test('pane context preserves the single-image native menu and follows decoded pixels during a swap', () => {
  const value = app(), previous = global.document;
  const pane = {classList: {contains: () => true}};
  const event = {currentTarget: {closest: () => pane},
    preventDefault() {assert.fail('single-image context must preserve the native image menu');},
    stopPropagation() {assert.fail('single-image context must preserve the native image menu');}};
  value.openPreviewTimelineMenu = () => assert.fail('single-image context must not open the comparison menu');
  value.openPreviewPaneMenu(event);
  value.pinPreviewReference(0); value.selectPreviewComparisonCurrent(2);
  value.previewImageLoading = true; value.previewImageAvailable = false;
  const image = {dataset: {previewDisplayedKey: value._previewImageCacheKey(value.previews[1])}, src: '/2.png', getAttribute() {return this.src;}};
  global.document = {getElementById: id => id === 'previewLightboxImg' ? image : null};
  const targets = [];
  value.openPreviewTimelineMenu = (_event, key) => targets.push(key);
  try {
    value.openPreviewPaneMenu(event);
    assert.deepEqual(targets, ['sample/2.png'], 'menu follows the old visible file while the newly selected file loads');
    image.dataset.previewDisplayedKey = value._previewImageCacheKey(value.previews[2]); image.src = '/3.png';
    value.previewImageLoading = false; value.previewImageAvailable = true;
    value.openPreviewPaneMenu(event);
    assert.deepEqual(targets, ['sample/2.png', 'sample/3.png']);
  } finally {global.document = previous;}
});

test('context pin appends references and waits until compare explicitly selects the current image', () => {
  const value = app();
  assert.equal(value.previewStep, 4);
  target(value, 2);
  assert.equal(value.previewTimelineMenuAction('pin'), true);
  assert.deepEqual(value.previewReferences, [value.previews[2]]);
  assert.equal(value.previewStep, 4);
  assert.equal(value.previewComparisonWaiting, true);
  assert.equal(value.previewTimelineMenu, null);
  target(value, 0);
  assert.equal(value.previewTimelineMenuAction('pin'), true);
  assert.deepEqual(value.previewReferences, [value.previews[2], value.previews[0]]);
  assert.equal(value.previewStep, 4, 'pinning another thumbnail never selects a right image');
  assert.equal(value.previewComparisonWaiting, true);
  target(value, 1);
  assert.equal(value.previewTimelineMenuAction('compare'), true);
  assert.deepEqual(value.previewReferences, [value.previews[2], value.previews[0]]);
  assert.equal(value.previewStep, 1);
  assert.equal(value.previewComparisonWaiting, false);
  target(value, 3);
  assert.equal(value.previewTimelineMenuAction('pin'), true);
  assert.deepEqual(value.previewReferences, [value.previews[2], value.previews[0], value.previews[3]]);
  assert.equal(value.previewStep, 1);
  assert.equal(value.previewComparisonWaiting, true, 'adding a reference returns to the empty right-side placeholder');
  target(value, 1);
  assert.equal(value._previewTimelineMenuActions().compare, true, 'the previous current file may be selected explicitly again');
  assert.equal(value.previewTimelineMenuAction('compare'), true);
  assert.equal(value.previewComparisonWaiting, false);
});

test('context unpin removes only its fixed file while cancel exits the whole comparison', () => {
  const value = app();
  for (const index of [2, 0, 3]) {
    target(value, index); assert.equal(value.previewTimelineMenuAction('pin'), true);
  }
  target(value, 1); value.previewTimelineMenuAction('compare');
  target(value, 0);
  assert.deepEqual(value._previewTimelineMenuActions(), {pin: false, unpin: true, compare: false, cancel: true, first: true, open: true});
  assert.equal(value.previewTimelineMenuAction('unpin'), true);
  assert.deepEqual(value.previewReferences, [value.previews[2], value.previews[3]]);
  assert.equal(value.previewCompareActive, true);
  assert.equal(value.previewComparisonWaiting, false);
  assert.equal(value.previewStep, 1);
  target(value, 2);
  assert.equal(value.previewTimelineMenuAction('pin'), false, 'an already fixed file cannot be duplicated');
  assert.deepEqual(value.previewReferences, [value.previews[2], value.previews[3]]);
  assert.equal(value.previewTimelineMenuAction('cancel'), true);
  assert.equal(value.previewCompareActive, false);
  assert.equal(value.previewComparisonWaiting, false);
  assert.deepEqual(value.previewReferences, []);
  assert.equal(value.previewStep, 1);
});

test('stale targets and different seed identities cannot be used for a context comparison', () => {
  const value = app(); target(value, 1);
  value.previews[1].sample.params.cfg_scale = 7;
  assert.equal(value.previewTimelineMenuAction('pin'), false);
  assert.equal(value.previewCompareActive, false);
  const otherSeed = app([image(1), image(2, 99)]); target(otherSeed, 0);
  assert.deepEqual(otherSeed._previewTimelineMenuActions(), {pin: false, unpin: false, compare: false, cancel: false, first: false, open: false});
  assert.equal(otherSeed.previewTimelineMenuAction('compare'), false);
  assert.deepEqual(otherSeed.previewReferences, []);
});

test('arrows, timeline Home End and page input share the unpinned visual sequence in both sort orders', () => {
  for (const direction of ['asc', 'desc']) {
    const value = app([1, 2, 3, 4, 5, 6, 7].map(epoch => image(epoch)));
    value.setSampleBatchSort(direction);
    for (const index of [2, 3, 5]) value.pinPreviewReference(index);
    const available = direction === 'asc' ? [0, 1, 4, 6] : [6, 4, 1, 0];
    assert.deepEqual(value._previewLightboxNavigationIndices(), available);
    assert.equal(value._previewLightboxDisplayIndices().length, 7, 'fixed thumbnails remain in the rail');
    value.selectPreviewTimeline(available[0]);
    assert.equal(value._previewLightboxNavigationTarget(-1), -1);
    for (const expected of available.slice(1)) {
      value.previewLightboxKeydown({key: 'ArrowRight', preventDefault() {}, stopPropagation() {}});
      assert.equal(value.previewStep, expected);
    }
    value.previewLightboxNav(1);
    assert.equal(value.previewStep, available.at(-1), 'the end never wraps back to a fixed image');
    for (const expected of available.slice(0, -1).reverse()) {
      value.previewLightboxNav(-1);
      assert.equal(value.previewStep, expected);
    }
    const rail = {querySelector: () => ({focus() {}})};
    for (const [key, expected] of [['End', available.at(-1)], ['Home', available[0]], ['ArrowRight', available[1]], ['ArrowLeft', available[0]]]) {
      value.previewViewTimelineKeydown({key, currentTarget: rail, preventDefault() {}, stopPropagation() {}});
      assert.equal(value.previewStep, expected);
    }
    for (let page = 1; page <= available.length; page++) {
      const input = {value: '', select() {}};
      value.beginPreviewPageEdit({currentTarget: input}); input.value = String(page);
      value.commitPreviewPageEdit({currentTarget: input});
      assert.equal(value.previewStep, available[page - 1]);
      assert.equal(value._previewPagePosition(), page);
    }
    value.unpinPreviewReference(value.previews[2].path);
    assert.ok(value._previewLightboxNavigationIndices().includes(2), 'unpin restores the file to page navigation');
    value.selectPreviewTimeline(2);
    assert.equal(value.previewStep, 2);
  }
});

test('waiting navigation scans past adjacent fixed images and all-fixed sequences have no current candidates', () => {
  for (const direction of ['asc', 'desc']) {
    const value = app(); value.setSampleBatchSort(direction);
    value.selectPreviewComparisonCurrent(2);
    for (const index of [1, 2, 3]) value.pinPreviewReference(index);
    assert.equal(value.previewComparisonWaiting, true);
    assert.equal(value._previewLightboxNavigationTarget(1), direction === 'asc' ? 4 : 0);
    assert.equal(value._previewLightboxNavigationTarget(-1), direction === 'asc' ? 0 : 4);
    value.previewLightboxNav(1);
    assert.equal(value.previewStep, direction === 'asc' ? 4 : 0);
    assert.equal(value.previewComparisonWaiting, false);
    for (const index of [0, 4]) value.pinPreviewReference(index);
    const previous = value.previewStep;
    assert.deepEqual(value._previewLightboxNavigationIndices(), []);
    value.previewLightboxNav(-1); value.previewLightboxNav(1); value.openPreviewPageEditor();
    assert.equal(value.previewStep, previous);
    assert.equal(value.previewComparisonWaiting, true);
    assert.equal(value.previewPageEditing, false);
    value.stopPreviewComparison();
    assert.equal(value._previewLightboxNavigationIndices().length, 5);
  }
});
