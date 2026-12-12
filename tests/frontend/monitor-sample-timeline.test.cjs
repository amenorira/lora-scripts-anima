const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadGlobalFrontend, composeMixins} = require('./helpers.cjs');

global.document = {getElementById: () => null};
loadGlobalFrontend(['shared/utils', 'monitor/previews', 'monitor/artifacts-render']);

function image(batch, prompt = 'fox', expected = 1) {
  return {name: `${batch}-${prompt}.png`, path: `${batch}-${prompt}.png`, url: `/images/${batch}-${prompt}.png`, sample: {
    batch_id: batch, batch_label: batch, batch_expected: expected, batch_status: 'complete',
    prompt_id: prompt, prompt_label: prompt, seed: 42, condition_key: 'settings', comparable: true,
  }};
}

function app(previews) {
  const value = composeMixins(window.utilsMixin, window.monitorPreviewsMixin, window.monitorArtifactsRenderMixin, {
    previews: [], previewsVersion: 0, previewStep: 0,
    _previewMediaQueue: [], _previewMediaObjectUrls: [], _previewMediaGeneration: 0,
    weakNetworkMode: false, currentOutputRunDir: 'output/test', monitorData: {},
    t(key) { return ({'monitor.sampleBatchCount': '{n} images', 'monitor.sampleSeed': 'Seed {n}', 'monitor.samplePrompt': 'Prompt {n}',
      'monitor.sampleEpoch': 'Epoch {n}', 'monitor.sampleStep': 'Step {n}'})[key] || key; },
    renderDashboard() {}, _refreshIconHtml() {return '';}, _updatePreviewLightbox() {},
  });
  value.resetSampleBrowser(); value._replacePreviewItems(previews);
  return value;
}

test('passive overview scrolling pauses following without scanning cards or moving the selected sample and timeline', () => {
  for (const dir of ['asc', 'desc']) {
    const value = app([image('step-1'), image('step-2'), image('step-3')]);
    value.sampleBatchSortDir = dir; value.sampleBatchId = 'step-2'; value.previewStep = 1;
    value._sampleScrollAnchor = {key: 'old-anchor'};
    const rail = {scrollLeft: 333};
    const grid = {scrollTop: dir === 'desc' ? 200 : 0, clientHeight: 100, scrollHeight: 300,
      closest() {return {querySelector() {return rail;}};},
      querySelectorAll() {throw new Error('passive scrolling must not enumerate cards');},
      getBoundingClientRect() {throw new Error('passive scrolling must not measure card geometry');}};
    value._activateOverviewBatch = () => {throw new Error('scrolling history must not change selection');};
    value.sampleOverviewScroll({currentTarget: grid});
    assert.equal(value._sampleOverviewAtEnd, false);
    assert.equal(value.sampleBatchId, 'step-2'); assert.equal(value.previewStep, 1);
    assert.equal(value._sampleScrollAnchor, null); assert.equal(rail.scrollLeft, 333);
  }
});

const timelineDrags = [
  {start: 'startPreviewViewTimelineDrag', move: 'movePreviewViewTimelineDrag', end: 'endPreviewViewTimelineDrag', suppress: 'suppressPreviewViewTimelineClick', state: '_previewViewTimelineDrag', flag: '_previewViewTimelineSuppressClick'},
];

function dragRail(width = 600, initial = 100) {
  const classes = new Set(); let captured = false, left = initial;
  return {clientWidth: 300, scrollWidth: width, classes,
    get scrollLeft() {return left;}, set scrollLeft(value) {left = Math.max(0, Math.min(width - 300, value));},
    classList: {add(name) {classes.add(name);}, remove(name) {classes.delete(name);}},
    setPointerCapture() {captured = true;}, hasPointerCapture() {return captured;}, releasePointerCapture() {captured = false;},
    getBoundingClientRect() {return {width: 300};},
    querySelectorAll() {throw new Error('timeline pan must not scan timeline items');}};
}

test('dragging viewer timeline images pans the rail without changing the sample and suppresses its trailing click', () => {
  for (const methods of timelineDrags) {
    const value = app([image('step-1'), image('step-2')]);
    value.sampleBatchId = 'step-2'; value.previewStep = 1; value.sampleExpandedBatchId = 'step-1';
    const rail = dragRail();
    value[methods.start]({currentTarget: rail, target: {tagName: 'IMG'}, button: 0, pointerId: 1, clientX: 140});
    rail.getBoundingClientRect = () => {throw new Error('moving an active drag must not measure layout');};
    value[methods.move]({currentTarget: rail, pointerId: 1, clientX: 60, preventDefault() {}});
    assert.equal(rail.scrollLeft, 180); assert.equal(rail.hasPointerCapture(), true);
    assert.equal(rail.classes.has('is-dragging'), true);
    value[methods.end]({currentTarget: rail, pointerId: 1});
    assert.equal(rail.hasPointerCapture(), false); assert.equal(rail.classes.has('is-dragging'), false);
    assert.equal(value[methods.state], null); assert.equal(value[methods.flag], true);
    let cancelled = false;
    value[methods.suppress]({preventDefault() {cancelled = true;}, stopImmediatePropagation() {}});
    assert.equal(cancelled, true);
    assert.equal(value.sampleBatchId, 'step-2'); assert.equal(value.previewStep, 1);
    assert.equal(value.sampleExpandedBatchId, 'step-1', 'dragging a rail does not collapse its expanded group');
  }
});

test('new-sample action keeps the current prompt when it is absent from the newest batch', () => {
  const value = app([image('step-1', 'fox'), image('step-2', 'cat')]);
  value.previewStep = 0; value.sampleBatchId = 'step-1'; value.previewHasNew = true;
  assert.equal(value._previewHasNewInViewerSequence(), false);
  value.jumpToLatestPreview();
  assert.equal(value.sampleBatchId, 'step-1');
  assert.equal(value.previews[value.previewStep].sample.prompt_id, 'fox');
  assert.equal(value.previewHasNew, true);
});

test('a partially generated multi-image batch keeps its first cover and actual count', () => {
  const first = image('step-1', 'fox', 3); first.sample.batch_status = 'running';
  const value = app([first]);
  let html = value._renderSamplesTab(key => value.t('monitor.' + key));
  assert.match(html, /m-sample-batch-cover/);
  assert.match(html, /m-sample-card-count" aria-hidden="true">×1/);
  value.sampleExpandedBatchId = 'step-1'; value._sampleOverviewAtEnd = false;
  const items = [first, image('step-1', 'cat', 3), image('step-1', 'bird', 3)];
  value._replacePreviewItems(items); value.previewsVersion++;
  value._replacePreviewItems([...items]); value.previewsVersion++;
  html = value._renderSamplesTab(key => value.t('monitor.' + key));
  assert.match(html, /class="m-sample-tile is-expanded is-first"[\s\S]*?data-preview-path="step-1-fox.png"/);
  assert.doesNotMatch(html, /m-sample-batch-cover/);
  assert.equal((html.match(/class="preview-grid-item"/g) || []).length, 3);
  assert.equal(value.previewHasNew, false);
});

test('rapid layout updates cancel only sample FLIP and remove their outgoing clones', () => {
  const value = app([image('step-1')]);
  let cancelled = 0, removed = 0;
  const node = {getAnimations: () => [{id: 'sample-grid-flip', cancel() {cancelled++;}}, {id: 'other-motion', cancel() {throw new Error('unrelated animation');}}],
    classList: {contains() {return true;}}, remove() {removed++;}};
  value._cancelSampleGridMotion({querySelectorAll() {return [node];}});
  assert.equal(cancelled, 1); assert.equal(removed, 1);
});

test('local detail updates reuse cover media and release only URLs without surviving references', () => {
  const value = app([image('step-1')]); value.weakNetworkMode = true;
  const thumbnail = (path, src, complete = true) => ({src, complete, naturalWidth: complete ? 100 : 0,
    dataset: {previewUrl: '/thumb/' + path + '?v=1', previewLoaded: src ? '1' : undefined},
    getAttribute() {return this.src || null;},
    closest(selector) {return selector === '.preview-thumb-frame' ? {classList: {contains() {return false;}}} : {dataset: {previewPath: path}};}});
  const cover = thumbnail('cover', 'blob:cover');
  const oldDetail = thumbnail('old-only', 'blob:old-only');
  const dialog = thumbnail('viewer', 'blob:dialog');
  const decoding = thumbnail('cover', 'blob:decoding', false);
  const newDetail = thumbnail('cover', '');
  let images = [cover, oldDetail, dialog, decoding];
  const root = {querySelectorAll() {return images;}};
  const panel = {querySelectorAll() {throw new Error('the persistent viewer must share the root');}};
  value._previewMediaObjectUrls = ['blob:cover', 'blob:old-only', 'blob:dialog', 'blob:decoding'];
  const queued = {dataset: {previewQueued: '1'}};
  value._previewMediaQueue = [{image: queued}];
  let aborted = false, disconnected = false, scheduled;
  value._previewMediaAbort = {abort() {aborted = true;}};
  value._previewMediaObserver = {disconnect() {disconnected = true;}};
  value.schedulePreviewMediaLoads = target => {scheduled = target;};
  const revoked = [];
  const oldGet = global.document.getElementById, oldRevoke = URL.revokeObjectURL;
  global.document.getElementById = id => id === 'monitorDashboard' ? root : null;
  URL.revokeObjectURL = url => revoked.push(url);
  try {
    value._updateSampleExpansionMedia(panel, () => {images = [cover, dialog, decoding, newDetail];});
    assert.equal(aborted, true); assert.equal(disconnected, true);
    assert.equal(queued.dataset.previewQueued, undefined);
    assert.equal(newDetail.src, 'blob:cover', 'new child images reuse an already decoded cover');
    assert.equal(decoding.src, 'blob:decoding', 'a surviving decode keeps its own URL despite a matching cover cache');
    assert.equal(dialog.src, 'blob:dialog');
    assert.deepEqual(revoked, ['blob:old-only']);
    assert.deepEqual(value._previewMediaObjectUrls, ['blob:cover', 'blob:dialog', 'blob:decoding']);
    assert.equal(scheduled, root);
  } finally {global.document.getElementById = oldGet; URL.revokeObjectURL = oldRevoke;}
});

test('jumping to the latest batch resumes following and closes historical details', () => {
  const value = app([image('step-1', 'fox', 2), image('step-2', 'fox', 2)]);
  value.sampleExpandedBatchId = value.sampleBatchId = 'step-1';
  value._sampleExpansionPausedFollow = true; value._sampleOverviewAtEnd = false; value.previewHasNew = true;
  let removed = false;
  const panel = {querySelector() {return null;}, querySelectorAll() {return [];}};
  value._sampleOverviewPanel = () => panel;
  value._replaceSampleBatchCards = () => {removed = true;};
  value.jumpToLatestOverviewBatch();
  assert.equal(removed, true);
  assert.equal(value.sampleExpandedBatchId, '');
  assert.equal(value.sampleBatchId, 'step-2');
  assert.equal(value._sampleExpansionPausedFollow, false);
  assert.equal(value._sampleOverviewAtEnd, true);
  assert.equal(value.previewHasNew, false);
  value._replacePreviewItems([...value.previews, image('step-3')]);
  assert.equal(value.sampleBatchId, 'step-3', 'the next batch follows without requiring another notice click');
});

const afterSampleClick = () => new Promise(resolve => setTimeout(resolve, 0));

function expansionEvents(expanded = 'step-1') {
  const value = app([image('step-1', 'fox', 2), image('step-2')]);
  value.sampleExpandedBatchId = expanded; value.sampleBatchId = 'step-1';
  value.currentRoute = 'monitor-dashboard'; value.monitorTab = 'samples';
  const listeners = new Map(), capture = new Map(), oldDocument = global.document, oldSelection = window.getSelection;
  global.document = {...oldDocument,
    addEventListener(type, handler, capturing) {listeners.set(type, handler); capture.set(type, capturing);},
    removeEventListener(type, handler) {if (listeners.get(type) === handler) listeners.delete(type);}};
  const rows = [{left: 6, right: 218, top: 6, bottom: 126}, {left: 6, right: 106, top: 130, bottom: 250}];
  const grid = {isConnected: true, scrollLeft: 0, scrollTop: 0, contains: () => false,
    querySelector: () => ({_sampleRows: rows}), querySelectorAll: () => [],
    getBoundingClientRect: () => ({left: 0, top: 0, right: 500, bottom: 400})};
  const panel = {querySelector: () => grid};
  value._sampleOverviewPanel = () => panel;
  value._connectSampleExpansionUI(panel);
  const target = {closest: () => null};
  const click = (custom = {}) => ({target, clientX: 400, clientY: 300, composedPath: () => [target], ...custom});
  return {value, listeners, capture, grid, panel, target, click,
    restore() {value._disconnectSampleExpansionUI(); global.document = oldDocument; window.getSelection = oldSelection;}};
}

test('resetting an expanded run cancels pending outside dismissal and leaves the next run untouched', async () => {
  const fixture = expansionEvents(), {value, listeners, click} = fixture;
  const closed = [];
  value.toggleSampleBatch = id => closed.push(id);
  try {
    listeners.get('click')(click());
    value.resetSampleBrowser();
    value.sampleExpandedBatchId = 'step-1';
    await afterSampleClick();
    assert.deepEqual(closed, []);
    assert.equal(value._sampleExpansionDismissTimer, null);
  } finally {fixture.restore();}
});

test('outside dismissal ignores original group paths, other stack openers, drags, selections and modal transitions', async () => {
  const fixture = expansionEvents(), {value, listeners, target, click} = fixture;
  const closed = [];
  value.toggleSampleBatch = id => closed.push(id);
  try {
    const group = {dataset: {batchId: 'step-1'}, matches: selector => selector === '.m-sample-batch'};
    listeners.get('click')(click({composedPath: () => [target, group]}));
    const cover = {classList: {contains: name => name === 'm-sample-batch-cover'}};
    listeners.get('click')(click({composedPath: () => [cover]}));
    listeners.get('pointerdown')({target, button: 0, pointerId: 1, clientX: 0, clientY: 0});
    listeners.get('pointermove')({pointerId: 1, clientX: 30, clientY: 0});
    listeners.get('click')(click());
    window.getSelection = () => 'selected text';
    listeners.get('click')(click()); await afterSampleClick();
    window.getSelection = () => '';
    value.previewLightboxOpen = true; listeners.get('click')(click());
    value.previewLightboxOpen = false; value._previewClosePending = true; listeners.get('click')(click());
    await afterSampleClick(); assert.deepEqual(closed, []);
  } finally {fixture.restore();}
});

test('expanded groups let child menus and input composition consume Escape first', () => {
  const fixture = expansionEvents(), {value, listeners, capture, target} = fixture;
  let closed = false; value.toggleSampleBatch = () => {closed = true;};
  try {
    assert.equal(capture.get('keydown'), false, 'the group dismisses on bubbling after child popup handlers');
    listeners.get('keydown')({key: 'Escape', target, defaultPrevented: true});
    listeners.get('keydown')({key: 'Escape', target, isComposing: true});
    assert.equal(closed, false);
  } finally {fixture.restore();}
});

function delegatedCover(grid, id) {
  const group = {dataset: {batchId: id}};
  const cover = {closest: selector => selector === '.m-sample-batch' ? group : null};
  const target = {closest: selector => selector === '.m-sample-batch-cover' ? cover : null};
  grid.contains = node => node === cover;
  return {cover, target};
}

function delegatedImage(grid, index, key) {
  const image = {dataset: {previewIndex: String(index), previewPath: key}};
  image.closest = selector => selector === '.preview-grid-item[data-preview-index]' ? image : null;
  const target = {closest: selector => selector === '.preview-grid-item[data-preview-index]' ? image : null};
  grid.contains = node => node === image;
  return {image, target};
}

test('image presses retain file identity through reordered snapshots and never select a replacement for a deleted file', () => {
  for (const deleted of [false, true]) {
    const value = app([image('step-1'), image('step-2')]), grid = {};
    const {target} = delegatedImage(grid, 0, 'step-1-fox.png');
    const selected = []; value.selectSampleImage = index => selected.push(value.previews[index].path);
    value.sampleGridPointerDown({target, currentTarget: grid, button: 0, pointerId: 1, clientX: 100, clientY: 100});
    value.previews = deleted ? [value.previews[1]] : value.previews.slice().reverse();
    value.sampleGridPointerUp({pointerId: 1, clientX: 100, clientY: 100});
    value.sampleGridClick({target: grid, currentTarget: grid, button: 0, detail: 1, pointerId: 1, clientX: 100, clientY: 100});
    assert.deepEqual(selected, deleted ? [] : ['step-1-fox.png']);
  }
});

test('image press actions reject drags cancellations and mismatched pointers while keyboard clicks remain usable', () => {
  for (const gesture of ['drag-return', 'cancel', 'different-pointer']) {
    const value = app([image('step-1')]), grid = {}, {target} = delegatedImage(grid, 0, 'step-1-fox.png');
    const selected = []; value.selectSampleImage = index => selected.push(index);
    value.sampleGridPointerDown({target, currentTarget: grid, button: 0, pointerId: 1, clientX: 100, clientY: 100});
    if (gesture === 'drag-return') value.sampleGridPointerMove({pointerId: 1, clientX: 120, clientY: 100});
    if (gesture === 'cancel') value.sampleGridPointerCancel({pointerId: 1});
    value.sampleGridPointerUp({pointerId: 1, clientX: 100, clientY: 100});
    value.sampleGridClick({target: grid, currentTarget: grid, button: 0, detail: 1,
      pointerId: gesture === 'different-pointer' ? 2 : 1, clientX: 100, clientY: 100});
    assert.deepEqual(selected, [], gesture);
    value.sampleGridClick({target, currentTarget: grid, button: 0, detail: 0});
    assert.deepEqual(selected, [0]);
  }
});

test('a short cover press retargeted to the grid by FLIP opens B and invalidates the old outside-dismiss task', async () => {
  const fixture = expansionEvents(), {value, listeners, grid, panel, click} = fixture;
  value.previews[1].sample.batch_expected = 2; value._sampleModelCache = null;
  const {target} = delegatedCover(grid, 'step-2');
  const replacements = [];
  value._replaceSampleBatchCards = (targetPanel, ids) => {assert.equal(targetPanel, panel); replacements.push(ids);};
  value._activateOverviewBatch = batch => {value.sampleBatchId = batch.id;};
  try {
    value.sampleGridPointerDown({currentTarget: grid, target, button: 0, pointerId: 1, clientX: 400, clientY: 300});
    value.sampleGridPointerUp({pointerId: 1, clientX: 400, clientY: 300});
    const event = click({target: grid, currentTarget: grid, button: 0, detail: 1, composedPath: () => [grid]});
    listeners.get('click')(event);
    value.sampleGridClick(event);
    await afterSampleClick();
    assert.equal(value.sampleExpandedBatchId, 'step-2');
    assert.deepEqual(replacements, [['step-1', 'step-2']]);
  } finally {fixture.restore();}
});

test('a deferred sample snapshot resumes after pointer completion and the original click', async () => {
  for (const kind of ['cover', 'image']) for (const cancel of [false, true]) {
    const value = app([image('step-1', 'fox', 2)]);
    const grid = {}, {target} = kind === 'cover' ? delegatedCover(grid, 'step-1') : delegatedImage(grid, 0, 'step-1-fox.png'), order = [];
    value.currentRoute = 'monitor-dashboard'; value.monitorTab = 'samples';
    value.renderDashboard = () => order.push('render');
    value.toggleSampleBatch = () => order.push('click');
    value.selectSampleImage = () => order.push('click');
    value.sampleGridPointerDown({currentTarget: grid, target, button: 0, pointerId: 1, clientX: 400, clientY: 300});
    value._sampleGridPointer.renderPending = true;
    const event = {pointerId: 1, clientX: 400, clientY: 300};
    if (cancel) value.sampleGridPointerCancel(event);
    else value.sampleGridPointerUp(event);
    value.sampleGridPointerUp(event);
    assert.deepEqual(order, []);
    value.sampleGridClick({currentTarget: grid, target, button: 0, detail: 1, ...event});
    await afterSampleClick();
    assert.deepEqual(order, cancel ? ['render'] : ['click', 'render']);
  }
});

test('window blur releases an unfinished cover press and resumes pending snapshots without leaking listeners', async () => {
  const oldAdd = window.addEventListener, oldRemove = window.removeEventListener, windowEvents = new Map();
  window.addEventListener = (type, handler, capture) => {
    assert.equal(type, 'blur'); assert.ok(!capture, 'child focus changes must not cancel cover presses');
    assert.equal(windowEvents.size, 0); windowEvents.set(type, handler);
  };
  window.removeEventListener = (type, handler) => {if (windowEvents.get(type) === handler) windowEvents.delete(type);};
  const fixture = expansionEvents(), {value, grid, panel} = fixture;
  const {target} = delegatedCover(grid, 'step-2');
  let renders = 0; value.renderDashboard = () => {renders++;};
  try {
    value.sampleGridPointerDown({currentTarget: grid, target, button: 0, pointerId: 1, clientX: 400, clientY: 300});
    value._sampleGridPointer.renderPending = true;
    windowEvents.get('blur')();
    assert.equal(value._sampleGridPointer.cancelled, true);
    await afterSampleClick();
    assert.equal(value._sampleGridPointer, null);
    assert.equal(renders, 1);
    value.sampleExpandedBatchId = '';
    value._connectSampleExpansionUI(panel);
    assert.equal(windowEvents.size, 1, 'rebinding replaces the old window listener');
    fixture.restore();
    assert.equal(windowEvents.size, 0);
  } finally {fixture.restore(); window.addEventListener = oldAdd; window.removeEventListener = oldRemove;}
});
