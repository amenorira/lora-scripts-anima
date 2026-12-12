const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadGlobalFrontend, composeMixins} = require('./helpers.cjs');

global.document = {getElementById: () => null};
loadGlobalFrontend(['shared/utils', 'monitor/previews', 'monitor/artifacts-render']);

function image(batch, prompt, seed, changes = {}) {
  const params = {prompt: 'prompt ' + prompt, negative_prompt: '', seed, architecture: 'anima', width: prompt === 0 ? 512 : 768,
    height: prompt === 0 ? 768 : 512, steps: 30, cfg_scale: 5, sampler: 'euler', scheduler: 'native', ...changes.params};
  const settings = {...params}; delete settings.prompt; delete settings.negative_prompt; delete settings.seed;
  const name = `${batch}-${prompt}-${seed}-${changes.suffix || ''}.png`;
  return {name, path: 'sample/' + name, url: '/' + name, version: '1', sample: {
    batch_id: batch, batch_label: batch, batch_order: Number(batch.slice(1)), batch_status: 'complete', batch_expected: 4,
    prompt_id: 'prompt-' + prompt, prompt_label: 'Prompt ' + (prompt + 1), prompt_index: prompt, seed, params,
    condition_key: JSON.stringify(settings), comparable: true, metadata_source: 'recorded', ...changes.sample,
  }};
}

function legacyImage(epoch, prompt = 0, seed = '2333', timestamp = '20261114120000') {
  const name = `amyu_automagic4_dim24_v2_低lr_e${String(epoch).padStart(6, '0')}_${String(prompt).padStart(2, '0')}_${timestamp}${seed == null ? '' : '_' + seed}.png`;
  return {name, path: 'sample/' + name, url: '/' + name, version: '1'};
}

function app(previews = []) {
  const value = composeMixins(window.utilsMixin, window.monitorPreviewsMixin, window.monitorArtifactsRenderMixin, {
    previews: [], previewsVersion: 0, previewStep: 0,
    weakNetworkMode: false, currentOutputRunDir: 'output/test', monitorData: {},
    t(key) {
      const text = {'monitor.sampleSeed': 'Seed {n}', 'monitor.samplePrompt': 'Prompt {n}',
        'monitor.sampleEpoch': 'Epoch {n}', 'monitor.sampleStep': 'Step {n}',
        'monitor.sampleConditionOption': 'Condition {n}',
        'monitor.sampleBatchCount': '{n} images',
        'monitor.sampleNoSeed': 'Unknown seed'};
      return text[key] || key;
    },
    renderDashboard() {}, _refreshIconHtml() {return '';}, _updatePreviewLightbox() {},
  });
  value.resetSampleBrowser();
  value._replacePreviewItems(previews);
  return value;
}

function pageInput() {
  return {value: '', select() {this.selected = true;}, blur() {this.blurred = true;}};
}

test('sidebar selection previews the exact prompt image without opening the modal or rebuilding the grid', () => {
  const value = app([image('b1', 0, 4200), image('b1', 1, 4201), image('b2', 0, 4200)]);
  value.renderDashboard = () => {throw new Error('selection must keep grid images mounted');};
  value.openPreviewLightbox = () => {throw new Error('single click belongs to the sidebar');};
  value.selectSampleImage(1);
  assert.equal(value.previewStep, 1);
  assert.equal(value.sampleBatchId, 'b1');
  assert.equal(value.previewLightboxOpen, false);
  value.selectSampleImage(-1); value.selectSampleImage(99);
  assert.equal(value.previewStep, 1);
});

test('a dismissed preview stays closed across snapshots, sorting and rendering until the same image is selected again', () => {
  const value = app([image('b1', 0, 4200), image('b2', 0, 4200)]);
  value.selectSampleImage(1); value.closeSampleSidebarPreview();
  value._replacePreviewItems([...value.previews, image('b3', 0, 4200)]);
  value.setSampleBatchSort('asc');
  const html = value._renderSamplesTab(key => key);
  assert.equal(value.sampleSidebarVisible, true); assert.equal(value.sampleSidebarOpen, false);
  assert.match(html, /class="m-samples-workspace has-sidebar"/);
  assert.match(html, /id="sampleSidebarToggle" checked/);
  assert.match(html, /<template x-if="sampleSidebarMediaActive">/);
  assert.equal(value.sampleSidebarView.key, '', 'rendering hidden previews does not prepare or reopen their viewport');
  value.openPreviewLightbox = () => {throw new Error('an enabled sidebar must handle the next image click');};
  value.selectSampleImage(1);
  assert.equal(value.sampleSidebarActive, true); assert.equal(value.previewStep, 1);
  const view = window.AnimaImageViewport.create(value._sampleSidebarViewState());
  view.apply({scale: 2, x: 40, y: -20});
  const state = value.sampleSidebarView;
  assert.equal(state.key, value._previewItemKey(value.previews[1]));
  value._replacePreviewItems([...value.previews, image('b4', 0, 4200)]);
  value._renderSamplesTab(key => key);
  const remounted = window.AnimaImageViewport.create(value._sampleSidebarViewState());
  assert.equal(value.sampleSidebarView, state);
  assert.deepEqual(remounted.view(), {scale: 2, x: 40, y: -20}, 'reopening, zooming and refreshing retain the same viewport');
  value.closeSampleSidebarPreview(); value.resetSampleBrowser();
  assert.equal(value.sampleSidebarOpen, true, 'changing runs restores the initial preview state');
});

test('sidebar inspection follows its exact file through late metadata regrouping and falls back safely after deletion', () => {
  const first = image('b1', 0, 4200, {sample: {batch_id: 'legacy:b1'}});
  const second = image('b1', 1, 4201, {sample: {batch_id: 'legacy:b1'}});
  const value = app([first, second, image('b2', 0, 4200)]);
  value.selectSampleImage(0);
  const refined = {...first, version: '2', sample: {...first.sample, batch_id: 'recorded:b1'}};
  value._replacePreviewItems([refined, second, value.previews[2]]);
  assert.equal(value.previews[value.previewStep], refined);
  assert.equal(value.sampleBatchId, 'recorded:b1');
  value._replacePreviewItems([second]);
  assert.equal(value.previewStep, 0);
  assert.equal(value.previews[value.previewStep], second);
  value._replacePreviewItems([]);
  assert.equal(value.previewStep, 0);
  assert.equal(value.sampleBatchId, '');
});

test('new samples do not replace the image described by an open generation-info dialog', () => {
  const value = app([image('b1', 0, 4200), image('b2', 0, 4200)]);
  value.previewInfoOpen = true;
  value._replacePreviewItems([...value.previews, image('b3', 0, 4200)]);
  assert.equal(value._previewInfoPreview().sample.batch_id, 'b2');
  assert.equal(value.previewHasNew, true);
});

test('overview batch sorting reverses presentation without mutating canonical chronology or images within a batch', () => {
  const value = app([image('b1', 0, 4200), image('b1', 1, 4200), image('b2', 0, 4200), image('b3', 0, 4200)]);
  assert.equal(value.sampleBatchSortDir, 'desc');
  assert.deepEqual(value._sampleOverviewBatches().map(batch => batch.id), ['b3', 'b2', 'b1']);
  value.setSampleBatchSort('asc');
  const display = value._sampleOverviewBatches();
  assert.deepEqual(display.map(batch => batch.id), ['b1', 'b2', 'b3']);
  assert.deepEqual(display[0].indices, [0, 1]);
  display.reverse();
  assert.deepEqual(value._sampleDataModel().batches.map(batch => batch.id), ['b1', 'b2', 'b3']);
  assert.deepEqual(value._sampleOverviewBatches().map(batch => batch.id), ['b1', 'b2', 'b3']);
  assert.deepEqual(value.previews.map(item => item.sample.batch_id), ['b1', 'b1', 'b2', 'b3']);
});

test('sidebar arrows follow the same prompt and seed across batches in the selected order', () => {
  const value = app([image('b1', 0, 4200), image('b1', 1, 4201), image('b2', 1, 4201),
    image('b3', 0, 4200), image('b3', 0, 9999), image('b4', 0, 4200)]);
  value.previewStep = 3; value.sampleBatchId = 'b3';
  assert.equal(value.sampleSidebarNavigationTarget(-1), 5);
  assert.equal(value.sampleSidebarNavigationTarget(1), 0, 'a batch missing this prompt is skipped');
  value.sampleSidebarNav(1);
  assert.equal(value.previewStep, 0); assert.equal(value.sampleBatchId, 'b1');
  assert.equal(value.sampleSidebarNavigationTarget(1), -1, 'navigation stops at the end');
  value.setSampleBatchSort('asc');
  assert.equal(value.sampleSidebarNavigationTarget(-1), -1);
  value.sampleSidebarNav(1);
  assert.equal(value.previewStep, 3); assert.equal(value.sampleBatchId, 'b3');
  assert.equal(value._sampleSidebarInspecting, true);
  const unknown = app([{name: 'custom.png', path: 'custom.png'}, {name: 'other.png', path: 'other.png'}]);
  assert.equal(unknown.sampleSidebarNavigationTarget(-1), -1, 'unknown prompt identity must not silently select another prompt');
  assert.equal(unknown.sampleSidebarNavigationTarget(1), -1);
  const varyingSeeds = app([image('b1', 0, 1), image('b2', 0, 2), image('b3', 0, 3), image('b3', 0, 4)]);
  varyingSeeds.previewStep = 0; varyingSeeds.sampleBatchId = 'b1';
  varyingSeeds.sampleSidebarNav(-1);
  assert.equal(varyingSeeds.previewStep, 1, 'a unique matching prompt remains navigable when its seed changes');
  assert.equal(varyingSeeds.sampleSidebarNavigationTarget(-1), -1, 'several different seeds do not produce an arbitrary match');
});

test('page input jumps by visual position and clamps signed and overflowing integers', () => {
  const cases = [['1', 1], ['2', 2], ['0', 1], ['-5', 1], ['999', 5],
    ['9'.repeat(400), 5], ['-' + '9'.repeat(400), 1], ['２', 2]];
  for (const dir of ['desc', 'asc']) for (const [draft, page] of cases) {
    const value = app([10, 20, 30, 40, 50].map(index => image('b' + index, 0, 4200)));
    value.setSampleBatchSort(dir); value.previewStep = 2; value.sampleBatchId = 'b30';
    let updates = 0; value._updatePreviewLightbox = () => {updates++;};
    const input = pageInput();
    value.beginPreviewPageEdit({currentTarget: input});
    assert.equal(input.selected, true);
    input.value = draft; value.updatePreviewPageDraft({currentTarget: input});
    assert.equal(value.previewStep, 2, 'typing must not navigate');
    assert.equal(updates, 0);
    value.commitPreviewPageEdit({currentTarget: input});
    assert.equal(value.previewStep, dir === 'desc' ? 5 - page : page - 1);
    assert.equal(value.sampleBatchId, 'b' + ((value.previewStep + 1) * 10));
    assert.equal(input.value, String(page));
    assert.equal(value.previewPageEditing, false);
    assert.equal(updates, 1);
  }
});

test('page commit uses the latest visible sequence after samples grow or shrink during editing', () => {
  for (const count of [5, 12]) {
    const value = app(Array.from({length: 10}, (_, index) => image('b' + (index + 1), 0, 4200)));
    value.previewLightboxOpen = true; value.previewStep = 3; value.sampleBatchId = 'b4';
    const input = pageInput(); value.beginPreviewPageEdit({currentTarget: input});
    input.value = '999'; value.updatePreviewPageDraft({currentTarget: input});
    value._replacePreviewItems(Array.from({length: count}, (_, index) => image('b' + (index + 1), 0, 4200)));
    assert.equal(value.previewStep, 3);
    assert.equal(value.previewPageEditing, true);
    assert.equal(input.value, '999');
    value.commitPreviewPageEdit({currentTarget: input});
    assert.equal(value.previewStep, 0);
    assert.equal(input.value, String(count));
  }
});

test('new batches follow only idle latest readers in either overview sort direction', () => {
  for (const dir of ['asc', 'desc']) {
    const value = app([image('b1', 0, 4200), image('b2', 0, 4200)]);
    value.setSampleBatchSort(dir);
    value._replacePreviewItems([...value.previews, image('b3', 0, 4200)]);
    assert.equal(value.sampleBatchId, 'b3');
    assert.equal(value.previewStep, 2);
    assert.equal(value.previewHasNew, false);
    assert.equal(value._sampleOverviewBatches()[dir === 'desc' ? 0 : 2].id, 'b3');
    value._sampleOverviewAtEnd = false;
    value._replacePreviewItems([...value.previews, image('b4', 0, 4200)]);
    assert.equal(value.sampleBatchId, 'b3');
    assert.equal(value.previewStep, 2);
    assert.equal(value.previewHasNew, true);
    value.setSampleBatchSort(dir === 'asc' ? 'desc' : 'asc');
    assert.equal(value._sampleOverviewAtEnd, false);
    assert.equal(value.previewHasNew, true);
    value._replacePreviewItems([...value.previews, image('b5', 0, 4200)]);
    assert.equal(value.sampleBatchId, 'b3');
    assert.equal(value.previewStep, 2);
  }
});

test('late manifests can rename a batch without moving an open viewer to another image', () => {
  const old = image('b1', 0, 4200, {sample: {batch_id: 'legacy:b1', comparable: false}});
  const later = image('b2', 0, 4200);
  const value = app([old, later]);
  value._activateOverviewBatch(value._sampleDataModel().byBatch.get('legacy:b1')); value.previewLightboxOpen = true;
  const recorded = {...old, sample: {...image('b1', 0, 4200).sample}};
  value._replacePreviewItems([recorded, later, image('b3', 0, 4200)]);
  assert.equal(value.previewStep, 0);
  assert.equal(value.sampleBatchId, 'b1');
  assert.equal(value.previewHasNew, true);
});

test('batch navigation preserves prompt and seed across a parameter change without treating it as comparable', () => {
  const value = app([image('b1', 0, 4200), image('b1', 1, 4201, {params: {cfg_scale: 7}}), image('b2', 1, 4201)]);
  assert.equal(value.previewStep, 2);
  value._activateOverviewBatch(value._sampleDataModel().byBatch.get('b1'));
  assert.equal(value.previewStep, 1);
  value._activateOverviewBatch(value._sampleDataModel().byBatch.get('b2'));
  assert.equal(value.previewStep, 2);
  assert.deepEqual(value._previewLightboxIndices(), [1, 2]);
});

test('multiple references keep selection order, deduplicate files, and can be removed independently', () => {
  const value = app(['b1', 'b2', 'b3', 'b4'].map(batch => image(batch, 0, 4200)));
  const [first, second, third] = value.previews;
  assert.equal(value.pinPreviewReference(1), true);
  assert.equal(value.pinPreviewReference(first), true);
  assert.equal(value.pinPreviewReference(2), true);
  assert.equal(value.previewStep, 3, 'fixing files never selects the comparison image');
  assert.deepEqual(value.previewReferences, [second, first, third]);
  value.selectPreviewComparisonCurrent(3);
  assert.equal(value.previewComparisonWaiting, false);
  assert.equal(value.pinPreviewReference(1), true);
  assert.equal(value.previewComparisonWaiting, true, 'a new pin action always awaits an explicit image selection');
  assert.deepEqual(value.previewReferences, [second, first, third], 'fixing an existing file does not reorder or duplicate it');
  assert.equal(value.unpinPreviewReference(first.path), true);
  assert.deepEqual(value.previewReferences, [second, third]);
  assert.equal(value.unpinPreviewReference('missing'), false);
  assert.equal(value.unpinPreviewReference(second.path), true);
  assert.equal(value.unpinPreviewReference(third.path), true);
  assert.equal(value.previewCompareActive, false);
  assert.equal(value.previewComparisonWaiting, false);
  assert.deepEqual(value.previewReferences, []);
  assert.deepEqual(value._previewReferenceEntries, []);
});

test('each fixed file invalidates independently while other references keep their exact identities and order', () => {
  for (const change of ['removed', 'duplicate', 'conditions', 'sampling-point', 'metadata']) {
    const value = app(['b1', 'b2', 'b3', 'b4'].map(batch => image(batch, 0, 4200)));
    value.previewLightboxOpen = true;
    value.pinPreviewReference(3); value.pinPreviewReference(1); value.pinPreviewReference(2);
    value.selectPreviewComparisonCurrent(0);
    const [current, second, third, invalid] = value.previews;
    const replacement = {...second, version: '2', url: '/second-v2.png'};
    let updated = [current, replacement, third, invalid];
    if (change === 'removed') updated.pop();
    if (change === 'duplicate') updated.push({...invalid});
    if (change === 'conditions') updated[3] = image('b4', 0, 4200, {params: {cfg_scale: 7}});
    if (change === 'sampling-point') updated[3] = {...invalid, sample: {...invalid.sample, batch_id: 'b5'}};
    if (change === 'metadata') updated[3] = {...invalid, sample: {...invalid.sample, params: {...invalid.sample.params, diagnostic: 'changed'}}};
    value._replacePreviewItems(updated);
    assert.equal(value.previewCompareActive, true, change);
    assert.equal(value.previewComparisonWaiting, false, change);
    assert.deepEqual(value.previewReferences, [replacement, third], change);
    assert.equal(value.previewReferences[0], replacement, change);
    assert.equal(value.previews[value.previewStep], current, change);
  }
});

test('a stale file object cannot pin overwritten metadata or change a valid explicit selection', () => {
  const value = app(['b1', 'b2', 'b3'].map(batch => image(batch, 0, 4200)));
  const stale = value.previews[1];
  value.pinPreviewReference(2); value.selectPreviewComparisonCurrent(0);
  value.previews = [value.previews[0], image('b2', 0, 4200, {params: {cfg_scale: 7}}), value.previews[2]];
  assert.equal(value.pinPreviewReference(stale), false);
  assert.deepEqual(value.previewReferences, [value.previews[2]]);
  assert.equal(value.previewComparisonWaiting, false);
  assert.equal(value.previewStep, 0);
});

test('comparison exits on changed prompt seed or generation conditions and stays off on return', () => {
  const incompatible = [image('b3', 1, 4200), image('b3', 0, 4201), image('b3', 0, 4200, {params: {cfg_scale: 7}}),
    image('b3', 0, 4200, {params: {prompt: 'changed prompt'}}),
    image('b3', 0, 4200, {params: {negative_prompt: 'changed negative'}})];
  for (const target of incompatible) {
    const value = app([image('b1', 0, 4200), image('b2', 0, 4200), target]);
    value.previewStep = 1; value.startPreviewComparison();
    value.selectPreviewComparisonCurrent(2);
    assert.equal(value.previewCompareActive, false);
    assert.deepEqual(value.previewReferences, []);
    value.previewStep = 1; value._syncPreviewReference();
    assert.equal(value.previewCompareActive, false);
  }
});

test('twenty legacy filename epochs with one prompt and seed support manual fixed comparison without becoming automatically comparable', () => {
  const previews = Array.from({length: 20}, (_, index) => legacyImage(index + 1));
  const value = app(previews), before = JSON.stringify(previews);
  assert.equal(value._previewLightboxIndices().length, 20);
  assert.equal(value._previewComparisonKey(value.previews[19]), '');
  assert.equal(value.canCompareCurrentPreview(), true);
  assert.equal(value.startPreviewComparison(), true);
  assert.equal(value.previewReferences[0], value.previews[19]);
  assert.equal(value.previewStep, 19);
  assert.equal(value.previewComparisonWaiting, true);
  value.selectPreviewComparisonCurrent(18);
  assert.equal(value.previewStep, 18);
  assert.equal(value.setCurrentPreviewAsReference(), true);
  assert.deepEqual(value.previewReferences, [value.previews[19], value.previews[18]]);
  assert.equal(value.previewStep, 18);
  assert.equal(value.previewComparisonWaiting, true);
  value.selectPreviewComparisonCurrent(19);
  assert.equal(value._sampleRecord(value.previewReferences[0]).comparable, false);
  assert.equal(JSON.stringify(previews), before, 'manual viewing must not manufacture sample metadata');
  const info = value._previewGenerationInfoHtml(value.previewReferences[0]);
  assert.doesNotMatch(info, /sampleUnverifiedHint/);
  assert.match(info, /2333/);
  assert.doesNotMatch(info, /sampleAxisSteps|sampleAxisCfg|sampleImageSize/);
});

test('legacy fixed files keep their exact identity on version updates and exit on metadata mutations or deletion', () => {
  for (const change of ['version', 'seed', 'params', 'source', 'removed', 'duplicate-reference', 'duplicate-target']) {
    const value = app([legacyImage(1), legacyImage(2), legacyImage(3)]);
    value.previewLightboxOpen = true; value.startPreviewComparison();
    value.selectPreviewComparisonCurrent(1);
    const [first, target, reference] = value.previews;
    const sample = value._sampleRecord(reference);
    let updated = [first, target, {...reference, version: '2', url: reference.url + '?v=2'}];
    if (change === 'seed') updated[2].sample = {...sample, seed: '9999'};
    if (change === 'params') updated[2].sample = {...sample, params: {cfg_scale: 7}};
    if (change === 'source') updated[2].sample = {...sample, metadata_source: 'recorded'};
    if (change === 'removed') updated = [first, target];
    if (change === 'duplicate-reference') updated.push({...reference});
    if (change === 'duplicate-target') updated.push({...target});
    value._replacePreviewItems(updated);
    if (change === 'version') {
      assert.equal(value.previewCompareActive, true);
      assert.equal(value.previewReferences[0], updated[2]);
      assert.equal(value.previewReferences[0].version, '2');
      value.resetSampleBrowser();
      assert.equal(value.previewCompareActive, false);
      assert.deepEqual(value.previewReferences, []);
    } else {
      assert.equal(value.previewCompareActive, false, change);
      assert.deepEqual(value.previewReferences, []);
    }
  }
});

test('a missing ambiguous or condition-replaced reference never falls back to another matching image', () => {
  for (const change of ['removed', 'duplicate', 'conditions', 'sampling-point']) {
    const value = app(['b1', 'b2', 'b3'].map(batch => image(batch, 0, 4200)));
    value.previewLightboxOpen = true; value.startPreviewComparison();
    value.selectPreviewComparisonCurrent(1);
    const [first, current, reference] = value.previews;
    const updated = change === 'removed' ? [first, current] : change === 'duplicate'
      ? [first, reference, {...reference}, current] : change === 'sampling-point'
        ? [first, {...reference, sample: {...reference.sample, batch_id: 'b4'}}, current]
        : [first, image('b3', 0, 4200, {params: {cfg_scale: 7}}), current];
    value._replacePreviewItems(updated);
    assert.equal(value.previewCompareActive, false);
    assert.deepEqual(value.previewReferences, []);
  }
});

test('lightbox history skips a missing seed and a changed negative prompt instead of using batch navigation fallbacks', () => {
  const value = app([image('b1', 1, 4201), image('b2', 1, 4200),
    image('b3', 1, 4201, {sample: {prompt_id: 'different-negative'}}), image('b4', 1, 4201)]);
  assert.equal(value.previewStep, 3);
  assert.deepEqual(value._previewLightboxIndices(), [0, 3]);
  value._activateOverviewBatch(value._sampleDataModel().byBatch.get('b2'));
  assert.equal(value.previewStep, 1, 'the whole-batch browser can still display an available prompt with another seed');
});

test('a visible weak-network thumbnail can retry after failure without scrolling out of view', async () => {
  const value = app([]), observed = new Set(); let fetched = 0;
  value.weakNetworkMode = true; value._previewMediaQueue = []; value._previewMediaObjectUrls = [];
  value._previewMediaGeneration = 0; value._previewMediaLoading = false; value._previewMediaPaused = false;
  value.currentRoute = 'monitor-dashboard'; value.monitorTab = 'samples';
  const image = {isConnected: true, dataset: {previewUrl: '/retry?v=1'}, closest: () => ({classList: {add() {}}})};
  const root = {querySelectorAll: () => [image]};
  const previous = {fetch: global.fetch, observer: global.IntersectionObserver, create: URL.createObjectURL, setTimeout: global.setTimeout};
  let retry;
  global.setTimeout = callback => { retry = callback; return 1; };
  value.scheduleRender = () => {
    value._previewMediaRetryNeeded = false;
    value.schedulePreviewMediaLoads(root);
  };
  global.IntersectionObserver = class {
    constructor(callback) {this.callback = callback;}
    observe(target) {if (observed.has(target)) return; observed.add(target); queueMicrotask(() => this.callback([{target, isIntersecting: true}]));}
    unobserve(target) {observed.delete(target);}
    disconnect() {observed.clear();}
  };
  global.fetch = async () => {if (++fetched === 1) throw new Error('temporary'); return {ok: true, blob: async () => ({})};};
  URL.createObjectURL = () => 'blob:retry';
  try {
    value.schedulePreviewMediaLoads(root); await new Promise(resolve => setImmediate(resolve));
    assert.equal(fetched, 1); assert.equal(value._previewMediaRetryNeeded, true);
    assert.equal(observed.has(image), false, 'the next observe must produce a fresh visible entry');
    assert.equal(typeof retry, 'function');
    retry(); await new Promise(resolve => setImmediate(resolve));
    assert.equal(fetched, 2); assert.equal(image.src, 'blob:retry');
  } finally {
    global.fetch = previous.fetch; global.IntersectionObserver = previous.observer;
    URL.createObjectURL = previous.create; global.setTimeout = previous.setTimeout;
  }
});

test('adjacent uint64 seeds remain different cases and cannot be paired after JavaScript integer rounding', () => {
  const first = '18446744073709551614', second = '18446744073709551615';
  const value = app([image('b1', 0, first), image('b2', 0, second), image('b3', 0, first)]);
  assert.deepEqual(value._previewLightboxIndices(), [0, 2]);
  value.startPreviewComparison();
  value.selectPreviewComparisonCurrent(1);
  assert.equal(value.previewCompareActive, false, 'an adjacent uint64 seed cannot join the fixed comparison');
});
