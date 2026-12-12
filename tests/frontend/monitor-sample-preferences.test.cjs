const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadGlobalFrontend, composeMixins} = require('./helpers.cjs');

global.document = {getElementById: () => null};
loadGlobalFrontend(['shared/utils', 'monitor/previews', 'monitor/artifacts-render']);

const preferenceKey = 'anima-sample-view';

function storage(initial = null) {
  const values = new Map(initial === null ? [] : [[preferenceKey, initial]]), writes = [];
  return {values, writes,
    getItem(key) {assert.equal(key, preferenceKey); return values.get(key) ?? null;},
    setItem(key, value) {assert.equal(key, preferenceKey); values.set(key, value); writes.push(JSON.parse(value));},
  };
}

function withStorage(value, callback) {
  const previous = Object.getOwnPropertyDescriptor(global, 'localStorage');
  Object.defineProperty(global, 'localStorage', {configurable: true, value});
  try {return callback();}
  finally {
    if (previous) Object.defineProperty(global, 'localStorage', previous);
    else delete global.localStorage;
  }
}

function app() {
  const value = composeMixins(window.utilsMixin, window.monitorPreviewsMixin, window.monitorArtifactsRenderMixin, {
    previews: [], previewsVersion: 0, previewStep: 0,
    currentOutputRunDir: 'output/test', weakNetworkMode: false,
    t: key => key, renderDashboard() {},
  });
  value.resetSampleBrowser();
  return value;
}

function settings(value) {
  return {sidebar: value.sampleSidebarVisible, viewerTimeline: value.previewViewTimelineVisible,
    sort: value.sampleBatchSortDir};
}

test('explicit loss sorting persists across reloads and legacy preferences migrate cleanly', () => {
  const saved = storage(JSON.stringify({sort: 'asc'}));
  withStorage(saved, () => {
    const value = app();
    value.setSampleBatchSort('loss-overall-desc');
    assert.equal(value.sampleSortAscending, false);

    const reopened = app();
    assert.equal(reopened.sampleBatchSortDir, 'loss-overall-desc');
    assert.equal(reopened.sampleSortAscending, false);
    reopened.setSampleBatchSort('asc');
    assert.equal(reopened.sampleSortAscending, true);
  });

  withStorage(storage(JSON.stringify({sort: 'loss-overall', lossAscending: false})), () => {
    const migrated = app();
    assert.equal(migrated.sampleBatchSortDir, 'loss-overall-desc');
    assert.equal(migrated.sampleSortAscending, false);
  });

  withStorage(storage(JSON.stringify({sort: 'loss-overall'})), () => {
    const migratedDefault = app();
    assert.equal(migratedDefault.sampleBatchSortDir, 'loss-overall-asc');
    assert.equal(migratedDefault.sampleSortAscending, true);
  });
});

test('storage read and write failures do not interrupt reset, timeline controls or sorting', () => {
  const unavailable = {getItem() {throw new Error('storage is blocked');}, setItem() {throw new Error('quota exceeded');}};
  withStorage(unavailable, () => {
    const value = app();
    assert.doesNotThrow(() => value.resetSampleBrowser());
    assert.doesNotThrow(() => value.toggleSampleSidebar());
    assert.doesNotThrow(() => value.togglePreviewViewTimeline());
    assert.doesNotThrow(() => value.setSampleBatchSort('asc'));
    assert.deepEqual(settings(value), {sidebar: false, viewerTimeline: false, sort: 'asc'});
  });
});

test('changing comparison orientation preserves all four panes and saves the choice without rebuilding images', () => {
  const saved = storage(), previousDocument = global.document;
  const classes = new Set();
  const items = Array.from({length: 4}, () => {
    const properties = new Map();
    return {style: {setProperty: (key, value) => properties.set(key, value), removeProperty: key => properties.delete(key), getPropertyValue: key => properties.get(key)},
      querySelector: () => ({naturalWidth: 1024, naturalHeight: 1024})};
  });
  const panes = {scrollLeft: 250, scrollTop: 120, clientWidth: 1400, clientHeight: 700,
    querySelectorAll: () => items,
    classList: {toggle: (key, value) => value ? classes.add(key) : classes.delete(key)}};
  const references = {parentElement: panes, children: [{}, {}, {}], replaceChildren() {}};
  global.document = {getElementById: id => id === 'previewReferencePanes' ? references : null};
  try {
    withStorage(saved, () => {
      const value = app(); value.previewStep = 4;
      value.constrainPreviewView = value.syncPreviewPromptBar = () => {};
      value._layoutPreviewComparisonPanes(4);
      assert(items.every(item => parseFloat(item.style.getPropertyValue('--preview-pane-width')) > 0));
      assert.equal(classes.has('is-vertical'), false);
      value.setPreviewComparisonLayout('vertical');
      assert.equal(classes.has('is-vertical'), true);
      assert(items.every(item => parseFloat(item.style.getPropertyValue('--preview-pane-height')) === panes.clientHeight), 'four vertical images keep their individual fit size and scroll');
      const four = items.splice(2);
      value._layoutPreviewComparisonPanes(2);
      const pairHeight = items.reduce((sum, item) => sum + parseFloat(item.style.getPropertyValue('--preview-pane-height')), 12);
      assert(pairHeight <= panes.clientHeight, 'two vertical images fit in the viewport together');
      items.push(...four);
      assert.equal(panes.scrollLeft, 0); assert.equal(panes.scrollTop, 0);
      assert.equal(value.previewStep, 4);
      assert.equal(saved.writes.at(-1).comparisonLayout, 'vertical');
      assert.equal(app().previewComparisonLayout, 'vertical');
      value.setPreviewComparisonLayout('horizontal');
      assert.equal(classes.has('is-vertical'), false);
      value.setPreviewComparisonLayout('grid');
      assert.equal(saved.writes.length, 2);
      assert.equal(references.children.length, 3);
    });
  } finally {global.document = previousDocument;}
});
