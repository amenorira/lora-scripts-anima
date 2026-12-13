const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadGlobalFrontend, composeMixins} = require('./helpers.cjs');
loadGlobalFrontend(['shared/utils', 'monitor/previews', 'monitor/artifacts-render']);
global.document = {getElementById: () => null};

const close = (actual, expected) => assert(Math.abs(actual - expected) < 0.00001, `${actual} != ${expected}`);

function gridFixture() {
  let columns = 6, cardWidth = 180, scroll = 2160;
  const groups = [], items = [];
  const grid = {isConnected: true, clientHeight: 600, scrollLeft: 0,
    get clientWidth() {return columns * (cardWidth + 12);},
    get scrollHeight() {return Math.ceil(items.length / columns) * (cardWidth + 48);},
    get scrollTop() {return Math.max(0, Math.min(this.scrollHeight - this.clientHeight, scroll));},
    set scrollTop(value) {scroll = Math.max(0, Math.min(this.scrollHeight - this.clientHeight, value));},
    getBoundingClientRect() {return {top: 100, bottom: 700, left: 0, right: this.clientWidth};},
    contains: item => items.includes(item),
    querySelectorAll: selector => selector === '.m-sample-batch' ? groups : items,
    querySelector: () => null};
  for (let index = 0; index < 80; index++) {
    const group = {dataset: {batchId: 'b' + index}, querySelectorAll: () => [item], querySelector: () => item};
    const item = {dataset: {previewPath: 'p' + index, sampleTileKey: 't' + index, batchId: 'b' + index},
      classList: {contains: () => false}, getAnimations: () => [], closest: () => group,
      getBoundingClientRect() {
        const top = 100 + Math.floor(index / columns) * (cardWidth + 48) - grid.scrollTop, left = (index % columns) * (cardWidth + 12);
        return {top, bottom: top + cardWidth + 36, left, right: left + cardWidth, width: cardWidth, height: cardWidth + 36};
      }};
    item.querySelector = () => ({querySelector: () => item});
    groups.push(group); items.push(item);
  }
  return {grid, items, setColumns(value, width = cardWidth) {columns = value; cardWidth = width;}};
}

test('reflow retains a visible selected card or the browsing anchor and repeated toggles do not drift', () => {
  const {grid, items, setColumns} = gridFixture(), layout = window.AnimaSampleLayout;
  const selected = layout.captureAnchor(grid, items[61]);
  setColumns(4); const selectedResult = layout.restoreAnchor(grid, selected);
  close(items[61].getBoundingClientRect().top - 100, selected.offset);
  setColumns(6); layout.restoreAnchor(grid, selectedResult);
  grid.scrollTop = 2160;
  let anchor = layout.captureAnchor(grid, items[0]);
  const original = {...anchor}, originalScroll = grid.scrollTop;
  for (let count = 0; count < 5; count++) {
    setColumns(4); anchor = layout.restoreAnchor(grid, anchor);
    anchor = layout.captureAnchor(grid, null, anchor);
    assert.equal(anchor.key, original.key);
    setColumns(6); anchor = layout.restoreAnchor(grid, anchor);
    close(grid.scrollTop, originalScroll);
    anchor = layout.captureAnchor(grid, null, anchor);
  }
  const remembered = layout.restoreAnchor(grid, anchor);
  grid.scrollTop += 600;
  assert.notEqual(layout.captureAnchor(grid, null, remembered).key, original.key, 'manual scrolling releases the cached semantic anchor');
});

test('only a stationary primary press on workspace background clears the preview', () => {
  const previousDocument = global.document;
  const {grid} = gridFixture(), handlers = new Map();
  const panel = {querySelector: () => grid, contains: () => true};
  global.document = {getElementById: () => null, addEventListener: (type, handler) => handlers.set(type, handler), removeEventListener() {}};
  const value = composeMixins(window.monitorPreviewsMixin, window.monitorArtifactsRenderMixin);
  try {
    value._connectSampleExpansionUI(panel);
    const event = {target: grid, button: 0, pointerId: 1, clientX: 30, clientY: 120};
    for (const kind of ['click', 'drag', 'image', 'secondary', 'cancel', 'scrollbar']) {
      value.sampleSidebarOpen = true;
      handlers.get('pointerdown')({...event, target: kind === 'image' ? {} : grid,
        button: kind === 'secondary' ? 2 : 0, clientX: kind === 'scrollbar' ? grid.clientWidth + 1 : 30});
      if (kind === 'drag') handlers.get('pointermove')({...event, clientX: 50});
      if (kind === 'cancel') handlers.get('pointercancel')(event);
      handlers.get('click')(event);
      assert.equal(value.sampleSidebarOpen, kind !== 'click', kind);
      assert.equal(value.sampleSidebarVisible, true, kind);
    }
  } finally {value._disconnectSampleExpansionUI(); global.document = previousDocument;}
});
