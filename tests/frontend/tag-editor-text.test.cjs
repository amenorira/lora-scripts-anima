const test = require('node:test');
const assert = require('node:assert/strict');
const { loadTagEditor, loadFrontend, readRepo } = require('./helpers.cjs');

function fixture(raw = '  原文,  with commas\r\n\r\n末段  \r\n') {
  const context = { window: {}, setTimeout, clearTimeout };
  loadTagEditor( context);
  const app = Object.assign({}, context.window.tagEditorMixin, {
    tagEditorImages: [{ path: 'a', tags: raw }], tagEditorOriginal: { a: raw }, tagEditorSelected: ['a'],
    tagEditorHistory: [], _teHistoryState: {}, _teEditVersions: {}, _tePendingTextEdits: {},
    _teInvalidateFilter() {}, _teInvalidateDiff() {}, _teUpdateFreq() {}, tagDictionarySyncChips() {},
    _teRemoveDraft() {}, _updateEditorPanel() {}, t: key => key, toast() {},
    tagEditorSchedulePageFetch() {},
  });
  return { app, context };
}

test('textarea input preserves raw whitespace, BOM and CRLF through undo and redo', () => {
  const raw = '\uFEFF  原文,  with commas\r\n\r\n末段  \r\n';
  const { app } = fixture(raw);
  app.tagEditorDetailText = raw.replace(/\r\n/g, '\n').replace('末段', '修改后的段落');
  app.tagEditorDetailTextChange();
  app._teFlushAllPendingTextEdits();
  const edited = raw.replace('末段', '修改后的段落');
  assert.equal(app.tagEditorImages[0].tags, edited);
  app.tagEditorUndo();
  assert.equal(app.tagEditorImages[0].tags, raw);
  app.tagEditorRedo();
  assert.equal(app.tagEditorImages[0].tags, edited);
});

test('description mode protects prose from tag entry points and does not change text or redo', async () => {
  const { app } = fixture();
  const raw = app.tagEditorImages[0].tags;
  app.tagEditorDetailText = raw.replace('原文', '编辑'); app.tagEditorDetailTextChange();
  app.tagEditorSetWorkMode('text');
  assert.equal(app.tagEditorHistory.length, 1);
  app.tagEditorUndo();
  for (const action of ['tagEditorAddTagToSelected', 'tagEditorRemoveTagFromSelected', 'tagEditorPasteTagsToSelected',
    'tagEditorApplyQuickRemove', 'tagEditorDetailDrop', 'tagEditorCtxAddAll', 'tagEditorCtxDeleteTag',
    'tagEditorFinishInlineEdit', 'tagEditorRemoveBracketEscapes']) await app[action]('原文');
  app.batchAddInput = 'bad'; app.tagEditorBatchAdd();
  app.batchRemoveInput = '原文'; app.tagEditorBatchRemove();
  app.batchOldTag = '原文'; app.batchNewTag = 'bad'; app.tagEditorBatchReplace();
  assert.equal(app.tagEditorImages[0].tags, raw);
  assert.equal(app.tagEditorDetailView, 'text');
  assert.equal(app.tagEditorGetSelectedTags().length, 0);
  assert.equal(app.tagEditorGetSelectedStats().length, 0);
  app.tagEditorSetDetailView('chip'); assert.equal(app.tagEditorDetailView, 'text');
  app.tagEditorSetWorkMode('tags'); app.tagEditorSetDetailView('text');
  assert.equal(app.tagEditorAllowsTagOps(), true);
  app.tagEditorRedo(); assert.equal(app.tagEditorImages[0].tags, raw.replace('原文', '编辑'));
});

test('IME commits completed text once and pending input is recorded before switching view', () => {
  const { app } = fixture('原文');
  const target = {value:'原文zhong',composing:true};
  app.tagEditorDetailTextChange({target,isComposing:true});
  assert.equal(app.tagEditorImages[0].tags, '原文');
  target.value = '原文中文'; target.composing = false;
  app.tagEditorDetailTextChange({target});
  app.tagEditorSetDetailView('chip');
  assert.equal(app.tagEditorHistory.length, 1);
  assert.equal(app.tagEditorImages[0].tags, '原文中文');
  app.tagEditorUndo(); assert.equal(app.tagEditorImages[0].tags, '原文');
  app.tagEditorRedo(); assert.equal(app.tagEditorImages[0].tags, '原文中文');
});

test('tagEditorHandleKeydown short-circuits on other routes, autocomplete binds listeners on demand, and resize uses rAF', () => {
  const indexHtml = readRepo('frontend/index.html');
  assert.ok(indexHtml.includes('<template x-if="tagEditorAllowsTagOps() && tagEditorDetailView === \'chip\'">'),
    'hidden tag editor chip list uses x-if');
  assert.ok(!indexHtml.includes('@scroll.window.capture="tagEditorRefreshSuggestPosition($event)"'));
  assert.ok(!indexHtml.includes('@scroll.window.capture="positionPromptWorkbenchTagSuggestions($event)"'));

  const winListeners = [];
  const frames = new Map();
  let nextFrame = 0;
  let rectCalls = 0;
  const mainEl = {
    clientWidth: 1200,
    getBoundingClientRect() { rectCalls++; return { left: 100, right: 1300 }; },
  };
  const bodyClasses = new Set();
  const context = {
    window: {
      innerWidth: 1400,
      innerHeight: 900,
      addEventListener(type, fn, opts) {
        winListeners.push({ type, fn, capture: typeof opts === 'object' ? !!opts.capture : !!opts, passive: typeof opts === 'object' ? !!opts.passive : false });
      },
      removeEventListener(type, fn, opts) {
        const cap = typeof opts === 'object' ? !!opts.capture : !!opts;
        const idx = winListeners.findIndex(l => l.type === type && l.fn === fn && l.capture === cap);
        if (idx >= 0) winListeners.splice(idx, 1);
      },
    },
    document: {
      body: { classList: { add: c => bodyClasses.add(c), remove: c => bodyClasses.delete(c) } },
      querySelector: sel => (sel === '.te-main[data-te-main="active"]' ? mainEl : null),
    },
    requestAnimationFrame(cb) { const id = ++nextFrame; frames.set(id, cb); return id; },
    cancelAnimationFrame(id) { frames.delete(id); },
    setTimeout,
    clearTimeout,
  };
  loadFrontend(['tag-dictionary/lib', 'tag-dictionary/index'], context);
  loadTagEditor(context);
  const app = Object.assign({}, context.window.tagEditorMixin, {
    currentRoute: 'train-basic',
    $nextTick: cb => cb(),
    tagDictionaryCloseHover() {},
  });

  // 1. Keydown exits before touching e.target.closest('dialog[open]') when not on tagEditor route.
  let closestCalled = false;
  app.tagEditorHandleKeydown({
    defaultPrevented: false,
    key: 'Escape',
    target: { closest() { closestCalled = true; return null; } },
  });
  assert.equal(closestCalled, false, 'non-tagEditor route returns before closest(dialog[open])');

  // 2. Autocomplete binds scroll/resize only while suggestions are non-empty and unbinds on close.
  const box = { left: 20, top: 100, bottom: 130, width: 200 };
  app._teSuggestInputEl = { isConnected: true, getBoundingClientRect: () => box };
  assert.equal(winListeners.length, 0);
  app._teSetSuggestions([{ insert: '1girl', label: '1girl' }], 20);
  assert.equal(winListeners.length, 2);
  assert.ok(winListeners.some(l => l.type === 'scroll' && l.capture && l.passive));
  assert.ok(winListeners.some(l => l.type === 'resize'));
  app._teCloseSuggestions();
  assert.equal(winListeners.length, 0);

  // 3. Horizontal resize caches geometry on start, throttles via rAF, and commits final width on stop.
  app.tagEditorStartResize({ button: 0 }, 'right');
  assert.equal(rectCalls, 1);
  app.tagEditorResize({ clientX: 950 });
  app.tagEditorResize({ clientX: 900 });
  assert.equal(rectCalls, 1, 'mousemove/pointermove does not re-read getBoundingClientRect');
  assert.equal(frames.size, 1, 'multiple moves coalesce into one rAF');
  // Stop cancels pending rAF and commits final width immediately (1300 - 900 = 400).
  app.tagEditorStopResize();
  assert.equal(frames.size, 0);
  assert.equal(app.tagEditorRightWidth, 400);

  // 4. Vertical preview resize throttles via rAF and commits final ratio on stop.
  const preview = { clientHeight: 200 }, lower = { clientHeight: 200 };
  const panel = { querySelector: sel => (sel === '.te-editor-preview' ? preview : lower) };
  app.tagEditorStartPreviewResize({
    button: 0,
    clientY: 200,
    pointerId: 1,
    preventDefault() {},
    currentTarget: { closest: () => panel, setPointerCapture() {} },
  });
  app.tagEditorMovePreviewResize({ clientY: 240 });
  app.tagEditorMovePreviewResize({ clientY: 280 });
  assert.equal(frames.size, 1);
  app.tagEditorStopPreviewResize();
  assert.equal(frames.size, 0);
  assert.equal(app.tagEditorPreviewRatio, 0.7);
});

test('tag editor rAF drag callbacks match reactive Alpine proxy on both normal and fallback resize paths', () => {
  const frames = new Map();
  let nextFrame = 0;
  const mainEl = {
    clientWidth: 1200,
    getBoundingClientRect: () => ({ left: 100, right: 1300 }),
  };
  const ctx = loadFrontend(['vendor/alpine.min', 'tag-editor/view'], {
    window: {
      Element: class {},
      AnimaImageViewport: { create: () => ({}) },
      addEventListener() {},
      removeEventListener() {},
    },
    document: {
      body: { classList: { add() {}, remove() {} } },
      createElement: () => ({}),
      querySelector: sel => (sel === '.te-main[data-te-main="active"]' ? mainEl : null),
      getElementById: () => null,
      querySelectorAll: () => [],
    },
    MutationObserver: class {},
    queueMicrotask() {},
    requestAnimationFrame: cb => { const id = ++nextFrame; frames.set(id, cb); return id; },
    cancelAnimationFrame: id => { frames.delete(id); },
  });
  const flushFrames = () => {
    for (const [id, cb] of [...frames]) {
      if (!frames.delete(id)) continue;
      cb();
    }
  };
  const app = ctx.window.Alpine.reactive(Object.assign({}, ctx.window.tagEditorView, {
    tagEditorLeftCollapsed: false,
    tagDictionaryCloseHover() {},
    tagEditorRefreshSuggestPosition() {},
  }));

  // Normal startResize -> resize -> rAF flush updates width live under Alpine.reactive.
  app.tagEditorStartResize({ button: 0 }, 'right');
  app.tagEditorResize({ clientX: 920 });
  flushFrames();
  assert.equal(app.tagEditorRightWidth, 380);
  app.tagEditorStopResize();

  // Fallback path (when _teResizeDrag is null on resize entry) must re-read reactive proxy so rAF does not abort.
  app.tagEditorResizing = true;
  app._teResizeSide = 'right';
  app._teResizeDrag = null;
  app.tagEditorResize({ clientX: 880 });
  flushFrames();
  assert.equal(app.tagEditorRightWidth, 420);
  app.tagEditorStopResize();

  // Vertical preview resize rAF callback updates ratio live under Alpine.reactive.
  const preview = { clientHeight: 200 }, lower = { clientHeight: 200 };
  const panel = { querySelector: sel => (sel === '.te-editor-preview' ? preview : lower) };
  app.tagEditorStartPreviewResize({
    button: 0,
    clientY: 200,
    pointerId: 1,
    preventDefault() {},
    currentTarget: { closest: () => panel, setPointerCapture() {} },
  });
  app.tagEditorMovePreviewResize({ clientY: 260 });
  flushFrames();
  assert.equal(app.tagEditorPreviewRatio, 0.65);
  app.tagEditorStopPreviewResize();
});
