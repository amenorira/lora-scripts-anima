const test = require('node:test');
const assert = require('node:assert/strict');
const { loadTagEditor } = require('./helpers.cjs');

function fixture() {
  const pending = [];
  const context = { window: {}, document: { hidden: false }, URLSearchParams, AbortController, setTimeout, clearTimeout,
    fetch(url, options) { return new Promise((resolve, reject) => pending.push({ url, options, resolve, reject })); } };
  loadTagEditor( context);
  const app = Object.assign({}, context.window.tagEditorMixin, {
    tagEditorSessionId: 'A', tagEditorImages: [], tagEditorPageItems: [],
    tagEditorOriginal: {}, _teEditVersions: {}, _teCaptionRevisions: {}, _tePathIndex: {}, _tePageCache: {},
    _tdRequestChips() {}, _teInvalidateFilter() {}, _teFlushAllPendingTextEdits() {}, _updateEditorPanel() {},
    toast() { throw new Error('Unexpected toast'); }, t: key => key,
  });
  const reply = (index, data) => pending[index].resolve({ json: async () => ({ status: 'success', data }) });
  return { app, context, pending, reply };
}

test('multi-selection filters the complete tag list before limiting the display', () => {
  const {app} = fixture();
  const tags = Array.from({length: 255}, (_, i) => 'tag_' + i);
  app._teMergeSessionItems([
    {path: '/a', tags: ['shared', ...tags].join(', ')},
    {path: '/b', tags: 'shared, shared'},
    {path: '/c', tags: 'other'},
  ], true);
  app.tagEditorSelected = ['/a', '/b'];
  assert.equal(app.tagEditorGetDisplaySelectedStats().length, 200);
  assert.equal(app.tagEditorGetSelectedStats().length, 256);
  app.tagEditorBatchTagFilter = 'partial';
  app.tagEditorSelectedTagLimit += 200;
  assert.deepEqual(Array.from(app.tagEditorGetDisplaySelectedStats(), item => item.tag), tags);
  app.tagEditorBatchTagFilter = 'shared';
  assert.deepEqual(Array.from(app.tagEditorGetDisplaySelectedStats(), item => item.tag), ['shared']);
  app.tagEditorToggleSelect('/b');
  app.tagEditorToggleSelect('/c');
  assert.equal(app.tagEditorGetDisplaySelectedStats().length, 0);
  assert.deepEqual(Array.from(app.tagEditorGetBatchTargets(), item => item.path), ['/a', '/c']);
});

test('external refresh keeps a pending draft and its save revision while updating clean selections', async () => {
  const { app, pending, reply } = fixture();
  app.currentRoute = 'tagEditor';
  app._teExternalGeneration = 1;
  app._teApplyTagFreq = () => {};
  app.tagEditorSchedulePageFetch = () => {};
  const updatedPanels = [];
  app._updateEditorPanel = () => updatedPanels.push(app.tagEditorGetSelectedImg().tags);
  app._teMergeSessionItems([
    { path: '/a', tags: 'original', caption_revision: 'before' },
    { path: '/b', tags: 'clean', caption_revision: 'b1' },
  ], true);
  app.tagEditorSelected = ['/b'];
  const checking = app._teCheckExternalChanges();
  assert.match(pending[0].url, /refresh\?since_generation=1$/);
  app._teApplySessionPage({
    generation: 2, items: [{ path: '/a', tags: 'external', caption_revision: 'after' }],
  }, false);
  assert.equal(app._teFindByPath('/a').tags, 'original');
  app._teFindByPath('/a').tags = '\uFEFFdraft\r\n';
  reply(0, {
    generation: 2, revision: 'dataset2', count: 2, no_tag_count: 0, tags: [], removed_paths: [],
    changed_images: [
      { path: '/a', tags: 'external', caption_revision: 'after' },
      { path: '/b', tags: 'new clean', caption_revision: 'b2' },
    ],
  });
  await checking;
  assert.equal(app._teFindByPath('/a').tags, '\uFEFFdraft\r\n');
  assert.equal(app.tagEditorOriginal['/a'], 'external');
  assert.equal(app._teCaptionRevisions['/a'], 'before');
  assert.equal(app._teModifiedCount, 1);
  assert.equal(app._teExternalGeneration, 2);
  assert.equal(app._teCaptionRevisions['/b'], 'b2');
  assert.deepEqual(updatedPanels, ['new clean']);
});

test('external scans back off while unchanged and resume immediately in the foreground', async () => {
  const { app, context, pending, reply } = fixture();
  const timers = new Map();
  let id = 0;
  context.setTimeout = (callback, delay) => { timers.set(++id, {callback, delay}); return id; };
  context.clearTimeout = timer => timers.delete(timer);
  app.currentRoute = 'tagEditor';
  app._teExternalGeneration = 1;
  app._teStartExternalRefresh();
  for (const delay of [4000, 8000, 16000, 32000, 32000]) {
    const timer = app._teExternalTimer;
    const task = timers.get(timer);
    assert.equal(task.delay, delay);
    timers.delete(timer);
    const check = task.callback();
    reply(pending.length - 1, null);
    await check;
  }
  app._teRefreshOnVisible();
  assert.equal(timers.size, 1);
  assert.equal(timers.get(app._teExternalTimer).delay, 0);
  app._teStopExternalRefresh();
  assert.equal(timers.size, 0);
});

test('bulk loading cannot merge or select the previous dataset after a switch', async () => {
  const { app, reply } = fixture();
  const request = app.tagEditorSelectFiltered();
  app.tagEditorSessionId = 'B';
  app._teLoadEpoch++;
  app._teMergeSessionItems([{ path: '/B/image', tags: 'b' }], true);
  app.tagEditorSelected = ['/B/image'];
  app._teSearchLoading = true;
  reply(0, { total_pages: 2, generation: 1, items: [{ path: '/A/image', tags: 'a' }] });
  await request;
  assert.deepEqual(Array.from(app.tagEditorImages, x => x.path), ['/B/image']);
  assert.deepEqual(app.tagEditorSelected, ['/B/image']);
  assert.equal(app._teSearchLoading, true);
});

test('dataset selection fetches every page without active filters and preserves drafts', async () => {
  const { app, pending, reply } = fixture();
  app._teExternalGeneration = 1;
  app._teMergeSessionItems([{ path:'/a', tags:'original', caption_revision:'a1' }], true);
  app._teFindByPath('/a').tags = 'draft';
  app.tagEditorSearchQuery = 'only matching';
  app.tagEditorQuickFilter = 'notag';
  app.tagEditorTagSelection = ['blue'];
  app.tagEditorExcludedTags = ['red'];
  const selecting = app.tagEditorSelectDataset();
  const params = new URL('http://localhost' + pending[0].url).searchParams;
  assert.equal(params.get('search'), '');
  assert.equal(params.get('quick_filter'), 'all');
  assert.equal(params.get('include_tags'), '');
  assert.equal(params.get('exclude_tags'), '');
  reply(0, { generation:1, total_pages:2, items:[{ path:'/a', tags:'original' }] });
  await new Promise(resolve => setImmediate(resolve));
  reply(1, { generation:1, total_pages:2, items:[{ path:'/b', tags:'other' }] });
  await selecting;
  assert.deepEqual(Array.from(app.tagEditorSelected), ['/a', '/b']);
  assert.deepEqual(Array.from(app.tagEditorPageItems, image => image.path), ['/a']);
  assert.equal(app._teFindByPath('/a').tags, 'draft');
  assert.equal(app.tagEditorOriginal['/a'], 'original');
  assert.equal(app.tagEditorSearchQuery, 'only matching');
  assert.deepEqual(app.tagEditorTagSelection, ['blue']);
});

test('selection bounds parallel page requests and preserves order for out-of-order replies', async () => {
  const {app, pending, reply} = fixture();
  const select = app.tagEditorSelectDataset();
  const send = index => reply(index, {generation:1, total_pages:6, items:[{path:'/' + index, tags:'a'}]});
  assert.equal(pending.length, 1);
  send(0);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(pending.map(req => new URL('http://localhost' + req.url).searchParams.get('page')), ['1','2','3','4','5']);
  [4, 2, 3, 1].forEach(send);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.tagEditorImages.length, 0);
  send(5);
  await select;
  assert.deepEqual(Array.from(app.tagEditorSelected), ['/0','/1','/2','/3','/4','/5']);
});

test('a changing dataset during multi-page selection is reported before applying selection', async () => {
  const {app, pending, reply}=fixture();
  const notices=[];
  app.toast=(...args)=>notices.push(args);
  app.tagEditorSessionGeneration=1;
  app._teMergeSessionItems([{path:'/a', tags:'old'}], true);
  app.tagEditorSelected=['/a'];
  const selecting=app.tagEditorSelectDataset();
  reply(0, {generation:1, total_pages:3, items:[{path:'/a', tags:'old'}]});
  await new Promise(resolve=>setImmediate(resolve));
  reply(1, {generation:2, total_pages:3, items:[{path:'/b', tags:'new'}]});
  await selecting;
  assert.equal(pending[2].options.signal.aborted, true);
  assert.deepEqual(Array.from(app.tagEditorSelected), ['/a']);
  assert.deepEqual(notices, [['tagEditor.selectDatasetChanged','warning']]);
});

test('external removal keeps a dirty draft until revert, then discards its image and selection', () => {
  const { app } = fixture();
  app.tagEditorSchedulePageFetch = () => {};
  app._teApplyTagFreq = () => {};
  app.tagDictionarySyncChips = () => {};
  app._teRemoveDraft = () => {};
  app.toast = () => {};
  app._teMergeSessionItems([{ path: '/a', tags: 'original', caption_revision: 'a1' }], true);
  app.tagEditorSelected = ['/a'];
  app._teFindByPath('/a').tags = 'draft';
  app._teApplyExternalChanges({ generation: 2, count: 0, no_tag_count: 0, tags: [],
    changed_images: [], removed_paths: ['/a'] });
  assert.equal(app.tagEditorGetSelectedImg().tags, 'draft');
  assert.equal(app._teModifiedCount, 1);
  app.tagEditorRevertSelectedImage();
  assert.equal(app._teModifiedCount, 0);
  assert.equal(app._teFindByPath('/a'), null);
  assert.equal(app.tagEditorGetSelectedImg(), null);
  assert.equal(app.tagEditorGetBatchTargets().length, 0);
  assert.equal(app.tagEditorPageItems.length, 0);
});

test('filtered bulk selection uses one caption snapshot and rejects edits between pages', async () => {
  const { app, pending, reply } = fixture();
  app._teMergeSessionItems([{ path: '/a', tags: 'old' }], true);
  app.tagEditorImages[0].tags = 'draft';
  const request = app._teFetchAllSessionItems(true);
  assert.deepEqual(JSON.parse(pending[0].options.body), { '/a': 'draft' });
  reply(0, { total_pages: 2, generation: 1, items: [{ path: '/a', tags: 'draft' }] });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(pending[1].options.body, pending[0].options.body);
  app._teInvalidateCaptionQuery();
  reply(1, { total_pages: 2, generation: 1, items: [] });
  await assert.rejects(request, { name: 'AbortError' });
});

test('tagEditorCleanup releases ResizeObserver, resets snapshot refresh feedback, aborts timeline, and re-inits layout on reload', async () => {
  const clearedTimers = [];
  let roDisconnected = 0;
  let layoutInited = 0;
  const { app, context, pending } = fixture();
  let timerSeq = 0;
  context.setTimeout = () => ++timerSeq;
  context.clearTimeout = id => clearedTimers.push(id);
  Object.assign(app, context.window.utilsMixin, {
    _teLoadEpoch: 0,
    tagEditorDir: '/dataset',
    tagEditorLoadedDir: '/dataset',
    _teGridResizeObserver: { disconnect() { roDisconnected++; } },
    tagEditorInitLayout() { layoutInited++; },
    _teClearInlineLookupTimer() {},
    tagEditorCancelQuickRemove() {},
    tagEditorClosePanelMenu() {},
    finishProgress() {},
    _teStopExternalRefresh() {},
    _teCancelPageFetch() {},
    _teCloseSession() {},
    tagEditorStopResize() {},
    tagEditorStopPreviewResize() {},
    tagEditorCloseLightbox() {},
    _teStopAutoSave() {},
    _teCloseSuggestions() {},
    _teDiscardPendingTextEdits() {},
    tagDictionaryCleanup() {},
  });

  app.tagEditorRefreshSnapshots();
  assert.equal(app.tagEditorSnapshotRefreshFeedback, true);
  assert.equal(app._tagEditorSnapshotRefreshFeedbackTimer, 1);
  assert.equal(app.tagEditorSnapshotLoading, true);
  assert.equal(pending.length, 1);

  app.tagEditorCleanup();
  assert.equal(roDisconnected, 1);
  assert.equal(app._teGridResizeObserver, null);
  assert.ok(clearedTimers.includes(1));
  assert.equal(app._tagEditorSnapshotRefreshFeedbackTimer, null);
  assert.equal(app.tagEditorSnapshotRefreshFeedback, false);
  assert.equal(app.tagEditorSnapshotLoading, false);
  assert.equal(app._teTimelineAbort, null);
  assert.equal(pending[0].options.signal.aborted, true);

  const abortErr = new Error('aborted');
  abortErr.name = 'AbortError';
  pending[0].reject(abortErr);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.tagEditorSnapshotLoading, false);

  // Refresh must remain usable on subsequent re-entry instead of staying locked out,
  // and loading re-initializes the grid layout.
  app.tagEditorRefreshSnapshots();
  assert.equal(pending.length, 2);
  assert.equal(app.tagEditorSnapshotLoading, true);
  app.tagEditorDir = '';
  await app.tagEditorLoad('');
  assert.equal(layoutInited, 1);
});
