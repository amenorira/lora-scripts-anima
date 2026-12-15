const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadFrontend, loadGlobalFrontend, composeMixins, response, deferred} = require('./helpers.cjs');

global.document = {getElementById: () => null};
loadGlobalFrontend(['shared/utils', 'monitor/logs', 'monitor/core', 'monitor/render', 'training/config-io']);
window.loadTrainingFields = async () => {};

function app(overrides = {}) {
  return Object.assign(composeMixins(window.utilsMixin, window.monitorCoreMixin, window.monitorRenderMixin, window.trainingConfigIoMixin), {
    loadSystemCapabilities: async () => ({backend: 'cuda', capabilities: {}}),
    historyItems: [], t: key => key, tMonitor: key => key,
    toast() {}, startProgress() {}, finishProgress() {}, renderHistory() {}, navigate() {},
  }, overrides);
}

test('history search combines literal terms across columns and respects the result filter', () => {
  const run = {name: 'City [2]', profile_label: 'Anima', optimizer: 'Automagic4', dataset: 'D:/art/City', status: 'completed'};
  const a = app({historyItems: [run, {...run, optimizer: 'CAME'}, {...run, profile_label: 'SDXL', status: null}]});
  a.historySearch = '  AUTOMAGIC4   Anima  ';
  assert.deepEqual(a.filteredHistoryItems, [run]);
  a.historySearch = '[2]  d:\\art\\city';
  assert.equal(a.filteredHistoryItems.length, 3);
  a.historyFilter = 'unknown';
  assert.deepEqual(a.filteredHistoryItems, [a.historyItems[2]]);
  a.historySearch = 'Anima';
  assert.equal(a.filteredHistoryItems.length, 0);
});

test('history counts reflect page bounds including a single remaining item', () => {
  const messages = {historyTotal: '{total}', historyCountSimple: '{shown}/{total}', historyRange: '{shown} of {total}', historyCount: '{shown}/{matched}/{total}'};
  const a = app({historyPageSize: 30, historyItems: Array(61), historyFilteredCount: 61, historyPage: 2,
    t: key => messages[key.split('.')[1]]});
  assert.equal(a.historyCountText(), '31–60 of 61');
  a.historyPage = 3;
  assert.equal(a.historyCountText(), '61 of 61');
  a.historyFilteredCount = 42;
  a.historyPage = 2;
  assert.equal(a.historyCountText(), '31–42/42/61');
  a.historyPage = 1;
  a.historyFilteredCount = 0;
  assert.equal(a.historyCountText(), '0/61');
  a.historyItems = [];
  assert.equal(a.historyCountText(), '0');
});

test('history banner uses only the selected record while waiting, then prefers loaded details', () => {
  const a = app({selectedRunDir: 'runs/1', historyItems: [
    {run_dir: 'runs/2', status: 'failed', name: 'unrelated'},
    {run_dir: 'runs/1', status: 'completed', name: 'saved', artifact_available: false},
  ]});
  const banner = () => a._historyBannerHtml(a.runDetailData || {}, key => key);
  assert.match(banner(), /saved.*statusCompleted.*artifactOffline/);
  a.selectedRunDir = 'runs/3';
  assert.doesNotMatch(banner(), /statusUnknown|statusCompleted|unrelated|saved/);
  a.selectedRunDir = 'runs/1';
  a.runDetailData = {config: {output_name: 'updated'}, train_result: {status: 'ERROR'}};
  assert.match(banner(), /updated.*statusFailed/);
  assert.doesNotMatch(banner(), /statusCompleted|artifactOffline/);
});

test('forced termination stays highlighted in run details while loading and after load', () => {
  const run = {run_dir: 'runs/1', name: 'Study', status: 'terminated'};
  const a = app({selectedRunDir: run.run_dir, historyItems: [run]});
  assert.match(a._historyStatusBadge(run.status, key => key), /m-badge-muted.*statusTerminated/);
  for (const data of [null, {train_result: {status: 'TERMINATED'}}]) {
    a.runDetailData = data;
    assert.match(a._historyBannerHtml(data || {}, key => key), /m-badge-danger.*statusTerminated/);
  }
});

test('same-name runs keep their actual timestamp and task suffix before and after loading', () => {
  const a = app();
  for (const dir of ['output/Study_20261210-130000_6619b3718bee', 'output\\Study_20261210-131400_64ec81986001\\']) {
    a.selectedRunDir = dir;
    a.historyItems = [{name: 'Study', run_dir: dir, status: 'completed'}];
    const folder = dir.split(/[\\/]/).filter(Boolean).pop();
    for (const data of [null, {config: {output_name: 'Study'}, train_result: {status: 'FINISHED'}}]) {
      a.runDetailData = data;
      const banner = a._historyBannerHtml(data || {}, key => key);
      assert.ok(banner.includes('title="' + folder + '"'));
      assert.ok(banner.replace(/<[^>]+>/g, '').includes(folder));
      assert.match(banner, /statusCompleted/);
    }
  }
});

test('history keeps the configured output name and the exact run suffix when a folder name was sanitized', () => {
  const name = 'Blue Lake (v2)', suffix = '_20261213-094000_43b2fd17';
  const folder = 'Blue_Lake__v2' + suffix;
  const a = app({selectedRunDir: 'runs/' + folder});
  const text = () => a._historyBannerHtml(a.runDetailData || {}, key => key).replace(/<[^>]+>/g, '');
  assert.ok(text().includes(folder));
  a.historyItems = [{run_dir: a.selectedRunDir, name}];
  assert.ok(text().includes(name + suffix));
  a.runDetailData = {config: {output_name: name}};
  assert.ok(text().includes(name + suffix));
  assert.ok(a._historyBannerHtml(a.runDetailData, key => key).includes('title="' + folder + '"'));
});

test('history paths show the distinguishing ancestor even when several trailing directories match', () => {
  const a = app();
  for (const suffix of ['train', '训练/', '素材/批次三/图片/我取的名字']) {
    const peers = new Set(['甲', '乙'].map(name => window.directoryPathKey('D:/Files/Collection/' + name + '/' + suffix)));
    const path = ('D:/Files/Collection/甲/' + suffix).replaceAll('/', '\\');
    const {prefix, context, common} = window.directoryPathParts(path, peers);
    assert.ok(context.endsWith('甲'));
    assert.equal(common, '\\' + suffix.replaceAll('/', '\\'));
    assert.equal(prefix + context + common, path);
    const html = a._historyDatasetPath(path, key => key, peers);
    assert.ok(html.includes('title="' + path + '"'));
    assert.ok(html.replace(/<[^>]+>/g, '').endsWith(path));
  }
  assert.doesNotMatch(a._historyDatasetPath('/data/<project>/train', key => key), /<project>/);
});

test('copy uses the converted form and undo restores both profile drafts', async () => {
  const original = {model_train_type: 'moss-image-lora', output_name: 'my draft'};
  const drafts = {'anima-lora': {output_name: 'saved anima'}, 'moss-image-lora': original};
  const a = app({form: {...original}, _profileFormDrafts: structuredClone(drafts),
    _profileFieldSources: {'anima-lora': {output_name: 'user'}}, _fieldSources: {output_name: 'user'},
    _trainingDocumentId: 'original-document',
    async _applyImportedFlatConfig(form) {
      this.form = {...form};
      this._profileFormDrafts[form.model_train_type] = {...form};
    },
  });
  await a.reuseConfig('output/old', {
    name: 'old', params: {resume: 'old-state'},
    reuse_params: {model_train_type: 'anima-lora', lycoris_algo: 'lokr', lokr_factor: 8, resume: ''},
  });
  assert.equal(a.form.model_train_type, 'anima-lora');
  assert.equal(a.form.lycoris_algo, 'lokr');
  assert.equal(a.form.resume, '');
  assert.equal(a._trainingDocumentId, null);
  await a.undoHistoryReuse();
  assert.deepEqual(a.form, original);
  assert.deepEqual(a._profileFormDrafts, drafts);
  assert.equal(a._trainingDocumentId, 'original-document');
  assert.equal(a.historyReuseSource, '');
});

test('an unidentifiable history configuration leaves the current draft untouched', async () => {
  let error;
  const a = app({form: {output_name: 'keep'}, toast: text => { error = text; }});
  await a.reuseConfig('output/unknown', {params: {output_name: 'unknown'}, reuse_params: null, reuse_error: 'unknown profile'});
  assert.equal(a.form.output_name, 'keep');
  assert.equal(error, 'unknown profile');
});

test('leaving history cancels a pending copy even when the parallel field request fails', async t => {
  const pending = deferred(), fields = deferred();
  const readFields = t.mock.method(window, 'loadTrainingFields', () => fields.promise);
  global.fetch = () => pending.promise;
  const a = app({form: {output_name: 'keep'}, _routeTransitionSeq: 1});
  const request = a.reuseConfig('output/old');
  assert.equal(readFields.mock.callCount(), 1);
  a.cancelHistoryInteractions();
  fields.reject(new Error('offline'));
  pending.resolve(response({name: 'old', reuse_params: {output_name: 'replace'}}));
  await request;
  assert.equal(a.form.output_name, 'keep');
  assert.equal(a.historyReuseBusy, '');
  assert.equal(a._historyReuseUndo, null);
});

test('undo keeps its recovery entry on failure and restores defaults and source badges on retry', async () => {
  const undo = {form: {output_name: 'original'}, formDefaults: {output_name: 'default'}, fieldSources: {output_name: 'user'}};
  let fail = true, rebuiltSources;
  const a = app({_historyReuseUndo: undo, form: {output_name: 'copied'}, historyReuseSource: 'old',
    async _applyImportedFlatConfig(form) { if (fail) throw new Error('failed'); this.form = {...form}; },
    rebuildForm() { rebuiltSources = {...this._fieldSources}; },
  });
  await a.undoHistoryReuse();
  assert.equal(a._historyReuseUndo, undo);
  assert.equal(a.historyReuseBusy, '');
  fail = false;
  await a.undoHistoryReuse();
  assert.deepEqual(a.formDefaults, undo.formDefaults);
  assert.deepEqual(rebuiltSources, undo.fieldSources);
  assert.equal(a._historyReuseUndo, null);
});

function detailHarness() {
  const requests = [];
  const timers = new Map();
  let nextTimerId = 1;
  const {window: w} = loadFrontend(['shared/utils', 'monitor/logs', 'monitor/core'], {
    window: {}, document: {getElementById: () => null, title: ''},
    AbortController, URLSearchParams,
    setTimeout(fn, ms) { const id = nextTimerId++; timers.set(id, {fn, ms}); return id; },
    clearTimeout(id) { timers.delete(id); },
    fetch(url, options = {}) {
      const req = deferred();
      const signal = options.signal;
      if (signal) {
        const onAbort = () => { const err = new Error('aborted'); err.name = 'AbortError'; req.reject(err); };
        if (signal.aborted) onAbort();
        else signal.addEventListener('abort', onAbort, {once: true});
      }
      requests.push({url, signal, ...req});
      return req.promise;
    },
  });
  let renders = 0, starts = 0, finishes = 0;
  const a = composeMixins(w.utilsMixin, w.monitorCoreMixin, {
    t: key => key, toast() {}, navigate() {},
    $nextTick: () => Promise.resolve(),
    startProgress() { starts++; },
    finishProgress() { finishes++; },
    renderDashboard() { renders++; },
  });
  return {
    app: a, requests, timers,
    counts: () => ({renders, starts, finishes}),
    fireTimers() {
      for (const [id, entry] of Array.from(timers.entries())) {
        timers.delete(id);
        entry.fn();
      }
    },
  };
}

test('_fetchRunDetail timeout exits loading into error state and retry recovers cleanly', async () => {
  const {app: a, requests, timers, counts, fireTimers} = detailHarness();
  a.selectedRunDir = 'output/run-slow';
  const timedOutReq = a._fetchRunDetail('output/run-slow');
  assert.equal(a.runDetailLoading, true);
  assert.equal(timers.size, 1);
  assert.equal([...timers.values()][0].ms, 30000);

  fireTimers();
  assert.equal(requests[0].signal.aborted, true);
  await timedOutReq;

  assert.equal(a.runDetailLoading, false);
  assert.equal(a.runDetailError, 'monitor.runDetailError');
  assert.equal(a.runDetailData, null);
  assert.equal(a._runDetailAbort, null);
  assert.equal(counts().finishes, 1);
  const rendersAfterTimeout = counts().renders;

  // Retry clears stale error immediately, re-renders loading feedback, and succeeds.
  const retryReq = a._fetchRunDetail('output/run-slow');
  assert.equal(a.runDetailError, '');
  assert.equal(a.runDetailLoading, true);
  assert.equal(counts().renders, rendersAfterTimeout + 1);

  requests[1].resolve(response({
    run_dir: 'output/run-slow', output_count: 2, train_params: [], previews: [], log_lines: [], log_total: 0,
  }));
  await retryReq;
  assert.equal(a.runDetailLoading, false);
  assert.equal(a.runDetailError, '');
  assert.equal(a.runDetailData.run_dir, 'output/run-slow');
  assert.equal(a._runDetailAbort, null);
  assert.equal(timers.size, 0);
  assert.equal(counts().finishes, 2);
});
