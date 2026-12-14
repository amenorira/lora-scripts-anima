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
