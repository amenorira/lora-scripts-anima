const test = require('node:test');
const assert = require('node:assert/strict');
const {loadFrontend, composeMixins, deferred, response} = require('./helpers.cjs');

function requestHarness(document = {getElementById: () => null}) {
  const requests = [];
  const {window} = loadFrontend(['shared/utils', 'monitor/logs', 'monitor/core'], {
    window: {}, document, AbortController, URLSearchParams, setTimeout, clearTimeout,
    fetch: url => { const request = deferred(); requests.push({url, ...request}); return request.promise; },
  });
  const app = composeMixins(window.utilsMixin, window.monitorCoreMixin, {
    monitorData: {run_dir: 'output/run'}, outputFiles: [], outputFilesSelected: {},
    _outputFilesRunDir: 'output/run', _outputFilesRequestSeq: 0, _outputCountVersion: 0,
    selectedRunDir: null, liveTaskId: null, renderDashboard() {}, toast() {}, t: key => key,
  });
  return {app, requests};
}

test('a delayed log search cannot overwrite newer input or enable stale match navigation', async () => {
  const {app, requests} = requestHarness();
  app.logFullQuery = 'old';
  const pending = app.fetchLogSlice({q: 'old'});
  app.logFullQuery = 'new';
  requests[0].resolve(response({offset: 0, total: 1, lines: ['old'], match_indices: [0]}));
  await pending;
  assert.equal(app.logFullQuery, 'new');
  assert.equal(app._logFullResultQuery, 'old');
  app.logFullNextMatch();
  assert.equal(requests.length, 1);
});

test('a failed follow-up log page does not replace the previous search results', async () => {
  const {app, requests} = requestHarness();
  app.logFullQuery = 'new';
  app._logFullResultQuery = 'old';
  app.logFullMatches = [5];
  const pending = app.fetchLogSlice({q: 'new', matchIdx: 0});
  requests[0].resolve(response({offset: 0, total: 2000, lines: ['old page'], match_indices: [1001]}));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requests.length, 2);
  requests[1].reject(new Error('offline'));
  await pending;
  assert.equal(app._logFullResultQuery, 'old');
  assert.deepEqual(Array.from(app.logFullMatches), [5]);
});

test('state checkpoint sorting uses saved steps and keeps epoch-only saves together at the end', () => {
  const {window} = loadFrontend('monitor/outputs');
  const app = composeMixins(window.monitorOutputsMixin, {
    outputStateSortKey: 'step', outputFiles: [
      {name: 'epoch2', ckpt_epoch: 2, ckpt_step: 240}, {name: 'legacy3', ckpt_epoch: 3},
      {name: 'step100', ckpt_step: 100}, {name: 'legacy1', ckpt_epoch: 1},
      {name: 'unknown'}, {name: 'step0', ckpt_step: 0},
    ].map(file => ({category: 'state', ...file})),
  });
  const order = () => Array.from(app._sortedOutputs().states, row => row.name);
  app.outputStateSortDir = 'asc';
  assert.deepEqual(order(), ['step0', 'step100', 'epoch2', 'legacy1', 'legacy3', 'unknown']);
  app.outputStateSortDir = 'desc';
  assert.deepEqual(order(), ['epoch2', 'step100', 'step0', 'legacy3', 'legacy1', 'unknown']);
});

test('artifact notices refresh only changed samples and coalesce changes during a read', async () => {
  const {app, requests} = requestHarness();
  app.currentRoute = 'monitor-dashboard';
  app.scheduleRender = () => {};
  app._replacePreviewItems = () => false;
  app._followLatestPreview = () => {};
  app.handleRealtimeTaskArtifacts({output_count: 1, previews_changed: false});
  assert.equal(requests.length, 0);
  app.handleRealtimeTaskArtifacts({output_count: 2, previews_changed: true});
  app.handleRealtimeTaskArtifacts({output_count: 3, previews_changed: true});
  app.handleRealtimeTaskArtifacts({output_count: 4, previews_changed: true});
  assert.equal(requests.length, 1);
  requests[0].resolve(response([]));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requests.length, 2);
  requests[1].resolve(response([]));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.previewsLoading, false);
  assert.equal(requests.length, 2);
  app.handleRealtimeTaskArtifacts({output_count: 5, previews_changed: true});
  requests[2].reject(new Error('temporary'));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requests.length, 3, 'a failed refresh does not immediately loop');
  app.handleRealtimeTaskArtifacts({output_count: 6, previews_changed: false});
  assert.equal(requests.length, 4);
  requests[3].resolve(response([]));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app._previewRefreshPending, false);
});

test('loadOutputFiles aborts silently on run reset and moves to loadFailed on timeout', async () => {
  const requests = [];
  const timers = new Map();
  let nextTimerId = 1;
  const {window} = loadFrontend(['shared/utils', 'monitor/logs', 'monitor/core'], {
    window: {}, document: {getElementById: () => null},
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
  const app = composeMixins(window.utilsMixin, window.monitorCoreMixin, {
    selectedRunDir: 'output/run-1', runDetailData: {},
    renderDashboard() {}, toast() {}, t: key => key,
  });

  // In-flight outputs fetch aborted by _resetOutputFilesForRun stays silent.
  const first = app.loadOutputFiles();
  assert.equal(requests.length, 1);
  assert.equal(app.outputFilesLoading, true);
  app._resetOutputFilesForRun('output/run-2');
  assert.equal(requests[0].signal.aborted, true);
  await first;
  assert.equal(app.outputFilesLoading, false);
  assert.equal(app.outputFilesError, '');
  assert.equal(app._outputFilesLoaded, false);
  assert.equal(app._outputFilesAbort, null);
  assert.equal(timers.size, 0);

  // Timeout on next run moves out of loading into loadFailed and marks loaded.
  app.selectedRunDir = 'output/run-2';
  const second = app.loadOutputFiles();
  assert.equal(requests.length, 2);
  assert.equal(timers.size, 1);
  assert.equal([...timers.values()][0].ms, 30000);
  for (const [id, entry] of Array.from(timers.entries())) {
    timers.delete(id);
    entry.fn();
  }
  assert.equal(requests[1].signal.aborted, true);
  await second;
  assert.equal(app.outputFilesLoading, false);
  assert.equal(app.outputFilesError, 'loadFailed');
  assert.equal(app._outputFilesLoaded, true);
  assert.equal(app._outputFilesAbort, null);
  assert.equal(timers.size, 0);
});
