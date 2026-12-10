const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadFrontend, loadGlobalFrontend, composeMixins, response, deferred} = require('./helpers.cjs');

global.document = {getElementById: () => null};
loadGlobalFrontend(['shared/utils', 'monitor/logs', 'monitor/core', 'monitor/render']);
window.loadTrainingFields = async () => {};

function app(overrides = {}) {
  return Object.assign(composeMixins(window.utilsMixin, window.monitorCoreMixin, window.monitorRenderMixin), {
    historyItems: [], t: key => key, tMonitor: key => key,
    toast() {}, startProgress() {}, finishProgress() {}, renderHistory() {}, navigate() {},
  }, overrides);
}

test('opening history uses the catalog while manual refresh requests discovery', async () => {
  const requests = [];
  global.fetch = async url => {
    requests.push(url);
    return response({running: null, history: []});
  };
  const a = app();
  await a.loadHistory();
  await a.loadHistory(false, true);
  assert.deepEqual(requests, ['/api/monitor/history', '/api/monitor/history?refresh=true']);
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

test('leaving history cancels a pending copy without changing the draft', async () => {
  const pending = deferred();
  global.fetch = () => pending.promise;
  const a = app({form: {output_name: 'keep'}, _routeTransitionSeq: 1});
  const request = a.reuseConfig('output/old');
  a.cancelHistoryInteractions();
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

test('history cards render self-hover bounce marquee on truncated model and dataset lines without host wrapper', () => {
  const listEl = {innerHTML: ''};
  const prevDoc = global.document;
  global.document = {getElementById: id => (id === 'historyList' ? listEl : null)};
  try {
    const a = app({
      historyItems: [{
        run_dir: 'output/run-1',
        name: 'run-1',
        status: 'completed',
        time: '2026-01-01 10:00',
        model: 'very-long-pretrained-model-name.safetensors',
        dataset: 'D:/datasets/very-long-dataset-directory-name',
        lr: 1e-4,
        dim: 16,
        alpha: 16,
        epochs: 10,
      }],
      renderHistory: window.monitorHistoryRenderMixin.renderHistory,
      escapeJsString: s => String(s ?? '').replace(/\\/g, '\\\\').replace(/'/g, "\\'"),
    });
    a.renderHistory();
    assert.ok(listEl.innerHTML.includes('<div class="hist-card-content is-clickable"'));
    assert.ok(!listEl.innerHTML.includes('hist-card-content is-clickable loop-marquee-host'));
    assert.ok(listEl.innerHTML.includes('<div class="hist-meta hist-truncate" title="very-long-pretrained-model-name.safetensors" x-loop-marquee.bounce><span><span class="hist-meta-key">historyModel</span>very-long-pretrained-model-name.safetensors</span></div>'));
    assert.ok(listEl.innerHTML.includes('<div class="hist-dataset hist-truncate" title="D:/datasets/very-long-dataset-directory-name" x-loop-marquee.bounce><span><span class="hist-meta-key">dataset</span>D:/datasets/very-long-dataset-directory-name</span></div>'));
  } finally {
    global.document = prevDoc;
  }
});

test('running card renders clean three-group bar layout and falls back to planned epochs when CREATED', () => {
  const runningEl = {innerHTML: '', hidden: true, querySelector: () => null};
  const listEl = {innerHTML: ''};
  const prevDoc = global.document;
  global.document = {
    getElementById: id => (id === 'historyRunning' ? runningEl : id === 'historyList' ? listEl : null),
  };
  try {
    const a = app({
      runningTask: {
        id: 'task-1', status: 'RUNNING', run_dir: 'output/live-1', name: 'live-1',
        model: 'anima-base-v1.0.safetensors', dataset: 'D:/train/set',
        profile_label: 'Anima', network: 'LoRA', optimizer: 'Automagic4',
        lr: 1e-4, dim: 24, alpha: 24, epochs: 40,
        step: 140, total_steps: 400, percent: 35, epoch: '14/40', elapsed: '12:34', eta: '22:10',
      },
      renderHistory: window.monitorHistoryRenderMixin.renderHistory,
      renderRunningHistoryCard: window.monitorHistoryRenderMixin.renderRunningHistoryCard,
      _runningCardProgress: window.monitorHistoryRenderMixin._runningCardProgress,
      _runningCardSignature: window.monitorHistoryRenderMixin._runningCardSignature,
      escapeJsString: s => String(s ?? '').replace(/\\/g, '\\\\').replace(/'/g, "\\'"),
    });
    a.renderHistory();
    assert.equal(runningEl.hidden, false);
    assert.ok(runningEl.innerHTML.includes('hist-running-head'));
    assert.ok(runningEl.innerHTML.includes('hist-running-body'));
    assert.ok(runningEl.innerHTML.includes('hist-running-progress-group'));
    assert.ok(!runningEl.innerHTML.includes(' · '));
    assert.ok(runningEl.innerHTML.includes('24 / 24'));
    assert.ok(runningEl.innerHTML.includes('epochProgress 14 / 40'));
    assert.ok(runningEl.innerHTML.includes('data-running-field="progress-percent">35%</span>'));
    assert.ok(runningEl.innerHTML.includes('elapsed 12:34'));
    assert.ok(runningEl.innerHTML.includes('estimatedRemaining 22:10'));
    assert.ok(runningEl.innerHTML.includes('style="width:35%"'));
    assert.ok(runningEl.innerHTML.includes('viewDashboard'));
    assert.ok(runningEl.innerHTML.includes('viewConfig'));
    assert.ok(runningEl.innerHTML.includes('reuseConfig'));
    assert.ok(!listEl.innerHTML.includes('history-running'));

    a.runningTask = {...a.runningTask, status: 'CREATED', step: 0, total_steps: 0, percent: 0, epoch: '', elapsed: '', eta: '', time: '2026-12-01 10:42'};
    a.renderRunningHistoryCard();
    assert.ok(runningEl.innerHTML.includes('historyEpochs 40'));
    assert.ok(runningEl.innerHTML.includes('is-indeterminate'));
    assert.ok(runningEl.innerHTML.includes('2026-12-01 10:42'));
  } finally {
    global.document = prevDoc;
  }
});

test('live WebSocket progress patches the running card in place without rebuilding history list', () => {
  const fields = {
    status: {classList: {toggle() {}}},
    'status-label': {textContent: 'trainingInProgress'},
    timing: {hidden: false},
    elapsed: {hidden: false, textContent: ''},
    eta: {hidden: false, textContent: ''},
    'progress-value': {textContent: ''},
    'progress-percent': {hidden: false, textContent: ''},
    'progress-track': {attrs: {}, setAttribute(k, v) { this.attrs[k] = v; }, removeAttribute(k) { delete this.attrs[k]; }},
    'progress-fill': {style: {width: ''}, classes: new Set(), classList: {toggle(c, on) { if (on) this._s.add(c); else this._s.delete(c); }}},
  };
  fields['progress-fill'].classList._s = fields['progress-fill'].classes;
  const card = {
    querySelector: sel => {
      const m = sel.match(/\[data-running-field="([^"]+)"\]/);
      return m ? fields[m[1]] : null;
    },
  };
  const runningEl = {hidden: false, innerHTML: '<div class="history-running"></div>', querySelector: sel => (sel === '.history-running' ? card : null)};
  const prevDoc = global.document;
  global.document = {getElementById: id => (id === 'historyRunning' ? runningEl : null)};
  try {
    let historyRebuilt = 0;
    const a = app({
      currentRoute: 'history',
      liveTaskId: 'task-1',
      runningTask: {id: 'task-1', status: 'RUNNING', name: 'live-1', epochs: 40, step: 100, total_steps: 400, percent: 25, epoch: '10/40'},
      monitorData: {state: 'RUNNING', active_task: {id: 'task-1'}, step: 100, total_steps: 400, percent: 25, epoch: '10/40'},
      renderHistory() { historyRebuilt++; },
      _runningCardProgress: window.monitorHistoryRenderMixin._runningCardProgress,
      _patchRunningHistoryCard: window.monitorHistoryRenderMixin._patchRunningHistoryCard,
    });
    a.handleRealtimeTaskProgress({data: {step: 200, total_steps: 400, percent: 50, epoch: '20/40', elapsed: '15:00', eta: '15:00'}});
    assert.equal(historyRebuilt, 0);
    assert.equal(fields['progress-value'].textContent, 'epochProgress 20 / 40');
    assert.equal(fields['progress-percent'].textContent, '50%');
    assert.equal(fields['progress-percent'].hidden, false);
    assert.equal(fields.elapsed.textContent, 'elapsed 15:00');
    assert.equal(fields.eta.textContent, 'estimatedRemaining 15:00');
    assert.equal(fields['progress-fill'].style.width, '50%');
    assert.equal(fields['progress-track'].attrs['aria-valuenow'], '50');
  } finally {
    global.document = prevDoc;
  }
});

test('clicking the running card body opens dashboard while action buttons and text drags do not', () => {
  const navigated = [];
  const a = app({
    navigate: route => navigated.push(route),
    _isHistoryCardTextSelection: window.monitorHistoryRenderMixin._isHistoryCardTextSelection,
    _openRunningDashboard: window.monitorHistoryRenderMixin._openRunningDashboard,
  });
  a._historyCardPointer = {x: 10, y: 10};
  a._openRunningDashboard({detail: 1, clientX: 10, clientY: 10, target: {closest: () => null}});
  assert.deepEqual(navigated, ['monitor-dashboard']);

  a._openRunningDashboard({detail: 1, clientX: 10, clientY: 10, target: {closest: sel => (sel === '.hist-running-actions' ? {} : null)}});
  assert.deepEqual(navigated, ['monitor-dashboard']);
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

test('_fetchRunDetail aborts in-flight requests silently on run switch and resetRunDetailState', async () => {
  const {app: a, requests, timers, counts} = detailHarness();
  a.selectedRunDir = 'output/run-a';
  const reqA = a._fetchRunDetail('output/run-a');
  assert.equal(requests.length, 1);
  assert.equal(requests[0].signal.aborted, false);
  assert.equal(a.runDetailLoading, true);

  // Switch to another run: run-a must be aborted silently without setting an error.
  const viewB = a.viewRunDetail('output/run-b', true);
  assert.equal(requests[0].signal.aborted, true);
  await reqA;
  assert.equal(a.runDetailError, '');

  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requests.length, 2);
  assert.match(requests[1].url, /run_dir=output%2Frun-b/);
  assert.equal(requests[1].signal.aborted, false);

  // Leaving detail via resetRunDetailState aborts run-b cleanly and clears loading state.
  a.resetRunDetailState();
  assert.equal(requests[1].signal.aborted, true);
  await viewB;
  assert.equal(a.selectedRunDir, null);
  assert.equal(a.runDetailLoading, false);
  assert.equal(a.runDetailError, '');
  assert.equal(a._runDetailAbort, null);
  assert.equal(timers.size, 0);
  assert.equal(counts().finishes, 0);
});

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
