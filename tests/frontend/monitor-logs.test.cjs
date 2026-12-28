const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins, deferred, response } = require('./helpers.cjs');

// Minimal DOM stub sufficient to exercise DOM construction & search mark overlay in Node.
function createFakeDocument() {
  class FakeNode {
    constructor(nodeType) {
      this.nodeType = nodeType;
      this.parentNode = null;
      this.childNodes = [];
    }
    get firstChild() { return this.childNodes[0] || null; }
    get nextSibling() {
      if (!this.parentNode) return null;
      const list = this.parentNode.childNodes;
      const idx = list.indexOf(this);
      return idx >= 0 && idx + 1 < list.length ? list[idx + 1] : null;
    }
    appendChild(child) {
      if (child.nodeType === 11) {
        const items = child.childNodes.slice();
        child.childNodes = [];
        for (const item of items) this.appendChild(item);
        return child;
      }
      child.parentNode = this;
      this.childNodes.push(child);
      return child;
    }
    append(...nodes) {
      for (const n of nodes) this.appendChild(typeof n === 'string' ? new FakeText(n) : n);
    }
    replaceChild(newChild, oldChild) {
      const idx = this.childNodes.indexOf(oldChild);
      if (idx < 0) return oldChild;
      oldChild.parentNode = null;
      if (newChild.nodeType === 11) {
        const items = newChild.childNodes.slice();
        newChild.childNodes = [];
        items.forEach(item => { item.parentNode = this; });
        this.childNodes.splice(idx, 1, ...items);
      } else {
        newChild.parentNode = this;
        this.childNodes.splice(idx, 1, newChild);
      }
      return oldChild;
    }
  }

  class FakeText extends FakeNode {
    constructor(val) {
      super(3);
      this.nodeValue = String(val);
    }
    get textContent() { return this.nodeValue; }
  }

  class FakeElement extends FakeNode {
    constructor(tagName) {
      super(1);
      this.tagName = String(tagName).toUpperCase();
      this.className = '';
      this.dataset = {};
      this.style = { setProperty() {} };
      this._listeners = {};
      this.scrollTop = 0;
      this.scrollHeight = 1000;
      this.clientHeight = 400;
    }
    get textContent() { return this.childNodes.map(c => c.textContent).join(''); }
    set textContent(v) {
      this.childNodes = [];
      if (v !== '' && v != null) this.appendChild(new FakeText(v));
    }
    addEventListener(evt, fn) { (this._listeners[evt] ||= []).push(fn); }
    setAttribute(k, v) { (this._attrs ||= {})[k] = String(v); }
    querySelectorAll(selector) {
      const parts = selector.split(',').map(s => s.trim()).filter(Boolean);
      const out = [];
      const walk = (node) => {
        for (const ch of node.childNodes) {
          if (ch.nodeType === 1) {
            const matches = parts.some(part => {
              const matchTag = part.toUpperCase() === ch.tagName;
              const matchClass = part.startsWith('.') && ch.className.split(/\s+/).includes(part.slice(1));
              return matchTag || matchClass;
            });
            if (matches) out.push(ch);
            walk(ch);
          }
        }
      };
      walk(this);
      return out;
    }
  }

  class FakeFragment extends FakeNode {
    constructor() { super(11); }
    get textContent() { return this.childNodes.map(c => c.textContent).join(''); }
  }

  const elementsById = {};
  return {
    elementsById,
    FakeElement,
    getElementById: id => elementsById[id] || null,
    createElement: tag => new FakeElement(tag),
    createTextNode: text => new FakeText(text),
    createDocumentFragment: () => new FakeFragment(),
  };
}

function makeLogApp(overrides = {}, customFetch = null, extraGlobals = {}) {
  const doc = createFakeDocument();
  const requests = [];
  const { window } = loadFrontend(['shared/utils', 'monitor/logs', 'monitor/core'], {
    window: {},
    document: doc,
    AbortController,
    URLSearchParams,
    setTimeout,
    clearTimeout,
    requestAnimationFrame: fn => fn(),
    fetch: customFetch || (url => {
      const req = deferred();
      requests.push({ url, ...req });
      return req.promise;
    }),
    ...extraGlobals,
  });
  const app = composeMixins(window.utilsMixin, window.monitorCoreMixin, window.monitorLogRenderMixin, {
    currentRoute: 'monitor-dashboard',
    monitorTab: 'logs',
    monitorData: { state: 'RUNNING', active_task: { id: 'T1' }, run_dir: 'output/run1' },
    selectedRunDir: null,
    liveTaskId: 'T1',
    renderDashboard() {},
    scheduleRender() {},
    toast() {},
    t: key => key,
  }, overrides);
  return { app, doc, requests };
}

test('progress burst folding collapses steps and Sampling bars while keeping live tail visible', () => {
  const { app } = makeLogApp({
    monitorData: { state: 'RUNNING', active_task: { id: 'T1' } },
    logTotal: 10,
    logFullOffset: 0,
    logFullLines: new Array(10),
  });
  const lines = [
    '2026-12-12 10:00:00 INFO     starting epoch 1 train.py:10',
    'steps:  10%|#         | 1/10 [00:01<00:09, 1.00s/it, avr_loss=0.12]',
    'steps:  20%|##        | 2/10 [00:02<00:08, 1.01s/it, avr_loss=0.11]',
    '',
    '2026-12-12 10:00:05 INFO     generating sample anima_train_utils.py:488',
    'Sampling:  33%|###       | 1/3 [00:01<00:02, 1.00s/it]',
    'Sampling:  67%|######    | 2/3 [00:02<00:01, 1.00s/it]',
    'Sampling: 100%|##########| 3/3 [00:03<00:00, 1.00s/it]',
    '',
    'steps:  30%|###       | 3/10 [00:06<00:14, 1.02s/it, avr_loss=0.10]',
  ];
  app.logFullLines = lines;

  // Tail has only 1 steps line -> previous bursts fold, trailing single line remains visible, orphan blanks removed.
  const items = app._buildDisplayItems(lines, 0, '', null);
  assert.equal(items.filter(x => x.type === 'burst').length, 2);
  const stepsBurst = items.find(x => x.type === 'burst' && x.kind === 'steps');
  assert.equal(stepsBurst.fromVal, 1);
  assert.equal(stepsBurst.toVal, 2);
  assert.equal(stepsBurst.lineCount, 2);
  assert.equal(stepsBurst.loss, '0.11');
  const sampBurst = items.find(x => x.type === 'burst' && x.kind === 'sampling');
  assert.equal(sampBurst.fromVal, 1);
  assert.equal(sampBurst.toVal, 3);
  assert.equal(sampBurst.lineCount, 3);
  // Orphan blank lines adjacent to bursts should be suppressed.
  assert.equal(items.filter(x => x.type === 'line' && !x.entry.text.trim()).length, 0);

  // Live active tail burst with 3 consecutive Sampling lines keeps latest line visible and folds preceding 2.
  const liveLines = [
    '2026-12-12 10:00:00 INFO     sampling anima_train_utils.py:488',
    'Sampling:  33%|###       | 1/3 [00:01<00:02, 1.00s/it]',
    'Sampling:  67%|######    | 2/3 [00:02<00:01, 1.00s/it]',
    'Sampling: 100%|##########| 3/3 [00:03<00:00, 1.00s/it]',
  ];
  app.logTotal = liveLines.length;
  app.logFullLines = liveLines;
  const liveItems = app._buildDisplayItems(liveLines, 0, '', null);
  assert.equal(liveItems[1].type, 'burst');
  assert.equal(liveItems[1].activeTail, true);
  assert.equal(liveItems[1].lineCount, 2);
  assert.equal(liveItems[2].type, 'line');
  assert.equal(liveItems[2].isLiveTailLine, true);
  assert.match(liveItems[2].entry.text, /3\/3/);

  // Explicit collapse overrides containsTarget, while undefined lets containsTarget auto-expand.
  const revealed = app._buildDisplayItems(liveLines, 0, '', 1);
  assert.equal(revealed[1].expanded, true);
  app._logExpandedBursts[2] = false;
  const collapsed = app._buildDisplayItems(liveLines, 0, '', 1);
  assert.equal(collapsed[1].expanded, false);
});

test('syntax highlighting avoids false keyword hits, preserves colors under cross-token search, and keeps source column muted', () => {
  const { app } = makeLogApp();

  // memory_efficient_attention must NOT get log-kw red highlight.
  const normalDom = app._buildLogLineDom(
    '2026-12-12 10:00:00 INFO     using memory_efficient_attention avr_loss=0.0512 anima_train_utils.py:488',
    'avr_loss=0.05',
    '',
    12,
  );
  assert.equal(normalDom.querySelectorAll('.log-kw').length, 0);

  // Cross-token search marks both plain text ("avr_loss=") and numeric token ("0.05") while keeping .log-num.
  const marks = normalDom.querySelectorAll('mark');
  assert.equal(marks.map(m => m.textContent).join(''), 'avr_loss=0.05');
  const numSpans = normalDom.querySelectorAll('.log-num');
  assert.ok(numSpans.some(s => s.textContent === '0.0512' && s.querySelectorAll('mark').length === 1));

  // Right-side source column uses .log-line-source without bright green .log-path.
  const srcSpans = normalDom.querySelectorAll('.log-line-source');
  assert.equal(srcSpans.length, 1);
  assert.equal(srcSpans[0].textContent, 'anima_train_utils.py:488');
  assert.equal(srcSpans[0].querySelectorAll('.log-path').length, 0);

  // Real OOM keyword still highlights as .log-kw and exception as .log-exc.
  const errDom = app._buildLogLineDom('RuntimeError: CUDA out of memory', '', 'log-line-error', 99);
  assert.equal(errDom.querySelectorAll('.log-exc').length, 1);
  assert.equal(errDom.querySelectorAll('.log-kw').length, 1);
});

test('Option B follow state machine tracks unread lines when paused and guards non-tail/search scroll', () => {
  const { app, doc, requests } = makeLogApp({
    _logFullSourceKey: 'task:T1',
    _monitorRealtimeTopic: 'task:T1',
    logTotal: 100,
    _liveLogEnd: 100,
    logFullOffset: 0,
    logFullLines: new Array(100).fill('line'),
    logAutoScroll: true,
    _logAtBottom: true,
  });

  // Pause follow via toggle -> unread accumulates as live log events arrive.
  app.toggleLogFollow();
  assert.equal(app.logAutoScroll, false);
  assert.equal(app.logUnreadCount, 0);

  app.handleRealtimeTaskLog({ data: { offset: 100, log_total: 108, lines: new Array(8).fill('new') } });
  assert.equal(app.logUnreadCount, 8);
  assert.equal(app.logTotal, 108);

  // Bind scroll container and verify scrolling to bottom on a non-tail page does NOT auto-resume follow.
  const shell = doc.createElement('div');
  const container = doc.createElement('div');
  shell.querySelector = sel => (sel === '#monitorDashboardLogs' ? container : null);
  doc.elementsById.monitorDashboardLogs = container;
  app._bindLogScroll(shell);

  app.logTotal = 5000;
  app.logFullOffset = 0;
  app.logFullLines = new Array(1000).fill('page0');
  container.scrollTop = 600; // at bottom (1000 - 600 - 400 = 0 < 24)
  container.onscroll();
  assert.equal(app.logAutoScroll, false, 'must not resume auto-follow on non-tail window');
  assert.equal(requests.length, 1, 'scrolling to bottom of non-tail page triggers seamless downward chunk load');
  assert.match(requests[0].url, /offset=1000&limit=1000/);

  // Even on tail window, active search query prevents silent auto-resume.
  app.logFullOffset = 4000;
  app.logFullQuery = 'loss';
  container.onscroll();
  assert.equal(app.logAutoScroll, false, 'must not resume auto-follow while search is active');

  // Clearing search and scrolling to bottom on tail window resumes auto-follow.
  app.logFullQuery = '';
  container.onscroll();
  assert.equal(app.logAutoScroll, true);
  assert.equal(app.logUnreadCount, 0);

  // Clicking logJumpToBottom while paused with unread lines fetches tail and resets unread count.
  app._pauseLogFollow();
  app.logUnreadCount = 15;
  app.logJumpToBottom();
  assert.equal(app.logAutoScroll, true);
  assert.equal(app.logUnreadCount, 0);
  assert.equal(requests.length, 2);
  assert.match(requests[1].url, /tail=true/);
});

test('task completion fetches final tail only when auto-follow was active', () => {
  const { app, requests } = makeLogApp({
    monitorData: { state: 'FINISHED', active_task: { id: 'T1' }, run_dir: 'output/run1' },
    logAutoScroll: false,
  });
  app._onLogTaskCompleted('FINISHED');
  assert.equal(requests.length, 0);

  app.logAutoScroll = true;
  app._onLogTaskCompleted('FINISHED');
  assert.equal(requests.length, 1);
  assert.match(requests[0].url, /tail=true/);
});

test('empty error filter is never overwritten by unfiltered monitor detail snapshots', () => {
  const { app } = makeLogApp({
    _logFullSourceKey: 'task:T1',
    _logFullLoaded: true,
    logLevel: 'error',
    logFullLines: [],
    logTotal: 20,
    logFilteredTotal: 0,
    logErrorCount: 0,
    logErrorLines: 0,
    logAutoScroll: true,
    _logAtBottom: true,
  });

  app._applyMonitorLogSnapshot(['INFO normal 1', 'INFO normal 2'], 25, false, {
    log_warn_count: 0, log_warn_lines: 0, log_error_count: 0, log_error_lines: 0,
  });
  assert.deepEqual(app.logFullLines, []);
  assert.equal(app.logLevel, 'error');
  assert.equal(app.logTotal, 25);
  assert.equal(app._logFullNeedsResync, false);

  // When actual error lines appear, snapshot preserves sparse view and flags resync.
  app._applyMonitorLogSnapshot(['INFO normal 3', 'RuntimeError: boom'], 27, false, {
    log_warn_count: 0, log_warn_lines: 0, log_error_count: 1, log_error_lines: 2, log_error_headline: 'RuntimeError: boom',
  });
  assert.deepEqual(app.logFullLines, []);
  assert.equal(app._logFullNeedsResync, true);
});

test('streaming traceback lines trigger sparse error resync even when error_count stays unchanged', () => {
  const { app } = makeLogApp({
    _logFullSourceKey: 'task:T1',
    _monitorRealtimeTopic: 'task:T1',
    logLevel: 'error',
    logTotal: 50,
    _liveLogEnd: 50,
    logErrorCount: 1,
    logErrorLines: 2,
    logErrorHeadline: 'Traceback (most recent call last):',
    logAutoScroll: true,
    _logAtBottom: true,
    _logFullNeedsResync: false,
  });

  // Continuation frames belong to the same traceback event (error_count stays 1, error_lines grows 2 -> 5).
  app.handleRealtimeTaskLog({
    data: {
      offset: 50,
      log_total: 53,
      lines: ['  File "x.py", line 9', '    boom()', 'RuntimeError: CUDA out of memory'],
      error_count: 1,
      error_lines: 5,
      error_headline: 'RuntimeError: CUDA out of memory',
    },
  });
  assert.equal(app._logFullNeedsResync, true);
  assert.equal(app.logErrorLines, 5);
});

test('history logJumpToBottom from an earlier page scrolls all the way to the bottom of the tail page', async () => {
  const { app, doc, requests } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
    logTotal: 3000,
    logFilteredTotal: 3000,
    logFullOffset: 0,
    logFullLines: ['line 1'],
    logAutoScroll: false,
    _logAtBottom: false,
  });
  const container = doc.createElement('div');
  container.scrollTop = 0;
  container.scrollHeight = 5000;
  container.clientHeight = 400;
  container.replaceChildren = (child) => { container.childNodes = [child]; };
  doc.elementsById.monitorDashboardLogs = container;
  const contentEl = doc.createElement('div');
  contentEl.querySelector = sel => (sel === '#monitorDashboardLogs' ? container : null);

  app.logJumpToBottom();
  assert.equal(requests.length, 1);
  assert.match(requests[0].url, /tail=true/);
  assert.equal(app._logScrollToBottomOnce, true);

  requests[0].resolve(response({
    offset: 2000, total: 3000, filtered_total: 3000,
    lines: new Array(1000).fill('tail line'),
  }));
  await new Promise(resolve => setImmediate(resolve));
  app._populateFullLogs(contentEl, false);
  assert.equal(container.scrollTop, 5000, 'must scroll to the very bottom of the loaded tail page');
  assert.equal(app._logScrollToBottomOnce, false);
});

test('bidirectional seamless edge loading prepends earlier lines and appends newer lines cleanly', async () => {
  const { app, requests } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    logTotal: 3000,
    logFilteredTotal: 3000,
    logFullOffset: 2,
    logFullLines: ['L2', 'L3'],
  });

  // Upward edge load prepends contiguous [0..1] before existing [2..3].
  const upPending = app._loadAdjacentLogChunk('up');
  assert.equal(requests.length, 1);
  assert.match(requests[0].url, /offset=0&limit=2/);
  requests[0].resolve(response({
    offset: 0, total: 3000, filtered_total: 3000,
    lines: ['L0', 'L1'],
  }));
  await upPending;
  assert.equal(app.logFullOffset, 0);
  assert.deepEqual(Array.from(app.logFullLines), ['L0', 'L1', 'L2', 'L3']);

  // Downward edge load appends subsequent contiguous lines seamlessly.
  const downPending = app._loadAdjacentLogChunk('down');
  assert.equal(requests.length, 2);
  assert.match(requests[1].url, /offset=4&limit=1000/);
  requests[1].resolve(response({
    offset: 4, total: 3000, filtered_total: 3000,
    lines: ['L4', 'L5'],
  }));
  await downPending;
  assert.equal(app.logFullOffset, 0);
  assert.deepEqual(Array.from(app.logFullLines), ['L0', 'L1', 'L2', 'L3', 'L4', 'L5']);
});

test('toolbar Top/Bottom navigation buttons reflect scroll bounds, live pause state, and replace viewport float pills', () => {
  const { app } = makeLogApp({
    monitorData: { state: 'RUNNING', active_task: { id: 'T1' } },
    logTotal: 2000,
    logFilteredTotal: 2000,
    logFullOffset: 500,
    logFullLines: new Array(1000).fill('row'),
    logAtTop: false,
    logAtBottom: false,
    logAutoScroll: true,
  });

  // Middle of a multi-page log enables both Top and Bottom actions.
  assert.equal(app.canLogJumpToTop(), true);
  assert.equal(app.canLogJumpToBottom(), true);

  // At very top (offset 0, logAtTop true), Top is disabled while Bottom remains enabled.
  app.logFullOffset = 0;
  app.logAtTop = true;
  assert.equal(app.canLogJumpToTop(), false);
  assert.equal(app.canLogJumpToBottom(), true);

  // At tail bottom while live-following, Bottom is disabled.
  app.logFullOffset = 1000;
  app.logAtTop = false;
  app.logAtBottom = true;
  assert.equal(app.canLogJumpToTop(), true);
  assert.equal(app.canLogJumpToBottom(), false);

  // When live follow is paused, Bottom stays enabled so clicking it resumes following latest logs.
  app.logAutoScroll = false;
  assert.equal(app.canLogJumpToBottom(), true);

  // While loading or empty, both actions are disabled.
  app.logFullLoading = true;
  assert.equal(app.canLogJumpToTop(), false);
  assert.equal(app.canLogJumpToBottom(), false);
  app.logFullLoading = false;

  // Clicking Top or Bottom closes an open Go-to-line popover.
  app.logGotoOpen = true;
  app.logFullFirstPage();
  assert.equal(app.logGotoOpen, false);
  app.logGotoOpen = true;
  app.logJumpToBottom();
  assert.equal(app.logGotoOpen, false);

  // Shell renders Top/Bottom/Go to segmented group in the header and omits viewport floating pills.
  const shell = app._logsTabShellHtml(k => k);
  assert.match(shell, /m-segmented m-log-nav-seg/);
  assert.match(shell, /@click="logFullFirstPage\(\)"/);
  assert.match(shell, /@click="logJumpToBottom\(\)"/);
  assert.doesNotMatch(shell, /m-log-float-pill|m-log-float-anchor/);
});

test('expanding or collapsing a fold burst in history mode preserves exact scrollTop even when logAutoScroll defaults to true', () => {
  const { app, doc } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
    logAutoScroll: true,
    _logAtBottom: true,
    logTotal: 6,
    logFilteredTotal: 6,
    logFullOffset: 0,
    logFullLines: [
      '2026-12-12 10:00:00 INFO     start train.py:1',
      'steps:  10%|#         | 1/10 [00:01<00:09, 1.00s/it, avr_loss=0.12]',
      'steps:  20%|##        | 2/10 [00:02<00:08, 1.01s/it, avr_loss=0.11]',
      'steps:  30%|###       | 3/10 [00:03<00:07, 1.02s/it, avr_loss=0.10]',
      '2026-12-12 10:00:10 INFO     done train.py:99',
    ],
  });
  const container = doc.createElement('div');
  container.scrollTop = 240;
  container.scrollHeight = 1600;
  container.clientHeight = 400;
  container.replaceChildren = (child) => { container.childNodes = [child]; };
  doc.elementsById.monitorDashboardLogs = container;
  const contentEl = doc.createElement('div');
  contentEl.querySelector = sel => (sel === '#monitorDashboardLogs' ? container : null);

  // Simulate clicking expand on a burst while logAutoScroll is still default true.
  app._logExpandedBursts = { 2: true };
  app._preserveLogScroll();
  app._populateFullLogs(contentEl, false);
  assert.equal(container.scrollTop, 240, 'expand must preserve exact scrollTop without yanking to bottom');
});

test('logFoldProgress and logWordWrap default to true and persist to localStorage', () => {
  const store = new Map();
  const fakeStorage = {
    getItem: k => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => { store.set(k, String(v)); },
  };
  const { app } = makeLogApp({}, null, { localStorage: fakeStorage });
  assert.equal(app.logFoldProgress, true);
  assert.equal(app.logWordWrap, true);

  app.setLogFoldProgress(false);
  app.setLogWordWrap(false);
  assert.deepEqual(JSON.parse(store.get('anima-log-view')), { foldProgress: false, wordWrap: false });

  const { app: nextApp } = makeLogApp({}, null, { localStorage: fakeStorage });
  nextApp._loadLogViewPreferences();
  assert.equal(nextApp.logFoldProgress, false);
  assert.equal(nextApp.logWordWrap, false);

  // Invalid JSON falls back cleanly without throwing.
  store.set('anima-log-view', '{bad');
  const { app: fallbackApp } = makeLogApp({}, null, { localStorage: fakeStorage });
  fallbackApp._loadLogViewPreferences();
  assert.equal(fallbackApp.logFoldProgress, true);
  assert.equal(fallbackApp.logWordWrap, true);
});

test('Escape shortcut closes logGotoOpen even while an input is focused and restores button focus', () => {
  const keyListeners = [];
  const winStub = {
    addEventListener(type, fn) { if (type === 'keydown') keyListeners.push(fn); },
  };
  const { app, doc } = makeLogApp({ logTotal: 500, logGotoOpen: true }, null, { window: winStub });
  let focused = false;
  doc.querySelector = () => null;
  doc.activeElement = { tagName: 'INPUT' };
  doc.elementsById.monitorLogGotoBtn = { focus() { focused = true; } };

  app._ensureLogShortcuts();
  assert.equal(keyListeners.length, 1);

  let prevented = false;
  keyListeners[0]({ key: 'Escape', preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.equal(app.logGotoOpen, false);
  assert.equal(focused, true);
});

test('_toggleBurstGroup stages large burst rows during WAAPI animation and retargets cleanly on rapid toggle', async () => {
  const animations = [];
  class FakeAnimElement {}
  FakeAnimElement.prototype.animate = function animate() {
    let resolveFinished;
    let cancelled = false;
    const finished = new Promise(resolve => { resolveFinished = resolve; });
    const anim = {
      finished,
      cancel() { cancelled = true; resolveFinished(); },
      complete() { resolveFinished(); },
      get cancelled() { return cancelled; },
    };
    animations.push(anim);
    return anim;
  };

  const { app, doc } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
  }, null, { Element: FakeAnimElement });

  const enhanceEl = (el) => {
    el.isConnected = true;
    el.offsetTop = 100;
    el.offsetHeight = 26;
    el.getBoundingClientRect = () => ({ height: 180 });
    el.remove = () => {
      if (!el.parentNode) return;
      const idx = el.parentNode.childNodes.indexOf(el);
      if (idx >= 0) el.parentNode.childNodes.splice(idx, 1);
      el.parentNode = null;
    };
    el.classList = {
      toggle(cls, force) {
        const set = new Set((el.className || '').split(/\s+/).filter(Boolean));
        if (force) set.add(cls); else set.delete(cls);
        el.className = Array.from(set).join(' ');
      },
      contains(cls) { return (el.className || '').split(/\s+/).includes(cls); },
    };
    el.querySelector = sel => el.querySelectorAll(sel)[0] || null;
    Object.defineProperty(el, 'children', {
      configurable: true,
      get() { return el.childNodes.filter(c => c.nodeType === 1); },
    });
    Object.defineProperty(el, 'lastElementChild', {
      configurable: true,
      get() { const ch = el.children; return ch[ch.length - 1] || null; },
    });
    el.animate = FakeAnimElement.prototype.animate;
    return el;
  };
  const origCreate = doc.createElement;
  doc.createElement = tag => enhanceEl(origCreate(tag));

  const container = doc.createElement('div');
  container.clientHeight = 360;
  doc.elementsById.monitorDashboardLogs = container;

  const entries = Array.from({ length: 120 }, (_, i) => ({
    lineNo: 100 + i,
    endLineNo: 100 + i,
    count: 1,
    text: `steps:  50%|#####     | ${i + 1}/120 [00:01<00:01, 1.20it/s, avr_loss=0.10]`,
  }));
  const burst = {
    startLineNo: 100,
    endLineNo: 219,
    expanded: false,
    activeTail: false,
    entries,
  };

  const group = doc.createElement('div');
  group.className = 'log-burst-group';
  const btn = doc.createElement('button');
  btn.className = 'log-fold-row';
  const hint = doc.createElement('span');
  hint.className = 'log-fold-hint';
  hint.textContent = 'monitor.logExpand';
  btn.appendChild(hint);
  group.appendChild(btn);

  // 1. Expand starts with visible slice only (far fewer than 120 rows) + containment.
  app._toggleBurstGroup(group, burst, true, {});
  const box = group.querySelector('.log-burst-lines');
  assert.ok(box);
  assert.ok(box.children.length < entries.length, 'should render only visible slice before expand animation');
  assert.equal(box.style.contain, 'layout style paint');
  assert.equal(box.style.overflow, 'hidden');

  // 2. Rapid collapse mid-expand cancels first animation and starts collapse cleanly.
  app._toggleBurstGroup(group, burst, false, {});
  assert.equal(animations[0].cancelled, true);
  assert.equal(btn.classList.contains('is-expanded'), false);
  assert.equal(hint.textContent, 'monitor.logExpand');

  // 3. Rapid expand mid-collapse retargets without losing box, then hydrates all 120 rows on finish.
  app._toggleBurstGroup(group, burst, true, {});
  assert.equal(animations[1].cancelled, true);
  assert.equal(btn.classList.contains('is-expanded'), true);
  assert.equal(hint.textContent, 'monitor.logCollapse');
  animations[2].complete();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(box.children.length, entries.length, 'all 120 rows hydrated once expand completes');
  assert.equal(box.style.overflow, '');
  assert.equal(box.style.contain, '');

  // 4. Clean collapse trims off-screen rows for smooth glide and removes .log-burst-lines on finish.
  app._toggleBurstGroup(group, burst, false, {});
  assert.ok(box.children.length < entries.length, 'off-screen rows trimmed before collapse animation');
  animations[3].complete();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(group.querySelector('.log-burst-lines'), null, 'burst box removed cleanly after collapse');
});

test('auto-filling earlier chunk for short folded live viewport preserves live auto-follow', async () => {
  const { app, doc, requests } = makeLogApp({
    monitorData: { state: 'RUNNING', active_task: { id: 'T1' } },
    logAutoScroll: true,
    logTotal: 1001,
    logFilteredTotal: 1001,
    logFullOffset: 1000,
    logFullLines: ['steps: 50%|#####-----| 500/1000 [01:00<01:00, 1.0it/s, avr_loss=0.10]'],
    logFullLoading: false,
  });
  const container = doc.createElement('div');
  container.clientHeight = 500;
  container.scrollHeight = 120; // folded viewport shorter than screen -> triggers auto-fill up
  doc.elementsById.monitorDashboardLogs = container;

  app._maybeAutoFillLogViewport(container);
  assert.equal(requests.length, 1);
  assert.match(requests[0].url, /offset=0&limit=1000/);
  requests[0].resolve(response({
    offset: 0,
    total: 1001,
    filtered_total: 1001,
    lines: Array.from({ length: 1000 }, (_, i) => `L${i}`),
  }));
  await new Promise(resolve => setImmediate(resolve));

  assert.equal(app.logAutoScroll, true, 'automatic viewport backfill must NOT pause live follow');
  assert.equal(app.logFullOffset, 0);
  assert.equal(app.logFullLines.length, 1001);
  assert.equal(app._logPendingScrollAnchor, null, 'live tail follow stays pinned to bottom rather than anchoring top');
});

test('slow edge load >160ms shows loading hint in place without rebuilding or resetting scrollTop', async () => {
  const timers = [];
  const fakeSetTimeout = (fn, ms) => {
    const id = timers.length + 1;
    timers.push({ id, fn, ms, cleared: false });
    return id;
  };
  const fakeClearTimeout = id => {
    const item = timers.find(t => t.id === id);
    if (item) item.cleared = true;
  };

  let rebuilds = 0;
  const { app, doc, requests } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
    logTotal: 3000,
    logFilteredTotal: 3000,
    logFullOffset: 1000,
    logFullLines: ['L1000', 'L1001'],
    logFullLoading: false,
    renderDashboard() { rebuilds++; },
  }, null, { setTimeout: fakeSetTimeout, clearTimeout: fakeClearTimeout });

  const container = doc.createElement('div');
  const inner = doc.createElement('div');
  inner.className = 'log-lines';
  inner.prepend = node => { node.parentNode = inner; inner.childNodes.unshift(node); container.scrollHeight += 28; };
  inner.removeChild = node => {
    const idx = inner.childNodes.indexOf(node);
    if (idx >= 0) { inner.childNodes.splice(idx, 1); container.scrollHeight -= 28; }
  };
  const moreBtn = doc.createElement('button');
  moreBtn.className = 'log-edge-more';
  moreBtn.hidden = false;
  inner.appendChild(moreBtn);
  container.appendChild(inner);
  container.querySelector = sel => (sel === '.log-lines' ? inner : null);
  container.scrollTop = 20500;
  container.scrollHeight = 40000;
  container.clientHeight = 600;
  doc.elementsById.monitorDashboardLogs = container;

  const pending = app._loadAdjacentLogChunk('up');
  const hintTimer = timers.find(t => t.ms === 160);
  assert.ok(hintTimer, 'should schedule 160ms edge hint timer');

  // Fire slow-request hint timer while request is still pending.
  hintTimer.fn();
  assert.equal(rebuilds, 0, 'showing loading hint must not trigger full dashboard rebuild');
  assert.equal(inner.querySelectorAll('.log-edge-loading').length, 1);
  assert.equal(moreBtn.hidden, true, 'load-earlier button hides while loading hint is shown');
  assert.equal(container.scrollTop, 20528, 'scrollTop stays anchored with top hint height delta, never resets to 0');

  // Abort / fail cleanly and confirm hint is removed and load-earlier button is restored.
  requests[0].reject(new Error('network timeout'));
  await pending;
  assert.equal(inner.querySelectorAll('.log-edge-loading').length, 0);
  assert.equal(moreBtn.hidden, false, 'load-earlier button reappears after failed upward load');
  assert.equal(container.scrollTop, 20500);
});

test('clearing search input via backspace while a search request is in flight discards the late response', async () => {
  const { app, requests } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
    logTotal: 100,
    logFilteredTotal: 100,
    logFullOffset: 0,
    logFullLines: ['ok line 1', 'ok line 2'],
    logFullQuery: 'error',
  });

  // Start an in-flight search request (result has not arrived yet, so _logFullResultQuery is still '').
  const staleSearch = app.searchFullLog('error');
  assert.equal(requests.length, 1);
  assert.equal(app.logFullLoading, true);
  assert.equal(app._logFullResultQuery, '');

  // User hits Backspace to empty the box before the search request returns.
  app.onLogSearchInput('');
  assert.equal(app.logFullQuery, '');
  assert.equal(requests.length, 2, 'clearLogSearch should issue a fresh unfiltered slice fetch');

  // Resolve the fresh unfiltered request first, then resolve the stale search request late.
  requests[1].resolve(response({
    offset: 0, total: 100, filtered_total: 100,
    lines: ['ok line 1', 'ok line 2'],
    match_indices: [],
  }));
  await new Promise(resolve => setImmediate(resolve));

  requests[0].resolve(response({
    offset: 0, total: 100, filtered_total: 100,
    lines: ['error line'],
    match_indices: [0],
  }));
  await staleSearch;

  assert.equal(app._logFullResultQuery, '', 'stale in-flight search response must not restore old query');
  assert.deepEqual(Array.from(app.logFullMatches), [], 'stale in-flight search response must not restore match highlights');
});

test('edge backfill re-checks live offset after await so concurrent realtime shifts never drop or duplicate lines', async () => {
  const { app, requests } = makeLogApp({
    monitorData: { state: 'RUNNING', active_task: { id: 'T1' } },
    logAutoScroll: true,
    logTotal: 2000,
    logFilteredTotal: 2000,
    logFullOffset: 1000,
    logFullLines: Array.from({ length: 1000 }, (_, i) => `L${1000 + i}`),
    logFullLoading: false,
  });

  // Start an upward backfill requesting [0..999].
  const pending = app._loadAdjacentLogChunk('up', { preserveFollow: true });
  assert.equal(requests.length, 1);

  // While in flight, simulate the live window shifting forward by 1 line (1000 -> 1001, dropping L1000).
  app.logFullOffset = 1001;
  app.logFullLines.shift();
  app.logFullLines.push('L2000');
  app.logTotal = 2001;

  // Resolving [0..999] now has a 1-line gap before liveStart=1001 -> must be discarded cleanly, never shifting lines!
  requests[0].resolve(response({
    offset: 0,
    total: 2000,
    filtered_total: 2000,
    lines: Array.from({ length: 1000 }, (_, i) => `L${i}`),
  }));
  await pending;

  assert.equal(app.logFullOffset, 1001, 'discontinuous stale backfill must not overwrite live offset');
  assert.equal(app.logFullLines[0], 'L1001');
  assert.equal(app.logFullLines[app.logFullLines.length - 1], 'L2000');
  assert.equal(app.logFullLines.length, 1000);
});

test('realtime task.log and detail snapshot preserve backfilled folded window up to _logMaxWindowSize', () => {
  const { app, doc, requests } = makeLogApp({
    monitorData: { state: 'RUNNING', active_task: { id: 'T1' } },
    logFoldProgress: true,
    logAutoScroll: true,
    _logAtBottom: true,
    _logFullLoaded: true,
    logTotal: 10000,
    logFilteredTotal: 10000,
    _liveLogEnd: 10000,
    logFullOffset: 0,
    logFullLines: Array.from({ length: 10000 }, (_, i) => `steps: 50%|#####-----| ${i + 1}/20000`),
  });

  // 1. Receiving a new realtime line slides the 10,000-line window by 1 (not truncating to 1,000!).
  app.handleRealtimeTaskLog({
    data: {
      offset: 10000,
      log_total: 10001,
      lines: ['steps: 50%|#####-----| 10001/20000'],
      reset: false,
      truncated: false,
    },
  });
  assert.equal(app.logFullLines.length, 10000);
  assert.equal(app.logFullOffset, 1);
  assert.equal(app.logFullLines[app.logFullLines.length - 1], 'steps: 50%|#####-----| 10001/20000');

  // Auto-fill check sees window is already at max capacity -> 0 extra HTTP requests!
  const container = doc.createElement('div');
  container.clientHeight = 600;
  container.scrollHeight = 80;
  app._maybeAutoFillLogViewport(container);
  assert.equal(requests.length, 0, 'folded live viewport at max window must not re-fetch history on new lines');

  // 2. Detail snapshot with 1,000 tail lines merges into the 10,000-line window instead of truncating it to 1,000.
  app._applyMonitorLogSnapshot(
    Array.from({ length: 1000 }, (_, i) => `steps: 50%|#####-----| ${9003 + i}/20000`),
    10002,
    true,
    {},
  );
  assert.equal(app.logFullLines.length, 10000);
  assert.equal(app.logFullOffset, 2);
  assert.equal(app.logFullLines[app.logFullLines.length - 1], 'steps: 50%|#####-----| 10002/20000');
});

test('_populateFullLogs parses each log line once and highlights source filename matches via _overlaySearchMarks', () => {
  const { app, doc } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
    logTotal: 4,
    logFilteredTotal: 4,
    logFullOffset: 0,
    logFullLines: [
      '2026-12-12 10:00:00 INFO     init model anima_utils.py:12',
      '2026-12-12 10:00:01 WARNING  cache warm dataset.py:88',
      '2026-12-12 10:00:02 WARNING  cache warm dataset.py:88',
      '2026-12-12 10:00:03 INFO     done train.py:99',
    ],
    _logFullResultQuery: 'anima_utils',
    logFullMatches: [0],
    logFullMatchIdx: 0,
  });
  const container = doc.createElement('div');
  container.replaceChildren = (child) => { container.childNodes = [child]; };
  doc.elementsById.monitorDashboardLogs = container;
  const contentEl = doc.createElement('div');
  contentEl.querySelector = sel => (sel === '#monitorDashboardLogs' ? container : null);

  let parseCalls = 0;
  const origParse = app._parseLogRecord.bind(app);
  app._parseLogRecord = (line) => { parseCalls++; return origParse(line); };

  app._populateFullLogs(contentEl, false);
  assert.equal(parseCalls, 4, 'each raw log line should be parsed exactly once per render pass');
  const srcMarks = container.querySelectorAll('.log-line-source')[0].querySelectorAll('mark');
  assert.equal(srcMarks.map(m => m.textContent).join(''), 'anima_utils');
});

test('_resetLogPage clears full query, match index, result level, follow flags, loaded flag, and restore scroll', () => {
  const { app } = makeLogApp({
    logFullQuery: 'loss',
    logFullMatchIdx: 3,
    _logFullResultQuery: 'loss',
    _logFullResultLevel: 'error',
    logLevel: 'error',
    logOnlyMatches: true,
    logAutoScroll: false,
    _logAtBottom: false,
    _logFullLoaded: true,
    _logFullNeedsResync: true,
    _logFullSlide: true,
    _logManualPause: true,
    _logRestoreScroll: 420,
    _logSavedScroll: { top: 300, left: 10 },
  });

  app._resetLogPage();
  assert.equal(app.logFullQuery, '');
  assert.equal(app.logFullMatchIdx, -1);
  assert.equal(app._logFullResultLevel, 'all');
  assert.equal(app.logLevel, 'all');
  assert.equal(app.logOnlyMatches, false);
  assert.equal(app.logAutoScroll, true);
  assert.equal(app._logAtBottom, true);
  assert.equal(app._logFullLoaded, false);
  assert.equal(app._logFullNeedsResync, false);
  assert.equal(app._logFullSlide, false);
  assert.equal(app._logManualPause, false);
  assert.equal(app._logRestoreScroll, null);
  assert.equal(app._logSavedScroll, null);
});

test('clearLogSearch preserves scrollTop when highlight-only and anchors around visible line when exiting onlyMatches', async () => {
  const { app, doc, requests } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
    logTotal: 3000,
    logFilteredTotal: 3000,
    logFullOffset: 1000,
    logFullLines: ['ok', 'loss=0.1'],
    logFullQuery: 'loss',
    _logFullResultQuery: 'loss',
    logFullMatches: [1001],
    logFullMatchIdx: 0,
    logOnlyMatches: false,
    logFullLoading: false,
  });

  const container = doc.createElement('div');
  container.scrollTop = 360;
  const line = doc.createElement('div');
  line.className = 'log-line log-line-match log-line-current-match';
  line.dataset.lineNo = '1500';
  line.offsetTop = 350;
  line.offsetHeight = 20;
  line.classList = {
    remove(...names) {
      const set = new Set(line.className.split(/\s+/).filter(Boolean));
      names.forEach(n => set.delete(n));
      line.className = Array.from(set).join(' ');
    },
    contains(name) { return line.className.split(/\s+/).includes(name); },
  };
  const mark = doc.createElement('mark');
  mark.appendChild(doc.createTextNode('loss'));
  line.appendChild(mark);
  line.insertBefore = (node, ref) => {
    if (node.parentNode && Array.isArray(node.parentNode.childNodes)) {
      const oldIdx = node.parentNode.childNodes.indexOf(node);
      if (oldIdx >= 0) node.parentNode.childNodes.splice(oldIdx, 1);
    }
    node.parentNode = line;
    const idx = line.childNodes.indexOf(ref);
    if (idx >= 0) line.childNodes.splice(idx, 0, node);
    else line.childNodes.push(node);
  };
  line.removeChild = (node) => {
    const idx = line.childNodes.indexOf(node);
    if (idx >= 0) line.childNodes.splice(idx, 1);
    node.parentNode = null;
  };
  container.appendChild(line);
  doc.elementsById.monitorDashboardLogs = container;

  // 1. Highlight-only clear strips marks in place, issues 0 requests, and preserves exact scrollTop.
  app.clearLogSearch('loss');
  assert.equal(requests.length, 0);
  assert.equal(container.scrollTop, 360);
  assert.equal(container.querySelectorAll('mark').length, 0);
  assert.equal(line.classList.contains('log-line-match'), false);
  assert.equal(line.classList.contains('log-line-current-match'), false);

  // 2. Exiting onlyMatches fetches unfiltered slice centered around anchor line 1500.
  app.logFullQuery = 'loss';
  app._logFullResultQuery = 'loss';
  app.logOnlyMatches = true;
  app.logFullMatches = [1499];
  app.logFullMatchIdx = 0;
  app.logLineNumbers = [1500];
  app.clearLogSearch('loss');
  assert.equal(requests.length, 1);
  const expectedOffset = 1500 - 1 - Math.floor(app._logPageSize() / 3);
  assert.match(requests[0].url, new RegExp(`offset=${expectedOffset}`));
  assert.doesNotMatch(requests[0].url, /only_matches=true/);
  requests[0].resolve(response({ offset: expectedOffset, total: 3000, filtered_total: 3000, lines: [] }));
  await new Promise(resolve => setImmediate(resolve));
});

test('toggleLogOnlyMatches preserves current matchIdx without offset=0 override in a single request', async () => {
  const { app, requests } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
    logFullQuery: 'error',
    _logFullResultQuery: 'error',
    logFullMatches: [5, 1200, 2500],
    logFullMatchIdx: 2,
    logOnlyMatches: false,
  });

  app.toggleLogOnlyMatches();
  assert.equal(requests.length, 1);
  assert.match(requests[0].url, /only_matches=true/);
  assert.match(requests[0].url, /match_idx=2/);
  requests[0].resolve(response({
    offset: 0, total: 3000, filtered_total: 3,
    lines: ['e1', 'e2', 'e3'], line_numbers: [6, 1201, 2501],
    match_indices: [5, 1200, 2500],
  }));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(requests.length, 1);
  assert.equal(app.logFullMatchIdx, 2);
});

test('logFullNextMatch and logFullPrevMatch navigate in-place without HTTP request and clear collapsed burst override', () => {
  const { app, doc, requests } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
    logTotal: 20,
    logFilteredTotal: 20,
    logFullOffset: 0,
    logFullLines: new Array(20).fill('line'),
    logFullQuery: 'loss',
    _logFullResultQuery: 'loss',
    logFullMatches: [2, 8],
    logFullMatchIdx: 0,
    _logExpandedBursts: { 7: false },
  });

  const container = doc.createElement('div');
  container.scrollTop = 0;
  container.scrollHeight = 1000;
  container.clientHeight = 400;
  container.getBoundingClientRect = () => ({ top: 0 });
  const makeRow = (lineNo, top, cls) => {
    const el = doc.createElement('div');
    el.className = cls;
    el.dataset.lineNo = String(lineNo);
    el.offsetHeight = 20;
    el.getBoundingClientRect = () => ({ top });
    el.classList = {
      add(n) { const s = new Set(el.className.split(/\s+/).filter(Boolean)); s.add(n); el.className = Array.from(s).join(' '); },
      remove(n) { const s = new Set(el.className.split(/\s+/).filter(Boolean)); s.delete(n); el.className = Array.from(s).join(' '); },
      contains(n) { return el.className.split(/\s+/).includes(n); },
    };
    return el;
  };
  const r3 = makeRow(3, 60, 'log-line log-line-match log-line-current-match');
  const r9 = makeRow(9, 500, 'log-line log-line-match');
  const fold = doc.createElement('button');
  fold.className = 'log-fold-row';
  fold.dataset.burstStart = '7';
  fold.dataset.burstEnd = '12';
  container.appendChild(r3);
  container.appendChild(fold);
  container.appendChild(r9);
  const origQSA = container.querySelectorAll.bind(container);
  container.querySelectorAll = (sel) => {
    if (sel === '.log-fold-row[data-burst-start]') return [fold];
    return origQSA(sel);
  };
  container.querySelector = (sel) => {
    const m = sel.match(/data-line-no="(\d+)"/);
    if (m) return [r3, r9].find(el => el.dataset.lineNo === m[1]) || null;
    return null;
  };
  doc.elementsById.monitorDashboardLogs = container;

  app.logFullNextMatch();
  assert.equal(requests.length, 0, 'in-window match navigation must not issue HTTP request');
  assert.equal(app.logFullMatchIdx, 1);
  assert.equal(r3.classList.contains('log-line-current-match'), false);
  assert.equal(r9.classList.contains('log-line-current-match'), true);
  assert.equal(app._logExpandedBursts[7], undefined, 'manual collapse override covering match line should be cleared');
  assert.equal(container.scrollTop, 310, 'should center target match line in viewport');

  app.logFullPrevMatch();
  assert.equal(requests.length, 0);
  assert.equal(app.logFullMatchIdx, 0);
  assert.equal(r3.classList.contains('log-line-current-match'), true);
});

test('gotoLogLine ignores empty, zero, and negative inputs and clamps values beyond logTotal', async () => {
  const { app, requests } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    logTotal: 500,
    logFilteredTotal: 500,
    logFullOffset: 0,
    logFullLines: ['first'],
  });

  await app.gotoLogLine('');
  await app.gotoLogLine('   ');
  await app.gotoLogLine(0);
  await app.gotoLogLine(-12);
  await app.gotoLogLine('abc');
  assert.equal(requests.length, 0);
  assert.equal(app._logScrollTarget ?? null, null);

  const pending = app.gotoLogLine(99999);
  assert.equal(requests.length, 1);
  requests[0].resolve(response({ offset: 166, total: 500, filtered_total: 500, lines: ['end'] }));
  await pending;
  assert.equal(app._logScrollTarget, 499, 'target should be clamped to logTotal (1-based 500 -> 0-based 499)');
  clearTimeout(app._logJumpFlashTimer);
});

test('history mode setLogFoldProgress and setLogWordWrap anchor by visible line instead of jumping to top', () => {
  const { app, doc } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
    logAutoScroll: true,
    _logAtBottom: true,
    logFoldProgress: true,
    logWordWrap: true,
    logTotal: 20,
    logFilteredTotal: 20,
    logFullOffset: 0,
    logFullLines: ['L1', 'L2'],
  });
  const container = doc.createElement('div');
  container.scrollTop = 200;
  container.scrollHeight = 1200;
  container.clientHeight = 400;
  const row = doc.createElement('div');
  row.className = 'log-line';
  row.dataset.lineNo = '5';
  row.offsetTop = 210;
  row.offsetHeight = 20;
  container.appendChild(row);
  container.querySelectorAll = (sel) => sel.includes('.log-line[data-line-no]') ? [row] : [];
  container.querySelector = (sel) => sel.includes('data-line-no="5"') ? row : null;
  container.classList = { toggle() {} };
  doc.elementsById.monitorDashboardLogs = container;

  app.setLogFoldProgress(false);
  assert.equal(app._logPendingScrollAnchor?.lineNo, 5);
  assert.equal(app._logPendingScrollAnchor?.deltaTop, 10);

  // Move row position to simulate wrap height change, then disable word wrap.
  row.offsetTop = 180;
  container.scrollTop = 170;
  app.setLogWordWrap(false);
  assert.equal(container.scrollTop, 170);
});

test('_logExpandedBursts migrates key when upward chunk prepends and shifts startLineNo', () => {
  const { app } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    logFoldProgress: true,
    _logExpandedBursts: { 1002: true },
  });
  const lines = [
    'steps:  10%|#         | 1/10 [00:01<00:09, 1.00s/it, avr_loss=0.12]',
    'steps:  20%|##        | 2/10 [00:02<00:08, 1.01s/it, avr_loss=0.11]',
    'steps:  30%|###       | 3/10 [00:03<00:07, 1.02s/it, avr_loss=0.10]',
  ];
  const items = app._buildDisplayItems(lines, 999, '', null);
  assert.equal(items.length, 1);
  assert.equal(items[0].type, 'burst');
  assert.equal(items[0].startLineNo, 1000);
  assert.equal(items[0].expanded, true);
  assert.equal(app._logExpandedBursts[1000], true);
  assert.equal(app._logExpandedBursts[1002], undefined);
});

test('manual pause at bottom resists 1px auto-resume and downward edge-load updates logUnreadCount', async () => {
  const { app, doc, requests } = makeLogApp({
    _logFullSourceKey: 'task:T1',
    _monitorRealtimeTopic: 'task:T1',
    logTotal: 110,
    logFilteredTotal: 110,
    _liveLogEnd: 110,
    logFullOffset: 0,
    logFullLines: new Array(100).fill('line'),
    logAutoScroll: true,
    _logAtBottom: true,
  });
  const shell = doc.createElement('div');
  const container = doc.createElement('div');
  container.scrollTop = 600;
  container.scrollHeight = 1000;
  container.clientHeight = 400;
  shell.querySelector = sel => (sel === '#monitorDashboardLogs' ? container : null);
  doc.elementsById.monitorDashboardLogs = container;
  app._bindLogScroll(shell);

  // Manual pause at bottom sets _logManualPause; a 1px scroll jitter at tail must NOT auto-resume.
  app.logTotal = 100;
  app.toggleLogFollow();
  assert.equal(app.logAutoScroll, false);
  assert.equal(app._logManualPause, true);
  container.scrollTop = 599;
  container.onscroll();
  assert.equal(app.logAutoScroll, false, 'manual pause at bottom must not auto-resume on 1px nudge');

  // Downward edge load pulls 5 of 10 unloaded tail lines -> unread drops to 5.
  app.logTotal = 110;
  app.logUnreadCount = 10;
  const downPending = app._loadAdjacentLogChunk('down');
  requests[0].resolve(response({
    offset: 100, total: 110, filtered_total: 110,
    lines: new Array(5).fill('new'),
  }));
  await downPending;
  assert.equal(app.logUnreadCount, 5);
  clearTimeout(app._logJumpFlashTimer);
});

test('tab switch scroll save and restore preserves scrollTop and scrollLeft', () => {
  const { app, doc } = makeLogApp();
  const panel = doc.createElement('div');
  const container = doc.createElement('div');
  container.scrollTop = 740;
  container.scrollLeft = 42;
  panel.querySelector = sel => (sel === '#monitorDashboardLogs' ? container : null);
  doc.elementsById.monitorDashboardLogs = container;

  app._saveLogTabScroll(panel);
  container.scrollTop = 0;
  container.scrollLeft = 0;

  app._restoreLogTabScroll(panel);
  assert.equal(container.scrollTop, 740);
  assert.equal(container.scrollLeft, 42);
  assert.equal(app._logSavedScroll, null);
});

test('frontend severity matches LyCORIS, Python warnings, glog W-prefix, and ignores lowercase error prose', () => {
  const { app } = makeLogApp();
  assert.equal(app._classifyDisplaySeverity('2026-12-12 |[LyCORIS]-WARNING: rank mismatch'), 'warn');
  assert.equal(app._classifyDisplaySeverity('[LyCORIS]-WARNING: rank mismatch'), 'warn');
  assert.equal(app._classifyDisplaySeverity('UserWarning: falling back to slow path'), 'warn');
  assert.equal(app._classifyDisplaySeverity('SyntaxWarning: invalid escape sequence'), 'warn');
  assert.equal(app._classifyDisplaySeverity('/root/lib/lpw.py:64: SyntaxWarning: invalid escape'), 'warn');
  assert.equal(app._classifyDisplaySeverity('W1212 13:20:30.835000 12345 torch/_inductor/utils.py:42] foo'), 'warn');
  assert.equal(app._classifyDisplaySeverity('error: this is just lowercase prose'), 'normal');
  assert.equal(app._classifyDisplaySeverity('KeyError: missing_key'), 'error');
  assert.equal(app._classifyDisplaySeverity('cuda out of memory'), 'error');
});

test('syntax highlighting fixes 832x1216, apostrophes, bare domains, Windows paths with spaces, and Rich indent', () => {
  const { app } = makeLogApp();

  // Both numbers in 832x1216 highlight as .log-num.
  const resDom = app._buildLogLineDom('bucket 832x1216 ready', '', '', 1);
  assert.deepEqual(resDom.querySelectorAll('.log-num').map(s => s.textContent), ['832', '1216']);

  // English apostrophes do not turn prose into a string token.
  const aposDom = app._buildLogLineDom("it's okay and we don't care", '', '', 2);
  assert.equal(aposDom.querySelectorAll('.log-str').length, 0);

  // Bare module-like names (backend.app, model.net) are NOT colored as URLs.
  const domDom = app._buildLogLineDom('imported backend.app and model.net', '', '', 3);
  assert.equal(domDom.querySelectorAll('.log-url').length, 0);

  // Real URLs and www/path domains still highlight as .log-url.
  const realUrlDom = app._buildLogLineDom('see https://example.com/a and www.example.org/b', '', '', 4);
  assert.equal(realUrlDom.querySelectorAll('.log-url').length, 2);

  // Windows path containing spaces highlights as a single .log-path token without swallowing trailing prose.
  const winDom = app._buildLogLineDom('Loading C:\\Program Files\\App\\model.safetensors done', '', '', 5);
  assert.deepEqual(winDom.querySelectorAll('.log-path').map(s => s.textContent), ['C:\\Program Files\\App\\model.safetensors']);
  const winProseDom = app._buildLogLineDom('C:\\foo\\bar done loading config.toml', '', '', 7);
  assert.ok(!winProseDom.querySelectorAll('.log-path').some(s => s.textContent.includes('done loading')));

  // Resolution pairs highlight both numbers while conv3x3 does not half-highlight trailing 3.
  const convDom = app._buildLogLineDom('layer conv3x3 stride 3x3', '', '', 8);
  assert.deepEqual(convDom.querySelectorAll('.log-num').map(s => s.textContent), ['3', '3']);

  // Timestamp-less Rich continuation WARNING preserves leading indentation.
  const richRec = app._parseLogRecord('                    WARNING  retry step 3');
  assert.equal(richRec.indent, '                    ');
  const richRoot = app._buildLogLineDom('                    WARNING  retry step 3', '', 'log-line-warn', 6);
  assert.ok(richRoot.querySelectorAll('.log-line-text')[0].textContent.startsWith('                    WARNING'));
});

test('repeat-coalesced entry updates displayLineNo when search or target selects a later sub-line', () => {
  const { app } = makeLogApp();
  const lines = [
    '2026-11-29 17:14:10 WARNING  cache miss loader.py:12',
    '2026-11-29 17:14:11 WARNING  cache miss loader.py:12',
  ];
  const entries = app._coalesceRichLogLines(lines, 192, '17:14:11', null);
  assert.equal(entries.length, 1);
  assert.equal(entries[0].count, 2);
  assert.equal(entries[0].lineNo, 193);
  assert.equal(entries[0].displayLineNo, 194);
  assert.match(entries[0].text, /17:14:11/);
});

test('setLogLevel clears stale _logAtBottom for history sparse views and clearLogSearch is a no-op when empty', () => {
  let renders = 0;
  const { app, requests } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
    logLevel: 'all',
    _logAtBottom: true,
    logFullQuery: '',
    _logFullResultQuery: '',
    logOnlyMatches: false,
    logFullLoading: false,
    renderDashboard() { renders++; },
  });

  app.clearLogSearch('');
  assert.equal(renders, 0);
  assert.equal(requests.length, 0);

  app.setLogLevel('warn');
  assert.equal(app._logAtBottom, false);
  assert.equal(requests.length, 1);
  assert.match(requests[0].url, /level=warn/);
  assert.match(requests[0].url, /offset=0/);
});

test('clearLogSearch under sparse level sends anchor_line with offset=0 and never cancels unrelated setLogLevel fetches', async () => {
  const { app, doc, requests } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
    logTotal: 10000,
    logFilteredTotal: 2,
    logLevel: 'warn',
    logOnlyMatches: true,
    logFullOffset: 0,
    logFullLines: ['warn 500 needle', 'warn 8000 needle'],
    logLineNumbers: [500, 8000],
    logFullQuery: 'needle',
    _logFullResultQuery: 'needle',
    logFullMatches: [499, 7999],
    logFullMatchIdx: 1,
    logFullLoading: false,
  });

  const container = doc.createElement('div');
  container.scrollTop = 20;
  const row = doc.createElement('div');
  row.className = 'log-line';
  row.dataset.lineNo = '8000';
  row.offsetTop = 20;
  row.offsetHeight = 20;
  container.appendChild(row);
  container.querySelectorAll = sel => (sel.includes('.log-line[data-line-no]') ? [row] : []);
  doc.elementsById.monitorDashboardLogs = container;

  // 1. Exiting onlyMatches under warn sends anchor_line=8000 with sparse offset=0 (never 7666).
  app.clearLogSearch('needle');
  assert.equal(requests.length, 1);
  assert.match(requests[0].url, /level=warn/);
  assert.match(requests[0].url, /anchor_line=8000/);
  assert.match(requests[0].url, /offset=0/);
  assert.doesNotMatch(requests[0].url, /only_matches=true/);
  requests[0].resolve(response({
    offset: 0, total: 10000, filtered_total: 5,
    lines: ['w1', 'w2', 'w3', 'w4', 'w5'],
    line_numbers: [500, 1200, 3000, 6000, 8000],
  }));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.logFullLines.length, 5);

  // 2. Fallback anchorLine uses logLineNumbers[0] when DOM anchor & matchIdx are unavailable.
  container.querySelectorAll = () => [];
  app.logOnlyMatches = true;
  app.logFullQuery = 'needle';
  app._logFullResultQuery = 'needle';
  app.logFullMatchIdx = -1;
  app.logFullMatches = [];
  app.logFullOffset = 2;
  app.logLineNumbers = [500, 8000];
  app.clearLogSearch('needle');
  assert.equal(requests.length, 2);
  assert.match(requests[1].url, /anchor_line=500/);
  assert.match(requests[1].url, /offset=0/);
  requests[1].resolve(response({
    offset: 0, total: 10000, filtered_total: 5,
    lines: ['w1', 'w2'], line_numbers: [500, 8000],
  }));
  await new Promise(resolve => setImmediate(resolve));

  // 3. Pressing Esc in an empty search box while setLogLevel('warn') is loading does NOT cancel it.
  app.logLevel = 'all';
  app.logFullOffset = 5000;
  app.logLineNumbers = null;
  app.logFullQuery = '';
  app._logFullResultQuery = '';
  app.logFullMatches = [];
  app.logOnlyMatches = false;
  app.setLogLevel('warn');
  assert.equal(requests.length, 3);
  assert.equal(app.logFullLoading, true);
  const seqBeforeEsc = app._logSliceRequestSeq;
  app.clearLogSearch();
  assert.equal(app._logSliceRequestSeq, seqBeforeEsc, 'empty clearLogSearch must not bump request seq');
  assert.equal(app.logFullLoading, true, 'empty clearLogSearch must not clear unrelated loading state');
  assert.equal(requests.length, 3, 'empty clearLogSearch must not issue a replacement request');
  requests[2].resolve(response({
    offset: 0, total: 10000, filtered_total: 2,
    lines: ['warn A', 'warn B'], line_numbers: [500, 8000],
  }));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.logFullLoading, false);
  assert.deepEqual(Array.from(app.logFullLines), ['warn A', 'warn B']);

  // 4. Clearing an active search while level switch is in flight sends anchor_line + sparse offset=0.
  app.logLevel = 'all';
  app.logFullOffset = 5000;
  app.logLineNumbers = null;
  app.logFullQuery = 'err';
  app.setLogLevel('warn');
  assert.equal(requests.length, 4);
  app.clearLogSearch();
  assert.equal(requests.length, 5);
  assert.match(requests[4].url, /level=warn/);
  assert.match(requests[4].url, /offset=0/);
  assert.match(requests[4].url, /anchor_line=5001/);
  requests[4].resolve(response({
    offset: 0, total: 10000, filtered_total: 2,
    lines: ['warn A', 'warn B'], line_numbers: [500, 8000],
  }));
  await new Promise(resolve => setImmediate(resolve));
});

test('collapsed burst expansion reads live search context after clearLogSearch, _jumpToMatchIdx, and mid-animation clear', async () => {
  const animations = [];
  class FakeAnimElement {}
  FakeAnimElement.prototype.animate = function animate() {
    let resolveFinished;
    const finished = new Promise(resolve => { resolveFinished = resolve; });
    const anim = {
      finished,
      cancel() { resolveFinished(); },
      complete() { resolveFinished(); },
    };
    animations.push(anim);
    return anim;
  };

  const { app, doc, requests } = makeLogApp({
    selectedRunDir: 'output/hist-run',
    liveTaskId: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/hist-run' },
    logFoldProgress: true,
    logTotal: 6,
    logFilteredTotal: 6,
    logFullOffset: 0,
    logFullLines: [
      '2026-12-12 10:00:00 INFO     start train.py:1',
      'steps:  25%|##        | 1/4 [00:01<00:03, 1.00s/it, avr_loss=0.12]',
      'steps:  50%|#####     | 2/4 [00:02<00:02, 1.00s/it, avr_loss=0.11]',
      'steps:  75%|#######   | 3/4 [00:03<00:01, 1.00s/it, avr_loss=0.10]',
      '2026-12-12 10:00:05 INFO     checkpoint avr_loss=0.09 train.py:20',
      '2026-12-12 10:00:06 INFO     done train.py:30',
    ],
    logFullQuery: 'avr_loss',
    _logFullResultQuery: 'avr_loss',
    logFullMatches: [1, 2, 4],
    logFullMatchIdx: 0,
  }, null, { Element: FakeAnimElement });

  const enhanceEl = (el) => {
    el.isConnected = true;
    el.offsetTop = 20;
    el.offsetHeight = 20;
    el.getBoundingClientRect = () => ({ top: 20, height: 120 });
    el.remove = () => {
      if (!el.parentNode) return;
      const idx = el.parentNode.childNodes.indexOf(el);
      if (idx >= 0) el.parentNode.childNodes.splice(idx, 1);
      el.parentNode = null;
    };
    el.insertBefore = (node, ref) => {
      if (node.parentNode && Array.isArray(node.parentNode.childNodes)) {
        const oldIdx = node.parentNode.childNodes.indexOf(node);
        if (oldIdx >= 0) node.parentNode.childNodes.splice(oldIdx, 1);
      }
      node.parentNode = el;
      const idx = el.childNodes.indexOf(ref);
      if (idx >= 0) el.childNodes.splice(idx, 0, node);
      else el.childNodes.push(node);
    };
    el.removeChild = (node) => {
      const idx = el.childNodes.indexOf(node);
      if (idx >= 0) el.childNodes.splice(idx, 1);
      node.parentNode = null;
    };
    el.classList = {
      add(...names) {
        const set = new Set((el.className || '').split(/\s+/).filter(Boolean));
        names.forEach(n => set.add(n));
        el.className = Array.from(set).join(' ');
      },
      remove(...names) {
        const set = new Set((el.className || '').split(/\s+/).filter(Boolean));
        names.forEach(n => set.delete(n));
        el.className = Array.from(set).join(' ');
      },
      toggle(cls, force) {
        const set = new Set((el.className || '').split(/\s+/).filter(Boolean));
        if (force) set.add(cls); else set.delete(cls);
        el.className = Array.from(set).join(' ');
      },
      contains(cls) { return (el.className || '').split(/\s+/).includes(cls); },
    };
    const origQSA = el.querySelectorAll.bind(el);
    el.querySelectorAll = (sel) => {
      if (sel === '.log-fold-row[data-burst-start]') {
        return origQSA('.log-fold-row').filter(n => n.dataset?.burstStart != null);
      }
      if (sel.includes('.log-line[data-line-no]')) {
        return origQSA('.log-line').filter(n => n.dataset?.lineNo != null);
      }
      return origQSA(sel);
    };
    el.querySelector = (sel) => {
      const lineMatch = sel.match(/^\.log-line\[data-line-no="(\d+)"\]$/);
      if (lineMatch) {
        return origQSA('.log-line').find(n => n.dataset?.lineNo === lineMatch[1]) || null;
      }
      return el.querySelectorAll(sel)[0] || null;
    };
    Object.defineProperty(el, 'children', {
      configurable: true,
      get() { return el.childNodes.filter(c => c.nodeType === 1); },
    });
    Object.defineProperty(el, 'lastElementChild', {
      configurable: true,
      get() { const ch = el.children; return ch[ch.length - 1] || null; },
    });
    el.animate = FakeAnimElement.prototype.animate;
    return el;
  };
  const origCreate = doc.createElement;
  doc.createElement = tag => enhanceEl(origCreate(tag));

  const container = doc.createElement('div');
  container.clientHeight = 360;
  container.replaceChildren = (child) => { child.parentNode = container; container.childNodes = [child]; };
  doc.elementsById.monitorDashboardLogs = container;
  const contentEl = doc.createElement('div');
  contentEl.querySelector = sel => (sel === '#monitorDashboardLogs' ? container : null);

  app._populateFullLogs(contentEl, false);
  const group = container.querySelector('.log-burst-group');
  const foldBtn = group.querySelector('.log-fold-row');
  assert.equal(foldBtn._burstCtx, undefined, 'fold row must not freeze stale search context');

  // 1. Collapse burst, move active match outside burst via _jumpToMatchIdx fast path, then re-expand.
  foldBtn._listeners.click[0](); // collapse
  animations.at(-1).complete();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(group.querySelector('.log-burst-lines'), null);

  app._jumpToMatchIdx(2); // line 5 outside burst
  assert.equal(requests.length, 0);
  foldBtn._listeners.click[0](); // expand using live match idx
  animations.at(-1).complete();
  await new Promise(resolve => setImmediate(resolve));
  const currentMatches = container.querySelectorAll('.log-line-current-match');
  assert.deepEqual(currentMatches.map(el => el.dataset.lineNo), ['5'], 're-expanding collapsed burst must not revive stale current-match');

  // 2. Collapse burst, clear search via DOM fast path, then re-expand -> zero marks/match classes.
  foldBtn._listeners.click[0](); // collapse
  animations.at(-1).complete();
  await new Promise(resolve => setImmediate(resolve));
  app.clearLogSearch('avr_loss');
  assert.equal(requests.length, 0);
  foldBtn._listeners.click[0](); // expand after clear
  animations.at(-1).complete();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(group.querySelectorAll('mark').length, 0);
  assert.equal(group.querySelectorAll('.log-line-match').length, 0);
  assert.equal(group.querySelectorAll('.log-line-current-match').length, 0);

  // 3. Clearing search mid-expand animation ensures deferred off-screen burst rows render without stale <mark>.
  const largeLines = Array.from({ length: 50 }, (_, i) =>
    `steps:  50%|#####     | ${i + 1}/50 [00:01<00:01, 1.00s/it, avr_loss=0.10]`
  );
  app.logTotal = 50;
  app.logFilteredTotal = 50;
  app.logFullLines = largeLines;
  app.logFullQuery = 'avr_loss';
  app._logFullResultQuery = 'avr_loss';
  app.logFullMatches = Array.from({ length: 50 }, (_, i) => i);
  app.logFullMatchIdx = 0;
  app._logExpandedBursts = { 1: false };
  app._populateFullLogs(contentEl, false);

  const largeGroup = container.querySelector('.log-burst-group');
  const largeBtn = largeGroup.querySelector('.log-fold-row');
  largeBtn._listeners.click[0](); // starts 180ms expand animation with partial visibleCap rows
  const midAnim = animations.at(-1);
  const initialCount = largeGroup.querySelector('.log-burst-lines').children.length;
  assert.ok(initialCount < 50, 'large burst should stage initial visible slice before animation finishes');

  app.clearLogSearch('avr_loss');
  midAnim.complete();
  await new Promise(resolve => setImmediate(resolve));
  const box = largeGroup.querySelector('.log-burst-lines');
  assert.equal(box.children.length, 50);
  assert.equal(box.querySelectorAll('mark').length, 0, 'deferred burst rows appended after mid-animation clear must have no stale <mark>');
  assert.equal(box.querySelectorAll('.log-line-match').length, 0);
  assert.equal(box.querySelectorAll('.log-line-current-match').length, 0);
});

test('fold pill computes segment duration, loss trend/NaN, dual progress bar, incomplete sampling, and live-tail deduplication', () => {
  const { app } = makeLogApp({
    monitorData: { state: 'IDLE' },
    logFoldProgress: true,
    logLevel: 'all',
    logOnlyMatches: false,
  });

  // 1. Completed steps burst: duration delta, descending loss, dual-segment bar.
  const stepsLines = [
    'steps:  95%|######### | 2014/2120 [2:59:18<09:26,  5.34s/it, avr_loss=0.0362]',
    'steps:  98%|##########| 2067/2120 [3:04:01<04:43,  5.34s/it, avr_loss=0.0356]',
    'saving checkpoint: /tmp/model.safetensors',
  ];
  const stepItems = app._buildDisplayItems(stepsLines, 0, '', null);
  const stepBurst = stepItems.find(it => it.type === 'burst');
  assert.equal(stepBurst.duration, '04:43');
  assert.equal(stepBurst.lossStart, '0.0362');
  assert.equal(stepBurst.loss, '0.0356');
  assert.equal(stepBurst.lossNonFinite, false);
  const stepRow = app._buildFoldRowDom(stepBurst);
  const stepBody = stepRow.querySelectorAll('.log-fold-body')[0];
  assert.equal(stepBody.querySelectorAll('.log-fold-chevron').length, 1);
  assert.equal(stepRow.querySelectorAll('.log-fold-bar-prev').length, 1);
  assert.equal(stepRow.querySelectorAll('.log-fold-bar-delta').length, 1);
  assert.equal(stepRow.querySelectorAll('.log-fold-loss-down').length, 1);
  assert.ok(stepRow.textContent.includes('04:43'));
  assert.ok(stepRow.textContent.includes('0.0362 → 0.0356'));

  // 2. Non-finite loss (nan) flags pill danger; rising finite loss stays neutral.
  const nanItems = app._buildDisplayItems([
    'steps:  50%|#####     | 500/1000 [01:10<01:10, 1.00s/it, avr_loss=0.0349]',
    'steps:  51%|#####     | 510/1000 [01:20<01:00, 1.00s/it, avr_loss=nan]',
    'ERROR non-finite loss',
  ], 0, '', null);
  const nanBurst = nanItems.find(it => it.type === 'burst');
  assert.equal(nanBurst.lossNonFinite, true);
  const nanRow = app._buildFoldRowDom(nanBurst);
  assert.equal(nanRow.querySelectorAll('.log-fold-loss-danger').length, 1);
  assert.ok(nanRow.querySelectorAll('.log-fold-body')[0].className.includes('is-danger'));

  const riseItems = app._buildDisplayItems([
    'steps:  50%|#####     | 500/1000 [01:10<01:10, 1.00s/it, avr_loss=0.0342]',
    'steps:  51%|#####     | 510/1000 [01:10<01:10, 1.00s/it, avr_loss=0.0349]',
    'done',
  ], 0, '', null);
  const riseBurst = riseItems.find(it => it.type === 'burst');
  assert.equal(riseBurst.duration, ''); // zero delta omitted cleanly
  const riseRow = app._buildFoldRowDom(riseBurst);
  assert.equal(riseRow.querySelectorAll('.log-fold-loss-down').length, 0);
  assert.equal(riseRow.querySelectorAll('.log-fold-loss-danger').length, 0);

  // 3. Sampling incomplete marks warning; completed sampling omits leading 0-.
  const sampleItems = app._buildDisplayItems([
    'Sampling:   0%|          | 0/30 [00:00<?, ?it/s]',
    'Sampling:  47%|####6     | 14/30 [00:19<00:21, 1.35s/it]',
    'Preview interrupted',
  ], 0, '', null);
  const sampleBurst = sampleItems.find(it => it.type === 'burst');
  assert.equal(sampleBurst.incomplete, true);
  const sampleRow = app._buildFoldRowDom(sampleBurst);
  assert.ok(sampleRow.querySelectorAll('.log-fold-body')[0].className.includes('is-warn'));
  assert.ok(sampleRow.textContent.includes('14/30'));

  // 4. Active live tail burst deduplicates speed/loss/duration from fold pill.
  const { app: liveApp } = makeLogApp({
    monitorData: { state: 'RUNNING', active_task: { id: 'T1' } },
    logFoldProgress: true,
    logLevel: 'all',
    logOnlyMatches: false,
    logTotal: 3,
    logFilteredTotal: 3,
    logFullOffset: 0,
    logFullLines: [
      'steps:  98%|######### | 2067/2120 [3:04:01<04:43, 5.34s/it, avr_loss=0.0356]',
      'steps:  99%|######### | 2107/2120 [3:07:37<01:09, 5.34s/it, avr_loss=0.0351]',
      'steps:  99%|######### | 2108/2120 [3:07:42<01:04, 5.34s/it, avr_loss=0.0351]',
    ],
  });
  const liveItems = liveApp._buildDisplayItems(liveApp.logFullLines, 0, '', null);
  const liveBurst = liveItems.find(it => it.type === 'burst');
  assert.equal(liveBurst.activeTail, true);
  const liveRow = liveApp._buildFoldRowDom(liveBurst);
  assert.equal(liveRow.textContent.includes('5.34s/it'), false);
  assert.equal(liveRow.textContent.includes('0.0351'), false);
});

test('clicking expanded fold guide collapses burst group while normal gutter click still pins line', () => {
  const { app, doc } = makeLogApp({
    monitorData: { state: 'IDLE' },
    logFoldProgress: true,
    logLevel: 'all',
    logOnlyMatches: false,
  });

  const collapsedCalls = [];
  app._toggleBurstGroup = (group, burst, expand) => {
    collapsedCalls.push({ group, burst, expand });
  };
  const pinnedLines = [];
  app._setPinnedLine = lineNo => pinnedLines.push(lineNo);

  const container = doc.createElement('div');
  const contentEl = doc.createElement('div');
  contentEl.querySelector = sel => (sel === '#monitorDashboardLogs' ? container : null);
  app._bindLogScroll(contentEl);

  const burst = { startLineNo: 10, endLineNo: 12, expanded: true };
  const group = doc.createElement('div');
  const foldBtn = doc.createElement('button');
  foldBtn._burstRef = burst;
  group.querySelector = sel => (sel === '.log-fold-row' ? foldBtn : null);
  const linesBox = doc.createElement('div');
  const guideClasses = new Set();
  linesBox.classList = {
    add: cls => guideClasses.add(cls),
    remove: cls => guideClasses.delete(cls),
  };
  const guideEl = {
    closest: sel => (sel === '.log-fold-guide' ? guideEl : (sel === '.log-burst-group' ? group : (sel === '.log-burst-lines' ? linesBox : null))),
  };

  container.onmouseover({ target: guideEl });
  assert.equal(guideClasses.has('is-guide-hover'), true);

  let stopped = false;
  container.onclick({ target: guideEl, stopPropagation() { stopped = true; } });
  assert.equal(stopped, true);
  assert.deepEqual(collapsedCalls, [{ group, burst, expand: false }]);
  assert.deepEqual(pinnedLines, []);

  container.onmouseleave();
  assert.equal(guideClasses.has('is-guide-hover'), false);

  const lineEl = { dataset: { lineNo: '42' } };
  const gutterEl = { closest: sel => (sel === '.log-gutter' ? gutterEl : (sel === '.log-line' ? lineEl : null)) };
  container.onclick({ target: gutterEl, stopPropagation() {} });
  assert.deepEqual(pinnedLines, [42]);
});
