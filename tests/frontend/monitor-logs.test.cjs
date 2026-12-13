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
      const out = [];
      const walk = (node) => {
        for (const ch of node.childNodes) {
          if (ch.nodeType === 1) {
            const matchTag = selector.toUpperCase() === ch.tagName;
            const matchClass = selector.startsWith('.') && ch.className.split(/\s+/).includes(selector.slice(1));
            if (matchTag || matchClass) out.push(ch);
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
  clearTimeout(app._logFloatIdleTimer);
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

test('R2 floating Top/Bottom pills respect scroll direction, boundaries, and Option B dock coexistence', () => {
  const { app } = makeLogApp({
    monitorData: { state: 'RUNNING', active_task: { id: 'T1' } },
    logTotal: 2000,
    logFilteredTotal: 2000,
    logFullOffset: 500,
    logFullLines: new Array(1000).fill('row'),
    logAtTop: false,
    logAtBottom: false,
    logAutoScroll: true,
    _logScrollActive: true,
  });

  // Scrolling up reveals Top pill only.
  app._logScrollDir = 'up';
  app._refreshLogFloatVisibility();
  assert.equal(app.logFloatTopVisible, true);
  assert.equal(app.logFloatBotVisible, false);

  // Scrolling down reveals Bottom pill when dock notice is closed.
  app._logScrollDir = 'down';
  app._refreshLogFloatVisibility();
  assert.equal(app.logFloatTopVisible, false);
  assert.equal(app.logFloatBotVisible, true);

  // When live follow is paused (Option B dock bar open), floating Bottom pill yields to the dock bar.
  app.logAutoScroll = false;
  app._refreshLogFloatVisibility();
  assert.equal(app.logFloatBotVisible, false);

  // At very top (offset 0, logAtTop true), Top pill stays hidden even when scrolling up.
  app.logFullOffset = 0;
  app.logAtTop = true;
  app._logScrollDir = 'up';
  app._refreshLogFloatVisibility();
  assert.equal(app.logFloatTopVisible, false);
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
  assert.equal(container.scrollTop, 20528, 'scrollTop stays anchored with top hint height delta, never resets to 0');

  // Abort / fail cleanly and confirm hint is removed in place with scrollTop restored.
  requests[0].reject(new Error('network timeout'));
  await pending;
  assert.equal(inner.querySelectorAll('.log-edge-loading').length, 0);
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
