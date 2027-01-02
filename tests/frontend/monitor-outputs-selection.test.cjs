const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins, deferred, response, readRepo } = require('./helpers.cjs');

const dictionary = JSON.parse(readRepo('frontend/i18n/en-US.json'));

function translate(key) {
  return key.split('.').reduce((value, part) => value?.[part], dictionary) ?? key;
}

function createClassList(initial = '') {
  const set = new Set(String(initial).split(/\s+/).filter(Boolean));
  return {
    add: (...cs) => cs.forEach(c => String(c).split(/\s+/).filter(Boolean).forEach(cls => set.add(cls))),
    remove: (...cs) => cs.forEach(c => String(c).split(/\s+/).filter(Boolean).forEach(cls => set.delete(cls))),
    toggle(c, force) {
      const on = force === undefined ? !set.has(c) : Boolean(force);
      if (on) set.add(c);
      else set.delete(c);
      return on;
    },
    contains: c => set.has(c),
  };
}

function decodeHtml(str) {
  return String(str)
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&amp;/g, '&');
}

function parseAttributes(raw) {
  const attrs = {};
  const re = /([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(raw))) {
    attrs[m[1]] = m[2] !== undefined ? decodeHtml(m[2])
      : m[3] !== undefined ? decodeHtml(m[3])
        : m[4] !== undefined ? decodeHtml(m[4]) : '';
  }
  return attrs;
}

function createDomHarness() {
  const docState = { activeElement: null, elementsById: new Map() };

  function makeNode(tag, attrs = {}, text = '') {
    const classList = createClassList(attrs.class || '');
    const node = {
      tagName: tag.toUpperCase(),
      attrs: { ...attrs },
      id: attrs.id || '',
      type: attrs.type || '',
      checked: Object.prototype.hasOwnProperty.call(attrs, 'checked'),
      disabled: Object.prototype.hasOwnProperty.call(attrs, 'disabled'),
      value: attrs.value || '',
      selectionStart: 0,
      selectionEnd: 0,
      scrollTop: 0,
      hidden: Object.prototype.hasOwnProperty.call(attrs, 'hidden'),
      dataset: {},
      classList,
      children: [],
      childNodes: [],
      parentNode: null,
      _rawHtml: '',
      _text: text,
      get firstElementChild() { return this.children[0] || null; },
      get textContent() {
        if (this.childNodes.length) {
          return this.childNodes.map(c => (typeof c === 'string' ? c : c.textContent)).join('');
        }
        return this._text;
      },
      setAttribute(name, value) {
        this.attrs[name] = String(value);
        if (name === 'id') this.id = String(value);
        if (name === 'checked') this.checked = true;
        if (name === 'disabled') this.disabled = true;
      },
      getAttribute(name) {
        return Object.prototype.hasOwnProperty.call(this.attrs, name) ? this.attrs[name] : null;
      },
      removeAttribute(name) {
        delete this.attrs[name];
        if (name === 'checked') this.checked = false;
        if (name === 'disabled') this.disabled = false;
      },
      focus() { docState.activeElement = this; },
      setSelectionRange(start, end) { this.selectionStart = start; this.selectionEnd = end; },
      remove() {
        if (!this.parentNode) return;
        const idx = this.parentNode.children.indexOf(this);
        if (idx >= 0) this.parentNode.children.splice(idx, 1);
        this.parentNode = null;
      },
      replaceWith(other) {
        if (!this.parentNode) return;
        const idx = this.parentNode.children.indexOf(this);
        if (idx >= 0) {
          this.parentNode.children.splice(idx, 1, other);
          other.parentNode = this.parentNode;
          this.parentNode = null;
        }
      },
      contains(target) {
        if (!target) return false;
        let cur = target;
        while (cur) {
          if (cur === this) return true;
          cur = cur.parentNode;
        }
        return false;
      },
      matches(sel) {
        if (sel.startsWith('#')) return this.id === sel.slice(1);
        if (sel === 'input[type="checkbox"]') return this.tagName === 'INPUT' && this.type === 'checkbox';
        if (sel === 'input') return this.tagName === 'INPUT';
        const attrMatch = /^(\.[a-z0-9_-]+)?\[([^=\]]+)="([^"]+)"\]$/i.exec(sel);
        if (attrMatch) {
          const clsOk = !attrMatch[1] || this.classList.contains(attrMatch[1].slice(1));
          return clsOk && this.getAttribute(attrMatch[2]) === attrMatch[3];
        }
        if (sel.startsWith('.')) return this.classList.contains(sel.slice(1));
        return this.tagName.toLowerCase() === sel.toLowerCase();
      },
      querySelectorAll(selector) {
        const parts = selector.trim().split(/\s+/);
        const matchesChain = el => {
          if (!el.matches(parts[parts.length - 1])) return false;
          let cur = el.parentNode;
          for (let i = parts.length - 2; i >= 0; i--) {
            while (cur && !cur.matches(parts[i])) cur = cur.parentNode;
            if (!cur) return false;
            cur = cur.parentNode;
          }
          return true;
        };
        const out = [];
        const walk = parent => {
          for (const child of parent.children) {
            if (matchesChain(child)) out.push(child);
            walk(child);
          }
        };
        walk(this);
        return out;
      },
      querySelector(selector) {
        return this.querySelectorAll(selector)[0] || null;
      },
    };
    for (const [k, v] of Object.entries(attrs)) {
      if (k.startsWith('data-')) {
        node.dataset[k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase())] = v;
      }
    }
    Object.defineProperty(node, 'innerHTML', {
      get() { return this._rawHtml; },
      set(html) {
        this._htmlWriteCount = (this._htmlWriteCount || 0) + 1;
        this._rawHtml = String(html || '');
        this.children = [];
        this.childNodes = [];
        this._text = '';
        parseHtmlInto(this, this._rawHtml);
        rebuildIdIndex();
      },
    });
    return node;
  }

  const voidTags = new Set(['input', 'br', 'hr', 'img', 'meta', 'link', 'path', 'line', 'circle', 'polyline', 'rect']);

  function parseHtmlInto(root, html) {
    const stack = [root];
    const tokenRe = /<\/([a-z0-9_-]+)\s*>|<([a-z0-9_-]+)((?:\s+[^\s=/>]+(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+))?)*)\s*(\/?)>|([^<]+)/gi;
    let m;
    while ((m = tokenRe.exec(html))) {
      const parent = stack[stack.length - 1];
      if (m[1]) {
        const closeTag = m[1].toUpperCase();
        for (let i = stack.length - 1; i >= 1; i--) {
          if (stack[i].tagName === closeTag) {
            stack.length = i;
            break;
          }
        }
      } else if (m[2]) {
        const tag = m[2].toLowerCase();
        const attrs = parseAttributes(m[3] || '');
        const child = makeNode(tag, attrs);
        child.parentNode = parent;
        parent.children.push(child);
        parent.childNodes.push(child);
        if (!m[4] && !voidTags.has(tag)) stack.push(child);
      } else if (m[5]) {
        const textChunk = decodeHtml(m[5]);
        parent._text += textChunk;
        parent.childNodes.push(textChunk);
      }
    }
  }

  const dashboardEl = makeNode('div', { id: 'monitorDashboard' });
  const document = {
    get activeElement() { return docState.activeElement; },
    set activeElement(v) { docState.activeElement = v; },
    getElementById(id) {
      if (id === 'monitorDashboard') return dashboardEl;
      return docState.elementsById.get(id) || null;
    },
    querySelector(sel) {
      return dashboardEl.querySelector(sel);
    },
  };

  function rebuildIdIndex() {
    docState.elementsById.clear();
    const walk = node => {
      if (node.id) docState.elementsById.set(node.id, node);
      for (const child of node.children) walk(child);
    };
    walk(dashboardEl);
  }

  return { document, dashboardEl, rebuildIdIndex };
}

test('outputs selection patches DOM in place without rebuilding scroll list or losing scrollTop', () => {
  const { document, dashboardEl } = createDomHarness();
  const { window } = loadFrontend(['shared/utils', 'monitor/outputs', 'monitor/render'], {
    document,
    window: {
      location: { protocol: 'http:', host: '127.0.0.1:7860', hostname: '127.0.0.1', pathname: '/' },
      resourceBar: { render() {} },
    },
    requestAnimationFrame: () => 0,
    URL, URLSearchParams, AbortController, setTimeout, clearTimeout,
  });

  const files = [
    { name: 'a.safetensors', path: 'a.safetensors', category: 'model', size: 2 * 1024 ** 3, mtime: 100 },
    { name: 'b.safetensors', path: 'b.safetensors', category: 'model', size: 1024 ** 3, mtime: 90 },
    { name: 'task_meta.json', path: 'task_meta.json', category: 'config', size: 512 * 1024 ** 2, mtime: 80, deletable: false },
  ];

  const app = composeMixins(window.utilsMixin, window.monitorOutputsMixin, window.monitorRenderMixin, {
    locale: 'en-US',
    localeRevision: 1,
    monitorTab: 'outputs',
    selectedRunDir: null,
    monitorData: { state: 'RUNNING', run_dir: 'output/run_1', artifact_available: true },
    trainingActive: true,
    outputFiles: files,
    outputFilesSelected: {},
    _outputFilesRunDir: 'output/run_1',
    _outputFilesRequestSeq: 0,
    _outputCountVersion: 0,
    outputFilesVersion: 1,
    _outputFilesLoaded: true,
    outputFilesLoading: false,
    outputFilesError: '',
    outputSearch: '',
    outputFilter: 'all',
    outputModelSortKey: 'loss',
    outputModelSortDir: 'asc',
    outputStateSortKey: 'time',
    outputStateSortDir: 'desc',
    outputOtherSortKey: 'time',
    outputOtherSortDir: 'desc',
    escapeJsString: s => String(s || ''),
    previews: [],
    logTotal: 0,
    get currentOutputRunDir() { return 'output/run_1'; },
    currentArtifactData() { return this.runDetailData || this.monitorData; },
    t: translate,
    tMonitor: (k, fb) => translate('monitor.' + k) || fb || k,
    _syncMonitorTabIndicator() {},
    _disconnectDatasetDiagUI() {},
    closePreviewLightbox() {},
  });

  // Initial render builds the outputs panel.
  app.renderDashboard();
  const panel = dashboardEl.querySelector('.m-tab-panel[data-tab="outputs"]');
  const initialScroll = panel.querySelector('.m-outputs-scroll');
  assert.ok(initialScroll);
  assert.equal(panel._htmlWriteCount, 1);
  initialScroll.scrollTop = 240;

  // Selecting a file updates checkboxes and toolbar in place without rebuilding the panel or scroll container.
  app.toggleOutputFile('a.safetensors');
  assert.equal(panel._htmlWriteCount, 1, 'panel.innerHTML must not rebuild on selection toggle');
  assert.strictEqual(panel.querySelector('.m-outputs-scroll'), initialScroll, 'scroll container node must be preserved');
  assert.equal(initialScroll.scrollTop, 240, 'scrollTop must remain intact');

  const items = panel.querySelectorAll('.output-item');
  assert.equal(items.length, 3);
  const itemA = items.find(el => el.querySelector('input[type="checkbox"]').id === 'outputSelect-a.safetensors');
  const itemB = items.find(el => el.querySelector('input[type="checkbox"]').id === 'outputSelect-b.safetensors');
  assert.equal(itemA.classList.contains('selected'), true);
  assert.equal(itemA.querySelector('input[type="checkbox"]').checked, true);
  assert.equal(itemB.classList.contains('selected'), false);
  assert.equal(itemB.querySelector('input[type="checkbox"]').checked, false);

  const dockRunning = panel.querySelector('.m-output-dock');
  assert.ok(dockRunning);
  assert.equal(dockRunning.hidden, false);
  assert.match(dockRunning.innerHTML, /<strong>1<\/strong> \/ 3/);
  assert.match(dockRunning.innerHTML, /2\.0 GB/);
  assert.ok(panel.querySelector('#outputClearSelection'));
  assert.equal(panel.querySelector('#outputDeleteSelected'), null, 'delete button stays hidden while run is active');
  const downloadSelectedBtn = panel.querySelector('#outputDownloadSelected');
  assert.equal(downloadSelectedBtn.getAttribute('@click'), 'downloadSelectedOutputs()');

  // Group checkbox reflects indeterminate state when only 1 of 2 models is selected.
  const modelGroupCb = panel.querySelector('.m-output-group-cb[data-group="models"]');
  assert.ok(modelGroupCb);
  assert.equal(modelGroupCb.checked, false);
  assert.equal(modelGroupCb.indeterminate, true);

  // Finishing training reveals #outputDeleteSelected in place without rebuilding the scroll list.
  app.trainingActive = false;
  app.monitorData.state = 'FINISHED';
  app.renderDashboard();
  // Run active status change rebuilds row actions (delete/resume buttons), then selection updates stay in place.
  const scrollAfterFinish = panel.querySelector('.m-outputs-scroll');
  const writesAfterFinish = panel._htmlWriteCount;
  const deleteBtn = panel.querySelector('#outputDeleteSelected');
  assert.ok(deleteBtn);
  assert.equal(deleteBtn.disabled, false);

  // Selecting only non-deletable task_meta.json disables #outputDeleteSelected while keeping #outputDownloadSelected enabled.
  app.outputFilesSelected = { 'task_meta.json': true };
  app.renderDashboard();
  assert.equal(panel._htmlWriteCount, writesAfterFinish);
  assert.strictEqual(panel.querySelector('.m-outputs-scroll'), scrollAfterFinish);
  const itemsAfterFinish = panel.querySelectorAll('.output-item');
  const itemA2 = itemsAfterFinish.find(el => el.querySelector('input[type="checkbox"]').id === 'outputSelect-a.safetensors');
  const itemMeta = itemsAfterFinish.find(el => el.querySelector('input[type="checkbox"]').id === 'outputSelect-task_meta.json');
  assert.equal(itemA2.classList.contains('selected'), false);
  assert.equal(itemA2.querySelector('input[type="checkbox"]').checked, false);
  assert.equal(itemMeta.classList.contains('selected'), true);
  assert.equal(itemMeta.querySelector('input[type="checkbox"]').checked, true);
  assert.equal(panel.querySelector('#outputDeleteSelected').disabled, true);
  assert.equal(panel.querySelector('#outputDownloadSelected').disabled, false);

  // Filtering out the selected file shows the hidden-selected hint in the dock.
  app.setOutputFilter('models');
  assert.equal(panel._htmlWriteCount, writesAfterFinish + 1, 'filter change legitimately rebuilds filtered list');
  const hiddenHint = panel.querySelector('.m-output-selection-count small');
  assert.ok(hiddenHint, 'hidden selected hint must appear when selection is outside active filter');
  assert.match(hiddenHint.textContent, /1/);

  // Selecting a visible model while a hidden config file is selected patches dock count and preserves hidden hint.
  const scrollAfterFilter = panel.querySelector('.m-outputs-scroll');
  scrollAfterFilter.scrollTop = 120;
  app.toggleOutputFile('a.safetensors');
  assert.equal(panel._htmlWriteCount, writesAfterFinish + 1, 'toggling while filtered must still patch in place');
  assert.strictEqual(panel.querySelector('.m-outputs-scroll'), scrollAfterFilter);
  assert.equal(scrollAfterFilter.scrollTop, 120);
  assert.match(panel.querySelector('.m-output-selection-count').textContent, /2 \/ 3/);
  assert.match(panel.querySelector('.m-output-selection-count small').textContent, /1/);

  // Clearing selection while #outputClearSelection is focused hides the dock and falls back focus to search input without full rebuild.
  const clearBtn = panel.querySelector('#outputClearSelection');
  clearBtn.focus();
  assert.strictEqual(document.activeElement, clearBtn);
  app.deselectAllOutputFiles();
  assert.equal(panel._htmlWriteCount, writesAfterFinish + 1, 'deselectAllOutputFiles must patch in place');
  assert.strictEqual(panel.querySelector('.m-outputs-scroll'), scrollAfterFilter);
  assert.equal(panel.querySelector('.m-output-dock').hidden, true);
  assert.equal(panel.querySelector('#outputClearSelection'), null);
  assert.equal(panel.querySelector('#outputDeleteSelected'), null);
  assert.strictEqual(document.activeElement, panel.querySelector('.ui-search input'));
});

test('outputs checkpoint sorting places final at end of progression, separates samples collapsed by default, and supports live-finished resume', () => {
  const { window } = loadFrontend(['shared/utils', 'monitor/outputs', 'monitor/artifacts/render'], {
    window: { location: { protocol: 'http:', host: '127.0.0.1:7860', hostname: '127.0.0.1', pathname: '/' } },
    requestAnimationFrame: () => 0,
    URL, URLSearchParams, AbortController, setTimeout, clearTimeout,
  });
  const reused = [];
  const files = [
    { name: 'm-000002.safetensors', path: 'm-000002.safetensors', category: 'model', ckpt_type: 'epoch', ckpt_epoch: 2, ckpt_loss: 0.12, loss_source: 'loss/epoch_average', size: 100, mtime: 20 },
    { name: 'm-000004.safetensors', path: 'm-000004.safetensors', category: 'model', ckpt_type: 'epoch', ckpt_epoch: 4, ckpt_loss: 0.08, loss_source: 'loss/epoch_average', size: 100, mtime: 40 },
    { name: 'm.safetensors', path: 'm.safetensors', category: 'model', ckpt_type: 'final', ckpt_loss: 0.09, loss_source: 'loss/average', size: 100, mtime: 60 },
    { name: 'm-000004-state', path: 'm-000004-state', category: 'state', is_dir: true, resumable: true, ckpt_type: 'epoch', ckpt_epoch: 4, ckpt_step: 400, size: 500, mtime: 45 },
    { name: 'sample_01.png', path: 'sample/sample_01.png', category: 'sample', size: 50, mtime: 30 },
    { name: 'config.toml', path: 'config.toml', category: 'config', size: 10, mtime: 10 },
  ];
  const app = composeMixins(window.utilsMixin, window.monitorOutputsMixin, window.monitorArtifactsRenderMixin, {
    selectedRunDir: null,
    monitorData: { state: 'FINISHED', run_dir: 'output/run_live', artifact_dir: 'D:\\out\\run_live', artifact_available: true },
    trainingActive: false,
    outputFiles: files,
    outputFilesSelected: {},
    outputCollapsedGroups: { samples: true },
    outputSearch: '',
    outputFilter: 'all',
    outputModelSortKey: 'step',
    outputModelSortDir: 'desc',
    outputStateSortKey: 'step',
    outputStateSortDir: 'desc',
    outputSampleSortKey: 'time',
    outputSampleSortDir: 'desc',
    outputOtherSortKey: 'time',
    outputOtherSortDir: 'desc',
    get currentOutputRunDir() { return 'output/run_live'; },
    currentArtifactData() { return this.monitorData; },
    renderDashboard() {},
    reuseConfig(...args) { reused.push(args); },
    t: translate,
  });

  // Descending step sort puts final first, then epoch 4, then epoch 2.
  assert.deepEqual(Array.from(app._sortedOutputs().models.map(f => f.name)), ['m.safetensors', 'm-000004.safetensors', 'm-000002.safetensors']);
  app.setOutputSort('models', 'step');
  assert.deepEqual(Array.from(app._sortedOutputs().models.map(f => f.name)), ['m-000002.safetensors', 'm-000004.safetensors', 'm.safetensors']);

  // Samples are separated from others and collapsed by default until filtered/expanded.
  assert.deepEqual(Array.from(app._sortedOutputs().samples.map(f => f.name)), ['sample_01.png']);
  assert.deepEqual(Array.from(app._sortedOutputs().others.map(f => f.name)), ['config.toml']);
  assert.equal(app._outputGroupCollapsed('samples'), true);
  app.setOutputFilter('samples');
  assert.equal(app._outputGroupCollapsed('samples'), false);
  app.setOutputFilter('all');

  // Preset selects only non-best, non-final models.
  app.selectOutputPreset('nonBestModels');
  assert.deepEqual(Array.from(app.selectedOutputFiles), ['m-000002.safetensors']);

  // Finished live run can resume directly from a resumable state without switching to history mode.
  app.resumeFromOutputState('m-000004-state', 400);
  assert.deepEqual(reused, [['output/run_live', null, 'D:\\out\\run_live\\m-000004-state', 400]]);
});

test('state checkpoint sorting uses saved steps and keeps epoch-only saves together at the end', () => {
  const { window } = loadFrontend('monitor/outputs');
  const app = composeMixins(window.monitorOutputsMixin, {
    outputStateSortKey: 'step',
    outputFiles: [
      { name: 'epoch2', ckpt_epoch: 2, ckpt_step: 240 }, { name: 'legacy3', ckpt_epoch: 3 },
      { name: 'step100', ckpt_step: 100 }, { name: 'legacy1', ckpt_epoch: 1 },
      { name: 'unknown' }, { name: 'step0', ckpt_step: 0 },
    ].map(file => ({ category: 'state', ...file })),
  });
  const order = () => Array.from(app._sortedOutputs().states, row => row.name);
  app.outputStateSortDir = 'asc';
  assert.deepEqual(order(), ['step0', 'step100', 'epoch2', 'legacy1', 'legacy3', 'unknown']);
  app.outputStateSortDir = 'desc';
  assert.deepEqual(order(), ['epoch2', 'step100', 'step0', 'legacy3', 'legacy1', 'unknown']);
});

test('loadOutputFiles aborts silently on run reset and moves to loadFailed on timeout', async () => {
  const requests = [];
  const timers = new Map();
  let nextTimerId = 1;
  const { window } = loadFrontend(['shared/utils', 'monitor/logs', 'monitor/core'], {
    window: {},
    document: { getElementById: () => null },
    AbortController, URLSearchParams,
    setTimeout(fn, ms) { const id = nextTimerId++; timers.set(id, { fn, ms }); return id; },
    clearTimeout(id) { timers.delete(id); },
    fetch(url, options = {}) {
      const req = deferred();
      const signal = options.signal;
      if (signal) {
        const onAbort = () => { const err = new Error('aborted'); err.name = 'AbortError'; req.reject(err); };
        if (signal.aborted) onAbort();
        else signal.addEventListener('abort', onAbort, { once: true });
      }
      requests.push({ url, signal, ...req });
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

test('_isOutputRunActive normalizes Windows backslashes and trailing slashes', () => {
  const { window } = loadFrontend(['monitor/outputs']);
  const app = composeMixins(window.monitorOutputsMixin, {
    selectedRunDir: 'output/run_1/',
    runDetailData: { state: 'FINISHED' },
    trainingActive: true,
    monitorData: { run_dir: 'output\\run_1' },
  });
  assert.equal(app._isOutputRunActive(), true);
});

test('monitor _outputRowHtml safely escapes data-path and numeric ckpt_step', () => {
  const { window } = loadFrontend(['shared/utils', 'monitor/artifacts/render'], {
    window: { Alpine: { data() {} } },
    document: { addEventListener() {} },
  });
  const renderer = composeMixins(window.utilsMixin, window.monitorArtifactsRenderMixin, {
    outputFilesSelected: {},
    outputCanReveal: true,
    selectedRunDir: '/run',
    _fileIconSvg: () => '',
    _formatFileTime: () => '',
    t: k => k,
  });
  const rowHtml = renderer._outputRowHtml(
    { path: "a'b.safetensors", name: "a'b", size: 10, mtime: 1, category: 'state', resumable: true, ckpt_step: "1);alert(1)//" },
    false, k => k, '',
  );
  assert.match(rowHtml, /data-path="a&#39;b\.safetensors"/);
  assert.match(rowHtml, /\$el\.closest\('\.output-item'\)\.dataset\.path,null\)/);
  assert.doesNotMatch(rowHtml, /alert\(1\)/);
});

function outputProtectionFixture() {
  const confirms = [];
  const fetchCalls = [];
  const toasts = [];
  const downloads = [];
  const errors = [];
  const files = [
    { name: 'a.safetensors', path: 'a.safetensors', category: 'model', size: 2 * 1024 ** 3 },
    { name: 'b.safetensors', path: 'b.safetensors', category: 'model', size: 1024 ** 3 },
    { name: 'task_meta.json', path: 'task_meta.json', category: 'config', size: 512 * 1024 ** 2, deletable: false },
  ];
  let remaining = files;
  const { window } = loadFrontend(['shared/utils', 'monitor/outputs', 'monitor/artifacts/render'], {
    window: { location: { protocol: 'https:', host: 'host', hostname: 'host', pathname: '/p/' } },
    URL, URLSearchParams, AbortController, setTimeout, clearTimeout,
    document: { baseURI: 'https://host/p/' },
    fetch: async (url, opts) => {
      fetchCalls.push({ url, method: opts?.method || 'GET', body: opts?.body });
      if (url.includes('/outputs/delete')) {
        const deleted = JSON.parse(opts.body).files.filter(path => !errors.some(e => e.file === path));
        remaining = remaining.filter(f => !deleted.includes(f.path));
        return { ok: true, json: async () => ({ status: 'success', deleted, errors }) };
      }
      return response(remaining);
    },
  });
  window.triggerSafeDownload = url => downloads.push(url);
  const app = composeMixins(window.utilsMixin, window.monitorOutputsMixin, window.monitorArtifactsRenderMixin, {
    selectedRunDir: null,
    monitorData: { state: 'RUNNING', run_dir: 'output/run_1', artifact_available: true },
    trainingActive: true,
    outputFiles: files, outputFilesSelected: {},
    _outputFilesRunDir: 'output/run_1', _outputFilesRequestSeq: 0,
    _outputCountVersion: 0, outputFilesVersion: 0,
    _outputFilesLoaded: true,
    outputFilesLoading: false,
    outputFilesError: '',
    outputSearch: '',
    outputFilter: 'all',
    escapeJsString: s => String(s || ''),
    get currentOutputRunDir() { return 'output/run_1'; },
    currentArtifactData() { return this.runDetailData || this.monitorData; },
    renderDashboard() {},
    t: translate,
    toast: (msg, type, opts) => toasts.push({ msg, type, opts }),
    openConfirm(opts) { confirms.push(opts); },
  });
  return { app, confirms, fetchCalls, downloads, toasts, errors };
}

function parseOutputsDom(html) {
  const { dashboardEl } = createDomHarness();
  dashboardEl.innerHTML = html;
  return dashboardEl;
}

test('running outputs are protected and confirmed deletion refreshes the file list', async () => {
  const { app, confirms, fetchCalls, toasts, errors } = outputProtectionFixture();
  app.outputFilesSelected = { 'a.safetensors': true };
  app.deleteSelectedOutputs();
  assert.equal(confirms.length, 0);

  // While RUNNING: selected bytes shown, delete button hidden.
  const runningDom = parseOutputsDom(app._renderOutputsTab(k => app.t('monitor.' + k)));
  assert.match(runningDom.textContent, /2\.0 GB/);
  assert.equal(runningDom.querySelector('#outputDeleteSelected'), null);

  // When FINISHED: delete button appears and invokes openConfirm; cancelling leaves outputs untouched, confirming POSTs delete.
  app.trainingActive = false;
  app.monitorData.state = 'FINISHED';
  const finishedDom = parseOutputsDom(app._renderOutputsTab(k => app.t('monitor.' + k)));
  assert.ok(finishedDom.querySelector('#outputDeleteSelected'));

  // Cancelled path: openConfirm called, onConfirm NOT invoked -> no delete fetch, selection intact.
  app.deleteSelectedOutputs();
  assert.equal(confirms.length, 1);
  assert.equal(confirms[0].tone, 'danger');
  assert.match(confirms[0].message, /2\.0 GB/);
  assert.equal(confirms[0].details, undefined);
  assert.deepEqual(JSON.parse(JSON.stringify(confirms[0].fields)), [{ label: 'Files to delete', items: ['a.safetensors'] }]);
  assert.equal(fetchCalls.length, 0);
  assert.equal(app.outputFilesSelected['a.safetensors'], true);

  // Confirmed path: invoking onConfirm sends POST delete and clears selection.
  await confirms[0].onConfirm();

  const delCall = fetchCalls.find(c => c.url === '/p/api/monitor/outputs/delete');
  assert.ok(delCall);
  assert.deepEqual(JSON.parse(delCall.body), { run_dir: 'output/run_1', files: ['a.safetensors'] });
  assert.equal(app.outputFilesSelected['a.safetensors'], undefined);
  assert.equal(toasts.at(-1).type, 'success');
  assert.equal(app.outputFilesLoading, false);
  assert.deepEqual(app.outputFiles.map(f => f.path), ['b.safetensors', 'task_meta.json']);

  // Verify all selected files (>20) are passed without truncation via fields[].items.
  const manyFiles = Array.from({ length: 25 }, (_, i) => ({
    name: `ckpt_${i}.safetensors`, path: `ckpt_${i}.safetensors`, category: 'model', size: 1024 * 1024,
  }));
  app.outputFiles = manyFiles;
  app.outputFilesSelected = Object.fromEntries(manyFiles.map(f => [f.path, true]));
  app.deleteSelectedOutputs();
  assert.equal(confirms.length, 2);
  assert.equal(confirms[1].details, undefined);
  assert.equal(confirms[1].fields[0].label, 'Files to delete');
  assert.equal(confirms[1].fields[0].items.length, 25);
  assert.deepEqual(Array.from(confirms[1].fields[0].items), manyFiles.map(f => f.path));

  errors.push({ file: 'b.safetensors', error: 'Permission denied' });
  await app._performDeleteOutputs('output/run_1', ['b.safetensors']);
  assert.equal(toasts.at(-1).type, 'warning');
  assert.equal(toasts.at(-1).opts.details, 'b.safetensors: Permission denied');
});

test('select-all includes task_meta.json in downloads but excludes it from deletion', async () => {
  const { app, confirms, fetchCalls, downloads } = outputProtectionFixture();
  app.trainingActive = false;
  app.selectedRunDir = 'output/run_1';
  app.runDetailData = { state: 'FINISHED', run_dir: app.selectedRunDir, artifact_available: true };
  app.monitorData = { state: 'IDLE', run_dir: '' };

  app.selectAllOutputFiles();
  assert.deepEqual(Array.from(app.selectedOutputFiles), ['a.safetensors', 'b.safetensors', 'task_meta.json']);
  assert.equal(app.selectedOutputBytes, (3 * 1024 + 512) * 1024 * 1024);

  // Download selected still includes all selected items including task_meta.json.
  await app.downloadSelectedOutputs();
  assert.equal(downloads.length, 1);
  assert.match(downloads[0], /path=task_meta\.json/);
  assert.match(downloads[0], /path=a\.safetensors/);
  assert.match(downloads[0], /path=b\.safetensors/);

  // Deletable getters exclude task_meta.json.
  assert.deepEqual(Array.from(app.deletableSelectedOutputFiles), ['a.safetensors', 'b.safetensors']);
  assert.equal(app.deletableSelectedOutputBytes, 3 * 1024 * 1024 * 1024);

  const mixedDom = parseOutputsDom(app._renderOutputsTab(k => app.t('monitor.' + k)));
  const mixedDeleteBtn = mixedDom.querySelector('#outputDeleteSelected');
  assert.ok(mixedDeleteBtn);
  assert.equal(mixedDeleteBtn.disabled, false);

  // Confirm dialog and POST payload only include deletable files and their total size.
  app.deleteSelectedOutputs();
  assert.equal(confirms.length, 1);
  assert.match(confirms[0].message, /2/);
  assert.match(confirms[0].message, /3\.0 GB/);
  assert.deepEqual(
    JSON.parse(JSON.stringify(confirms[0].fields)),
    [{ label: 'Files to delete', items: ['a.safetensors', 'b.safetensors'] }],
  );
  await confirms[0].onConfirm();

  const delCall = fetchCalls.find(c => c.url === '/p/api/monitor/outputs/delete');
  assert.ok(delCall);
  assert.deepEqual(JSON.parse(delCall.body), {
    run_dir: 'output/run_1',
    files: ['a.safetensors', 'b.safetensors'],
  });

  // When ONLY task_meta.json is selected (including fallback without explicit deletable flag):
  // #outputDeleteSelected is disabled, #outputDownload stays enabled, and no delete request is sent.
  app.outputFiles = [
    { name: 'task_meta.json', path: 'task_meta.json', category: 'config', size: 1024 },
  ];
  app.outputFilesSelected = { 'task_meta.json': true };
  assert.equal(app._isOutputItemDeletable({ rel_path: 'task_meta.json' }), false);
  assert.deepEqual(Array.from(app.selectedOutputFiles), ['task_meta.json']);
  assert.deepEqual(Array.from(app.deletableSelectedOutputFiles), []);
  assert.equal(app.deletableSelectedOutputBytes, 0);

  const metaOnlyDom = parseOutputsDom(app._renderOutputsTab(k => app.t('monitor.' + k)));
  const metaOnlyDeleteBtn = metaOnlyDom.querySelector('#outputDeleteSelected');
  const metaOnlyDownloadBtn = metaOnlyDom.querySelector('#outputDownload');
  assert.ok(metaOnlyDeleteBtn);
  assert.equal(metaOnlyDeleteBtn.disabled, true);
  assert.ok(metaOnlyDownloadBtn);
  assert.equal(metaOnlyDownloadBtn.disabled, false);

  const fetchCountBefore = fetchCalls.length;
  app.deleteSelectedOutputs();
  assert.equal(confirms.length, 1);
  assert.equal(fetchCalls.length, fetchCountBefore);
});
