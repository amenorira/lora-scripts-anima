const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins, readRepo } = require('./helpers.cjs');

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

  const toolsRunning = panel.querySelector('.m-output-selection-tools');
  assert.match(toolsRunning.innerHTML, /<strong>1<\/strong> \/ 3/);
  assert.match(toolsRunning.innerHTML, /2\.0 GB/);
  assert.ok(panel.querySelector('#outputClearSelection'));
  assert.equal(panel.querySelector('#outputDeleteSelected'), null, 'delete button stays hidden while run is active');
  const downloadBtn = panel.querySelector('#outputDownload');
  assert.equal(downloadBtn.getAttribute('@click'), 'downloadSelectedOutputs()');

  // Finishing training reveals #outputDeleteSelected in place without rebuilding the scroll list.
  app.trainingActive = false;
  app.monitorData.state = 'FINISHED';
  app.renderDashboard();
  assert.equal(panel._htmlWriteCount, 1);
  assert.strictEqual(panel.querySelector('.m-outputs-scroll'), initialScroll);
  const deleteBtn = panel.querySelector('#outputDeleteSelected');
  assert.ok(deleteBtn);
  assert.equal(deleteBtn.disabled, false);

  // Selecting only non-deletable task_meta.json disables #outputDeleteSelected while keeping #outputDownload enabled.
  app.outputFilesSelected = { 'task_meta.json': true };
  app.renderDashboard();
  assert.equal(panel._htmlWriteCount, 1);
  assert.strictEqual(panel.querySelector('.m-outputs-scroll'), initialScroll);
  assert.equal(itemA.classList.contains('selected'), false);
  assert.equal(itemA.querySelector('input[type="checkbox"]').checked, false);
  const itemMeta = items.find(el => el.querySelector('input[type="checkbox"]').id === 'outputSelect-task_meta.json');
  assert.equal(itemMeta.classList.contains('selected'), true);
  assert.equal(itemMeta.querySelector('input[type="checkbox"]').checked, true);
  assert.equal(panel.querySelector('#outputDeleteSelected').disabled, true);
  assert.equal(panel.querySelector('#outputDownload').disabled, false);

  // Filtering out the selected file shows the hidden-selected hint in the toolbar.
  app.setOutputFilter('models');
  assert.equal(panel._htmlWriteCount, 2, 'filter change legitimately rebuilds filtered list');
  const hiddenHint = panel.querySelector('.m-output-selection-count small');
  assert.ok(hiddenHint, 'hidden selected hint must appear when selection is outside active filter');
  assert.match(hiddenHint.textContent, /1/);

  // Selecting a visible model while a hidden config file is selected patches toolbar count and preserves hidden hint.
  const scrollAfterFilter = panel.querySelector('.m-outputs-scroll');
  scrollAfterFilter.scrollTop = 120;
  app.toggleOutputFile('a.safetensors');
  assert.equal(panel._htmlWriteCount, 2, 'toggling while filtered must still patch in place');
  assert.strictEqual(panel.querySelector('.m-outputs-scroll'), scrollAfterFilter);
  assert.equal(scrollAfterFilter.scrollTop, 120);
  assert.match(panel.querySelector('.m-output-selection-count').textContent, /2 \/ 3/);
  assert.match(panel.querySelector('.m-output-selection-count small').textContent, /1/);

  // Clearing selection while #outputClearSelection is focused falls back focus to search input without full rebuild.
  const clearBtn = panel.querySelector('#outputClearSelection');
  clearBtn.focus();
  assert.strictEqual(document.activeElement, clearBtn);
  app.deselectAllOutputFiles();
  assert.equal(panel._htmlWriteCount, 2, 'deselectAllOutputFiles must patch in place');
  assert.strictEqual(panel.querySelector('.m-outputs-scroll'), scrollAfterFilter);
  assert.equal(panel.querySelector('#outputClearSelection'), null);
  assert.equal(panel.querySelector('#outputDeleteSelected'), null);
  assert.equal(panel.querySelector('#outputDownload').getAttribute('@click'), 'downloadAllOutputs()');
  assert.strictEqual(document.activeElement, panel.querySelector('.ui-search input'));
});
