const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { ROOT, readRepo, loadFrontend, composeMixins } = require('./helpers.cjs');

test('entry assets work under a proxy subpath and load networking before application scripts', () => {
  const html = readRepo('frontend/index.html');
  const assets = [...html.matchAll(/<(?:script|link)\b[^>]*(?:src|href)=["']([^"']+)["']/g)].map(match => match[1]);
  assert.ok(assets.length > 0);
  assert.ok(assets.every(url => !url.startsWith('/')), 'Entry assets must resolve relative to the proxy path');
  const scripts = [...html.matchAll(/<script\b[^>]*src=["']([^"']+)["']/g)].map(match => match[1]);
  assert.equal(scripts[0], 'anima-ui/js/shared/net.js');
});

test('all application scripts parse without starting a separate Node process for each file', () => {
  const directory = path.join(ROOT, 'frontend/js');
  const scripts = fs.readdirSync(directory, { recursive: true }).filter(file =>
    file.endsWith('.js') && !file.split(/[\\/]/).includes('vendor'));
  assert.ok(scripts.length > 0);
  for (const file of scripts) new vm.Script(fs.readFileSync(path.join(directory, file), 'utf8'), { filename: file });
});

test('animaBasePath, animaUrl, animaWsUrl and isRemoteOrigin handle root and subpath proxies', () => {
  const root = loadFrontend('shared/net', {
    window: { location: { protocol: 'http:', host: '127.0.0.1:12333', hostname: '127.0.0.1', pathname: '/' } },
    document: { baseURI: 'http://127.0.0.1:12333/' },
    URL,
  }).window;
  assert.equal(root.animaBasePath(), '');
  assert.equal(root.animaUrl('/api/health'), '/api/health');
  assert.equal(root.animaUrl('/anima-ui/i18n/zh-CN.json'), '/anima-ui/i18n/zh-CN.json');
  assert.equal(root.animaWsUrl('/ws/realtime'), 'ws://127.0.0.1:12333/ws/realtime');
  assert.equal(root.isRemoteOrigin(), false);

  const subpath = loadFrontend('shared/net', {
    window: { location: { protocol: 'https:', host: 'colab.example.com', hostname: 'colab.example.com', pathname: '/proxy/12333/' } },
    document: { baseURI: 'https://colab.example.com/proxy/12333/' },
    URL,
  }).window;
  assert.equal(subpath.animaBasePath(), '/proxy/12333');
  assert.equal(subpath.animaUrl('/api/health'), '/proxy/12333/api/health');
  assert.equal(subpath.animaUrl('/proxy/12333/api/health'), '/proxy/12333/api/health');
  assert.equal(subpath.animaUrl('/tensorboard/'), '/proxy/12333/tensorboard/');
  assert.equal(subpath.animaUrl('https://cdn.example.com/a.png'), 'https://cdn.example.com/a.png');
  assert.equal(subpath.animaUrl('blob:https://colab.example.com/123'), 'blob:https://colab.example.com/123');
  assert.equal(subpath.animaUrl('data:image/png;base64,AAA'), 'data:image/png;base64,AAA');
  assert.equal(subpath.animaWsUrl('/ws/realtime?token=abc'), 'wss://colab.example.com/proxy/12333/ws/realtime?token=abc');
  assert.equal(subpath.isRemoteOrigin(), true);

  const htmlPath = loadFrontend('shared/net', {
    window: { location: { protocol: 'https:', host: 'proxy.example.com', hostname: 'proxy.example.com', pathname: '/user/a/proxy/12333/index.html' } },
    document: { baseURI: 'https://proxy.example.com/user/a/proxy/12333/index.html' },
    URL,
  }).window;
  assert.equal(htmlPath.animaBasePath(), '/user/a/proxy/12333');
});

test('triggerSafeDownload resolves subpath URL and surfaces JSON errors via onError', () => {
  let frame;
  const errors = [];
  const { window } = loadFrontend('shared/net', {
    window: { location: { protocol: 'https:', host: 'host', hostname: 'host', pathname: '/proxy/12333/' } },
    document: {
      baseURI: 'https://host/proxy/12333/',
      getElementById: () => null,
      createElement(tag) {
        assert.equal(tag, 'iframe');
        frame = {
          contentDocument: { URL: 'https://host/proxy/12333/api/tageditor/download-zip', body: { textContent: '{"status":"fail","message":"Missing dir"}' } },
        };
        return frame;
      },
      body: { appendChild() {} },
    },
    URL,
  });
  window.triggerSafeDownload('/api/tageditor/download-zip?dir=foo', {
    frameId: 'test-dl',
    onError: result => errors.push(result),
  });
  assert.equal(frame.src, '/proxy/12333/api/tageditor/download-zip?dir=foo');
  assert.equal(frame.hidden, true);
  frame.onload();
  assert.deepEqual(JSON.parse(JSON.stringify(errors)), [{ status: 'fail', message: 'Missing dir' }]);
});

test('realtime uses remote-friendly thresholds and WS auth token flow (including 1008 refresh and 401 stop)', async () => {
  const wsUrls = [];
  const sockets = [];
  class Socket {
    static OPEN = 1;
    static CONNECTING = 0;
    constructor(url) { wsUrls.push(url); sockets.push(this); this.readyState = 0; }
    close() { this.readyState = 3; }
  }
  const fetchCalls = [];
  let tokenResponse = { status: 200, ok: true, json: async () => ({ token: 'tok-1', auth_enabled: true, expires_in: 300 }) };
  const timers = [];
  const toasts = [];
  const { window } = loadFrontend('shared/realtime', {
    window: { location: { protocol: 'https:', host: 'abc.trycloudflare.com', hostname: 'abc.trycloudflare.com', pathname: '/' } },
    document: { baseURI: 'https://abc.trycloudflare.com/', hidden: false },
    URL, WebSocket: Socket, AbortController,
    setTimeout(cb, delay) { const t = { cb, delay }; timers.push(t); return t; },
    clearTimeout(t) { if (t) t.cancelled = true; },
    setInterval() { return 1; }, clearInterval() {},
    fetch: async (url, opts) => {
      fetchCalls.push({ url, method: opts?.method || 'GET' });
      return tokenResponse;
    },
  });
  const app = composeMixins(window.realtimeMixin, {
    t: key => key,
    toast: (msg, type, opts) => toasts.push({ msg, type, opts }),
    setPreviewMediaPaused() {},
    _wakeTrainingStatePoll() {},
    _ensureRealtimeHealthProbe() {},
  });

  const timing = app._realtimeTiming();
  assert.equal(timing.pingIntervalMs, 5000);
  assert.equal(timing.degradedAgeMs, 10000);
  assert.equal(timing.healthTimeoutMs, 5000);
  assert.equal(timing.connectTimeoutMs, 15000);
  assert.equal(timing.snapshotTimeoutMs, 15000);

  await app._connectRealtimeWithAuth();
  assert.equal(fetchCalls[0].url, '/api/auth/ws-token');
  assert.equal(fetchCalls[0].method, 'POST');
  assert.equal(wsUrls[0], 'wss://abc.trycloudflare.com/ws/realtime?token=tok-1');

  // Close code 1008 invalidates token and fetches a fresh one on reconnect.
  tokenResponse = { status: 200, ok: true, json: async () => ({ token: 'tok-2', auth_enabled: true, expires_in: 300 }) };
  sockets[0].onclose({ code: 1008 });
  assert.equal(app._realtimeWsToken, '');
  const reconnectTimer = timers.findLast(t => !t.cancelled && t.delay === 500);
  assert.ok(reconnectTimer);
  reconnectTimer.cb();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(wsUrls[1], 'wss://abc.trycloudflare.com/ws/realtime?token=tok-2');

  // Pre-ready close code 1006 (e.g. Uvicorn HTTP 403 after server restart)
  // with a cached token must also invalidate the token and re-fetch /api/auth/ws-token
  // while preserving normal reconnect backoff.
  tokenResponse = { status: 200, ok: true, json: async () => ({ token: 'tok-3', auth_enabled: true, expires_in: 300 }) };
  const callsBefore1006 = fetchCalls.length;
  sockets[1].onclose({ code: 1006 });
  assert.equal(app._realtimeWsToken, '');
  assert.equal(app._realtimeWsAuthEnabled, null);
  const retry1006 = timers.findLast(t => !t.cancelled && t.delay === 1000);
  assert.ok(retry1006);
  retry1006.cb();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(fetchCalls.length, callsBefore1006 + 1);
  assert.equal(wsUrls[2], 'wss://abc.trycloudflare.com/ws/realtime?token=tok-3');

  // HTTP 401 stops silent reconnect loop and shows a deduplicated toast.
  tokenResponse = { status: 401, ok: false, json: async () => ({}) };
  sockets[2].onclose({ code: 1008 });
  const retry401 = timers.findLast(t => !t.cancelled && t.delay === 500);
  retry401.cb();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app._realtimeAuthBlocked, true);
  assert.equal(wsUrls.length, 3);
  assert.equal(toasts.length, 1);
  assert.equal(toasts[0].opts.key, 'backend-auth-required');
});

test('currentOutputRunDir accepts canonical relative and external absolute paths while rejecting root sentinels', () => {
  const { window } = loadFrontend('monitor/core', { window: {} });
  const app = composeMixins(window.monitorCoreMixin, {});
  for (const valid of [
    'output/violet_run_1',
    './output/violet_run_1/',
    '/content/drive/MyDrive/Anima_LoRA/output/violet_20261128',
    '/workspace/output/run_42',
    'D:\\Anima\\output\\run_win',
  ]) {
    app.monitorData = { run_dir: valid };
    assert.ok(app.currentOutputRunDir.length > 0, `expected valid run_dir: ${valid}`);
  }
  assert.equal(
    (app.monitorData = { run_dir: '/content/drive/MyDrive/Anima_LoRA/output/violet_20261128' }, app.currentOutputRunDir),
    '/content/drive/MyDrive/Anima_LoRA/output/violet_20261128',
  );
  for (const sentinel of ['', '.', './', '/', 'output', './output', 'output/', 'C:/']) {
    app.monitorData = { run_dir: sentinel };
    assert.equal(app.currentOutputRunDir, '', `expected sentinel rejected: ${sentinel}`);
  }
});

test('index assets and workspace templates exist on disk', () => {
  const html = readRepo('frontend/index.html');
  const refs = [
    ...html.matchAll(/<(?:link|script)\b[^>]*\b(?:href|src)=["'](anima-ui\/[^"'?#]+)["']/g),
  ].map(match => match[1]);
  assert.ok(refs.length > 0);
  for (const ref of refs) {
    const diskPath = path.join(ROOT, 'frontend', ref.slice('anima-ui/'.length));
    assert.ok(fs.existsSync(diskPath), `Missing referenced asset: ${ref}`);
  }
  const templatesDir = path.join(ROOT, 'frontend/templates');
  const templates = fs.readdirSync(templatesDir).filter(name => name.endsWith('.html'));
  assert.ok(templates.length >= 4);
  const jsFiles = fs.readdirSync(path.join(ROOT, 'frontend/js'), { recursive: true })
    .filter(file => file.endsWith('.js') && !file.split(/[\\/]/).includes('vendor'));
  const jsSources = jsFiles.map(file => fs.readFileSync(path.join(ROOT, 'frontend/js', file), 'utf8')).join('\n');
  for (const name of templates) {
    assert.ok(jsSources.includes(`/anima-ui/templates/${name}`), `Template not referenced in frontend/js: ${name}`);
  }
  const referencedTemplates = new Set(
    [...jsSources.matchAll(/\/anima-ui\/templates\/([A-Za-z0-9_.-]+\.html)/g)].map(match => match[1]),
  );
  assert.ok(referencedTemplates.size >= 4);
  for (const name of referencedTemplates) {
    assert.ok(fs.existsSync(path.join(templatesDir, name)), `JS references missing template: ${name}`);
  }
});

test('triggerSafeDownload keeps concurrent iframes alive instead of removing the previous one', () => {
  const appended = [];
  let removedCount = 0;
  const { window } = loadFrontend(['shared/net'], {
    window: { location: { protocol: 'http:', host: '127.0.0.1:12333', hostname: '127.0.0.1', pathname: '/' } },
    document: {
      baseURI: 'http://127.0.0.1:12333/',
      createElement: () => ({
        contentDocument: { URL: 'about:blank' },
        remove() { removedCount++; },
      }),
      body: { appendChild: el => appended.push(el) },
    },
    URL,
    setTimeout: () => 1,
    clearTimeout() {},
  });
  const f1 = window.triggerSafeDownload('/api/a', { frameId: 'dl' });
  const f2 = window.triggerSafeDownload('/api/b', { frameId: 'dl' });
  assert.equal(appended.length, 2);
  assert.notEqual(f1.id, f2.id);
  assert.equal(removedCount, 0);
  // about:blank initial load must NOT remove the iframe before the real response arrives
  f1.onload();
  assert.equal(removedCount, 0);
  f1.contentDocument.URL = 'http://127.0.0.1:12333/api/a';
  f1.onload();
  assert.equal(removedCount, 1);
});
