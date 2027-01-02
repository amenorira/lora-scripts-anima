const test = require('node:test');
const assert = require('node:assert/strict');
const {loadFrontend, composeMixins, deferred, response} = require('./helpers.cjs');

function harness() {
  const requests = [], renders = [];
  const {window} = loadFrontend(['shared/utils', 'shared/realtime', 'monitor/logs', 'monitor/core'], {
    window: {}, document: {getElementById: () => null},
    AbortController, URLSearchParams, setTimeout, clearTimeout,
    fetch: url => { const pending = deferred(); requests.push({url, ...pending}); return pending.promise; },
  });
  const app = composeMixins(window.utilsMixin, window.realtimeMixin, window.monitorCoreMixin, {
    currentRoute: 'monitor-dashboard', liveTaskId: 'A', taskId: 'A',
    monitorData: {state: 'RUNNING', active_task: {id: 'A'}},
    renderDashboard: () => renders.push(app.currentRoute), scheduleRender() {},
    realtimeSubscribe() {}, realtimeUnsubscribe() {}, refreshMonitorRealtimeDetail() {}, closePreviewLightbox() {}, t: key => key,
  });
  return {app, requests, renders, core: window.monitorCoreMixin};
}

test('a new task can refresh immediately and an old response cannot clear its loading state', async () => {
  const {app, requests} = harness();
  const old = app.refreshPreviews();
  app.beginLiveMonitorTask('B', 'CREATED');
  const current = app.refreshPreviews();
  assert.equal(requests.length, 2);
  assert.match(requests[1].url, /task_id=B/);
  requests[0].resolve(response([{name: 'old-task.png'}]));
  await old;
  assert.equal(app.previewsLoading, true);
  requests[1].resolve(response([{name: 'new-task.png'}]));
  await current;
  assert.equal(app.previewsLoading, false);
  assert.equal(app.previews[0].name, 'new-task.png');
});

function detailHarness(source) {
  const fixture = harness();
  const {app} = fixture;
  Object.assign(app, {
    liveTaskId: null, taskId: null,
    monitorData: {state: 'FINISHED', detail: true, run_dir: 'output/A', active_task: {id: 'A'}},
    startProgress() {}, finishProgress() {}, toast() {},
    refreshMonitorRealtimeDetail: fixture.core.refreshMonitorRealtimeDetail,
    _saveRealtimeInstanceId() {},
    _observeMonitorClock() {}, _ingestMonitorPerfSamples() {},
    _applyMonitorLogSnapshot() {},
  });
  if (source === 'history') app.selectedRunDir = 'output/A';
  if (source === 'live') {
    app.liveTaskId = app.taskId = 'A';
    app.monitorData.state = 'RUNNING';
  }
  return fixture;
}

test('a failed refresh releases loading after a detail snapshot and can be retried', async () => {
  const {app, requests} = detailHarness('completed');
  const refresh = app.refreshPreviews();
  const detail = app.refreshMonitorRealtimeDetail();
  requests[1].resolve(response({run_dir: 'output/A', previews: [{name: 'cached.png'}]}));
  await detail;
  assert.equal(app.previewsLoading, true);
  requests[0].reject(new Error('connection lost'));
  await refresh;
  assert.equal(app.previewsLoading, false);
  assert.equal(app.previews[0].name, 'cached.png');
  const retry = app.refreshPreviews();
  assert.equal(requests.length, 3);
  requests[2].resolve(response([{name: 'latest.png'}]));
  await retry;
  assert.equal(app.previewsLoading, false);
  assert.equal(app.previews[0].name, 'latest.png');
});

test('artifact notices refresh only changed samples and coalesce changes during a read', async () => {
  const {app, requests} = harness();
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

const tick = () => new Promise(resolve => setImmediate(resolve));

function mediaFixture() {
  const requests = [], created = [], revoked = [];
  const {window} = loadFrontend(['monitor/previews'], {
    window: {}, document: {getElementById: () => null}, AbortController,
    URL: {
      createObjectURL() {const source = 'blob:thumb-' + (created.length + 1); created.push(source); return source;},
      revokeObjectURL(source) {revoked.push(source);},
    },
    fetch(url, options) {const request = {...deferred(), url, options}; requests.push(request); return request.promise;},
  });
  const app = composeMixins(window.monitorPreviewsMixin, {
    weakNetworkMode: true, _previewMediaQueue: [], _previewMediaObjectUrls: [], _previewMediaGeneration: 0,
    _previewMediaLoading: false, _previewMediaPaused: false,
  });
  const image = (url = '/thumb?v=1') => ({
    isConnected: true, complete: true, naturalWidth: 320,
    dataset: {previewUrl: url}, src: '',
    getAttribute(name) {return name === 'src' ? this.src : null;},
    closest(selector) {return selector === '.preview-thumb-frame' ? {classList: {contains: () => false, add() {}}} : {dataset: {previewPath: 'sample.png'}};},
  });
  const root = images => ({querySelectorAll: () => images});
  const resolve = request => request.resolve({ok: true, blob: async () => ({})});
  return {app, requests, created, revoked, image, root, resolve};
}

test('cancelled thumbnail requests cannot populate a new queue or retain a stale blob', async () => {
  const {app, requests, created, image, root, resolve} = mediaFixture();
  const previous = image(), current = image();
  app.schedulePreviewMediaLoads(root([previous]));
  app._cancelPreviewMediaQueue();
  assert.equal(requests[0].options.signal.aborted, true);
  app.schedulePreviewMediaLoads(root([current]));
  resolve(requests[0]); await tick();
  assert.equal(created.length, 0);
  assert.equal(previous.src, '');
  assert.equal(app._previewMediaLoading, true, 'the replacement request retains queue ownership');
  resolve(requests[1]); await tick();
  assert.equal(created.length, 1);
  assert.equal(current.src, created[0]);
  assert.equal(app._previewMediaLoading, false);
});

test('shared thumbnails survive a rebuild and are revoked only after their final DOM reference disappears', async () => {
  const {app, requests, created, revoked, image, root, resolve} = mediaFixture();
  const first = image(), second = image();
  app.schedulePreviewMediaLoads(root([first, second]));
  resolve(requests[0]); await tick();
  const loaded = app._capturePreviewMedia(root([first, second]));
  const replacement = image();
  app._restorePreviewMedia(root([replacement, second]), loaded);
  assert.equal(replacement.src, second.src);
  assert.equal(revoked.length, 0);
  app._restorePreviewMedia(root([replacement]), loaded);
  assert.equal(revoked.length, 0);
  app._restorePreviewMedia(root([]), new Map());
  assert.deepEqual(revoked, created);
  assert.equal(app._previewMediaByUrl.size, 0);
  const next = image();
  app.schedulePreviewMediaLoads(root([next]));
  assert.equal(requests.length, 2, 'a revoked source is never reused');
  resolve(requests[1]); await tick();
  assert.notEqual(next.src, first.src);
});

function weakRetryFixture(fetchImpl, url = '/retry?v=1', overrides = {}) {
  const observed = new Set(), delays = [];
  let nextRetry = null;
  const {window} = loadFrontend(['monitor/previews'], {
    window: {}, URL: {createObjectURL: () => 'blob:retry', revokeObjectURL() {}}, AbortController,
    IntersectionObserver: class {
      constructor(cb) {this.cb = cb;}
      observe(el) {if (observed.has(el)) return; observed.add(el); queueMicrotask(() => this.cb([{target: el, isIntersecting: true}]));}
      unobserve(el) {observed.delete(el);}
      disconnect() {observed.clear();}
    },
    fetch: fetchImpl,
    setTimeout: (cb, ms) => {delays.push(ms); nextRetry = cb; return delays.length;},
    clearTimeout() {},
  });
  const image = {isConnected: true, dataset: {previewUrl: url}, closest: () => ({classList: {add() {}, remove() {}}})};
  const root = {querySelectorAll: () => [image]};
  const app = composeMixins(window.monitorPreviewsMixin, {
    weakNetworkMode: true, _previewMediaQueue: [], _previewMediaObjectUrls: [], _previewMediaGeneration: 0,
    _previewMediaLoading: false, _previewMediaPaused: false, currentRoute: 'monitor-dashboard', monitorTab: 'samples',
    ...overrides,
  });
  return {app, image, root, observed, delays, takeRetry() {const fn = nextRetry; nextRetry = null; return fn;}};
}

test('a visible weak-network thumbnail can retry after failure without scrolling out of view', async () => {
  let fetched = 0;
  const {app, image, root, observed, takeRetry} = weakRetryFixture(
    async () => {if (++fetched === 1) throw new Error('temporary'); return {ok: true, blob: async () => ({})};},
    '/retry?v=1',
    {scheduleRender() {this._previewMediaRetryNeeded = false; this.schedulePreviewMediaLoads(root);}},
  );
  app.schedulePreviewMediaLoads(root); await tick();
  assert.equal(fetched, 1); assert.equal(app._previewMediaRetryNeeded, true);
  assert.equal(observed.has(image), false, 'the next observe must produce a fresh visible entry');
  const retry = takeRetry();
  assert.equal(typeof retry, 'function');
  retry(); await tick();
  assert.equal(fetched, 2); assert.equal(image.src, 'blob:retry');
});

test('weak-network preview thumbnails cap retries with exponential backoff', async () => {
  let fetched = 0;
  const {app, root, delays, takeRetry} = weakRetryFixture(async () => {fetched++; throw new Error('404');}, '/missing.png?v=1');
  app.schedulePreviewMediaLoads(root);
  for (let i = 0; i < 6; i++) {
    await tick();
    const fn = takeRetry();
    if (!fn) break;
    app._previewMediaRetryNeeded = false;
    fn();
    app.schedulePreviewMediaLoads(root);
  }
  assert.equal(fetched, 4);
  assert.deepEqual(delays, [1000, 2000, 4000]);
});

function loadingSample(batch, changes = {}) {
  const condition = changes.condition || 'same', prompt = changes.prompt || 'p1';
  return {
    name: `b${batch}.png`, path: `sample/b${batch}.png`, url: `/original-${batch}`,
    thumb_url: `/thumb-${batch}`, version: '1', sample: {
      batch_id: `b${batch}`, batch_label: `Epoch ${batch}`, prompt_id: prompt,
      prompt_index: 0, seed: 123, condition_key: condition, comparable: true,
      metadata_source: 'recorded', params: {prompt, negative_prompt: ''},
    },
  };
}

function loadingFixture(previews = [loadingSample(1), loadingSample(2), loadingSample(3)]) {
  const images = [], history = [];
  const element = (writes = []) => ({
    isConnected: true, _src: '', alt: '',
    get src() {return this._src;}, set src(value) {this._src = value; writes.push(value);},
    removeAttribute(name) {if (name === 'src') this._src = '';}, dispatchEvent() {},
  });
  const viewer = element(history);
  const document = {addEventListener() {}, getElementById(id) {
    return id === 'previewLightboxImg' ? viewer : null;
  }};
  const context = loadFrontend(['shared/image-loading', 'monitor/previews', 'monitor/artifacts/render'], {
    window: {}, document,
    CustomEvent: class {constructor(type, options) {this.type = type; this.detail = options.detail;}},
    Image: class {
      constructor() {this.ready = deferred(); this.naturalWidth = 1000; this.naturalHeight = 800; images.push(this);}
      decode() {return this.ready.promise;}
    },
  });
  const app = composeMixins(context.window.monitorPreviewsMixin, context.window.monitorArtifactsRenderMixin, {
    previews, previewsVersion: 1, previewStep: 1, previewLightboxOpen: true,
    weakNetworkMode: false, currentRoute: 'other',
    t(key) {return key;},
  });
  return {app, viewer, images, history};
}

test('viewer preserves its decoded image until the next target is ready and revisits a prefetched original without a flash', async () => {
  const {app, viewer, images, history} = loadingFixture();
  app._displayPreviewImage(viewer, app.previews[1]);
  assert.equal(viewer.src, '/thumb-2'); assert.equal(images[0].src, '/original-2');
  images[0].ready.resolve(); await tick();
  assert.equal(viewer.src, '/original-2');
  assert.equal(images[1].src, '/original-1'); assert.equal(images[1].fetchPriority, 'low');
  images[1].ready.resolve(); await tick();
  assert.equal(images[2].src, '/original-3');
  app.previewStep = 2; app._displayPreviewImage(viewer, app.previews[2]);
  assert.equal(viewer.src, '/original-2', 'keep the decoded frame until the new original is ready');
  assert.equal(images[2].fetchPriority, 'high', 'a selected in-flight prefetch becomes foreground work');
  app.previewStep = 0;
  const priorLength = history.length;
  app._displayPreviewImage(viewer, app.previews[0]);
  assert.equal(viewer.src, '/original-1');
  assert.deepEqual(history.slice(priorLength), ['/original-1']);
  images[2].ready.resolve(); await tick();
  assert.equal(viewer.src, '/original-1', 'a late original cannot replace the current image');
});

test('weak network avoids background originals and failures keep the target thumbnail for retry', async () => {
  const {app, viewer, images} = loadingFixture(); app.weakNetworkMode = true;
  app._displayPreviewImage(viewer, app.previews[1]); images[0].ready.resolve(); await tick();
  assert.equal(images.length, 1);
  app.previewStep = 0; app._displayPreviewImage(viewer, app.previews[0]);
  assert.equal(viewer.src, '/original-2'); images[1].ready.reject(new Error('offline')); await tick();
  assert.equal(viewer.src, '/original-2', 'a fallback thumbnail also waits for decode');
  assert.equal(images[2].src, '/thumb-1'); images[2].ready.resolve(); await tick();
  assert.equal(viewer.src, '/thumb-1'); assert.equal(app.previewImageError, true);
  assert.equal(app.previewImageAvailable, true);
  assert.equal(app.canPinCurrentPreview(), true, 'a decoded target thumbnail is sufficient for comparison');
  app._previewImageKey = ''; app._displayPreviewImage(viewer, app.previews[0]);
  assert.equal(images.length, 4); images[3].ready.resolve(); await tick();
  assert.equal(viewer.src, '/original-1'); assert.equal(app.previewImageError, false);
  assert.equal(images.length, 4);
});

test('a failed original and thumbnail clear the prior sample instead of showing it under the new label', async () => {
  const {app, viewer, images} = loadingFixture(); app.weakNetworkMode = true;
  app._displayPreviewImage(viewer, app.previews[1]); images[0].ready.resolve(); await tick();
  app.previewStep = 0; app._displayPreviewImage(viewer, app.previews[0]);
  images[1].ready.reject(new Error('original missing')); await tick();
  images[2].ready.reject(new Error('thumbnail missing')); await tick();
  assert.equal(viewer.src, '');
  assert.equal(app.previewImageLoading, false); assert.equal(app.previewImageError, true);
  assert.equal(app.canPinCurrentPreview(), false);
  assert.equal(app.previewReferenceActionTitle(), 'monitor.previewImageFailed');
  let started = 0, pinned = 0;
  app.startPreviewComparison = () => {started++;};
  app.setCurrentPreviewAsReference = () => {pinned++; return false;};
  app.togglePreviewReference();
  app.previewCompareActive = true; app.pinCurrentPreviewReference();
  assert.equal(started, 0); assert.equal(pinned, 0, 'both current-image actions reject an unavailable target');
  app.previewCompareActive = false; app._previewImageKey = '';
  app._displayPreviewImage(viewer, app.previews[0]); images[3].ready.resolve(); await tick();
  assert.equal(app.canPinCurrentPreview(), true, 'a successful retry restores comparison');
  app.togglePreviewReference();
  app.previewCompareActive = true; app.pinCurrentPreviewReference();
  assert.equal(started, 1); assert.equal(pinned, 1);
  app._clearPreviewImageLoading();
  assert.equal(app.previewImageAvailable, false);
});

test('a replaced sample version is loaded anew even when its source path stays the same', async () => {
  const {app, viewer, images} = loadingFixture(); app.weakNetworkMode = true;
  app._displayPreviewImage(viewer, app.previews[1]); images[0].ready.resolve(); await tick();
  app.previews[1] = {...app.previews[1], version: '2', thumb_url: '/new-thumb'};
  app._displayPreviewImage(viewer, app.previews[1]);
  assert.equal(viewer.src, '/original-2'); assert.equal(images.length, 2);
  images[1].ready.resolve(); await tick(); assert.equal(viewer.src, '/original-2');
});

test('rapid page or prompt changes retain only the latest queued original and ignore obsolete decodes', async () => {
  const {app, viewer, images} = loadingFixture([1, 2, 3, 4, 5].map(number => loadingSample(number)));
  app.weakNetworkMode = true;
  for (let index = 0; index < app.previews.length; index++) {
    app.previewStep = index; app._displayPreviewImage(viewer, app.previews[index]);
  }
  assert.equal(images.length, 2, 'foreground decoding is bounded while pages are being skipped');
  assert.equal(viewer.src, '/thumb-1');
  images[0].ready.resolve(); await tick();
  assert.equal(images.length, 3);
  assert.equal(images[2].src, '/original-5', 'intermediate queued targets are replaced');
  assert.equal(viewer.src, '/thumb-1');
  images[2].ready.resolve(); await tick();
  assert.equal(viewer.src, '/original-5');
  images[1].ready.resolve(); await tick();
  assert.equal(viewer.src, '/original-5');
});

test('closing or resetting cancels requests and releases the original cache', async () => {
  const {app, viewer, images} = loadingFixture();
  app._displayPreviewImage(viewer, app.previews[1]);
  const cache = app._previewOriginalCache, key = app._previewImageCacheKey(app.previews[1]);
  app.closePreviewLightbox();
  assert.equal(viewer.src, '/thumb-2', 'the existing image remains visible during closing');
  assert.equal(app._previewOriginalCache, null);
  images[0].ready.resolve(); await tick();
  assert.equal(viewer.src, '/thumb-2'); assert.equal(cache.get(key), undefined);
  app.previewLightboxOpen = true; app._displayPreviewImage(viewer, app.previews[1]);
  assert.equal(images.length, 2);
  app.resetSampleBrowser();
  assert.equal(viewer.src, ''); assert.equal(app._previewOriginalCache, null);
  images[1].ready.resolve(); await tick(); assert.equal(viewer.src, '');
});

function referenceSample(number, changes = {}) {
  return {
    name: `sample-${number}.png`, path: `sample/${number}.png`, version: '1',
    url: `/original-${number}?v=1`, thumb_url: `/thumb-${number}?v=1`, sample: {
      batch_id: `b${number}`, batch_label: `Epoch ${number}`, epoch: number, step: number * 100,
      prompt_id: 'p1', prompt_index: 0, prompt_label: 'fake alias', seed: 42,
    }, ...changes,
  };
}

function referencesFixture(count = 4, width = 300, observer = true) {
  const originals = [], panes = [], observers = [], listeners = new Map();
  const imageSize = {width: 1024, height: 1024};
  const root = {
    scrollLeft: 0,
    getBoundingClientRect: () => ({left: 0, top: 0, right: width, bottom: 200, width, height: 200}),
    addEventListener: (name, listener) => listeners.set(name, listener),
    removeEventListener: name => listeners.delete(name),
  };
  const container = {
    children: [], hidden: true, inserts: 0, parentElement: root, closest: () => root,
    get firstElementChild() { return this.children[0] || null; },
    insertBefore(pane, next) {
      const previous = this.children.indexOf(pane);
      if (previous >= 0) this.children.splice(previous, 1);
      this.children.splice(next ? this.children.indexOf(next) : this.children.length, 0, pane);
      pane.parentElement = this; pane.image.isConnected = true; this.inserts++;
    },
    replaceChildren() { for (const pane of [...this.children]) pane.remove(); },
  };
  const document = {
    addEventListener() {},
    getElementById: id => id === 'previewReferencePanes' ? container : null,
    createElement() {
      const image = {
        isConnected: false, _src: '', writes: [],
        getBoundingClientRect: () => imageSize,
        get src() { return this._src; }, set src(value) { this._src = value; this.writes.push(value); },
        getAttribute(name) { return name === 'src' ? this._src || null : null; },
        removeAttribute(name) { if (name === 'src') this._src = ''; }, dispatchEvent() {},
      };
      const caption = {innerHTML: ''}, retry = {hidden: true};
      const pane = {
        dataset: {}, image, caption, retry, parentElement: null, innerHTML: '',
        setAttribute(name, value) {(this.attributes ||= {})[name] = value;},
        querySelector: selector => selector === 'img' ? image : selector === '.preview-caption-stage' ? caption : retry,
        get nextElementSibling() { return container.children[container.children.indexOf(this) + 1] || null; },
        getBoundingClientRect() {
          const left = container.children.indexOf(this) * 100 - root.scrollLeft;
          return {left, right: left + 100, top: 0, bottom: 180, width: 100, height: 180};
        },
        remove() {
          const index = container.children.indexOf(this);
          if (index >= 0) container.children.splice(index, 1);
          this.parentElement = null; image.isConnected = false;
        },
      };
      panes.push(pane); return pane;
    },
  };
  const environment = {
    window: {
      innerWidth: 1200, innerHeight: 900, location: {href: 'http://localhost/'},
      addEventListener: (name, listener) => listeners.set('window:' + name, listener),
      removeEventListener: name => listeners.delete('window:' + name),
    },
    document, URL,
    Image: class {
      constructor() { this.ready = deferred(); this.naturalWidth = 1024; this.naturalHeight = 1024; originals.push(this); }
      decode() { return this.ready.promise; }
    },
    CustomEvent: class {constructor(type, options) { this.type = type; this.detail = options.detail; }},
  };
  if (observer) environment.IntersectionObserver = class {
    constructor(callback) { this.callback = callback; this.observed = new Set(); observers.push(this); }
    observe(pane) { this.observed.add(pane); }
    unobserve(pane) { this.observed.delete(pane); }
    disconnect() { this.disconnected = true; this.observed.clear(); }
    notify() { this.callback([...this.observed].map(target => ({target, isIntersecting: true}))); }
  };
  const context = loadFrontend(['shared/utils', 'shared/image-loading', 'monitor/previews', 'monitor/artifacts/render'], environment);
  const previews = Array.from({length: count}, (_, index) => referenceSample(index + 1));
  const app = composeMixins(context.window.utilsMixin, context.window.monitorPreviewsMixin, context.window.monitorArtifactsRenderMixin, {
    previews, previewsVersion: 1, previewStep: 0, previewLightboxOpen: true,
    t: key => ({'monitor.sampleEpoch': 'Epoch {n}', 'monitor.sampleStep': 'Step {n}'})[key] || key, constrainPreviewView() {},
    _layoutPreviewComparisonPanes() {if (this._previewReferenceMedia) this._refreshPreviewReferenceVisibility(this._previewReferenceMedia);},
  });
  return {app, previews, container, root, originals, panes, observers, listeners, imageSize, environment};
}

test('current image and references share two decoding slots, and current navigation takes the next slot', async () => {
  const {app, previews, originals} = referencesFixture(4, 600);
  app._updatePreviewReferencePanes(previews.slice(0, 3));
  const viewer = {isConnected: true, src: '', dispatchEvent() {}, removeAttribute() {this.src = '';}};
  app.previewStep = 3; app._displayPreviewImage(viewer, previews[3]);
  assert.equal(originals.length, 2);
  originals[0].ready.resolve(); await tick();
  assert.equal(originals[2].src, previews[3].url, 'current sample precedes queued references');
  originals[1].ready.resolve(); originals[2].ready.resolve(); await tick();
  originals[3].ready.resolve(); await tick();
  assert.equal(viewer.src, previews[3].url);
});

test('replacing a reference version cancels its stale write and reuses the pane for the new version', async () => {
  const {app, previews, container, originals} = referencesFixture(2);
  app._updatePreviewReferencePanes(previews);
  const pane = container.children[0];
  const replacement = {...previews[0], version: '2', url: '/original-1?v=2', thumb_url: '/thumb-1?v=2'};
  app._updatePreviewReferencePanes([replacement, previews[1]]);
  assert.equal(container.children[0], pane);
  assert.equal(pane.image.src, '/thumb-1?v=1', 'keep the prior frame until the new version decodes');
  assert.equal(originals.length, 2, 'the replaced in-flight decode still occupies a bounded slot');
  originals[0].ready.resolve(); await tick();
  assert.equal(pane.image.src, '/thumb-1?v=1');
  assert.equal(originals.length, 3);
  assert.equal(originals[2].src, '/original-1?v=2');
  originals[1].ready.resolve(); originals[2].ready.resolve(); await tick();
  assert.equal(pane.image.src, '/original-1?v=2');
});

test('removing and closing references cancels late writes, queued originals and observer work', async () => {
  const {app, previews, container, originals, observers} = referencesFixture(4, 600);
  app._updatePreviewReferencePanes(previews);
  const removed = container.children[1];
  app._updatePreviewReferencePanes([previews[0], previews[2], previews[3]]);
  assert.equal(removed.image.src, '');
  assert.equal(removed.image.isConnected, false);
  app._clearPreviewImageLoading(false);
  assert.equal(container.children.length, 3, 'closing preserves the visible layout during the exit animation');
  assert.equal(app._previewReferenceMedia, null);
  assert.equal(observers[0].disconnected, true);
  originals[0].ready.resolve(); originals[1].ready.resolve(); await tick();
  assert.equal(originals.length, 2, 'no queued original starts after close');
  assert.equal(removed.image.src, '');
  assert.equal(container.children[0].image.src, '/thumb-1?v=1');
  app._clearPreviewReferenceImages();
  assert.equal(container.children.length, 0);
  assert.equal(container.hidden, true);
});

test('reference failures retry independently and fallback listeners are removed on reset', async () => {
  const {app, previews, container, originals, listeners, root} = referencesFixture(2, 300, false);
  app._updatePreviewReferencePanes(previews);
  originals[0].ready.reject(new Error('offline')); originals[1].ready.resolve(); await tick();
  originals[2].ready.resolve(); await tick();
  const failed = container.children[0], ready = container.children[1];
  assert.equal(failed.image.src, '/thumb-1?v=1');
  assert.equal(failed.retry.hidden, false);
  assert.equal(ready.image.src, '/original-2?v=1');
  app.retryPreviewReferenceImage(app._previewItemKey(previews[0]));
  assert.equal(originals.length, 4);
  originals[3].ready.resolve(); await tick();
  assert.equal(failed.retry.hidden, true);
  assert.equal(failed.image.src, '/original-1?v=1');
  assert.equal(ready.image.src, '/original-2?v=1');
  root.scrollLeft = 300; listeners.get('scroll')();
  assert.equal(failed.image.src, '/thumb-1?v=1');
  app._clearPreviewImageLoading(true);
  assert.equal(listeners.size, 0);
  assert.equal(container.children.length, 0);
});
