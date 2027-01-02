const test = require('node:test');
const assert = require('node:assert/strict');
const {loadFrontend, composeMixins, response, deferred, createMemoryStorage} = require('./helpers.cjs');

test('local task creation response stays attached to the initiating source mode', async()=>{
  const pending=deferred(), storage=new Map([['anima-tagger-task-id','old-local-task']]);
  const {window}=loadFrontend('tagger/index',{window:{},fetch:()=>pending.promise,
    localStorage:{getItem:key=>storage.get(key),setItem:(key,value)=>storage.set(key,value),removeItem:key=>storage.delete(key)}});
  const app=composeMixins(window.taggerMixin,{
    currentRoute:'tagger',taggerSourceMode:'folder',taggerSource:{source_token:'local'},
    taggerTaskId:'old-local-task',_taggerTasks:{'old-local-task':{status:'done'}},
    taggerItems:[{index:0,status:'failed',error:'Old error'}],taggerResultText:'old local result',
    taggerModels:[{id:'model',engine:'onnx'}],taggerSelectedModel:'model',
    taggerCanStart:()=>true,saveTaggerSettings(){},syncTaggerDictionary(){},
    realtimeSubscribe(){},realtimeUnsubscribe(){},toast:message=>assert.fail(message),
  });
  const start=app.startTagger();
  assert.equal(app.taggerResultText,'old local result');
  app._taggerModeStates.folder=app._captureTaggerModeState();
  app.currentRoute='ai-captioning';app.taggerSourceMode='api-folder';
  app.taggerSource={source_token:'api-draft'};
  app.taggerTaskId='api-task';app._taggerTasks['api-task']={status:'done'};
  app.taggerResultText='api result';
  pending.resolve(response({task_id:'new-local-task'}));await start;
  assert.equal(app.taggerTaskId,'api-task');
  assert.equal(app.taggerResultText,'api result');
  assert.equal(app._taggerModeStates.folder.taskId,'new-local-task');
  assert.equal(app._taggerModeStates.folder.resultText,'');
  assert.equal(app._taggerModeStates.folder.items[0].status,'pending');
  assert.equal(app._taggerModeStates.folder.items[0].error,undefined);
  assert.equal(app.taggerTaskById('old-local-task'),null);
  assert.equal(app.taggerSource.source_token,'api-draft');
  assert.equal(app.taggerTaskById('new-local-task').engine,'onnx');
  assert.equal(storage.get('anima-tagger-task-id'),'new-local-task');
  assert.equal(storage.has('anima-ai-tagger-task-id'),false);
});

test('restoring an active task picks up a model loaded after the model list was read', async () => {
  const { window } = loadFrontend('tagger/index', {
    window: {},
    localStorage: { getItem: () => 'task-1', setItem() {} },
    fetch: async () => response({
      status: 'running', engine: 'onnx', model_id: 'a', model_ready: true, source_kind: 'folder',
    }),
  });
  const app = composeMixins(window.taggerMixin, {
    currentRoute: 'tagger', taggerSelectedModel: 'b',
    taggerModels: ['a', 'b'].map(id => ({ id, family: 'tagger', installed: false, status: 'download_on_first_use' })),
    realtimeSubscribe() {}, refreshTaggerItems() {}, t: key => key,
  });
  assert.equal(await app.restoreTaggerTask('task-1'), true);
  const options = app.taggerModelSelectConfig().groups[0].options;
  assert.equal(options[0].badges[0].textKey, 'selectBadge.downloaded');
  assert.equal(app.taggerModels[0].status, 'ready');
  assert.equal(options[1].badges[0].textKey, 'selectBadge.downloadOnUse');
  assert.equal(app.taggerSelectedModel, 'b');
});

test('a rejected local launch preserves the previous result, failures and recovery ID', async () => {
  const storage = new Map([['anima-tagger-task-id', 'old-task']]), errors = [];
  const {window} = loadFrontend('tagger/index', {
    window: {}, localStorage: { getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value), removeItem: key => storage.delete(key) },
    fetch: async () => ({ json: async () => ({ status: 'fail', message: 'Another Tagger task is running' }) }),
  });
  const app = composeMixins(window.taggerMixin, {
    taggerSource: { source_token: 'source', total: 1 }, taggerSelectedModel: 'model',
    taggerTaskId: 'old-task', _taggerTasks: { 'old-task': { status: 'done', failed: 1 } },
    taggerResultText: 'old result', taggerItems: [{ index: 0, status: 'failed' }],
    toast: error => errors.push(error),
  });
  await app.startTagger();
  assert.deepEqual(errors, ['Another Tagger task is running']);
  assert.equal(app.taggerStarting, false);
  assert.equal(app.taggerTask.failed, 1);
  assert.equal(app.taggerItems[0].status, 'failed');
  assert.equal(app.taggerResultText, 'old result');
  assert.equal(storage.get('anima-tagger-task-id'), 'old-task');
});

test('workspace cleanup and server restart keep an in-flight retry as the startup lock owner', async () => {
  const pending=deferred(); let requests=0;
  const {window}=loadFrontend('tagger/index',{window:{},clearTimeout,
    localStorage:{getItem:()=>null,removeItem(){}},fetch:()=>{requests++;return pending.promise;}});
  const app=composeMixins(window.taggerMixin,{
    taggerTaskId:'failed-A',_taggerTasks:{'failed-A':{failed:1,status:'done'}},
    stopCaptionWorkspace(){},tagDictionaryCleanup(){},realtimeUnsubscribe(){},
    toast(){},t:key=>key,
  });
  const retry=app.retryFailedTagger();
  app.stopTaggerWorkspace(); app.resetRealtimeTaggerState();
  assert.equal(app.taggerStarting,true);
  app.taggerTaskId='failed-B'; app._taggerTasks={'failed-B':{failed:1,status:'done'}};
  await app.retryFailedTagger();
  assert.equal(requests,1);
  pending.resolve(response({task_id:'retry-A'})); await retry;
  assert.equal(app.taggerStarting,false);
  assert.equal(app.taggerTaskId,'failed-B');
});

function retryRecoveryHarness({newStatus = 'done', newStatusPending, oldStatusPending, activePending} = {}) {
  const pending=deferred(), storage=new Map([['anima-tagger-task-id','failed-A']]), restored=[], requests=[];
  const {window}=loadFrontend('tagger/index',{window:{},
    localStorage:{getItem:key=>storage.get(key)||null,setItem:(key,value)=>storage.set(key,value),removeItem:key=>storage.delete(key)},
    fetch:async path=>{
      requests.push(path);
      if(path.endsWith('/retry')) return pending.promise;
      if(path==='/api/tagger/tasks/active') return activePending?.promise || response({task_id:null});
      if(path==='/api/tagger/tasks/failed-A/status') return oldStatusPending?.promise || response({engine:'onnx',status:'done',failed:1,total:1,source_kind:'folder',source_token:'A',source_root:'A'});
      if(path==='/api/tagger/tasks/retry-A/status') {
        restored.push('retry-A');
        return newStatusPending?.promise || response({engine:'onnx',status:newStatus,failed:0,total:1,source_kind:'folder',source_token:'retry-source',source_root:'A'});
      }
      assert.fail('unexpected request '+path);
    },
  });
  const app=composeMixins(window.taggerMixin,{
    currentRoute:'tagger',realtimeInstanceId:'server-1',taggerSourceMode:'folder',taggerSourcePath:'A',
    taggerSource:{source_token:'A'},taggerTaskId:'failed-A',_taggerTasks:{'failed-A':{failed:1,status:'done'}},
    _mountTaggerWorkspace:async()=>{},tagDictionaryInit(){},_loadTaggerSettings(){},loadCaptionOptions(){},
    realtimeSubscribe(){},realtimeUnsubscribe(){},renderTaggerResourceBar(){},loadTaggerModels:async()=>{},
    syncTaggerDictionary(){},refreshTaggerItems:async()=>{},toast(){},t:key=>key,
  });
  return {app,pending,storage,restored,requests};
}

test('task restore accepts only a matching response when an unknown instance becomes known', async () => {
  for (const [started, current, returned, accepted, finalInstance] of [
    [null, null, 'server-a', true, 'server-a'],
    [null, 'server-a', 'server-a', true, 'server-a'],
    [null, 'server-a', 'server-b', false, 'server-a'],
    ['server-a', 'server-b', 'server-b', false, 'server-b'],
  ]) {
    const pending = deferred(), storage = new Map([['anima-tagger-task-id', 'task-1']]);
    let itemReads = 0;
    const { window } = loadFrontend('tagger/index', {
      window: {}, fetch: () => pending.promise,
      localStorage: { getItem: key => storage.get(key) || null, setItem: (key, value) => storage.set(key, value), removeItem: key => storage.delete(key) },
    });
    const app = composeMixins(window.taggerMixin, {
      currentRoute: 'tagger', realtimeInstanceId: started, taggerSourceMode: 'single', _taggerTasks: {}, _taggerModeStates: {},
      _saveRealtimeInstanceId() {}, refreshTaggerItems: async () => { itemReads++; }, toast() {}, t: key => key,
    });
    const restore = app.restoreTaggerTask('task-1');
    app.realtimeInstanceId = current;
    pending.resolve(response({ status: 'done', engine: 'onnx', source_kind: 'single', server_instance_id: returned }));
    assert.equal(await restore, accepted);
    assert.equal(app.taggerTaskId, accepted ? 'task-1' : null);
    assert.equal(app.realtimeInstanceId, finalInstance);
    assert.equal(itemReads, accepted ? 1 : 0);
  }
});

test('a retry does not identify or overwrite a newer recovery task', async () => {
  for (const route of ['tagger', 'monitor-dashboard']) {
    for (const replacement of [null, 'newer-task']) {
      const { app, pending, storage } = retryRecoveryHarness();
      app.realtimeInstanceId = null;
      app._saveRealtimeInstanceId = () => assert.fail('a superseded task must not identify the server');
      const retry = app.retryFailedTagger();
      app.currentRoute = route;
      if (replacement) storage.set('anima-tagger-task-id', replacement);
      else storage.delete('anima-tagger-task-id');
      pending.resolve(response({ task_id: 'retry-A', server_instance_id: 'server-a' }));
      await retry;
      assert.equal(storage.get('anima-tagger-task-id') || null, replacement);
      assert.equal(app.realtimeInstanceId, null);
      assert.equal(app.taggerTaskId, 'failed-A');
    }
  }
});

test('a failed item refresh remains retryable when the task version is unchanged', async () => {
  let calls = 0;
  const { window } = loadFrontend('tagger/index', {
    window: {}, setTimeout, clearTimeout,
    fetch: async () => ++calls === 1 ? { ok: false, json: async () => ({ status: 'error' }) }
      : response({ total: 0, items: [] }),
  });
  const app = composeMixins(window.taggerMixin, {
    currentRoute: 'tagger', taggerSourceMode: 'single', taggerTaskId: 'task-1', _taggerModeStates: {},
    _taggerTasks: { 'task-1': { status: 'running', engine: 'onnx', source_kind: 'single', items_version: 2 } },
  });
  await app.refreshTaggerItems(true);
  assert.equal(app._taggerItemsError.taskId, 'task-1');
  assert.equal(app._taggerItemsError.reset, true);
  app._taggerLastItemsFetch = 0;
  app.applyTaggerTaskSnapshot({ status: 'running', engine: 'onnx', source_kind: 'single', items_version: 2 }, '', 'task-1');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(calls, 2);
  assert.equal(app._taggerItemsError, null);
});

test('task revisions preserve progress and completion when the system clock moves backwards', () => {
  for (const engine of ['onnx', 'api']) {
    const { window } = loadFrontend('tagger/index', { window: {}, clearTimeout, setTimeout });
    const app = composeMixins(window.taggerMixin, {
      currentRoute: 'home', taggerSourceMode: engine === 'api' ? 'api-folder' : 'folder',
      taggerTaskId: 'task-1', _taggerModeStates: {}, _taggerRealtimeTopic: 'task:task-1',
      _taggerTasks: { 'task-1': { status: 'running', engine, items_version: 4, updated_at: 200, snapshot_revision: 4 } },
      _setTaggerRealtimeTask() { this._taggerRealtimeTopic = null; }, toast() {}, t: key => key,
    });
    app.applyTaggerTaskSnapshot({ status: 'cancelling', phase: 'cancelling', engine, items_version: 4, updated_at: 100, snapshot_revision: 5 }, '', 'task-1');
    assert.equal(app.taggerTask.phase, 'cancelling');
    app.applyTaggerTaskSnapshot({ status: 'cancelled', engine, items_version: 5, updated_at: 90, snapshot_revision: 6 }, '', 'task-1');
    app.applyTaggerTaskSnapshot({ status: 'running', engine, items_version: 4, updated_at: 200, snapshot_revision: 4 }, '', 'task-1');
    assert.equal(app.taggerTask.status, 'cancelled');
    assert.equal(app.taggerHasActiveTask(), false);
    assert.equal(app._taggerRealtimeTopic, null);
  }
});

test('retry completed after navigation is recovered on re-entry even when no active task remains', async () => {
  const {app,pending,storage,restored}=retryRecoveryHarness();
  const retry=app.retryFailedTagger();
  app.currentRoute='home'; app._taggerFormVersion++;
  pending.resolve(response({task_id:'retry-A'})); await retry;
  assert.equal(app.taggerTaskId,'failed-A');
  assert.equal(storage.get('anima-tagger-task-id'),'retry-A');
  app.currentRoute='tagger'; await app.buildTaggerForm();
  assert.deepEqual(restored,['retry-A']);
  assert.equal(app.taggerTaskId,'retry-A');
  assert.equal(app.taggerTask.status,'done');
  assert.equal(app.taggerTask.failed,0);
});

test('folder batch mode skips /items polling during restore and progress while keeping progress, failures and retry', async () => {
  const storage = new Map([['anima-tagger-task-id', 'folder-task']]);
  const requestedUrls = [];
  const { window } = loadFrontend('tagger/index', {
    window: {},
    setTimeout,
    clearTimeout,
    localStorage: {
      getItem: key => storage.get(key) || null,
      setItem: (key, value) => storage.set(key, value),
      removeItem: key => storage.delete(key),
    },
    fetch: async url => {
      requestedUrls.push(url);
      if (url === '/api/tagger/tasks/folder-task/status') {
        return response({
          status: 'running', engine: 'onnx', source_kind: 'folder',
          source_token: 'src-folder', source_root: '/ds', current: 10, total: 100, failed: 0, items_version: 10,
        });
      }
      if (url === '/api/tagger/tasks/folder-task/retry') {
        return response({ task_id: 'folder-retry-task' });
      }
      assert.fail('unexpected request in folder mode: ' + url);
    },
  });
  let setResultCalls = 0;
  const app = composeMixins(window.taggerMixin, {
    currentRoute: 'tagger',
    taggerSourceMode: 'folder',
    _taggerTasks: {},
    _taggerModeStates: {},
    realtimeSubscribe() {},
    realtimeUnsubscribe() {},
    setTaggerResult() { setResultCalls++; },
    toast() {},
    t: key => key,
  });

  assert.equal(await app.restoreTaggerTask('folder-task'), true);
  assert.equal(app.taggerTaskId, 'folder-task');
  assert.deepEqual(requestedUrls, ['/api/tagger/tasks/folder-task/status']);
  assert.equal(app.taggerItems.length, 0);

  app._taggerLastItemsFetch = 0;
  app.applyTaggerTaskSnapshot({
    status: 'running', engine: 'onnx', source_kind: 'folder',
    current: 50, total: 100, failed: 2, items_version: 50,
    current_result: { index: 0, tags: '1girl' },
    logs: [{ event: 'progress', message: '50/100' }],
  }, '', 'folder-task');
  app.applyTaggerTaskSnapshot({
    status: 'done', engine: 'onnx', source_kind: 'folder',
    current: 100, total: 100, failed: 2, items_version: 100,
  }, '', 'folder-task');
  await new Promise(resolve => setImmediate(resolve));

  assert.equal(app._taggerItemsRefreshTimer, null);
  assert.equal(setResultCalls, 0);
  assert.equal(app.taggerItems.length, 0);
  assert.equal(app.taggerTask.current, 100);
  assert.equal(app.taggerTask.failed, 2);
  assert.deepEqual(requestedUrls, ['/api/tagger/tasks/folder-task/status']);

  // Explicit refreshTaggerItems in folder mode is a safe no-op.
  await app.refreshTaggerItems(true);
  assert.deepEqual(requestedUrls, ['/api/tagger/tasks/folder-task/status']);

  // Retry failed remains functional in folder mode.
  await app.retryFailedTagger();
  assert.equal(app.taggerTaskId, 'folder-retry-task');
  assert.deepEqual(requestedUrls, [
    '/api/tagger/tasks/folder-task/status',
    '/api/tagger/tasks/folder-task/retry',
  ]);
});

test('tagger releases blob previews on source switch/reset and never writes "null" storage key', () => {
  const revoked = [];
  const storage = createMemoryStorage();
  let releaseCalls = 0;
  const { window } = loadFrontend(['tagger/sources', 'tagger/tasks'], {
    window: {},
    URL: { revokeObjectURL: url => revoked.push(url), createObjectURL: () => 'blob:new' },
    localStorage: storage,
  });
  const app = composeMixins(window.taggerSourcesMixin, window.taggerTasksMixin, {
    taggerRunning: false,
    taggerSourceMode: 'api-single',
    taggerSource: null,
    taggerSourcePath: '',
    taggerItems: [],
    taggerSelectedIndex: 0,
    taggerResultText: '',
    taggerResultCategories: {},
    taggerCategoryState: {},
    _taggerLoadedResultKey: '',
    _taggerTasks: {},
    _taggerModeStates: { single: { previewObjectUrl: 'blob:mode-old', source: {}, items: [] } },
    taggerViewport: { reset() {} },
    _releaseTaggerPreview() { releaseCalls++; },
    _clearTaggerTask() {},
    _clearStoredTaggerResult() {},
    _setTaggerRealtimeTask() {},
    _pruneTaggerTasks() {},
    _taggerTaskStorageKey: mode => (mode === 'api-single' ? null : 'anima-tagger-task-id'),
    saveTaggerSettings() {},
    taggerHasActiveTask: () => false,
  });

  app.setTaggerSource({ path: '/a.png', items: [] }, { preservePreview: true });
  assert.equal(releaseCalls, 0);
  app.setTaggerSource({ path: '/b.png', items: [] });
  assert.equal(releaseCalls, 1);

  app.attachTaggerTask('task-1', 'api-single');
  assert.equal(storage.getItem('null'), null);

  app.resetRealtimeTaggerState();
  assert.equal(releaseCalls, 2);
  assert.deepEqual(revoked, ['blob:mode-old']);
  assert.equal(app._taggerModeStates.single.previewObjectUrl, '');
});
