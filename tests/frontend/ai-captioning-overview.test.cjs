const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, response, deferred, composeMixins } = require('./helpers.cjs');

function harness() {
  const storage = new Map();
  const context = loadFrontend(['shared/utils','tagger/index','tagger/ai-caption-options','tagger/caption-workspace'],{
    window:{},localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},
    fetch:async()=>response({active:false,tagger_busy:false,phase:'idle',counts:{total:1000},plan:{}}),URLSearchParams,crypto:{randomUUID:()=> 'fixture'},
    URL:{createObjectURL:()=> 'blob:new',revokeObjectURL(){}},FormData:class {append(){}},
    setTimeout:()=>1,clearTimeout(){},document:{querySelector:()=>null,getElementById:()=>null,body:{classList:{remove(){}}}},
  });
  const app = composeMixins(context.window.utilsMixin,context.window.taggerMixin,context.window.captionOptionsMixin,context.window.captionWorkspaceMixin);
  app.currentRoute='ai-captioning';app.taggerSourceMode='api-folder';app.t=k=>k;app.toast=()=>{};
  app.taggerApiSettings={...app.taggerApiSettings,baseUrl:'http://fixture/v1',model:'fixture'};
  app.captionOptions={...app.captionOptions,output_format:'multi',candidates:['original','long','medium','short']};
  app._taggerModeStates={folder:null,single:null,'api-folder':null,'api-single':null};
  app.syncTaggerDictionary=app.realtimeSubscribe=app.realtimeUnsubscribe=app._mountTaggerWorkspace=()=>{};
  app.tagDictionaryInit=app.loadTaggerModels=app.loadCaptionTemplate=app.renderTaggerResourceBar=()=>{};
  app.$nextTick=fn=>fn();
  return {app,context,storage};
}

function restoreFolder() {
  const {app,context,storage}=harness();
  storage.set('anima-ai-source-path','dataset');
  const plans=[];
  context.fetch=async(url,init)=>{
    if(url.endsWith('/tasks/active')) return response({task_id:null});
    if(url.endsWith('/source/scan')) return response({kind:'folder',path:'dataset',source_token:'batch',total:3});
    if(url.endsWith('/preview-state')) return response({active:false,tagger_busy:false});
    if(url.endsWith('/caption-plan')) {
      const plan=deferred();
      plans.push({...plan,options:JSON.parse(init.body)});
      return plan.promise;
    }
    throw new Error(url);
  };
  return {app,plans};
}

const nextTurn=()=>new Promise(resolve=>setImmediate(resolve));
const planned=()=>response({counts:{total:3},plan:{requests:3,writes:3}});

test('folder restore reuses the scan plan whether pending or complete, then refreshes on reentry',async()=>{
  for (const early of [false,true]) {
    const {app,plans}=restoreFolder();
    const preview=deferred();
    app.syncCaptionPreviewState=()=>preview.promise;
    const init=app.buildTaggerForm();
    await nextTurn();
    assert.equal(plans.length,1);
    if(early) { plans[0].resolve(planned()); await nextTurn(); }
    preview.resolve();await init;
    assert.equal(plans.length,1);
    assert.equal(app.captionPlanLoading,!early);
    if(!early) { plans[0].resolve(planned()); await nextTurn(); }
    assert.equal(app.captionOverviewPlan.requests,3);
    assert.equal(app.captionPlanLoading,false);
    await app.buildTaggerForm();
    assert.equal(plans.length,2);
    plans[1].resolve(planned());await nextTurn();
  }
});

test('changed settings during restore replace the in-flight plan and ignore its late result',async()=>{
  const {app,plans}=restoreFolder();
  app.syncCaptionPreviewState=async()=>{ app.captionOptions.overwrite=true; };
  await app.buildTaggerForm();
  assert.deepEqual(plans.map(plan=>plan.options.overwrite),[false,true]);
  plans[1].resolve(planned());await nextTurn();
  plans[0].resolve(response({counts:{total:10},plan:{requests:10}}));await nextTurn();
  assert.equal(app.captionOverviewPlan.requests,3);
  assert.equal(plans.length,2);
});

test('failed restore plan retries once only while its workspace is still active',async()=>{
  for (const leave of [false,true]) {
    const {app,plans}=restoreFolder();
    await app.buildTaggerForm();
    if(leave) { app.currentRoute='tagger'; app.stopCaptionWorkspace(); }
    plans[0].reject(new Error('unavailable'));await nextTurn();
    assert.equal(plans.length,leave?1:2);
    if(!leave) { plans[1].resolve(planned());await nextTurn(); assert.equal(app.captionOverviewPlan.writes,3); }
    assert.equal(app.captionPlanError,'');
    assert.equal(app.captionPlanLoading,false);
  }
});

test('late overview/detail responses cannot overwrite a changed source or closed detail',async()=>{
  const {app,context}=harness();app.taggerSource={source_token:'a',total:1};const pending=deferred();context.fetch=()=>pending.promise;
  const load=app.refreshCaptionOverview();app.taggerSource={source_token:'b',total:1};pending.resolve(response({items:[{name:'wrong'}],counts:{outputs:1,missing_outputs:0}}));await load;
  assert.equal(app.captionOverviewItems.length,0);
  const detail=deferred();context.fetch=()=>detail.promise;const open=app.openCaptionDetail({index:0,name:'old'},null);app.closeCaptionDetail();detail.resolve(response({text:'late'}));await open;
  assert.equal(app.captionOverviewDetail,null);
});

test('preflight counts are refreshed before overwrite confirmation and a changed plan reconfirms',async()=>{
  const {app,context}=harness();app.taggerSource={source_token:'batch',total:10};app.captionOptions.overwrite=true;
  let submits=0,confirmation;app.refreshCaptionPlan=async()=>({plan:{overwrite_captions:4,overwrite_json:3,overwrite_references:2}});
  app.openConfirm=({onConfirm})=>{confirmation=onConfirm;};context.fetch=async()=>{submits++;return response({task_id:'new'});};
  await app.startApiTagger();assert.equal(submits,0);assert.equal(typeof confirmation,'function');
  await confirmation();assert.equal(submits,1);assert.equal(app.taggerTaskId,'new');
});

test('a changed source or request configuration invalidates an in-flight start plan',async()=>{
  for (const change of [
    app=>{app.taggerSource={source_token:'batch-b',total:3};},
    app=>{app.captionOptions.overwrite=true;},
    app=>{app.captionOptions.candidates.reverse();},
    app=>{app.taggerApiSettings.model='different-model';},
  ]) {
    const {app,context}=harness();const plan=deferred();let submits=0;
    app.taggerSource={source_token:'batch-a',total:3};
    context.fetch=async url=>{
      if(url.endsWith('/caption-plan')) return plan.promise;
      submits++;return response({task_id:'wrong'});
    };
    const start=app.startApiTagger();change(app);
    plan.resolve(response({counts:{total:3},plan:{requests:3,writes:3}}));await start;
    assert.equal(submits,0);assert.equal(app.taggerStarting,false);
  }
});

test('a submitted batch task stays in its original workspace when the response arrives after navigation',async()=>{
  const {app,context,storage}=harness();const created=deferred();let submitted;
  app.taggerSource={source_token:'batch-a',total:3};app.taggerSourcePath='dataset-a';
  app._taggerModeStates.folder={source:{source_token:'local-b',total:2},sourcePath:'dataset-b',taskId:'local-done'};
  app._taggerTasks['local-done']={status:'done',engine:'onnx'};
  context.fetch=async (url,init)=>{
    if(url.endsWith('/caption-plan')) return response({counts:{total:3},plan:{requests:3,writes:3}});
    if(url.endsWith('/active')) return response({task_id:null});
    submitted=JSON.parse(init.body);return created.promise;
  };
  const start=app.startApiTagger();await new Promise(resolve=>setImmediate(resolve));
  assert.equal(submitted.source_token,'batch-a');
  app.currentRoute='tagger';await app.buildTaggerForm();
  created.resolve(response({task_id:'batch-new'}));await start;
  assert.equal(app.taggerSource.source_token,'local-b');assert.equal(app.taggerTaskId,'local-done');
  assert.equal(app.captionBatchState().taskId,'batch-new');assert.equal(app.captionBatchRunning(),true);
  assert.equal(app.taggerTaskById('batch-new').engine,'api');
  assert.equal(storage.get('anima-ai-tagger-task-id'),'batch-new');
  assert.equal(storage.get('anima-tagger-task-id'),undefined);
});

test('preview uses synchronous API and cancellation keeps UI locked until server settles',async()=>{
  const {app,context}=harness();app.taggerSourceMode='api-single';app.captionTab='single';app.taggerSource={source_token:'upload',total:1};
  const pending=deferred(),settled=deferred();let sent;
  context.fetch=async(url,init)=>{
    if(url.endsWith('preview-state')) return response({active:false,tagger_busy:false});
    if(url.endsWith('preview-cancel')) return response({cancelling:true});
    if(url.endsWith('/preview')){sent=JSON.parse(init.body);return pending.promise;}
    throw new Error(url);
  };
  app.waitCaptionPreviewSettled=()=>settled.promise;
  const run=app.startCaptionPreview();await new Promise(resolve=>setImmediate(resolve));
  assert.equal(sent.source_token,'upload');assert.equal(app.captionPreviewBusy,true);assert.equal(app.taggerTaskId,null);
  await app.cancelCaptionPreview();assert.equal(app.captionPreviewStatus,'cancelling');
  await app.selectCaptionTab('batch');assert.equal(app.captionTab,'single');
  pending.resolve(response({candidates:{short:'discard'}}));await new Promise(resolve=>setImmediate(resolve));
  assert.equal(app.captionSingleResult,null);assert.equal(app.captionPreviewBusy,true);
  app.captionPreviewStatus='idle';settled.resolve();await run;
});

test('caption-workspace bounds polling, provides UUID fallback, and supports O(1) item image lookup', async () => {
  let stateCalls = 0;
  let cancelCalls = 0;
  const { window } = loadFrontend(['tagger/caption-workspace'], {
    window: { location: { protocol: 'http:', host: '192.168.1.10:12333', hostname: '192.168.1.10', pathname: '/' } },
    document: { baseURI: 'http://192.168.1.10:12333/' },
    URL,
    URLSearchParams,
    crypto: {},
    setTimeout: cb => { cb(); return 1; },
    fetch: async url => {
      if (String(url).includes('preview-state')) {
        stateCalls++;
        return { ok: false, status: 502, json: async () => { throw new Error('HTML error page'); } };
      }
      cancelCalls++;
      return { ok: false, status: 503, json: async () => { throw new Error('HTML error page'); } };
    },
  });
  const app = composeMixins(window.captionWorkspaceMixin, {
    captionPreviewRequestId: 'req-1',
    captionPreviewStatus: 'preparing',
    captionPreviewError: '',
    get captionPreviewBusy() { return this.captionPreviewStatus !== 'idle'; },
    get captionPreviewCancelling() { return this.captionPreviewStatus === 'cancelling'; },
    t: k => k,
    captionBatchState: () => ({ source: { source_token: 'tok' } }),
    captionOverviewItems: [{ index: 7, path: '/img.png', image_version: 'v2' }],
    captionOverviewDetail: null,
  });

  // Fallback ID works without crypto.randomUUID
  assert.match(app._captionPreviewId(), /^caption-[a-z0-9]+-[a-z0-9]+$/);

  // waitCaptionPreviewSettled exits after 8 consecutive errors and resets state
  await app.waitCaptionPreviewSettled();
  assert.equal(stateCalls, 8);
  assert.equal(app.captionPreviewStatus, 'idle');
  assert.equal(app.captionPreviewError, 'common.requestFailed');

  // cancelCaptionPreview exits after 8 consecutive errors instead of spinning forever
  app.captionPreviewStatus = 'preparing';
  await app.cancelCaptionPreview();
  assert.equal(cancelCalls, 8);

  // captionOverviewImage accepts item object directly AND numeric index
  const byItem = app.captionOverviewImage({ index: 9, path: '/direct.png', image_version: 'v9' });
  assert.match(byItem, /index=9/);
  assert.match(byItem, /identity=%2Fdirect\.png/);
  assert.match(byItem, /version=v9/);
  const byIndex = app.captionOverviewImage(7);
  assert.match(byIndex, /identity=%2Fimg\.png/);

  // Long-running preview stays active past 120s when API timeout is 600s, exiting after 630s
  let fakeNow = 0;
  let longPolls = 0;
  const { window: longWin } = loadFrontend(['tagger/caption-workspace'], {
    window: { location: { protocol: 'http:', host: '127.0.0.1:12333', hostname: '127.0.0.1', pathname: '/' } },
    document: { baseURI: 'http://127.0.0.1:12333/' },
    Date: { now: () => fakeNow },
    setTimeout: (cb, ms) => { fakeNow += ms; cb(); return 1; },
    fetch: async () => {
      longPolls++;
      return { ok: true, status: 200, json: async () => ({ status: 'success', data: { active: true, request_id: 'req-1' } }) };
    },
  });
  const longApp = composeMixins(longWin.captionWorkspaceMixin, {
    captionPreviewRequestId: 'req-1',
    captionPreviewStatus: 'preparing',
    captionPreviewError: '',
    taggerApiSettings: { timeout: 600 },
    get captionPreviewBusy() { return this.captionPreviewStatus !== 'idle'; },
    get captionPreviewCancelling() { return this.captionPreviewStatus === 'cancelling'; },
    t: k => k,
  });
  await longApp.waitCaptionPreviewSettled();
  assert.ok(longPolls > 150 && fakeNow >= 630000);
  assert.equal(longApp.captionPreviewStatus, 'idle');
  assert.equal(longApp.captionPreviewError, 'common.requestFailed');
});
