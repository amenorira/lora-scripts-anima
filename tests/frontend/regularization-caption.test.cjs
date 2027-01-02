const test = require('node:test');
const assert = require('node:assert/strict');
const {loadFrontend, composeMixins, deferred, createMemoryStorage} = require('./helpers.cjs');

test('generation stops when named captions have no selected candidate', async () => {
  const {window} = loadFrontend('regularization/index', {window:{}});
  const messages = [], calls = [];
  const app = composeMixins(window.regularizationMixin, {
    regBusy:false, trainingActive:false, regTask:null,
    regPlan:{total:1, pending:1, candidate_selection_required:1},
    regScan:async()=>{}, regReportError:message=>messages.push(message),
    regT:key=>key, regStart:async()=>calls.push('start'), regAgain:async()=>calls.push('again'),
  });
  await app.regGenerate();
  assert.deepEqual(messages, ['candidateSelectionRequired']);
  assert.deepEqual(calls, []);
});

function restartHarness() {
  const {window} = loadFrontend(['shared/realtime', 'regularization/index'], {window:{},clearTimeout,clearInterval});
  return composeMixins(window.realtimeMixin, window.regularizationMixin, {
    currentRoute:'regularization', realtimeReady:true, realtimeState:'online',
    regTask:{task_id:'old-task',run_key:'reg_old',status:'running',updated_at:100}, regRunKey:'reg_old',
    realtimeUnsubscribe(){}, toast(){}, t:key=>key, regSyncTimer(){},
    resetRealtimeMonitorState(){}, resetRealtimeTrainingState(){}, resetRealtimeTaggerState(){}, resetRealtimeEnvironmentState(){},
    regRefreshRuns:async()=>{}, regLoadLogs:async()=>{}, regReportError:message=>assert.fail(message),
  });
}

test('failed restart reconciliation retains the run and retries HTTP on the next refresh', async () => {
  const app=restartHarness(), errors=[];
  app.regReportError=message=>errors.push(message);
  app.regRequest=async()=>{throw new Error('temporary disconnect');};
  app.resetRealtimeRegularizationState();
  await new Promise(resolve=>setImmediate(resolve));
  assert.equal(app.regRunning,true);
  assert.equal(app._regTaskNeedsSync,true);
  assert.equal(app._regRefreshing,false);
  assert.deepEqual(errors,['temporary disconnect']);
  app.regRequest=async()=>({task_id:'old-task',run_key:'reg_old',status:'finished',updated_at:200});
  await app.regRefreshTask();
  assert.equal(app.regRunning,false);
});

test('reconnect settles an active run without overwriting later result edits', () => {
  const app = restartHarness();
  const finished = {task_id:'old-task',run_key:'reg_old',status:'finished',updated_at:200,completed:2};
  const snapshot = {tasks: {tracked: [{task_id:'old-task', data:finished}]}};
  app.applyRealtimeRegularizationSnapshot(snapshot);
  assert.equal(app.regRunning, false);
  assert.equal(app.regTask.completed, 2);
  app.regApplyTask({...finished, completed:1, excluded:1});
  app.applyRealtimeRegularizationSnapshot(snapshot);
  assert.equal(app.regTask.completed, 1);
});

for (const eventFirst of [false, true]) {
  test(`cancel preserves terminal status with ${eventFirst ? 'an earlier event' : 'only the HTTP response'}`, async () => {
    const app = restartHarness(), pending = deferred(), unsubscribed = [];
    app._regTopic = 'task:old-task';
    app.realtimeUnsubscribe = topic => unsubscribed.push(topic);
    app.regRequest = path => {
      assert.equal(path, '/tasks/old-task/cancel');
      return pending.promise;
    };
    const stopping = app.regStop();
    const finished = { ...app.regTask, status: 'finished', updated_at: 200 };
    if (eventFirst) {
      app.handleRealtimeRegularizationEvent({ topic: 'task:old-task', type: 'task.status', payload: { data: finished } });
    }
    pending.resolve(eventFirst ? { task_id: 'old-task', status: 'stopping' } : finished);
    await stopping;
    assert.equal(app.regTask.status, 'finished');
    assert.equal(app.regRunning, false);
    assert.equal(app._regTopic, null);
    assert.deepEqual(unsubscribed, ['task:old-task']);
  });
}

test('terminal log refresh starts a fresh read while an older read is pending', async () => {
  for (const failed of [false, true]) {
    const pending = deferred();
    let calls = 0;
    const { window } = loadFrontend('regularization/index', { window: {} });
    const app = composeMixins(window.regularizationMixin, {
      regRunKey: 'reg_one', regLogs: [], regRequest: () => ++calls === 1 ? pending.promise : Promise.resolve(['final']),
    });
    const first = app.regLoadLogs(), terminal = app.regLoadLogs(true);
    await terminal;
    assert.equal(calls, 2);
    if (failed) pending.reject(new Error('temporary'));
    else pending.resolve(['old']);
    await first;
    assert.deepEqual(app.regLogs, ['final']);
  }
});

test('regularization numeric fields defer min clamping until commit', () => {
  const { window } = loadFrontend(['regularization/index'], {
    window: {},
    localStorage: createMemoryStorage(),
  });
  const app = composeMixins(window.regularizationMixin, {
    regRunning: false,
    regBusy: false,
    regDefaults: { width: 1024 },
    regSettings: { width: 1024 },
    _regFields: { width: { key: 'width', type: 'number', min: 256, max: 2048, step: 64 } },
    _regUndo: {},
    regChanged() {},
    regNormalizeModelSettings() {},
    _regLoaded: false,
  });

  app.regSetField('width', '5', { commit: false });
  assert.equal(app.regSettings.width, 5);
  app.regSetField('width', '51', { commit: false });
  assert.equal(app.regSettings.width, 51);
  app.regSetField('width', '512', { commit: false });
  assert.equal(app.regSettings.width, 512);
  app.regSetField('width', '5', { commit: true });
  assert.equal(app.regSettings.width, 256);
});

test('regularization picker target provides localized label and invalidates on value change', () => {
  const { window } = loadFrontend(['regularization/index'], { window: {}, localStorage: createMemoryStorage() });
  const app = composeMixins(window.regularizationMixin, {
    currentRoute: 'regularization',
    regRunning: false,
    regSettings: { source_dir: '/old' },
    t: k => `tr:${k}`,
    regSetField(k, v) { this.regSettings[k] = v; },
  });
  const target = app.regPickerTarget('source_dir');
  assert.equal(target.label, 'tr:regularization.source_dir');
  assert.equal(target.getValue(), '/old');
  assert.equal(target.isCurrent(), true);
  app.regSettings.source_dir = '/changed';
  assert.equal(target.isCurrent(), false);
  target.setValue('/picked');
  assert.equal(app.regSettings.source_dir, '/picked');
});

test('regularization settings restore enforces types, enums and rejects array or corrupt JSON', () => {
  const storage = createMemoryStorage();
  const { window } = loadFrontend(['shared/utils', 'regularization/index'], { window: {}, localStorage: storage });
  const initWith = raw => {
    storage.clear();
    storage.setItem('anima-reg-prompt-defaults-v1', '1');
    if (raw !== undefined) storage.setItem('anima-reg-settings', raw);
    const app = composeMixins(window.regularizationMixin, {
      regMetadata: {
        defaults: { model_type: 'anima', sampler: 'euler', caption_candidate: '', extra_positive: '', steps: 20 },
        fields: { model_type: { enum: ['anima', 'sdxl'] }, sampler: { enum: ['euler', 'euler_a'] } },
      },
      regSettings: {},
    });
    app.regInitSettings();
    return app.regSettings;
  };
  const valid = initWith('{"model_type":"sdxl","sampler":"euler_a","caption_candidate":"long","steps":28}');
  assert.deepEqual(
    { model_type: valid.model_type, sampler: valid.sampler, caption_candidate: valid.caption_candidate, steps: valid.steps },
    { model_type: 'sdxl', sampler: 'euler_a', caption_candidate: 'long', steps: 28 },
  );
  const badTypes = initWith('{"extra_positive":123,"steps":true,"unknown":"x"}');
  assert.equal(badTypes.extra_positive, 'masterpiece, best quality, score_7');
  assert.equal(badTypes.steps, 20);
  assert.equal('unknown' in badTypes, false);
  const emptyNumber = initWith('{"steps":""}');
  assert.equal(emptyNumber.steps, '');
  const badEnum = initWith('{"model_type":"invalid","sampler":"bad","caption_candidate":"nope"}');
  assert.equal(badEnum.model_type, 'anima');
  assert.equal(badEnum.sampler, 'euler');
  assert.equal(badEnum.caption_candidate, '');
  const arrayJson = initWith('["not","an","object"]');
  assert.equal(arrayJson.model_type, 'anima');
  assert.equal(arrayJson.sampler, 'euler');
  const corrupt = initWith('{broken json');
  assert.equal(corrupt.model_type, 'anima');
  assert.equal(corrupt.sampler, 'euler');
});
