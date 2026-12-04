const test = require('node:test');
const assert = require('node:assert/strict');
const { makeLoraResizeHarness } = require('./lora-resize-helpers.cjs');
const { deferred } = require('./helpers.cjs');

test('fast model switch ignores late inspect and late analysis responses from previous model', async () => {
  const inspectA = deferred();
  const analysisA = deferred();
  const { app } = makeLoraResizeHarness({
    fetchImpl: async url => {
      if (url.includes('/inspect')) return inspectA.promise;
      if (url.includes('/analysis/ana-a')) return analysisA.promise;
      return { ok: true, status: 200, json: async () => ({ status: 'success', data: {} }) };
    },
  });

  app.loraResizeSettings.model = './output/A.safetensors';
  const inspectPromise = app.loraResizeInspectModel({ quiet: true });
  const loadAnaPromise = app.loraResizeLoadAnalysis('ana-a');

  // User quickly switches to model B while A's inspect & analysis are still in flight
  app.loraResizeSetField('model', './output/B.safetensors');
  assert.equal(app.loraResizeSettings.model, './output/B.safetensors');
  assert.equal(app.loraResizeInspecting, false);

  inspectA.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      status: 'success',
      data: { model_path: './output/A.safetensors', filename: 'A.safetensors', total_layers: 4 },
    }),
  });
  analysisA.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      status: 'success',
      data: { analysis_id: 'ana-a', model_path: './output/A.safetensors', layers: [] },
    }),
  });
  await Promise.all([inspectPromise, loadAnaPromise]);

  assert.equal(app.loraResizeSettings.model, './output/B.safetensors');
  assert.equal(app.loraResizeInspect, null);
  assert.equal(app.loraResizeAnalysis, null);
});

test('overwrite confirm dialog displays server-confirmed save_to path from 409 response', async () => {
  const { app, confirms } = makeLoraResizeHarness({
    fetchImpl: async () => ({
      ok: false,
      status: 409,
      json: async () => ({
        status: 'fail',
        message: 'Target file already exists',
        data: {
          errorCode: 'loraResizeTargetExists',
          save_to: './output/server_authoritative_ratio20_max32.safetensors',
        },
      }),
    }),
  });
  app.t = key => (key === 'loraResize.overwriteConfirmMessage' ? 'EXISTS:{path}' : key);
  app.loraResizeSettings.model = './output/A.safetensors';
  app.loraResizeSettings.dynamic_method = 'sv_ratio';
  app.loraResizeSettings.dynamic_param = 20;
  app.loraResizeSettings.new_rank = 32;

  await app.loraResizeExecute(false);
  assert.equal(confirms.length, 1);
  assert.equal(confirms[0].message, 'EXISTS:./output/server_authoritative_ratio20_max32.safetensors');
});

test('realtime drop starts fallback polling and returning after background completion keeps result', async () => {
  let latestServerTask = null;
  const { app, timers } = makeLoraResizeHarness({
    realtimeState: 'online',
    realtimeReady: true,
    fetchImpl: async url => {
      if (url.includes('/defaults')) {
        return { ok: true, status: 200, json: async () => ({ status: 'success', data: { cuda_available: false, devices: [{ id: 'cpu', label: 'CPU' }] } }) };
      }
      if (url.endsWith('/task')) {
        return { ok: true, status: 200, json: async () => ({ status: 'success', data: latestServerTask }) };
      }
      return { ok: true, status: 200, json: async () => ({ status: 'success', data: {} }) };
    },
  });

  // 1. Task starts while WS is online -> no fallback interval timer yet
  app.loraResizeApplyTask({
    task_id: 'exec-1',
    task_type: 'execute',
    status: 'running',
    model_path: './output/A.safetensors',
    progress: { current: 1, total: 10, percent: 10, current_layer: 'layer_0' },
    logs: ['Starting'],
    updated_at: 100,
  });
  assert.equal(app._loraResizeTimer, null);

  // 2. WebSocket drops mid-task -> _setRealtimeState('degraded') starts polling timer immediately
  app.realtimeReady = false;
  app._setRealtimeState('degraded');
  assert.ok(app._loraResizeTimer !== null, 'fallback polling timer should start on WS drop');
  assert.equal(timers.get(app._loraResizeTimer)?.type, 'interval');

  // 3. User leaves LoRA Resize workspace while task finishes in background
  app.stopLoraResizeWorkspace();
  assert.equal(app._loraResizeTimer, null);
  latestServerTask = {
    task_id: 'exec-1',
    task_type: 'execute',
    status: 'done',
    model_path: './output/A.safetensors',
    progress: { current: 10, total: 10, percent: 100, current_layer: '' },
    logs: ['Starting', 'Completed'],
    result: { save_to: './output/A_r8.safetensors', output_size_bytes: 12345 },
    updated_at: 200,
  };

  // 4. User returns -> buildLoraResizeForm restores completed result, logs, and task_id
  app.currentRoute = 'lora-resize';
  await app.buildLoraResizeForm();
  assert.equal(app.loraResizeTask?.task_id, 'exec-1');
  assert.equal(app.loraResizeTask?.status, 'done');
  assert.equal(app.loraResizeTask?.result?.save_to, './output/A_r8.safetensors');
  assert.deepEqual(app.loraResizeLogs, ['Starting', 'Completed']);
});

test('inspect canonicalizing an absolute path does not discard a concurrent analyze response', async () => {
  const inspectDef = deferred();
  const analyzeDef = deferred();
  const { app } = makeLoraResizeHarness({
    fetchImpl: async url => {
      if (url.includes('/inspect')) return inspectDef.promise;
      if (url.includes('/analyze')) return analyzeDef.promise;
      return { ok: true, status: 200, json: async () => ({ status: 'success', data: {} }) };
    },
  });

  // User pastes absolute Windows path and immediately triggers analyze while inspect is in flight
  app.loraResizeSetField('model', 'C:\\repo\\output\\A.safetensors');
  const inspectPromise = app.loraResizeInspectModel({ quiet: true });
  const analyzePromise = app.loraResizeAnalyze();

  // Inspect resolves first and canonicalizes model path to relative display path
  inspectDef.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      status: 'success',
      data: { model_path: './output/A.safetensors', filename: 'A.safetensors', total_layers: 2 },
    }),
  });
  await inspectPromise;
  assert.equal(app.loraResizeSettings.model, './output/A.safetensors');

  // Analyze resolves after path canonicalization -> must still apply analysis instead of dropping it
  analyzeDef.resolve({
    ok: true,
    status: 200,
    json: async () => ({
      status: 'success',
      data: {
        cached: true,
        analysis_id: 'ana-abs',
        analysis: {
          analysis_id: 'ana-abs',
          model_path: './output/A.safetensors',
          total_layers: 1,
          layers: [{ name: 'layer_0', kind: 'linear', old_rank: 8, singular_values: [2, 1] }],
        },
      },
    }),
  });
  await analyzePromise;
  assert.equal(app.loraResizeAnalysis?.analysis_id, 'ana-abs');
});

test('returning after another client completes a newer task restores this session own task result', async () => {
  const ownTask = {
    task_id: 'exec-tab1',
    task_type: 'execute',
    status: 'done',
    model_path: './output/A.safetensors',
    progress: { current: 4, total: 4, percent: 100, current_layer: '' },
    logs: ['Tab1 done'],
    result: { save_to: './output/A_r8.safetensors', output_size_bytes: 2048 },
    updated_at: 100,
  };
  const otherClientTask = {
    task_id: 'exec-tab2',
    task_type: 'execute',
    status: 'done',
    model_path: './output/B.safetensors',
    progress: { current: 4, total: 4, percent: 100, current_layer: '' },
    logs: ['Tab2 done'],
    result: { save_to: './output/B_r4.safetensors', output_size_bytes: 1024 },
    updated_at: 200,
  };
  let ownTaskEvicted = false;
  const { app } = makeLoraResizeHarness({
    fetchImpl: async url => {
      if (url.includes('/defaults')) {
        return { ok: true, status: 200, json: async () => ({ status: 'success', data: { cuda_available: false, devices: [{ id: 'cpu', label: 'CPU' }] } }) };
      }
      if (url.endsWith('/task')) {
        return { ok: true, status: 200, json: async () => ({ status: 'success', data: otherClientTask }) };
      }
      if (url.includes('/tasks/exec-tab1')) {
        if (ownTaskEvicted) {
          return { ok: false, status: 404, json: async () => ({ status: 'fail', data: { errorCode: 'loraResizeTaskNotFound' } }) };
        }
        return { ok: true, status: 200, json: async () => ({ status: 'success', data: ownTask }) };
      }
      return { ok: true, status: 200, json: async () => ({ status: 'success', data: {} }) };
    },
  });

  // Tab 1 tracks its own completed task, leaves, and returns after Tab 2 completed a newer task
  app.loraResizeApplyTask(ownTask);
  app.stopLoraResizeWorkspace();
  app.currentRoute = 'lora-resize';
  await app.buildLoraResizeForm();

  assert.equal(app.loraResizeTask?.task_id, 'exec-tab1');
  assert.equal(app.loraResizeTask?.result?.save_to, './output/A_r8.safetensors');
  assert.deepEqual(app.loraResizeLogs, ['Tab1 done']);

  // Once own task is evicted (404), returning clears stale state cleanly
  ownTaskEvicted = true;
  app.stopLoraResizeWorkspace();
  app.currentRoute = 'lora-resize';
  await app.buildLoraResizeForm();
  assert.equal(app.loraResizeTask, null);
  assert.deepEqual([...app.loraResizeLogs], []);
});

test('failed task error_code localizes toast and log error; workspace log entries are idempotent', () => {
  const { app, toasts } = makeLoraResizeHarness();
  app.localizeApiError = (res, fallback) => (res?.error_code ? `LOCALIZED:${res.error_code}` : (res?.message || fallback));

  app.loraResizeApplyTask({
    task_id: 't-fail',
    task_type: 'execute',
    status: 'running',
    progress: { current: 1, total: 4, percent: 25, current_layer: 'l0' },
    logs: ['line A', 'line A'],
    updated_at: 10,
  });
  app.loraResizeApplyTask({
    task_id: 't-fail',
    task_type: 'execute',
    status: 'failed',
    error: 'raw backend error',
    error_code: 'loraResizeTargetExists',
    progress: { current: 1, total: 4, percent: 25, current_layer: 'l0' },
    logs: ['line A', 'line A'],
    updated_at: 20,
  });

  assert.equal(toasts[toasts.length - 1].msg, 'LOCALIZED:loraResizeTargetExists');
  const logView = app.loraResizeWorkspaceLog();
  assert.equal(logView.error, 'LOCALIZED:loraResizeTargetExists');
  const firstPass = logView.entries().map(e => e.key);
  const secondPass = logView.entries().map(e => e.key);
  assert.deepEqual(firstPass, secondPass);
});

test('restoring a running task from another model switches model cleanly and isolates mismatched analysis', async () => {
  const inspectCalls = [];
  const fetchImpl = async (url, init) => {
    const s = String(url);
    if (s.includes('/api/lora-resize/defaults')) {
      return { ok: true, status: 200, json: async () => ({ status: 'success', data: { devices: ['cpu'], default_device: 'cpu', cuda_available: false, can_reveal: true } }) };
    }
    if (s.includes('/api/lora-resize/task')) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          status: 'success',
          data: {
            task_id: 'task-b',
            task_type: 'analyze',
            status: 'running',
            model_path: './output/B.pt',
            resolved_path: 'D:/repo/output/B.pt',
            progress: { current: 1, total: 4, percent: 25, current_layer: 'l0' },
            logs: [],
            updated_at: 100,
          },
        }),
      };
    }
    if (s.includes('/api/lora-resize/inspect')) {
      const body = JSON.parse(init?.body || '{}');
      inspectCalls.push(body.model_path);
      return {
        ok: true,
        status: 200,
        json: async () => ({
          status: 'success',
          data: { model_path: body.model_path, resolved_path: 'D:/repo/output/B.pt', filename: 'B.pt', total_layers: 1 },
        }),
      };
    }
    return { ok: true, status: 200, json: async () => ({ status: 'success', data: {} }) };
  };

  const { app } = makeLoraResizeHarness({ fetchImpl });
  app._loraResizeLoaded = true;
  app.loraResizeSettings.model = './output/A.pt';
  app.loraResizeInspect = { model_path: './output/A.pt', resolved_path: 'D:/repo/output/A.pt', filename: 'A.pt', total_layers: 1 };
  app.loraResizeSetAnalysis({
    analysis_id: 'ana-a',
    model_path: './output/A.pt',
    resolved_path: 'D:/repo/output/A.pt',
    svd_method: 'qr',
    layers: [{ name: 'l0', kind: 'linear', module_group: 'mlp', old_rank: 4, in_dim: 16, out_dim: 16, param_count_per_rank: 32, singular_values: [4, 3, 2, 1] }],
  });

  await app.buildLoraResizeForm();

  // Must switch cleanly to B and drop A's inspect/analysis instead of mixing A + B
  assert.equal(app.loraResizeSettings.model, './output/B.pt');
  assert.equal(app.loraResizeAnalysis, null);
  assert.deepEqual(inspectCalls, ['./output/B.pt']);

  // Direct cross-model analysis injection must be rejected and marked stale
  app.loraResizeSettings.model = './output/A.pt';
  app.loraResizeInspect = { model_path: './output/A.pt', resolved_path: 'D:/repo/output/A.pt', filename: 'A.pt', total_layers: 1 };
  app.loraResizeSetAnalysis({
    analysis_id: 'ana-b',
    model_path: './output/B.pt',
    resolved_path: 'D:/repo/output/B.pt',
    svd_method: 'qr',
    layers: [{ name: 'l0', kind: 'linear', module_group: 'mlp', old_rank: 4, in_dim: 16, out_dim: 16, param_count_per_rank: 32, singular_values: [4, 3, 2, 1] }],
  });
  assert.equal(app.loraResizeAnalysis, null);

  // Even if manually forced into state, stale flag is true and simulation refuses to run
  app.loraResizeAnalysis = {
    analysis_id: 'ana-b',
    model_path: './output/B.pt',
    resolved_path: 'D:/repo/output/B.pt',
    svd_method: 'qr',
    layers: [{ name: 'l0', kind: 'linear', module_group: 'mlp', old_rank: 4, in_dim: 16, out_dim: 16, param_count_per_rank: 32, singular_values: [4, 3, 2, 1] }],
  };
  assert.equal(app.loraResizeAnalysisStale, true);
  assert.equal(app.loraResizeSimulation, null);

  // Absolute path vs logical path equivalence via resolved_path must match
  app.loraResizeSettings.model = 'D:\\repo\\output\\A.pt';
  app.loraResizeInspect = null;
  app.loraResizeAnalysis = null;
  app.loraResizeSetAnalysis({
    analysis_id: 'ana-a2',
    model_path: './output/A.pt',
    resolved_path: 'D:/repo/output/A.pt',
    svd_method: 'qr',
    layers: [{ name: 'l0', kind: 'linear', module_group: 'mlp', old_rank: 4, in_dim: 16, out_dim: 16, param_count_per_rank: 32, singular_values: [4, 3, 2, 1] }],
  });
  assert.equal(app.loraResizeAnalysis?.analysis_id, 'ana-a2');
  assert.equal(app.loraResizeAnalysisStale, false);
  assert.ok(app.loraResizeSimulation);

  // Case-sensitive POSIX / logical paths (e.g. Linux A.pt vs a.pt) must NOT match each other
  app.loraResizeSettings.model = './output/A.pt';
  app.loraResizeInspect = { model_path: './output/A.pt', resolved_path: '/workspace/output/A.pt', filename: 'A.pt', total_layers: 1 };
  app.loraResizeAnalysis = null;
  const acceptedLower = app.loraResizeSetAnalysis({
    analysis_id: 'ana-lower',
    model_path: './output/a.pt',
    resolved_path: '/workspace/output/a.pt',
    svd_method: 'qr',
    layers: [{ name: 'l0', kind: 'linear', module_group: 'mlp', old_rank: 4, in_dim: 16, out_dim: 16, param_count_per_rank: 32, singular_values: [4, 3, 2, 1] }],
  });
  assert.equal(acceptedLower, false);
  assert.equal(app.loraResizeAnalysis, null);
  app.loraResizeAnalysis = {
    analysis_id: 'ana-lower',
    model_path: './output/a.pt',
    resolved_path: '/workspace/output/a.pt',
    svd_method: 'qr',
    layers: [{ name: 'l0', kind: 'linear', module_group: 'mlp', old_rank: 4, in_dim: 16, out_dim: 16, param_count_per_rank: 32, singular_values: [4, 3, 2, 1] }],
  };
  assert.equal(app.loraResizeAnalysisStale, true);
  assert.equal(app.loraResizeSimulation, null);

  // loraResizeIsSameAsSource must preserve POSIX case sensitivity while matching identical / Windows paths
  app.loraResizeSettings.output_dir = './output';
  app.loraResizeSettings.output_filename = 'a.pt';
  assert.equal(app.loraResizeIsSameAsSource(), false);
  app.loraResizeSettings.output_filename = 'A.pt';
  assert.equal(app.loraResizeIsSameAsSource(), true);
  app.loraResizeInspect = null;
  app.loraResizeSettings.model = 'D:\\output\\A.pt';
  app.loraResizeSettings.output_dir = 'd:/output';
  app.loraResizeSettings.output_filename = 'a.pt';
  assert.equal(app.loraResizeIsSameAsSource(), true);
});

test('cached analysis succeeds when user submits an un-normalized alias path before inspect completes', async () => {
  const fetchImpl = async url => {
    if (String(url).includes('/api/lora-resize/analyze')) {
      return {
        ok: true,
        status: 200,
        json: async () => ({
          status: 'success',
          data: {
            task_id: null,
            analysis_id: 'ana-cached',
            status: 'done',
            cached: true,
            analysis: {
              analysis_id: 'ana-cached',
              model_path: './output/A.pt',
              resolved_path: '/workspace/output/A.pt',
              svd_method: 'qr',
              layers: [{ name: 'l0', kind: 'linear', module_group: 'mlp', old_rank: 4, in_dim: 16, out_dim: 16, param_count_per_rank: 32, singular_values: [4, 3, 2, 1] }],
            },
          },
        }),
      };
    }
    return { ok: true, status: 200, json: async () => ({ status: 'success', data: {} }) };
  };

  const { app, toasts } = makeLoraResizeHarness({ fetchImpl });
  app.loraResizeSettings.model = './output/sub/../A.pt';
  app.loraResizeInspect = null;

  await app.loraResizeAnalyze();

  assert.equal(app.loraResizeSettings.model, './output/A.pt');
  assert.equal(app.loraResizeAnalysis?.analysis_id, 'ana-cached');
  assert.equal(app.loraResizeAnalysisStale, false);
  assert.ok(app.loraResizeSimulation);
  assert.equal(toasts[toasts.length - 1]?.msg, 'loraResize.analyzeCached');
});

const runningResize = { task_id: 'resize', task_type: 'execute', status: 'running', updated_at: 1 };
const truncatedResize = { ...runningResize, status: 'done', updated_at: 2, realtime_truncated: true };
const completeResize = {
  ...runningResize, status: 'done', updated_at: 2,
  logs: Array.from({ length: 150 }, (_, i) => 'layer_' + i),
  result: { save_to: './output/A_r8.safetensors' },
};

function sendTruncatedResult(app) {
  app.handleRealtimeLoraResizeEvent({
    topic: 'task:resize', type: 'task.status', payload: { data: truncatedResize },
  });
}

test('truncated WS and reconnect results restore logs and file once', async () => {
  for (const reconnect of [false, true]) {
    const { app, toasts } = makeLoraResizeHarness();
    const requests = [];
    app.loraResizeRequest = async path => { requests.push(path); return completeResize; };
    app.loraResizeApplyTask(runningResize);
    if (reconnect) {
      const data = { ...truncatedResize, logs: completeResize.logs.slice(-100), result: completeResize.result };
      app.applyRealtimeLoraResizeSnapshot({ tasks: { tracked: [{ task_id: data.task_id, data }] } });
    } else {
      sendTruncatedResult(app);
    }
    await new Promise(setImmediate);
    assert.deepEqual(requests, ['/tasks/resize?include_analysis=false']);
    assert.equal(app.loraResizeLogs.length, 150);
    assert.equal(app.loraResizeTask.result.save_to, completeResize.result.save_to);
    assert.equal(app.loraResizeTask.realtime_truncated, false);
    assert.equal(app._loraResizeTimer, null);
    assert.equal(toasts.filter(t => t.msg === 'loraResize.executeDone').length, 1);
  }
});

test('a concurrent detail request only needs a follow-up if it returns stale progress', async () => {
  for (const firstResult of [completeResize, runningResize]) {
    const { app, timers } = makeLoraResizeHarness();
    const first = deferred();
    let calls = 0;
    app.loraResizeRequest = () => ++calls === 1 ? first.promise : Promise.resolve(completeResize);
    app.loraResizeApplyTask(runningResize);
    const pending = app.loraResizeRefreshTask();
    sendTruncatedResult(app);
    first.resolve(firstResult);
    await pending;
    assert.equal(calls, 1);
    if (firstResult === runningResize) {
      timers.get(app._loraResizeTimer).fn();
      await new Promise(setImmediate);
      assert.equal(calls, 2);
    }
    assert.equal(app.loraResizeLogs.length, 150);
    assert.equal(app._loraResizeTimer, null);
  }
});

test('detail recovery retries transient failures, stops at three attempts and never retries 404', async () => {
  for (const status of [503, 404, 500]) {
    const { app, timers, toasts } = makeLoraResizeHarness();
    let calls = 0;
    app.loraResizeRequest = async () => {
      if (++calls === 2 && status === 503) return completeResize;
      throw Object.assign(new Error('unavailable'), { status });
    };
    app.loraResizeApplyTask(runningResize);
    sendTruncatedResult(app);
    await new Promise(setImmediate);
    for (let i = 0; i < 4 && app._loraResizeTimer; i++) {
      timers.get(app._loraResizeTimer).fn();
      await new Promise(setImmediate);
    }
    assert.equal(app._loraResizeTimer, null);
    assert.equal(calls, status === 404 ? 1 : status === 503 ? 2 : 3);
    if (status === 404) assert.equal(app.loraResizeTask, null);
    if (status === 503) assert.equal(app.loraResizeLogs.length, 150);
    assert.equal(toasts.filter(t => t.tone === 'error').length, status === 500 ? 1 : 0);
  }
});

test('late detail response cannot replace a newer task or block its refresh', async () => {
  const { app } = makeLoraResizeHarness();
  const old = deferred();
  const next = { ...runningResize, task_id: 'next', logs: ['new task'] };
  app.loraResizeRequest = path => path.includes('/next?') ? Promise.resolve(next) : old.promise;
  app.loraResizeApplyTask(runningResize);
  sendTruncatedResult(app);
  app.loraResizeApplyTask({ ...next, logs: [] });
  await app.loraResizeRefreshTask();
  old.resolve(completeResize);
  await new Promise(setImmediate);
  assert.equal(app.loraResizeTask.task_id, 'next');
  assert.deepEqual([...app.loraResizeLogs], ['new task']);
  assert.equal(app._loraResizeTimer, null);
});
