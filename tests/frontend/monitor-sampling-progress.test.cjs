const { test } = require('node:test');
const assert = require('node:assert/strict');
const { loadGlobalFrontend } = require('./helpers.cjs');

global.document = { hidden: false, getElementById: () => null, querySelector: () => null };
loadGlobalFrontend(['shared/utils', 'monitor/metrics', 'monitor/core', 'monitor/logs', 'monitor/summary']);

function makeEl(attrs = {}) {
  const attributes = { ...attrs };
  const classes = new Set();
  return {
    hidden: false,
    textContent: '',
    style: {},
    classList: {
      toggle(name, force) {
        if (force) classes.add(name);
        else classes.delete(name);
      },
      contains(name) { return classes.has(name); },
    },
    getAttribute(key) { return Object.prototype.hasOwnProperty.call(attributes, key) ? attributes[key] : null; },
    setAttribute(key, value) { attributes[key] = String(value); },
  };
}

function makeSummaryRoot() {
  const ring = makeEl();
  const arc = makeEl();
  const text = makeEl();
  const num = makeEl();
  const inline = makeEl();
  inline.hidden = true;
  inline.querySelector = sel => ({
    '[data-sampling-ring]': ring,
    '[data-sampling-ring-arc]': arc,
    '[data-sampling-text]': text,
    '[data-sampling-num]': num,
  })[sel] || null;
  return {
    root: {
      querySelector: sel => (sel === '[data-sampling-inline]' ? inline : null),
    },
    inline, ring, arc, text, num,
  };
}

const dict = {
  samplingRunning: '正在采样',
  samplingRunningCount: '正在采样 {i}/{n}',
  samplingDecoding: '解码保存',
  samplingDecodingCount: '解码保存 {i}/{n}',
  samplingEncoding: '编码提示词',
  samplingQueued: '等待采样',
  samplingSteps: '{step}/{total} 步',
};

test('perf log parser ignores Denoising steps bars and keeps only training step speeds', () => {
  const app = Object.create(window.monitorMetricsMixin);
  const samples = app._parseMonitorPerfLogs([
    'steps:  10%|#---------| 100/1000 [01:40<10:00, 1.00s/it, avr_loss=0.145]',
    'Denoising steps:  40%|####------| 12/30 [00:02<00:03, 6.0it/s]',
    'steps:  10%|#---------| 101/1000 [01:41<09:59, 1.02s/it, avr_loss=0.144]',
  ], 10);
  assert.equal(samples.length, 2);
  assert.deepEqual(samples.map(s => s.step), [100, 101]);
  assert.deepEqual(samples.map(s => s.speed), ['1.00s/it', '1.02s/it']);
});

test('realtime task progress merges active sampling and clears it on null', () => {
  const app = Object.assign(Object.create(window.monitorCoreMixin), {
    currentRoute: 'monitor-dashboard',
    selectedRunDir: null,
    monitorData: { state: 'RUNNING', step: 50, sampling: null },
    _monitorProgressVersion: 0,
    scheduleRender() {},
    _observeMonitorClock() {},
  });

  app.handleRealtimeTaskProgress({
    data: {
      step: 50,
      sampling: { phase: 'sampling', image_index: 2, image_total: 4, step: 18, total_steps: 30 },
    },
  });
  assert.equal(app.monitorData.sampling.step, 18);
  assert.equal(app._monitorProgressVersion, 1);

  // Identical payload does not bump progress version
  app.handleRealtimeTaskProgress({
    data: {
      step: 50,
      sampling: { phase: 'sampling', image_index: 2, image_total: 4, step: 18, total_steps: 30 },
    },
  });
  assert.equal(app._monitorProgressVersion, 1);

  app.handleRealtimeTaskProgress({ data: { step: 50, sampling: null } });
  assert.equal(app.monitorData.sampling, null);
  assert.equal(app._monitorProgressVersion, 2);
});

test('inline sampling ring patches in place across denoising, decoding, and manual control phases', () => {
  const view = Object.assign(Object.create(window.monitorSummaryMixin), window.utilsMixin);
  const t = key => dict[key] || key;
  const { root, inline, ring, arc, text, num } = makeSummaryRoot();

  // Idle / no sampling -> hidden
  view._patchSummarySampling(root, { state: 'RUNNING', sampling: null }, null, true, false, false, t);
  assert.equal(inline.hidden, true);

  // Manual preview: background encoding -> queued -> live denoising -> decoding
  view._patchSummarySampling(
    root,
    { state: 'RUNNING', sampling: null },
    { command: { action: 'sample', status: 'pending', phase: 'encoding' } },
    true, false, false, t
  );
  assert.equal(inline.hidden, false);
  assert.equal(text.textContent, '编码提示词');
  assert.equal(num.hidden, true);
  assert.equal(ring.classList.contains('is-spin'), true);

  view._patchSummarySampling(
    root,
    { state: 'RUNNING', sampling: null },
    { command: { action: 'sample', status: 'pending', phase: 'queued' } },
    true, false, false, t
  );
  assert.equal(text.textContent, '等待采样');
  assert.equal(ring.classList.contains('is-spin'), true);

  // Live multi-image sampling overrides queued state and fills ring determinately
  view._patchSummarySampling(
    root,
    {
      state: 'RUNNING',
      sampling: { phase: 'sampling', image_index: 2, image_total: 4, step: 18, total_steps: 30 },
    },
    { command: { action: 'sample', status: 'pending', phase: 'queued' } },
    true, false, false, t
  );
  assert.equal(text.textContent, '正在采样 2/4');
  assert.equal(num.hidden, false);
  assert.equal(num.textContent, '18/30 步');
  assert.equal(ring.classList.contains('is-spin'), false);
  assert.ok(!text.textContent.includes('·'));
  const offset60 = Number(arc.getAttribute('stroke-dashoffset'));
  assert.ok(offset60 > 13 && offset60 < 15);

  // Decoding switches back to smooth spin without recreating DOM nodes
  view._patchSummarySampling(
    root,
    {
      state: 'RUNNING',
      sampling: { phase: 'decoding', image_index: 2, image_total: 4, step: 30, total_steps: 30 },
    },
    null, true, false, false, t
  );
  assert.equal(text.textContent, '解码保存 2/4');
  assert.equal(num.hidden, true);
  assert.equal(ring.classList.contains('is-spin'), true);
  assert.equal(inline.querySelector('[data-sampling-ring]'), ring);

  // Paused state hides the indicator
  view._patchSummarySampling(
    root,
    { state: 'RUNNING', sampling: { phase: 'sampling', image_index: 1, image_total: 1, step: 5, total_steps: 30 } },
    null, true, true, false, t
  );
  assert.equal(inline.hidden, true);
});

test('summary inline pill handles activity progress, non-fatal warning yielding, and non-destructive error classification', () => {
  const fullDict = {
    ...dict,
    activityCachingLatents: '缓存潜空间',
    activityBatches: '已处理 {n} 批',
    activitySavingCheckpoint: '正在保存模型权重',
    warnLastSampleFailed: '上次采样失败',
    logLineAt: '第 {n} 行',
    errSummaryOom: '显存不足 (OOM)',
    errSummaryDependency: '缺少运行依赖',
    errSummaryExitCode: '进程异常退出 ({code})',
  };
  const t = key => fullDict[key] || key;
  const view = Object.assign(Object.create(window.monitorSummaryMixin), window.utilsMixin, {
    _isActiveState: st => st === 'RUNNING' || st === 'CREATED',
    logErrorLine: 612,
    logErrorHeadline: '',
  });
  const { root, inline, ring, arc, text, num } = makeSummaryRoot();
  inline.dataset = {};
  inline.removeAttribute = () => {};

  // Determinate caching activity fills ring and shows count
  view._patchSummarySampling(
    root,
    { state: 'RUNNING', activity: { phase: 'caching_latents', current: 36, total: 48, percent: 75, unit: 'items' } },
    null, true, false, false, t
  );
  assert.equal(inline.hidden, false);
  assert.equal(text.textContent, '缓存潜空间');
  assert.equal(num.textContent, '36/48');
  assert.equal(ring.classList.contains('is-spin'), false);

  // Streaming generator cache without total uses spin ring + batch count
  view._patchSummarySampling(
    root,
    { state: 'RUNNING', activity: { phase: 'caching_latents', current: 12, total: null, percent: null, unit: 'batches' } },
    null, true, false, false, t
  );
  assert.equal(num.textContent, '已处理 12 批');
  assert.equal(ring.classList.contains('is-spin'), true);

  // Non-fatal warning appears when idle-stepping, and yields to active checkpoint save
  view._patchSummarySampling(
    root,
    { state: 'RUNNING', activity: null, sampling: null, non_fatal_warning: { kind: 'sample_failed', line: 688, detail: 'Preview failed' } },
    null, true, false, false, t
  );
  assert.equal(inline.classList.contains('is-warn'), true);
  assert.equal(inline.classList.contains('is-clickable'), true);
  assert.equal(text.textContent, '上次采样失败');
  assert.equal(num.textContent, '第 688 行');

  view._patchSummarySampling(
    root,
    {
      state: 'RUNNING',
      activity: { phase: 'saving_checkpoint', current: null, total: null, percent: null, unit: '' },
      non_fatal_warning: { kind: 'sample_failed', line: 688, detail: 'Preview failed' },
    },
    null, true, false, false, t
  );
  assert.equal(inline.classList.contains('is-warn'), false);
  assert.equal(text.textContent, '正在保存模型权重');

  // Failed state renders compact clickable error pill with friendly category
  view._patchSummarySampling(
    root,
    { state: 'FAILED', error_msg: 'torch.OutOfMemoryError: CUDA out of memory' },
    null, false, false, false, t
  );
  assert.equal(inline.classList.contains('is-error'), true);
  assert.equal(inline.classList.contains('is-clickable'), true);
  assert.equal(text.textContent, '显存不足 (OOM)');
  assert.equal(num.textContent, '第 612 行');

  assert.equal(view._classifySummaryError({ error_msg: 'ModuleNotFoundError: No module named flash_attn' }, false, t).label, '缺少运行依赖');
  assert.equal(view._classifySummaryError({ error_msg: 'Process exited with code 2' }, false, t).label, '进程异常退出 (2)');

  // logErrorHeadline must take precedence over generic "Traceback" / "exit code 1" wrappers
  view.logErrorHeadline = 'RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB';
  assert.equal(view._classifySummaryError({ error_msg: 'Traceback' }, false, t).label, '显存不足 (OOM)');
  assert.equal(view._classifySummaryError({ train_result: { error: 'exit code 1', exit_code: 1 } }, true, t).label, '显存不足 (OOM)');

  // Bare "exit code 1" without headline matches friendly exit code label
  view.logErrorHeadline = '';
  assert.equal(view._classifySummaryError({ train_result: { error: 'exit code 1', exit_code: 1 } }, true, t).label, '进程异常退出 (1)');

  // Specific dependency / NaN matchers take precedence over generic "not found" / "ValueError"
  fullDict.errSummaryNan = '训练发散 (NaN)';
  fullDict.errSummaryFileMissing = '文件或路径不存在';
  fullDict.errSummaryConfig = '配置参数冲突';
  view.logErrorHeadline = 'ImportError: libcublas.so.12: cannot open shared object file: No such file or directory';
  assert.equal(view._classifySummaryError({ error_msg: 'Traceback' }, false, t).label, '缺少运行依赖');
  view.logErrorHeadline = 'ValueError: Loss became NaN at step 120';
  assert.equal(view._classifySummaryError({ error_msg: 'Traceback' }, false, t).label, '训练发散 (NaN)');
});

test('openSummaryErrorLog local goto cancels stale tail fetch resync', async () => {
  let fetchCalled = 0;
  let rendered = 0;
  const view = Object.assign(
    Object.create(window.monitorSummaryMixin),
    window.monitorLogCoreMixin,
    {
      logTotal: 20,
      logFullOffset: 0,
      logFullLines: Array.from({ length: 20 }, (_, i) => `line ${i + 1}`),
      logLevel: 'all',
      logOnlyMatches: false,
      logAutoScroll: true,
      _logSliceRequestSeq: 1,
      _logFullNeedsResync: true,
      logFullLoading: true,
      logErrorLine: 15,
      isLogLiveMode: () => true,
      _clearCollapsedBurstOverridesForLine: () => {},
      _triggerLogJumpFlash: () => {},
      renderDashboard: () => { rendered += 1; },
      fetchLogSlice: async () => { fetchCalled += 1; },
      setMonitorTab: () => {},
    }
  );
  view.openSummaryErrorLog(15);
  await Promise.resolve();
  assert.equal(fetchCalled, 0);
  assert.equal(view._logSliceRequestSeq, 2);
  assert.equal(view._logFullNeedsResync, false);
  assert.equal(view.logFullLoading, false);
  assert.equal(view._logScrollTarget, 14);
  assert.equal(view.logAutoScroll, false);
  assert.ok(rendered >= 1);
});

test('_parseEpochProgress computes per-epoch steps and clamps truncated final epoch', () => {
  const view = Object.assign(Object.create(window.monitorSummaryMixin), { trainParams: [] });

  // Normal 2120 steps / 40 epochs = 53 steps per epoch; step 717 is epoch 14 step 28/53.
  const mid = view._parseEpochProgress({ epoch: '14/40', steps_per_epoch: 53 }, 2120, 717, false, 33.8);
  assert.equal(mid.currentEpoch, 14);
  assert.equal(mid.epochStep, 28);
  assert.equal(mid.epochTotal, 53);
  assert.equal(mid.stepsPerEpoch, 53);

  // Truncated final epoch (max_train_steps=200, 53 steps/epoch -> epoch 4 has 41 steps)
  const trunc = view._parseEpochProgress({ epoch: '4/4', steps_per_epoch: 53 }, 200, 180, false, 90);
  assert.equal(trunc.epochTotal, 41);
  assert.equal(trunc.epochStep, 21);

  // Completed run without explicit epoch resolves to totalEpochs instead of 0
  view.trainParams = [{ key: 'max_train_epochs', value: '40' }];
  const doneNoEpoch = view._parseEpochProgress({}, 0, 0, true, 100);
  assert.equal(doneNoEpoch.currentEpoch, 40);
  assert.equal(doneNoEpoch.totalEpochs, 40);
});
