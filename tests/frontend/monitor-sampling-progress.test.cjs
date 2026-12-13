const { test } = require('node:test');
const assert = require('node:assert/strict');
const { loadGlobalFrontend } = require('./helpers.cjs');

global.document = { hidden: false, getElementById: () => null, querySelector: () => null };
loadGlobalFrontend(['shared/utils', 'monitor/metrics', 'monitor/core', 'monitor/summary']);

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
