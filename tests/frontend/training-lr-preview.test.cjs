const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend } = require('./helpers.cjs');

function preview(profile, overrides = {}) {
  const { window } = loadFrontend('training/lr-preview');
  const app = {
    ...window.trainingLrPreviewMixin,
    t: key => key,
    _fieldOptionLabel: (_key, _value, fallback) => fallback,
    stepEstimate: { total_steps: 1000, gpu_processes: 1 },
    form: {
      model_train_type: profile,
      optimizer_type: 'AdamW',
      learning_rate: '2e-5',
      lr_scheduler: 'inverse_sqrt',
      lr_warmup_steps: 0,
      krea_training_duration_mode: 'steps',
      max_train_steps: 1000,
      ...overrides,
    },
  };
  return app._buildLrPreview();
}

for (const profile of ['anima-lora', 'krea2-lora']) {
  test(`${profile}: omitted or empty inverse sqrt timescale matches training without warmup`, () => {
    for (const fields of [{}, { lr_scheduler_timescale: '' }, { lr_scheduler_timescale: null }]) {
      const data = preview(profile, fields);
      assert.equal(data.unavailable, '');
      assert.equal(data.milestoneRates.at(-1), '1.907e-5');
    }
  });

  test(`${profile}: explicit inverse sqrt timescale preserves the short-run decay`, () => {
    const data = preview(profile, { lr_scheduler_timescale: 100 });
    assert.equal(data.unavailable, '');
    assert.equal(data.milestoneRates.at(-1), '6.03e-6');
  });

  test(`${profile}: empty inverse sqrt timescale follows absolute or fractional warmup`, () => {
    for (const warmup of [100, 0.1]) {
      const data = preview(profile, { lr_warmup_steps: warmup, lr_scheduler_timescale: '' });
      assert.equal(data.unavailable, '');
      assert.equal(data.milestoneRates.at(-1), '6.325e-6');
    }
  });
}
