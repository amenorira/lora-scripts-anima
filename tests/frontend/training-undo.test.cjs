const test = require('node:test');
const assert = require('node:assert/strict');
const { TRAINING_CORE_SCRIPTS, loadFrontend, trainingFieldSections } = require('./helpers.cjs');

function application() {
  const context = loadFrontend(['shared/utils', 'app/config', ...TRAINING_CORE_SCRIPTS], {
    window: { TRAIN_SECTIONS: trainingFieldSections(), t: key => key },
    document: { getElementById: () => null, querySelectorAll: () => [] },
    btoa, TextEncoder, clearTimeout,
  });
  const app = Object.assign({}, context.window.utilsMixin, context.window.trainingCoreMixin, {
    t: key => key, toast() {}, $nextTick: callback => callback(),
    _persistProfileFieldSources() {}, _persistProfileDrafts() {},
    updateToml() {}, updateTomlDebounced() {},
  });
  app.formDefaults = app._buildFormDefaults('anima-lora');
  app.form = { ...app.formDefaults, learning_rate: 0.0001, train_batch_size: 1, subset_timestep_offsets: {} };
  app._activeTrainType = 'anima-lora';
  app.currentRoute = 'train-basic';
  app.formHistory = [{ ...app.form }];
  app.formHistoryIdx = 0;
  return app;
}

test('quick naming replaces the whole name in one undoable step', () => {
  const app = application();
  Object.assign(app.form, {
    output_name: 'alice_style_v2', train_data_dir: 'D:/datasets/bob',
    optimizer_type: 'AdamW8bit', network_module: 'networks.lora_anima', network_dim: 32,
  });
  app.formHistory = [{ ...app.form }];
  app.scheduleOutputPathInfo = () => {};
  app.applySuggestedOutputName();
  assert.equal(app.form.output_name, 'bob_adamw8bit_dim32');
  app.applySuggestedOutputName();
  app.undoField('output_name');
  assert.equal(app.form.output_name, 'alice_style_v2');
  assert.equal(app.form.train_data_dir, 'D:/datasets/bob');
});

test('field undo preserves other controls, supports repeated undo and branches after editing', () => {
  const app = application();
  app.setField('learning_rate', 0.0002);
  app.setField('train_batch_size', 2);
  app.setField('learning_rate', 0.0003);
  app.undoField('learning_rate');
  assert.equal(Number(app.form.learning_rate), 0.0002);
  app.undoField('learning_rate');
  assert.equal(Number(app.form.learning_rate), 0.0001);
  assert.equal(app.form.train_batch_size, 2);
  app.undoField('train_batch_size');
  assert.equal(app.form.train_batch_size, 1);

  app.setField('train_batch_size', 4);
  app.setField('learning_rate', 0.0004);
  app.undoField('learning_rate');
  assert.equal(Number(app.form.learning_rate), 0.0001);
  app.undoField('learning_rate');
  assert.equal(Number(app.form.learning_rate), 0.0001, 'Consumed values must not reappear');
  app.undoField('train_batch_size');
  assert.equal(app.form.train_batch_size, 1);
});

test('a toggled input undoes its text and enabled state together without consuming another field', () => {
  const app = application();
  app.form.quality_prompts = 'original';
  app.form.enable_quality_prompts = false;
  app.formHistory = [{ ...app.form }];
  app.setField('quality_prompts', 'edited');
  app.setField('enable_quality_prompts', true);
  app.setField('train_batch_size', 3);
  app.undoField('quality_prompts');
  assert.equal(app.form.quality_prompts, 'edited');
  assert.equal(app.form.enable_quality_prompts, false);
  app.undoField('quality_prompts');
  assert.equal(app.form.quality_prompts, 'original');
  assert.equal(app.form.enable_quality_prompts, false);
  app.undoField('train_batch_size');
  assert.equal(app.form.train_batch_size, 1);
});

test('subset offsets and ordinary fields have independent undo histories and refresh the open preview', () => {
  const app = application();
  let previews = 0;
  app.timestepPreviewOpen = true;
  app.refreshTimestepPreview = () => previews++;
  app.setSubsetTimestepOffset('portraits', 0.2);
  app.setSubsetTimestepOffset('landscapes', 0.3);
  app.setField('train_batch_size', 2);
  app.setSubsetTimestepOffset('portraits', 0.4);
  app.undoSubsetTimestepOffset('portraits');
  assert.equal(app.subsetTimestepOffsetValue('portraits'), 0.2);
  app.undoSubsetTimestepOffset('landscapes');
  assert.equal(app.subsetTimestepOffsetValue('landscapes'), '');
  app.undoField('train_batch_size');
  assert.equal(app.form.train_batch_size, 1);
  app.undoSubsetTimestepOffset('portraits');
  assert.equal(app.subsetTimestepOffsetValue('portraits'), '');
  app.setSubsetTimestepOffset('portraits', 0.5);
  app.undoSubsetTimestepOffset('portraits');
  assert.equal(app.subsetTimestepOffsetValue('portraits'), '');
  assert.equal(previews, 8);
});

test('optimizer undo still restores the optimizer draft and limited history remains usable', () => {
  const app = application();
  app.setField('learning_rate', 0.0007);
  const optimizer = app.form.optimizer_type;
  app.setField('optimizer_type', optimizer === 'AdamW' ? 'AdamW8bit' : 'AdamW');
  app.undoField('optimizer_type');
  assert.equal(app.form.optimizer_type, optimizer);
  assert.equal(Number(app.form.learning_rate), 0.0007);
  for (let size = 2; size <= 65; size++) app.setField('train_batch_size', size);
  assert.equal(app.formHistory.length, 50);
  app.undoField('train_batch_size');
  app.undoField('train_batch_size');
  assert.equal(app.form.train_batch_size, 63);
});

test('editing and undo refresh only the affected open preview without adding undo records', () => {
  for (const open of [true, false]) {
    const app = application();
    const calls = { lr: [], timestep: [] };
    const originalScale = app.form.sigmoid_scale;
    app.lrPreviewOpen = app.timestepPreviewOpen = open;
    app.refreshLrPreview = () => calls.lr.push(app.form.learning_rate);
    app.refreshTimestepPreview = () => calls.timestep.push(app.form.sigmoid_scale);
    app.setField('learning_rate', 0.0008);
    app.setField('sigmoid_scale', Number(originalScale) + 1);
    const historyLength = app.formHistory.length;
    const historyIndex = app.formHistoryIdx;

    app.undoField('learning_rate');
    app.undoField('sigmoid_scale');
    assert.equal(app.formHistory.length, historyLength);
    assert.equal(app.formHistoryIdx, historyIndex);
    assert.deepEqual(calls.lr.map(Number), open ? [0.0008, 0.0001] : []);
    assert.deepEqual(calls.timestep.map(Number), open ? [Number(originalScale) + 1, Number(originalScale)] : []);

    app.setField('train_batch_size', 2);
    app.undoField('train_batch_size');
    assert.equal(calls.lr.length, open ? 2 : 0, 'Unrelated edits must not redraw LR previews');
    assert.equal(calls.timestep.length, open ? 2 : 0, 'Unrelated edits must not redraw timestep previews');
  }
});

test('undoField rejects locked fields, skips phantom lock snapshots, and unlocks when undoing trigger field', () => {
  const app = application();
  const emosens = 'vendor.emo_optimizer.emosens.EmoSens';
  app._reconcileTrainingForm({ mode: 'init' });
  app.setField('gradient_accumulation_steps', 2);
  app.setField('gradient_accumulation_steps', 4);
  app.setField('optimizer_type', emosens);
  assert.equal(app.form.gradient_accumulation_steps, 1);

  // Attempting to undo a currently locked field is rejected.
  app.undoField('gradient_accumulation_steps');
  assert.equal(app.form.gradient_accumulation_steps, 1);

  // Leaving EmoSens restores 4; undoing grad_acc must skip EmoSens's phantom 1 and jump to 2.
  app.setField('optimizer_type', 'AdamW8bit');
  assert.equal(app.form.gradient_accumulation_steps, 4);
  app.undoField('gradient_accumulation_steps');
  assert.equal(app.form.gradient_accumulation_steps, 2);

  // Undoing a lock trigger field (attn_mode: xformers -> torch) reconciles and restores split_attn from lockStash.
  app.setField('attn_mode', 'torch');
  app.setField('split_attn', false);
  app.setField('attn_mode', 'xformers');
  assert.equal(app.form.split_attn, true);
  app.undoField('attn_mode');
  assert.equal(app.form.attn_mode, 'torch');
  assert.equal(app.form.split_attn, false);
});
