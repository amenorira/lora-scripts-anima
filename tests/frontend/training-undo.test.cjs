const test = require('node:test');
const assert = require('node:assert/strict');
const { TRAINING_CORE_SCRIPTS, loadFrontend, trainingFieldSections } = require('./helpers.cjs');

function application(profile = 'anima-lora') {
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
  app.formDefaults = app._buildFormDefaults(profile);
  app.form = {
    ...app.formDefaults,
    ...(profile === 'anima-lora' ? { learning_rate: 0.0001, train_batch_size: 1, subset_timestep_offsets: {} } : {}),
  };
  app._activeTrainType = profile;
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

test('undoing trigger fields purges phantom locked and soft-default dependent values from rewritten history', () => {
  // Path 1: unrelated edit during lock -> undo trigger -> immediate dependent undo.
  const initReconciled = (profile = 'anima-lora', overrides = {}) => {
    const a = application(profile);
    Object.assign(a.form, overrides);
    a._reconcileTrainingForm({ mode: 'init', skipUi: true });
    a.formHistory = [{ ...a.form }];
    a.formHistoryIdx = 0;
    return a;
  };
  const app = initReconciled();
  app.setField('learning_rate', '5e-5');
  app.setField('optimizer_type', 'Prodigy');
  assert.equal(String(app.form.learning_rate), '1.0');
  assert.equal(app.form.lr_scheduler, 'cosine');
  assert.equal(Number(app.form.max_grad_norm), 0);
  app.setField('train_batch_size', 2);

  app.undoField('optimizer_type');
  assert.equal(app.form.optimizer_type, 'AdamW8bit');
  assert.equal(String(app.form.learning_rate), '5e-5');
  assert.equal(app.form.lr_scheduler, 'constant');
  assert.equal(Number(app.form.max_grad_norm), 1);

  app.undoField('learning_rate');
  assert.equal(String(app.form.learning_rate), '2e-5', 'Must not undo into phantom Prodigy 1.0');
  app.undoField('lr_scheduler');
  assert.equal(app.form.lr_scheduler, 'constant', 'Must not undo into phantom Prodigy cosine');
  app.undoField('max_grad_norm');
  assert.equal(Number(app.form.max_grad_norm), 1, 'Must not undo into phantom Prodigy 0');
  app.undoField('train_batch_size');
  assert.equal(app.form.train_batch_size, 1, 'Unrelated edits made during lock remain undoable');

  // Path 2: no edits during lock -> undo trigger -> unrelated edit pushes rewritten tail -> dependent undo.
  const app2 = initReconciled();
  app2.setField('learning_rate', '5e-5');
  app2.setField('optimizer_type', 'Prodigy');
  app2.undoField('optimizer_type');
  app2.setField('train_batch_size', 3);
  app2.undoField('learning_rate');
  assert.equal(String(app2.form.learning_rate), '2e-5', 'Rewritten tail must not retain phantom Prodigy 1.0');

  // EmoSens grad_acc lock + attn_mode split_attn lock.
  const app3 = initReconciled();
  app3.setField('gradient_accumulation_steps', 2);
  app3.setField('gradient_accumulation_steps', 4);
  app3.setField('optimizer_type', 'vendor.emo_optimizer.emosens.EmoSens');
  app3.setField('train_batch_size', 2);
  app3.undoField('optimizer_type');
  assert.equal(app3.form.gradient_accumulation_steps, 4);
  app3.undoField('gradient_accumulation_steps');
  assert.equal(app3.form.gradient_accumulation_steps, 2, 'Must not undo into phantom EmoSens 1');

  app3.setField('attn_mode', 'torch');
  app3.setField('split_attn', false);
  app3.setField('attn_mode', 'xformers');
  app3.setField('train_batch_size', 3);
  app3.undoField('attn_mode');
  assert.equal(app3.form.split_attn, false);
  app3.undoField('split_attn');
  assert.equal(app3.form.split_attn, false, 'Must not undo into phantom xformers split_attn=true');

  // Non-optimizer trigger inside optimizer workspace: adafactor_relative_step -> enable_loraplus / scale_parameter / learning_rate.
  const ada = initReconciled('anima-lora', {
    optimizer_type: 'AdaFactor',
    adafactor_relative_step: false,
    enable_loraplus: true,
  });
  assert.equal(ada.form.enable_loraplus, true);
  assert.equal(ada.form.adafactor_scale_parameter, false);
  assert.equal(String(ada.form.learning_rate), '2e-5');
  ada.setField('adafactor_relative_step', true);
  assert.equal(ada.form.enable_loraplus, false);
  assert.equal(ada.form.adafactor_scale_parameter, true);
  ada.setField('train_batch_size', 2);
  ada.undoField('adafactor_relative_step');
  assert.equal(ada.form.adafactor_relative_step, false);
  assert.equal(ada.form.enable_loraplus, true);
  assert.equal(ada.form.adafactor_scale_parameter, false);
  assert.equal(String(ada.form.learning_rate), '2e-5');
  ada.undoField('enable_loraplus');
  assert.equal(ada.form.enable_loraplus, true, 'Must not undo into phantom locked enable_loraplus=false');
  ada.undoField('adafactor_scale_parameter');
  assert.equal(ada.form.adafactor_scale_parameter, false, 'Must not undo into phantom relative_step scale_parameter=true');
  ada.undoField('learning_rate');
  assert.equal(String(ada.form.learning_rate), '2e-5', 'Must not undo into phantom relative_step learning_rate=1e-4');

  // Krea 2 lr_scheduler -> lr_warmup_steps lock chain.
  const krea = initReconciled('krea2-lora');
  krea.setField('lr_scheduler', 'cosine');
  krea.setField('lr_warmup_steps', '0.05');
  krea.setField('lr_warmup_steps', '0.1');
  krea.setField('lr_scheduler', 'constant');
  assert.equal(Number(krea.form.lr_warmup_steps), 0);
  krea.setField('train_batch_size', 2);
  krea.undoField('lr_scheduler');
  assert.equal(String(krea.form.lr_warmup_steps), '0.1');
  krea.undoField('lr_warmup_steps');
  assert.equal(String(krea.form.lr_warmup_steps), '0.05', 'Must not undo into phantom constant warmup=0');
});

test('optimizer workspace fields isolate undo per optimizer_type and filter cross-baseline soft defaults', () => {
  const initReconciled = (profile = 'anima-lora') => {
    const a = application(profile);
    a._reconcileTrainingForm({ mode: 'init', skipUi: true });
    a.formHistory = [{ ...a.form }];
    a.formHistoryIdx = 0;
    return a;
  };
  // Anima: AdamW8bit -> CAME -> AdamW8bit must not undo CAME 3-tuple betas into AdamW8bit.
  const app = initReconciled();
  const initialBetas = app.form.betas;
  assert.equal(initialBetas, '0.9, 0.999');
  app.setField('optimizer_type', 'pytorch_optimizer.CAME');
  assert.equal(app.form.betas, '0.9, 0.999, 0.9999');
  app.setField('optimizer_type', 'AdamW8bit');
  assert.equal(app.form.betas, initialBetas);
  app.undoField('betas');
  assert.equal(app.form.betas, initialBetas, 'Must never import CAME 3-tuple betas into AdamW8bit');

  // Separate learning_rate undo timelines per optimizer_type (AdamW8bit vs Lion).
  const app2 = initReconciled();
  app2.setField('learning_rate', '5e-5');
  app2.setField('optimizer_type', 'Lion');
  assert.equal(String(app2.form.learning_rate), '5e-6');
  app2.setField('learning_rate', '8e-6');
  app2.setField('optimizer_type', 'AdamW8bit');
  assert.equal(String(app2.form.learning_rate), '5e-5');
  app2.undoField('learning_rate');
  assert.equal(String(app2.form.learning_rate), '2e-5', 'AdamW8bit undo must skip Lion rates');
  app2.setField('optimizer_type', 'Lion');
  assert.equal(String(app2.form.learning_rate), '8e-6', 'Lion draft remains intact');
  app2.undoField('learning_rate');
  assert.equal(String(app2.form.learning_rate), '5e-6', 'Lion undo restores its own earlier rate');

  // Normal round-trip AdamW8bit -> Prodigy -> AdamW8bit must not leak Prodigy soft defaults (cosine / 0).
  const app3 = initReconciled();
  app3.setField('optimizer_type', 'Prodigy');
  assert.equal(app3.form.lr_scheduler, 'cosine');
  assert.equal(Number(app3.form.max_grad_norm), 0);
  app3.setField('optimizer_type', 'AdamW8bit');
  assert.equal(app3.form.lr_scheduler, 'constant');
  assert.equal(Number(app3.form.max_grad_norm), 1);
  app3.undoField('lr_scheduler');
  assert.equal(app3.form.lr_scheduler, 'constant');
  app3.undoField('max_grad_norm');
  assert.equal(Number(app3.form.max_grad_norm), 1);

  // Non-workspace undo spanning multiple optimizers must not bleed workspace values across optimizers.
  const app4 = initReconciled();
  app4.setField('lr_scheduler', 'cosine');
  app4.setField('optimizer_type', 'Lion');
  assert.equal(String(app4.form.learning_rate), '5e-6');
  app4.setField('lr_scheduler', 'linear');
  app4.undoField('lr_scheduler');
  assert.equal(app4.form.lr_scheduler, 'cosine');
  assert.equal(String(app4.form.learning_rate), '5e-6');
  app4.undoField('learning_rate');
  assert.equal(String(app4.form.learning_rate), '5e-6', 'Must not pull AdamW8bit learning_rate into Lion');

  // Krea 2: adamw8bit -> CAME -> adamw8bit isolates krea_optimizer_betas.
  const krea = initReconciled('krea2-lora');
  const kreaInitBetas = krea.form.krea_optimizer_betas;
  krea.setField('optimizer_type', 'pytorch_optimizer.CAME');
  assert.equal(krea.form.krea_optimizer_betas, '0.9, 0.999, 0.9999');
  krea.setField('optimizer_type', 'adamw8bit');
  assert.equal(krea.form.krea_optimizer_betas, kreaInitBetas);
  krea.undoField('krea_optimizer_betas');
  assert.equal(krea.form.krea_optimizer_betas, kreaInitBetas);
});
