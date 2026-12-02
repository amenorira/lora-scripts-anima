const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { TRAINING_CORE_SCRIPTS, loadFrontend, readRepo, trainingFieldSections } = require('./helpers.cjs');

function application(profile, values = {}) {
  const context = loadFrontend(['shared/constants', 'shared/utils', 'app/config', ...TRAINING_CORE_SCRIPTS, 'training/toml', 'training/dataset-repeat', 'training/config-io'], {
    window: { TRAIN_SECTIONS: trainingFieldSections() }, document: { getElementById: () => null, querySelectorAll: () => [] }, btoa, TextEncoder, clearTimeout,
    requestAnimationFrame: callback => setTimeout(callback, 0), cancelAnimationFrame: clearTimeout,
  });
  const w = context.window;
  context.ROUTE_CONFIG = w.ROUTE_CONFIG;
  w.t = key => key;
  const app = Object.assign({}, w.utilsMixin, w.trainingCoreMixin, w.trainingTomlMixin, w.datasetRepeatMixin, w.trainingConfigIoMixin, {
    t: key => key, toast() {}, pushHistory() {}, _persistProfileFieldSources() {},
    _persistProfileDrafts() {}, _scheduleProfileFieldWatchers() {},
    _allShowIfKeys: () => [], updateTomlDebounced() {}, updateToml() {},
    renderTrainingForm() {}, $nextTick: callback => callback(),
  });
  app.formDefaults = app._buildFormDefaults(profile);
  app.form = { ...app.formDefaults, model_train_type: profile, ...values };
  app.formErrors = {};
  app.currentRoute = 'train-basic';
  app._activeTrainType = profile;
  return app;
}

test('restored drafts retain their fields while incompatible network selections are normalized', () => {
  for (const [savedType, module, type, expected] of [
    ['sd-lora', 'networks.lora', 'anima-lora', 'networks.lora_anima'],
    ['sdxl-lora', 'networks.lora_anima', 'sdxl-lora', 'networks.lora'],
    ['anima-lora', 'lycoris.kohya', 'anima-lora', 'lycoris.kohya'],
    ['moss-image-lora', 'networks.lora_generic', 'moss-image-lora', 'networks.lora_generic'],
  ]) {
    const app = application('anima-lora', { model_train_type: savedType, network_module: module, learning_rate: '0.123' });
    app._initializeTrainingFormState('train-basic', true);
    assert.equal(app.form.model_train_type, type);
    assert.equal(app.form.network_module, expected);
    assert.equal(app.form.learning_rate, '0.123');
  }
});

function watchAutoValues(app) {
  // Load the shipped Alpine reactivity/watch implementation without starting
  // its DOM scan. Microtasks are enabled before registering production watchers.
  const context = loadFrontend(['vendor/alpine.min', ...TRAINING_CORE_SCRIPTS], {
    window: { Element: class {} },
    document: { createElement: () => ({}), addEventListener() {} },
    MutationObserver: class {}, queueMicrotask() {}, setTimeout, clearTimeout,
  });
  context.queueMicrotask = queueMicrotask;
  const alpine = context.window.Alpine;
  const triggered = { calls: 0 };
  app.form = alpine.reactive(app.form);
  app.$nextTick = alpine.nextTick;
  app._watchTrainingState = (getter, callback) => context.window.trainingCoreMixin._watchTrainingState.call(app,
    getter, (...args) => { triggered.calls++; callback(...args); });
  app.setupAutoValueWatchers();
  return triggered;
}

test('optimizer drafts survive Alpine dependency watchers and later edits still trigger constraints', async () => {
  const app = application('anima-lora', { optimizer_type: 'AdamW8bit', adafactor_relative_step: true });
  app._profileFieldSources = {};
  app._replaceProfileFieldSources('anima-lora', app.formDefaults, ['optimizer_type', 'adafactor_relative_step']);
  const triggered = watchAutoValues(app);
  const settle = () => app.$nextTick();
  try {
    await settle();
    app.setField('optimizer_type', 'AdaFactor');
    // Resolve against restored relative_step=false before asynchronous watchers
    // can mask a one-pass reset using the old relative_step=true state.
    assert.equal(app.form.learning_rate, '2e-5');
    assert.equal(app.form.adafactor_scale_parameter, false);
    await settle();
    assert.equal(app.form.learning_rate, '2e-5');
    app.setField('adafactor_relative_step', true);
    await settle();
    assert.ok(triggered.calls > 0);
    assert.equal(app.form.adafactor_scale_parameter, true);
    app.setField('adafactor_relative_step', false);
    await settle();
    assert.equal(app.form.adafactor_scale_parameter, false);
    app.setField('adafactor_warmup_init', true);
    app.setField('learning_rate', '0.123');
    app.setField('betas', '0.3, 0.4');
    app.setField('optimizer_args_custom', 'amsgrad=True');
    await settle();
    triggered.calls = 0;

    app.setField('optimizer_type', 'AdamW8bit');
    await settle();
    assert.ok(triggered.calls > 0);
    assert.equal(app.form.learning_rate, '2e-5');
    assert.equal(app.form.betas, '0.9, 0.999');
    assert.equal(app.form.optimizer_args_custom, '');
    assert.equal(app.form.adafactor_relative_step, true);
    assert.equal(app.form.adafactor_scale_parameter, true);
    assert.equal(app.form.adafactor_warmup_init, false);

    // Individual reset uses the same effective default and provenance as a switch.
    app.setField('betas', '0.1, 0.2');
    app.resetField('betas');
    await settle();
    assert.equal(app.form.betas, '0.9, 0.999');
    assert.equal(app.formDefaults.betas, '0.9, 0.999');
    assert.equal(app._fieldSources.betas, 'auto');

    app.setField('lr_scheduler', 'cosine');
    app.setField('optimizer_type', 'AdaFactor');
    await settle();
    assert.equal(app.form.learning_rate, '0.123');
    assert.equal(app.form.betas, '0.3, 0.4');
    assert.equal(app.form.optimizer_args_custom, 'amsgrad=True');
    assert.equal(app.form.adafactor_relative_step, false);
    assert.equal(app.form.adafactor_scale_parameter, false);
    assert.equal(app.form.adafactor_warmup_init, true);
    assert.equal(app._fieldSources.learning_rate, 'user');
    assert.equal(app.form.lr_scheduler, 'cosine');
    app.setField('adafactor_relative_step', true);
    await settle();
    assert.equal(app.form.lr_scheduler, 'constant');
    assert.equal(app.form.lr_warmup_steps, 0);
  } finally {
    app._autoValueWatchers.forEach(dispose => dispose());
  }
});

test('Krea imported preview conflicts retain editable paths and can be resolved in either direction', () => {
  for (const [clear, keep] of [['turbo_dit', 'turbo_lora'], ['turbo_lora', 'turbo_dit']]) {
    const app = application('krea2-lora', { enable_krea_samples: true,
      turbo_dit: './turbo.safetensors', turbo_lora: './turbo-lora.safetensors' });
    app._applyInitialAutoValues();
    const keptPath = app.form[keep];
    assert.ok(app.formErrors.turbo_lora);
    assert.equal(app._readonlyReason(app.findFieldDef(clear)), '');
    app.setField(clear, '');
    assert.equal(app.form[keep], keptPath);
    assert.equal(Object.keys(app._kreaOptionErrors()).length, 0);
  }
  const app = application('krea2-lora', { enable_krea_samples: true,
    convrot_int8: true, blocks_to_swap: 2, turbo_dit: './turbo.safetensors' });
  app._applyInitialAutoValues();
  app.setField('convrot_int8', false);
  app.setField('blocks_to_swap', 0);
  assert.equal(app.form.turbo_dit, './turbo.safetensors');
  assert.equal(Object.keys(app._kreaOptionErrors()).length, 0);
});

test('learning_rate hints suppress editable Prodigy guidance when readonly and resolve profile suffixes', () => {
  const anima = application('anima-lora', { optimizer_type: 'Prodigy', learning_rate: '1.0' });
  anima.t = key => (key === 'field.learning_rateHint_emosens_sdxl' ? 'SDXL 1.0' : key);
  assert.equal(anima._resolveFieldHintKey(anima.findFieldDef('learning_rate'), anima.form, 'anima-lora'), '');

  const krea = application('krea2-lora', { optimizer_type: 'prodigyopt.Prodigy', learning_rate: '1.0' });
  assert.equal(krea._resolveFieldHintKey(krea.findFieldDef('learning_rate'), krea.form, 'krea2-lora'), '');

  const sdxl = application('sdxl-lora', { optimizer_type: 'vendor.emo_optimizer.emosens.EmoSens', learning_rate: '1.0' });
  sdxl.t = key => (key === 'field.learning_rateHint_emosens_sdxl' ? 'SDXL 1.0' : '');
  assert.equal(
    sdxl._resolveFieldHintKey(sdxl.findFieldDef('learning_rate'), sdxl.form, 'sdxl-lora'),
    'field.learning_rateHint_emosens_sdxl',
  );
});

test('Krea field help follows the sampling mode and dialog links follow their href', async () => {
  const app = docsApp({ form: { model_train_type: 'krea2-lora', timestep_sampling: 'logsnr' } });
  await app.openFieldDoc('timesteps', 'logit-normal');
  assert.equal(app.parameterDocOpen, true);
  assert.equal(app.parameterDocSlug, 'timesteps');
  assert.equal(app.parameterDocAnchor, 'logsnr');
  const link = { getAttribute: () => '#logit-normal' };
  await app.handleDocsContentClick({ target: { closest: () => link }, preventDefault() {} }, true);
  assert.equal(app.parameterDocAnchor, 'logit-normal');
});

function docsApp(extra = {}) {
  const context = loadFrontend(['docs/index'], {
    window: {},
    AbortController, setTimeout, clearTimeout,
    document: {
      createElement: () => ({ innerHTML: '', content: { querySelectorAll: () => [], replaceChildren() {} } }),
      getElementById: () => null,
    },
    fetch: async url => ({ ok: true, json: async () => ({ status: 'success', data: url.startsWith('/api/docs/')
      ? { slug: url.slice('/api/docs/'.length).split('?')[0], locale: 'zh-CN', html: `<h2 id="x">${url}</h2>` }
      : { locale: 'zh-CN', documents: [{ slug: 'optimizers' }, { slug: 'timesteps' }] } }) }),
  });
  return Object.assign({}, context.window.docsMixin, {
    currentRoute: 'train-basic', locale: 'zh-CN', form: {},
    t: key => key, $nextTick: callback => callback(), ...extra,
  });
}

test('reader retry button and sidebar retry both preserve a failed chapter link', async () => {
  const html = readRepo('frontend/index.html');
  const errorPanel = html.match(/<div class="docs-error"[^>]*>[\s\S]*?<\/div>/)[0];
  const visible = errorPanel.match(/x-show="([^"]+)"/)[1];
  const retryClick = errorPanel.match(/<button[^>]*@click="([^"]+)"/)[1];
  const sidebarClick = html.match(/<button[^>]*class="docs-index-item"[^>]*@click="([^"]+)"/)[1];

  for (const click of [retryClick, sidebarClick]) {
    const app = docsApp({
      currentRoute: 'docs', docsSelectedSlug: 'optimizers', _docsContentLocale: 'zh-CN',
      docsHtml: '<h2>optimizers</h2>', doc: { slug: 'timesteps' },
    });
    const evaluate = expression => vm.runInNewContext(`with (reader) { ${expression} }`, { reader: app });
    const scrolled = [];
    app.scrollToDocAnchor = anchor => scrolled.push(anchor);
    app._fetchDocsContent = async () => { throw new Error('HTTP 503'); };
    await app.selectParameterDoc('timesteps', 'krea-range');
    assert.equal(app.docsSelectedSlug, 'optimizers');
    assert.match(app.docsHtml, /optimizers/);
    assert.match(app.docsError, /HTTP 503/);
    assert.ok(evaluate(visible));

    app._fetchDocsContent = async slug => ({ slug, locale: 'zh-CN', html: '<h2 id="krea-range">Krea range</h2>' });
    await evaluate(click);
    await new Promise(resolve => setTimeout(resolve, 50));
    assert.equal(app.docsSelectedSlug, 'timesteps');
    assert.match(app.docsHtml, /Krea range/);
    assert.ok(!evaluate(visible));
    assert.deepEqual(scrolled, ['krea-range']);
  }
});

test('inline outline collapses before measuring the anchor scroll target', () => {
  const app = docsApp({ currentRoute: 'docs' });
  const details = { open: true };
  const link = { getAttribute: () => '#logsnr', closest: selector => (selector === 'details' ? details : null) };
  let openWhenScrolled = null;
  app.scrollToDocAnchor = () => { openWhenScrolled = details.open; };
  app.handleInlineDocsTocClick({ target: { closest: () => link }, preventDefault() {} });
  assert.equal(openWhenScrolled, false);
});

test('Prodigy fields open prodigy-options, switching to ProdigyPlus options for ProdigyPlusScheduleFree', async () => {
  for (const [optimizer, expected] of [['prodigyopt.Prodigy', 'prodigy-options'],
    ['prodigyplus.ProdigyPlusScheduleFree', 'prodigyplus-options']]) {
    const app = docsApp({ form: { model_train_type: 'krea2-lora', optimizer_type: optimizer } });
    await app.openFieldDoc('optimizers', 'prodigy-options');
    assert.equal(app.parameterDocAnchor, expected);
    const link = { getAttribute: () => 'optimizers.zh-CN.md#prodigy-options' };
    await app.handleDocsContentClick({ target: { closest: () => link }, preventDefault() {} }, true);
    assert.equal(app.parameterDocAnchor, 'prodigy-options');
  }
});

test('output_name renders as a full-width plain text input with the single quick-name button aligned beside field-info', () => {
  const app = application('anima-lora');
  const html = app.renderField(app.findFieldDef('output_name'));
  assert.match(html, /<div class="field-info-group"><div class="field-info"><div class="field-key">output_name<span class="field-required"[^>]*>\*<\/span><\/div><div class="field-desc">[\s\S]*?<\/div><\/div><button type="button" class="field-quick-action"/);
  assert.match(html, /<div class="field-input-row"><input type="text"/);
  assert.doesNotMatch(html, /field-input-wrap|localFilePicker|builtinFilePicker|quick-name-menu/);
});

test('quick naming replaces existing names using dataset folders and current parameters', () => {
  const baseParams = {
    optimizer_type: 'prodigyplus.ProdigyPlusScheduleFree',
    network_module: 'networks.lora_anima',
    network_dim: 32,
    output_name: 'my_lora',
  };

  // 1. Default ./train without subsets does not emit a useless "train_*" name.
  const emptyTrain = application('anima-lora', { ...baseParams, train_data_dir: './train' });
  assert.equal(emptyTrain.suggestedOutputName(), '');
  emptyTrain.form.output_name = 'keep_this_name';
  emptyTrain.applySuggestedOutputName();
  assert.equal(emptyTrain.form.output_name, 'keep_this_name');

  // 2. ./train with a single meaningful subset strips its repeat prefix.
  const singleSubset = application('anima-lora', { ...baseParams, train_data_dir: './train' });
  singleSubset.stepEstimate = { subsets: [{ name: '10_torikabuto', image_count: 20, sample_count: 200, is_reg: false }] };
  assert.equal(singleSubset.suggestedOutputName(), 'torikabuto_ppsf_dim32');

  // 3. App root parent (lora-scripts-anima/train) is ignored in favor of the subset.
  const appRootTrain = application('anima-lora', { ...baseParams, train_data_dir: 'D:\\lora-scripts-anima\\train' });
  appRootTrain.stepEstimate = { subsets: [{ name: '5_alice', image_count: 10, sample_count: 50, is_reg: false }] };
  assert.equal(appRootTrain.suggestedOutputName(), 'alice_ppsf_dim32');

  // 4. Generic leaf with multiple subsets or generic subset token prefers the meaningful parent folder.
  const multiSubset = application('anima-lora', { ...baseParams, train_data_dir: 'D:/datasets/torikabuto/train_01' });
  multiSubset.stepEstimate = {
    subsets: [
      { name: '2_uniform', image_count: 10, sample_count: 20, is_reg: false },
      { name: '10_casual', image_count: 15, sample_count: 150, is_reg: false },
      { name: '1_reg', image_count: 50, sample_count: 50, is_reg: true },
    ],
  };
  assert.equal(multiSubset.suggestedOutputName(), 'torikabuto_ppsf_dim32');

  // Multiple subsets under ./train without a parent folder pick the dominant subset.
  const localMulti = application('anima-lora', { ...baseParams, train_data_dir: './train' });
  localMulti.stepEstimate = multiSubset.stepEstimate;
  assert.equal(localMulti.suggestedOutputName(), 'casual_ppsf_dim32');

  const genericSubset = application('anima-lora', { ...baseParams, train_data_dir: 'D:/datasets/torikabuto/训练集' });
  genericSubset.stepEstimate = { subsets: [{ name: '10_1girl', image_count: 20, sample_count: 200, is_reg: false }] };
  assert.equal(genericSubset.suggestedOutputName(), 'torikabuto_ppsf_dim32');

  // 5. Preserve 4-digit year prefixes while stripping 1..3-digit repeat prefixes.
  const yearFolder = application('anima-lora', { ...baseParams, train_data_dir: 'D:/datasets/2026_torikabuto' });
  assert.equal(yearFolder.suggestedOutputName(), '2026_torikabuto_ppsf_dim32');
  const repeatFolder = application('anima-lora', { ...baseParams, train_data_dir: 'D:/datasets/10_torikabuto' });
  assert.equal(repeatFolder.suggestedOutputName(), 'torikabuto_ppsf_dim32');

  // 6. Replace a custom name; repeated clicks are idempotent.
  const custom = application('anima-lora', {
    ...baseParams,
    train_data_dir: 'D:/datasets/alice',
    output_name: 'alice_style_v2',
  });
  custom.scheduleOutputPathInfo = () => {};
  assert.equal(custom.suggestedOutputName(), 'alice_ppsf_dim32');
  custom.applySuggestedOutputName();
  assert.equal(custom.form.output_name, 'alice_ppsf_dim32');
  custom.applySuggestedOutputName();
  assert.equal(custom.form.output_name, 'alice_ppsf_dim32');

  // Changing dim updates the suffix in place rather than duplicating it.
  custom.form.network_dim = 64;
  assert.equal(custom.suggestedOutputName(), 'alice_ppsf_dim64');

  // Existing suffixes and arbitrary custom text never influence the generated name.
  custom.form.output_name = 'alice_v2_dim16';
  assert.equal(custom.suggestedOutputName(), 'alice_ppsf_dim64');
  custom.form.network_module = 'unsupported';
  assert.equal(custom.suggestedOutputName(), '');
  custom.applySuggestedOutputName();
  assert.equal(custom.form.output_name, 'alice_v2_dim16');

  // Always use the current dataset and parameters, including after a directory change.
  const switched = application('anima-lora', {
    ...baseParams,
    train_data_dir: 'D:/datasets/alice',
    output_name: 'my_lora',
  });
  switched.scheduleOutputPathInfo = () => {};
  switched.applySuggestedOutputName();
  assert.equal(switched.form.output_name, 'alice_ppsf_dim32');
  switched.form.network_dim = 64;
  switched.applySuggestedOutputName();
  assert.equal(switched.form.output_name, 'alice_ppsf_dim64');
  switched.form.train_data_dir = 'D:/datasets/bob';
  assert.equal(switched.suggestedOutputName(), 'bob_ppsf_dim64');
  switched.applySuggestedOutputName();
  assert.equal(switched.form.output_name, 'bob_ppsf_dim64');

  // Swapping the subset inside ./train also updates a dataset-generated name.
  switched.form.train_data_dir = './train';
  switched.stepEstimate = { subsets: [{ name: '10_carol', image_count: 10, sample_count: 100, is_reg: false }] };
  assert.equal(switched.suggestedOutputName(), 'carol_ppsf_dim64');
  switched.applySuggestedOutputName();
  assert.equal(switched.form.output_name, 'carol_ppsf_dim64');

  // Manual edits are also replaced on the next click after switching datasets.
  switched.form.output_name = 'carol_custom_ppsf_dim64';
  switched.form.train_data_dir = 'D:/datasets/dave';
  assert.equal(switched.suggestedOutputName(), 'dave_ppsf_dim64');
  switched.applySuggestedOutputName();
  assert.equal(switched.form.output_name, 'dave_ppsf_dim64');

  // Stale stepEstimate subsets from a previous train_data_dir are ignored.
  const stale = application('anima-lora', { ...baseParams, train_data_dir: './train' });
  stale._stepEstimateTrainDataDir = 'D:/datasets/old';
  stale.stepEstimate = { subsets: [{ name: '10_old_char', image_count: 10, sample_count: 100, is_reg: false }] };
  assert.equal(stale.suggestedOutputName(), '');
});
