const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadGlobalFrontend, composeMixins, readRepo, trainingFieldSections} = require('./helpers.cjs');

global.document = {getElementById: () => null};
loadGlobalFrontend(['shared/utils', 'app/config', 'training/field-renderer', 'monitor/core', 'monitor/render']);
window.TRAIN_SECTIONS = trainingFieldSections();
const translations = JSON.parse(readRepo('frontend/i18n/zh-CN.json'));
const params = values => Object.entries(values).map(([key, value]) => ({key, value, desc_key: 'field.' + key}));
function app(values = {}, overrides = {}) {
  return Object.assign(composeMixins(window.utilsMixin, window.monitorCoreMixin, window.monitorRenderMixin), {
    trainParams: params(values), trainParamsVersion: 1, locale: 'zh-CN',
    t(key, fallback) { return key.split('.').reduce((value, part) => value?.[part], translations) || fallback || key; },
    form: {model_train_type: 'anima-lora', network_dim: 999},
  }, overrides);
}
const translate = a => (key, fallback) => a.tMonitor(key, fallback);
const summary = a => a._monitorParamSummary(translate(a), a._monitorParamModel(translate(a)));
const row = (a, fieldKey) => summary(a).flatMap(group => group.rows).find(item => item.fieldKey === fieldKey)?.value;

test('saved configurations select the correct source and network for each training profile', () => {
  for (const [profile, module] of [
    ['anima-lora', 'networks.lora_anima'],
    ['sdxl-lora', 'networks.lora'],
    ['moss-image-lora', 'networks.lora_generic'],
    ['krea2-lora', 'amecore.lora_krea2'],
  ]) {
    const a = app({model_train_type: profile, network_module: module, network_dim: 16, network_alpha: 8,
      pretrained_model_name_or_path: 'D:\\models\\' + profile + '.safetensors',
      train_data_dir: 'D:\\datasets\\train', max_train_epochs: 5});
    const html = a._parametersConsoleHtml(translate(a), {run_dir: 'output/' + profile});
    assert.ok(html.includes(profile + '.safetensors'));
    assert.ok(html.includes('D:\\datasets\\train'));
    assert.equal(row(a, 'network_module'), module);
    assert.equal(row(a, 'network_dim'), '16');
    assert.equal(row(a, 'network_alpha'), '8');
    assert.ok(!html.includes('999'));
  }
});

test('Krea steps, LyCORIS algorithm and dataset config retain their actual meaning', () => {
  const a = app({model_train_type: 'krea2-lora', pretrained_model_name_or_path: 'krea.safetensors',
    dataset_config: 'D:\\train\\dataset.toml', train_data_dir: 'unused-folder',
    network_module: 'lycoris.kohya', 'network_args.algo': 'lokr', 'network_args.factor': 8,
    network_dim: 16, network_alpha: 16,
    max_train_epochs: 0, max_train_steps: 1200});
  const html = a._parametersConsoleHtml(translate(a), {run_dir: 'output/krea'});
  assert.ok(html.includes('krea.safetensors'));
  assert.ok(html.includes('dataset.toml'));
  assert.ok(!html.includes('unused-folder'));
  assert.equal(row(a, 'lycoris_algo'), 'LoKr');
  assert.equal(row(a, 'network_dim'), '16');
  assert.equal(row(a, 'max_train_steps'), '1200');
  assert.equal(row(a, 'lokr_factor'), '8');
  assert.equal(row(a, 'max_train_epochs'), undefined);
  a.trainParams = params({network_module: 'lycoris.kohya', 'network_args.algo': 'loha'});
  a.trainParamsVersion++;
  assert.equal(row(a, 'lycoris_algo'), 'LoHa');
});

test('partial snapshots preserve false and zero and never fill in current form defaults', () => {
  const a = app({learning_rate: 0, seed: 0, gradient_checkpointing: false, cache_latents: false,
    cache_latents_to_disk: true, cache_text_encoder_outputs_to_disk: true, future_custom_key: '<script>bad</script>'});
  assert.equal(row(a, 'learning_rate'), '0');
  assert.equal(row(a, 'seed'), '0');
  assert.equal(row(a, 'gradient_checkpointing'), a.t('monitor.paramDisabled'));
  assert.equal(row(a, 'cache_latents'), a.t('monitor.paramDisabled'));
  assert.equal(row(a, 'cache_latents_to_disk'), a.t('monitor.paramEnabled'));
  assert.equal(row(a, 'cache_text_encoder_outputs_to_disk'), a.t('monitor.paramEnabled'));
  assert.equal(row(a, 'network_dim'), undefined);
  assert.ok(a._monitorParamModel(translate(a)).rows.some(item => item.key === 'future_custom_key'));
});

test('all parameters are lazy, escaped, searchable in translated labels, keys and values', () => {
  const a = app({learning_rate: 0.0001, gradient_checkpointing: false, custom: '<img onerror="bad()">'});
  const html = a._parametersConsoleHtml(translate(a), {run_dir: 'output/one'});
  assert.ok(!html.includes('data-param-row'));
  assert.ok(!html.includes('type="search"'));
  let writes = 0;
  const body = {firstElementChild: null, querySelectorAll: () => []};
  Object.defineProperty(body, 'innerHTML', {set(value) { writes++; this.html = value; this.firstElementChild = {}; }});
  const details = {isConnected: true, open: true, querySelector: () => body};
  a.filterMonitorParams = () => {};
  a.toggleMonitorParams(details);
  assert.ok(body.html.includes('&lt;img onerror=&quot;bad()&quot;&gt;'));
  assert.ok(body.html.includes(a.t('monitor.paramDisabled')));
  assert.ok(body.html.includes(a.t('field.learning_rate')));
  assert.ok(body.html.includes('learning_rate'));
  assert.ok(body.html.includes('0.0001'));
  a.toggleMonitorParams(details);
  assert.equal(writes, 1);
  assert.equal(a.monitorParamsExpanded, true);
  details.open = false;
  a.toggleMonitorParams(details);
  assert.equal(a.monitorParamsExpanded, false);
  assert.equal(writes, 1);
});
