const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend } = require('./helpers.cjs');

function runtime() {
  let initialize;
  const factories = {};
  const context = loadFrontend(['shared/utils', 'shared/anima-select'], {
    document: { addEventListener(name, callback) { if (name === 'alpine:init') initialize = callback; } },
    window: {
      AnimaUI: { settleDialog() {}, registerPopup() {}, unregisterPopup() {} },
      matchMedia: () => ({ matches: true }),
    },
    Alpine: { data(name, factory) { factories[name] = factory; } },
    console,
  });
  initialize();
  return { context, factories };
}

test('preview select shares selection behavior while retaining its event and typeahead', () => {
  const { factories } = runtime();
  const select = factories.previewSelect([
    { value: 'one', label: 'Alpha', count: 2 },
    { value: 'two', label: 'Beta', family: 'Group' },
  ], 'one');
  const events = [], trigger = { focus() {}, closest: () => true };
  select.$el = { querySelector: () => trigger };
  select.$nextTick = callback => callback();
  select.$dispatch = (name, value) => events.push([name, value]);
  select._syncOptionA11y = () => {};
  const key = value => select.onKeydown({ key: value, target: trigger, preventDefault() {}, stopPropagation() {} });

  assert.equal(select.selected.label, 'Alpha');
  key('b');
  assert.equal(select.open, true);
  assert.equal(select.active, 1);
  key('Enter');
  assert.equal(select.value, 'two');
  assert.equal(select.open, false);
  assert.deepEqual(events, [['preview-select', 'two']]);

  select.options = [{ value: 'three', label: 'Gamma' }];
  assert.equal(select.flatOptions[0].v, 'three');
  assert.equal(select.selected.label, 'Gamma');
  select.choose(0);
  assert.deepEqual(events.at(-1), ['preview-select', 'three']);
});

test('standard animaSelect supports typeahead, hasGroups, and localized badge translation', () => {
  const { factories } = runtime();
  const select = factories.animaSelect({
    groups: [
      {
        label: 'Group A',
        options: [
          { v: 'adamw8bit', l: 'AdamW8bit', disabled: true, badges: [{ textKey: 'selectBadge.unavailable', tone: '' }] },
          { v: 'adamw', l: 'AdamW', badges: [] },
        ],
      },
      {
        label: 'Group B',
        options: [
          { v: 'muon', l: 'Muon', badges: [{ textKey: 'selectBadge.tuneLr', tone: 'warn' }] },
        ],
      },
    ],
  }, 'adamw');
  select.locale = 'zh-CN';
  select.localeRevision = 0;
  select.t = key => ({ 'selectBadge.unavailable': '不可用', 'selectBadge.tuneLr': '需调 LR' }[key] || key);
  const events = [], trigger = { focus() {}, closest: () => true };
  select.$el = { querySelector: () => trigger };
  select.$refs = {};
  select.$nextTick = cb => cb();
  select.$dispatch = (name, value) => events.push([name, value]);
  select._syncOptionA11y = () => {};
  const key = value => select.onKeydown({ key: value, target: trigger, preventDefault() {}, stopPropagation() {} });

  assert.equal(select.hasGroups, true);
  assert.equal(select.flatOptions[2].badges[0].text, '需调 LR');

  // Typing 'm' jumps to Muon while skipping disabled items
  key('m');
  assert.equal(select.open, true);
  assert.equal(select.activeIndex, 2);
  key('Enter');
  assert.equal(select.value, 'muon');
  assert.equal(events.at(-1)[0], 'anima-select-change');
  assert.equal(events.at(-1)[1].value, 'muon');

  // Locale change updates badge text without losing selection
  select.locale = 'en-US';
  select.t = key => ({ 'selectBadge.unavailable': 'Unavailable', 'selectBadge.tuneLr': 'Tune LR' }[key] || key);
  assert.equal(select.flatOptions[2].badges[0].text, 'Tune LR');

  // Flat select reports hasGroups = false
  const flatSelect = factories.animaSelect({ options: [{ v: 'a', l: 'Alpha' }] }, 'a');
  assert.equal(flatSelect.hasGroups, false);
});
