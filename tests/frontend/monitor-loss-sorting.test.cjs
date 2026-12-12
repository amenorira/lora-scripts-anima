const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadGlobalFrontend, composeMixins} = require('./helpers.cjs');
global.document = {getElementById: () => null};
loadGlobalFrontend(['shared/utils', 'monitor/previews', 'monitor/artifacts-render']);

function app() {
  const previews = [1, 2, 3, 4, 5].map(epoch => ({name: `${epoch}.png`, path: `sample/${epoch}.png`, sample: {
    batch_id: `b${epoch}`, batch_label: `Epoch ${epoch} · Step ${epoch * 400}`, epoch, step: epoch * 400,
    stage_kind: epoch === 5 ? 'step' : 'epoch', prompt_id: 'fox', prompt_index: 0, seed: 42,
    metadata_source: 'recorded', comparable: true, condition_key: 'same',
  }}));
  const series = (tag, values) => ({tag, points: values.flatMap((value, i) => value === null ? [] : [{step: i + 1, value}])});
  return composeMixins(window.utilsMixin, window.monitorPreviewsMixin, window.monitorArtifactsRenderMixin, {
    previews, previewsVersion: 1, previewStep: 3, sampleBatchId: 'b4', lossDataVersion: 1,
    monitorData: {log_timestep_loss: true}, currentOutputRunDir: 'current',
    lossSeries: [series('loss/epoch', [.3, 0, .2, .2, .001]), series('loss/timestep/epoch/high', [.1, .4, .2, null, 0]),
      series('loss/timestep/epoch/mid', [.3, .2, .1, .4, 0]), series('loss/timestep/epoch/low', [.2, .1, .3, .05, 0])],
    t: key => key, renderDashboard() {},
  });
}

test('loss ordering is ascending, keeps zero, breaks ties by recency, and leaves missing or step samples last', () => {
  const value = app();
  for (const [key, expected] of [['overall', [2, 4, 3, 1, 5]], ['high', [1, 3, 2, 5, 4]],
    ['mid', [3, 2, 1, 4, 5]], ['low', [4, 2, 1, 3, 5]]]) {
    value.sampleBatchSortDir = 'loss-' + key + '-asc';
    assert.deepEqual(value._sampleOverviewBatches().map(batch => Number(batch.id.slice(1))), expected);
    assert.deepEqual(value._previewLightboxDisplayIndices().map(index => index + 1), expected);
  }
  assert.deepEqual(value._sampleDataModel().batches.map(batch => batch.id), ['b1', 'b2', 'b3', 'b4', 'b5']);
  value.sampleBatchSortDir = 'loss-overall-asc';
  assert.equal(value.sampleSidebarNavigationTarget(-1), 1);
  assert.equal(value.sampleSidebarNavigationTarget(1), 2);
  assert.equal(value._previewLightboxNavigationTarget(1), 2);
});

test('reversing loss keeps missing values last, preserves selection, and shares the order with the viewer', () => {
  const value = app();
  value.setSampleBatchSort('loss-overall-asc');
  const ascending = value._sampleBatchOrder();
  value.setSampleBatchSort('loss-overall-desc');
  assert.notEqual(value._sampleBatchOrder(), ascending);
  const expected = [1, 4, 3, 2, 5];
  assert.deepEqual(value._sampleOverviewBatches().map(batch => Number(batch.id.slice(1))), expected);
  assert.deepEqual(value._previewLightboxDisplayIndices().map(index => index + 1), expected);
  assert.equal(value.sampleSidebarNavigationTarget(-1), 0);
  assert.equal(value.sampleBatchId, 'b4');
  assert.equal(value.previewStep, 3);

  value.setSampleBatchSort('loss-high-desc');
  assert.deepEqual(value._sampleOverviewBatches().map(batch => Number(batch.id.slice(1))), [2, 3, 1, 5, 4]);
  value.monitorData.log_timestep_loss = false;
  assert.equal(value.sampleEffectiveBatchSort, 'loss-overall-desc');
  assert.equal(value.sampleBatchSortDir, 'loss-high-desc', 'falling back preserves the unavailable metric preference');
  assert.equal(value.sampleSortAscending, false);
});

test('unrelated metrics reuse the ranking while epoch corrections and historical runs invalidate it', () => {
  const value = app(); value.sampleBatchSortDir = 'loss-overall-asc';
  const order = value._sampleBatchOrder();
  value.lossSeries.push({tag: 'lr/unet', points: [{step: 100, value: .1}]}); value.lossDataVersion++;
  assert.equal(value._sampleBatchOrder(), order);
  value.lossSeries[0].points = [{step: 1, value: -.1}, {step: 2, value: 0}]; value.lossDataVersion++;
  assert.notEqual(value._sampleBatchOrder(), order);
  assert.equal(value._sampleOverviewBatches()[0].id, 'b1');
  value.selectedRunDir = 'history'; value.runDetailData = {tensorboard_loss: [{tag: 'loss/epoch_average', points: [{step: 3, value: 0}]}]};
  assert.equal(value._sampleOverviewBatches()[0].id, 'b3', 'the viewed run owns the ranking');
});
