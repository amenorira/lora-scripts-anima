const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadGlobalFrontend, composeMixins} = require('./helpers.cjs');

global.document = {getElementById: () => null};
loadGlobalFrontend(['shared/utils', 'monitor/previews', 'monitor/artifacts/render']);

const series = (tag, points) => ({tag, points: points.map(([step, value]) => ({step, value}))});
const preview = (epoch, kind = 'epoch') => ({name: `epoch-${epoch}.png`, path: `sample/${kind}-${epoch}.png`, sample: {
  batch_id: `${kind}-${epoch}`, batch_label: `Epoch ${epoch} · Step ${epoch * 400}`, epoch, step: epoch * 400,
  stage_kind: kind, stage_value: kind === 'epoch' ? epoch : epoch * 400, prompt_index: 0, prompt_id: 'p1', seed: 42,
}});

function app() {
  return composeMixins(window.utilsMixin, window.monitorPreviewsMixin, window.monitorArtifactsRenderMixin, {
    previews: [preview(1), preview(3), preview(3, 'step')], previewsVersion: 1, lossDataVersion: 1,
    lossSeries: [series('loss/epoch', [[1, 0], [3, .0842]]), series('loss/epoch_average', [[1, .1], [2, .09], [3, .5]]),
      series('loss/timestep/epoch/low', [[1, .04], [3, .0318]])],
    monitorData: {}, currentOutputRunDir: 'output/current', selectedRunDir: null,
    t: key => key, renderDashboard() {}, _refreshIconHtml: () => '',
  });
}

test('sample losses match the exact epoch, preserve zero and gaps, and never use future epoch loss for step sampling', () => {
  const value = app(), batches = value._sampleDataModel().batches;
  assert.equal(value._sampleBatchEpochLoss(batches[0]).values.overall, 0);
  const third = value._sampleBatchEpochLoss(batches[1]);
  assert.deepEqual(third.values, {overall: .0842, low: .0318, mid: null, high: null});
  assert.equal(third.previous.overall, .09, 'the native SD epoch-average tag is accepted when loss/epoch is absent');
  assert.equal(third.previous.low, null, 'a missing epoch must not borrow an older partition value');
  assert.equal(value._sampleBatchEpochLoss(batches[2]).epoch, null);
  assert.equal(value._sampleBatchEpochLoss(batches[2]).values.overall, null);
  assert.equal(value._sampleLossChange(.1, 0), '—');
  assert.equal(value._sampleLossNumber(.000001, true), '1.0e-6');
});

test('loss detail availability belongs to the viewed run and historical values cannot leak from the live task', () => {
  const value = app(), batch = value._sampleDataModel().batches[1];
  value.sampleLossMode = 'detailed';
  assert.equal(value.sampleDetailedLossAvailable, true, 'old runs may establish availability through recorded partitions');
  value.monitorData.log_timestep_loss = false;
  assert.equal(value.sampleEffectiveLossMode, 'overall');
  value.selectedRunDir = 'output/history';
  value.runDetailData = {log_timestep_loss: true, tensorboard_loss: [series('loss/epoch_average', [[3, .25]])]};
  assert.equal(value.sampleEffectiveLossMode, 'detailed');
  assert.equal(value._sampleBatchEpochLoss(batch).values.overall, .25);
  assert.equal(value._sampleBatchEpochLoss(batch).values.low, null);
  value.runDetailData.tensorboard_loss[0].points.push({step: 4, value: .2});
  value.lossDataVersion++;
  value.previews.push(preview(4)); value.previewsVersion++;
  assert.equal(value._sampleBatchEpochLoss(value._sampleDataModel().batches.at(-1)).values.overall, .2);
});

test('shared artifact directories display each run loss in captions, ranking and comparisons', () => {
  const value = app();
  const own = preview(3), older = preview(3), step = preview(3, 'step');
  own.sample.task_id = 'current-task';
  older.path = 'sample/original.png'; older.sample.batch_id = 'original-epoch-3'; older.sample.task_id = 'original-task';
  const historical = {epoch: 3, values: {overall: .12, high: .2, mid: .1, low: .02},
    previous: {overall: .15, high: .3, mid: .2, low: .03}, detailed: true};
  older.sample.epoch_loss = historical;
  value.previews = [own, older, step]; value.previewsVersion++;
  value.sampleLossMode = 'detailed';
  value.monitorData.log_timestep_loss = false;
  assert.equal(value.sampleDetailedLossAvailable, true, 'foreign partition loss remains selectable');
  const model = value._sampleDataModel();
  const read = () => model.batches.map(batch => value._sampleBatchEpochLoss(batch));
  assert.deepEqual(read().map(loss => loss.values.overall), [.0842, .12, null]);
  assert.deepEqual(read()[1].previous, historical.previous);
  assert.match(value._sampleCardCaptionHtml(model.batches[1]), /0\.1200/);
  assert.match(value._sampleLossOverlayHtml(older), /-20\.0%/);
  value.sampleBatchSortDir = 'loss-overall-asc';
  assert.equal(value._sampleOverviewBatches()[0].id, own.sample.batch_id);
  value.sampleBatchSortDir = 'loss-low-asc';
  assert.equal(value._sampleOverviewBatches()[0].id, older.sample.batch_id);
  value.previewCompareActive = true;
  value.previewReferences = [older]; value.previewComparisonOrder = [older.path, null];
  assert.match(value._sampleLossOverlayHtml(own, true), /-29\.8%/);

  value.lossSeries[0].points = [{step: 3, value: .07}];
  assert.deepEqual(read().map(loss => loss.values.overall), [.07, .12, null], 'live metrics update only their own run');

  value.selectedRunDir = 'output/original';
  value.runDetailData = {task_id: 'original-task', tensorboard_loss: [series('loss/epoch_average', [[3, .12]])]};
  // Each API view attaches the other run's values, independently of selection.
  own.sample.epoch_loss = {epoch: 3, values: {overall: .07, high: null, mid: null, low: .0318},
    previous: {overall: null, high: null, mid: null, low: null}, detailed: true};
  delete older.sample.epoch_loss; value.previewsVersion++;
  assert.deepEqual(read().map(loss => loss.values.overall), [.07, .12, null]);
  assert.match(value._sampleLossOverlayHtml(own, true), /-41\.7%/);
});

function lossSortingApp() {
  const previews = [1, 2, 3, 4, 5].map(epoch => ({
    ...preview(epoch, epoch === 5 ? 'step' : 'epoch'),
    sample: {
      batch_id: `b${epoch}`, batch_label: `Epoch ${epoch} · Step ${epoch * 400}`, epoch, step: epoch * 400,
      stage_kind: epoch === 5 ? 'step' : 'epoch', prompt_id: 'fox', prompt_index: 0, seed: 42,
      metadata_source: 'recorded', comparable: true, condition_key: 'same',
    },
  }));
  const dense = (tag, values) => series(tag, values.flatMap((v, i) => v === null ? [] : [[i + 1, v]]));
  return composeMixins(window.utilsMixin, window.monitorPreviewsMixin, window.monitorArtifactsRenderMixin, {
    previews, previewsVersion: 1, previewStep: 3, sampleBatchId: 'b4', lossDataVersion: 1,
    monitorData: {log_timestep_loss: true}, currentOutputRunDir: 'current',
    lossSeries: [dense('loss/epoch', [.3, 0, .2, .2, .001]), dense('loss/timestep/epoch/high', [.1, .4, .2, null, 0]),
      dense('loss/timestep/epoch/mid', [.3, .2, .1, .4, 0]), dense('loss/timestep/epoch/low', [.2, .1, .3, .05, 0])],
    t: key => key, renderDashboard() {},
  });
}

test('loss ordering is ascending, keeps zero, breaks ties by recency, and leaves missing or step samples last', () => {
  const value = lossSortingApp();
  for (const [key, expected] of [
    ['overall', [2, 4, 3, 1, 5]], ['high', [1, 3, 2, 5, 4]],
    ['mid', [3, 2, 1, 4, 5]], ['low', [4, 2, 1, 3, 5]],
  ]) {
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
  const value = lossSortingApp();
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
  const value = lossSortingApp(); value.sampleBatchSortDir = 'loss-overall-asc';
  const order = value._sampleBatchOrder();
  value.lossSeries.push({tag: 'lr/unet', points: [{step: 100, value: .1}]}); value.lossDataVersion++;
  assert.equal(value._sampleBatchOrder(), order);
  value.lossSeries[0].points = [{step: 1, value: -.1}, {step: 2, value: 0}]; value.lossDataVersion++;
  assert.notEqual(value._sampleBatchOrder(), order);
  assert.equal(value._sampleOverviewBatches()[0].id, 'b1');
  value.selectedRunDir = 'history'; value.runDetailData = {tensorboard_loss: [{tag: 'loss/epoch_average', points: [{step: 3, value: 0}]}]};
  assert.equal(value._sampleOverviewBatches()[0].id, 'b3', 'the viewed run owns the ranking');
});
