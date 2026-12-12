const {test} = require('node:test');
const assert = require('node:assert/strict');
const {loadGlobalFrontend, composeMixins} = require('./helpers.cjs');

global.document = {getElementById: () => null};
loadGlobalFrontend(['shared/utils', 'monitor/previews', 'monitor/artifacts-render']);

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
