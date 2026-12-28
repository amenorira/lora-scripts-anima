const test = require('node:test');
const assert = require('node:assert/strict');
const {loadFrontend, composeMixins} = require('./helpers.cjs');

test('output filename terms refine the selected category without changing checked files', () => {
  const {window} = loadFrontend(['monitor/outputs']);
  const model = {name: 'Garden-epoch-0010.safetensors', category: 'model'};
  const other = {name: 'Garden-epoch-0010.json', category: 'other'};
  const a = composeMixins(window.monitorOutputsMixin, {
    outputFiles: [model, other], outputFilter: 'models', outputFilesSelected: {[other.name]: true}, renderDashboard() {},
  });
  a.setOutputSearch(' 0010 GARDEN ');
  assert.deepEqual(a._visibleOutputFiles(), [model]);
  a.setOutputFilter('others');
  assert.deepEqual(a._visibleOutputFiles(), [other]);
  a.setOutputSearch('0011');
  assert.equal(a._visibleOutputFiles().length, 0);
  assert.deepEqual(a.outputFilesSelected, {[other.name]: true});
});

test('dataset search matches a path and subset together but keeps the active group', () => {
  const {window} = loadFrontend(['monitor/dataset-diagnostics/core']);
  const image = {name: '01.png', image: 'D:/art/01.png', subset_label: 'Winter', resolution: '1024'};
  const a = composeMixins(window.monitorDatasetDiagMixin, {
    datasetDiagData: {available: true, by_image: [image, {...image, resolution: '768'}, {...image, subset_label: 'City'}]},
    datasetDiagGroupFilter: {dim: 'resolution', key: '1024'},
  });
  a.setDatasetDiagSearch('winter art\\01');
  assert.deepEqual(a._datasetDiagContextImages(), [image]);
  a.setDatasetDiagSearch('  ');
  assert.equal(a._datasetDiagContextImages().length, 2);
});

test('layer search combines full and abbreviated names and respects the module group', () => {
  const {window} = loadFrontend(['lora-resize/simulation']);
  const layer = {name: 'transformer_blocks_12', shortName: 'attn.q', moduleGroup: 'dit'};
  const a = composeMixins(window.loraResizeSimulationMixin, {
    loraResizeSimulation: {perLayer: [layer, {...layer, moduleGroup: 'text'}]},
    loraResizeLayerSearch: 'Q  blocks_12', loraResizeLayerGroup: 'dit',
  });
  assert.deepEqual(a.loraResizeFilteredLayers, [layer]);
  a.loraResizeLayerSearch = 'blocks_13';
  assert.equal(a.loraResizeFilteredLayers.length, 0);
});
