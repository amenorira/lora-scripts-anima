/* 训练集诊断交互式散点图聚合入口；由 dataset-diagnostics/render.js 装配。 */
window.datasetDiagnosticsScatterMixin = window.composeAppMixins({}, {
  bind: window.datasetDiagnosticsScatterBindMixin,
  dots: window.datasetDiagnosticsScatterDotsMixin,
  camera: window.datasetDiagnosticsScatterCameraMixin,
  svg: window.datasetDiagnosticsScatterSvgMixin,
  hover: window.datasetDiagnosticsScatterHoverMixin,
});
