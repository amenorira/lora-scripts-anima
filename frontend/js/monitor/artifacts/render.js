/* 训练样本、预览灯箱与输出文件视图聚合入口；由 monitor/render.js 装配。 */
window.monitorArtifactsRenderMixin = window.composeAppMixins({}, {
  samples: window.monitorSamplesRenderMixin,
  lightbox: window.monitorLightboxRenderMixin,
  compare: window.monitorCompareRenderMixin,
  outputs: window.monitorOutputsRenderMixin,
});
