const {
  loadFrontend,
  createMemoryStorage,
  composeMixins,
} = require('./helpers.cjs');

function makeLoraResizeHarness({ fetchImpl, realtimeState = 'online', realtimeReady = true } = {}) {
  const localStorage = createMemoryStorage();
  const sessionStorage = createMemoryStorage();
  const timers = new Map();
  let nextTimerId = 1;
  const ctx = loadFrontend(['shared/realtime', 'lora-resize/index'], {
    window: {},
    localStorage,
    sessionStorage,
    console,
    fetch: fetchImpl || (async () => ({ ok: true, status: 200, json: async () => ({ status: 'success', data: {} }) })),
    document: {
      getElementById: () => ({ dataset: { mounted: '1' } }),
    },
    setTimeout: (fn, ms) => {
      const id = nextTimerId++;
      timers.set(id, { type: 'timeout', fn, ms });
      return id;
    },
    clearTimeout: id => { timers.delete(id); },
    setInterval: (fn, ms) => {
      const id = nextTimerId++;
      timers.set(id, { type: 'interval', fn, ms });
      return id;
    },
    clearInterval: id => { timers.delete(id); },
    requestAnimationFrame: fn => {
      const id = nextTimerId++;
      timers.set(id, { type: 'raf', fn });
      return id;
    },
    cancelAnimationFrame: id => { timers.delete(id); },
  });

  const toasts = [];
  const confirms = [];
  const subscriptions = [];
  const unsubscriptions = [];

  const app = composeMixins(ctx.window.utilsMixin, ctx.window.realtimeMixin, ctx.window.loraResizeMixin);
  app.currentRoute = 'lora-resize';
  app.locale = 'zh-CN';
  app.localeRevision = 1;
  app.realtimeState = realtimeState;
  app.realtimeReady = realtimeReady;
  app.t = key => key;
  app.toast = (msg, tone) => toasts.push({ msg, tone });
  app.openConfirm = async opts => {
    confirms.push(opts);
    return 'cancel';
  };
  app.realtimeSubscribe = topic => subscriptions.push(topic);
  app.realtimeUnsubscribe = topic => unsubscriptions.push(topic);
  app.loraResizeRenderControls = () => {};
  app.renderLoraResizeResourceBar = () => {};
  app.setPreviewMediaPaused = () => {};
  app.scheduleRender = () => {};
  app.localizeApiError = (res, fallback) => res?.message || fallback;
  app.apiErrorDetails = () => '';

  return { app, ctx, localStorage, sessionStorage, timers, toasts, confirms, subscriptions, unsubscriptions };
}

module.exports = { makeLoraResizeHarness };
