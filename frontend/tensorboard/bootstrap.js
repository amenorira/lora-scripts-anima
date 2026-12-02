/* Restore TensorBoard preferences before its application starts. */
(function () {
  'use strict';

  const script = document.currentScript;
  const SETTINGS_KEY = 'anima-tensorboard-settings';
  // Only user preferences: never collect Vaadin telemetry or arbitrary storage.
  const keys = new Set([
    '_tb_global_settings', '_tb_global_settings.timeseries',
    'notificationLastReadTimestamp', 'tb-saved-scalar-pins',
    'tb_feature_flag_storage_key', 'TF.TensorBoard.PaginatedView.limit',
    '_showDownloadLinks', '_ignoreYOutliers', '_markdownEnabled',
  ]);

  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const el = document.createElement('script');
      el.src = src;
      el.onload = resolve;
      el.onerror = reject;
      document.head.appendChild(el);
    });
  }

  function readSettings(storage) {
    const raw = storage.getItem(SETTINGS_KEY);
    if (raw === null) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error('Invalid TensorBoard preferences');
    }
    return Object.fromEntries(Object.entries(parsed).filter(([k, v]) => keys.has(k) && typeof v === 'string'));
  }

  function connect(owner) {
    const storage = window.localStorage;
    const target = owner.localStorage;
    const proto = window.Storage.prototype;
    const get = proto.getItem;
    const set = proto.setItem;
    const remove = proto.removeItem;
    const clear = proto.clear;
    const saved = readSettings(target);

    if (saved !== null) {
      keys.forEach(key => {
        if (Object.hasOwn(saved, key)) set.call(storage, key, saved[key]);
        else remove.call(storage, key);
      });
    } else if (owner.ANIMA_UI_STATE.loaded) {
      // Upgrade an existing installation even when ui_state.json already exists.
      const initial = {};
      keys.forEach(key => {
        const value = get.call(storage, key);
        if (value !== null) initial[key] = value;
      });
      target.setItem(SETTINGS_KEY, JSON.stringify(initial));
    }

    function persist(key, value) {
      // Merge with the latest snapshot so another TensorBoard tab's other keys survive.
      const next = readSettings(target) || {};
      if (value === null) delete next[key];
      else next[key] = value;
      const encoded = JSON.stringify(next);
      if (target.getItem(SETTINGS_KEY) !== encoded) target.setItem(SETTINGS_KEY, encoded);
    }

    proto.setItem = function (key, value) {
      const result = set.call(this, key, value);
      if (this === storage && keys.has(String(key))) persist(String(key), String(value));
      return result;
    };
    proto.removeItem = function (key) {
      const result = remove.call(this, key);
      if (this === storage && keys.has(String(key))) persist(String(key), null);
      return result;
    };
    proto.clear = function () {
      const result = clear.call(this);
      if (this === storage) target.setItem(SETTINGS_KEY, '{}');
      return result;
    };
    // Removing the iframe also flushes its owner's pending changes.
    if (owner !== window) {
      window.addEventListener('pagehide', () => owner.ANIMA_UI_STATE.flush({ keepalive: true }));
    }
  }

  async function start() {
    try {
      let owner = window;
      try {
        if (window.parent !== window && window.parent.ANIMA_UI_STATE) owner = window.parent;
      } catch (_) { /* Standalone or cross-origin embedding uses its own queue. */ }
      if (!owner.ANIMA_UI_STATE) {
        window.ANIMA_UI_STATE_OPTIONS = {
          keys: [SETTINGS_KEY], apiPath: script.dataset.apiUrl,
          remote: !['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname),
        };
        await loadScript(script.dataset.uiStateSrc);
      }
      await owner.ANIMA_UI_STATE.ready;
      connect(owner);
    } catch (error) {
      // Preference storage being unavailable must not prevent viewing training logs.
      console.warn('TensorBoard preferences could not be restored', error);
    }
    await loadScript(script.dataset.mainSrc);
  }

  void start();
})();
