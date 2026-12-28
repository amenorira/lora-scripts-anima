/* Restore TensorBoard preferences before its application starts. */
(function () {
  'use strict';

  const script = document.currentScript;
  const SETTINGS_KEY = 'anima-tensorboard-settings';
  const RUN_SELECTION_KEY = 'tb-run-selection';
  // Only user preferences: never collect Vaadin telemetry or arbitrary storage.
  const keys = new Set([
    '_tb_global_settings', '_tb_global_settings.timeseries',
    'notificationLastReadTimestamp', 'tb-saved-scalar-pins',
    'tb_feature_flag_storage_key', 'TF.TensorBoard.PaginatedView.limit',
    '_showDownloadLinks', '_ignoreYOutliers', '_markdownEnabled',
    RUN_SELECTION_KEY,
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

  function installRunSelection() {
    // Keep a complete map, including false, to distinguish new runs from ones
    // the user deselected. Group by experiment so unrelated lists survive.
    const experiments = new Map();
    let lastEncoded = null;
    try {
      const raw = window.localStorage.getItem(RUN_SELECTION_KEY);
      const saved = raw === null ? null : JSON.parse(raw);
      if (saved?.version === 1 && saved.experiments &&
          typeof saved.experiments === 'object' && !Array.isArray(saved.experiments)) {
        for (const [id, runs] of Object.entries(saved.experiments)) {
          if (!runs || typeof runs !== 'object' || Array.isArray(runs)) continue;
          experiments.set(id, new Map(Object.entries(runs).filter(([, value]) => typeof value === 'boolean')));
        }
        lastEncoded = raw;
      }
    } catch (error) {
      console.warn('TensorBoard run selection could not be restored', error);
    }

    function persist() {
      const encoded = JSON.stringify({version: 1, experiments: Object.fromEntries(
        [...experiments].map(([id, runs]) => [id, Object.fromEntries(runs)]))});
      if (encoded === lastEncoded) return;
      try {
        window.localStorage.setItem(RUN_SELECTION_KEY, encoded);
        lastEncoded = encoded;
      } catch (error) {
        // Viewing and selecting runs must still work if storage is unavailable.
        console.warn('TensorBoard run selection could not be saved', error);
      }
    }

    window.ANIMA_TB_RUN_SELECTION = {
      restore(previous, selection, newRuns) {
        const next = new Map(selection);
        // Only successful, complete experiment responses may prune saved runs.
        for (const [experimentId, {runs}] of Object.entries(newRuns)) {
          const saved = experiments.get(experimentId);
          const current = new Map();
          const ids = new Set(runs.map(run => run.id));
          for (const id of next.keys()) {
            if (id.startsWith(experimentId + '/') && !ids.has(id)) next.delete(id);
          }
          for (const {id} of runs) {
            const selected = previous.has(id) ? previous.get(id)
              : saved ? (saved.get(id) ?? true) : selection.get(id);
            current.set(id, selected);
            next.set(id, selected);
          }
          experiments.set(experimentId, current);
        }
        persist();
        return next;
      },
      save(selection) {
        for (const runs of experiments.values()) {
          for (const id of runs.keys()) {
            if (selection.has(id)) runs.set(id, selection.get(id));
          }
        }
        persist();
      },
    };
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

  function notifyParent(stage) {
    try {
      if (window.parent && window.parent !== window && typeof window.parent.postMessage === 'function') {
        const targetOrigin = window.location?.origin && window.location.origin !== 'null'
          ? window.location.origin : '*';
        window.parent.postMessage({ type: 'anima-tb-lifecycle', stage }, targetOrigin);
      }
    } catch (_) {}
  }

  async function start() {
    notifyParent('boot');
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
    installRunSelection();
    try {
      await loadScript(script.dataset.mainSrc);
      notifyParent('script-loaded');
    } catch (error) {
      notifyParent('error');
      throw error;
    }
  }

  void start();
})();
