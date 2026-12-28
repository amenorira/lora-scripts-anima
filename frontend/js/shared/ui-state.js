/* ================================================================
   ui-state.js — Backend-synced UI preferences & form drafts
   Loaded right after net.js and BEFORE i18n.js / feature scripts.

   Keeps browser localStorage as a fast synchronous cache while
   persisting settings and training form drafts to backend
   CONFIG_DIR/ui_state.json via /api/ui-state so changing cloud
   origins (e.g. Cloudflare Quick Tunnels / Colab proxyPort) never
   resets themes, panel widths, or LoRA training parameters.
   ================================================================ */
(function () {
  'use strict';

  if (window.ANIMA_UI_STATE) return;

  // Standalone TensorBoard uses the same queue for its own settings only.
  const options = window.ANIMA_UI_STATE_OPTIONS || {};
  const scopedKeys = Array.isArray(options.keys) ? new Set(options.keys) : null;
  const API_PATH = '/api/ui-state';
  const HYDRATE_TIMEOUT_MS = 5000;
  const KEEPALIVE_MAX_BYTES = 60000;
  const RETRY_DELAYS_MS = [2000, 6000, 15000];

  const ALLOWED_PREFIXES = ['anima-', 'anima_', 'tagEditor_'];
  const EXCLUDED_EXACT = new Set([
    'anima-tagger-task-id',
    'anima-ai-tagger-task-id',
    'anima-reg-run',
    'anima-form-train-master',
    'anima-form-train-anima',
    'anima-form-profiles-train-master',
    'anima-form-profiles-train-anima',
    'anima-form-profile-sources-v1-train-master',
    'anima-form-profile-sources-v1-train-anima',
    'anima_env_cards',
    'anima-tagger-api-settings',
    'anima-ai-caption-options',
  ]);
  const EXCLUDED_PREFIXES = ['tagEditor_draft_'];

  function isAllowedKey(key) {
    if (typeof key !== 'string' || !key || key.length > 256) return false;
    if (scopedKeys) return scopedKeys.has(key);
    if (EXCLUDED_EXACT.has(key)) return false;
    for (let i = 0; i < EXCLUDED_PREFIXES.length; i++) {
      if (key.startsWith(EXCLUDED_PREFIXES[i])) return false;
    }
    for (let i = 0; i < ALLOWED_PREFIXES.length; i++) {
      if (key.startsWith(ALLOWED_PREFIXES[i])) return true;
    }
    return false;
  }

  function sanitizeForServer(key, rawValue) {
    const str = String(rawValue);
    if (key === 'anima-theme' && str === 'vscode') return 'dark';
    if (key === 'anima-moss-workflow') {
      try {
        const parsed = JSON.parse(str);
        if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
          const clone = { ...parsed };
          if (clone.api && typeof clone.api === 'object' && !Array.isArray(clone.api)) {
            const apiCopy = { ...clone.api };
            delete apiCopy.apiKey;
            clone.api = apiCopy;
          }
          return JSON.stringify(clone);
        }
      } catch (_) {}
    }
    return str;
  }

  function mergeIntoLocal(key, serverValue, existingLocalValue) {
    if (key === 'anima-moss-workflow' && typeof existingLocalValue === 'string' && existingLocalValue) {
      try {
        const localKey = JSON.parse(existingLocalValue)?.api?.apiKey;
        if (typeof localKey === 'string' && localKey) {
          const serverObj = JSON.parse(serverValue);
          if (serverObj && typeof serverObj === 'object' && !Array.isArray(serverObj)) {
            serverObj.api = (serverObj.api && typeof serverObj.api === 'object' && !Array.isArray(serverObj.api))
              ? { ...serverObj.api, apiKey: localKey }
              : { apiKey: localKey };
            return JSON.stringify(serverObj);
          }
        }
      } catch (_) {}
    }
    return serverValue;
  }

  function getLocalStorage() {
    try { return typeof localStorage !== 'undefined' ? localStorage : null; }
    catch (_) { return null; }
  }

  function listStorageKeys(storage) {
    if (!storage) return [];
    const keys = [];
    try {
      if (typeof storage.length === 'number' && typeof storage.key === 'function') {
        for (let i = 0; i < storage.length; i++) {
          const k = storage.key(i);
          if (typeof k === 'string') keys.push(k);
        }
        return keys;
      }
      return Object.keys(storage);
    } catch (_) {
      return [];
    }
  }

  const storage = getLocalStorage();
  const state = {
    exists: false,
    hydrated: false,
    loaded: false,
    ready: Promise.resolve(),
    isAllowedKey,
    sanitizeForServer,
    flush: () => Promise.resolve(false),
  };

  if (!storage) {
    window.ANIMA_UI_STATE = state;
    return;
  }

  let _hydrating = false;
  let _hydratedFromServer = false;
  let _flushing = false;
  let _flushTimer = null;
  let _retryCount = 0;
  let _seedPromise = null;
  let _inFlightPromise = null;
  let _inFlightSet = new Map();
  let _inFlightRemove = new Set();
  const _lastSynced = new Map();
  const _pendingSet = new Map();
  const _pendingRemove = new Set();

  let _rawGetItem = (k) => storage.getItem(k);
  let _rawSetItem = (k, v) => storage.setItem(k, v);
  let _rawRemoveItem = (k) => storage.removeItem(k);

  function withHydrating(fn) {
    _hydrating = true;
    try { return fn(); }
    finally { _hydrating = false; }
  }

  function apiUrl() {
    if (options.apiPath) return options.apiPath;
    return typeof window.animaUrl === 'function' ? window.animaUrl(API_PATH) : API_PATH;
  }

  function debounceDelayMs() {
    return (options.remote || (typeof window.isRemoteOrigin === 'function' && window.isRemoteOrigin())) ? 1500 : 600;
  }

  function scheduleFlush(delayMs = debounceDelayMs()) {
    if (_flushTimer !== null) clearTimeout(_flushTimer);
    _flushTimer = setTimeout(() => {
      _flushTimer = null;
      return flush({ keepalive: false });
    }, delayMs);
  }

  function recordSet(key, rawValue) {
    if (_hydrating || !isAllowedKey(key)) return;
    const sanitized = sanitizeForServer(key, rawValue);
    if (_hydratedFromServer && _lastSynced.has(key) && _lastSynced.get(key) === sanitized && !_pendingRemove.has(key)) {
      _pendingSet.delete(key);
      return;
    }
    _retryCount = 0;
    _pendingRemove.delete(key);
    _pendingSet.set(key, sanitized);
    scheduleFlush();
  }

  function recordRemove(key) {
    if (_hydrating || !isAllowedKey(key)) return;
    _pendingSet.delete(key);
    if (!_hydratedFromServer || _lastSynced.has(key) || _inFlightSet.has(key)) {
      _retryCount = 0;
      _pendingRemove.add(key);
      scheduleFlush();
    }
  }

  function recordClear() {
    if (_hydrating) return;
    listStorageKeys(storage).filter(isAllowedKey).forEach((key) => {
      _pendingSet.delete(key);
      _pendingRemove.add(key);
    });
    if (_pendingRemove.size) {
      _retryCount = 0;
      scheduleFlush();
    }
  }

  function installObserver() {
    const canWrapProto = typeof Storage !== 'undefined'
      && Storage.prototype
      && typeof Storage.prototype.setItem === 'function'
      && (storage instanceof Storage);

    if (canWrapProto) {
      const origGet = Storage.prototype.getItem;
      const origSet = Storage.prototype.setItem;
      const origRemove = Storage.prototype.removeItem;
      const origClear = Storage.prototype.clear;
      _rawGetItem = (k) => origGet.call(storage, k);
      _rawSetItem = (k, v) => origSet.call(storage, k, v);
      _rawRemoveItem = (k) => origRemove.call(storage, k);

      Storage.prototype.setItem = function (k, v) {
        const res = origSet.call(this, k, v);
        if (this === storage) recordSet(String(k), String(v));
        return res;
      };
      Storage.prototype.removeItem = function (k) {
        const res = origRemove.call(this, k);
        if (this === storage) recordRemove(String(k));
        return res;
      };
      Storage.prototype.clear = function () {
        if (this === storage) recordClear();
        return origClear.call(this);
      };
      return;
    }

    if (typeof storage.setItem === 'function') {
      const origSet = storage.setItem.bind(storage);
      _rawSetItem = origSet;
      storage.setItem = (k, v) => {
        const res = origSet(k, v);
        recordSet(String(k), String(v));
        return res;
      };
    }
    if (typeof storage.removeItem === 'function') {
      const origRemove = storage.removeItem.bind(storage);
      _rawRemoveItem = origRemove;
      storage.removeItem = (k) => {
        const res = origRemove(k);
        recordRemove(String(k));
        return res;
      };
    }
    if (typeof storage.clear === 'function') {
      const origClear = storage.clear.bind(storage);
      storage.clear = () => {
        recordClear();
        return origClear();
      };
    }
  }

  function restoreDelta(sentSet, sentRemove) {
    sentSet.forEach((val, key) => {
      if (!_pendingSet.has(key) && !_pendingRemove.has(key)) _pendingSet.set(key, val);
    });
    sentRemove.forEach((key) => {
      if (!_pendingSet.has(key) && !_pendingRemove.has(key)) _pendingRemove.add(key);
    });
  }

  function utf8ByteLength(text) {
    return typeof TextEncoder !== 'undefined'
      ? new TextEncoder().encode(text).length
      : text.length * 3;
  }

  function sendKeepaliveBeacon() {
    if (typeof fetch !== 'function') return;
    if (_flushTimer !== null) { clearTimeout(_flushTimer); _flushTimer = null; }
    // Combine any in-flight non-keepalive delta with pending edits so closing
    // the tab mid-request never drops the latest change.
    const mergedSet = new Map(_inFlightSet);
    const mergedRemove = new Set(_inFlightRemove);
    _pendingRemove.forEach((k) => { mergedSet.delete(k); mergedRemove.add(k); });
    _pendingSet.forEach((v, k) => { mergedRemove.delete(k); mergedSet.set(k, v); });
    if (!mergedSet.size && !mergedRemove.size) return;

    _pendingSet.clear();
    _pendingRemove.clear();
    const bodyObj = {};
    if (mergedSet.size) bodyObj.set = Object.fromEntries(mergedSet.entries());
    if (mergedRemove.size) bodyObj.remove = Array.from(mergedRemove);
    const bodyText = JSON.stringify(bodyObj);
    try {
      fetch(apiUrl(), {
        method: 'PATCH',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: bodyText,
        keepalive: utf8ByteLength(bodyText) <= KEEPALIVE_MAX_BYTES,
      }).catch(() => {});
    } catch (_) {}
  }

  function flush({ keepalive = false } = {}) {
    if (keepalive) {
      sendKeepaliveBeacon();
      return Promise.resolve(true);
    }
    if (_flushTimer !== null) {
      clearTimeout(_flushTimer);
      _flushTimer = null;
    }
    if (_flushing) return _inFlightPromise || Promise.resolve(true);
    if (!_pendingSet.size && !_pendingRemove.size) return Promise.resolve(true);
    if (typeof fetch !== 'function') return Promise.resolve(false);

    const run = (async () => {
      _flushing = true;
      let retryableFailure = false;
      try {
        // Ensure one-time initial migration completes before incremental PATCHes.
        if (_seedPromise) {
          try { await _seedPromise; } catch (_) {}
        }
        if (!_pendingSet.size && !_pendingRemove.size) return true;

        const sentSet = new Map(_pendingSet);
        const sentRemove = new Set(_pendingRemove);
        _pendingSet.clear();
        _pendingRemove.clear();
        _inFlightSet = sentSet;
        _inFlightRemove = sentRemove;

        const bodyObj = {};
        if (sentSet.size) bodyObj.set = Object.fromEntries(sentSet.entries());
        if (sentRemove.size) bodyObj.remove = Array.from(sentRemove);

        let resp;
        try {
          resp = await fetch(apiUrl(), {
            method: 'PATCH',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(bodyObj),
          });
        } catch (_) {
          restoreDelta(sentSet, sentRemove);
          retryableFailure = true;
          return false;
        }

        // 4xx (validation/auth/size error): do not retry infinitely.
        if (resp && resp.status >= 400 && resp.status < 500) {
          _retryCount = 0;
          return false;
        }
        if (!resp || !resp.ok) {
          restoreDelta(sentSet, sentRemove);
          retryableFailure = true;
          return false;
        }

        const payload = await resp.json().catch(() => null);
        if (payload && payload.status === 'success') {
          state.exists = true;
          _hydratedFromServer = true;
          _retryCount = 0;
          sentSet.forEach((val, key) => _lastSynced.set(key, val));
          sentRemove.forEach((key) => _lastSynced.delete(key));
          return true;
        }
        restoreDelta(sentSet, sentRemove);
        retryableFailure = true;
        return false;
      } finally {
        _inFlightSet = new Map();
        _inFlightRemove = new Set();
        _flushing = false;
        if (retryableFailure) {
          if (_retryCount < RETRY_DELAYS_MS.length) {
            scheduleFlush(RETRY_DELAYS_MS[_retryCount++]);
          }
          // Once retries are exhausted, stay quiet until the next user edit or pagehide.
        } else if (_pendingSet.size || _pendingRemove.size) {
          scheduleFlush();
        }
      }
    })();

    _inFlightPromise = run;
    return run;
  }

  function applyDomBootHints(entries) {
    if (scopedKeys) return;
    if (typeof document === 'undefined' || !document.documentElement) return;
    const root = document.documentElement;
    if (Object.prototype.hasOwnProperty.call(entries, 'anima-theme')) {
      const t = entries['anima-theme'] === 'vscode' ? 'dark' : (entries['anima-theme'] || 'comfy');
      const prefersDark = typeof window.matchMedia === 'function'
        && window.matchMedia('(prefers-color-scheme: dark)').matches;
      const resolved = (t === 'light' || t === 'dark' || t === 'comfy') ? t : (prefersDark ? 'dark' : 'light');
      root.setAttribute?.('data-theme', resolved);
    } else if (!_pendingSet.has('anima-theme')) {
      root.setAttribute?.('data-theme', 'comfy');
    }
    if (Object.prototype.hasOwnProperty.call(entries, 'anima-panel-w')) {
      const pw = parseInt(entries['anima-panel-w'], 10);
      if (pw >= 300 && pw <= 760) root.style?.setProperty?.('--panel-w', pw + 'px');
    } else {
      root.style?.removeProperty?.('--panel-w');
    }
  }

  function collectLocalSnapshot() {
    const snapshot = {};
    listStorageKeys(storage).forEach((key) => {
      if (!isAllowedKey(key)) return;
      let val = null;
      try { val = _rawGetItem(key); } catch (_) { return; }
      if (typeof val === 'string') snapshot[key] = sanitizeForServer(key, val);
    });
    return snapshot;
  }

  function seedServerFromLocal() {
    const snapshot = collectLocalSnapshot();
    if (!Object.keys(snapshot).length || typeof fetch !== 'function') return null;
    _seedPromise = (async () => {
      try {
        const resp = await fetch(apiUrl(), {
          method: 'PUT',
          credentials: 'same-origin',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ entries: snapshot, only_if_missing: true }),
        });
        if (!resp || !resp.ok) return;
        const body = await resp.json().catch(() => null);
        if (body && body.status === 'success' && body.data?.exists) {
          state.exists = true;
          _hydratedFromServer = true;
          const persisted = body.data.entries || snapshot;
          Object.entries(persisted).forEach(([k, v]) => {
            if (typeof v === 'string' && !_pendingSet.has(k) && !_pendingRemove.has(k)) {
              _lastSynced.set(k, sanitizeForServer(k, v));
            }
          });
        }
      } catch (_) {
      } finally {
        _seedPromise = null;
      }
    })();
    return _seedPromise;
  }

  async function hydrateFromServer() {
    if (typeof fetch !== 'function') {
      state.hydrated = true;
      return;
    }
    let timer = null;
    let controller = null;
    try {
      const options = { method: 'GET', credentials: 'same-origin', cache: 'no-store' };
      if (typeof AbortController !== 'undefined') {
        controller = new AbortController();
        options.signal = controller.signal;
      }
      const timeoutPromise = new Promise((_, reject) => {
        timer = setTimeout(() => {
          try { controller?.abort(); } catch (_) {}
          reject(new Error('UI state fetch timeout'));
        }, HYDRATE_TIMEOUT_MS);
      });
      const resp = await Promise.race([fetch(apiUrl(), options), timeoutPromise]);
      if (timer !== null) { clearTimeout(timer); timer = null; }
      if (!resp || !resp.ok) return;
      const body = await resp.json().catch(() => null);
      if (!body || body.status !== 'success' || !body.data || typeof body.data !== 'object') return;

      const data = body.data;
      state.loaded = !data.corrupt;
      if (data.exists && data.entries && typeof data.entries === 'object') {
        state.exists = true;
        _hydratedFromServer = true;
        const entries = data.entries;
        const existingKeys = listStorageKeys(storage);
        withHydrating(() => {
          existingKeys.forEach((key) => {
            if (!isAllowedKey(key)) return;
            if (!Object.prototype.hasOwnProperty.call(entries, key)
                && !_pendingSet.has(key) && !_pendingRemove.has(key)) {
              try { _rawRemoveItem(key); } catch (_) {}
            }
          });
          _lastSynced.clear();
          Object.entries(entries).forEach(([key, val]) => {
            if (!isAllowedKey(key) || typeof val !== 'string') return;
            _lastSynced.set(key, sanitizeForServer(key, val));
            if (_pendingSet.has(key) || _pendingRemove.has(key)) return;
            let prev = null;
            try { prev = _rawGetItem(key); } catch (_) {}
            try { _rawSetItem(key, mergeIntoLocal(key, val, prev)); } catch (_) {}
          });
        });
        applyDomBootHints(entries);

        const serverLocale = entries['anima-locale'];
        if (!scopedKeys && typeof serverLocale === 'string' && serverLocale && window.I18N) {
          try {
            await Promise.resolve(window.I18N.ready);
            if (window.I18N.getLocale && window.I18N.getLocale() !== serverLocale
                && typeof window.I18N.setLocale === 'function') {
              await window.I18N.setLocale(serverLocale);
            }
          } catch (_) {}
        }
      } else if (!data.corrupt) {
        state.exists = false;
        _hydratedFromServer = true;
        seedServerFromLocal();
      }
    } catch (_) {
      // Never block UI startup if backend is unreachable.
    } finally {
      if (timer !== null) clearTimeout(timer);
      state.hydrated = true;
    }
  }

  installObserver();
  state.flush = flush;
  state.ready = hydrateFromServer();

  if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    window.addEventListener('pagehide', () => flush({ keepalive: true }));
    // Keep _lastSynced consistent when another browser tab edits localStorage.
    window.addEventListener('storage', (event) => {
      if (!event || (event.storageArea && event.storageArea !== storage)) return;
      if (event.key === null) {
        _lastSynced.clear();
        return;
      }
      if (!isAllowedKey(event.key)) return;
      if (event.newValue === null) _lastSynced.delete(event.key);
      else _lastSynced.set(event.key, sanitizeForServer(event.key, event.newValue));
    });
  }

  window.ANIMA_UI_STATE = state;
})();
