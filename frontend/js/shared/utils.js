/* ================================================================
   utils.js — 跨模块共享的前端工具（mixin + 全局常量）
   由 app.js 的 _mixinSources 合并进 animaApp 组件；脚本本身必须
   在所有使用方（monitor-render / environment-render / training-core 等）
   之前加载，见 index.html 的 script 顺序。
   ================================================================ */

// 训练类型 → 字段分组映射（config.js 与 training-core.js 共用）
window.TRAIN_GROUP_MAP = { 'sdxl-lora': 'sdxl', 'anima-lora': 'anima', 'krea2-lora': 'krea2', 'moss-image-lora': 'moss_image' };

window.mountWorkspaceTemplate = (() => {
  const pending = new WeakMap();
  return (host, url, errorText, childrenOnly = false) => {
    if (host.dataset.mounted === '1') return;
    if (!pending.has(host)) {
      const request = (async () => {
        const resolvedUrl = window.animaUrl(url);
        const response = await fetch(resolvedUrl);
        if (!response.ok) throw new Error(errorText);
        host.innerHTML = await response.text();
        if (childrenOnly) for (const child of host.children) Alpine.initTree(child);
        else Alpine.initTree(host);
        host.dataset.mounted = '1';
      })().finally(() => pending.delete(host));
      pending.set(host, request);
    }
    return pending.get(host);
  };
})();

window.utilsMixin = {
  // Canonical HTML escape (text content & "-delimited attributes).
  // Handles null/undefined/0 correctly.
  esc(s) { if (s == null) return ''; return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); },

  _refreshIconHtml() {
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M20 7v5h-5M4 17v-5h5"/><path d="M5.6 8a7 7 0 0 1 11.5-1.8L20 12M4 12l2.9 5.8A7 7 0 0 0 18.4 16"/></svg>';
  },

  // Keep fast manual refreshes visible without delaying the request itself.
  _showRefreshFeedback(kind, onEnd) {
    const flag = kind + 'RefreshFeedback';
    const timer = '_' + kind + 'RefreshFeedbackTimer';
    this[flag] = true;
    clearTimeout(this[timer]);
    this[timer] = setTimeout(() => {
      this[flag] = false;
      this[timer] = null;
      onEnd?.();
    }, 800);
  },

  animaUrl(path) {
    return window.animaUrl(path);
  },

  copyToClipboard(text) {
    return window.copyToClipboard(text);
  },

  nativePickerUrl(type) {
    const params = new URLSearchParams({
      picker_type: type,
      title: this.t(`nativePicker.${type}.title`),
    });
    if (type !== 'folder') {
      params.set('file_type_label', this.t(`nativePicker.${type}.files`));
      params.set('all_files_label', this.t('nativePicker.allFiles'));
    }
    return this.animaUrl('/api/pick_file?' + params);
  },

  _notifyNativePickerFailure(body) {
    const msg = String(body?.message || '');
    if (msg.indexOf('unavailable') !== -1) {
      this.toast(this.t('common.localPickerNA'), 'error');
    } else if (body?.status === 'cancelled' || msg.indexOf('cancelled') !== -1) {
      this.toast(this.t('common.localPickerCancelled'));
    } else {
      this.toast(this.localizeApiError?.(body, 'common.localPickerNA') || msg || this.t('common.localPickerNA'), 'error');
    }
  },

  // Fixed API failures use stable codes; unknown and third-party errors retain
  // their original message. Parameters are text and must still be escaped by
  // callers that insert the returned string into HTML.
  localizeApiError(payload, fallbackKey = 'common.requestFailed', fallbackTextOrOptions, options) {
    const opts = (fallbackTextOrOptions && typeof fallbackTextOrOptions === 'object')
      ? fallbackTextOrOptions
      : (options && typeof options === 'object' ? options : {});
    const fallbackText = typeof fallbackTextOrOptions === 'string' ? fallbackTextOrOptions : opts.fallbackText;
    const prefixes = Array.isArray(opts.prefixes) && opts.prefixes.length ? opts.prefixes : ['errors'];
    const body = payload && typeof payload === 'object' ? payload : {};
    const data = body.data && typeof body.data === 'object' ? body.data : {};
    const code = body.error_code || data.errorCode || body.errorCode;
    if (code) {
      const params = body.error_params || data.errorParams || {};
      for (const prefix of prefixes) {
        const key = `${prefix}.${code}`;
        const translated = this.t(key);
        if (typeof translated === 'string' && translated && translated !== key) {
          return String(translated).replace(/\{([A-Za-z0-9_]+)\}/g, (match, name) =>
            Object.hasOwn(params, name) && params[name] != null ? String(params[name]) : match);
        }
      }
    }
    return body.message || this.t(fallbackKey, fallbackText) || fallbackText || fallbackKey;
  },

  // Keep low-level diagnostics separate from the localized action message.
  apiErrorDetails(payload) {
    const body = payload && typeof payload === 'object' ? payload : {};
    const data = body.data && typeof body.data === 'object' ? body.data : {};
    const details = body.error_details ?? data.errorDetails;
    if (details == null || details === '') return '';
    return typeof details === 'string' ? details : JSON.stringify(details, null, 2);
  },

  // monitor 命名空间 i18n 快捷包装：带点的 key 原样传，否则补 'monitor.' 前缀。
  tMonitor(key, fb) {
    const fullKey = key.includes('.') ? key : ('monitor.' + key);
    return this.t(fullKey, fb) || fb || key;
  },
};
