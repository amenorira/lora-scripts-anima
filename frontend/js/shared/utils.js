/* ================================================================
   utils.js — 跨模块共享的前端工具（mixin + 全局常量）
   由 app.js 的 _mixinSources 合并进 animaApp 组件；脚本本身必须
   在所有使用方（monitor-render / environment-render / training-core 等）
   之前加载，见 index.html 的 script 顺序。
   ================================================================ */

// 训练类型 → 字段分组映射（config.js 与 training-core.js 共用）
window.TRAIN_GROUP_MAP = { 'sdxl-lora': 'sdxl', 'anima-lora': 'anima', 'krea2-lora': 'krea2', 'moss-image-lora': 'moss_image' };

window.formatMessage = (template, params, missing) => template.replace(/\{(\w+)\}/g, (match, key) =>
  Object.hasOwn(params, key) && params[key] != null ? String(params[key]) : missing ?? match);

// 普通列表按空白拆词，所有关键词都要命中，允许跨列、乱序和两种路径分隔符。
window.createTextMatcher = query => {
  const normalize = value => String(value ?? '').toLowerCase().replaceAll('\\', '/');
  const terms = normalize(query).match(/\S+/g);
  if (!terms) return () => true;
  return value => {
    const text = normalize(value);
    return terms.every(term => text.includes(term));
  };
};

window.directoryPathKey = path => String(path || '').replaceAll('\\', '/').replace(/\/+$/, '');

// 目录名可以任意取。通常给末尾和两级父目录留位置，多条路径同尾时再往前找到区别。
window.directoryPathParts = (path, peers = []) => {
  const parts = [...path.matchAll(/[^\\/]+/g)];
  const start = i => i <= 0 ? 0 : parts[i].index - 1;
  const normalized = window.directoryPathKey(path);
  let shared = parts.length;
  for (const other of peers) {
    if (other === normalized) continue;
    while (shared > 1 && other.endsWith(normalized.slice(start(shared - 1)))) shared--;
  }
  const cut = start(Math.min(parts.length - 3, shared - 1));
  const end = shared < parts.length ? start(shared) : path.length;
  return { prefix: path.slice(0, cut), context: path.slice(cut, end), common: path.slice(end) };
};

window.workspaceLogLine = line => {
  if (typeof line !== 'string') return line;
  const prefix = line.match(/^\[([^\]]+)\]\s*/);
  return {time: prefix?.[1] || '--:--:--', level: 'info', message: prefix ? line.slice(prefix[0].length) : line};
};

window.workspaceLogEntries = (lines, parse) => {
  const occurrences = new Map();
  return lines.map(raw => {
    const occurrence = occurrences.get(raw) || 0;
    occurrences.set(raw, occurrence + 1);
    return {...parse(raw), key: JSON.stringify([raw, occurrence])};
  });
};

// First placement must settle before enabling the tab transition.
window.syncTabIndicator = (bar, active, indicator, previous, first = !bar.classList.contains('indicator-ready')) => {
  const l = active.offsetLeft, w = active.offsetWidth;
  if (!first && previous?.l === l && previous.w === w) return previous;
  if (first) bar.classList.add('no-anim');
  indicator.style.width = w + 'px';
  indicator.style.transform = 'translateX(' + l + 'px)';
  if (first) {
    void indicator.offsetWidth;
    bar.classList.remove('no-anim');
    bar.classList.add('indicator-ready');
  }
  return {l, w};
};

window.AnimaMenu = {
  place(menu, rect, left, upward) {
    // 分数缩放时，整 CSS 像素仍可能落在半个物理像素上，动画结束重绘时文字会跳动。
    const dpr = window.devicePixelRatio || 1;
    const px = value => Math.round(value * dpr) / dpr + 'px';
    menu.style.position = 'fixed';
    menu.style.left = px(left);
    menu.style.top = upward ? 'auto' : px(rect.bottom + 4);
    menu.style.bottom = upward ? px(window.innerHeight - rect.top + 4) : 'auto';
  },
  fit(menu, state) {
    const rect = menu.getBoundingClientRect();
    state.x = Math.max(4, Math.min(state.x, window.innerWidth - rect.width - 4));
    state.y = Math.max(4, Math.min(state.y, window.innerHeight - rect.height - 4));
  },
  buttons(menu, selector = 'button') {
    return Array.from(menu.querySelectorAll(selector)).filter(button => !button.disabled && !button.hidden
      && button.getAttribute?.('aria-disabled') !== 'true' && (!button.getClientRects || button.getClientRects().length));
  },
  navigate(event, selector, focusOptions) {
    if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const buttons = this.buttons(event.currentTarget, selector);
    if (!buttons.length) return;
    const index = buttons.indexOf(document.activeElement), down = event.key === 'ArrowDown';
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? buttons.length - 1
      : index < 0 ? (down ? 0 : buttons.length - 1)
      : (index + (down ? 1 : -1) + buttons.length) % buttons.length;
    buttons[next].focus(focusOptions);
  },
};

// Download alongside the workspace's other prerequisites. Leave DOM and
// Alpine initialization to the caller, once its settings/parent are ready.
window.fetchWorkspaceTemplate = (() => {
  const downloads = new Map();
  return url => {
    if (!downloads.has(url)) {
      const request = (async () => {
        const response = await fetch(window.animaUrl(url));
        if (!response.ok) {
          downloads.delete(url);
          return null;
        }
        return response.text();
      })().catch(error => {
        downloads.delete(url);
        throw error;
      });
      // A route change or a failed prerequisite may skip the mount entirely.
      request.catch(() => {});
      downloads.set(url, request);
    }
    return downloads.get(url);
  };
})();

window.mountWorkspaceTemplate = (() => {
  const pending = new WeakMap();
  return (host, template, errorText, childrenOnly = false) => {
    if (host.dataset.mounted === '1') return;
    if (!pending.has(host)) {
      const request = (async () => {
        const html = await (typeof template === 'string' ? window.fetchWorkspaceTemplate(template) : template);
        if (html === null) throw new Error(errorText);
        host.innerHTML = html;
        if (childrenOnly) for (const child of host.children) Alpine.initTree(child);
        else Alpine.initTree(host);
        host.dataset.mounted = '1';
      })().finally(() => pending.delete(host));
      pending.set(host, request);
    }
    return pending.get(host);
  };
})();

window.escHtml = function escHtml(s) {
  if (s == null) return '';
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
};

window.escapeJsString = function escapeJsString(s) {
  if (s == null) return '';
  return String(s).replace(/\\/g, '\\\\').replace(/'/g, "\\'").replace(/\r/g, '\\r')
    .replace(/\n/g, '\\n').replace(/\u2028/g, '\\u2028').replace(/\u2029/g, '\\u2029');
};

window.formatBytes = (() => {
  const MODES = {
    fixed1: {
      empty: '0 B',
      units: ['B', 'KB', 'MB', 'GB'],
      format: (v, i) => v.toFixed(i > 0 ? 1 : 0),
    },
    adaptive: {
      empty: '0 B',
      units: ['B', 'KB', 'MB', 'GB', 'TB'],
      format: v => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)),
    },
    compact: {
      empty: '',
      units: ['KB', 'MB', 'GB'],
      startExp: 1,
      format: (v, i, n) => i === 0 ? String(Math.max(1, Math.round(n / 1024))) : String(Math.round(v * 10) / 10),
    },
    dict: {
      empty: '',
      units: ['B', 'KB', 'MB'],
      format: (v, i) => i >= 2 ? v.toFixed(1) : String(i === 1 ? Math.round(v) : v),
    },
    default: {
      empty: '—',
      units: ['B', 'KB', 'MB', 'GB', 'TB'],
      allowZero: true,
      format: (v, i) => i >= 3 ? v.toFixed(2) : i >= 1 ? v.toFixed(1) : String(Math.round(v)),
    },
  };
  return function formatBytes(bytes, options) {
    const spec = MODES[options && options.mode] || MODES.default;
    const missing = bytes === null || bytes === undefined || bytes === '';
    const n = Number(bytes);
    if (missing || !Number.isFinite(n) || (spec.allowZero ? n < 0 : n <= 0)) return spec.empty;
    const startExp = spec.startExp || 0;
    let idx = 0;
    for (let i = spec.units.length - 1; i >= 0; i--) {
      if (n >= 1024 ** (startExp + i)) { idx = i; break; }
    }
    return spec.format(n / (1024 ** (startExp + idx)), idx, n) + ' ' + spec.units[idx];
  };
})();

window.readSavedSettings = (storageKey, defaults, { enums = {}, exclude = [], allowEmptyNumber = false } = {}) => {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(storageKey) || '{}'); } catch (_) {}
  if (!saved || typeof saved !== 'object' || Array.isArray(saved)) return {};
  const excluded = new Set(exclude);
  const result = {};
  for (const [key, value] of Object.entries(saved)) {
    if (!Object.hasOwn(defaults, key) || excluded.has(key) || value == null) continue;
    const defaultVal = defaults[key];
    const compatible = typeof defaultVal === 'string' ? typeof value === 'string'
      : typeof defaultVal === 'boolean' ? typeof value === 'boolean'
        : typeof defaultVal === 'number'
          ? (allowEmptyNumber && value === '') || (typeof value !== 'boolean' && value !== '' && Number.isFinite(Number(value)))
          : true;
    if (!compatible) continue;
    if (Object.hasOwn(enums, key) && !enums[key].includes(value)) continue;
    result[key] = value;
  }
  return result;
};

// Static fields resolve these keys per locale. Dynamic menus resolve them on display.
window.selectBadge = (key, tone = '') => ({ textKey: `selectBadge.${key}`, tone });

// 按字段（或映射表 slot）切换实时主题订阅，可选透传 owner。
window.syncRealtimeTopic = function syncRealtimeTopic(ctx, key, nextTopic, slot = null, owner = undefined) {
  const target = slot == null ? ctx : (ctx[key] ||= {});
  const prop = slot == null ? key : slot;
  const normalized = nextTopic || null;
  const previous = target[prop] || null;
  if (previous === normalized) return;
  if (previous) {
    if (owner !== undefined) ctx.realtimeUnsubscribe(previous, owner);
    else ctx.realtimeUnsubscribe(previous);
  }
  target[prop] = normalized;
  if (normalized) {
    if (owner !== undefined) ctx.realtimeSubscribe(normalized, owner);
    else ctx.realtimeSubscribe(normalized);
  }
};

window.utilsMixin = {
  // Canonical HTML escape for text and quoted attributes.
  // Handles null/undefined/0 correctly.
  esc(s) { return window.escHtml(s); },
  escapeAttr(s) { return window.escHtml(s); },
  escapeJsString(s) { return window.escapeJsString(s); },

  formatBytes(bytes, options) { return window.formatBytes(bytes, options); },

  renderToolResourceBar(elementId, onUpdate) {
    if (!window.resourceBar || !elementId) return;
    const translate = (key, fallback) => this.tMonitor(key, fallback);
    window.resourceBar.render(elementId, {
      gpu: this.gpuInfo,
      sys: this.sysInfo,
      t: translate,
      locale: this.locale,
      localeRevision: this.localeRevision,
      selectedGpuIndex: this.selectedGpuIndex,
      onSelect: index => {
        this.selectedGpuIndex = index;
        if (typeof onUpdate === 'function') onUpdate();
        else this.renderToolResourceBar(elementId);
      },
    });
  },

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

  _clearRefreshFeedback(kind) {
    const flag = kind + 'RefreshFeedback';
    const timer = '_' + kind + 'RefreshFeedbackTimer';
    if (this[timer] != null && typeof clearTimeout === 'function') {
      clearTimeout(this[timer]);
    }
    this[timer] = null;
    this[flag] = false;
  },

  animaUrl(path) {
    return window.animaUrl(path);
  },

  async copyWithToast(text, copied = 'common.copied', failed = 'common.failed') {
    try {
      await window.copyToClipboard(text);
    } catch {
      return this.toast(this.t(failed), 'error');
    }
    this.toast(this.t(copied));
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

  async pickNativePath(type, isCurrent, apply) {
    if (this._nativePickerBusy) return;
    this._nativePickerBusy = true;
    let body;
    try {
      body = await (await fetch(this.nativePickerUrl(type))).json();
    } catch {
      if (isCurrent()) this.toast(this.t('common.localPickerNA'), 'error');
      return;
    } finally {
      this._nativePickerBusy = false;
    }
    if (!isCurrent()) return;
    if (body?.status === 'success' && body.data?.path) return apply(body.data.path);
    if (body?.status === 'busy') return;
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
    const code = body.error_code || data.errorCode || data.error_code || body.errorCode;
    if (code) {
      const params = body.error_params || body.errorParams || data.errorParams || data.error_params || {};
      for (const prefix of prefixes) {
        const key = `${prefix}.${code}`;
        const translated = this.t(key);
        if (typeof translated === 'string' && translated && translated !== key) {
          return window.formatMessage(translated, params);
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
