/* Basic feedback with dismissible errors and pausable lifetimes.
   The existing toast(message, type) API remains valid. */
(function () {
  'use strict';

  const CLOSE_SVG = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" aria-hidden="true"><path d="m18 6-12 12M6 6l12 12"/></svg>';
  const ICON_SVGS = {
    success: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="m9 12 2 2 4-4"/></svg>',
    warning: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M10.3 4.1 2.1 18.3A1.8 1.8 0 0 0 3.7 21h16.6a1.8 1.8 0 0 0 1.6-2.7L13.7 4.1a2 2 0 0 0-3.4 0Z"/><path d="M12 9v5m0 3v.5"/></svg>',
    error: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 8v5m0 3v.5"/></svg>',
    info: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8v.5"/></svg>',
  };

  function createNotifications(container, translate) {
    const records = new Map();
    let liveSeq = 0;
    const text = key => translate('notifications.' + key);
    const announce = (type, message) => {
      const statusLive = document.getElementById?.('toastLiveStatus');
      const alertLive = document.getElementById?.('toastLiveAlert');
      const target = type === 'error' ? alertLive : statusLive;
      const other = type === 'error' ? statusLive : alertLive;
      if (!target) return;
      const seq = ++liveSeq;
      if (other) other.textContent = '';
      target.textContent = '';
      requestAnimationFrame(() => {
        if (seq === liveSeq) target.textContent = message;
      });
    };
    const stop = record => {
      if (record.timer !== null) {
        clearTimeout(record.timer);
        record.remaining = Math.max(0, record.remaining - (Date.now() - record.started));
        record.timer = null;
      }
    };
    const start = record => {
      if (!records.has(record.key) || record.persistent || record.hovered || record.focused || record.timer !== null) return;
      record.started = Date.now();
      record.timer = setTimeout(() => dismiss(record.key), record.remaining);
    };
    function dismiss(key) {
      const record = records.get(key);
      if (!record) return;
      stop(record);
      records.delete(key);
      const hadFocus = record.node.contains(document.activeElement);
      record.node.inert = true;
      record.node.classList.add('out');
      // Leave room for the short exit, including when reduced motion is enabled.
      const remove = () => record.node.remove();
      const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      const duration = parseFloat(getComputedStyle(record.node).getPropertyValue('--duration-toast-exit')) || 150;
      if (reduced) remove(); else setTimeout(remove, duration);
      if (hadFocus) {
        const target = records.values().next().value?.node.querySelector('.toast-close') || record.previousFocus;
        if (target?.isConnected && !target.closest('[inert]') && target.getClientRects().length) {
          target.focus({ preventScroll: true });
        } else document.getElementById('mainContent')?.focus({ preventScroll: true });
      }
    }

    function show(message, type = '', options = {}) {
      message = String(message ?? '');
      type = String(type ?? '');
      const detailsText = options.details || (message.length > 220 || message.split('\n').length > 3 ? message : '');
      const duration = Math.max(0, options.duration ?? (type === 'error' ? 8000 : type === 'warning' ? 6000 : 2800));
      const persistent = options.persistent ?? false;
      const hasExplicitKey = options.key !== undefined;
      const key = hasExplicitKey ? options.key : Symbol();

      // Deduplicate identical active (type, message) toasts by refreshing timer
      // instead of stacking duplicate DOM banners.
      const existing = hasExplicitKey
        ? records.get(key)
        : Array.from(records.values()).find(r => r.type === type && r.message === message && r.detailsText === detailsText);
      if (existing && existing.type === type && existing.message === message && existing.detailsText === detailsText) {
        stop(existing);
        existing.persistent = persistent;
        existing.remaining = duration;
        start(existing);
        return existing.node;
      }
      if (hasExplicitKey && records.has(key)) dismiss(key);

      const displayMessage = detailsText === message ? message.split('\n')[0].slice(0, 180) + (message.length > 180 ? '…' : '') : message;
      const node = document.createElement('div');
      const multiline = !!detailsText || displayMessage.includes('\n');
      node.className = 'toast' + (type ? ' ' + type : '') + (multiline ? ' is-multiline' : '') + (detailsText ? ' has-details' : '');
      const content = document.createElement('div');
      content.className = 'toast-content';
      const messageNode = document.createElement('div');
      messageNode.className = 'toast-message';
      messageNode.textContent = displayMessage;
      content.appendChild(messageNode);
      if (detailsText) {
        const details = document.createElement('details');
        details.className = 'toast-details';
        const summary = document.createElement('summary');
        summary.textContent = text('details');
        const pre = document.createElement('pre');
        pre.textContent = detailsText;
        details.append(summary, pre); content.appendChild(details);
      }
      const record = {
        key, type, message, detailsText, node, persistent,
        remaining: duration,
        started: 0, timer: null, hovered: false, focused: false,
        previousFocus: document.activeElement,
      };
      const close = document.createElement('button');
      close.type = 'button';
      close.className = 'btn-icon toast-close';
      close.innerHTML = CLOSE_SVG;
      close.setAttribute('aria-label', text('dismiss'));
      close.title = text('dismiss');
      close.addEventListener('click', () => dismiss(key));
      const icon = document.createElement('span');
      icon.className = 'toast-symbol'; icon.setAttribute('aria-hidden', 'true');
      icon.innerHTML = ICON_SVGS[type] || ICON_SVGS.info;
      node.append(icon, content, close);
      node.addEventListener('mouseenter', () => { record.hovered = true; stop(record); });
      node.addEventListener('mouseleave', () => { record.hovered = false; start(record); });
      node.addEventListener('focusin', () => { record.focused = true; stop(record); });
      node.addEventListener('focusout', event => {
        if (node.contains(event.relatedTarget)) return;
        record.focused = false; start(record);
      });
      records.set(key, record);
      container.appendChild(node);
      announce(type, displayMessage);
      start(record);
      return node;
    }
    return { show, dismiss };
  }

  let center = null;
  window.AnimaUI.createNotifications = createNotifications;
  window.AnimaUI.placeNotifications = () => {
    const container = document.getElementById('toastContainer');
    const parent = window.AnimaUI.topDialog() || document.body;
    if (container && container.parentElement !== parent) {
      for (const id of ['toastLiveStatus', 'toastLiveAlert']) {
        const live = document.getElementById(id);
        if (live) live.textContent = '';
      }
      parent.appendChild(container);
    }
  };
  window.AnimaUI.notify = (message, type, options, translate) => {
    window.AnimaUI.placeNotifications();
    if (!center) center = createNotifications(document.getElementById('toastContainer'), translate);
    return center.show(message, type, options);
  };
  window.AnimaUI.dismissNotification = key => center?.dismiss(key);
})();
