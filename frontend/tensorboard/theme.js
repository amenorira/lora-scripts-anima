/* Follow the embedding trainer's resolved theme without reloading charts. */
(function () {
  'use strict';

  // If TensorBoard is still finishing Phase 2 background reload of older runs,
  // trigger one native soft refresh once it settles (zero iframe reload/flicker).
  (function watchInitialReload() {
    if (typeof fetch !== 'function' || !window.location?.href) return;
    const url = new URL('data/anima_reload_state', window.location.href).toString();
    let sawIncomplete = false;
    let timer = null;
    const stop = () => { if (timer !== null) { clearTimeout(timer); timer = null; } };
    const softReload = (attempts) => {
      const btn = document.querySelector('app-header-reload button.reload-button');
      if (btn && !btn.disabled) { btn.click(); return; }
      if (attempts < 30) timer = setTimeout(() => softReload(attempts + 1), 400);
    };
    const poll = async () => {
      try {
        const resp = await fetch(url, { credentials: 'same-origin', cache: 'no-store' });
        if (!resp.ok) return;
        const data = await resp.json();
        if (data?.complete) {
          if (sawIncomplete) softReload(0);
          return;
        }
        sawIncomplete = true;
        timer = setTimeout(poll, 2000);
      } catch (_) {}
    };
    window.addEventListener('pagehide', stop, { once: true });
    void poll();
  })();

  let owner;
  try {
    if (window.parent === window) return;
    owner = window.parent;
    // Access may throw for third-party, cross-origin embeds.
    if (!owner.document.documentElement) return;
  } catch (_) { return; }

  const source = owner.document.documentElement;
  const root = document.documentElement;
  const palette = {
    '--anima-theme-header-bg': '--bg-sidebar',
    '--anima-theme-header-text': '--text-primary',
    '--anima-theme-header-border': '--border-default',
    '--anima-theme-header-accent': '--accent',
  };

  function sync() {
    const theme = source.getAttribute('data-theme');
    if (!['light', 'dark', 'comfy'].includes(theme)) return;
    const colors = owner.getComputedStyle(source);
    for (const [target, token] of Object.entries(palette)) {
      const value = colors.getPropertyValue(token).trim();
      if (value) root.style.setProperty(target, value);
      else root.style.removeProperty(target);
    }
    root.dataset.animaTheme = theme;
    root.style.colorScheme = theme === 'light' ? 'light' : 'dark';
    window.dispatchEvent(new Event('anima-theme-change'));
  }

  const observer = new MutationObserver(sync);
  function connect() {
    observer.observe(source, {attributes: true, attributeFilter: ['data-theme']});
    sync();
  }
  connect();
  window.addEventListener('pagehide', () => observer.disconnect());
  window.addEventListener('pageshow', event => { if (event.persisted) connect(); });
})();
