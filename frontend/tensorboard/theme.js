/* Follow the embedding trainer's resolved theme without reloading charts. */
(function () {
  'use strict';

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
