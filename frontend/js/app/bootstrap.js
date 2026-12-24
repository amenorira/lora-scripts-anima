/* Start Alpine only after server UI state and active translations are ready.
   Alpine's preload in index.html keeps the vendor download parallel. */
(() => {
  const doc = typeof document !== 'undefined' ? document : null;
  const root = doc?.documentElement || null;
  let bootDone = false;
  let bootBarShown = false;
  let bootStageTimer = null;
  let bootFallbackTimer = null;

  const showBootProgress = () => {
    if (bootDone || !doc?.getElementById) return;
    const bar = doc.getElementById('pageProgress');
    const fill = doc.getElementById('pageProgressFill');
    if (!bar || !fill) return;
    bootBarShown = true;
    bar.classList.add('boot-active');
    fill.style.transform = 'scaleX(0.32)';
    bootStageTimer = setTimeout(() => {
      if (!bootDone && bar.classList.contains('boot-active')) {
        fill.style.transform = 'scaleX(0.72)';
      }
    }, 220);
  };

  const bootShowTimer = typeof setTimeout === 'function' ? setTimeout(showBootProgress, 100) : null;

  const finishBoot = () => {
    if (bootDone) return;
    bootDone = true;
    if (bootShowTimer !== null) clearTimeout(bootShowTimer);
    if (bootStageTimer !== null) clearTimeout(bootStageTimer);
    if (bootFallbackTimer !== null) clearTimeout(bootFallbackTimer);

    const reveal = () => {
      root?.setAttribute?.('data-app-boot', 'ready');
      root?.removeAttribute?.('data-sidebar-collapsed');
    };
    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(reveal);
    } else {
      reveal();
    }

    if (bootBarShown && doc?.getElementById) {
      const bar = doc.getElementById('pageProgress');
      const fill = doc.getElementById('pageProgressFill');
      if (bar && fill) {
        bar.classList.remove('boot-active');
        bar.classList.add('boot-done');
        fill.style.transform = 'scaleX(1)';
        setTimeout(() => {
          bar.classList.remove('boot-done');
          fill.style.transform = '';
        }, 380);
      }
    }
  };

  doc?.addEventListener?.('alpine:initialized', finishBoot, { once: true });
  if (typeof setTimeout === 'function') {
    bootFallbackTimer = setTimeout(finishBoot, 3500);
  }

  const uiStateReady = window.ANIMA_UI_STATE
    ? Promise.resolve(window.ANIMA_UI_STATE.ready)
    : Promise.resolve();
  Promise.all([uiStateReady, Promise.resolve(window.I18N.ready)]).then(() => {
    const script = document.createElement('script');
    const preloaded = doc?.querySelector?.('link[rel="preload"][as="script"][href*="alpine.min.js"]')?.getAttribute('href');
    script.src = preloaded || window.animaUrl('/anima-ui/js/vendor/alpine.min.js');
    document.head.appendChild(script);
  });
})();
