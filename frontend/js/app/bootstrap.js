/* Start Alpine only after server UI state and active translations are ready.
   Alpine's preload in index.html keeps the vendor download parallel. */
(() => {
  const uiStateReady = window.ANIMA_UI_STATE
    ? Promise.resolve(window.ANIMA_UI_STATE.ready)
    : Promise.resolve();
  Promise.all([uiStateReady, Promise.resolve(window.I18N.ready)]).then(() => {
    const script = document.createElement('script');
    const alpineUrl = '/anima-ui/js/vendor/alpine.min.js';
    script.src = window.animaUrl(alpineUrl);
    document.head.appendChild(script);
  });
})();
