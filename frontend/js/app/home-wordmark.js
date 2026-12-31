/* ================================================================
   home-wordmark.js — Interactive tile-displacement Canvas wordmark
   Stamps the home title onto an offscreen 2D canvas and displaces
   uniform grid slices along pointer velocity, settling back to rest
   with zero idle CPU/GPU work.
   ================================================================ */
(() => {
  const DECAY = 0.88;
  const REST_EPSILON = 0.05;
  const MAX_DPR = 2;

  function clamp(value, min, max) {
    return value < min ? min : value > max ? max : value;
  }

  function createHomeWordmark(host) {
    if (!host) return null;
    const titleEl = host.querySelector('.home-hero-title');
    const canvas = host.querySelector('.home-hero-canvas');
    if (!titleEl || !canvas || typeof canvas.getContext !== 'function') return null;

    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    const offscreen = document.createElement('canvas');
    const offCtx = offscreen.getContext('2d');
    if (!offCtx) return null;

    const reducedMotionQuery = typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-reduced-motion: reduce)')
      : null;

    let dpr = 1;
    let width = 0;
    let height = 0;
    let cellSize = 14;
    let cols = 0;
    let rows = 0;
    let offsetX = new Float32Array(0);
    let offsetY = new Float32Array(0);
    let rafId = null;
    let stampFrameId = null;
    let lastX = null;
    let lastY = null;
    let destroyed = false;

    function isReducedMotion() {
      return !!(reducedMotionQuery && reducedMotionQuery.matches);
    }

    function stopLoop() {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      lastX = null;
      lastY = null;
    }

    function deactivateCanvas() {
      stopLoop();
      host.removeAttribute('data-canvas-active');
      if (width > 0 && height > 0) {
        ctx.clearRect(0, 0, width, height);
      }
    }

    function drawStatic() {
      if (width <= 0 || height <= 0) return;
      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(offscreen, 0, 0);
    }

    function stamp() {
      if (destroyed) return;
      if (isReducedMotion()) {
        deactivateCanvas();
        return;
      }

      const rect = host.getBoundingClientRect();
      if (!rect || rect.width < 2 || rect.height < 2) {
        stopLoop();
        return;
      }

      dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
      width = Math.max(1, Math.floor(rect.width * dpr));
      height = Math.max(1, Math.floor(rect.height * dpr));
      canvas.width = width;
      canvas.height = height;
      offscreen.width = width;
      offscreen.height = height;

      const label = (titleEl.textContent || 'lora-scripts-anima').trim();
      const computed = window.getComputedStyle(host);
      const ink = computed.color || '#d4e3f8';
      const align = host.dataset.align === 'left' || computed.textAlign === 'left' ? 'left' : 'center';
      const isLeft = align === 'left';

      offCtx.clearRect(0, 0, width, height);
      offCtx.fillStyle = ink;
      offCtx.textAlign = isLeft ? 'left' : 'center';
      offCtx.textBaseline = 'alphabetic';
      if ('letterSpacing' in offCtx) {
        offCtx.letterSpacing = '-0.032em';
      }

      const horizontalPad = 0;
      const maxTextWidth = isLeft ? Math.max(1, width - horizontalPad * 2) : width * 0.94;
      let fontSize = Math.floor(height * (isLeft ? 0.78 : 0.78));
      const minFontSize = Math.round((isLeft ? 20 : 24) * dpr);
      const step = Math.max(1, Math.round(2 * dpr));

      while (fontSize > minFontSize) {
        offCtx.font = `800 ${fontSize}px "Inter", system-ui, -apple-system, "Segoe UI", sans-serif`;
        if (offCtx.measureText(label).width <= maxTextWidth) break;
        fontSize -= step;
      }
      offCtx.font = `800 ${fontSize}px "Inter", system-ui, -apple-system, "Segoe UI", sans-serif`;

      const metrics = offCtx.measureText(label);
      const ascent = metrics.actualBoundingBoxAscent || fontSize * 0.72;
      const descent = metrics.actualBoundingBoxDescent || fontSize * 0.14;
      const baselineY = (height + ascent - descent) / 2;
      offCtx.fillText(label, isLeft ? horizontalPad : width / 2, baselineY);

      const glyphHeight = Math.max(20 * dpr, ascent + descent);
      cellSize = Math.round(clamp(glyphHeight / 4.5, 7 * dpr, 14 * dpr));
      cols = Math.ceil(width / cellSize);
      rows = Math.ceil(height / cellSize);
      offsetX = new Float32Array(cols * rows);
      offsetY = new Float32Array(cols * rows);

      stopLoop();
      drawStatic();
      host.setAttribute('data-canvas-active', 'true');
    }

    function scheduleStamp() {
      if (destroyed || stampFrameId !== null) return;
      stampFrameId = requestAnimationFrame(() => {
        stampFrameId = null;
        stamp();
      });
    }

    function tick() {
      ctx.clearRect(0, 0, width, height);
      let totalDisplacement = 0;

      for (let r = 0; r < rows; r++) {
        const sy = r * cellSize;
        const sh = Math.min(cellSize, height - sy);
        const rowOffset = r * cols;
        for (let c = 0; c < cols; c++) {
          const sx = c * cellSize;
          const sw = Math.min(cellSize, width - sx);
          const idx = rowOffset + c;
          let ox = offsetX[idx] * DECAY;
          let oy = offsetY[idx] * DECAY;
          if (Math.abs(ox) < REST_EPSILON) ox = 0;
          if (Math.abs(oy) < REST_EPSILON) oy = 0;
          offsetX[idx] = ox;
          offsetY[idx] = oy;
          totalDisplacement += Math.abs(ox) + Math.abs(oy);
          ctx.drawImage(offscreen, sx, sy, sw, sh, sx + ox, sy + oy, sw, sh);
        }
      }

      if (totalDisplacement === 0) {
        rafId = null;
        drawStatic();
        return;
      }
      rafId = requestAnimationFrame(tick);
    }

    function applyImpulse(px, py, dx, dy) {
      if (width <= 0 || height <= 0 || cols <= 0 || rows <= 0) return;
      const speed = Math.min(Math.hypot(dx, dy), 76 * dpr);
      if (speed < 0.2) return;

      const radius = Math.max(56 * dpr, 0.56 * height);
      const maxOffset = 0.92 * cellSize;

      for (let r = 0; r < rows; r++) {
        const cy = (r + 0.5) * cellSize;
        const dyc = cy - py;
        if (Math.abs(dyc) > radius) continue;
        const rowOffset = r * cols;
        for (let c = 0; c < cols; c++) {
          const cx = (c + 0.5) * cellSize;
          const dxc = cx - px;
          const dist = Math.hypot(dxc, dyc);
          if (dist > radius) continue;
          const falloff = (1 - dist / radius) ** 2;
          const jitter = (Math.random() - 0.5) * speed * 0.26;
          const idx = rowOffset + c;
          offsetX[idx] = clamp(offsetX[idx] + (0.9 * dx + jitter) * falloff, -maxOffset, maxOffset);
          offsetY[idx] = clamp(offsetY[idx] + (0.75 * dy - jitter) * falloff, -maxOffset, maxOffset);
        }
      }

      if (rafId === null) {
        rafId = requestAnimationFrame(tick);
      }
    }

    function ensureActiveCanvas() {
      if (destroyed || isReducedMotion()) return false;
      if (host.getAttribute('data-canvas-active') !== 'true' || width <= 0 || height <= 0) {
        stamp();
      }
      return host.getAttribute('data-canvas-active') === 'true' && width > 0 && height > 0;
    }

    function readPointerCoords(event) {
      const rect = host.getBoundingClientRect();
      if (!rect || !rect.width || !rect.height) return null;
      return {
        x: (event.clientX - rect.left) * dpr,
        y: (event.clientY - rect.top) * dpr,
      };
    }

    function onPointerEnter(event) {
      if (!ensureActiveCanvas()) return;
      const point = readPointerCoords(event);
      if (!point) return;
      lastX = point.x;
      lastY = point.y;
    }

    function onPointerMove(event) {
      if (!ensureActiveCanvas()) return;
      const point = readPointerCoords(event);
      if (!point) return;
      if (lastX !== null && lastY !== null) {
        applyImpulse(point.x, point.y, point.x - lastX, point.y - lastY);
      }
      lastX = point.x;
      lastY = point.y;
    }

    function onPointerLeave() {
      lastX = null;
      lastY = null;
    }

    function onVisibilityChange() {
      if (document.hidden) {
        stopLoop();
        offsetX.fill(0);
        offsetY.fill(0);
        drawStatic();
      } else if (host.getAttribute('data-canvas-active') !== 'true' || width <= 0 || height <= 0) {
        scheduleStamp();
      }
    }

    function onReducedMotionChange() {
      if (isReducedMotion()) {
        deactivateCanvas();
      } else {
        scheduleStamp();
      }
    }

    host.addEventListener('pointerenter', onPointerEnter);
    host.addEventListener('pointermove', onPointerMove);
    host.addEventListener('pointerleave', onPointerLeave);
    host.addEventListener('pointercancel', onPointerLeave);
    document.addEventListener('visibilitychange', onVisibilityChange);
    if (reducedMotionQuery && typeof reducedMotionQuery.addEventListener === 'function') {
      reducedMotionQuery.addEventListener('change', onReducedMotionChange);
    }

    let resizeObserver = null;
    if (typeof ResizeObserver === 'function') {
      resizeObserver = new ResizeObserver(() => scheduleStamp());
      resizeObserver.observe(host);
    } else {
      window.addEventListener('resize', scheduleStamp);
    }

    let intersectionObserver = null;
    if (typeof IntersectionObserver === 'function') {
      intersectionObserver = new IntersectionObserver((entries) => {
        if (!entries || !entries.length) return;
        const entry = entries[entries.length - 1];
        if (!entry) return;
        if (!entry.isIntersecting) {
          stopLoop();
          offsetX.fill(0);
          offsetY.fill(0);
          drawStatic();
        } else if (host.getAttribute('data-canvas-active') !== 'true' || width <= 0 || height <= 0) {
          scheduleStamp();
        }
      });
      intersectionObserver.observe(host);
    }

    let themeObserver = null;
    if (typeof MutationObserver === 'function') {
      themeObserver = new MutationObserver(() => scheduleStamp());
      themeObserver.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ['data-theme'],
      });
    }

    const fonts = document.fonts;
    if (fonts && fonts.ready && typeof fonts.ready.then === 'function') {
      fonts.ready.then(() => scheduleStamp()).catch(() => {});
    }
    if (fonts && typeof fonts.addEventListener === 'function') {
      fonts.addEventListener('loadingdone', scheduleStamp);
    }

    scheduleStamp();

    return {
      refresh: scheduleStamp,
      destroy() {
        destroyed = true;
        stopLoop();
        if (stampFrameId !== null) {
          cancelAnimationFrame(stampFrameId);
          stampFrameId = null;
        }
        host.removeEventListener('pointerenter', onPointerEnter);
        host.removeEventListener('pointermove', onPointerMove);
        host.removeEventListener('pointerleave', onPointerLeave);
        host.removeEventListener('pointercancel', onPointerLeave);
        document.removeEventListener('visibilitychange', onVisibilityChange);
        if (reducedMotionQuery && typeof reducedMotionQuery.removeEventListener === 'function') {
          reducedMotionQuery.removeEventListener('change', onReducedMotionChange);
        }
        if (fonts && typeof fonts.removeEventListener === 'function') {
          fonts.removeEventListener('loadingdone', scheduleStamp);
        }
        if (resizeObserver) resizeObserver.disconnect();
        else window.removeEventListener('resize', scheduleStamp);
        if (intersectionObserver) intersectionObserver.disconnect();
        if (themeObserver) themeObserver.disconnect();
      },
    };
  }

  let activeInstance = null;

  function initHomeWordmark() {
    if (activeInstance) return activeInstance;
    if (typeof document === 'undefined' || typeof document.querySelector !== 'function') return null;
    const host = document.querySelector('[data-home-wordmark]');
    if (!host) return null;
    activeInstance = createHomeWordmark(host);
    return activeInstance;
  }

  window.initHomeWordmark = initHomeWordmark;
  window.createHomeWordmark = createHomeWordmark;

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading' && typeof document.addEventListener === 'function') {
      document.addEventListener('DOMContentLoaded', initHomeWordmark, { once: true });
    } else {
      initHomeWordmark();
    }
  }
})();
