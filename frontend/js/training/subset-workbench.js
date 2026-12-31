/* ================================================================
   subset-workbench.js — Floating Subset Orb + Subset Configuration Workbench
   Composes with datasetRepeatMixin and trainingTimestepPreview without
   altering their data contracts or backend APIs.
   ================================================================ */
(() => {
const SUBSET_ORB_STORAGE_KEY = 'anima-subset-orb-pos-v1';
const SUBSET_ORB_SIZE = 52;
const SUBSET_ORB_MARGIN = 14;
const SUBSET_ORB_DRAG_THRESHOLD = 5;
const SUBSET_ORB_RING_RADIUS = 21;
const SUBSET_ORB_RING_CIRC = 2 * Math.PI * SUBSET_ORB_RING_RADIUS;
const SUBSET_ORB_PEEK_MAX = 8;
const SUBSET_OFFSET_SLIDER_SNAP_ZERO = 0.04;
const SUBSET_ORB_COLORS = [
  'var(--subset-color-1)',
  'var(--subset-color-2)',
  'var(--subset-color-3)',
  'var(--subset-color-4)',
  'var(--subset-color-5)',
  'var(--subset-color-6)',
  'var(--subset-color-7)',
  'var(--subset-color-8)',
  'var(--subset-color-9)',
  'var(--subset-color-10)',
];

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function loadSavedOrbPosition() {
  try {
    if (typeof localStorage === 'undefined') return null;
    const raw = localStorage.getItem(SUBSET_ORB_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return null;
    const side = ['left', 'right', 'top', 'bottom'].includes(parsed.side) ? parsed.side : 'right';
    const yRatio = Number.isFinite(Number(parsed.yRatio)) ? clamp(Number(parsed.yRatio), 0, 1) : 0.08;
    const xRatio = Number.isFinite(Number(parsed.xRatio)) ? clamp(Number(parsed.xRatio), 0, 1) : yRatio;
    return { side, yRatio, xRatio };
  } catch (_) {
    return null;
  }
}

function saveOrbPosition(side, yRatio, xRatio) {
  try {
    if (typeof localStorage === 'undefined') return;
    const payload = {
      side,
      yRatio: Number(clamp(yRatio, 0, 1).toFixed(4)),
    };
    if (side === 'top' || side === 'bottom') {
      payload.xRatio = Number(clamp(xRatio, 0, 1).toFixed(4));
    }
    localStorage.setItem(SUBSET_ORB_STORAGE_KEY, JSON.stringify(payload));
  } catch (_) { /* Storage may be disabled in private contexts. */ }
}

function getOrbContainerBounds() {
  const winW = typeof window !== 'undefined' && Number.isFinite(window.innerWidth) ? window.innerWidth : 1280;
  const winH = typeof window !== 'undefined' && Number.isFinite(window.innerHeight) ? window.innerHeight : 800;
  const scroller = typeof document !== 'undefined' ? document.getElementById('mainContent') : null;
  let left = 0;
  let top = 0;
  let width = winW;
  let height = winH;
  if (scroller && typeof scroller.getBoundingClientRect === 'function') {
    const rect = scroller.getBoundingClientRect();
    if (rect.width > 0 && rect.height > 0) {
      left = rect.left;
      top = rect.top;
      width = scroller.clientWidth > 0 ? scroller.clientWidth : rect.width;
      height = scroller.clientHeight > 0 ? scroller.clientHeight : rect.height;
    }
  }
  const minX = Math.round(left + SUBSET_ORB_MARGIN);
  const maxX = Math.max(minX, Math.round(left + width - SUBSET_ORB_SIZE - SUBSET_ORB_MARGIN));
  const minY = Math.round(top + SUBSET_ORB_MARGIN);
  const maxY = Math.max(minY, Math.round(top + height - SUBSET_ORB_SIZE - SUBSET_ORB_MARGIN));
  return {
    left,
    top,
    width,
    height,
    minX,
    maxX,
    minY,
    maxY,
  };
}

function resolveAnchoredCoords(side, yRatio, xRatio, bounds) {
  const spanX = Math.max(0, bounds.maxX - bounds.minX);
  const spanY = Math.max(0, bounds.maxY - bounds.minY);
  const ry = clamp(Number.isFinite(yRatio) ? yRatio : 0.08, 0, 1);
  const rx = clamp(Number.isFinite(xRatio) ? xRatio : ry, 0, 1);
  if (side === 'left') return { x: bounds.minX, y: Math.round(bounds.minY + spanY * ry) };
  if (side === 'top') return { x: Math.round(bounds.minX + spanX * rx), y: bounds.minY };
  if (side === 'bottom') return { x: Math.round(bounds.minX + spanX * rx), y: bounds.maxY };
  return { x: bounds.maxX, y: Math.round(bounds.minY + spanY * ry) };
}

function snapCoordsToEdge(x, y, bounds) {
  const clampedX = clamp(x, bounds.minX, bounds.maxX);
  const clampedY = clamp(y, bounds.minY, bounds.maxY);
  const distLeft = Math.abs(clampedX - bounds.minX);
  const distRight = Math.abs(bounds.maxX - clampedX);
  const distTop = Math.abs(clampedY - bounds.minY);
  const distBottom = Math.abs(bounds.maxY - clampedY);
  const minDist = Math.min(distLeft, distRight, distTop, distBottom);

  let side = 'right';
  if (minDist === distLeft) side = 'left';
  else if (minDist === distRight) side = 'right';
  else if (minDist === distTop) side = 'top';
  else side = 'bottom';

  const spanX = Math.max(1, bounds.maxX - bounds.minX);
  const spanY = Math.max(1, bounds.maxY - bounds.minY);
  const xRatio = clamp((clampedX - bounds.minX) / spanX, 0, 1);
  const yRatio = clamp((clampedY - bounds.minY) / spanY, 0, 1);
  const coords = resolveAnchoredCoords(side, yRatio, xRatio, bounds);
  return {
    side,
    yRatio: side === 'top' || side === 'bottom' ? xRatio : yRatio,
    xRatio,
    x: coords.x,
    y: coords.y,
  };
}

function quantizeOffsetSliderValue(raw, fine = false) {
  const clamped = clamp(Number(raw) || 0, -1, 1);
  if (Math.abs(clamped) <= SUBSET_OFFSET_SLIDER_SNAP_ZERO) return 0;
  const step = fine ? 0.01 : 0.05;
  const snapped = Math.round(clamped / step) * step;
  return Number(clamp(snapped, -1, 1).toFixed(2));
}

window.subsetWorkbenchMixin = {
  // ── Workbench & Orb State ──────────────────────────────
  subsetWorkbenchOpen: false,
  subsetWorkbenchSelectedName: '',

  subsetOrbSide: 'right',
  subsetOrbYRatio: 0.08,
  subsetOrbXRatio: 0.92,
  subsetOrbLeft: 0,
  subsetOrbTop: 0,
  subsetOrbReady: false,
  subsetOrbDragging: false,
  subsetOrbSnapping: false,
  subsetOrbPeekOpen: false,
  subsetOrbPeekPlacement: '',
  _subsetOrbInitialized: false,
  _subsetOrbSuppressClick: false,
  _subsetOrbPeekTimer: null,
  _subsetOrbSnapTimer: null,
  _subsetOrbResizeObserver: null,
  _subsetOrbResizeHandler: null,
  _subsetOrbDragCleanup: null,
  _subsetOffsetSliderCleanup: null,

  // Expose pure helpers for direct unit testing.
  _subsetWorkbenchHelpers: {
    SUBSET_ORB_STORAGE_KEY,
    SUBSET_ORB_RING_CIRC,
    SUBSET_ORB_PEEK_MAX,
    SUBSET_ORB_COLORS,
    resolveAnchoredCoords,
    snapCoordsToEdge,
    quantizeOffsetSliderValue,
  },

  subsetColorForIndex(index, total = null) {
    const idx = Math.max(0, Number(index) || 0);
    const count = total ?? (this.datasetRepeatSubsets ? this.datasetRepeatSubsets().length : 0);
    const len = SUBSET_ORB_COLORS.length;
    if (count > len && idx === count - 1 && idx % len === 0) {
      return SUBSET_ORB_COLORS[1];
    }
    return SUBSET_ORB_COLORS[idx % len];
  },

  subsetColorForName(name) {
    const subsets = this.datasetRepeatSubsets ? this.datasetRepeatSubsets() : [];
    const idx = subsets.findIndex(item => item.name === name);
    return this.subsetColorForIndex(idx < 0 ? 0 : idx, subsets.length);
  },

  subsetOrbVisible() {
    return !!(
      this.currentRoute
      && this.currentRoute.startsWith('train-')
      && this._trainFormMountedRoute === this.currentRoute
    );
  },

  subsetOrbState() {
    if (this.stepEstimateLoading || this.datasetRepeatStaleDir?.() || this.datasetRepeatApplying) return 'loading';
    if (this.datasetRepeatLocked?.()) return 'locked';
    const subsets = this.datasetRepeatSubsets ? this.datasetRepeatSubsets() : [];
    if (!subsets.length) return 'empty';
    return subsets.length === 1 ? 'single' : 'multi';
  },

  subsetOrbSegments() {
    const subsets = this.datasetRepeatSubsets ? this.datasetRepeatSubsets() : [];
    if (!subsets.length) return [];
    if (subsets.length === 1) {
      return [{
        name: subsets[0].name,
        color: this.subsetColorForIndex(0),
        dasharray: `${SUBSET_ORB_RING_CIRC.toFixed(2)} ${SUBSET_ORB_RING_CIRC.toFixed(2)}`,
        dashoffset: '0',
        ratio: 1,
      }];
    }
    const counts = subsets.map(subset => Math.max(0, Number(this.datasetRepeatSamples?.(subset) || 0)));
    const total = counts.reduce((sum, val) => sum + val, 0);
    const gap = Math.min(2.6, SUBSET_ORB_RING_CIRC / (subsets.length * 4));
    const usable = Math.max(1, SUBSET_ORB_RING_CIRC - gap * subsets.length);
    const ratios = subsets.map((_, index) => (total > 0 ? counts[index] / total : 1 / subsets.length));
    const rawArcs = ratios.map(ratio => Math.max(1.5, usable * ratio));
    const rawTotal = rawArcs.reduce((sum, arc) => sum + arc, 0);
    const scale = rawTotal > usable ? usable / rawTotal : 1;
    let cursor = 0;
    return subsets.map((subset, index) => {
      const ratio = ratios[index];
      const arc = rawArcs[index] * scale;
      const segment = {
        name: subset.name,
        color: this.subsetColorForIndex(index, subsets.length),
        dasharray: `${arc.toFixed(2)} ${(SUBSET_ORB_RING_CIRC - arc).toFixed(2)}`,
        dashoffset: (-cursor).toFixed(2),
        ratio,
      };
      cursor += arc + gap;
      return segment;
    });
  },

  subsetOrbRingHtml() {
    const state = this.subsetOrbState();
    const locked = state === 'locked';
    const track = state === 'empty'
      ? '<circle class="subset-orb-ring-empty" cx="26" cy="26" r="21"></circle>'
      : '<circle class="subset-orb-ring-track" cx="26" cy="26" r="21"></circle>';
    let body = '';
    if (state === 'loading') {
      body = '<circle class="subset-orb-ring-spin" cx="26" cy="26" r="21"></circle>';
    } else if (state !== 'empty') {
      body = this.subsetOrbSegments().map(seg => {
        const stroke = locked ? 'var(--text-tertiary)' : seg.color;
        const opacity = locked ? ' opacity="0.45"' : '';
        return `<circle class="subset-orb-ring-seg" cx="26" cy="26" r="21" stroke="${stroke}"${opacity} stroke-dasharray="${seg.dasharray}" stroke-dashoffset="${seg.dashoffset}"></circle>`;
      }).join('');
    }
    return `<svg class="subset-orb-ring" viewBox="0 0 52 52" aria-hidden="true">${track}${body}</svg>`;
  },

  subsetOrbBadgeTone() {
    if (this.datasetRepeatHasInvalidRow?.() || this.datasetRepeatFailureText?.()) return 'danger';
    if (this.timestepOffsetSupported?.() && this.subsetTimestepOffsetHasLarge?.()) return 'warning';
    if (this.datasetRepeatHasDraft?.()) return 'changed';
    if (this.timestepOffsetSupported?.() && this.subsetTimestepOffsetActiveCount?.() > 0) return 'accent';
    return '';
  },

  subsetOrbCenterText() {
    const state = this.subsetOrbState();
    const count = (this.datasetRepeatSubsets ? this.datasetRepeatSubsets() : []).length;
    if (state === 'loading') return count > 0 ? String(count) : '';
    if (state === 'locked') return '';
    return String(count);
  },

  subsetOrbStatusKey() {
    const state = this.subsetOrbState();
    if (state === 'loading') return 'subsetWorkbench.statusScanning';
    if (state === 'locked') return 'subsetWorkbench.statusLocked';
    if (this.datasetRepeatHasDraft?.()) return 'subsetWorkbench.statusPending';
    if (this.timestepOffsetSupported?.() && this.subsetTimestepOffsetActiveCount?.() > 0) {
      return 'subsetWorkbench.statusOffset';
    }
    return '';
  },

  subsetOrbAriaLabel() {
    const count = (this.datasetRepeatSubsets ? this.datasetRepeatSubsets() : []).length;
    return this._datasetRepeatText('subsetWorkbench.orbLabel', { count });
  },

  subsetOrbPeekItems() {
    const subsets = this.datasetRepeatSubsets ? this.datasetRepeatSubsets() : [];
    const showOffsets = !!this.timestepOffsetSupported?.();
    const multi = subsets.length > 1;
    const visible = subsets.length > SUBSET_ORB_PEEK_MAX ? subsets.slice(0, SUBSET_ORB_PEEK_MAX) : subsets;
    const items = visible.map((subset, index) => {
      const parsed = this.datasetRepeatParse(subset);
      const offsetNum = showOffsets ? this.subsetTimestepOffsetNumber(subset.name) : 0;
      return {
        name: subset.name,
        displayName: parsed.state === 'dirty' && parsed.nextName ? parsed.nextName : subset.name,
        color: this.subsetColorForIndex(index, subsets.length),
        imagesText: this._datasetRepeatText('datasetRepeat.imagesCount', { count: Number(subset.image_count || 0) }),
        shareText: multi ? this.datasetRepeatShare(subset) : '',
        repeats: parsed.repeats,
        dirty: parsed.state === 'dirty',
        invalid: parsed.state === 'invalid',
        offsetNum,
        offsetText: offsetNum === 0 ? '' : `${offsetNum > 0 ? '+' : ''}${offsetNum}`,
        offsetWarn: Math.abs(offsetNum) > 0.5,
      };
    });
    const hidden = subsets.slice(SUBSET_ORB_PEEK_MAX);
    if (hidden.length) {
      const hiddenImages = hidden.reduce((sum, subset) => sum + Number(subset.image_count || 0), 0);
      const hiddenSamples = hidden.reduce((sum, subset) => sum + this.datasetRepeatSamples(subset), 0);
      const totalSamples = this.datasetRepeatTotalSamples();
      items.push({
        name: '__orb_peek_more__',
        displayName: this._datasetRepeatText('subsetWorkbench.peekMore', { count: hidden.length }),
        color: 'transparent',
        imagesText: this._datasetRepeatText('datasetRepeat.imagesCount', { count: hiddenImages }),
        shareText: totalSamples > 0 ? `${((hiddenSamples / totalSamples) * 100).toFixed(1)}%` : '',
        repeats: 0,
        dirty: false,
        invalid: false,
        offsetNum: 0,
        offsetText: '',
        offsetWarn: false,
        isOverflow: true,
      });
    }
    return items;
  },

  subsetOrbPeekHasOffset() {
    if (!this.timestepOffsetSupported?.()) return false;
    const subsets = this.datasetRepeatSubsets ? this.datasetRepeatSubsets() : [];
    return subsets.slice(0, SUBSET_ORB_PEEK_MAX).some(subset => this.subsetTimestepOffsetNumber(subset.name) !== 0);
  },

  subsetOrbPeekClass(boundsOverride = null) {
    const bounds = boundsOverride || getOrbContainerBounds();
    const centerX = this.subsetOrbLeft + SUBSET_ORB_SIZE / 2;
    const centerY = this.subsetOrbTop + SUBSET_ORB_SIZE / 2;
    const midX = bounds.left + bounds.width / 2;
    const midY = bounds.top + bounds.height / 2;
    const classes = [];
    if (this.subsetOrbSide === 'top') {
      classes.push('orb-peek--below', centerX > midX ? 'orb-peek--align-end' : 'orb-peek--align-start');
    } else if (this.subsetOrbSide === 'bottom') {
      classes.push('orb-peek--above', centerX > midX ? 'orb-peek--align-end' : 'orb-peek--align-start');
    } else if (this.subsetOrbSide === 'left') {
      classes.push('orb-peek--right', centerY > midY ? 'orb-peek--valign-end' : 'orb-peek--valign-start');
    } else {
      classes.push('orb-peek--left', centerY > midY ? 'orb-peek--valign-end' : 'orb-peek--valign-start');
    }
    return classes.join(' ');
  },

  // ── Orb Positioning & Drag Lifecycle ───────────────────
  initSubsetOrb() {
    if (!this._subsetOrbInitialized) {
      this._subsetOrbInitialized = true;
      const saved = loadSavedOrbPosition();
      if (saved) {
        this.subsetOrbSide = saved.side;
        this.subsetOrbYRatio = saved.yRatio;
        this.subsetOrbXRatio = saved.xRatio;
      } else {
        this.subsetOrbSide = 'right';
        this.subsetOrbYRatio = 0.08;
        this.subsetOrbXRatio = 0.92;
      }
    }
    this.updateSubsetOrbPosition();
    if (typeof window !== 'undefined' && typeof window.addEventListener === 'function' && !this._subsetOrbResizeHandler) {
      this._subsetOrbResizeHandler = () => {
        if (this.subsetOrbVisible() && !this.subsetOrbDragging) this.updateSubsetOrbPosition();
      };
      window.addEventListener('resize', this._subsetOrbResizeHandler, { passive: true });
    }
    const scroller = typeof document !== 'undefined' ? document.getElementById('mainContent') : null;
    if (scroller && typeof ResizeObserver === 'function' && !this._subsetOrbResizeObserver) {
      this._subsetOrbResizeObserver = new ResizeObserver(() => {
        if (this.subsetOrbVisible() && !this.subsetOrbDragging) this.updateSubsetOrbPosition();
      });
      this._subsetOrbResizeObserver.observe(scroller);
    }
  },

  disposeSubsetOrb() {
    clearTimeout(this._subsetOrbPeekTimer);
    this._subsetOrbPeekTimer = null;
    clearTimeout(this._subsetOrbSnapTimer);
    this._subsetOrbSnapTimer = null;
    this.subsetOrbPeekOpen = false;
    this.subsetOrbDragging = false;
    this.subsetOrbSnapping = false;
    this._subsetOrbSuppressClick = false;
    if (typeof this._subsetOrbDragCleanup === 'function') {
      this._subsetOrbDragCleanup();
      this._subsetOrbDragCleanup = null;
    }
    if (typeof this._subsetOffsetSliderCleanup === 'function') {
      this._subsetOffsetSliderCleanup();
      this._subsetOffsetSliderCleanup = null;
    }
    if (this._subsetOrbResizeHandler && typeof window !== 'undefined' && typeof window.removeEventListener === 'function') {
      window.removeEventListener('resize', this._subsetOrbResizeHandler);
      this._subsetOrbResizeHandler = null;
    }
    if (this._subsetOrbResizeObserver) {
      this._subsetOrbResizeObserver.disconnect();
      this._subsetOrbResizeObserver = null;
    }
  },

  updateSubsetOrbPosition(boundsOverride = null) {
    const bounds = boundsOverride || getOrbContainerBounds();
    const coords = resolveAnchoredCoords(this.subsetOrbSide, this.subsetOrbYRatio, this.subsetOrbXRatio, bounds);
    this.subsetOrbLeft = coords.x;
    this.subsetOrbTop = coords.y;
    this.subsetOrbReady = true;
    this.subsetOrbPeekPlacement = this.subsetOrbPeekClass(bounds);
  },

  subsetOrbHoverEnter() {
    if (this.subsetOrbDragging || this.subsetWorkbenchOpen) return;
    clearTimeout(this._subsetOrbPeekTimer);
    this._subsetOrbPeekTimer = null;
    this.subsetOrbPeekPlacement = this.subsetOrbPeekClass();
    this.subsetOrbPeekOpen = true;
  },

  subsetOrbHoverLeave() {
    clearTimeout(this._subsetOrbPeekTimer);
    this._subsetOrbPeekTimer = setTimeout(() => {
      this._subsetOrbPeekTimer = null;
      this.subsetOrbPeekOpen = false;
    }, 80);
  },

  handleSubsetOrbPointerDown(event) {
    if (event.button !== undefined && event.button !== 0) return;
    const target = event.currentTarget;
    if (!target) return;
    const startClientX = event.clientX;
    const startClientY = event.clientY;
    const startLeft = this.subsetOrbLeft;
    const startTop = this.subsetOrbTop;
    const pointerId = event.pointerId;
    let moved = false;
    const bounds = getOrbContainerBounds();

    clearTimeout(this._subsetOrbSnapTimer);
    this._subsetOrbSnapTimer = null;
    this.subsetOrbSnapping = false;

    const onMove = (moveEvent) => {
      if (pointerId !== undefined && moveEvent.pointerId !== pointerId) return;
      const dx = moveEvent.clientX - startClientX;
      const dy = moveEvent.clientY - startClientY;
      if (!moved && Math.hypot(dx, dy) < SUBSET_ORB_DRAG_THRESHOLD) return;
      if (!moved) {
        moved = true;
        this.subsetOrbDragging = true;
        this.subsetOrbPeekOpen = false;
        clearTimeout(this._subsetOrbPeekTimer);
        this._subsetOrbPeekTimer = null;
        try { target.setPointerCapture?.(pointerId); } catch (_) {}
      }
      this.subsetOrbLeft = Math.round(clamp(startLeft + dx, bounds.minX, bounds.maxX));
      this.subsetOrbTop = Math.round(clamp(startTop + dy, bounds.minY, bounds.maxY));
    };

    const cleanup = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      this._subsetOrbDragCleanup = null;
      try { target.releasePointerCapture?.(pointerId); } catch (_) {}
    };

    const onUp = (upEvent) => {
      if (pointerId !== undefined && upEvent.pointerId !== pointerId) return;
      cleanup();
      if (!moved) return;
      this.subsetOrbDragging = false;
      this._subsetOrbSuppressClick = true;
      setTimeout(() => { this._subsetOrbSuppressClick = false; }, 0);
      const latestBounds = getOrbContainerBounds();
      const snapped = snapCoordsToEdge(this.subsetOrbLeft, this.subsetOrbTop, latestBounds);
      this.subsetOrbSide = snapped.side;
      this.subsetOrbYRatio = snapped.yRatio;
      this.subsetOrbXRatio = snapped.xRatio;
      this.subsetOrbSnapping = true;
      this.subsetOrbLeft = snapped.x;
      this.subsetOrbTop = snapped.y;
      this.subsetOrbPeekPlacement = this.subsetOrbPeekClass(latestBounds);
      saveOrbPosition(snapped.side, snapped.yRatio, snapped.xRatio);
      clearTimeout(this._subsetOrbSnapTimer);
      this._subsetOrbSnapTimer = setTimeout(() => {
        this._subsetOrbSnapTimer = null;
        this.subsetOrbSnapping = false;
      }, 220);
    };

    if (typeof this._subsetOrbDragCleanup === 'function') this._subsetOrbDragCleanup();
    this._subsetOrbDragCleanup = cleanup;
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  },

  handleSubsetOrbClick(event) {
    if (this._subsetOrbSuppressClick) {
      this._subsetOrbSuppressClick = false;
      event?.preventDefault?.();
      event?.stopPropagation?.();
      return;
    }
    const dialog = typeof document !== 'undefined' ? document.getElementById('subsetWorkbenchDialog') : null;
    const opener = event?.currentTarget || (typeof document !== 'undefined' ? document.getElementById('subsetOrbBtn') : null);
    if (dialog && opener) window.AnimaUI?.setDialogOrigin?.(dialog, opener);
    this.openSubsetWorkbench();
  },

  // ── Workbench Modal Lifecycle & Selection ──────────────
  openSubsetWorkbench(subsetName = '') {
    clearTimeout(this._subsetOrbPeekTimer);
    this._subsetOrbPeekTimer = null;
    this.subsetOrbPeekOpen = false;
    this._syncSubsetWorkbenchSelection(subsetName);
    if (typeof this._openManagedModal === 'function') {
      this._openManagedModal('subsetWorkbenchOpen');
    } else {
      this.subsetWorkbenchOpen = true;
    }
  },

  closeSubsetWorkbench(afterClose) {
    if (typeof this._subsetOffsetSliderCleanup === 'function') {
      this._subsetOffsetSliderCleanup();
      this._subsetOffsetSliderCleanup = null;
    }
    const dialog = typeof document !== 'undefined' ? document.getElementById('subsetWorkbenchDialog') : null;
    if (typeof afterClose === 'function') {
      const run = () => (typeof this.$nextTick === 'function' ? this.$nextTick(afterClose) : afterClose());
      if (dialog?.open) dialog.addEventListener('dialog-after-close', run, { once: true });
      else run();
    }
    if (typeof this._closeManagedModal === 'function') {
      this._closeManagedModal('subsetWorkbenchOpen');
    } else {
      this.subsetWorkbenchOpen = false;
    }
  },

  selectSubsetWorkbenchItem(name) {
    this.subsetWorkbenchSelectedName = String(name || '');
  },

  _syncSubsetWorkbenchSelection(preferredName = '') {
    const subsets = this.datasetRepeatSubsets ? this.datasetRepeatSubsets() : [];
    if (!subsets.length) {
      this.subsetWorkbenchSelectedName = '';
      return;
    }
    if (preferredName && subsets.some(item => item.name === preferredName)) {
      this.subsetWorkbenchSelectedName = preferredName;
      return;
    }
    if (this.subsetWorkbenchSelectedName && subsets.some(item => item.name === this.subsetWorkbenchSelectedName)) {
      return;
    }
    this.subsetWorkbenchSelectedName = subsets[0].name;
  },

  _syncSubsetWorkbenchSelectionAfterRename(applied) {
    if (!this.subsetWorkbenchSelectedName || !Array.isArray(applied) || !applied.length) return;
    const match = applied.find(item => item.oldName === this.subsetWorkbenchSelectedName && item.newName);
    if (match) this.subsetWorkbenchSelectedName = match.newName;
  },

  subsetWorkbenchSelectedSubset() {
    const subsets = this.datasetRepeatSubsets ? this.datasetRepeatSubsets() : [];
    if (!subsets.length) return null;
    return subsets.find(item => item.name === this.subsetWorkbenchSelectedName) || subsets[0];
  },

  subsetWorkbenchSupportsOffsets() {
    return ['anima-lora', 'moss-image-lora', 'krea2-lora'].includes(this.form?.model_train_type);
  },

  subsetWorkbenchShareRatio(subset) {
    const total = this.datasetRepeatTotalSamples ? this.datasetRepeatTotalSamples() : 0;
    if (total <= 0) return 0;
    return clamp((this.datasetRepeatSamples(subset) / total) * 100, 0, 100);
  },

  subsetWorkbenchOffsetBadge(name) {
    if (!this.timestepOffsetSupported?.()) return '';
    const num = this.subsetTimestepOffsetNumber ? this.subsetTimestepOffsetNumber(name) : 0;
    if (!num) return '';
    return num > 0 ? `+${num}` : String(num);
  },

  subsetWorkbenchImagesText(subset) {
    if (!subset) return '';
    return this._datasetRepeatText('datasetRepeat.imagesCount', { count: Number(subset.image_count || 0) });
  },

  subsetWorkbenchSamplesText(subset) {
    if (!subset) return '';
    return this._datasetRepeatText('datasetRepeat.samplesCount', { count: this.datasetRepeatSamples(subset) });
  },

  subsetWorkbenchFooterStatusText() {
    if (this.datasetRepeatLocked?.()) return this.t('datasetRepeat.locked');
    if (this.datasetRepeatHasInvalidRow?.()) return this.t('datasetRepeat.invalidRow');
    const dirty = this.datasetRepeatDirtyCount ? this.datasetRepeatDirtyCount() : 0;
    if (dirty > 0) return this._datasetRepeatText('datasetRepeat.pendingCount', { count: dirty });
    if (this.datasetRepeatUndoVisible?.()) return this.datasetRepeatUndoLabel();
    return '';
  },

  subsetWorkbenchLocateDir() {
    this.closeSubsetWorkbench(() => this.focusTrainingField?.('train_data_dir'));
  },

  // ── Bipolar Direction Slider (-1.0 ← 0 → +1.0) ────────
  subsetOffsetSliderPercent(name) {
    const num = this.subsetTimestepOffsetNumber ? this.subsetTimestepOffsetNumber(name) : 0;
    const clamped = clamp(num, -1, 1);
    return ((clamped + 1) / 2) * 100;
  },

  subsetOffsetSliderFillStyle(name) {
    const pct = this.subsetOffsetSliderPercent(name);
    const left = Math.min(50, pct);
    const width = Math.abs(pct - 50);
    return `left:${left.toFixed(2)}%;width:${width.toFixed(2)}%`;
  },

  _applyOffsetSliderLive(name, value) {
    if (this.subsetTimestepOffsetDrafts && Object.prototype.hasOwnProperty.call(this.subsetTimestepOffsetDrafts, name)) {
      const nextDrafts = { ...this.subsetTimestepOffsetDrafts };
      delete nextDrafts[name];
      this.subsetTimestepOffsetDrafts = nextDrafts;
    }
    const next = { ...(this.form.subset_timestep_offsets || {}) };
    if (!value) delete next[name];
    else next[name] = value;
    this.form.subset_timestep_offsets = next;
    this._setFieldSource?.('subset_timestep_offsets', Object.keys(next).length ? 'user' : 'default');
    if (typeof this.queueTomlPreviewChange === 'function') this.queueTomlPreviewChange('subset_timestep_offsets');
    if (typeof this.updateToml === 'function') this.updateToml();
    if (this.timestepPreviewOpen) this.refreshTimestepPreview?.();
  },

  handleSubsetOffsetSliderPointerDown(name, event) {
    if (!this.timestepOffsetSupported?.() || this.datasetRepeatApplying || this._subsetTimestepEstimateStale?.()) return;
    if (event.button !== undefined && event.button !== 0) return;
    const track = event.currentTarget;
    if (!track || typeof track.getBoundingClientRect !== 'function') return;
    event.preventDefault();
    track.focus?.({ preventScroll: true });

    const rect = track.getBoundingClientRect();
    if (!rect.width) return;
    const pointerId = event.pointerId;
    const initialSerialized = JSON.stringify(this.form.subset_timestep_offsets || {});
    let lastValue = this.subsetTimestepOffsetNumber ? this.subsetTimestepOffsetNumber(name) : 0;
    const readFromClientX = (clientX, shiftKey) => {
      const ratio = clamp((clientX - rect.left) / rect.width, 0, 1);
      return quantizeOffsetSliderValue(ratio * 2 - 1, !!shiftKey);
    };
    const commitIfChanged = (clientX, shiftKey, forceDraftClear = false) => {
      const value = readFromClientX(clientX, shiftKey);
      const hasDraft = forceDraftClear && this.subsetTimestepOffsetDrafts
        && Object.prototype.hasOwnProperty.call(this.subsetTimestepOffsetDrafts, name);
      if (value === lastValue && !hasDraft) return;
      lastValue = value;
      this._applyOffsetSliderLive(name, value);
    };

    try { track.setPointerCapture?.(pointerId); } catch (_) {}
    commitIfChanged(event.clientX, event.shiftKey, true);

    const onMove = (moveEvent) => {
      if (pointerId !== undefined && moveEvent.pointerId !== pointerId) return;
      commitIfChanged(moveEvent.clientX, moveEvent.shiftKey);
    };

    let finished = false;
    const finish = () => {
      if (finished) return;
      finished = true;
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      if (this._subsetOffsetSliderCleanup === finish) {
        this._subsetOffsetSliderCleanup = null;
      }
      try { track.releasePointerCapture?.(pointerId); } catch (_) {}
      const current = this.form.subset_timestep_offsets || {};
      if (JSON.stringify(current) !== initialSerialized) {
        this._persistProfileFieldSources?.();
        this.pushHistory?.({ ...this.form, subset_timestep_offsets: { ...current } });
      }
    };

    const onUp = (upEvent) => {
      if (pointerId !== undefined && upEvent.pointerId !== pointerId) return;
      finish();
    };

    if (typeof this._subsetOffsetSliderCleanup === 'function') this._subsetOffsetSliderCleanup();
    this._subsetOffsetSliderCleanup = finish;
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  },

  handleSubsetOffsetSliderDblClick(name) {
    if (!this.timestepOffsetSupported?.() || this.datasetRepeatApplying || this._subsetTimestepEstimateStale?.()) return;
    const nextDrafts = { ...(this.subsetTimestepOffsetDrafts || {}) };
    delete nextDrafts[name];
    this.subsetTimestepOffsetDrafts = nextDrafts;
    this.setSubsetTimestepOffset(name, '');
  },

  handleSubsetOffsetSliderKeydown(name, event) {
    if (!this.timestepOffsetSupported?.() || this.datasetRepeatApplying || this._subsetTimestepEstimateStale?.()) return;
    if (event.key === 'ArrowLeft' || event.key === 'ArrowDown') {
      event.preventDefault();
      this.stepSubsetTimestepOffset(name, -0.05, event);
    } else if (event.key === 'ArrowRight' || event.key === 'ArrowUp') {
      event.preventDefault();
      this.stepSubsetTimestepOffset(name, 0.05, event);
    } else if (event.key === 'Home') {
      event.preventDefault();
      this.setSubsetTimestepOffset(name, -1);
    } else if (event.key === 'End') {
      event.preventDefault();
      this.setSubsetTimestepOffset(name, 1);
    } else if (event.key === '0' || event.key === 'Delete' || event.key === 'Backspace') {
      event.preventDefault();
      this.setSubsetTimestepOffset(name, '');
    }
  },
};
})();
