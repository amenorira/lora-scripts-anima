/* 预览灯箱对比视图、缩放平移与图像队列；由 monitor/artifacts/render.js 装配。 */
window.monitorCompareRenderMixin = {
  _layoutPreviewComparisonPanes(count) {
    this._cancelPreviewReset();
    this.stopPreviewPan();
    const group = document.getElementById('previewReferencePanes')?.parentElement;
    const panes = document.getElementById('previewLightboxViewport') || group;
    if (!group || !panes) return;
    const surface = panes.closest?.('.preview-lightbox-window');
    if (surface && surface.style.getPropertyValue('--preview-compare-count') !== String(count)) surface.style.setProperty('--preview-compare-count', String(count));
    const vertical = this.previewComparisonLayout === 'vertical';
    panes.classList.toggle('is-vertical', vertical);
    panes.classList.toggle('comparing', count > 1);
    const items = Array.from(group.querySelectorAll('.preview-lightbox-pane'));
    if (!items.length) return;
    const cssHeight = parseFloat(window.getComputedStyle?.(panes)?.height);
    const width = panes.clientWidth, height = this.previewCompareActive && !vertical ? panes.clientHeight
      : cssHeight > 0 ? cssHeight : panes.offsetHeight || panes.clientHeight;
    if (!width || !height) return;
    const images = items.map(item => item.querySelector('img'));
    const ratio = image => image?.naturalWidth && image.naturalHeight ? image.naturalWidth / image.naturalHeight : 0;
    const fallbackRatio = images.map(ratio).find(Boolean) || 1;
    const ratios = images.map(image => ratio(image) || fallbackRatio);
    const gap = 12, captionWidth = count > 1 && vertical ? 160 : 0, captionHeight = count > 1 && !vertical ? 32 : 0;
    let sizes;
    if (count < 2) {
      const imageHeight = Math.min(height, width / ratios[0]);
      sizes = [{width: imageHeight * ratios[0], height: imageHeight}];
    } else if (vertical) {
      const available = Math.max(0, width - captionWidth);
      const fit = count === 2
        ? (height - gap) / ratios.reduce((sum, value) => sum + 1 / value, 0)
        : height * Math.min(...ratios);
      const imageWidth = Math.max(0, Math.min(available, fit));
      sizes = items.map((item, index) => ({width: imageWidth, height: imageWidth / ratios[index]}));
    } else {
      const available = Math.max(0, height - captionHeight);
      const visibleCount = Math.min(count, 4);
      const slotWidth = Math.max(0, (width - gap * (visibleCount - 1)) / visibleCount);
      const fit = slotWidth / (ratios.reduce((sum, value) => sum + value, 0) / ratios.length);
      const imageHeight = count >= 4 ? Math.max(Math.min(240, available), Math.min(available, fit)) : Math.min(available, fit);
      sizes = items.map((item, index) => ({width: count >= 4 ? slotWidth : imageHeight * ratios[index], height: imageHeight}));
    }
    const previous = this._previewGroupGeometry;
    const sameSizes = previous?.count === count && previous.vertical === vertical && items.every((item, index) =>
      Math.abs(parseFloat(item.style.getPropertyValue('--preview-pane-width')) - sizes[index].width) < .1
      && Math.abs(parseFloat(item.style.getPropertyValue('--preview-pane-height')) - sizes[index].height) < .1);
    // A decoded original may have the same geometry as its thumbnail. Keep a
    // captured reorder alive through that load; real geometry changes cancel it.
    if (this._previewPaneDrag && !sameSizes) this.cancelPreviewPaneDrag();
    items.forEach((item, index) => {
      item.style.setProperty('--preview-pane-width', sizes[index].width + 'px');
      item.style.setProperty('--preview-pane-height', sizes[index].height + 'px');
    });
    const baseWidth = vertical && count > 1 ? Math.max(...sizes.map(size => size.width))
      : sizes.reduce((sum, size) => sum + size.width, gap * (sizes.length - 1));
    const baseHeight = vertical && count > 1 ? sizes.reduce((sum, size) => sum + size.height, gap * (sizes.length - 1))
      : Math.max(...sizes.map(size => size.height));
    this._previewGroupGeometry = {width: baseWidth, height: baseHeight, count, vertical, captionWidth, captionHeight};
    // Pane sizes already fit the viewport. Preserve their readable minimum and scroll overflow.
    this._previewViewFitScale = this.previewCompareActive ? 1
      : Math.max(0.0001, Math.min(1, (width - captionWidth) / baseWidth, (height - captionHeight) / baseHeight));
    if (this._previewViewFitted || this.previewViewScale < this._previewViewFitScale) {
      this.previewViewScale = this._previewViewFitScale;
    }
    this._syncPreviewGroupViewport();
    if (this._previewReferenceMedia) this._refreshPreviewReferenceVisibility(this._previewReferenceMedia);
  },

  _syncPreviewGroupViewport() {
    const geometry = this._previewGroupGeometry;
    const viewport = document.getElementById('previewLightboxViewport');
    const extent = document.getElementById('previewLightboxExtent');
    const group = document.getElementById('previewLightboxGroup');
    if (!geometry || !viewport || !extent || !group) return;
    const previous = this._previewViewportLayout;
    const offsetX = previous ? viewport.scrollLeft - previous.centerX : 0;
    const offsetY = previous ? viewport.scrollTop - previous.centerY : 0;
    const scale = this.previewViewScale;
    const drawn = this._previewGroupDrawSize(scale);
    const cssHeight = parseFloat(window.getComputedStyle?.(viewport)?.height);
    const availableHeight = cssHeight > 0 ? Math.min(viewport.clientHeight, cssHeight) : viewport.clientHeight;
    // Single-image panning retains 64 CSS pixels past each edge. Comparisons
    // use content bounds so edge reordering cannot scroll into blank margins.
    const captionWidth = geometry.captionWidth || 0, captionHeight = geometry.captionHeight || 0;
    const horizontalSpace = viewport.clientWidth - Math.min(64, (drawn.width - captionWidth) / 2, viewport.clientWidth / 2);
    const verticalSpace = availableHeight - Math.min(64, (drawn.height - captionHeight) / 2, availableHeight / 2);
    const left = this.previewCompareActive ? Math.max(0, (viewport.clientWidth - drawn.width) / 2) : Math.max(0, horizontalSpace - captionWidth);
    const top = this.previewCompareActive ? Math.max(0, (availableHeight - drawn.height) / 2) : verticalSpace;
    const extentWidth = this.previewCompareActive ? Math.max(viewport.clientWidth, drawn.width) : drawn.width + left + horizontalSpace;
    const extentHeight = this.previewCompareActive ? Math.max(availableHeight, drawn.height) : drawn.height + top + Math.max(0, verticalSpace - captionHeight);
    extent.style.width = extentWidth + 'px';
    extent.style.height = extentHeight + 'px';
    group.style.setProperty('--preview-caption-x-space', ((geometry.captionWidth || 0) / scale) + 'px');
    group.style.setProperty('--preview-caption-y-space', ((geometry.captionHeight || 0) / scale) + 'px');
    group.style.setProperty('--preview-caption-counter-scale', String(1 / scale));
    group.style.setProperty('--preview-caption-zoom', String(scale));
    const width = drawn.width / scale, height = drawn.height / scale;
    Object.assign(group.style, {width: width + 'px', height: height + 'px',
      left: left + (drawn.width - width) / 2 + 'px', top: top + (drawn.height - height) / 2 + 'px', transform: 'scale(' + scale + ')'});
    const centerX = left + (drawn.width - viewport.clientWidth) / 2, centerY = top + (drawn.height - availableHeight) / 2;
    this._previewViewportLayout = {left, top, centerX, centerY};
    const targetLeft = Math.max(0, Math.min(extentWidth - viewport.clientWidth, previous ? centerX + offsetX : Math.min(centerX, left)));
    const targetTop = Math.max(0, Math.min(extentHeight - availableHeight, previous ? centerY + offsetY : Math.min(centerY, top)));
    // Same-size image loads must not cancel an in-progress native smooth scroll.
    if (Math.abs(viewport.scrollLeft - targetLeft) > .5) viewport.scrollLeft = targetLeft;
    if (Math.abs(viewport.scrollTop - targetTop) > .5) viewport.scrollTop = targetTop;
    this.queuePreviewSideNavLayout();
  },

  _previewGroupDrawSize(scale) {
    const geometry = this._previewGroupGeometry;
    return {width: geometry.width * scale + (geometry.captionWidth || 0),
      height: geometry.height * scale + (geometry.captionHeight || 0)};
  },

  resizePreviewComparisonImages() {
    const references = document.getElementById('previewReferencePanes');
    this._layoutPreviewComparisonPanes((references?.children.length || 0) + 1);
  },

  _previewViewportResize: null,

  _connectPreviewViewportResize() {
    const element = document.getElementById('previewLightboxViewport');
    if (!element || this._previewViewportResize?.element === element) return;
    this._disconnectPreviewViewportResize();
    if (typeof ResizeObserver === 'undefined') return;
    const measuredHeight = () => this.previewCompareActive && this.previewComparisonLayout === 'horizontal'
      ? element.clientHeight : element.offsetHeight;
    let state = {element, observer: null, frame: null, width: element.clientWidth, height: measuredHeight()};
    this._previewViewportResize = state;
    state = this._previewViewportResize;
    state.observer = new ResizeObserver(() => {
      if (this._previewViewportResize !== state || !this.previewLightboxOpen || !element.isConnected) return;
      const width = element.clientWidth, height = measuredHeight();
      if (width === state.width && height === state.height) return;
      state.width = width; state.height = height;
      if (state.frame !== null) return;
      state.frame = requestAnimationFrame(() => {
        state.frame = null;
        if (this._previewViewportResize !== state || !this.previewLightboxOpen || !element.isConnected) return;
        this.resizePreviewComparisonImages();
        this.syncPreviewPromptBar();
      });
    });
    state.observer.observe(element);
  },

  _disconnectPreviewViewportResize() {
    const state = this._previewViewportResize;
    this._previewViewportResize = null;
    state?.observer?.disconnect();
    if (state?.frame != null) cancelAnimationFrame(state.frame);
  },

  setPreviewComparisonLayout(layout) {
    if (!['horizontal', 'vertical'].includes(layout) || layout === this.previewComparisonLayout) return;
    this.cancelPreviewPaneDrag();
    this.previewComparisonLayout = layout;
    this.previewViewScale = 1; this._previewViewFitted = true;
    this._saveSampleViewPreferences();
    const references = document.getElementById('previewReferencePanes');
    this._layoutPreviewComparisonPanes((references?.children.length || 0) + 1);
    const viewport = document.getElementById('previewLightboxViewport') || references?.parentElement;
    const position = this._previewViewportLayout;
    if (viewport) {
      viewport.scrollLeft = position ? Math.min(position.centerX, position.left) : 0;
      viewport.scrollTop = position ? Math.min(position.centerY, position.top) : 0;
    }
    this.constrainPreviewView();
    this.syncPreviewPromptBar();
  },

  _revealPreviewPromptStrip(smooth = true) {
    this._revealSampleRail(document.getElementById('previewLightboxStrip'), smooth);
  },

  _revealSampleRail(rail, smooth = true) {
    const selected = rail?.querySelector('[aria-pressed="true"]');
    if (!selected || rail.hidden) return;
    const bounds = rail.getBoundingClientRect(), rect = selected.getBoundingClientRect();
    if (!bounds.width) return;
    // Dialog entrance motion can scale measured rectangles. scrollLeft is in
    // unscaled CSS pixels, so normalize the distance before scrolling.
    const scale = rail.offsetWidth ? bounds.width / rail.offsetWidth : 1;
    let left = rail.scrollLeft;
    if (rect.left < bounds.left) left += (rect.left - bounds.left) / scale - 4;
    else if (rect.right > bounds.right) left += (rect.right - bounds.right) / scale + 4;
    this._scrollSampleRail(rail, left, smooth);
  },

  centerPreviewViewTimeline() {
    const rail = document.getElementById('previewLightboxTimeline');
    const selected = rail?.querySelector?.('[aria-pressed="true"]');
    if (!selected || rail.hidden) return;
    const bounds = rail.getBoundingClientRect(), rect = selected.getBoundingClientRect();
    // Both rectangles share the dialog's entrance scale; scrollLeft is in CSS
    // pixels. Keep the operation inside this rail, away from the main grid.
    const scale = rail.offsetWidth ? bounds.width / rail.offsetWidth : 1;
    if (!bounds.width || !Number.isFinite(scale) || scale <= 0) return;
    const delta = ((rect.left + rect.right) - (bounds.left + bounds.right)) / (2 * scale);
    this._scrollSampleRail(rail, rail.scrollLeft + delta);
  },

  resizePreviewLightbox() {
    this.cancelPreviewPaneDrag();
    const panes = document.getElementById('previewReferencePanes');
    this._layoutPreviewComparisonPanes((panes?.children.length || 0) + 1);
    this.constrainPreviewView();
    if (this.previewLightboxOpen) {
      this._revealPreviewViewTimeline(false);
      this._revealPreviewPromptStrip(false);
      this.syncPreviewPromptBar();
    }
  },

  jumpToLatestPreview() {
    this.closePreviewTimelineMenu(false);
    const indices = this._previewLightboxNavigationIndices(this._previewLightboxIndices());
    if (!indices.length) return;
    // Keep the current prompt/seed when the latest batch is still incomplete.
    this.selectPreviewComparisonCurrent(indices[indices.length - 1]);
    if (this.sampleBatchId === this._sampleDataModel().batches.at(-1)?.id) {
      this._acknowledgeNewPreviews();
    }
    this._updatePreviewLightbox();
  },

  _previewHasNewInViewerSequence() {
    if (!this.previewHasNew) return false;
    const indices = this._previewLightboxNavigationIndices(this._previewLightboxIndices()), position = indices.indexOf(this.previewStep);
    return position >= 0 && position < indices.length - 1;
  },

  _previewActualPixelScale() {
    const img = document.getElementById('previewLightboxImg');
    const pane = img?.closest?.('.preview-lightbox-pane');
    const paneW = parseFloat(pane?.style?.getPropertyValue?.('--preview-pane-width')) || img?.clientWidth || 0;
    const fit = this._previewViewFitScale || 1;
    if (img?.naturalWidth > 0 && paneW > 0) {
      return Math.max(fit, Math.min(8, img.naturalWidth / paneW));
    }
    return Math.max(fit, 1);
  },

  previewLightboxKeydown(event) {
    if (this._previewPaneDrag && event.key === 'Escape') {
      event.preventDefault(); event.stopPropagation(); this.cancelPreviewPaneDrag(); return;
    }
    if (event.defaultPrevented || event.isComposing || event.ctrlKey || event.metaKey || event.altKey) return;
    if (this.previewInfoOpen) {event.stopPropagation?.(); return;}
    if (event.target?.closest?.('input,select,textarea,summary,[contenteditable="true"],[role="combobox"],[role="listbox"],[role="menu"]')) return;
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault(); event.stopPropagation?.(); this.previewLightboxNav(event.key === 'ArrowLeft' ? -1 : 1);
    } else if (event.key === '+' || event.key === '=') {
      event.preventDefault(); this.setPreviewViewScale(this.previewViewScale * 1.18);
    } else if (event.key === '-') {
      event.preventDefault(); this.setPreviewViewScale(this.previewViewScale / 1.18);
    } else if (event.key === '0') {
      event.preventDefault(); this.resetPreviewView(true);
    } else if (event.key === '1') {
      event.preventDefault(); this.setPreviewViewScale(this._previewActualPixelScale());
    }
  },

  previewViewAtFit() {
    const fit = this._previewViewFitScale || 1;
    return Math.abs(this.previewViewScale - fit) <= fit * 0.001;
  },

  previewViewZoomLabel() {
    return this.previewViewAtFit() ? this.t('imageViewer.fit')
      : (this.previewViewScale / (this._previewViewFitScale || 1)).toFixed(2) + '×';
  },

  _cancelPreviewReset() {
    this._previewResetCancel?.(); this._previewResetCancel = null;
  },

  resetPreviewView(smooth = false) {
    this.cancelPreviewPaneDrag();
    this._cancelPreviewReset();
    this.stopPreviewPan();
    const viewport = document.getElementById('previewLightboxViewport');
    if (smooth && this.previewLightboxOpen && this._previewGroupGeometry && this._previewViewportLayout && viewport) {
      const position = this._previewViewportLayout;
      const from = {scale: this.previewViewScale, x: viewport.scrollLeft - position.centerX, y: viewport.scrollTop - position.centerY};
      this._previewViewFitted = false;
      this._previewResetCancel = window.AnimaImageViewport.animate(from, {scale: this._previewViewFitScale || 1, x: 0, y: 0}, view => {
        this.previewViewScale = view.scale;
        this._syncPreviewGroupViewport();
        viewport.scrollLeft = this._previewViewportLayout.centerX + view.x;
        viewport.scrollTop = this._previewViewportLayout.centerY + view.y;
      }, () => { this._previewViewFitted = true; this._previewResetCancel = null; });
      return;
    }
    this._previewViewFitted = true;
    if (this.previewLightboxOpen) this.resizePreviewComparisonImages();
    this.previewViewScale = this._previewViewFitScale || 1;
    this._previewViewFitted = true;
    this._syncPreviewGroupViewport();
    const position = this._previewViewportLayout;
    if (viewport) {
      viewport.scrollLeft = position?.centerX || 0;
      viewport.scrollTop = position?.centerY || 0;
    }
  },

  constrainPreviewView(fallback) {
    if (!this.previewLightboxOpen && !fallback) return;
    this._syncPreviewGroupViewport();
  },

  setPreviewViewScale(next, event) {
    this.cancelPreviewPaneDrag();
    this._cancelPreviewReset();
    this.stopPreviewPan();
    const viewport = document.getElementById('previewLightboxViewport'), geometry = this._previewGroupGeometry;
    const fit = this._previewViewFitScale || 1;
    let scale = Math.max(fit, Math.min(8, Number(next) || fit));
    if (Math.abs(scale - fit) <= fit * 0.001) scale = fit;
    if (scale === this.previewViewScale) return;
    let anchor;
    if (viewport && geometry) {
      window.AnimaUI?.settleDialog?.(viewport);
      const rect = viewport.getBoundingClientRect();
      const entranceScale = viewport.offsetWidth && rect.width ? rect.width / viewport.offsetWidth : 1;
      const x = event ? (event.clientX - rect.left) / entranceScale : viewport.clientWidth / 2;
      const y = event ? (event.clientY - rect.top) / entranceScale : viewport.clientHeight / 2;
      const old = this.previewViewScale;
      const position = this._previewViewportLayout;
      anchor = {x, y,
        imageX: (viewport.scrollLeft + x - position.left - (geometry.captionWidth || 0)) / old,
        imageY: (viewport.scrollTop + y - position.top) / old};
    }
    this.previewViewScale = scale; this._previewViewFitted = scale === fit;
    this._syncPreviewGroupViewport();
    if (anchor) {
      const position = this._previewViewportLayout;
      viewport.scrollLeft = position.left + (geometry.captionWidth || 0) + anchor.imageX * scale - anchor.x;
      viewport.scrollTop = position.top + anchor.imageY * scale - anchor.y;
    }
    if (this._previewReferenceMedia) this._refreshPreviewReferenceVisibility(this._previewReferenceMedia);
  },

  zoomPreviewView(event, fromSideNav = false) {
    this.cancelPreviewPaneDrag();
    if (!fromSideNav && event.target?.closest?.('button,.preview-pane-caption')) return;
    if (!event.deltaY || Math.abs(event.deltaX || 0) > Math.abs(event.deltaY)) return;
    event.preventDefault(); event.stopPropagation();
    this.setPreviewViewScale(this.previewViewScale * (event.deltaY < 0 ? 1.18 : 1 / 1.18), event);
  },

  startPreviewPan(event) {
    const viewport = event?.currentTarget;
    if (!viewport || event.button !== 0 || event.target?.closest?.('button')
        || (viewport.scrollWidth <= viewport.clientWidth + 1 && viewport.scrollHeight <= viewport.clientHeight + 1)) return;
    this._cancelPreviewReset();
    this.stopPreviewPan();
    window.AnimaUI?.settleDialog?.(viewport);
    const rect = viewport.getBoundingClientRect();
    this._previewPanRatio = viewport.offsetWidth && rect.width ? rect.width / viewport.offsetWidth : 1;
    this.previewViewPanning = true; this.previewViewPointerId = event.pointerId;
    this._previewPanStartX = event.clientX / this._previewPanRatio + viewport.scrollLeft;
    this._previewPanStartY = event.clientY / this._previewPanRatio + viewport.scrollTop;
    this._previewPanWrite = window.AnimaImageViewport.frameWriter(point => {
      viewport.scrollLeft = point.x;
      viewport.scrollTop = point.y;
    });
    viewport.setPointerCapture?.(event.pointerId);
    event.preventDefault();
  },

  movePreviewPan(event) {
    if (!this.previewViewPanning || event.pointerId !== this.previewViewPointerId) return;
    this._previewPanWrite.schedule({x: this._previewPanStartX - event.clientX / this._previewPanRatio,
      y: this._previewPanStartY - event.clientY / this._previewPanRatio});
    event.preventDefault();
  },

  stopPreviewPan(event) {
    const pointer = this.previewViewPointerId, viewport = event?.currentTarget || document.getElementById('previewLightboxViewport');
    if (event && pointer !== event.pointerId) return;
    this._previewPanWrite?.flush(); this._previewPanWrite = null;
    this.previewViewPanning = false; this.previewViewPointerId = null;
    if (pointer != null && viewport?.hasPointerCapture?.(pointer)) viewport.releasePointerCapture(pointer);
  },

  retryPreviewImage() {
    this._previewImageKey = '';
    this._updatePreviewLightbox();
  },

  _previewReferenceMedia: null,

  _previewPaneCaptionEventsHtml() {
    return ' tabindex="0" @keydown="previewPaneCaptionKeydown($event)"';
  },

  _previewPaneImageEventsHtml() {
    return ' :title="previewCompareActive && previewViewAtFit() ? t(\'monitor.sampleReorderHint\') : \'\'"'
      + ' @pointerdown="startPreviewPaneDrag($event)" @pointermove="movePreviewPaneDrag($event)"'
      + ' @pointerup="endPreviewPaneDrag($event)" @pointercancel="cancelPreviewPaneDrag()" @lostpointercapture="cancelPreviewPaneDrag()"';
  },

  previewPaneCaptionKeydown(event) {
    if (event.key === 'ContextMenu' || (event.shiftKey && event.key === 'F10')) this.openPreviewPaneMenu(event, true);
    else if (event.key === 'Escape' && this._previewPaneDrag) {event.preventDefault(); event.stopPropagation(); this.cancelPreviewPaneDrag();}
  },

  _previewPaneNodes() {
    const group = document.getElementById('previewLightboxGroup');
    return Array.from(group?.querySelectorAll('.preview-lightbox-pane') || []).map(pane => ({pane,
      key: pane.classList.contains('preview-current-pane') ? null : pane.dataset.previewReferenceKey}));
  },

  _applyPreviewPaneOrder(order = this.previewComparisonOrder) {
    const baseline = this.previewComparisonOrder[0];
    for (const {pane, key} of this._previewPaneNodes()) {
      const position = String(Math.max(0, order.indexOf(key)));
      if (pane.style.order !== position) pane.style.order = position;
      const badge = pane.querySelector('.preview-caption-baseline');
      const hidden = !this.previewCompareActive || key === null || key !== baseline;
      if (badge && badge.hidden !== hidden) badge.hidden = hidden;
    }
  },

  _cancelPreviewPaneAnimations() {
    for (const animation of this._previewPaneAnimations || []) animation.cancel();
    this._previewPaneAnimations = new Set();
  },

  _animatePreviewPanePositions(before, excluded = undefined) {
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches) return;
    this._previewPaneAnimations ||= new Set();
    for (const {pane, key} of this._previewPaneNodes()) {
      const old = before.get(key), rect = pane.getBoundingClientRect();
      if (!old || key === excluded || !pane.animate || !pane.offsetWidth) continue;
      const scale = rect.width / pane.offsetWidth;
      const dx = (old.left - rect.left) / scale, dy = (old.top - rect.top) / scale;
      if (!Number.isFinite(dx) || !Number.isFinite(dy) || Math.abs(dx) + Math.abs(dy) < .5) continue;
      const animation = pane.animate([{transform: 'translate(' + dx + 'px,' + dy + 'px)'}, {transform: 'translate(0,0)'}],
        {duration: 180, easing: 'cubic-bezier(.2,.8,.2,1)'});
      this._previewPaneAnimations.add(animation);
      animation.finished.catch(() => {}).finally(() => {
        if (this._previewPaneAnimations?.delete(animation) && !this._previewPaneAnimations.size) this.queuePreviewSideNavLayout();
      });
    }
  },

  startPreviewPaneDrag(event) {
    if (!this.previewCompareActive || !this.previewViewAtFit() || event.button !== 0 || event.target.closest?.('button')) return;
    const pane = event.currentTarget.closest('.preview-lightbox-pane');
    const key = pane?.classList.contains('preview-current-pane') ? null : pane?.dataset.previewReferenceKey;
    if (!pane || key === undefined || (key === null && (this.previewComparisonWaiting || !this.canPinCurrentPreview()))) return;
    this._cancelPreviewReset();
    this.cancelPreviewPaneDrag(); this._cancelPreviewPaneAnimations(); this.closePreviewTimelineMenu(false);
    window.AnimaUI?.settleDialog?.(pane);
    const rect = pane.getBoundingClientRect(), handle = event.currentTarget;
    const drag = {pane, handle, key, pointerId: event.pointerId, x: event.clientX, y: event.clientY, start: rect,
      order: [...this.previewComparisonOrder], dragging: false, slots: new Map(this._previewPaneNodes().map(item => [item.key, item.pane.getBoundingClientRect()]))};
    this._previewPaneDrag = drag;
    drag.writer = window.AnimaImageViewport.frameWriter(point => this._movePreviewPaneDragFrame(point));
    handle.setPointerCapture?.(event.pointerId);
    event.preventDefault(); event.stopPropagation();
  },

  movePreviewPaneDrag(event) {
    const drag = this._previewPaneDrag;
    if (!drag || event.pointerId !== drag.pointerId) return;
    if (!drag.dragging) {
      if (Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 6) return;
      drag.dragging = true; drag.pane.classList.add('is-pane-dragging');
    }
    drag.writer.schedule({x: event.clientX, y: event.clientY}); event.preventDefault();
  },

  _movePreviewPaneDragFrame(point) {
    const drag = this._previewPaneDrag, viewport = document.getElementById('previewLightboxViewport');
    if (!drag?.dragging || !viewport) return;
    const bounds = viewport.getBoundingClientRect(), vertical = this.previewComparisonLayout === 'vertical';
    const scroll = vertical ? 'scrollTop' : 'scrollLeft', coordinate = vertical ? point.y : point.x;
    const oldScroll = viewport[scroll];
    const near = vertical ? bounds.top : bounds.left, far = vertical ? bounds.bottom : bounds.right;
    const drawn = this._previewGroupGeometry && this._previewGroupDrawSize(this.previewViewScale);
    const limit = drawn ? Math.max(0, (vertical ? drawn.height - viewport.clientHeight : drawn.width - viewport.clientWidth)) : Infinity;
    viewport[scroll] = Math.max(0, Math.min(limit, oldScroll + (coordinate < near + 32 ? -12 : coordinate > far - 32 ? 12 : 0)));
    const delta = viewport[scroll] - oldScroll;
    if (delta) for (const [key, rect] of drag.slots) drag.slots.set(key, {...rect,
      left: rect.left - (vertical ? 0 : delta), right: rect.right - (vertical ? 0 : delta),
      top: rect.top - (vertical ? delta : 0), bottom: rect.bottom - (vertical ? delta : 0)});
    const others = drag.order.filter(key => key !== drag.key && !(key === null && this.previewComparisonWaiting));
    const index = others.filter(key => {const r = drag.slots.get(key); return r && coordinate > (vertical ? (r.top + r.bottom) / 2 : (r.left + r.right) / 2);}).length;
    const order = [...others.slice(0, index), drag.key, ...others.slice(index)];
    if (this.previewComparisonWaiting) order.push(null);
    if (order.some((key, i) => key !== drag.order[i])) {
      const before = new Map(this._previewPaneNodes().map(item => [item.key, item.pane.getBoundingClientRect()]));
      this._cancelPreviewPaneAnimations(); this._setPreviewTransientStyle(drag, drag.pane, {translate: '0px 0px'});
      this._applyPreviewPaneOrder(order); drag.order = order;
      drag.slots = new Map(this._previewPaneNodes().map(item => [item.key, item.pane.getBoundingClientRect()]));
      this._animatePreviewPanePositions(before, drag.key);
    }
    const rect = drag.slots.get(drag.key), scale = drag.pane.getBoundingClientRect().width / drag.pane.offsetWidth;
    if (rect && scale > 0) this._setPreviewTransientStyle(drag, drag.pane, {translate: ((point.x - drag.x + drag.start.left - rect.left) / scale) + 'px '
      + ((point.y - drag.y + drag.start.top - rect.top) / scale) + 'px'});
    this._layoutPreviewLossOverlays();
    if (delta) drag.writer.schedule(point);
  },

  cancelPreviewPaneDrag(restore = true) {
    const drag = this._previewPaneDrag;
    if (!drag) return;
    this._previewPaneDrag = null; drag.writer?.cancel();
    if (drag.handle.hasPointerCapture?.(drag.pointerId)) drag.handle.releasePointerCapture(drag.pointerId);
    drag.motion?.cancel();
    if (drag.pane.style.translate) drag.pane.style.translate = '';
    drag.pane.classList.remove('is-pane-dragging');
    if (restore) {this._cancelPreviewPaneAnimations(); this._applyPreviewPaneOrder();}
    this.queuePreviewSideNavLayout();
  },

  endPreviewPaneDrag(event) {
    const drag = this._previewPaneDrag;
    if (!drag || event.pointerId !== drag.pointerId) return;
    drag.writer.flush();
    const before = new Map(this._previewPaneNodes().map(item => [item.key, item.pane.getBoundingClientRect()]));
    const order = [...drag.order], changed = order.some((key, i) => key !== this.previewComparisonOrder[i]);
    const promoted = changed && order[0] !== this.previewComparisonOrder[0];
    if (order[0] === null && !this.previewComparisonWaiting) {
      before.set(this._previewItemKey(this.previews[this.previewStep]), before.get(null)); before.delete(null);
    }
    this.cancelPreviewPaneDrag(false); this._cancelPreviewPaneAnimations();
    const reordered = changed && this.reorderPreviewComparison(order);
    if (!reordered) this._applyPreviewPaneOrder();
    this._animatePreviewPanePositions(before);
    const viewport = promoted && reordered && this.previewComparisonLayout === 'horizontal'
      ? document.getElementById('previewLightboxViewport') : null;
    if (viewport?.scrollLeft > 0) {
      if (viewport.scrollTo) viewport.scrollTo({left: 0, behavior: window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches ? 'instant' : 'smooth'});
      else viewport.scrollLeft = 0;
    }
  },

  _createPreviewReferencePane(key) {
    const pane = document.createElement('div');
    pane.className = 'preview-lightbox-pane preview-reference-pane';
    pane.dataset.previewReferenceKey = key;
    pane.setAttribute('x-on:contextmenu', 'openPreviewPaneMenu($event)');
    const escapedKey = this.esc(key);
    pane.innerHTML = '<div class="preview-view-stage">'
      + '<img class="preview-view-image" alt="" draggable="false"' + this._previewPaneImageEventsHtml() + ' @load="resizePreviewComparisonImages()">'
      + '<span class="preview-reference-locate-flash" aria-hidden="true"></span>'
      + '<button type="button" class="btn btn-sm btn-secondary preview-view-error" data-preview-reference-key="' + escapedKey
      + '" @click.stop="retryPreviewReferenceImage($event.currentTarget.dataset.previewReferenceKey)" hidden>'
      + this.esc(this.t('monitor.previewImageRetry')) + '</button></div>'
      + '<div class="preview-caption-slot"><div class="preview-pane-caption preview-reference-caption"' + this._previewPaneCaptionEventsHtml() + '>' + this._previewCaptionTextHtml()
      + '<button type="button" class="btn-icon preview-reference-remove" data-preview-reference-key="' + escapedKey
      + '" @click.stop="unpinPreviewReference($event.currentTarget.dataset.previewReferenceKey)" aria-label="'
      + this.esc(this.t('monitor.sampleUnpinComparison')) + '" title="' + this.esc(this.t('monitor.sampleUnpinComparison')) + '">'
      + '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="m6 6 12 12M6 18 18 6"/></svg></button></div></div>';
    return {pane, image: pane.querySelector('img'), caption: pane.querySelector('.preview-caption-stage'), retry: pane.querySelector('.preview-view-error')};
  },

  _updatePreviewReferencePanes(references) {
    const container = document.getElementById('previewReferencePanes');
    if (!container || !this.previewLightboxOpen || !references?.length) {
      this._clearPreviewReferenceImages();
      this._layoutPreviewComparisonPanes(1);
      return;
    }
    let media = this._previewReferenceMedia;
    if (!media || media.container !== container) {
      this._clearPreviewReferenceImages();
      const root = container.closest('.preview-lightbox-panes') || container.parentElement;
      media = {container, root, entries: new Map(), observer: null, cleanup: null};
      this._previewReferenceMedia = media;
      media = this._previewReferenceMedia;
      if (typeof IntersectionObserver === 'function') {
        media.observer = new IntersectionObserver(entries => {
          if (this._previewReferenceMedia !== media) return;
          for (const item of entries) {
            const entry = media.entries.get(item.target.dataset.previewReferenceKey);
            if (entry?.pane === item.target) this._setPreviewReferenceVisibility(media, entry,
              item.isIntersecting && this._previewReferenceIsVisible(media, entry));
          }
        }, {root, threshold: 0.01});
      } else {
        const refresh = () => this._refreshPreviewReferenceVisibility(media);
        root?.addEventListener?.('scroll', refresh, {passive: true});
        window.addEventListener?.('resize', refresh, {passive: true});
        media.cleanup = () => { root?.removeEventListener?.('scroll', refresh); window.removeEventListener?.('resize', refresh); };
      }
    }
    const wanted = new Map(references.filter(Boolean).map(preview => [this._previewItemKey(preview), preview]));
    for (const [key, entry] of media.entries) {
      if (wanted.has(key)) continue;
      media.entries.delete(key); entry.request++;
      window.AnimaImages.cancel(entry.image); entry.image.removeAttribute('src');
      media.observer?.unobserve(entry.pane); entry.pane.remove();
    }
    container.hidden = false;
    let next = container.firstElementChild;
    for (const [key, preview] of wanted) {
      let entry = media.entries.get(key);
      if (!entry) {
        entry = {...this._createPreviewReferencePane(key), itemKey: key, preview, imageKey: '', versionKey: '', source: '', request: 0,
          status: 'idle', visible: false};
        media.entries.set(key, entry);
        entry = media.entries.get(key);
      }
      if (entry.pane === next) next = next.nextElementSibling;
      else container.insertBefore(entry.pane, next);
      entry.preview = preview;
      const captionHtml = this._previewStageHeadingHtml(preview);
      if (entry.caption.innerHTML !== captionHtml) entry.caption.innerHTML = captionHtml;
      entry.caption.title = this._previewStageLabel(preview);
      entry.caption.closest?.('.preview-pane-caption')?.setAttribute('title', entry.caption.title);
      entry.image.alt = this.t('monitor.reference') + ': ' + preview.name;
      const versionKey = this._previewImageCacheKey(preview);
      if (entry.versionKey !== versionKey) {
        entry.request++; window.AnimaImages.cancel(entry.image);
        entry.versionKey = versionKey; entry.imageKey = ''; entry.source = ''; entry.status = 'idle'; entry.retry.hidden = true;
        if (!entry.visible || !this._previewViewerImageSource(entry.image)) this._showPreviewReferenceThumb(entry);
      }
      media.observer?.observe(entry.pane);
    }
    this._layoutPreviewComparisonPanes(wanted.size + 1);
  },

  _showPreviewReferenceThumb(entry) {
    const thumb = entry.preview.thumb_url;
    if (thumb) {
      if (entry.image.getAttribute('src') !== thumb) {
        window.AnimaImages.cancel(entry.image);
        entry.image.src = thumb;
      }
    } else {
      if (entry.image.getAttribute('src')) window.AnimaImages.cancel(entry.image);
      entry.image.removeAttribute('src');
    }
  },

  _previewReferenceIsVisible(media, entry, bounds = media.root?.getBoundingClientRect()) {
    if (!bounds) return false;
    const width = window.innerWidth || Infinity, height = window.innerHeight || Infinity;
    const rect = entry.pane.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0
      && Math.min(rect.right, bounds.right, width) > Math.max(rect.left, bounds.left, 0)
      && Math.min(rect.bottom, bounds.bottom, height) > Math.max(rect.top, bounds.top, 0);
  },

  _refreshPreviewReferenceVisibility(media) {
    if (this._previewReferenceMedia !== media) return;
    const bounds = media.root?.getBoundingClientRect();
    for (const entry of media.entries.values()) {
      this._setPreviewReferenceVisibility(media, entry, this._previewReferenceIsVisible(media, entry, bounds));
    }
  },

  _setPreviewReferenceVisibility(media, entry, visible) {
    if (this._previewReferenceMedia !== media || media.entries.get(entry.itemKey) !== entry) return;
    entry.visible = visible;
    if (!visible) {
      if (entry.status !== 'idle') {entry.request++; entry.status = 'idle';}
      this._showPreviewReferenceThumb(entry);
    } else {
      const source = this._previewReferenceSource(entry);
      const key = this._previewImageCacheKey(entry.preview, source);
      if (key !== entry.imageKey) {
        entry.request++; entry.imageKey = key; entry.source = source;
        entry.status = 'idle'; entry.retry.hidden = true;
      }
      if (entry.status === 'idle') {
        this._queuePreviewReferenceImage(media, entry);
      }
    }
  },

  _previewReferenceSource(entry) {
    const thumb = entry.preview.thumb_url;
    const original = this._previewFullImageUrl(entry.preview);
    const bounds = entry.image.getBoundingClientRect?.() || entry.pane.getBoundingClientRect();
    const required = Math.max(bounds.width, bounds.height) * (window.devicePixelRatio || 1);
    // Thumbnail rounding can slightly alter the measured aspect ratio. Leave
    // room around tier boundaries so its load cannot trigger an upgrade loop.
    const tier = !entry.source ? 0 : entry.source === thumb ? 320 : entry.source === original ? Infinity : 960;
    const thumbLimit = tier > 320 ? 288 : tier === 320 ? 352 : 320;
    if (thumb && required <= thumbLimit) return thumb;
    const previewLimit = tier > 960 ? 864 : tier === 960 ? 1056 : 960;
    const previewPrefix = window.animaUrl('/api/image-preview?');
    if (thumb && (thumb.startsWith(previewPrefix) || thumb.startsWith('/api/image-preview?')) && required <= previewLimit) {
      const resolvedThumb = window.animaUrl(thumb);
      const url = new URL(resolvedThumb, window.location.href);
      url.searchParams.set('variant', 'preview'); url.searchParams.delete('size');
      return url.pathname + url.search;
    }
    return original;
  },

  _queuePreviewReferenceImage(media, entry) {
    const request = ++entry.request, key = entry.imageKey, source = entry.source;
    entry.status = 'queued'; entry.retry.hidden = true;
    const current = () => this._previewReferenceMedia === media && media.entries.get(entry.itemKey) === entry
      && entry.request === request && entry.imageKey === key && entry.image.isConnected && entry.visible;
    const finish = (image, success) => {
      if (!current()) return;
      if (image) {
        if (this._previewViewerImageSource(entry.image) !== image.src) entry.image.src = image.src;
        entry.image.dispatchEvent?.(new CustomEvent('image-ready', {detail: {width: image.naturalWidth, height: image.naturalHeight}}));
      } else entry.image.removeAttribute('src');
      entry.status = success ? 'ready' : 'error'; entry.retry.hidden = success;
      if (success) this.constrainPreviewView();
    };
    this._queuePreviewImage('reference:' + entry.itemKey, {key, source, current,
      start: () => {entry.status = 'loading';}, ready: image => finish(image, true),
      failed: () => {
        if (!current()) return;
        const thumb = entry.preview.thumb_url;
        if (!thumb || source === thumb) {finish(null, false); return;}
        return window.AnimaImages.decode(thumb).then(image => finish(image, false), () => finish(null, false));
      }});
  },

  retryPreviewReferenceImage(key) {
    const media = this._previewReferenceMedia, entry = media?.entries.get(key);
    if (!entry || entry.status !== 'error') return;
    entry.status = 'idle'; entry.retry.hidden = true;
    this._setPreviewReferenceVisibility(media, entry, entry.visible);
  },

  _clearPreviewReferenceImages(removeSources = true) {
    this._previewReferenceLocateAnimation?.cancel();
    this._previewReferenceLocateAnimation = null;
    const media = this._previewReferenceMedia;
    this._previewReferenceMedia = null;
    media?.observer?.disconnect(); media?.cleanup?.();
    if (media) {
      for (const entry of media.entries.values()) {
        entry.request++; window.AnimaImages?.cancel(entry.image);
        if (removeSources) entry.image.removeAttribute('src');
      }
    }
    if (removeSources) {
      const container = media?.container || document.getElementById('previewReferencePanes');
      if (container) { container.replaceChildren(); container.hidden = true; }
    }
  },

  _clearPreviewImageLoading(removeSources = false) {
    this._disconnectPreviewViewportResize();
    this._clearPreviewTimelineImageSwaps();
    this._clearPreviewReferenceImages(removeSources);
    this._previewImageQueue = null;
    this._previewImageElement = null;
    ++this._previewImageRequest;
    this._previewImageKey = '';
    this.previewImageLoading = this.previewImageError = false;
    this.previewImageAvailable = false;
    this._previewOriginalCache?.clear();
    this._previewOriginalCache = null;
    const image = document.getElementById('previewLightboxImg');
    if (image) {
      window.AnimaImages?.cancel(image);
      if (removeSources) image.removeAttribute('src');
    }
  },

  _previewImageCacheKey(preview, source = this._previewFullImageUrl(preview)) {
    return JSON.stringify([this._previewItemKey(preview), preview.version ?? '', source || '']);
  },

  _prefetchPreviewNeighbors() {
    const cache = this._previewOriginalCache;
    if (!cache) return;
    if (!this.previewLightboxOpen || this.weakNetworkMode || this.trainingActive) { cache.cancelPrefetch(); return; }
    const current = this.previews[this.previewStep];
    if (!current) { cache.cancelPrefetch(); return; }
    const indices = this._previewLightboxNavigationIndices(this._previewLightboxIndices()), position = indices.indexOf(this.previewStep);
    const comparisonKey = this._previewComparisonKey(current);
    const sample = this._sampleRecord(current), caseKey = this._sampleCaseKey(current);
    const candidates = position < 0 ? [] : [indices[position - 1], indices[position + 1]]
      .filter(Number.isInteger).map(index => this.previews[index]).filter(candidate => {
        if (!candidate) return false;
        if (comparisonKey) return this._previewComparisonKey(candidate) === comparisonKey;
        return sample.metadata_source !== 'unknown' && this._sampleCaseKey(candidate) === caseKey;
      }).map(candidate => ({key: this._previewImageCacheKey(candidate), source: this._previewFullImageUrl(candidate)}));
    cache.prefetch(candidates);
  },

  _previewImageQueue: null,

  _previewViewerImageSource(element) {
    return element.getAttribute?.('src') ?? element.src ?? '';
  },

  _previewViewerImageJobCurrent(job) {
    return this.previewLightboxOpen && !this.previewComparisonWaiting
      && this._previewImageRequest === job.request && this._previewImageKey === job.key
      && this._previewImageElement === job.element && job.element.isConnected;
  },

  _commitPreviewViewerImage(job, image, original) {
    if (!this._previewViewerImageJobCurrent(job)) return;
    if (this._previewViewerImageSource(job.element) !== image.src) job.element.src = image.src;
    if (job.element.dataset) job.element.dataset.previewDisplayedKey = job.key;
    job.element.dispatchEvent?.(new CustomEvent('image-ready', {detail: {width: image.naturalWidth, height: image.naturalHeight}}));
    this.previewImageLoading = false; this.previewImageError = !original;
    this._setPreviewImageAvailable(true);
    if (original) this._prefetchPreviewNeighbors();
  },

  _failPreviewViewerImage(job) {
    if (!this._previewViewerImageJobCurrent(job)) return;
    const thumb = job.preview.thumb_url;
    const unavailable = () => {
      if (!this._previewViewerImageJobCurrent(job)) return;
      job.element.removeAttribute('src');
      if (job.element.dataset) delete job.element.dataset.previewDisplayedKey;
      this.previewImageLoading = false; this.previewImageError = true;
      this._setPreviewImageAvailable(false);
    };
    // Once both target sources fail, remove the previous sample: the heading
    // and generation information already describe the newly selected target.
    if (!thumb) {unavailable(); return;}
    if (this._previewViewerImageSource(job.element) === thumb && job.element.complete && job.element.naturalWidth) {
      if (job.element.dataset) job.element.dataset.previewDisplayedKey = job.key;
      this.previewImageLoading = false; this.previewImageError = true;
      this._setPreviewImageAvailable(true);
      return;
    }
    return window.AnimaImages.decode(thumb).then(image => this._commitPreviewViewerImage(job, image, false), unavailable);
  },

  _queuePreviewImage(slot, job) {
    const cache = this._previewOriginalCache ||= window.AnimaImages.createReadyCache(5);
    cache.cancelPrefetch();
    this._previewImageQueue ||= {active: new Set(), pending: new Map()};
    const loads = this._previewImageQueue;
    loads.pending.delete(slot);
    const cached = cache.get(job.key);
    if (cached) {if (job.current()) job.ready(cached); return;}
    loads.pending.set(slot, {...job, cache});
    this._drainPreviewImageQueue(loads);
  },

  _drainPreviewImageQueue(loads = this._previewImageQueue) {
    if (!loads || this._previewImageQueue !== loads || !this.previewLightboxOpen) return;
    while (loads.active.size < 2 && loads.pending.size) {
      const slot = loads.pending.has('current') ? 'current' : loads.pending.keys().next().value;
      const job = loads.pending.get(slot);
      loads.pending.delete(slot);
      if (!job.current()) continue;
      const cached = job.cache.get(job.key);
      if (cached) {job.ready(cached); continue;}
      loads.active.add(job);
      job.start?.();
      const ticket = job.cache.ticket();
      window.AnimaImages.decode(job.source).then(image => {
        if (!job.current()) return;
        job.cache.put(job.key, image, ticket);
        job.ready(image);
      }, job.failed).finally(() => {
        loads.active.delete(job);
        if (this._previewImageQueue === loads) this._drainPreviewImageQueue(loads);
      });
    }
  },

  _displayPreviewImage(element, preview) {
    if (!element || !preview) return;
    const key = this._previewImageCacheKey(preview);
    if (this._previewImageKey === key && this._previewImageElement === element) {
      if (this.weakNetworkMode || this.trainingActive) this._previewOriginalCache?.cancelPrefetch();
      else if (!this.previewImageLoading && !this.previewImageError) this._prefetchPreviewNeighbors();
      return;
    }
    this._previewOriginalCache?.cancelPrefetch();
    this._previewImageKey = key;
    const request = ++this._previewImageRequest;
    this._previewImageElement = element;
    this.previewImageLoading = true; this.previewImageError = false;
    this._setPreviewImageAvailable(false);
    element.alt = preview.name;
    window.AnimaImages.cancel(element);
    const job = {element, preview, key, request};
    // Keep a decoded displayed sample through prompt/page changes. A thumbnail
    // is only the initial placeholder when this element has no visible image.
    if (!this._previewViewerImageSource(element)) {
      if (element.dataset) delete element.dataset.previewDisplayedKey;
      if (preview.thumb_url) element.src = preview.thumb_url;
    }
    this._queuePreviewImage('current', {key, source: this._previewFullImageUrl(preview),
      current: () => this._previewViewerImageJobCurrent(job),
      ready: image => this._commitPreviewViewerImage(job, image, true),
      failed: () => this._failPreviewViewerImage(job)});
  },

  _updatePreviewLightbox() {
    this.cancelPreviewPaneDrag();
    if (this.previewTimelineMenu && this._previewTimelineMenuTarget() < 0) this.closePreviewTimelineMenu(false);
    const n = this.previews.length;
    if (!n) return;
    const p = this.previews[this.previewStep] || this.previews[0];
    this._syncPreviewReference();
    const waiting = this.previewCompareActive && this.previewComparisonWaiting;
    const currentKey = this._previewItemKey(p);
    const references = this.previewCompareActive ? this.previewReferences.filter(item => waiting || this._previewItemKey(item) !== currentKey) : [];
    const headingPreview = waiting ? this.previewReferences[0] : p;
    const img = document.getElementById('previewLightboxImg');
    if (waiting) {
      ++this._previewImageRequest; this._previewImageKey = '';
      this.previewImageLoading = this.previewImageError = false;
      this.previewImageAvailable = false;
      if (img) { window.AnimaImages.cancel(img); img.removeAttribute('src'); }
    } else this._displayPreviewImage(img, p);
    const currentStage = document.getElementById('previewCurrentStage');
    const placeholder = document.getElementById('previewComparisonPlaceholder');
    if (currentStage) currentStage.hidden = waiting;
    if (placeholder) placeholder.hidden = !waiting;
    const currentCaption = document.getElementById('previewCurrentCaption');
    if (currentCaption) currentCaption.hidden = waiting || !references.length;
    const currentCaptionSlot = document.getElementById('previewCurrentCaptionSlot');
    if (currentCaptionSlot) currentCaptionSlot.hidden = !references.length;
    this._updatePreviewReferencePanes(references);
    const currentLabel = document.getElementById('previewCurrentLabel');
    if (currentLabel) {
      const captionHtml = this._previewStageHeadingHtml(p);
      if (currentLabel.innerHTML !== captionHtml) currentLabel.innerHTML = captionHtml;
      currentLabel.title = this._previewStageLabel(p);
      currentCaption?.setAttribute('title', currentLabel.title);
    }
    this._applyPreviewPaneOrder();
    const original = document.getElementById('previewLightboxOriginal');
    if (original) {
      original.hidden = waiting || !p.url;
      if (p.url) original.href = p.url;
      else original.removeAttribute('href');
    }
    const c = document.getElementById('previewLightboxCounter');
    const chronologicalIndices = this._previewLightboxIndices();
    const displayIndices = this._previewLightboxDisplayIndices(chronologicalIndices);
    const indices = this._previewLightboxNavigationIndices(displayIndices);
    const displayPosition = indices.indexOf(this.previewStep);
    if (c) {
      const display = document.getElementById('previewLightboxCounterDisplay');
      const input = document.getElementById('previewLightboxPage');
      const total = document.getElementById('previewLightboxCounterTotal');
      if (display) {
        display.textContent = waiting || displayPosition < 0 ? '—' : String(displayPosition + 1);
        display.disabled = !indices.length;
        display.setAttribute?.('aria-label', this.t('monitor.previewPageNumber') + ' ' + display.textContent + ' / ' + indices.length);
      }
      if (input) {
        input.disabled = !indices.length;
        if (!this.previewPageEditing) input.value = displayPosition < 0 ? '' : String(displayPosition + 1);
      }
      if (total) total.textContent = String(indices.length);
      const digits = Math.max(4, String(indices.length).length);
      c.style?.setProperty('--preview-counter-width', (digits * 2 + 3) + 'ch');
      c.title = '';
    }
    const lbl = document.getElementById('previewLightboxLabel');
    if (lbl) {
      const label = waiting ? this.t('monitor.sampleComparison') : this._previewStageLabel(p);
      lbl.innerHTML = waiting ? '<strong>' + this.esc(label) + '</strong>' : this._previewStageHeadingHtml(p);
      lbl.setAttribute?.('aria-label', label);
      lbl.title = label === p.name ? p.name : label + '\n' + p.name;
    }
    const prompt = document.getElementById('previewLightboxPrompt');
    const promptText = document.getElementById('previewLightboxPromptText');
    if (prompt && promptText) {
      const text = this._samplePromptText(headingPreview);
      if (promptText.textContent !== text) promptText.textContent = text;
      prompt.title = text;
      prompt.hidden = !text;
    }
    const box = document.getElementById('previewLightbox');
    if (box) {
      const prevBtn = box.querySelector('.preview-lightbox-nav.prev');
      const nextBtn = box.querySelector('.preview-lightbox-nav.next');
      const sidePrev = document.getElementById('previewSideNavPrev'), sideNext = document.getElementById('previewSideNavNext');
      const noPrev = this._previewLightboxNavigationTarget(-1, displayIndices) < 0;
      const noNext = this._previewLightboxNavigationTarget(1, displayIndices) < 0;
      if (prevBtn) prevBtn.disabled = noPrev;
      if (nextBtn) nextBtn.disabled = noNext;
      if (sidePrev) sidePrev.disabled = noPrev;
      if (sideNext) sideNext.disabled = noNext;
    }
    const strip = document.getElementById('previewLightboxStrip');
    const batch = this._sampleDataModel().byBatch.get(this._sampleRecord(headingPreview).batch_id);
    if (strip && batch) {
      const hadStripFocus = strip.contains(document.activeElement);
      strip.hidden = !batch.indices.length;
      if (strip.hidden && hadStripFocus) document.getElementById('previewLightbox')?.querySelector('.preview-close')?.focus({ preventScroll: true });
      const signature = JSON.stringify(batch.indices.map(index => [index, this._previewItemKey(this.previews[index]), this._samplePromptButtonLabel(this.previews[index])]));
      if (strip.dataset.signature !== signature) {
        const hadFocus = strip.contains(document.activeElement);
        const focusedPath = hadFocus ? document.activeElement.dataset.previewPath : '';
        strip.innerHTML = batch.indices.map(index => '<button type="button" class="btn btn-sm btn-ghost preview-strip-item"'
          + ' data-preview-index="' + index + '" data-preview-path="' + this.esc(this._previewItemKey(this.previews[index]))
          + '" aria-pressed="false" @click="selectPreviewCaseByKey($event.currentTarget.dataset.previewPath)" aria-label="' + this.esc(this._samplePromptButtonLabel(this.previews[index])) + '">'
          + this.esc(this._samplePromptButtonLabel(this.previews[index])) + '</button>').join('');
        strip.dataset.signature = signature;
        if (hadFocus) {
          const focus = Array.from(strip.querySelectorAll('.preview-strip-item')).find(item => item.dataset.previewPath === focusedPath)
            || strip.querySelector('[data-preview-index="' + this.previewStep + '"]');
          focus?.focus({ preventScroll: true });
        }
      }
      strip.querySelectorAll('.preview-strip-item').forEach(item => {
        const active = Number(item.dataset.previewIndex) === (waiting ? this.previews.indexOf(headingPreview) : this.previewStep);
        item.classList.toggle('active', active);
        item.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
      this._revealPreviewPromptStrip();
      this.syncPreviewPromptBar();
    }
    this._updatePreviewViewTimeline(displayIndices);
    this.constrainPreviewView();
    this._syncPreviewLossOverlays();
  },

  _previewCompareLabel(preview) {
    const sample = this._sampleRecord(preview);
    const batch = this._sampleDataModel().byBatch.get(sample.batch_id);
    return [this._sampleStageText(batch?.label || sample.batch_label), this._sampleCaseLabel(preview)].filter(Boolean).join(' ') || preview.name;
  },

  _previewStageLabel(preview) {
    const sample = this._sampleRecord(preview);
    return this._sampleStageText(this._sampleDataModel().byBatch.get(sample.batch_id)?.label || sample.batch_label || preview?.name || '');
  },

  _previewCaptionTextHtml(current = false) {
    return '<span class="preview-caption-text"><span class="preview-caption-stage preview-stage-heading"' + (current ? ' id="previewCurrentLabel"' : '') + '></span>'
      + '<span class="preview-caption-baseline" hidden>' + this.esc(this.t('monitor.sampleLossBaseline')) + '</span>'
      + (current ? '<span class="preview-caption-current">' + this.esc(this.t('monitor.currentSample')) + '</span>' : '') + '</span>';
  },

  _previewInfoPreview() {
    return this.previewLightboxOpen && this.previewCompareActive && this.previewComparisonWaiting
      ? this.previewReferences[0] : this.previews[this.previewStep];
  },

  _previewGenerationInfoHtml(preview) {
    if (!preview) return '';
    const sample = this._sampleRecord(preview), params = sample.params || {};
    let html = '';
    const entries = [], add = (label, value) => {
      if (value != null && value !== '') entries.push([this.t('monitor.' + label), String(value)]);
    };
    const weightPath = value => typeof value === 'string' ? value : value?.path || '';
    add('sampleAxisPrompt', params.prompt);
    add('sampleNegativePrompt', params.negative_prompt);
    add('sampleAxisSeed', sample.seed ?? params.seed);
    if (params.width != null && params.height != null) add('sampleImageSize', params.width + ' × ' + params.height);
    add('sampleAxisSteps', params.steps);
    if (params.requested_steps != null && params.requested_steps !== params.steps) add('sampleRequestedSteps', params.requested_steps);
    add('sampleAxisCfg', params.cfg_scale);
    add('sampleAxisSampler', params.sampler);
    add('sampleAxisScheduler', params.scheduler);
    add('sampleAxisFlowShift', params.flow_shift);
    if (Array.isArray(params.uncond_skip_layers) && params.uncond_skip_layers.length) add('sampleUncondSkipLayers', params.uncond_skip_layers.join(', '));
    add('sampleBaseModel', weightPath(params.base_model));
    if (Array.isArray(params.loras) && params.loras.length) add('sampleExtraLoras', params.loras.map(lora => weightPath(lora) + (lora?.multiplier != null ? ' × ' + lora.multiplier : '')).join('\n'));
    if (params.model_variant?.turbo_dit) add('sampleTurboModel', weightPath(params.model_variant.turbo_dit));
    if (params.model_variant?.turbo_lora) add('sampleTurboLora', weightPath(params.model_variant.turbo_lora)
      + (params.model_variant.turbo_lora_multiplier != null ? ' × ' + params.model_variant.turbo_lora_multiplier : ''));
    if (entries.length) html += '<dl class="preview-generation-grid">' + entries.map(([label, value]) => '<dt>' + this.esc(label) + '</dt><dd>' + this.esc(value) + '</dd>').join('') + '</dl>';
    html += '<p class="preview-generation-file">' + this.esc(preview.name) + '</p>';
    return html;
  },
};
