/* 预览灯箱、时间轴与右键菜单渲染；由 monitor/artifacts/render.js 装配。 */
window.monitorLightboxRenderMixin = {
  // ═══════════════════════════════════════════════════════════
  //  预览灯箱：DOM 模板 + 开/关/翻页
  // ═══════════════════════════════════════════════════════════
  _previewLightboxHtml(t) {
    const svg = path => '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + path + '</svg>';
    const zoomOut = svg('<circle cx="11" cy="11" r="7"/><path d="M8 11h6m3 6 4 4"/>');
    const zoomIn = svg('<circle cx="11" cy="11" r="7"/><path d="M8 11h6m-3-3v6m6 3 4 4"/>');
    const close = svg('<path d="M6 6l12 12M18 6 6 18"/>');
    const left = svg('<path d="m15 18-6-6 6-6"/>');
    const right = svg('<path d="m9 18 6-6-6-6"/>');
    const sideNav = (dir, icon) => '<button type="button" id="previewSideNav' + (dir < 0 ? 'Prev' : 'Next') + '" class="preview-lightbox-side-nav ' + (dir < 0 ? 'prev' : 'next') + '" hidden disabled'
      + ' title="' + this.esc(this.t(dir < 0 ? 'imageViewer.previousHint' : 'imageViewer.nextHint')) + '" aria-label="' + this.esc(t(dir < 0 ? 'prev' : 'next')) + '"'
      + ' @pointerdown="startPreviewSideNavPress($event)" @pointermove="movePreviewSideNavPress($event)" @pointercancel="cancelPreviewSideNavPress($event)"'
      + ' @wheel="previewSideNavWheel($event)" @click="activatePreviewSideNav($event, ' + dir + ')"><span>' + icon + '</span></button>';
    const stage = () => '<div class="preview-view-stage">'
      + '<img id="previewLightboxImg" class="preview-view-image" alt="" draggable="false"' + this._previewPaneImageEventsHtml() + ' @load="resizePreviewComparisonImages()">'
      + '<button type="button" class="btn btn-sm btn-secondary preview-view-error" x-show="previewImageError" @click.stop="retryPreviewImage()">' + this.esc(t('previewImageRetry')) + '</button></div>';
    return '<dialog class="preview-lightbox modal-overlay" id="previewLightbox" x-dialog="previewLightboxOpen" @click.self="closePreviewLightbox()" @dialog-close="closePreviewLightbox()" @dialog-after-close="clearPreviewLightbox()" @keydown.capture="if (_previewPaneDrag && $event.key === \'Escape\') {previewLightboxKeydown($event);$event.stopImmediatePropagation()}" @keydown="previewLightboxKeydown($event)" @resize.window="resizePreviewLightbox()" aria-label="' + this.esc(t('previewSamples')) + '" x-cloak>'
      + '<div class="modal preview-lightbox-window" :class="{\'is-comparing\': previewCompareActive, \'is-horizontal-comparison\': previewCompareActive && previewComparisonLayout === \'horizontal\'}"><div class="modal-header preview-lightbox-topbar">'
      + '<div class="preview-lightbox-heading"><div class="preview-lightbox-title"><span id="previewLightboxLabel" class="preview-stage-heading"></span>'
      + this._previewInfoButtonHtml(t, 'previewInfoButton')
      + '<span id="previewLightboxPrompt" class="preview-lightbox-prompt" x-loop-marquee hidden><span id="previewLightboxPromptText"></span></span></div>'
      + '<div class="preview-lightbox-navigation" role="group" aria-label="' + this.esc(t('sampleBatchSelect')) + '">'
      + '<button type="button" class="btn-icon preview-lightbox-nav prev" @click="previewLightboxNav(-1)" title="' + this.esc(this.t('imageViewer.previousHint')) + '" aria-label="' + this.esc(t('prev')) + '" aria-keyshortcuts="ArrowLeft">' + left + '</button>'
      + '<span id="previewLightboxCounter" class="preview-lightbox-counter"><span class="preview-lightbox-counter-current"><button type="button" id="previewLightboxCounterDisplay" class="preview-lightbox-counter-display" x-show="!previewPageEditing" @click="openPreviewPageEditor()" aria-label="' + this.esc(t('previewPageNumber')) + '"></button><input id="previewLightboxPage" class="preview-lightbox-page" x-show="previewPageEditing" x-cloak type="text" inputmode="numeric" autocomplete="off" spellcheck="false" aria-label="' + this.esc(t('previewPageNumber')) + '" aria-describedby="previewLightboxCounterTotal" @focus="beginPreviewPageEdit($event)" @input="updatePreviewPageDraft($event)" @compositionend="updatePreviewPageDraft($event)" @blur="commitPreviewPageEdit($event)" @keydown="previewPageKeydown($event)"></span><span class="preview-lightbox-counter-divider" aria-hidden="true">/</span><span id="previewLightboxCounterTotal" class="preview-lightbox-counter-total"></span></span>'
      + '<button type="button" class="btn-icon preview-lightbox-nav next" @click="previewLightboxNav(1)" title="' + this.esc(this.t('imageViewer.nextHint')) + '" aria-label="' + this.esc(t('next')) + '" aria-keyshortcuts="ArrowRight">' + right + '</button></div>'
      + '</div>'
      + '<div class="preview-lightbox-tools">'
      + '<button type="button" class="btn btn-sm btn-primary preview-new-samples" x-show="_previewHasNewInViewerSequence()" @click="jumpToLatestPreview()">' + this.esc(t('previewNewSamples')) + '</button>'
      + '<button type="button" id="previewReferenceButton" class="btn btn-sm btn-secondary preview-tool-action" :class="{ active: previewCompareActive }" :disabled="!previewCompareActive && !canPinCurrentPreview()" :title="previewReferenceActionTitle()" :aria-pressed="previewCompareActive ? \'true\' : \'false\'" @click="togglePreviewReference()" x-text="previewCompareActive ? t(\'monitor.sampleEndCompare\') : t(\'monitor.sampleCompareReference\')"></button>'
      + '<button type="button" class="btn btn-sm btn-ghost preview-tool-action" x-show="previewCompareActive && !previewComparisonWaiting" :disabled="!canPinCurrentPreview()" @click="pinCurrentPreviewReference()" title="' + this.esc(t('samplePinRightHint')) + '" x-text="t(\'monitor.sampleAddToComparison\')"></button>'
      + '<a class="btn btn-sm btn-ghost preview-tool-action" id="previewLightboxOriginal" target="_blank" rel="noopener">' + this.esc(t('openOriginal')) + '</a>'
      + '<div class="preview-lightbox-zoom">'
      + '<button type="button" class="btn-icon preview-icon-button" @click="setPreviewViewScale(previewViewScale / 1.18)" :disabled="previewViewAtFit()" title="' + this.esc(this.t('tagEditor.zoomOut')) + '" aria-label="' + this.esc(this.t('tagEditor.zoomOut')) + '">' + zoomOut + '</button>'
      + '<button type="button" class="preview-zoom-value" @click="resetPreviewView(true)" :title="previewViewZoomLabel() + \', \' + t(\'imageViewer.zoomHint\')" aria-keyshortcuts="0" x-text="previewViewZoomLabel()"></button>'
      + '<button type="button" class="btn-icon preview-icon-button" @click="setPreviewViewScale(previewViewScale * 1.18)" :disabled="previewViewScale >= 8" title="' + this.esc(this.t('tagEditor.zoomIn')) + '" aria-label="' + this.esc(this.t('tagEditor.zoomIn')) + '">' + zoomIn + '</button></div>'
      + '<button type="button" class="btn-icon preview-icon-button preview-close" data-dialog-autofocus @click="closePreviewLightbox()" title="' + this.esc(this.t('imageViewer.closeHint')) + '" aria-label="' + this.esc(t('close')) + '" aria-keyshortcuts="Escape">' + close + '</button></div></div>'
      + '<div class="preview-lightbox-body"><div id="previewLightboxCanvas" class="preview-lightbox-canvas">'
      + '<div id="previewLightboxViewport" class="preview-lightbox-panes" :class="{zoomed: !previewViewAtFit(), panning: previewViewPanning}" @scroll.passive="queuePreviewSideNavLayout()" @wheel="zoomPreviewView($event)" @pointerdown="startPreviewPan($event)" @pointermove="movePreviewPan($event)" @pointerup="stopPreviewPan($event)" @pointercancel="stopPreviewPan($event)" @lostpointercapture="stopPreviewPan($event)" @dblclick="if (!$event.target.closest(\'button\')) { $event.preventDefault(); resetPreviewView(true); }" @dragstart.prevent><div id="previewLightboxExtent" class="preview-lightbox-extent"><div id="previewLightboxGroup" class="preview-lightbox-group"><div id="previewReferencePanes" class="preview-reference-panes" hidden></div>'
      + '<div class="preview-lightbox-pane preview-current-pane" @contextmenu="openPreviewPaneMenu($event)"><div id="previewCurrentStage" class="preview-current-stage">' + stage() + '</div><div id="previewComparisonPlaceholder" class="preview-comparison-placeholder" hidden>' + this.esc(t('sampleSelectComparison')) + '</div><div id="previewCurrentCaptionSlot" class="preview-caption-slot" hidden><div class="preview-pane-caption" id="previewCurrentCaption"' + this._previewPaneCaptionEventsHtml() + ' hidden>' + this._previewCaptionTextHtml(true) + '</div></div></div></div></div></div>'
      + '<div id="previewLossLayer" class="preview-loss-layer" x-effect="_syncPreviewLossOverlays()" @pointerdown.stop @click.stop @dblclick.stop @wheel.stop="if (previewCompareActive) previewSideNavWheel($event)" hidden></div>'
      + sideNav(-1, left) + sideNav(1, right)
      + '</div><div class="preview-lightbox-footer"><div id="previewLightboxBar" class="preview-lightbox-bar">' + this._previewPromptBarArrowHtml(t, -1)
      + '<div id="previewLightboxStrip" class="preview-lightbox-strip" role="group" aria-label="' + this.esc(t('sampleBatchImages')) + '" @scroll.passive="syncPreviewPromptBar()" @pointerdown="startPreviewPromptBarDrag($event)" @pointermove="movePreviewPromptBarDrag($event)" @pointerup="endPreviewPromptBarDrag($event)" @pointercancel="endPreviewPromptBarDrag($event)" @lostpointercapture="endPreviewPromptBarDrag($event)" @pointerleave="leavePreviewPromptBarDrag($event)" @click.capture="suppressPreviewPromptBarClick($event)" @dragstart.prevent></div>'
      + this._previewPromptBarArrowHtml(t, 1)
      + '<div class="preview-lightbox-bar-controls" x-effect="previewCompareActive; $nextTick(() => syncPreviewPromptBar())">'
      + this._sampleLossControlHtml('previewLossMode') + '<div x-show="previewCompareActive" x-cloak>'
      + this._monitorSelectHtml([{value: 'horizontal', label: t('sampleCompareHorizontal')}, {value: 'vertical', label: t('sampleCompareVertical')}], this.previewComparisonLayout, t('sampleCompareLayout'), 'previewComparisonLayout', 'setPreviewComparisonLayout($event.target.value)')
      + '</div><div x-show="previewViewTimelineAvailable" x-cloak>' + this._sampleSortControlHtml('previewViewerSort') + '</div>'
      + '<div class="m-sample-view-toggle" x-show="previewViewTimelineAvailable"><span id="previewTimelineToggleLabel">' + this.esc(t('sampleThumbnails')) + '</span><label class="toggle"><input type="checkbox" role="switch" :checked="previewViewTimelineVisible" aria-labelledby="previewTimelineToggleLabel" aria-controls="previewLightboxTimelineFrame" @change="togglePreviewViewTimeline($event)"><span class="toggle-track"><span class="toggle-thumb"></span></span></label></div>'
      + this._previewTimelineLocateHtml(t) + '</div></div>'
      + '<div id="previewLightboxTimelineFrame" class="preview-view-timeline-frame" :class="{\'is-collapsed\': !previewViewTimelineVisible}" :inert="!previewViewTimelineVisible" :aria-hidden="!previewViewTimelineVisible" hidden><div class="preview-view-timeline-clip"><div id="previewLightboxTimeline" class="preview-view-timeline" role="group" aria-label="' + this.esc(t('sampleBatchSelect')) + '" @load.capture="previewThumbnailResult($event,false)" @error.capture="previewThumbnailResult($event,true)" @keydown="previewViewTimelineKeydown($event)" @wheel="scrollPreviewViewTimeline($event)"'
      + ' @pointerdown="startPreviewViewTimelineDrag($event)" @pointermove="movePreviewViewTimelineDrag($event)" @pointerup="endPreviewViewTimelineDrag($event)" @pointercancel="endPreviewViewTimelineDrag($event)" @pointerleave="leavePreviewViewTimeline($event)" @click.capture="suppressPreviewViewTimelineClick($event)" @dragstart.prevent hidden></div>'
      + '</div></div>'
      + '</div></div></div>'
      + this._previewTimelineContextMenuHtml(t) + '</dialog>'
      + '<dialog id="previewInfoDialog" class="modal-overlay preview-info-overlay" x-dialog="previewInfoOpen" @click.self.stop="previewInfoOpen=false" @dialog-close.stop="previewInfoOpen=false" @dialog-after-close.stop="previewInfoOpen=false" @keydown.stop aria-labelledby="previewInfoTitle" x-cloak>'
      + '<div class="modal preview-info-window"><div class="modal-header"><h3 id="previewInfoTitle">' + this.esc(t('sampleGenerationInfo')) + '</h3>'
      + '<button type="button" class="btn-icon preview-icon-button" data-dialog-autofocus @click="previewInfoOpen=false" aria-label="' + this.esc(t('close')) + '">' + close + '</button></div>'
      + '<div class="modal-body preview-info-content" id="previewGenerationInfo" x-html="previewInfoOpen ? _previewGenerationInfoHtml(_previewInfoPreview()) : \'\'"></div></div></dialog>';
  },

  openPreviewLightbox(i) {
    if (!this.previews.length) return;
    if (!this.previewLightboxOpen) this.clearPreviewLightbox();
    this.previewStep = Math.max(0, Math.min(i, this.previews.length - 1));
    this.sampleBatchId = this._sampleRecord(this.previews[this.previewStep], this.previewStep).batch_id;
    const box = document.getElementById('previewLightbox');
    if (!box) return;
    if (this.sampleBatchId === this._sampleDataModel().batches.at(-1)?.id) this._acknowledgeNewPreviews();
    this.previewLightboxOpen = true;
    this.resetPreviewView();
    this._updatePreviewLightbox();
    if (this.weakNetworkMode) this.schedulePreviewMediaLoads(box);
    this._revealPreviewViewAfterOpen(box);
  },

  _revealPreviewViewAfterOpen(box) {
    this._previewOpenObserver?.disconnect();
    this._previewOpenObserver = null;
    // Long histories can delay Alpine's next tick. Wait for the dialog's open
    // attribute before continuing.
    const onOpen = () => {
      if (!this.previewLightboxOpen || !box.isConnected || !box.open) return;
      this._previewOpenObserver?.disconnect();
      this._previewOpenObserver = null;
      requestAnimationFrame(() => {
        if (this.previewLightboxOpen && box.isConnected && box.open) {
          this._connectPreviewViewportResize();
          this.resizePreviewComparisonImages();
          this._revealPreviewViewTimeline();
          this._revealPreviewPromptStrip();
          this.syncPreviewPromptBar();
        }
      });
    };
    if (box.open) onOpen();
    else if (typeof MutationObserver !== 'undefined') {
      this._previewOpenObserver = new MutationObserver(onOpen);
      this._previewOpenObserver.observe(box, { attributes: true, attributeFilter: ['open'] });
    } else {
      let attempts = 0;
      const retry = () => {
        if (!this.previewLightboxOpen || !box.isConnected) return;
        if (box.open) onOpen();
        else if (attempts++ < 120) requestAnimationFrame(retry);
      };
      requestAnimationFrame(retry);
    }
  },

  closePreviewLightbox() {
    this.cancelPreviewPaneDrag();
    this._cancelPreviewPaneAnimations();
    this._cancelPreviewReset();
    this.stopPreviewPan();
    if (this._previewSideNavFrame != null) cancelAnimationFrame(this._previewSideNavFrame);
    this._previewSideNavFrame = null; this._previewSideNavPress = null;
    this.closePreviewTimelineMenu(false);
    this.cancelPreviewPromptBarDrag();
    if (!this.previewLightboxOpen) return;
    this._resetPreviewPageEditor();
    this.previewInfoOpen = false;
    this.previewLightboxOpen = false;
    this._previewOpenObserver?.disconnect();
    this._previewOpenObserver = null;
    this._previewClosePending = true;
    this._cancelPreviewRailDrag('_previewViewTimeline');
    // Keep the visible sources until the closing animation has finished.
    this._clearPreviewImageLoading();
    if (this.weakNetworkMode && this.currentRoute === 'monitor-dashboard' && this.monitorTab === 'samples') {
      this._cancelPreviewMediaQueue();
      const content = document.getElementById('monitorTabContent');
      if (content) this.schedulePreviewMediaLoads(content);
    }
  },

  clearPreviewLightbox() {
    this.closePreviewTimelineMenu(false);
    this.cancelPreviewPromptBarDrag();
    if (this.previewLightboxOpen) return;
    this._resetPreviewPageEditor();
    this.previewInfoOpen = false;
    const restoreSample = this._previewClosePending && this.currentRoute === 'monitor-dashboard'
      && this.monitorTab === 'samples' && this.previews[this.previewStep];
    const image = document.getElementById('previewLightboxImg');
    if (image) { window.AnimaImages.cancel(image); image.removeAttribute('src'); }
    this._clearPreviewReferenceImages();
    this._previewClosePending = false;
    this.stopPreviewComparison();
    this._previewImageKey = '';
    this.previewImageLoading = this.previewImageError = false;
    this.previewImageAvailable = false;
    this._clearPreviewLossOverlays();
    this._previewGroupGeometry = null; this._previewViewportLayout = null; this._previewViewFitScale = 1;
    this.resetPreviewView();
    if (restoreSample) {
      const item = document.getElementById('sample-' + encodeURIComponent(this._previewItemKey(restoreSample)));
      const cover = document.getElementById('sampleBatch-' + encodeURIComponent(this._sampleRecord(restoreSample).batch_id));
      (item || cover)?.focus({ preventScroll: true });
    }
  },

  togglePreviewReference() {
    if (this.previewCompareActive) this.stopPreviewComparison();
    else if (this.canPinCurrentPreview()) this.startPreviewComparison();
  },

  previewImageAvailable: false,

  canPinCurrentPreview() {
    return this.previewImageAvailable && !this.previewImageLoading && this.canCompareCurrentPreview();
  },

  _setPreviewImageAvailable(available) {
    this.previewImageAvailable = available;
    this._refreshPreviewTimelineMenuActions();
  },

  previewReferenceActionTitle() {
    if (this.previewCompareActive) return '';
    if (this.previewImageLoading) return this.t('monitor.loading');
    if (!this.previewImageAvailable) return this.t('monitor.previewImageFailed');
    return this.t(this.canCompareCurrentPreview() ? 'monitor.samplePinCurrentHint' : 'monitor.sampleNoReferenceMatch');
  },

  pinCurrentPreviewReference() {
    if (!this.canPinCurrentPreview() || !this.setCurrentPreviewAsReference()) return;
    // Keep keyboard navigation with the right-side time point after pinning.
    const timeline = document.getElementById('previewLightboxTimeline');
    const selected = timeline?.querySelector('[aria-pressed="true"]');
    (selected || document.getElementById('previewReferenceButton'))?.focus({ preventScroll: true });
  },

  previewLightboxNav(dir) {
    this.closePreviewTimelineMenu(false);
    if (!this.previews.length) return;
    const next = this._previewLightboxNavigationTarget(dir);
    if (next >= 0 && this.selectPreviewComparisonCurrent(next)) this._updatePreviewLightbox();
  },

  queuePreviewSideNavLayout() {
    if (!this.previewLightboxOpen || this._previewSideNavFrame != null || !document.getElementById('previewLightboxCanvas')) return;
    this._previewSideNavFrame = requestAnimationFrame(() => {
      this._previewSideNavFrame = null;
      this._layoutPreviewSideNav();
    });
  },

  _layoutPreviewSideNav() {
    this._layoutPreviewLossOverlays();
    const canvas = document.getElementById('previewLightboxCanvas'), viewport = document.getElementById('previewLightboxViewport');
    const group = document.getElementById('previewLightboxGroup');
    const prev = document.getElementById('previewSideNavPrev'), next = document.getElementById('previewSideNavNext');
    if (!canvas || !viewport || !group || !prev || !next || !this.previewLightboxOpen) return;
    const canvasRect = canvas.getBoundingClientRect(), viewRect = viewport.getBoundingClientRect(), groupRect = group.getBoundingClientRect();
    const scale = canvas.offsetWidth ? canvasRect.width / canvas.offsetWidth : 0;
    if (!scale || !viewport.clientWidth || !viewport.clientHeight) {prev.hidden = next.hidden = true; return;}
    const left = (viewRect.left - canvasRect.left) / scale, top = (viewRect.top - canvasRect.top) / scale;
    const right = Math.max(0, canvas.clientWidth - left - viewport.clientWidth);
    const bottom = Math.max(0, canvas.clientHeight - top - viewport.clientHeight);
    const groupLeft = (groupRect.left - viewRect.left) / scale, groupRight = (groupRect.right - viewRect.left) / scale;
    const clamp = value => Math.max(0, Math.min(viewport.clientWidth, value));
    for (let [button, edge, width] of [[prev, 'left', clamp(groupLeft)], [next, 'right', clamp(viewport.clientWidth - groupRight)]]) {
      // When a single image fills the canvas, keep a small edge target over
      // the image. Comparison panes retain their unobstructed controls.
      const imageEdge = width < 24 && !this.previewCompareActive;
      if (imageEdge) width = Math.min(56, viewport.clientWidth / 2);
      if (button.hidden !== (width < 24)) button.hidden = width < 24;
      if (button.classList.contains('is-narrow') !== (width < 56)) button.classList.toggle('is-narrow', width < 56);
      if (button.classList.contains('is-image-edge') !== imageEdge) button.classList.toggle('is-image-edge', imageEdge);
      const layout = {[edge]: (edge === 'left' ? left : right) + 'px', top: top + 'px', bottom: bottom + 'px', width: width + 'px'};
      for (const [property, value] of Object.entries(layout)) if (button.style[property] !== value) button.style[property] = value;
    }
  },

  _previewDisplayedCurrentPreview(image = document.getElementById('previewLightboxImg')) {
    // Read both flags even while old pixels remain, so the ready swap updates Alpine effects.
    const loading = this.previewImageLoading, available = this.previewImageAvailable;
    const selected = this.previews[this.previewStep], displayedKey = image?.dataset?.previewDisplayedKey;
    const displayed = displayedKey && this._previewViewerImageSource(image)
      ? selected && this._previewImageCacheKey(selected) === displayedKey ? selected
        : this.previews.find(preview => this._previewImageCacheKey(preview) === displayedKey) : null;
    return displayed || (!loading && available ? selected : null);
  },

  _syncPreviewLossOverlays() {
    // This effect tracks scalar updates as well as the displayed image. The
    // Single-image panels stay outside the scaled group; comparisons follow their image stages.
    const mode = this.sampleEffectiveLossMode;
    const layer = document.getElementById('previewLossLayer');
    if (!layer) return;
    const nodes = layer._lossNodes || (layer._lossNodes = new Map());
    if (!this.previewLightboxOpen || !mode || mode === 'off') {
      if (nodes.size) this._clearPreviewLossOverlays(layer);
      if (!layer.hidden) layer.hidden = true;
      return;
    }
    const wanted = new Map();
    // Image loading deliberately keeps the last decoded pixels on screen.
    // Follow that committed file until the replacement is ready, including
    // when loss is enabled midway through a load (there may be no old node).
    if (!this.previewComparisonWaiting) {
      const wrapper = document.getElementById('previewCurrentStage');
      const stage = wrapper?.querySelector?.('.preview-view-stage') || wrapper, preview = this._previewDisplayedCurrentPreview();
      if (preview && stage) wanted.set('current', {preview, stage});
    }
    if (this.previewCompareActive) {
      for (const [key, entry] of this._previewReferenceMedia?.entries || []) {
        const stage = entry.pane.querySelector('.preview-view-stage');
        const available = entry.status === 'ready' || !!entry.image.getAttribute('src');
        if (stage && available) wanted.set('reference:' + key, {preview: entry.preview, stage});
      }
    }
    for (const [key, node] of nodes) {
      if (!wanted.has(key)) {node.motion?.cancel(); node.anchor.remove(); nodes.delete(key);}
    }
    for (const [key, item] of wanted) {
      let node = nodes.get(key);
      if (!node) {
        const anchor = document.createElement('div'), overlay = document.createElement('div');
        anchor.className = 'preview-loss-anchor'; anchor.hidden = true;
        overlay.className = 'm-sample-loss-overlay';
        anchor.append(overlay);
        node = {anchor, overlay, html: ''}; nodes.set(key, node);
      }
      node.stage = item.stage;
      const parent = this.previewCompareActive ? item.stage : layer;
      if (node.parent !== parent) {
        node.motion?.cancel(); node.motion = null; node.motionStyle = null;
        for (const property of ['left', 'top', 'width', 'height']) if (node.anchor.style[property]) node.anchor.style[property] = '';
        node.anchor.dataset.imageAnchored = this.previewCompareActive ? 'true' : 'false';
        parent.append(node.anchor); node.parent = parent;
      }
      if (node.overlay.dataset.lossMode !== mode) node.overlay.dataset.lossMode = mode;
      const path = this._previewItemKey(item.preview);
      if (node.overlay.dataset.previewPath !== path) node.overlay.dataset.previewPath = path;
      const html = this._sampleLossOverlayHtml(item.preview, true);
      if (node.html !== html) {node.overlay.innerHTML = html; node.html = html;}
    }
    const hidden = this.previewCompareActive || !nodes.size;
    if (layer.hidden !== hidden) layer.hidden = hidden;
    this._layoutPreviewLossOverlays();
  },

  _clearPreviewLossOverlays(layer = document.getElementById('previewLossLayer')) {
    if (!layer) return;
    for (const node of layer._lossNodes?.values() || []) {node.motion?.cancel(); node.anchor.remove();}
    layer.replaceChildren(); layer._lossNodes?.clear(); layer.hidden = true;
  },

  _setPreviewTransientStyle(owner, element, styles) {
    if (Object.entries(styles).every(([key, value]) => owner.motionStyle?.[key] === value)) return;
    owner.motionStyle = styles;
    if (element.animate) {
      // A paused native effect updates geometry without per-frame DOM attributes.
      const keyframe = {offset: 0, ...styles};
      if (owner.motion) owner.motion.effect.setKeyframes([keyframe]);
      else {
        owner.motion = element.animate([keyframe], {duration: 1, fill: 'both'});
        owner.motion.finished.catch(() => {});
        owner.motion.pause(); owner.motion.currentTime = 0;
      }
    } else {
      for (const [key, value] of Object.entries(styles)) if (element.style[key] !== value) element.style[key] = value;
    }
  },

  _layoutPreviewLossOverlays() {
    const layer = document.getElementById('previewLossLayer');
    const viewport = document.getElementById('previewLightboxViewport');
    if (!this.previewLightboxOpen || !layer?._lossNodes?.size || !viewport) return;
    if (this.previewCompareActive) {
      // Comparison panels share the native scroll/drag/FLIP tree with their images.
      const visibility = [...layer._lossNodes.values()].map(node => ({node,
        hidden: node.anchor.offsetHeight < node.overlay.offsetHeight + 16}));
      for (const {node, hidden} of visibility) if (node.anchor.hidden !== hidden) node.anchor.hidden = hidden;
      return;
    }
    const node = layer._lossNodes.get('current');
    if (!node) return;
    const frame = viewport.getBoundingClientRect(), origin = layer.getBoundingClientRect();
    const ratio = layer.offsetWidth ? origin.width / layer.offsetWidth : 0;
    if (!(ratio > 0)) return;
    const bounds = {left: frame.left + (viewport.clientLeft || 0) * ratio,
      top: frame.top + (viewport.clientTop || 0) * ratio,
      width: (viewport.clientWidth ?? frame.width / ratio) * ratio,
      height: (viewport.clientHeight ?? frame.height / ratio) * ratio};
    bounds.right = bounds.left + bounds.width; bounds.bottom = bounds.top + bounds.height;
    const inset = value => Math.max(0, value / ratio).toFixed(2) + 'px';
    const clip = 'inset(' + [bounds.top - origin.top, origin.right - bounds.right,
      origin.bottom - bounds.bottom, bounds.left - origin.left].map(inset).join(' ') + ')';
    if (layer._lossClip !== clip) {layer.style.clipPath = clip; layer._lossClip = clip;}
    // Anchor to the fixed frame, not the client height reduced by a scrollbar.
    // The overlay's 10px bottom inset clears the 8px bar; clipping still follows
    // the usable viewport so the panel never intercepts scrollbar interaction.
    const width = bounds.width / ratio, height = frame.height / ratio - 2 * (viewport.clientTop || 0);
    this._setPreviewTransientStyle(node, node.anchor, {left: (bounds.left - origin.left) / ratio + 'px',
      top: (bounds.top - origin.top) / ratio + 'px', width: width + 'px', height: height + 'px'});
    const hidden = width <= 0 || height < node.overlay.offsetHeight + 16;
    if (node.anchor.hidden !== hidden) node.anchor.hidden = hidden;
  },

  startPreviewSideNavPress(event, viewport = document.getElementById('previewLightboxViewport')) {
    if (event.button !== 0) return;
    if (!viewport) return;
    this._previewSideNavPress = {pointerId: event.pointerId, x: event.clientX, y: event.clientY, viewport, moved: false};
    event.currentTarget.setPointerCapture?.(event.pointerId);
  },

  movePreviewSideNavPress(event, startPan = start => this.startPreviewPan(start), movePan = move => this.movePreviewPan(move)) {
    const press = this._previewSideNavPress;
    if (!press || press.pointerId !== event.pointerId) return;
    if (!press.moved && Math.hypot(event.clientX - press.x, event.clientY - press.y) <= 6) return;
    if (!press.moved) {
      press.moved = true;
      // Hand a drag to the existing viewport pan, retaining the original start.
      startPan({currentTarget: press.viewport, target: {}, button: 0, pointerId: press.pointerId,
        clientX: press.x, clientY: press.y, preventDefault() {}});
    }
    movePan(event);
  },

  cancelPreviewSideNavPress(event) {
    if (this._previewSideNavPress?.pointerId === event.pointerId) this._previewSideNavPress = null;
  },

  activatePreviewSideNav(event, direction, sidebar = false) {
    const press = this._previewSideNavPress;
    this._previewSideNavPress = null;
    if (event.detail !== 0 && press?.moved) return;
    if (sidebar) this.sampleSidebarNav(direction);
    else this.previewLightboxNav(direction);
  },

  previewSideNavWheel(event) {
    this.cancelPreviewPaneDrag();
    if (this.previewCompareActive && (event.ctrlKey || event.metaKey)) {event.preventDefault(); return;}
    const viewport = document.getElementById('previewLightboxViewport');
    if (!viewport) return;
    if (Math.abs(event.deltaX || 0) > Math.abs(event.deltaY || 0)
        || (this.previewCompareActive && this.previewComparisonLayout === 'vertical' && !event.ctrlKey && !event.metaKey)) {
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? viewport.clientHeight : 1;
      const left = viewport.scrollLeft, top = viewport.scrollTop;
      viewport.scrollLeft += (event.deltaX || 0) * unit;
      viewport.scrollTop += (event.deltaY || 0) * unit;
      if (viewport.scrollLeft !== left || viewport.scrollTop !== top) event.preventDefault();
      return;
    }
    this.zoomPreviewView(event, true);
  },

  _resetPreviewPageEditor() {
    this.previewPageEditing = false; this.previewPageDraft = ''; this._previewPageLastDraft = '';
  },

  _normalizePreviewPageDraft(value) {
    return String(value ?? '').replace(/[０-９]/g, digit => String(digit.charCodeAt(0) - 0xff10)).trim();
  },

  _previewPagePosition(indices = this._previewLightboxNavigationIndices()) {
    return indices.indexOf(this.previewStep) + 1;
  },

  openPreviewPageEditor() {
    if (!this._previewLightboxNavigationIndices().length) return;
    this.previewPageEditing = true;
    this.previewPageDraft = String(this._previewPagePosition() || 1);
    this._previewPageLastDraft = this.previewPageDraft;
    const focus = () => {
      if (!this.previewPageEditing) return;
      const input = document.getElementById('previewLightboxPage');
      if (input) { input.value = this.previewPageDraft; input.focus?.(); input.select?.(); }
    };
    if (typeof this.$nextTick === 'function') this.$nextTick(focus);
    else focus();
  },

  beginPreviewPageEdit(event) {
    if (!this._previewLightboxNavigationIndices().length) return;
    const input = event.currentTarget;
    this.previewPageEditing = true;
    this.previewPageDraft = String(this._previewPagePosition() || 1);
    this._previewPageLastDraft = this.previewPageDraft;
    input.value = this.previewPageDraft;
    input.select?.();
  },

  updatePreviewPageDraft(event) {
    if (!this.previewPageEditing || event.isComposing) return;
    const input = event.currentTarget, draft = this._normalizePreviewPageDraft(input.value);
    if (draft === '' || draft === '-' || /^-?\d+$/.test(draft)) {
      this.previewPageDraft = draft; this._previewPageLastDraft = draft;
    }
    input.value = this._previewPageLastDraft;
  },

  commitPreviewPageEdit(event) {
    if (!this.previewPageEditing) return false;
    const input = event?.currentTarget, indices = this._previewLightboxNavigationIndices();
    const draft = this._normalizePreviewPageDraft(input?.value ?? this.previewPageDraft);
    // Validate before Number conversion: very long integers may become
    // +/-Infinity and should clamp, while decimals/exponents/text are rejected.
    const page = /^-?\d+$/.test(draft) && indices.length
      ? Math.max(1, Math.min(indices.length, Number(draft))) : this._previewPagePosition(indices);
    this.previewPageEditing = false;
    this.previewPageDraft = page ? String(page) : ''; this._previewPageLastDraft = this.previewPageDraft;
    if (input) input.value = this.previewPageDraft;
    const index = indices[page - 1];
    if (index !== undefined && (index !== this.previewStep || this.previewComparisonWaiting)) this.selectPreviewTimeline(index);
    else this._updatePreviewLightbox();
    return true;
  },

  _focusPreviewPageNavigation(input) {
    const focus = () => {
      const timeline = document.getElementById('previewLightboxTimeline');
      const selected = this.previewViewTimelineVisible !== false && !timeline?.hidden && timeline?.querySelector('[aria-pressed="true"]');
      const box = document.getElementById('previewLightbox');
      const target = selected || box?.querySelector('.preview-lightbox-nav.next:not(:disabled)')
        || box?.querySelector('.preview-lightbox-nav.prev:not(:disabled)')
        || document.getElementById('previewLightboxCounterDisplay') || box?.querySelector('.preview-close');
      if (target) target.focus({preventScroll: true});
      else input?.blur?.();
    };
    if (typeof this.$nextTick === 'function') this.$nextTick(focus);
    else focus();
  },

  previewPageKeydown(event) {
    if (event.key === 'Tab') return;
    event.stopPropagation();
    if (event.isComposing) return;
    if (event.key === 'Enter') {
      event.preventDefault();
      this.commitPreviewPageEdit(event);
      this._focusPreviewPageNavigation(event.currentTarget);
    } else if (event.key === 'Escape') {
      event.preventDefault();
      this._resetPreviewPageEditor();
      event.currentTarget.value = String(this._previewPagePosition());
      this._focusPreviewPageNavigation(event.currentTarget);
    }
  },

  selectPreviewTimeline(index) {
    this.closePreviewTimelineMenu(false);
    if (!this._previewLightboxDisplayIndices().includes(index)) return;
    const preview = this.previews[index];
    if (this._isPreviewReference(preview)) {
      this.locatePreviewReference(this._previewItemKey(preview));
      return;
    }
    if (index === this.previewStep && !this.previewComparisonWaiting) return;
    if (this.selectPreviewComparisonCurrent(index)) this._updatePreviewLightbox();
  },

  locatePreviewReference(key) {
    const pane = this._previewReferenceMedia?.entries.get(key)?.pane;
    const viewport = document.getElementById('previewLightboxViewport');
    if (!this.previewLightboxOpen || !pane || !viewport) return;
    const bounds = viewport.getBoundingClientRect(), rect = pane.getBoundingClientRect();
    const scale = viewport.offsetWidth ? bounds.width / viewport.offsetWidth : 1;
    if (!rect.width || !rect.height || !Number.isFinite(scale) || scale <= 0) return;
    const left = bounds.left + (viewport.clientLeft || 0) * scale;
    const top = bounds.top + (viewport.clientTop || 0) * scale;
    const delta = (start, end, near, far) => end - start > far - near
      ? (start + end - near - far) / 2 : start < near ? start - near : end > far ? end - far : 0;
    const targetLeft = Math.max(0, Math.min(viewport.scrollWidth - viewport.clientWidth,
      viewport.scrollLeft + delta(rect.left, rect.right, left, left + viewport.clientWidth * scale) / scale));
    const targetTop = Math.max(0, Math.min(viewport.scrollHeight - viewport.clientHeight,
      viewport.scrollTop + delta(rect.top, rect.bottom, top, top + viewport.clientHeight * scale) / scale));
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches;
    this._highlightPreviewReference(pane, reduced);
    if (Math.abs(targetLeft - viewport.scrollLeft) < 1 && Math.abs(targetTop - viewport.scrollTop) < 1) return;
    // Scroll this viewport only; scrollIntoView also moves the outer gallery.
    if (typeof viewport.scrollTo === 'function') viewport.scrollTo({left: targetLeft, top: targetTop, behavior: reduced ? 'instant' : 'smooth'});
    else {viewport.scrollLeft = targetLeft; viewport.scrollTop = targetTop;}
  },

  _previewReferenceLocateAnimation: null,

  _highlightPreviewReference(pane, reduced) {
    this._previewReferenceLocateAnimation?.cancel();
    const indicator = pane.querySelector?.('.preview-reference-locate-flash');
    const frames = reduced ? [{opacity: 1}, {opacity: 1, offset: 0.99}, {opacity: 0}]
      : [{opacity: 0}, {opacity: 1, offset: 0.1}, {opacity: 1, offset: 0.7}, {opacity: 0}];
    const animation = indicator?.animate?.(frames, {duration: reduced ? 700 : 1400, easing: 'ease-out'});
    this._previewReferenceLocateAnimation = animation || null;
    animation?.finished.then(() => {
      if (this._previewReferenceLocateAnimation === animation) this._previewReferenceLocateAnimation = null;
    }, () => {});
  },

  selectPreviewTimelineByKey(key) {
    const index = this.previews.findIndex(preview => this._previewItemKey(preview) === key);
    if (index >= 0) this.selectPreviewTimeline(index);
  },

  selectPreviewCaseByKey(key) {
    this.closePreviewTimelineMenu(false);
    const index = this.previews.findIndex(preview => this._previewItemKey(preview) === key);
    if (index >= 0) this.selectPreviewCase(index);
  },

  previewViewTimelineKeydown(event) {
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const indices = this._previewLightboxNavigationIndices();
    let index;
    if (event.key === 'ArrowLeft') index = this._previewLightboxNavigationTarget(-1);
    else if (event.key === 'ArrowRight') index = this._previewLightboxNavigationTarget(1);
    else if (event.key === 'Home') index = indices[0];
    else if (event.key === 'End') index = indices.at(-1);
    else return;
    event.preventDefault(); event.stopPropagation();
    if (!Number.isInteger(index) || index < 0) return;
    this.selectPreviewTimeline(index);
    event.currentTarget.querySelector('[data-preview-index="' + index + '"]')?.focus({ preventScroll: true });
  },

  previewPromptBarOverflow: false,
  previewPromptBarAtStart: true,
  previewPromptBarAtEnd: true,
  _previewPromptBarDrag: null,
  _previewPromptBarSuppressClick: false,
  _previewPromptBarClickTimer: null,

  _previewPromptBarArrowHtml(t, direction) {
    const previous = direction < 0;
    const label = this.esc(t(previous ? 'samplePromptScrollLeft' : 'samplePromptScrollRight'));
    return '<button type="button" class="btn-icon preview-prompt-bar-arrow" x-show="previewPromptBarOverflow" x-cloak'
      + ' :disabled="' + (previous ? 'previewPromptBarAtStart' : 'previewPromptBarAtEnd') + '" @click="scrollPreviewPromptBar(' + (previous ? -1 : 1) + ')"'
      + ' title="' + label + '" aria-label="' + label + '"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
      + '<path d="' + (previous ? 'm15 18-6-6 6-6' : 'm9 18 6-6-6-6') + '"/></svg></button>';
  },

  syncPreviewPromptBar() {
    const rail = document.getElementById('previewLightboxStrip');
    if (!rail || rail.hidden || !rail.clientWidth) {
      this.previewPromptBarOverflow = false;
      this.previewPromptBarAtStart = this.previewPromptBarAtEnd = true;
      this.cancelPreviewPromptBarDrag();
      return;
    }
    const bar = rail.parentElement;
    const gap = parseFloat(window.getComputedStyle?.(bar)?.columnGap) || 0;
    // Test against the space available without arrows, so they cannot keep
    // themselves visible after the prompts fit following a resize/update.
    const arrowSpace = Array.from(bar?.querySelectorAll('.preview-prompt-bar-arrow') || [])
      .reduce((width, arrow) => width + (arrow.offsetWidth ? arrow.offsetWidth + gap : 0), 0);
    const overflow = rail.scrollWidth > rail.clientWidth + arrowSpace + 1;
    const changed = this.previewPromptBarOverflow !== overflow;
    this.previewPromptBarOverflow = overflow;
    const max = Math.max(0, rail.scrollWidth - rail.clientWidth);
    this.previewPromptBarAtStart = !overflow || rail.scrollLeft <= 1;
    this.previewPromptBarAtEnd = !overflow || max - rail.scrollLeft <= 1;
    if (!overflow) this.cancelPreviewPromptBarDrag();
    // x-show changes the rail width on the next Alpine flush.
    if (changed) this.$nextTick?.(() => this.syncPreviewPromptBar());
  },

  scrollPreviewPromptBar(direction) {
    const rail = document.getElementById('previewLightboxStrip');
    if (!rail || rail.hidden || !this.previewPromptBarOverflow) return;
    this.cancelPreviewPromptBarDrag();
    this._scrollSampleRail(rail, rail.scrollLeft + Math.sign(direction) * Math.max(80, rail.clientWidth * 0.75));
    this.syncPreviewPromptBar();
  },

  startPreviewPromptBarDrag(event) { this._startPreviewRailDrag(event, '_previewPromptBar'); },
  movePreviewPromptBarDrag(event) { this._movePreviewRailDrag(event, '_previewPromptBar'); this.syncPreviewPromptBar(); },
  endPreviewPromptBarDrag(event) { this._endPreviewRailDrag(event, '_previewPromptBar'); },
  leavePreviewPromptBarDrag(event) { this._leavePreviewRailDrag(event, '_previewPromptBar'); },
  suppressPreviewPromptBarClick(event) { this._suppressPreviewRailClick(event, '_previewPromptBar'); },
  cancelPreviewPromptBarDrag() { this._cancelPreviewRailDrag('_previewPromptBar'); },

  _previewViewTimelineDrag: null,
  _previewViewTimelineSuppressClick: false,

  startPreviewViewTimelineDrag(event) { this._startPreviewRailDrag(event, '_previewViewTimeline'); },
  movePreviewViewTimelineDrag(event) { this._movePreviewRailDrag(event, '_previewViewTimeline'); },
  endPreviewViewTimelineDrag(event) { this._endPreviewRailDrag(event, '_previewViewTimeline'); },
  leavePreviewViewTimeline(event) { this._leavePreviewRailDrag(event, '_previewViewTimeline'); },
  suppressPreviewViewTimelineClick(event) { this._suppressPreviewRailClick(event, '_previewViewTimeline'); },

  _startPreviewRailDrag(event, prefix) {
    if (event.button !== 0 || event.isPrimary === false) return;
    this._cancelPreviewRailDrag(prefix);
    const rail = event.currentTarget;
    if (rail.scrollWidth <= rail.clientWidth + 1) return;
    this._scrollSampleRail(rail, rail.scrollLeft, false);
    const width = rail.getBoundingClientRect?.().width;
    const scale = rail.offsetWidth && width ? width / rail.offsetWidth : 1;
    this[prefix + 'Drag'] = {rail, pointerId: event.pointerId, startX: event.clientX,
      startScroll: rail.scrollLeft, scale, dragging: false};
  },

  _movePreviewRailDrag(event, prefix) {
    const drag = this[prefix + 'Drag'];
    if (!drag || drag.pointerId !== event.pointerId) return;
    const distance = event.clientX - drag.startX;
    if (!drag.dragging && Math.abs(distance) <= 6) return;
    if (!drag.dragging) {
      drag.dragging = true;
      drag.rail.setPointerCapture?.(event.pointerId);
      drag.rail.classList.add('is-dragging');
    }
    const maximum = drag.rail.scrollWidth - drag.rail.clientWidth;
    drag.rail.scrollLeft = Math.max(0, Math.min(Number.isFinite(maximum) ? maximum : Infinity, drag.startScroll - distance / drag.scale));
    event.preventDefault();
  },

  _endPreviewRailDrag(event, prefix) {
    const drag = this[prefix + 'Drag'];
    if (!drag || drag.pointerId !== event.pointerId) return;
    this[prefix + 'Drag'] = null;
    if (drag.rail.hasPointerCapture?.(event.pointerId)) drag.rail.releasePointerCapture(event.pointerId);
    drag.rail.classList.remove('is-dragging');
    if (!drag.dragging) return;
    this[prefix + 'SuppressClick'] = true;
    this[prefix + 'ClickTimer'] = setTimeout(() => {
      this[prefix + 'SuppressClick'] = false;
      this[prefix + 'ClickTimer'] = null;
    }, 0);
  },

  _leavePreviewRailDrag(event, prefix) {
    const drag = this[prefix + 'Drag'];
    if (drag && !drag.dragging && drag.pointerId === event.pointerId) this[prefix + 'Drag'] = null;
  },

  _suppressPreviewRailClick(event, prefix) {
    if (!this[prefix + 'SuppressClick']) return;
    this[prefix + 'SuppressClick'] = false;
    event.preventDefault(); event.stopImmediatePropagation();
  },

  _cancelPreviewRailDrag(prefix) {
    const drag = this[prefix + 'Drag'];
    this[prefix + 'Drag'] = null;
    if (drag?.rail.hasPointerCapture?.(drag.pointerId)) drag.rail.releasePointerCapture(drag.pointerId);
    drag?.rail.classList.remove('is-dragging');
    if (this[prefix + 'ClickTimer'] != null) clearTimeout(this[prefix + 'ClickTimer']);
    this[prefix + 'ClickTimer'] = null;
    this[prefix + 'SuppressClick'] = false;
  },

  _previewViewTimelineHtml(indices) {
    const model = this._sampleDataModel();
    return indices.map(index => {
      const preview = this.previews[index], sample = this._sampleRecord(preview, index);
      const label = model.byBatch.get(sample.batch_id)?.label || sample.batch_label || preview.name;
      const stage = this._sampleStageParts(label);
      return '<button type="button" class="preview-view-timeline-item" data-preview-index="' + index + '" data-preview-path="' + this.esc(this._previewItemKey(preview)) + '" data-preview-batch-id="' + this.esc(sample.batch_id) + '"'
        + ' aria-pressed="false" tabindex="-1" aria-label="' + this.esc(this._previewCompareLabel(preview)) + '" title="' + this.esc(this._previewCompareLabel(preview)) + '" aria-haspopup="menu" @contextmenu="openPreviewTimelineMenu($event,$event.currentTarget.dataset.previewPath)" @keydown="previewTimelineItemKeydown($event)" @click="selectPreviewTimelineByKey($event.currentTarget.dataset.previewPath)">'
        + '<span class="preview-thumb-frame">' + this._previewThumbImageHtml(preview) + '</span><span class="preview-view-time-label"><strong><span class="preview-reference-mark" aria-hidden="true" hidden></span>' + this.esc(stage.primary) + '</strong>'
        + (stage.secondary ? '<small>' + this.esc(stage.secondary) + '</small>' : '') + '</span></button>';
    }).join('');
  },

  _previewTimelineContextMenuHtml(t) {
    return '<div id="previewTimelineContextMenu" class="te-ctx preview-timeline-context-menu" role="menu" tabindex="-1" hidden :hidden="!previewTimelineMenu"'
      + ' :class="{\'is-positioned\':previewTimelineMenu?.positioned}" :style="\'left:\'+(previewTimelineMenu?.x||0)+\'px;top:\'+(previewTimelineMenu?.y||0)+\'px\'"'
      + ' aria-label="' + this.esc(t('sampleContextMenu')) + '" @contextmenu.prevent.stop @click.stop @keydown="previewTimelineMenuKeydown($event)">'
      + '<button type="button" role="menuitem" data-preview-menu-action="pin" :disabled="!previewTimelineMenu?.actions.pin" @click="previewTimelineMenuAction(\'pin\')"><span>' + this.esc(t('sampleCompareReference')) + '</span></button>'
      + '<button type="button" role="menuitem" data-preview-menu-action="unpin" :hidden="!previewCompareActive" :disabled="!previewTimelineMenu?.actions.unpin" @click="previewTimelineMenuAction(\'unpin\')"><span>' + this.esc(t('sampleUnpinComparison')) + '</span></button>'
      + '<button type="button" role="menuitem" data-preview-menu-action="first" :hidden="!previewCompareActive" :disabled="!previewTimelineMenu?.actions.first" @click="previewTimelineMenuAction(\'first\')"><span x-text="previewMoveFirstLabel()"></span></button>'
      + '<button type="button" role="menuitem" data-preview-menu-action="compare" :hidden="previewTimelineMenu?.source === \'pane\' || !previewTimelineMenu?.actions.compare" @click="previewTimelineMenuAction(\'compare\')"><span x-text="previewCompareActive ? t(\'monitor.sampleContextSelectCompare\') : t(\'monitor.sampleContextCompare\')"></span></button>'
      + '<div class="te-ctx-divider" role="separator"></div>'
      + '<a href="#" target="_blank" rel="noopener noreferrer" role="menuitem" data-preview-menu-action="open" :aria-disabled="!previewTimelineMenu?.actions.open" @click="previewTimelineMenuAction(\'open\',$event)"><span>' + this.esc(t('sampleOpenInNewTab')) + '</span></a>'
      + '<div class="te-ctx-divider" role="separator" :hidden="!previewTimelineMenu?.actions.cancel"></div>'
      + '<button type="button" role="menuitem" data-preview-menu-action="cancel" :hidden="!previewTimelineMenu?.actions.cancel" @click="previewTimelineMenuAction(\'cancel\')"><span>' + this.esc(t('sampleEndCompare')) + '</span></button></div>';
  },

  _previewTimelineMenuTarget(menu = this.previewTimelineMenu) {
    if (!menu) return -1;
    const index = this._previewViewerFileIndex(menu.key), preview = this.previews[index];
    return index >= 0 && this._previewLightboxDisplayIndices().includes(index)
      && this._sampleRecord(preview).batch_id === menu.batchId
      && this._previewViewerMetadataKey(preview) === menu.metadataKey ? index : -1;
  },

  _previewTimelineMenuActions(menu = this.previewTimelineMenu) {
    const actions = {pin: false, unpin: false, compare: false, cancel: this.previewCompareActive, first: false, open: false};
    const index = this._previewTimelineMenuTarget(menu), current = this.previews[this.previewStep];
    if (index < 0 || this._previewViewerFileIndex(this._previewItemKey(current)) !== this.previewStep) return actions;
    const key = this._previewViewerComparisonKey(current), target = this.previews[index];
    actions.open = !!(target.url || target.inspect_url);
    if (!key || this._previewViewerComparisonKey(target) !== key) return actions;
    const pinned = this.previewReferences.some(preview => this._previewItemKey(preview) === this._previewItemKey(target));
    const currentUnavailable = this.previewImageError && !this.previewImageAvailable && !this.previewImageLoading;
    actions.pin = !pinned && !(index === this.previewStep && currentUnavailable);
    actions.unpin = pinned;
    actions.compare = !pinned && (index !== this.previewStep || this.previewComparisonWaiting)
      && (this.previewCompareActive || !currentUnavailable);
    const baseline = this._previewComparisonBaselinePreview();
    actions.first = this._previewItemKey(baseline) !== this._previewItemKey(target)
      && (index !== this.previewStep || this.previewComparisonWaiting || this.canPinCurrentPreview());
    return actions;
  },

  previewMoveFirstLabel() {
    const index = this._previewTimelineMenuTarget(), target = this.previews[index];
    if (target && this._previewItemKey(target) === this._previewItemKey(this._previewComparisonBaselinePreview())) return this.t('monitor.sampleIsBaseline');
    const pinned = target && this._isPreviewReference(target);
    return this.t('monitor.' + (pinned ? 'sampleMoveFirst' : 'sampleAddFirst') + (this.previewComparisonLayout === 'vertical' ? 'Vertical' : 'Horizontal'));
  },

  _refreshPreviewTimelineMenuActions() {
    const state = this.previewTimelineMenu;
    if (!state) return;
    const actions = this._previewTimelineMenuActions(state);
    const menu = typeof document === 'undefined' ? null : document.getElementById('previewTimelineContextMenu');
    const focused = typeof document === 'undefined' ? null : document.activeElement;
    // Close before a focused item disappears or becomes disabled, preserving
    // keyboard focus without adding asynchronous focus repair or observers.
    if (menu?.contains(focused) && (!actions[focused?.dataset?.previewMenuAction] || state.actions.cancel !== actions.cancel)) {
      this.closePreviewTimelineMenu(true);
    } else state.actions = actions;
  },

  openPreviewPaneMenu(event, keyboard = false) {
    if (!this.previewCompareActive) return;
    const pane = event.currentTarget.closest('.preview-lightbox-pane');
    if (!pane) return;
    const current = pane.classList.contains('preview-current-pane');
    if (current && this.previewComparisonWaiting) return;
    const key = current ? this._previewItemKey(this._previewDisplayedCurrentPreview()) : pane.dataset.previewReferenceKey;
    if (!key) return;
    return this.openPreviewTimelineMenu(event, key, keyboard, 'pane');
  },

  previewTimelineItemKeydown(event) {
    if (event.key !== 'ContextMenu' && !(event.shiftKey && event.key === 'F10')) return;
    this.openPreviewTimelineMenu(event, event.currentTarget.dataset.previewPath, true);
  },

  async openPreviewTimelineMenu(event, key, keyboard = false, source = 'timeline') {
    event.preventDefault(); event.stopPropagation();
    if (!this.previewLightboxOpen || this._previewViewTimelineDrag?.dragging) return;
    const index = this._previewViewerFileIndex(key);
    if (index < 0 || !this._previewLightboxDisplayIndices().includes(index)) return;
    this.closePreviewTimelineMenu(false);
    window.AnimaUI?.settleDialog(event.currentTarget);
    const timeline = document.getElementById('previewLightboxTimeline');
    // Abort a locate/reveal smooth scroll before measuring its moving trigger.
    // A queued event from that old motion may still fire without any movement.
    if (timeline) this._scrollSampleRail(timeline, timeline.scrollLeft, false);
    const stoppedLeft = timeline?.scrollLeft, stoppedTop = timeline?.scrollTop;
    const anchor = event.currentTarget?.getBoundingClientRect?.() || {left: 4, bottom: 4};
    const pointer = !keyboard && Number.isFinite(event.clientX) && Number.isFinite(event.clientY)
      && (event.clientX !== 0 || event.clientY !== 0);
    this.previewTimelineMenu = {key, source, batchId: this._sampleRecord(this.previews[index]).batch_id,
      metadataKey: this._previewViewerMetadataKey(this.previews[index]), x: 0, y: 0, positioned: false,
      point: {x: pointer ? event.clientX : anchor.left, y: pointer ? event.clientY : anchor.bottom}};
    const state = this.previewTimelineMenu, request = ++this._previewTimelineMenuToken;
    state.actions = this._previewTimelineMenuActions(state);
    const current = () => this.previewLightboxOpen && this.previewTimelineMenu === state && request === this._previewTimelineMenuToken;
    await (typeof this.$nextTick === 'function' ? this.$nextTick() : Promise.resolve());
    if (!current()) return;
    const menu = document.getElementById('previewTimelineContextMenu'), dialog = document.getElementById('previewLightbox');
    if (!menu || !dialog) { this.closePreviewTimelineMenu(false); return; }
    const originalLink = menu.querySelector('[data-preview-menu-action="open"]');
    const original = this.previews[this._previewTimelineMenuTarget(state)];
    if (originalLink) {
      if (state.actions.open && original) originalLink.href = this._previewFullImageUrl(original);
      else originalLink.removeAttribute('href');
    }
    menu.hidden = false;
    this._positionPreviewTimelineMenu(menu, dialog, state);
    state.positioned = true;
    const outside = event => { if (!menu.contains(event.target)) this.closePreviewTimelineMenu(false); };
    const scrolled = event => {
      if (menu.contains(event.target)) return;
      if (event.target === timeline && Math.abs(timeline.scrollLeft - stoppedLeft) < .5
          && Math.abs((timeline.scrollTop || 0) - (stoppedTop || 0)) < .5) return;
      this.closePreviewTimelineMenu(false);
    };
    const resized = () => this.closePreviewTimelineMenu(false);
    dialog.addEventListener('pointerdown', outside, true);
    dialog.addEventListener('scroll', scrolled, true);
    window.addEventListener('resize', resized);
    this._previewTimelineMenuCleanup = () => {
      dialog.removeEventListener('pointerdown', outside, true);
      dialog.removeEventListener('scroll', scrolled, true);
      window.removeEventListener('resize', resized);
    };
    window.AnimaUI?.registerPopup(menu, () => this.closePreviewTimelineMenu(false));
    await (typeof this.$nextTick === 'function' ? this.$nextTick() : Promise.resolve());
    if (current()) (window.AnimaMenu.buttons(menu, 'button,a')[0] || menu).focus({preventScroll: true});
  },

  _positionPreviewTimelineMenu(menu, dialog, state) {
    const origin = dialog.getBoundingClientRect();
    const surface = dialog.querySelector('.preview-lightbox-window')?.getBoundingClientRect() || origin;
    const sx = dialog.offsetWidth && origin.width ? origin.width / dialog.offsetWidth : 1;
    const sy = dialog.offsetHeight && origin.height ? origin.height / dialog.offsetHeight : 1;
    const left = Math.max(4, origin.left + 4, surface.left + 4), top = Math.max(4, origin.top + 4, surface.top + 4);
    const right = Math.min(window.innerWidth - 4, origin.right - 4, surface.right - 4);
    const bottom = Math.min(window.innerHeight - 4, origin.bottom - 4, surface.bottom - 4);
    menu.style.maxWidth = Math.max(0, (right - left) / sx) + 'px';
    menu.style.maxHeight = Math.max(0, (bottom - top) / sy) + 'px';
    const rect = menu.getBoundingClientRect();
    state.x = (Math.max(left, Math.min(state.point.x, right - rect.width)) - origin.left) / sx;
    state.y = (Math.max(top, Math.min(state.point.y, bottom - rect.height)) - origin.top) / sy;
  },

  closePreviewTimelineMenu(restoreFocus = false) {
    const state = this.previewTimelineMenu;
    this.previewTimelineMenu = null;
    this._previewTimelineMenuToken = (this._previewTimelineMenuToken || 0) + 1;
    this._previewTimelineMenuCleanup?.(); this._previewTimelineMenuCleanup = null;
    const menu = typeof document === 'undefined' ? null : document.getElementById?.('previewTimelineContextMenu');
    if (menu) { menu.hidden = true; window.AnimaUI?.unregisterPopup(menu); }
    if (restoreFocus && state && this.previewLightboxOpen) {
      if (state.source === 'pane' && this.previewCompareActive) {
        const pane = this._previewReferenceMedia?.entries.get(state.key)?.pane
          || document.getElementById('previewCurrentCaption')?.closest('.preview-lightbox-pane');
        const caption = pane?.querySelector('.preview-pane-caption');
        if (caption) {caption.focus({preventScroll: true}); return;}
      }
      const timeline = document.getElementById('previewLightboxTimeline');
      const item = this.previewViewTimelineVisible !== false && !timeline?.hidden && Array.from(timeline?.querySelectorAll('.preview-view-timeline-item') || [])
        .find(item => item.dataset.previewPath === state.key);
      if (item) item.focus({preventScroll: true});
      else this._focusPreviewPageNavigation();
    }
  },

  previewTimelineMenuKeydown(event) {
    if (event.isComposing) return;
    if (event.key === 'Escape') {
      event.preventDefault(); event.stopPropagation(); this.closePreviewTimelineMenu(true); return;
    }
    if (event.key === 'Tab') { this.closePreviewTimelineMenu(true); return; }
    event.stopPropagation();
    window.AnimaMenu.navigate(event, 'button,a', {preventScroll: true});
  },

  previewTimelineMenuAction(action, event) {
    const state = this.previewTimelineMenu, actions = this._previewTimelineMenuActions(state);
    if (!state || !actions[action]) {if (action === 'open') event?.preventDefault(); return false;}
    const index = this._previewTimelineMenuTarget(state), target = this.previews[index], current = this.previews[this.previewStep];
    if (action === 'open') {
      if (!event?.currentTarget) return false;
      event.currentTarget.href = this._previewFullImageUrl(target);
      this.closePreviewTimelineMenu(false);
      return true;
    }
    this.closePreviewTimelineMenu(false);
    let success = true;
    if (action === 'cancel') this.stopPreviewComparison();
    else if (action === 'first') success = this.movePreviewToFirst(target);
    else if (action === 'pin') success = this.pinPreviewReference(target);
    else if (action === 'unpin') success = this.unpinPreviewReference(this._previewItemKey(target));
    else if (action === 'compare') {
      if (!this.previewCompareActive) success = this.pinPreviewReference(current, false);
      if (success) { success = this.selectPreviewComparisonCurrent(index); this._updatePreviewLightbox(); }
    }
    if (success) this._focusPreviewPageNavigation();
    return success;
  },

  _markPreviewViewReference(timeline) {
    const keys = new Set(this.previewCompareActive ? this.previewReferences.map(preview => this._previewItemKey(preview)) : []);
    const mark = (item, pinned) => {
      if (!item) return;
      item.classList.toggle('is-reference', pinned);
      const icon = item.querySelector('.preview-reference-mark');
      if (icon) icon.hidden = !pinned;
      const preview = this.previews[Number(item.dataset.previewIndex)];
      if (preview) {
        const label = this._previewCompareLabel(preview) + (pinned ? ' ' + this.t('monitor.samplePinnedReference') : '');
        item.title = label; item.setAttribute('aria-label', label);
      }
    };
    timeline.querySelectorAll('.preview-view-timeline-item').forEach(item => mark(item, keys.has(item.dataset.previewPath)));
  },

  _previewTimelineImageSwaps: null,

  _cancelPreviewTimelineImageSwap(image, invalidate = true) {
    const swap = this._previewTimelineImageSwaps?.get(image);
    if (swap) {
      this._previewTimelineImageSwaps.delete(image);
      swap.preload.removeAttribute('src'); swap.preload.remove();
    }
    if (invalidate) delete image.dataset.previewTimelineSource;
  },

  _clearPreviewTimelineImageSwaps() {
    for (const image of this._previewTimelineImageSwaps?.keys() || []) this._cancelPreviewTimelineImageSwap(image);
    this._previewTimelineImageSwaps = null;
    const timeline = document.getElementById('previewLightboxTimeline');
    if (timeline) {
      delete timeline.dataset.signature;
      timeline.querySelectorAll('.preview-thumb-frame.is-error img').forEach(image => delete image.dataset.previewTimelineSource);
    }
  },

  _updatePreviewTimelineImage(image, preview) {
    const url = preview.thumb_url || preview.url;
    const key = JSON.stringify([this._previewItemKey(preview), preview.version || '', url, this.weakNetworkMode]);
    if (image.dataset.previewTimelineSource === key) return;
    this._cancelPreviewTimelineImageSwap(image);
    image.dataset.previewTimelineSource = key; image.alt = preview.name;
    const weak = this.weakNetworkMode;
    const failedSource = image.closest('.preview-thumb-frame')?.classList.contains('is-error');
    const setSource = (source, loaded) => {
      if (source && (failedSource || image.getAttribute('src') !== source)) image.src = source;
      if (weak) {
        image.dataset.previewUrl = url;
        if (loaded) image.dataset.previewLoaded = '1';
        else delete image.dataset.previewLoaded;
        delete image.dataset.previewQueued;
      } else {
        delete image.dataset.previewUrl; delete image.dataset.previewLoaded; delete image.dataset.previewQueued;
      }
    };
    if (!failedSource && (image.getAttribute('src') === url || (weak && image.dataset.previewUrl === url && image.dataset.previewLoaded === '1'))) return;
    if (!image.complete || !image.naturalWidth) {
      if (weak) { image.removeAttribute('src'); setSource('', false); }
      else setSource(url, false);
      return;
    }
    // A second lazy image occupies the same thumbnail slot while decoding.
    // Weak mode observes this image through its existing serial media queue.
    const preload = document.createElement('img');
    preload.alt = ''; preload.setAttribute('aria-hidden', 'true');
    preload.loading = 'lazy'; preload.decoding = 'async'; preload.fetchPriority = 'low';
    preload.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;opacity:0;pointer-events:none';
    this._previewTimelineImageSwaps ||= new Map();
    this._previewTimelineImageSwaps.set(image, {preload, key, decoding: false});
    const swap = this._previewTimelineImageSwaps.get(image);
    const current = () => image.isConnected && this._previewTimelineImageSwaps?.get(image) === swap
      && image.dataset.previewTimelineSource === key;
    const failed = () => {
      if (!current()) return;
      image.closest('.preview-thumb-frame')?.classList.add('is-error');
      if (this._previewMediaByUrl?.get(url) === preload.getAttribute('src')) this._previewMediaByUrl.delete(url);
      this._cancelPreviewTimelineImageSwap(image);
    };
    preload.addEventListener('load', () => {
      if (!current() || swap.decoding) return;
      swap.decoding = true;
      Promise.resolve(preload.decode?.()).then(() => {
        if (!current()) return;
        setSource(preload.currentSrc || preload.getAttribute('src'), true);
        image.closest('.preview-thumb-frame')?.classList.remove('is-error');
        this._cancelPreviewTimelineImageSwap(image, false);
      }, failed);
    });
    preload.addEventListener('error', failed);
    image.parentElement.appendChild(preload);
    if (weak) preload.dataset.previewUrl = url;
    else preload.src = url;
  },

  _reconcilePreviewViewTimeline(timeline, indices) {
    const old = Array.from(timeline.querySelectorAll('.preview-view-timeline-item'));
    const batches = new Map(this.previews.map((preview, index) => [this._previewItemKey(preview), this._sampleRecord(preview, index).batch_id]));
    const byFile = new Map(), byBatch = new Map(), counts = new Map(), remaining = new Set(old);
    const group = (map, key, item) => map.set(key, [...(map.get(key) || []), item]);
    for (const item of old) {
      group(byFile, item.dataset.previewPath, item);
      group(byBatch, item.dataset.previewBatchId || batches.get(item.dataset.previewPath), item);
    }
    for (const index of indices) {
      const id = this._sampleRecord(this.previews[index], index).batch_id;
      counts.set(id, (counts.get(id) || 0) + 1);
    }
    let next = timeline.firstElementChild;
    for (const index of indices) {
      const preview = this.previews[index], sample = this._sampleRecord(preview, index), key = this._previewItemKey(preview);
      const exact = byFile.get(key), sameBatch = byBatch.get(sample.batch_id);
      let item = exact?.length === 1 && remaining.has(exact[0]) ? exact[0]
        : counts.get(sample.batch_id) === 1 && sameBatch?.length === 1 && remaining.has(sameBatch[0]) ? sameBatch[0] : null;
      if (!item) {
        const template = document.createElement('template');
        template.innerHTML = this._previewViewTimelineHtml([index]);
        item = template.content.firstElementChild;
      }
      remaining.delete(item);
      if (item === next) next = next.nextElementSibling;
      else timeline.insertBefore(item, next);
      item.dataset.previewIndex = String(index); item.dataset.previewPath = key; item.dataset.previewBatchId = sample.batch_id;
      const label = this._previewCompareLabel(preview);
      item.title = label; item.setAttribute('aria-label', label);
      const stage = this._sampleStageParts(this._sampleDataModel().byBatch.get(sample.batch_id)?.label || sample.batch_label || preview.name);
      const stageKey = JSON.stringify(stage);
      if (item.dataset.previewTimelineStage !== stageKey) {
        item.querySelector('.preview-view-time-label').innerHTML = '<strong><span class="preview-reference-mark" aria-hidden="true" hidden></span>'
          + this.esc(stage.primary) + '</strong>' + (stage.secondary ? '<small>' + this.esc(stage.secondary) + '</small>' : '');
        item.dataset.previewTimelineStage = stageKey;
      }
      this._updatePreviewTimelineImage(item.querySelector('img'), preview);
    }
    for (const item of remaining) {
      this._cancelPreviewTimelineImageSwap(item.querySelector('img'));
      item.remove();
    }
  },

  _updatePreviewViewTimeline(indices) {
    const timeline = document.getElementById('previewLightboxTimeline');
    if (!timeline) return;
    const frame = document.getElementById('previewLightboxTimelineFrame');
    const locate = document.getElementById('previewLightboxBar')?.querySelector('.sample-timeline-locate');
    const wasVisible = !timeline.hidden;
    const hadTimelineFocus = (frame || timeline).contains(document.activeElement) || (!!locate && locate === document.activeElement);
    timeline.hidden = indices.length < 2;
    this.previewViewTimelineAvailable = !timeline.hidden;
    if (frame) frame.hidden = timeline.hidden;
    if (locate) locate.disabled = timeline.hidden || !this.previewViewTimelineVisible || this.previewComparisonWaiting;
    if (timeline.hidden) {
      if (hadTimelineFocus) document.getElementById('previewLightbox')?.querySelector('.preview-close')?.focus({ preventScroll: true });
      if (wasVisible && this.weakNetworkMode) {
        this._cancelPreviewMediaQueue();
        const root = document.getElementById('monitorDashboard');
        if (root) this.schedulePreviewMediaLoads(root);
      }
      return;
    }
    const model = this._sampleDataModel();
    const signature = JSON.stringify([this.weakNetworkMode, indices.map(index => {
      const item = this.previews[index], sample = this._sampleRecord(item, index);
      return [index, this._previewItemKey(item), item.version || '', item.thumb_url || item.url, sample.batch_id,
        model.byBatch.get(sample.batch_id)?.label || sample.batch_label, this._previewCompareLabel(item)];
    })]);
    const previous = timeline.querySelector('[aria-pressed="true"]')?.dataset.previewPath;
    if (timeline.dataset.signature !== signature) {
      const root = document.getElementById('monitorDashboard') || timeline;
      const loaded = this.weakNetworkMode ? this._capturePreviewMedia(root) : null;
      const scrollLeft = timeline.scrollLeft;
      const hadFocus = timeline.contains(document.activeElement);
      const focusedPath = hadFocus ? document.activeElement.dataset.previewPath : '';
      if (this.weakNetworkMode) this._cancelPreviewMediaQueue();
      this._reconcilePreviewViewTimeline(timeline, indices);
      timeline.dataset.signature = signature;
      timeline.scrollLeft = scrollLeft;
      if (loaded) this._restorePreviewMedia(root, loaded);
      if (hadFocus) {
        const focus = Array.from(timeline.querySelectorAll('.preview-view-timeline-item')).find(item => item.dataset.previewPath === focusedPath)
          || timeline.querySelector('[data-preview-index="' + this.previewStep + '"]');
        focus?.focus({ preventScroll: true });
      }
      if (this.weakNetworkMode) this.schedulePreviewMediaLoads(root);
    }
    const selected = this.previewComparisonWaiting ? null : timeline.querySelector('[data-preview-index="' + this.previewStep + '"]');
    const old = timeline.querySelector('[aria-pressed="true"]');
    if (old && old !== selected) { old.setAttribute('aria-pressed', 'false'); old.tabIndex = -1; }
    this._markPreviewViewReference(timeline);
    if (!selected) return;
    selected.setAttribute('aria-pressed', 'true'); selected.tabIndex = 0;
    if (previous !== selected.dataset.previewPath) this._revealPreviewViewTimeline();
  },

  _scrollSampleRail(rail, left, smooth = true) {
    if (!Number.isFinite(left)) return;
    const max = Number.isFinite(rail.scrollWidth) && Number.isFinite(rail.clientWidth) ? Math.max(0, rail.scrollWidth - rail.clientWidth) : Infinity;
    const target = Math.max(0, Math.min(max, left));
    const motion = smooth && Math.abs(target - rail.scrollLeft) > 1 && !window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches;
    if (typeof rail.scrollTo === 'function') rail.scrollTo({ left: target, behavior: motion ? 'smooth' : 'instant' });
    else rail.scrollLeft = target;
  },

  _revealPreviewViewTimeline(smooth = true) {
    if (!this.previewViewTimelineVisible) return;
    this._revealSampleRail(document.getElementById('previewLightboxTimeline'), smooth);
  },

  togglePreviewViewTimeline(event) {
    this.previewViewTimelineVisible = event?.currentTarget?.checked ?? !this.previewViewTimelineVisible;
    this._saveSampleViewPreferences();
    const locate = document.getElementById('previewLightboxBar')?.querySelector('.sample-timeline-locate');
    if (locate) locate.disabled = !this.previewViewTimelineAvailable || !this.previewViewTimelineVisible || this.previewComparisonWaiting;
    const frame = document.getElementById('previewLightboxTimelineFrame');
    if (!this.previewViewTimelineVisible && frame?.contains(document.activeElement)) event?.currentTarget?.focus({preventScroll: true});
  },
};
