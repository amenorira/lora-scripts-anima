/* 训练样本视图与侧栏渲染；由 monitor/artifacts/render.js 装配。 */
window.monitorSamplesRenderMixin = {
  _previewFullImageUrl(preview) {
    // Browser-native originals avoid re-encoding full-resolution samples.
    return (/\.tiff?$/i.test(preview.name) ? preview.inspect_url : preview.url) || preview.inspect_url || preview.url;
  },
  _previewThumbImageHtml(preview) {
    const imageUrl = preview.thumb_url || preview.url;
    const common = ' class="preview-thumb-image" alt="' + this.esc(preview.name) + '" loading="lazy" decoding="async" fetchpriority="low"';
    if (this.weakNetworkMode) {
      return '<img data-preview-url="' + this.esc(imageUrl) + '"' + common + '/>';
    }
    return '<img src="' + this.esc(imageUrl) + '"' + common + '/>';
  },

  previewThumbnailResult(event, failed) {
    if (!event.target?.classList?.contains('preview-thumb-image')) return;
    event.target.closest('.preview-thumb-frame')?.classList.toggle('is-error', failed);
  },

  _formatFileSize(bytes) {
    return window.formatBytes(bytes, { mode: 'fixed1' });
  },

  _artifactLocationHtml(t, d) {
    if (!d || d.artifact_available !== false || !d.artifact_dir) return '';
    let html = '<div class="m-artifact-location is-offline">';
    html += '<span class="m-badge m-badge-danger"><i aria-hidden="true"></i>' + this.esc(t('artifactOffline')) + '</span>';
    html += '<code title="' + this.esc(d.artifact_dir) + '">' + this.esc(d.artifact_dir) + '</code>';
    html += '<small>' + this.esc(t('artifactOfflineHint')) + '</small>';
    html += '</div>';
    return html;
  },

  _monitorRefreshButtonHtml(t, type) {
    const sample = type === 'sample';
    const id = sample ? 'sampleRefresh' : 'outputRefresh';
    const action = sample ? 'refreshPreviews' : 'refreshOutputFiles';
    const loading = sample ? 'previewsLoading' : 'outputFilesLoading';
    const feedback = sample ? 'previewRefreshFeedback' : 'outputRefreshFeedback';
    const disabled = '!currentOutputRunDir';
    return '<button type="button" id="' + id + '" class="btn btn-sm btn-secondary refresh-button"'
      + (!this.currentOutputRunDir ? ' disabled' : '')
      + ' :class="{ \'is-loading\': ' + loading + ' || ' + feedback + ' }" @click="' + action + '()" :disabled="' + disabled + '"'
      + ' :aria-disabled="' + loading + ' || ' + disabled + ' ? \'true\' : \'false\'" :aria-busy="' + loading + ' ? \'true\' : \'false\'">'
      + this._refreshIconHtml()
      + '<span>' + this.esc(t('refresh')) + '</span><span class="m-number-accessible" role="status" aria-live="polite" x-text="' + loading + ' ? t(\'monitor.loading\') : \'\'"></span></button>';
  },

  _monitorSearchHtml(label, value, onInput, debounce = true) {
    const text = this.esc(label);
    const event = debounce ? '@input.debounce.180ms' : '@input';
    return '<label class="ui-search"><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>'
      + '<input type="search" value="' + this.esc(value) + '" aria-label="' + text + '" placeholder="' + text + '" '
      + event + '="' + this.esc(onInput) + '"></label>';
  },

  _monitorSelectHtml(options, value, label, id, action, className = '', valueBinding = '', optionsBinding = '') {
    if (typeof window.previewSelectHtml === 'function') {
      const handler = action.replaceAll('$event.target.value', '$event.detail')
        + '; $nextTick(() => document.getElementById(' + JSON.stringify(id) + ')?.focus({ preventScroll: true }))';
      const select = window.previewSelectHtml(options, value, label, id, valueBinding, optionsBinding);
      const cls = ['m-sample-select', 'm-compact-select', className].filter(Boolean).join(' ');
      return '<div class="' + this.esc(cls) + '" @preview-select="' + this.esc(handler) + '">'
        + select + '</div>';
    }
    // The native control is a usable fallback if the shared component is unavailable.
    const nativeCls = ['m-compact-select', className].filter(Boolean).join(' ');
    return '<select id="' + this.esc(id) + '" class="' + this.esc(nativeCls) + '" aria-label="' + this.esc(label) + '"'
      + (valueBinding ? ' :value="' + this.esc(valueBinding) + '"' : '') + ' @change="' + this.esc(action) + '">'
      + options.map(option => '<option value="' + this.esc(option.value) + '"' + (String(option.value) === String(value) ? ' selected' : '') + '>' + this.esc(option.label) + '</option>').join('') + '</select>';
  },

  // ═══════════════════════════════════════════════════════════
  //  样本标签
  // ═══════════════════════════════════════════════════════════
  _parseSampleStage(label) {
    const stage = String(label || '').match(/^(Epoch|Step)\s+(\d+)(?:\s*·\s*Step\s+(\d+))?(\s+\(\d+\))?$/);
    if (!stage) return null;
    const parts = [{key: stage[1] === 'Epoch' ? 'monitor.sampleEpoch' : 'monitor.sampleStep', value: stage[2], suffix: ''}];
    if (stage[3]) parts.push({key: 'monitor.sampleStep', value: stage[3], suffix: ''});
    parts.at(-1).suffix = stage[4] || '';
    return parts;
  },

  _sampleStageParts(label) {
    const parts = this._parseSampleStage(label);
    if (!parts) return { primary: String(label || ''), secondary: '' };
    const labels = parts.map(part => this.t(part.key).replace('{n}', part.value) + part.suffix);
    return { primary: labels[0], secondary: labels[1] || '' };
  },

  _sampleLossOptions() {
    const options = [{value: 'off', label: this.t('monitor.sampleLossOff')}, {value: 'overall', label: this.t('monitor.sampleLossOverall')}];
    if (this.sampleDetailedLossAvailable) options.push({value: 'detailed', label: this.t('monitor.sampleLossDetailed')});
    return options;
  },

  _sampleLossControlHtml(id) {
    const label = this.t('monitor.sampleShowLoss');
    return '<div class="m-samples-loss-control"><span>' + this.esc(label) + '</span>'
      + this._monitorSelectHtml(this._sampleLossOptions(), this.sampleEffectiveLossMode, label, id,
        'setSampleLossMode($event.target.value)', '', 'sampleEffectiveLossMode', '_sampleLossOptions()') + '</div>';
  },

  _sampleStageHtml(label) {
    const stage = this._sampleStageParts(label);
    if (!stage.secondary) return '<strong>' + this.esc(stage.primary) + '</strong>';
    return '<span class="m-sample-stage"><strong>' + this.esc(stage.primary) + '</strong><small>'
      + this.esc(stage.secondary) + '</small></span>';
  },

  _sampleSortOptions() {
    const options = [
      {value: 'desc', label: this.t('monitor.sampleSortTrainingDesc')},
      {value: 'asc', label: this.t('monitor.sampleSortTrainingAsc')},
      {value: 'loss-overall-asc', label: this.t('monitor.sampleSortLossOverallAsc')},
      {value: 'loss-overall-desc', label: this.t('monitor.sampleSortLossOverallDesc')},
    ];
    if (this.sampleDetailedLossAvailable) {
      options.push(
        {value: 'loss-high-asc', label: this.t('monitor.sampleSortLossHighAsc')},
        {value: 'loss-high-desc', label: this.t('monitor.sampleSortLossHighDesc')},
        {value: 'loss-mid-asc', label: this.t('monitor.sampleSortLossMidAsc')},
        {value: 'loss-mid-desc', label: this.t('monitor.sampleSortLossMidDesc')},
        {value: 'loss-low-asc', label: this.t('monitor.sampleSortLossLowAsc')},
        {value: 'loss-low-desc', label: this.t('monitor.sampleSortLossLowDesc')},
      );
    }
    return options;
  },

  _sampleSortControlHtml(id) {
    const label = this.t('monitor.sampleOrder');
    return '<div class="m-samples-sort"><span>' + this.esc(label) + '</span>'
      + this._monitorSelectHtml(this._sampleSortOptions(), this.sampleEffectiveBatchSort, label, id,
        'setSampleBatchSort($event.target.value)', '', 'sampleEffectiveBatchSort', '_sampleSortOptions()')
      + '</div>';
  },

  _patchSampleBatchOrder(panel, freshlyRendered = false) {
    const order = this._sampleBatchOrder(), previous = panel._sampleBatchOrder;
    if (previous === order) return;
    if (freshlyRendered) {panel._sampleBatchOrder = order; return;}
    const grid = panel.querySelector('.m-sample-batches');
    if (!grid) return;
    if (this._previewPaneDrag) return;
    if (this._sampleGridPointer && !this._sampleGridPointer.cancelled) {this._sampleGridPointer.renderPending = true; return;}
    if (grid._sampleGridMotion) this._cancelSampleGridMotion(grid);
    const reset = this._sampleResetScroll;
    const anchor = !reset && window.AnimaSampleLayout?.captureAnchor(grid, null, this._sampleScrollAnchor);
    const focused = grid.contains(document.activeElement) ? document.activeElement : null;
    const nodes = new Map(Array.from(grid.children).map(node => [node.dataset.batchId, node]));
    let next = grid.firstElementChild;
    for (const batch of order.batches) {
      const node = nodes.get(batch.id);
      if (!node) continue;
      if (node === next) next = next.nextElementSibling;
      else grid.insertBefore(node, next);
    }
    panel._sampleBatchOrder = order;
    if (reset) {
      if (this.sampleLossSortKey) grid.scrollTop = 0;
      else this._scrollOverviewToBatch?.(panel, this._sampleSelectedBatch());
      this._sampleResetScroll = false;
    } else if (anchor) this._sampleScrollAnchor = window.AnimaSampleLayout.restoreAnchor(grid, anchor);
    if (this.sampleExpandedBatchId) this._refreshSampleGroupOutline(panel);
    if (focused && document.activeElement !== focused) focused.focus({preventScroll: true});
    if (this.previewLightboxOpen && previous?.requested === order.requested && previous?.ascending === order.ascending
        && (this.sampleLossSortKey || previous?.sort.startsWith('loss-'))) this._updatePreviewLightbox();
  },

  _sampleStageText(label) {
    const stage = this._sampleStageParts(label);
    return [stage.primary, stage.secondary].filter(Boolean).join(' ');
  },

  _previewStageHeadingHtml(preview) {
    const sample = this._sampleRecord(preview);
    const label = this._sampleDataModel().byBatch.get(sample.batch_id)?.label || sample.batch_label || preview?.name || '';
    const parts = this._parseSampleStage(label);
    if (!parts) return '<strong>' + this.esc(label) + '</strong>';
    return parts.map(part => '<span class="preview-stage-part"><span>'
      + this.esc(this.t(part.key).replace('{n}', '').trim())
      + '</span><strong>' + this.esc(part.value + part.suffix) + '</strong></span>').join('');
  },

  _sampleCardCaptionHtml(batch, detail = '', status = '') {
    const mode = this.sampleEffectiveLossMode;
    const description = [this._sampleStageText(batch.label), detail].filter(Boolean).join('\n');
    if (!mode || mode === 'off') {
      return '<span class="preview-grid-item-label" data-sample-loss-batch="' + this.esc(batch.id) + '" data-sample-loss-detail="' + this.esc(detail)
        + '" data-sample-loss-status="' + this.esc(status) + '" title="' + this.esc(description) + '">' + this._sampleStageHtml(batch.label)
        + (detail ? '<small class="m-sample-caption-detail">' + this.esc(detail) + '</small>' : '') + '</span>';
    }
    const loss = this._sampleBatchEpochLoss(batch), stage = this._sampleStageParts(batch.label);
    const keys = mode === 'detailed' ? ['overall', 'high', 'mid', 'low'] : ['overall'];
    const label = key => this.t('monitor.sampleLoss' + key[0].toUpperCase() + key.slice(1));
    const title = description + '\nloss/epoch: ' + keys.map(key => label(key) + ' ' + this._sampleLossNumber(loss.values[key])).join(', ')
      + (loss.values.overall === null ? '\n' + this.t('monitor.sampleLossUnavailable') : '');
    const headingDetail = mode === 'detailed' && !status ? stage.secondary : detail;
    let html = '<span class="preview-grid-item-label m-sample-loss-caption' + (detail ? ' has-detail' : '')
      + '" data-sample-loss-batch="' + this.esc(batch.id) + '" data-sample-loss-detail="' + this.esc(detail)
      + '" data-sample-loss-status="' + this.esc(status) + '" title="' + this.esc(title) + '">'
      + '<span class="m-sample-loss-heading"><span class="m-sample-loss-stage" x-loop-marquee.bounce><span class="m-sample-loss-stage-text"><strong>' + this.esc(stage.primary) + '</strong>'
      + (headingDetail && !status ? '<small>' + this.esc(headingDetail) + '</small>' : '') + '</span></span><span class="m-sample-loss-total">'
      + this._sampleLossNumber(loss.values.overall) + '</span></span>';
    if (mode === 'detailed' && !status) {
      html += '<span class="m-sample-loss-bands">' + ['high', 'mid', 'low'].map(key => '<span><span>'
        + this.esc(this.t('monitor.sampleLoss' + key[0].toUpperCase() + key.slice(1) + 'Short')) + '</span><span>'
        + this._sampleLossNumber(loss.values[key], true) + '</span></span>').join('') + '</span>';
    } else {
      html += '<small class="m-sample-caption-detail">' + this.esc([stage.secondary, status].filter(Boolean).join(' ') || 'loss/epoch') + '</small>';
    }
    return html + '</span>';
  },

  _patchSampleLossCaptions(panel, freshlyRendered = false) {
    const mode = this.sampleEffectiveLossMode;
    if (!mode) return;
    const version = mode === 'off' ? mode : this._sampleEpochLossIndex?.() || this.lossDataVersion;
    if (panel._sampleLossVersion === version && panel._sampleLossMode === mode
        && panel._sampleLossPreviewsVersion === this.previewsVersion) return;
    panel._sampleLossVersion = version;
    panel._sampleLossMode = mode; panel._sampleLossPreviewsVersion = this.previewsVersion;
    const batches = this._sampleDataModel().byBatch;
    const previous = panel._sampleLossCaptionHtml, next = new Map();
    panel.querySelectorAll('[data-sample-loss-batch]').forEach(caption => {
      const batch = batches.get(caption.dataset.sampleLossBatch);
      if (!batch) return;
      const key = JSON.stringify([batch.id, caption.dataset.sampleLossDetail, caption.dataset.sampleLossStatus]);
      const html = this._sampleCardCaptionHtml(batch, caption.dataset.sampleLossDetail, caption.dataset.sampleLossStatus);
      if (!freshlyRendered && previous?.get(key) !== html) caption.outerHTML = html;
      next.set(key, html);
    });
    panel._sampleLossCaptionHtml = next;
  },

  _sampleLossOverlayHtml(preview, comparison = false) {
    if (!preview || this.sampleEffectiveLossMode === 'off') return '';
    const batch = this._sampleDataModel().byBatch.get(this._sampleRecord(preview).batch_id);
    const loss = this._sampleBatchEpochLoss(batch);
    const baseline = comparison ? this._previewComparisonBaselinePreview() : null;
    const baseBatch = baseline && this._sampleDataModel().byBatch.get(this._sampleRecord(baseline).batch_id);
    const reference = baseline ? this._sampleBatchEpochLoss(baseBatch).values : loss.previous;
    const isBaseline = !!baseline && this._previewItemKey(baseline) === this._previewItemKey(preview);
    const comparisonLabel = baseline ? this.t(this.previewComparisonLayout === 'vertical' ? 'monitor.sampleLossVersusTop' : 'monitor.sampleLossVersusLeft') : this.t('monitor.sampleLossPreviousEpoch');
    const comparisonTitle = baseline ? this.t('monitor.sampleLossBaselineHint').replace('{stage}', this._previewStageLabel(baseline)) : comparisonLabel;
    const missing = loss.values.overall === null ? this.t('monitor.sampleLossUnavailable') : '';
    const number = value => this._sampleLossNumber(value).replace(/^(-?)0\./, '$1.');
    if (this.sampleEffectiveLossMode === 'overall') {
      const change = isBaseline ? this.t('monitor.sampleLossBaseline') : this._sampleLossChange(loss.values.overall, reference.overall);
      const direction = parseFloat(change) < 0 ? 'down' : parseFloat(change) > 0 ? 'up' : 'neutral';
      const epoch = loss.epoch === null ? '' : this.t('monitor.sampleEpoch').replace('{n}', loss.epoch);
      return '<div class="m-sample-loss-overlay-heading"><span title="' + this.esc(missing || 'loss/epoch') + '">loss/epoch</span><span>' + this.esc(epoch) + '</span></div>'
        + '<div class="m-sample-loss-overall"><span class="m-sample-loss-value"' + (missing ? ' title="' + this.esc(missing) + '"' : '') + '>'
        + number(loss.values.overall) + '</span><span class="m-sample-loss-comparison"><span>'
        + (isBaseline ? '' : this.esc(comparisonLabel)) + '</span><span class="m-sample-loss-change" title="' + this.esc(comparisonTitle) + '" data-direction="'
        + direction + '">' + this.esc(change) + '</span></span></div>';
    }
    const keys = ['overall', 'high', 'mid', 'low'];
    return '<div class="m-sample-loss-overlay-heading"><span title="' + this.esc(missing || 'loss/epoch') + '">loss/epoch</span><span>'
      + this.esc(isBaseline ? this.t('monitor.sampleLossBaseline') : comparisonLabel) + '</span></div><div class="m-sample-loss-overlay-values">'
      + keys.map(key => {
        const change = isBaseline ? '—' : this._sampleLossChange(loss.values[key], reference[key]);
        const direction = parseFloat(change) < 0 ? 'down' : parseFloat(change) > 0 ? 'up' : 'neutral';
        return '<div><span class="m-sample-loss-name">' + this.esc(this.t('monitor.sampleLoss' + key[0].toUpperCase() + key.slice(1)))
        + '</span><span class="m-sample-loss-value"' + (missing ? ' title="' + this.esc(missing) + '"' : '') + '>' + number(loss.values[key])
        + '</span><span class="m-sample-loss-change" title="' + this.esc(comparisonTitle) + '" data-direction="' + direction + '">' + this.esc(change) + '</span></div>';
      }).join('') + '</div>';
  },

  _sampleSidebarCaseLabel(preview) {
    const model = this._sampleDataModel(), sample = this._sampleRecord(preview);
    const prompts = new Set(model.records.map(record => record.sample.prompt_id));
    const siblings = model.byBatch.get(sample.batch_id)?.indices || [];
    const cases = new Set(siblings.filter(index => model.records[index].sample.prompt_id === sample.prompt_id)
      .map(index => this._sampleCaseKey(this.previews[index])));
    return prompts.size > 1 || cases.size > 1 ? this._sampleCaseLabel(preview) : '';
  },

  _sampleThumbnailHtml(index, batch, showPrompt = true, status = '') {
    const preview = this.previews[index], key = this._previewItemKey(preview);
    const detail = [showPrompt ? this._sampleCaseLabel(preview) : '', status].filter(Boolean).join(' ');
    return '<button type="button" id="sample-' + this.esc(encodeURIComponent(key)) + '" class="preview-grid-item" data-preview-path="' + this.esc(key) + '" data-preview-index="' + index
      + '" data-dialog-opens="previewLightbox" :data-sample-image-selected="sampleSidebarActive && previewStep === ' + index + '" :aria-current="sampleSidebarActive && previewStep === ' + index + '"'
      + ' aria-label="' + this.esc(this._previewCompareLabel(preview)) + '"><span class="m-sample-card-visual">'
      + '<span class="preview-thumb-frame">' + this._previewThumbImageHtml(preview) + '<span class="preview-thumb-error">' + this.esc(this.t('monitor.previewImageFailed')) + '</span></span>'
      + this._sampleCardCaptionHtml(batch, detail, status) + '</span></button>';
  },

  _sampleBatchCountText(t, batch) {
    let count = t('sampleBatchCount').replace('{n}', batch.indices.length);
    if (batch.status === 'running') count = batch.expected ? t('sampleIncompleteBatch').replace('{done}', batch.indices.length).replace('{total}', batch.expected) : count + ' ' + t('sampleBatchRunning');
    else if (batch.status === 'failed') count += ' ' + t('sampleBatchFailed');
    return count;
  },

  _sampleBatchStatusText(t, batch) {
    if (batch.status === 'running') return t('sampleBatchRunning');
    if (batch.status === 'failed') return t('sampleBatchFailed');
    return '';
  },

  _sampleBatchIsExpandable(batch) {
    return batch.indices.length > 1 || batch.expected > 1;
  },

  _sampleStackHtml(batch) {
    const total = batch.indices.length;
    let html = '<span class="m-sample-stack' + (total > 1 ? ' is-stack' : '') + '">';
    batch.indices.slice(0, 3).forEach((index, position) => {
      const preview = this.previews[index];
      const layer = total > 1 ? position === 0 ? ' is-cover' : ' is-behind-' + position : '';
      html += '<span class="preview-thumb-frame m-sample-card-image' + layer + '" data-preview-path="' + this.esc(this._previewItemKey(preview)) + '">' + this._previewThumbImageHtml(preview) + '</span>';
    });
    if (total > 1 || batch.expected > 1) html += '<span class="m-sample-card-count" aria-hidden="true">×' + total + '</span>';
    return html + '</span>';
  },

  _sampleBatchCardHtml(t, batch, showPrompt) {
    if (!this._sampleBatchIsExpandable(batch)) {
      return this._sampleThumbnailHtml(batch.indices[0], batch, showPrompt, this._sampleBatchStatusText(t, batch));
    }
    const expanded = this.sampleExpandedBatchId === batch.id;
    let html = '<button type="button" id="sampleBatch-' + this.esc(encodeURIComponent(batch.id)) + '" class="preview-grid-item m-sample-batch-cover"'
      + ' aria-expanded="' + expanded + '" aria-controls="sampleBatchImages-' + this.esc(encodeURIComponent(batch.id)) + '"'
      + ' aria-label="' + this.esc(this._sampleStageText(batch.label) + ' ' + this._sampleBatchCountText(t, batch)) + '"><span class="m-sample-card-visual">';
    html += this._sampleStackHtml(batch);
    const status = batch.status === 'running' ? this._sampleBatchCountText(t, batch) : this._sampleBatchStatusText(t, batch);
    html += this._sampleCardCaptionHtml(batch, status, status) + '</span></button>';
    return html;
  },

  _sampleBatchItemsHtml(t, batch, showPrompt = true) {
    const expanded = this.sampleExpandedBatchId === batch.id;
    const indices = expanded ? batch.indices : batch.indices.slice(0, 1);
    return indices.map((index, position) => {
      const key = this._previewItemKey(this.previews[index]);
      return '<div class="m-sample-tile' + (expanded ? ' is-expanded' + (position === 0 ? ' is-first' : '') : '')
        + '" data-sample-tile-key="' + this.esc(JSON.stringify([batch.id, key])) + '" data-batch-id="' + this.esc(batch.id) + '">'
        + (expanded ? this._sampleThumbnailHtml(index, batch) : this._sampleBatchCardHtml(t, batch, showPrompt)) + '</div>';
    }).join('');
  },

  _previewTimelineLocateHtml(t) {
    const label = this.esc(t('sampleLocateCurrent'));
    const icon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3"/></svg>';
    return '<button type="button" class="btn-icon sample-timeline-locate" disabled'
      + ' @click="centerPreviewViewTimeline()" title="' + label + '" aria-label="' + label + '">' + icon + '</button>';
  },

  _previewInfoButtonHtml(t, id) {
    const label = this.esc(t('sampleGenerationInfo'));
    return '<button type="button" id="' + this.esc(id) + '" class="btn-icon preview-icon-button" data-dialog-opens="previewInfoDialog" @click="previewInfoOpen=true" title="' + label + '" aria-label="' + label + '" aria-haspopup="dialog">'
      + '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10v.2"/></svg></button>';
  },

  _sampleSidebarViewState() {
    const key = this._previewItemKey(this.previews[this.previewStep]);
    if (this.sampleSidebarView.key !== key) this.sampleSidebarView = {key, scale: 1, x: 0, y: 0};
    return this.sampleSidebarView;
  },

  _sampleSidebarLoadedPreview(image) {
    if (!image?.complete || !image.naturalWidth) return null;
    const source = image.currentSrc || image.src;
    if (!source) return null;
    const matches = preview => [this._previewFullImageUrl(preview), preview?.thumb_url, preview?.url]
      .filter(Boolean).some(url => new URL(url, document.baseURI).href === source);
    const selected = this.previews[this.previewStep];
    return selected && matches(selected) ? selected : this.previews.find(matches) || null;
  },

  _sampleSidebarHtml(t) {
    const close = this.esc(t('close'));
    const sideNav = dir => '<button type="button" class="m-sample-sidebar-side-nav ' + (dir < 0 ? 'prev' : 'next') + '"'
      + ' :disabled="sampleSidebarNavigationTarget(' + dir + ') < 0" aria-label="' + this.esc(t(dir < 0 ? 'prev' : 'next')) + '"'
      + ' title="' + this.esc(t(dir < 0 ? 'prev' : 'next')) + '"'
      + ' @pointerdown.stop="startPreviewSideNavPress($event, $refs.viewport)"'
      + ' @pointermove.stop="movePreviewSideNavPress($event, start => startPan(start), move => movePan(move))"'
      + ' @pointercancel.stop="cancelPreviewSideNavPress($event)" @click.stop="activatePreviewSideNav($event, ' + dir + ', true)">'
      + '<span><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'
      + (dir < 0 ? 'm15 18-6-6 6-6' : 'm9 18 6-6-6-6') + '"/></svg></span></button>';
    return '<aside id="sampleSidebar" class="m-sample-sidebar" x-show="sampleSidebarVisible"' + (this.sampleSidebarVisible ? '' : ' style="display:none"') + ' aria-label="' + this.esc(t('sampleSelectedImage')) + '" data-sample-expansion-keep>'
      + '<template x-if="sampleSidebarMediaActive"><div class="m-sample-sidebar-content" x-data="AnimaImageViewport.create(_sampleSidebarViewState())" @image-view-interact="_sampleSidebarInspecting=true" x-init="$watch(\'_previewItemKey(previews[previewStep])\', key => {sampleSidebarView.key=key;reset(false)})">'
      + '<div class="m-sample-sidebar-heading"><div class="m-sample-sidebar-label"><span class="m-sample-sidebar-stage" :title="_previewCompareLabel(previews[previewStep])"><span class="preview-stage-heading" x-html="_previewStageHeadingHtml(previews[previewStep])"></span><small x-show="_sampleSidebarCaseLabel(previews[previewStep])" x-text="_sampleSidebarCaseLabel(previews[previewStep])"></small></span>'
      + this._previewInfoButtonHtml(t, 'sampleSidebarInfoButton') + '</div>'
      + '<div class="m-sample-sidebar-actions"><button type="button" class="btn-icon preview-icon-button" data-dialog-opens="previewLightbox" @click="openPreviewLightbox(previewStep)" title="' + this.esc(t('sampleOpenViewer')) + '" aria-label="' + this.esc(t('sampleOpenViewer')) + '"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M14 4h6v6M20 4l-7 7M10 20H4v-6M4 20l7-7"/></svg></button>'
      + '<button type="button" class="btn-icon preview-icon-button" @click="reset()" x-show="scale !== 1 || x !== 0 || y !== 0" title="' + this.esc(t('sampleResetView')) + '" aria-label="' + this.esc(t('sampleResetView')) + '"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M4 10a8 8 0 1 1 1 8M4 4v6h6"/></svg></button>'
      + '<button type="button" class="btn-icon preview-icon-button" @click="closeSampleSidebarPreview()" title="' + close + '" aria-label="' + close + '"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg></button></div></div>'
      + '<div id="sampleSidebarImage" class="m-sample-sidebar-image" x-ref="viewport" :class="{\'is-zoomed\':scale > 1, \'is-panning\':panning}" @wheel="zoom($event)"'
      + ' @pointerdown="startPan($event)" @pointermove="movePan($event)" @pointerup="stopPan($event)" @pointercancel="stopPan($event)" @lostpointercapture="stopPan($event)" @resize.window="constrain()" x-data="{failed:false,displayedPreview:null}">'
      + '<img x-image="{src: _previewFullImageUrl(previews[previewStep]), placeholder: previews[previewStep].thumb_url || previews[previewStep].url}" x-effect="previewStep;previewsVersion;const shown=_sampleSidebarLoadedPreview($el);if(shown)displayedPreview=shown" :alt="previews[previewStep].name" :style="\'transform:\'+transform()" :class="{\'is-error\':failed}" @load="displayedPreview=_sampleSidebarLoadedPreview($el);failed=false;constrain()" @error="failed=true" @dragstart.prevent>'
      + sideNav(-1) + sideNav(1)
      + '<div class="m-sample-loss-overlay" :data-loss-mode="sampleEffectiveLossMode" x-show="!failed && displayedPreview && sampleEffectiveLossMode !== \'off\'" x-cloak x-html="_sampleLossOverlayHtml(displayedPreview)" @pointerdown.stop @click.stop @dblclick.stop @wheel.stop></div>'
      + '<span class="m-sample-sidebar-error" x-show="failed" x-cloak>' + this.esc(t('previewImageFailed')) + '</span></div>'
      + '</div></template><div class="m-sample-sidebar-empty" x-show="!sampleSidebarActive"' + (this.sampleSidebarActive ? ' style="display:none"' : '') + '>'
      + '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8" cy="8" r="1.5"/><path d="m3 17 5-5 4 4 4-6 5 7"/></svg>'
      + '<span>' + this.esc(t('sampleSelectPreview')) + '</span></div></aside>';
  },

  _renderSamplesTab(t) {
    const isHistory = !!this.selectedRunDir;
    const d = isHistory ? (this.runDetailData||{}) : (this.monitorData||{});
    const showPreviews = this.previews.length > 0;
    const batch = this._sampleSelectedBatch();
    if (batch && !this.sampleBatchId && !this.previewLightboxOpen) {
      this.sampleBatchId = batch.id;
      this.previewStep = this._sampleBatchNavigationIndex(batch, this.previews[this.previewStep]);
    }
    let html = '<div class="m-section m-samples-section" :class="{\'is-preview-open\':previewLightboxOpen}"><div class="m-view-header m-samples-toolbar"><div class="m-view-heading"><span class="m-view-title">' + this.esc(t('previewSamples')) + '</span></div>';
    html += this._monitorRefreshButtonHtml(t, 'sample');
    if (!isHistory) {
      html += '<button type="button" class="btn btn-sm btn-secondary m-sample-manual-btn"'
        + ' x-show="liveTaskId && controlTask === liveTaskId && controlState?.allowed?.includes(\'sample\')" x-cloak'
        + ' :disabled="controlSubmitting || controlState?.command?.status === \'pending\'"'
        + ' @click="openTrainingControl(\'sample\')">'
        + '<svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="1.5"/><path d="m4 17 5-5 3 3 3-4 6 7"/></svg>'
        + '<span x-text="controlState?.command?.status === \'pending\' && controlState?.command?.action === \'sample\' ? t(controlState.command.phase === \'encoding\' ? \'control.encodingShort\' : \'control.samplingShort\') : t(\'control.previewTitle\')"></span></button>';
    }
    html += '<div class="m-view-actions">';
    if (showPreviews) {
      html += this._sampleLossControlHtml('sampleLossMode');
      if (this.previewHasNew) html += '<button type="button" id="sampleLatestBatch" class="btn btn-sm btn-secondary" @click="jumpToLatestOverviewBatch()">' + this.esc(t('previewNewSamples')) + '</button>';
      if (this._sampleDataModel().batches.length > 1) {
        html += this._sampleSortControlHtml('sampleBatchSort');
      }
      html += '<div class="m-sample-view-toggle"><span id="sampleSidebarToggleLabel">' + this.esc(t('sampleShowSidebar')) + '</span><label class="toggle"><input type="checkbox" role="switch" id="sampleSidebarToggle"' + (this.sampleSidebarVisible ? ' checked' : '') + ' :checked="sampleSidebarVisible" aria-labelledby="sampleSidebarToggleLabel" aria-controls="sampleSidebar" @change="toggleSampleSidebar($event)"><span class="toggle-track"><span class="toggle-thumb"></span></span></label></div>';
    }
    html += '</div></div>';
    html += this._artifactLocationHtml(t, d);
    if (showPreviews) {
      const model = this._sampleDataModel(), batches = model.batches;
      const singleImageMode = batches.every(group => !this._sampleBatchIsExpandable(group));
      const showPrompt = !singleImageMode || new Set(model.records.map(record => record.sample.prompt_id)).size > 1;
      html += '<div class="m-samples-workspace' + (this.sampleSidebarVisible ? ' has-sidebar' : '') + '" :class="{\'has-sidebar\':sampleSidebarVisible}"'
        + ' x-data="AnimaSampleLayout.create({getAnchor: () => _sampleScrollAnchor, setAnchor: anchor => _sampleScrollAnchor=anchor, cleanup: () => _cancelSampleGridMotion($el.querySelector(\'.preview-grid\'))})"><div class="preview-grid m-sample-batches" @load.capture="previewThumbnailResult($event,false)" @error.capture="previewThumbnailResult($event,true)" @scroll.passive="sampleOverviewScroll($event)" @click="sampleGridClick($event)" @dblclick="sampleGridDoubleClick($event)"'
        + ' @pointerdown="sampleGridPointerDown($event)">';
      const displayBatches = this._sampleOverviewBatches();
      displayBatches.forEach(group => {
        html += '<section class="m-sample-batch" id="sampleBatchImages-' + this.esc(encodeURIComponent(group.id)) + '" data-batch-index="' + group.position + '" data-batch-id="' + this.esc(group.id) + '"'
          + ' data-sample-selected="' + (this.sampleSidebarActive && group.id === batch?.id) + '" :data-sample-selected="' + this.esc('sampleSidebarActive && sampleBatchId === ' + JSON.stringify(group.id)) + '" data-expanded="' + (group.id === this.sampleExpandedBatchId) + '" aria-label="' + this.esc(this._sampleStageText(group.label)) + '">';
        html += this._sampleBatchItemsHtml(t, group, showPrompt) + '</section>';
      });
      html += '</div>';
      html += this._sampleSidebarHtml(t) + '</div>';
    } else {
      // 区分空态场景：实时无训练 / 实时训练中未生成样本 / 历史记录无样本
      let hintKey, hintFallback;
      if (d.artifact_dir && d.artifact_available === false) {
        hintKey = 'monitor.noPreviewArtifactUnavailableHint';
        hintFallback = 'The output folder is unavailable. Restore the path and refresh to view preview images.';
      } else if (d.preview_enabled === false) {
        hintKey = 'monitor.noPreviewDisabledHint';
        hintFallback = 'Preview generation was not enabled for this run.';
      } else if (isHistory) {
        hintKey = 'monitor.noPreviewHistoryHint';
        hintFallback = 'No preview samples in this run';
      } else if (d.state === 'RUNNING') {
        hintKey = 'monitor.noPreviewRunningHint';
        hintFallback = 'Preview images will appear after the first sample step';
      } else {
        hintKey = 'monitor.noPreviewHint';
        hintFallback = 'Preview images appear during training';
      }
      html += '<div class="dashboard-empty"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg><p>' + this.esc(t(hintKey, hintFallback)) + '</p></div>';
    }
    html += '</div>';
    return html;
  },

  toggleSampleSidebar(event) {
    const visible = typeof event?.currentTarget?.checked === 'boolean' ? event.currentTarget.checked : !this.sampleSidebarVisible;
    if (visible === this.sampleSidebarVisible) return;
    const action = ++this._sampleLayoutAction, panel = this._sampleOverviewPanel(), grid = panel?.querySelector('.preview-grid');
    const selected = this.sampleSidebarOpen && (document.getElementById('sample-' + encodeURIComponent(this._previewItemKey(this.previews[this.previewStep])))
      || document.getElementById('sampleBatch-' + encodeURIComponent(this.sampleBatchId)));
    const anchor = window.AnimaSampleLayout.captureAnchor(grid, selected, this._sampleScrollAnchor);
    const before = grid ? this._captureSampleLayout(grid) : null;
    this._cancelSampleGridMotion(grid);
    this.sampleSidebarVisible = visible;
    this._saveSampleViewPreferences();
    const sidebar = document.getElementById('sampleSidebar');
    if (!this.sampleSidebarVisible && sidebar?.contains(document.activeElement)) {
      document.getElementById('sampleSidebarToggle')?.focus({preventScroll: true});
    }
    if (!grid) return;
    const finish = () => {
      if (this._sampleLayoutAction !== action || this._sampleOverviewPanel()?.querySelector('.preview-grid') !== grid || grid.isConnected === false) return;
      this._sampleScrollAnchor = window.AnimaSampleLayout.restoreAnchor(grid, anchor);
      this._refreshSampleGroupOutline(panel);
      this._animateSampleLayout(grid, before);
    };
    if (typeof this.$nextTick === 'function') this.$nextTick(finish);
    else finish();
  },

  closeSampleSidebarPreview() {
    this._sampleLayoutAction++;
    const sidebar = document.getElementById('sampleSidebar');
    const restoreFocus = sidebar?.contains(document.activeElement);
    this.sampleSidebarOpen = false;
    this._sampleSidebarInspecting = false;
    this.sampleSidebarView = {key: '', scale: 1, x: 0, y: 0};
    if (!this.previewLightboxOpen) this.previewInfoOpen = false;
    if (restoreFocus) {
      const image = document.getElementById('sample-' + encodeURIComponent(this._previewItemKey(this.previews[this.previewStep])));
      const cover = document.getElementById('sampleBatch-' + encodeURIComponent(this.sampleBatchId));
      (image || cover || document.getElementById('sampleSidebarToggle'))?.focus({preventScroll: true});
    }
  },
  _sampleOverviewJumpId: '',

  selectSampleImage(index) {
    if (!this.previews[index]) return;
    this._sampleLayoutAction++;
    this._sampleScrollAnchor = null;
    if (!this.sampleSidebarVisible) { this.openPreviewLightbox(index); return; }
    const model = this._sampleDataModel(), batch = model.records[index]?.batch, panel = this._sampleOverviewPanel();
    this._activateOverviewBatch(batch);
    this.previewStep = index;
    this.sampleSidebarOpen = true;
    this._sampleSidebarInspecting = true;
    this._sampleOverviewAtEnd = false;
    if (batch?.id === model.batches.at(-1)?.id) this._acknowledgeNewPreviews(panel);
  },

  sampleSidebarNavigationTarget(direction) {
    const model = this._sampleDataModel(), record = model.records[this.previewStep], current = record?.sample;
    if (!current?.prompt_id || current.metadata_source === 'unknown') return -1;
    const key = this._sampleCaseKey(record.preview);
    const order = this._sampleBatchOrder(), step = direction < 0 ? -1 : 1;
    for (let position = order.positions.get(record.batch.id) + step; position >= 0 && position < order.batches.length; position += step) {
      const candidates = order.batches[position].indices.filter(index => model.records[index].sample.prompt_id === current.prompt_id);
      const exact = candidates.filter(index => this._sampleCaseKey(this.previews[index]) === key);
      if (exact.length === 1) return exact[0];
      const sameSeed = candidates.filter(index => {
        const seed = model.records[index].sample.seed;
        return seed == null ? current.seed == null : current.seed != null && String(seed) === String(current.seed);
      });
      if (sameSeed.length === 1) return sameSeed[0];
      if (candidates.length === 1) return candidates[0];
    }
    return -1;
  },

  sampleSidebarNav(direction) {
    const index = this.sampleSidebarNavigationTarget(direction);
    if (index >= 0) this.selectSampleImage(index);
  },

  _acknowledgeNewPreviews(panel = this._sampleOverviewPanel()) {
    this.previewHasNew = false;
    panel?.querySelector('#sampleLatestBatch')?.remove();
  },

  _sampleGridActionForTarget(target, grid) {
    if (target?.closest?.('.m-sample-motion-ghost')) return null;
    const cover = target?.closest?.('.m-sample-batch-cover');
    if (cover && grid.contains(cover)) {
      const id = cover.closest('.m-sample-batch')?.dataset.batchId;
      return id ? {kind: 'batch', id} : null;
    }
    const image = target?.closest?.('.preview-grid-item[data-preview-index]');
    return image && grid.contains(image)
      ? {kind: 'image', key: image.dataset.previewPath, index: Number(image.dataset.previewIndex), batchId: image.closest?.('.m-sample-batch')?.dataset.batchId} : null;
  },

  _sampleGridVisualAction(event, grid) {
    const motion = grid._sampleGridMotion;
    if (!motion?.animations.size) return null;
    const bounds = grid.getBoundingClientRect(), left = bounds.left + (grid.clientLeft || 0), top = bounds.top + (grid.clientTop || 0);
    const x = event.clientX, y = event.clientY;
    if (x < left || x >= left + grid.clientWidth || y < top || y >= top + grid.clientHeight) return {action: null};
    // The buttons stay at their final grid slots. During motion, interpret a
    // press against the painted visuals, including visuals over a grid gap.
    // Later siblings paint above earlier ones; transparent reveals and ghosts
    // never claim a press. No geometry is read outside an active animation.
    for (let index = motion.items.length - 1; index >= 0; index--) {
      const item = motion.items[index], rect = item.visual.getBoundingClientRect();
      if (x < rect.left || x >= rect.right || y < rect.top || y >= rect.bottom) continue;
      if (Number(window.getComputedStyle(item.visual).opacity) <= 0.01) continue;
      return {action: this._sampleGridActionForTarget(item.button, grid)};
    }
    return {action: null};
  },

  _runSampleGridAction(action, event) {
    if (action?.kind === 'batch') {
      if (this._sampleDataModel().byBatch.has(action.id)) {
        this.toggleSampleBatch(action.id, event);
        return action;
      }
    } else if (action?.kind === 'image') {
      let index = action.index;
      if (!Number.isInteger(index) || this._previewItemKey(this.previews[index]) !== action.key) {
        index = this.previews.findIndex(preview => this._previewItemKey(preview) === action.key);
      }
      if (index >= 0) {
        window.AnimaUI?.setDialogOrigin?.(document.getElementById('previewLightbox'), document.getElementById('sample-' + encodeURIComponent(action.key)));
        this.selectSampleImage(index);
        return {...action, index};
      }
    }
    return null;
  },

  sampleGridPointerDown(event) {
    this._sampleGridPointer = null;
    if (event.button !== 0 || event.isPrimary === false) return;
    const visual = this._sampleGridVisualAction(event, event.currentTarget);
    const action = visual ? visual.action : this._sampleGridActionForTarget(event.target, event.currentTarget);
    if (action || visual) this._sampleGridPointer = {pointerId: event.pointerId, grid: event.currentTarget, action, visual: !!visual, x: event.clientX, y: event.clientY,
      moved: false, ended: false, cancelled: false};
  },

  _sampleGridPressMatches(event, grid, pointer = this._sampleGridPointer) {
    return event.detail !== 0 && pointer?.ended && pointer.grid === grid
      && (event.pointerId == null || event.pointerId === pointer.pointerId);
  },

  _sampleGridPressStationary(event, pointer) {
    return !pointer.cancelled && !pointer.moved && Math.hypot(event.clientX - pointer.x, event.clientY - pointer.y) <= 6;
  },

  sampleGridPointerMove(event) {
    const pointer = this._sampleGridPointer;
    if (pointer && pointer.pointerId === event.pointerId && Math.hypot(event.clientX - pointer.x, event.clientY - pointer.y) > 6) pointer.moved = true;
  },

  sampleGridPointerUp(event) {
    const pointer = this._sampleGridPointer;
    if (!pointer || pointer.pointerId !== event.pointerId) return;
    this.sampleGridPointerMove(event);
    if (pointer.ended) return;
    pointer.ended = true;
    // Keep every pressed card through click, including microtask checkpoints
    // between pointerup and click. A cancelled native click must not strand it.
    setTimeout(() => {
      if (this._sampleGridPointer === pointer) this._sampleGridPointer = null;
      if (pointer.renderPending && this.currentRoute === 'monitor-dashboard' && this.monitorTab === 'samples') this.renderDashboard();
    }, 0);
  },

  sampleGridPointerCancel(event) {
    const pointer = this._sampleGridPointer;
    if (!pointer || pointer.pointerId !== event.pointerId) return;
    pointer.cancelled = true;
    this.sampleGridPointerUp(event);
  },

  sampleGridClick(event, grid = event.currentTarget) {
    const target = event.target, pointer = this._sampleGridPointer, previous = this._sampleGridLastAction;
    this._sampleGridPointer = null;
    this._sampleGridLastAction = null;
    if (event.defaultPrevented || (event.button != null && event.button !== 0) || target.closest?.('.m-sample-motion-ghost')) return;
    const pointerClick = this._sampleGridPressMatches(event, grid, pointer);
    if (pointerClick && !this._sampleGridPressStationary(event, pointer)) return;
    // FLIP and focus scrolling can retarget click to a tile, the grid or a
    // different card. Both images and batch covers keep the pressed identity;
    // keyboard activation resolves the current target through the same action.
    const action = this._runSampleGridAction(pointerClick ? pointer.action : this._sampleGridActionForTarget(target, grid), event);
    if (action) this._sampleGridLastAction = {...action, clickDetail: event.detail,
      doubleClick: event.detail === 2 && previous?.clickDetail === 1 && action.kind === 'image' && previous.kind === 'image' && previous.key === action.key};
  },

  sampleGridDoubleClick(event) {
    if (event.defaultPrevented || (event.button != null && event.button !== 0)) return;
    const action = this._sampleGridLastAction;
    if (action?.kind !== 'image' || !action.doubleClick) return;
    const index = this.previews.findIndex(preview => this._previewItemKey(preview) === action.key);
    if (index >= 0) this.openPreviewLightbox(index);
  },

  _sampleOutlineRows(items, id, padding = 4) {
    const allRows = [];
    [...items].sort((a, b) => a.top - b.top || a.left - b.left).forEach(item => {
      let row = allRows.at(-1);
      if (!row || Math.abs(row.top - item.top) > 1) {row = {top: item.top, items: []}; allRows.push(row);}
      row.items.push(item);
    });
    const rows = allRows.map(row => {
      const selected = row.items.filter(item => item.batchId === id);
      if (!selected.length) return null;
      return {left: Math.min(...selected.map(item => item.left)) - padding,
        right: Math.max(...selected.map(item => item.right)) + padding,
        top: row.top - padding, bottom: Math.max(...selected.map(item => item.bottom)) + padding,
        rowBottom: Math.max(...row.items.map(item => item.bottom))};
    }).filter(Boolean);
    // Give cross-row bridges more room within the existing grid gap while
    // keeping their stroke clear of neighboring cards, including tall captions.
    const bridgeInset = Math.min(padding, 2);
    rows.forEach((row, index) => {
      const next = rows[index + 1];
      if (!next) return;
      row.bottom = row.rowBottom + bridgeInset;
      next.top += padding - bridgeInset;
    });
    return rows;
  },

  _sampleOutlinePath(rows) {
    if (!rows.length) return '';
    const points = [[rows[0].left, rows[0].top], [rows[0].right, rows[0].top]];
    for (let index = 1; index < rows.length; index++) {
      const previous = rows[index - 1], next = rows[index];
      if (next.right > previous.right) points.push([previous.right, previous.bottom], [next.right, previous.bottom], [next.right, next.top]);
      else points.push([previous.right, next.top], [next.right, next.top]);
    }
    const last = rows.at(-1);
    points.push([last.right, last.bottom], [last.left, last.bottom]);
    for (let index = rows.length - 1; index > 0; index--) {
      const current = rows[index], previous = rows[index - 1];
      if (previous.left < current.left) points.push([current.left, current.top], [previous.left, current.top], [previous.left, previous.bottom]);
      else points.push([current.left, previous.bottom], [previous.left, previous.bottom]);
    }
    const bridges = rows.slice(0, -1).map((row, index) => ({top: row.bottom, bottom: rows[index + 1].top}));
    return this._sampleRoundedOutlinePath(points, bridges);
  },

  _sampleRoundedOutlinePath(points, bridges = []) {
    let corners = points.filter((point, index) => !index || point[0] !== points[index - 1][0] || point[1] !== points[index - 1][1]);
    if (corners.length > 1 && corners[0][0] === corners.at(-1)[0] && corners[0][1] === corners.at(-1)[1]) corners.pop();
    // Remove straight-through vertices before trimming neighboring segments.
    let simplified;
    do {
      simplified = corners.filter((point, index) => {
        const previous = corners[(index + corners.length - 1) % corners.length], next = corners[(index + 1) % corners.length];
        return !((previous[0] === point[0] && point[0] === next[0]) || (previous[1] === point[1] && point[1] === next[1]));
      });
      if (simplified.length === corners.length) break;
      corners = simplified;
    } while (corners.length > 2);
    if (corners.length < 3) return '';
    const number = value => String(Math.round(value * 10) / 10);
    const position = point => point.map(number).join(' ');
    const turns = corners.map((point, index) => {
      const previous = corners[(index + corners.length - 1) % corners.length], next = corners[(index + 1) % corners.length];
      const incoming = [point[0] - previous[0], point[1] - previous[1]], outgoing = [next[0] - point[0], next[1] - point[1]];
      const before = Math.hypot(...incoming), after = Math.hypot(...outgoing);
      const bridgeLimit = bridges.reduce((limit, bridge) => Math.abs(point[1] - bridge.top) < 0.1 || Math.abs(point[1] - bridge.bottom) < 0.1
        ? Math.min(limit, Math.max(0, (bridge.bottom - bridge.top) / 2)) : limit, 6);
      const radius = Math.min(6, before / 2, after / 2, bridgeLimit);
      const enter = [point[0] - incoming[0] / before * radius, point[1] - incoming[1] / before * radius];
      const leave = [point[0] + outgoing[0] / after * radius, point[1] + outgoing[1] / after * radius];
      const sweep = incoming[0] * outgoing[1] - incoming[1] * outgoing[0] > 0 ? 1 : 0;
      return {enter, leave, radius, sweep};
    });
    return 'M' + position(turns[0].enter) + turns.map((turn, index) => (index ? 'L' + position(turn.enter) : '')
      + (turn.radius > 0 ? 'A' + number(turn.radius) + ' ' + number(turn.radius) + ' 0 0 ' + turn.sweep + ' ' + position(turn.leave) : '')).join('') + 'Z';
  },

  _sampleOutlineContainsPoint(rows, x, y) {
    if (rows.some(row => x >= row.left && x <= row.right && y >= row.top && y <= row.bottom)) return true;
    return rows.some((row, index) => {
      const next = rows[index + 1];
      return next && y > row.bottom && y < next.top && x >= Math.min(row.left, next.left) && x <= Math.max(row.right, next.right);
    });
  },

  _refreshSampleGroupOutline(panel, animate = false) {
    const grid = panel?.querySelector('.m-sample-batches');
    if (!grid) return;
    let outline = grid.querySelector('.m-sample-group-outline');
    if (!this.sampleExpandedBatchId) {outline?.remove(); return;}
    let bounds;
    const items = Array.from(grid.querySelectorAll('.m-sample-tile')).map(node => {
      // offset* reads the final layout while FLIP is translating the cards.
      if (Number.isFinite(node.offsetLeft)) return {batchId: node.dataset.batchId, left: node.offsetLeft, top: node.offsetTop,
        right: node.offsetLeft + node.offsetWidth, bottom: node.offsetTop + node.offsetHeight};
      bounds ||= grid.getBoundingClientRect();
      const rect = node.getBoundingClientRect();
      return {batchId: node.dataset.batchId, left: rect.left - bounds.left + grid.scrollLeft, top: rect.top - bounds.top + grid.scrollTop,
        right: rect.right - bounds.left + grid.scrollLeft, bottom: rect.bottom - bounds.top + grid.scrollTop};
    });
    const rows = this._sampleOutlineRows(items, this.sampleExpandedBatchId);
    if (!rows.length) {outline?.remove(); return;}
    if (!outline) {
      outline = document.createElement('div');
      outline.setAttribute('class', 'm-sample-group-outline'); outline.setAttribute('aria-hidden', 'true');
      outline.setAttribute('x-ignore', '');
      outline.inert = true;
      const fill = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
      fill.append(document.createElementNS('http://www.w3.org/2000/svg', 'path'));
      outline.append(fill);
      grid.append(outline);
    }
    outline._sampleRows = rows;
    // Bound the paint layer to this group and reuse the stroke as its geometry changes.
    const left = Math.floor(Math.min(...rows.map(row => row.left))) - 1;
    const top = Math.floor(Math.min(...rows.map(row => row.top))) - 1;
    const width = Math.ceil(Math.max(...rows.map(row => row.right))) + 1 - left;
    const height = Math.ceil(Math.max(...rows.map(row => row.bottom))) + 1 - top;
    const viewBox = [left, top, width, height].join(' '), path = this._sampleOutlinePath(rows);
    const geometry = viewBox + '|' + path;
    if (outline._sampleGeometry !== geometry) {
      outline._sampleGeometry = geometry;
      Object.assign(outline.style, {left: left + 'px', top: top + 'px', width: width + 'px', height: height + 'px'});
      const fill = outline.firstElementChild;
      fill.setAttribute('viewBox', viewBox); fill.firstElementChild.setAttribute('d', path);
    }
    if (animate && !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      outline.getAnimations?.().forEach(animation => animation.cancel());
      outline.animate?.([{opacity: 0}, {opacity: 1}], {duration: 200, easing: 'ease-out'});
    }
  },

  _disconnectSampleExpansionUI(keepPointer = false) {
    const ui = this._sampleExpansionUI;
    if (ui) {
      ui.observer?.disconnect();
      if (ui.frame != null) cancelAnimationFrame(ui.frame);
      Object.entries(ui.handlers).forEach(([type, handler]) => document.removeEventListener(type, handler, type !== 'keydown'));
      window.removeEventListener?.('blur', ui.blur);
    }
    this._sampleExpansionUI = null;
    if (!keepPointer) {
      this._sampleGridPointer = null;
      this._sampleGridLastAction = null;
      this._sampleExpansionPointer = null;
      if (this._sampleExpansionDismissTimer != null) clearTimeout(this._sampleExpansionDismissTimer);
      this._sampleExpansionDismissTimer = null;
    }
  },

  _sampleExpansionDismissAllowed(target, openingOutsideImage = false) {
    return !!this.sampleExpandedBatchId && (!this.currentRoute || this.currentRoute === 'monitor-dashboard')
      && (!this.monitorTab || this.monitorTab === 'samples') && (openingOutsideImage || (!this.previewLightboxOpen && !this._previewClosePending))
      && !target?.closest?.('dialog');
  },

  _sampleWorkspaceBlankTarget(event, panel) {
    const target = event.target, grid = panel?.querySelector('.m-sample-batches');
    if (!grid || this.previewLightboxOpen || this.previewInfoOpen || this._previewClosePending) return false;
    if (target === grid) {
      const bounds = grid.getBoundingClientRect();
      if (event.clientX >= bounds.left + grid.clientWidth || event.clientY >= bounds.top + grid.clientHeight) return false;
      return true;
    }
    return !!target?.matches?.('.m-samples-workspace, .m-sample-sidebar, .m-sample-sidebar-content, .m-sample-sidebar-heading, .m-sample-sidebar-empty')
      && panel.contains(target);
  },

  _connectSampleExpansionUI(panel) {
    const grid = panel?.querySelector('.m-sample-batches');
    if (this._sampleExpansionUI?.grid === grid && this._sampleExpansionUI?.batchId === this.sampleExpandedBatchId) return;
    this._disconnectSampleExpansionUI(true);
    if (!grid || !document.addEventListener) return;
    this._sampleExpansionUI = {grid, panel, batchId: this.sampleExpandedBatchId, handlers: {}, frame: null};
    const ui = this._sampleExpansionUI;
    ui.blur = () => {
      const pointer = this._sampleGridPointer;
      if (pointer && !pointer.ended) this.sampleGridPointerCancel({pointerId: pointer.pointerId});
    };
    window.addEventListener?.('blur', ui.blur);
    ui.handlers.pointerdown = event => {
      // A new press outside the grid invalidates an earlier unfinished press.
      // The grid's bubbling handler records a fresh card action when needed.
      const previous = this._sampleGridPointer;
      if (previous?.renderPending) this.sampleGridPointerCancel({pointerId: previous.pointerId});
      this._sampleGridPointer = null;
      const target = event.target, rect = target?.getBoundingClientRect?.();
      const scrollbar = rect && ((target.scrollHeight > target.clientHeight && event.clientX >= rect.left + target.clientWidth)
        || (target.scrollWidth > target.clientWidth && event.clientY >= rect.top + target.clientHeight));
      this._sampleExpansionPointer = {id: event.pointerId, target, primary: event.button === 0 && !scrollbar, x: event.clientX, y: event.clientY, moved: false,
        ignored: event.button !== 0 || scrollbar || !this._sampleExpansionDismissAllowed(target)};
    };
    const moveExpansionPointer = event => {
      const pointer = this._sampleExpansionPointer;
      if (pointer && pointer.id === event.pointerId && Math.hypot(event.clientX - pointer.x, event.clientY - pointer.y) > 6) pointer.moved = true;
    };
    ui.handlers.pointermove = event => {moveExpansionPointer(event); this.sampleGridPointerMove(event);};
    ui.handlers.pointerup = event => {moveExpansionPointer(event); this.sampleGridPointerUp(event);};
    ui.handlers.pointercancel = event => {
      this.sampleGridPointerCancel(event);
      if (this._sampleExpansionPointer?.id === event.pointerId) {
        this._sampleExpansionPointer.ignored = true; this._sampleExpansionPointer.primary = false;
      }
    };
    ui.handlers.click = event => {
      const path = event.composedPath?.() || [event.target];
      // A stationary card press can finish outside the grid after scrolling
      // or layout motion. Its click never reaches the grid's bubble listener.
      const pressed = this._sampleGridPointer;
      if (pressed?.grid === grid && !path.includes(grid) && !grid.contains(event.target)) {
        this._sampleGridPointer = null;
        if (pressed.ended && event.detail !== 0 && !this.previewLightboxOpen && !this._previewClosePending
            && this.currentRoute === 'monitor-dashboard' && this.monitorTab === 'samples') {
          this._sampleExpansionPointer = null;
          this._sampleGridPointer = pressed;
          this.sampleGridClick(event, grid);
          return;
        }
      }
      const visualPress = pressed?.visual && this._sampleGridPressMatches(event, grid, pressed) && this._sampleGridPressStationary(event, pressed);
      const visualAction = visualPress ? pressed.action : null;
      const inside = visualPress ? (visualAction?.kind === 'batch' ? visualAction.id : visualAction?.batchId) === this.sampleExpandedBatchId
        : path.some(node => node?.matches?.('.m-sample-batch') && node.dataset.batchId === this.sampleExpandedBatchId);
      const cover = visualPress ? visualAction?.kind === 'batch' : path.some(node => node?.classList?.contains('m-sample-batch-cover'));
      const outsideImage = visualPress ? visualAction?.kind === 'image' : path.some(node => node?.matches?.('.preview-grid-item[data-dialog-opens="previewLightbox"]'));
      const keepExpanded = path.some(node => node?.hasAttribute?.('data-sample-expansion-keep'))
        || !!event.target?.closest?.('[data-sample-expansion-keep]');
      const pointer = this._sampleExpansionPointer;
      this._sampleExpansionPointer = null;
      if (visualPress ? !visualAction : pointer?.primary && !pointer.moved && pointer.target === event.target && this._sampleWorkspaceBlankTarget(event, panel)) this.closeSampleSidebarPreview();
      if (inside || cover || keepExpanded || pointer?.ignored || pointer?.moved || !this._sampleExpansionDismissAllowed(event.target)) return;
      if (event.target === grid) {
        const bounds = grid.getBoundingClientRect(), rows = grid.querySelector('.m-sample-group-outline')?._sampleRows || [];
        if (this._sampleOutlineContainsPoint(rows, event.clientX - bounds.left + grid.scrollLeft, event.clientY - bounds.top + grid.scrollTop)) return;
      }
      const batchId = this.sampleExpandedBatchId, action = this._sampleExpansionAction;
      // A native event can checkpoint microtasks between capture and target.
      // Use the next task so the original control and Alpine cleanup finish.
      if (this._sampleExpansionDismissTimer != null) clearTimeout(this._sampleExpansionDismissTimer);
      const timer = setTimeout(() => {
        if (this._sampleExpansionDismissTimer !== timer) return;
        this._sampleExpansionDismissTimer = null;
        const openingOutsideImage = outsideImage && this.previewLightboxOpen && !this._previewClosePending;
        if (this._sampleExpansionAction !== action || this.sampleExpandedBatchId !== batchId || !this._sampleExpansionDismissAllowed(event.target, openingOutsideImage)
          || String(window.getSelection?.() || '').trim()) return;
        this.toggleSampleBatch(batchId, event);
      }, 0);
      this._sampleExpansionDismissTimer = timer;
    };
    ui.handlers.keydown = event => {
      if (event.defaultPrevented || event.isComposing || event.key !== 'Escape' || !this._sampleExpansionDismissAllowed(event.target)) return;
      event.preventDefault(); event.stopPropagation();
      this.toggleSampleBatch(this.sampleExpandedBatchId, event);
    };
    Object.entries(ui.handlers).forEach(([type, handler]) => document.addEventListener(type, handler, type !== 'keydown'));
    if (this.sampleExpandedBatchId && typeof ResizeObserver !== 'undefined') {
      ui.observer = new ResizeObserver(() => {
        if (this._sampleExpansionUI !== ui) return;
        if (!grid.isConnected || (this.currentRoute && this.currentRoute !== 'monitor-dashboard') || (this.monitorTab && this.monitorTab !== 'samples')) {
          this._disconnectSampleExpansionUI(); return;
        }
        if (ui.frame != null) return;
        ui.frame = requestAnimationFrame(() => {ui.frame = null; if (this._sampleExpansionUI === ui) this._refreshSampleGroupOutline(panel);});
      });
      ui.observer.observe(grid);
      grid.querySelectorAll('.m-sample-tile.is-expanded').forEach(node => ui.observer.observe(node));
    }
  },

  _sampleBatchFirstItem(group) {
    // display:contents groups have no box; all navigation uses their first tile.
    return group?.querySelector('.m-sample-tile');
  },

  _captureSampleLayout(grid) {
    return new Map(Array.from(grid.querySelectorAll('.m-sample-tile')).map(node => {
      const button = node.querySelector('.preview-grid-item'), visual = button.querySelector('.m-sample-card-visual');
      return [node.dataset.sampleTileKey, {node, button, visual, rect: visual.getBoundingClientRect(), batchId: node.dataset.batchId}];
    }));
  },

  _cancelSampleGridMotion(grid) {
    if (grid) grid._sampleGridMotion = null;
    grid?.querySelectorAll('.m-sample-card-visual, .m-sample-motion-ghost').forEach(node => {
      node.getAnimations?.().forEach(animation => {if (animation.id === 'sample-grid-flip') animation.cancel();});
      if (node.classList.contains('m-sample-motion-ghost')) node.remove();
    });
  },

  _animateSampleLayout(grid, before, openingId = '', {revealNew = false} = {}) {
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return;
    const bounds = grid.getBoundingClientRect();
    const visible = rect => rect.bottom > bounds.top && rect.top < bounds.bottom && rect.right > bounds.left && rect.left < bounds.right;
    const timing = {duration: parseFloat(window.getComputedStyle?.(grid).getPropertyValue('--sample-fan-duration')) || 200,
      easing: 'cubic-bezier(.22,1,.36,1)'};
    const after = this._captureSampleLayout(grid);
    const origin = Array.from(before.values()).find(item => item.batchId === openingId)?.rect;
    const motion = {items: Array.from(after.values()), animations: new Set()};
    const animateVisual = (item, frames, options) => {
      // Keep the native hit box stable; only its pointer-inert visual moves.
      const animation = item.visual.animate(frames, options);
      animation.id = 'sample-grid-flip';
      motion.animations.add(animation); grid._sampleGridMotion = motion;
      const release = () => {
        motion.animations.delete(animation);
        if (!motion.animations.size && grid._sampleGridMotion === motion) grid._sampleGridMotion = null;
      };
      animation.finished.then(release, release);
    };
    let moved = false;
    for (const [key, item] of after) {
      if (!before.has(key) && !visible(item.rect)) continue;
      const from = before.get(key)?.rect || (item.batchId === openingId ? origin : null);
      if (!from || !item.visual.animate || (!visible(from) && !visible(item.rect))) continue;
      const x = from.left - item.rect.left, y = from.top - item.rect.top;
      if (Math.abs(x) < 1 && Math.abs(y) < 1) continue;
      animateVisual(item, [{transform: 'translate(' + x + 'px,' + y + 'px)'}, {transform: 'none'}], timing);
      if (before.has(key)) moved = true;
    }
    if (revealNew && moved) {
      for (const [key, item] of after) {
        if (before.has(key) || !visible(item.rect) || !item.visual.animate) continue;
        animateVisual(item, [{opacity: 0, transform: 'translateY(4px)'}, {opacity: 1, transform: 'none'}],
          {duration: 140, delay: timing.duration, fill: 'backwards', easing: timing.easing});
      }
    }
    // Removed children fly back to their cover without participating in layout.
    // They remain in the media root until the short exit finishes.
    const ghosts = [], exits = [];
    const afterByBatch = new Map();
    for (const other of after.values()) {
      if (!afterByBatch.has(other.batchId)) afterByBatch.set(other.batchId, other.rect);
    }
    const scrollLeft = grid.scrollLeft;
    const scrollTop = grid.scrollTop;
    for (const [key, item] of before) {
      if (after.has(key) || !item.node.cloneNode) continue;
      const target = afterByBatch.get(item.batchId);
      if (!target || !visible(item.rect)) continue;
      const ghost = item.node.cloneNode(true);
      ghost.classList.remove('m-sample-tile'); ghost.classList.add('m-sample-motion-ghost');
      ghost.removeAttribute('id'); ghost.querySelectorAll('[id]').forEach(node => node.removeAttribute('id'));
      ghost.setAttribute('x-ignore', '');
      ghost.querySelectorAll('[data-dialog-opens]').forEach(node => node.removeAttribute('data-dialog-opens'));
      ghost.setAttribute('aria-hidden', 'true'); ghost.inert = true;
      Object.assign(ghost.style, {position: 'absolute', left: item.rect.left - bounds.left + scrollLeft + 'px',
        top: item.rect.top - bounds.top + scrollTop + 'px', width: item.rect.width + 'px', height: item.rect.height + 'px',
        pointerEvents: 'none', zIndex: '3'});
      grid.append(ghost);
      const animation = ghost.animate([{transform: 'none', opacity: 1},
        {transform: 'translate(' + (target.left - item.rect.left) + 'px,' + (target.top - item.rect.top) + 'px)', opacity: 0}], timing);
      animation.id = 'sample-grid-flip';
      ghosts.push(ghost); exits.push(animation.finished);
    }
    if (ghosts.length) Promise.allSettled(exits).then(() => {
      if (ghosts.some(ghost => ghost.isConnected)) this._updateSampleExpansionMedia(grid.closest('.m-tab-panel'), () => ghosts.forEach(ghost => ghost.remove()));
    });
  },

  _updateSampleExpansionMedia(panel, update) {
    // Include the persistent viewer: local details must not revoke URLs still
    // used by its strip or by an overview image which is currently decoding.
    const root = document.getElementById('monitorDashboard') || panel;
    if (!root) { update(); return; }
    const loaded = this._capturePreviewMedia(root);
    this._cancelPreviewMediaQueue();
    try { update(); }
    finally {
      this._restorePreviewMedia(root, loaded);
      this.schedulePreviewMediaLoads(root);
    }
  },

  _replaceSampleBatchCards(panel, ids, preserveId = '', animate = true) {
    const grid = panel?.querySelector('.m-sample-batches');
    if (!grid) return;
    const groups = Array.from(grid.querySelectorAll('.m-sample-batch'));
    const anchor = this._sampleBatchFirstItem(groups.find(group => group.dataset.batchId === preserveId));
    const anchorTop = anchor?.getBoundingClientRect().top;
    const before = this._captureSampleLayout(grid);
    this._updateSampleExpansionMedia(panel, () => {
      this._cancelSampleGridMotion(grid);
      ids.forEach(id => {
        const group = groups.find(node => node.dataset.batchId === id), batch = this._sampleDataModel().byBatch.get(id);
        if (!group || !batch) return;
        group.innerHTML = this._sampleBatchItemsHtml((key, fallback) => this.tMonitor(key, fallback), batch);
        group.dataset.expanded = String(this.sampleExpandedBatchId === id);
      });
      const nextAnchor = this._sampleBatchFirstItem(groups.find(group => group.dataset.batchId === preserveId));
      if (nextAnchor && Number.isFinite(anchorTop)) grid.scrollTop += nextAnchor.getBoundingClientRect().top - anchorTop;
      this._refreshSampleGroupOutline(panel, animate && !!this.sampleExpandedBatchId);
      if (animate) this._animateSampleLayout(grid, before, this.sampleExpandedBatchId);
    });
    this._connectSampleExpansionUI(panel);
  },

  toggleSampleBatch(id, event) {
    const batch = this._sampleDataModel().byBatch.get(id);
    const panel = this._sampleOverviewPanel(), grid = panel?.querySelector('.m-sample-batches');
    if (!batch || !grid || !this._sampleBatchIsExpandable(batch)) return;
    this._sampleLayoutAction++;
    this._sampleScrollAnchor = null;
    const previousId = this.sampleExpandedBatchId;
    const closing = this.sampleExpandedBatchId === id;
    this._sampleExpansionAction = (this._sampleExpansionAction || 0) + 1;
    this.sampleExpandedBatchId = closing ? '' : id;
    if (!closing) {
      this._sampleExpansionPausedFollow = id !== this._sampleDataModel().batches.at(-1)?.id;
      if (this._sampleExpansionPausedFollow) this._sampleOverviewAtEnd = false;
      this._activateOverviewBatch(batch);
      if (this.sampleSidebarVisible) this.sampleSidebarOpen = true;
    }
    if (closing) this._sampleExpansionPausedFollow = false;
    this._replaceSampleBatchCards(panel, [...new Set([previousId, id].filter(Boolean))], id);
    this._sampleOverviewJumpId = id;
    if (!closing || event?.key === 'Escape') {
      const focusId = closing ? 'sampleBatch-' + encodeURIComponent(id) : 'sample-' + encodeURIComponent(this._previewItemKey(this.previews[batch.indices[0]]));
      const focus = document.getElementById(focusId);
      focus?.focus({preventScroll: true});
      if (closing && focus?.getBoundingClientRect) {
        const bounds = grid.getBoundingClientRect(), rect = focus.getBoundingClientRect();
        if (rect.top < bounds.top) grid.scrollTop += rect.top - bounds.top;
        else if (rect.bottom > bounds.bottom) grid.scrollTop += rect.bottom - bounds.bottom;
      }
    }
  },

  _sampleOverviewPanel() {
    return document.getElementById('monitorTabContent')?.querySelector('.m-tab-panel[data-tab="samples"]');
  },

  _activateOverviewBatch(batch) {
    if (!batch) return;
    if (this.sampleBatchId !== batch.id) {
      const selected = this.previews[this.previewStep];
      this.sampleBatchId = batch.id;
      if (!this.previewLightboxOpen) this.previewStep = this._sampleBatchNavigationIndex(batch, selected);
    }
  },

  _scrollOverviewToBatch(panel, batch) {
    const grid = panel?.querySelector('.m-sample-batches');
    const group = grid && Array.from(grid.querySelectorAll('.m-sample-batch')).find(item => item.dataset.batchId === batch?.id);
    if (!grid || !group) return;
    const before = grid.scrollTop;
    const pending = !!this._sampleOverviewJumpId;
    grid.scrollTop += this._sampleBatchFirstItem(group).getBoundingClientRect().top - grid.getBoundingClientRect().top;
    this._sampleOverviewJumpId = pending || Math.abs(grid.scrollTop - before) >= 1 ? batch.id : '';
  },

  sampleOverviewScroll(event) {
    const grid = event.currentTarget;
    const atEnd = this._sampleOverviewAtLatestEdge(grid);
    this._sampleOverviewAtEnd = atEnd;
    // A passive vertical scroll never changes the selected sample.
    // Render captures a fresh visible anchor only when data actually rebuilds.
    if (!Number.isFinite(this._sampleScrollAnchor?.scrollTop) || Math.abs(grid.scrollTop - this._sampleScrollAnchor.scrollTop) >= 1) this._sampleScrollAnchor = null;
    const jumpId = this._sampleOverviewJumpId;
    this._sampleOverviewJumpId = '';
    if (!atEnd || this._sampleExpansionPausedFollow) return;
    const latest = this._sampleDataModel().batches.at(-1);
    if (!latest || (jumpId && jumpId !== latest.id)) return;
    if (this.previewHasNew) this._acknowledgeNewPreviews(grid.closest('.m-tab-panel'));
  },

  jumpToLatestOverviewBatch() {
    this._sampleLayoutAction++;
    this._sampleScrollAnchor = null;
    const batch = this._sampleDataModel().batches.at(-1), panel = this._sampleOverviewPanel();
    if (!batch || !panel) return;
    this._sampleSidebarInspecting = false;
    this._resumeLatestSampleOverview(panel);
    this._activateOverviewBatch(batch);
    if (this.sampleSidebarVisible) this.sampleSidebarOpen = true;
    this._scrollOverviewToBatch(panel, batch);
    this._acknowledgeNewPreviews(panel);
  },

  _resumeLatestSampleOverview(panel) {
    this._sampleExpansionPausedFollow = false;
    if (this.sampleExpandedBatchId && this.sampleExpandedBatchId !== this._sampleDataModel().batches.at(-1)?.id) {
      const previousId = this.sampleExpandedBatchId;
      this.sampleExpandedBatchId = '';
      this._sampleExpansionAction = (this._sampleExpansionAction || 0) + 1;
      this._replaceSampleBatchCards(panel, [previousId], '', false);
    }
    this._sampleOverviewAtEnd = true;
  },

  scrollPreviewViewTimeline(event) {
    const rail = event.currentTarget;
    if (event.ctrlKey || event.metaKey || rail.scrollWidth <= rail.clientWidth || Math.abs(event.deltaX) > Math.abs(event.deltaY)) return;
    const before = rail.scrollLeft;
    rail.scrollLeft += event.deltaY;
    if (rail.scrollLeft !== before) event.preventDefault();
  },
};
