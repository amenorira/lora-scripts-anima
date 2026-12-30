/* Subset timestep editing and interactive distribution preview.
 * Composed into trainingCoreMixin with property descriptors intact.
 */
window.trainingTimestepPreview = {
  timestepPreviewOpen: false,
  timestepPreviewData: null,
  timestepPreviewScope: 'base',
  subsetTimestepOffsetDrafts: {},
  _subsetTimestepDraftForm: null,
  _subsetTimestepDraftDir: '',

  _subsetTimestepEstimateStale() {
    return !!this._stepEstimateTrainDataDir
      && this._stepEstimateTrainDataDir !== String(this.form.train_data_dir || '').trim();
  },

  _activeSubsetTimestepOffsetDrafts() {
    return this._subsetTimestepDraftForm === this.form
      && this._subsetTimestepDraftDir === String(this.form.train_data_dir || '').trim()
      ? this.subsetTimestepOffsetDrafts : {};
  },

  // Directory edits start with no offsets; directory undo restores its own snapshot.
  // Whole-form imports and profile restores already carry their matching offsets.
  _changeSubsetTimestepDataset(offsets = {}) {
    this.subsetTimestepOffsetDrafts = {};
    if ('subset_timestep_offsets' in this.form) {
      this.form.subset_timestep_offsets = { ...(offsets || {}) };
      this._setFieldSource('subset_timestep_offsets', Object.keys(this.form.subset_timestep_offsets).length ? 'user' : 'default');
      this._persistProfileFieldSources();
    }
    this._refreshSubsetTimestepEditor();
    if (this.timestepPreviewOpen) this.refreshTimestepPreview();
  },

  timestepOffsetSupported() {
    return ['anima-lora', 'moss-image-lora', 'krea2-lora'].includes(this.form.model_train_type)
      && (['sigmoid', 'shift', 'flux_shift', 'krea2_shift', 'truncated_logit_normal', 'logsnr'].includes(String(this.form.timestep_sampling || ''))
        || (this.form.timestep_sampling === 'sigma' && this.form.weighting_scheme === 'logit_normal'));
  },

  timestepOffsetSubsets(estimate = this.stepEstimate) {
    if (!['anima-lora', 'moss-image-lora', 'krea2-lora'].includes(this.form.model_train_type)) return [];
    if (this._subsetTimestepEstimateStale()) return [];
    return ((estimate && estimate.subsets) || []).filter(subset => !subset.is_reg);
  },

  subsetTimestepOffsetValue(name) {
    const offsets = this.form.subset_timestep_offsets;
    if (!offsets || typeof offsets !== 'object' || Array.isArray(offsets)) return '';
    return Object.prototype.hasOwnProperty.call(offsets, name) ? offsets[name] : '';
  },

  subsetTimestepOffsetInputValue(name) {
    const drafts = this._activeSubsetTimestepOffsetDrafts();
    if (Object.prototype.hasOwnProperty.call(drafts, name)) {
      return drafts[name];
    }
    const value = this.subsetTimestepOffsetValue(name);
    if (value === '') return '';
    const num = Number(value);
    return Number.isFinite(num) && num > 0 ? `+${num}` : String(value);
  },

  subsetTimestepOffsetNumber(name) {
    const value = this.subsetTimestepOffsetValue(name);
    const num = Number(value || 0);
    return Number.isFinite(num) ? num : 0;
  },

  subsetTimestepOffsetActiveCount() {
    return this.timestepOffsetSubsets().filter(subset => this.subsetTimestepOffsetNumber(subset.name) !== 0).length;
  },

  subsetTimestepOffsetHasLarge() {
    return this.timestepOffsetSubsets().some(subset => Math.abs(this.subsetTimestepOffsetNumber(subset.name)) > 0.5);
  },

  setSubsetTimestepOffsetDraft(name, rawValue) {
    if (this.datasetRepeatApplying || this._subsetTimestepEstimateStale()) return;
    const raw = String(rawValue ?? '');
    this.subsetTimestepOffsetDrafts = { ...this._activeSubsetTimestepOffsetDrafts(), [name]: raw };
    this._subsetTimestepDraftForm = this.form;
    this._subsetTimestepDraftDir = String(this.form.train_data_dir || '').trim();
    // Keep intermediate keyboard states such as "-", "." and "0." visible.
    if (/^[-+]?\d*\.?\d+$/.test(raw)) this.setSubsetTimestepOffset(name, raw);
  },

  commitSubsetTimestepOffsetDraft(name) {
    if (this.datasetRepeatApplying || this._subsetTimestepEstimateStale()) return;
    const drafts = this._activeSubsetTimestepOffsetDrafts();
    if (!Object.prototype.hasOwnProperty.call(drafts, name)) return;
    const raw = String(drafts[name] ?? '').trim();
    if (raw === '' || /^[-+]?\d*\.?\d+$/.test(raw)) {
      this.setSubsetTimestepOffset(name, raw);
    }
    const nextDrafts = { ...drafts };
    delete nextDrafts[name];
    this.subsetTimestepOffsetDrafts = nextDrafts;
  },

  _reconcileSubsetTimestepOffsets(estimate = this.stepEstimate) {
    if (!this.form || !['anima-lora', 'moss-image-lora', 'krea2-lora'].includes(this.form.model_train_type)) return;
    if (this._subsetTimestepEstimateStale()) return;
    const validNames = new Set(this.timestepOffsetSubsets(estimate).map(subset => subset.name));
    const current = this.form.subset_timestep_offsets;
    const clean = {};
    if (current && typeof current === 'object' && !Array.isArray(current)) {
      Object.entries(current).forEach(([name, value]) => {
        const offset = Number(value);
        if (validNames.has(name) && Number.isFinite(offset) && offset !== 0) clean[name] = offset;
      });
    }
    if (JSON.stringify(clean) !== JSON.stringify(current || {})) this.form.subset_timestep_offsets = clean;
  },

  setSubsetTimestepOffset(name, rawValue) {
    if (this.datasetRepeatApplying || this._subsetTimestepEstimateStale()) return;
    const previous = this.form.subset_timestep_offsets || {};
    const next = { ...(this.form.subset_timestep_offsets || {}) };
    if (rawValue === '' || rawValue === null || rawValue === undefined) {
      delete next[name];
    } else {
      const value = Number(rawValue);
      if (!Number.isFinite(value) || value === 0) delete next[name];
      else next[name] = value;
    }
    this.form.subset_timestep_offsets = next;
    this._setFieldSource('subset_timestep_offsets', 'user');
    if (JSON.stringify(previous) !== JSON.stringify(next)) {
      this.pushHistory({ ...this.form, subset_timestep_offsets: { ...next } });
      if (typeof this.queueTomlPreviewChange === 'function') this.queueTomlPreviewChange('subset_timestep_offsets');
      if (typeof this.updateToml === 'function') this.updateToml();
    }
    if (this.timestepPreviewOpen) this.refreshTimestepPreview();
  },

  stepSubsetTimestepOffset(name, delta, event = null) {
    if (this.datasetRepeatApplying) return;
    const step = event?.shiftKey ? delta * 2 : delta;
    const current = Number(this.subsetTimestepOffsetValue(name) || 0);
    const nextDrafts = { ...(this.subsetTimestepOffsetDrafts || {}) };
    delete nextDrafts[name];
    this.subsetTimestepOffsetDrafts = nextDrafts;
    this.setSubsetTimestepOffset(name, Math.round((current + step) * 100) / 100);
  },

  handleSubsetTimestepKeydown(name, event) {
    if (event.isComposing) return;
    if (event.key === 'ArrowUp') {
      event.preventDefault();
      this.stepSubsetTimestepOffset(name, 0.05, event);
    } else if (event.key === 'ArrowDown') {
      event.preventDefault();
      this.stepSubsetTimestepOffset(name, -0.05, event);
    } else if (event.key === 'Enter') {
      event.preventDefault();
      this.commitSubsetTimestepOffsetDraft(name);
    } else if (event.key === 'Escape') {
      event.preventDefault();
      const nextDrafts = { ...(this.subsetTimestepOffsetDrafts || {}) };
      delete nextDrafts[name];
      this.subsetTimestepOffsetDrafts = nextDrafts;
      event.target.blur();
    }
  },

  resetAllSubsetTimestepOffsets() {
    if (this.datasetRepeatApplying || !this.timestepOffsetSupported()) return;
    const previous = this.form.subset_timestep_offsets || {};
    this.subsetTimestepOffsetDrafts = {};
    if (!Object.keys(previous).length) return;
    this.form.subset_timestep_offsets = {};
    this._setFieldSource('subset_timestep_offsets', 'default');
    this._persistProfileFieldSources();
    this.pushHistory({ ...this.form, subset_timestep_offsets: {} });
    if (typeof this.queueTomlPreviewChange === 'function') this.queueTomlPreviewChange('subset_timestep_offsets');
    if (typeof this.updateToml === 'function') this.updateToml();
    if (this.timestepPreviewOpen) this.refreshTimestepPreview();
  },

  _subsetTimestepOffsetFromSnapshot(snapshot, name) {
    const offsets = snapshot && snapshot.subset_timestep_offsets;
    if (!offsets || typeof offsets !== 'object' || Array.isArray(offsets)) return '';
    return Object.prototype.hasOwnProperty.call(offsets, name) ? offsets[name] : '';
  },

  undoSubsetTimestepOffset(name) {
    if (this.datasetRepeatApplying) return;
    const drafts = { ...(this.subsetTimestepOffsetDrafts || {}) };
    delete drafts[name];
    this.subsetTimestepOffsetDrafts = drafts;
    const replaceOffset = (state, value) => {
      const offsets = { ...(state.subset_timestep_offsets || {}) };
      if (value === '') delete offsets[name];
      else offsets[name] = Number(value);
      return { ...state, subset_timestep_offsets: offsets };
    };
    const previous = this._takeTrainingUndo(
      state => String(this._subsetTimestepOffsetFromSnapshot(state, name)),
      replaceOffset,
      state => state.model_train_type === this.form.model_train_type
        && String(state.train_data_dir || '').trim() === String(this.form.train_data_dir || '').trim(),
    );
    if (!previous) return;
    this.form.subset_timestep_offsets = replaceOffset(this.form, previous.value).subset_timestep_offsets;
    this._setFieldSource('subset_timestep_offsets', 'user');
    this._persistProfileFieldSources();
    if (typeof this.updateToml === 'function') this.updateToml();
    if (this.timestepPreviewOpen) this.refreshTimestepPreview();
  },

  resetSubsetTimestepOffset(name) {
    if (this.datasetRepeatApplying) return;
    const drafts = { ...(this.subsetTimestepOffsetDrafts || {}) };
    delete drafts[name];
    this.subsetTimestepOffsetDrafts = drafts;
    this.setSubsetTimestepOffset(name, '');
    this._setFieldSource('subset_timestep_offsets', 'default');
    this._persistProfileFieldSources();
  },

  _refreshSubsetTimestepEditor() {
    this._syncSubsetWorkbenchSelection?.();
  },

  timestepPreviewOptions() {
    const options = [{ value: 'base', label: this.t('timestepPreview.baseDistribution') }];
    const subsets = this.timestepOffsetSubsets();
    if (subsets.length) options.push({ value: 'overall', label: this.t('timestepPreview.overallDistribution') });
    subsets.forEach(subset => {
      const raw = this.subsetTimestepOffsetValue(subset.name);
      const suffix = raw === '' ? '0' : `${Number(raw) > 0 ? '+' : ''}${raw}`;
      options.push({ value: subset.name, label: `${subset.name} (${suffix})` });
    });
    return options;
  },

  setTimestepPreviewScope(scope) {
    this.timestepPreviewScope = scope;
    this.refreshTimestepPreview();
  },

  _buildTimestepPreview(values, requestedScope) {
    const source = values || this.form || {};
    const { noteKeys, scopeLabelKey, ...preview } = window.TrainingTimestepPreview.build(
      { ...source, resolution: source.resolution || this.form?.resolution },
      {
        scope: requestedScope || this.timestepPreviewScope || 'base',
        subsets: this.timestepOffsetSubsets(),
        allSubsets: this.stepEstimate?.subsets || [],
        subsetOffsets: this.form.subset_timestep_offsets,
      },
    );
    return {
      ...preview,
      scopeLabel: scopeLabelKey ? this.t(scopeLabelKey) : preview.scopeLabel,
      samplingLabel: this._fieldOptionLabel('timestep_sampling', preview.sampling, preview.sampling),
      weightingLabel: preview.weighting === 'uniform' ? this.t('timestepPreview.uniformWeighting')
        : this._fieldOptionLabel('weighting_scheme', preview.weighting, preview.weighting),
      notes: noteKeys.map(key => this.t(key)),
    };
  },

  // Render the training modal chart via x-html.
  _buildTimestepChartHtml(data) {
    if (!data) return '';
    const esc = window.escHtml;
    const t = (key, fallback) => {
      const translated = typeof this.t === 'function' ? this.t(key) : '';
      return esc(translated || fallback);
    };
    const fmtPercent = (base, current, compare) => compare
      ? `${base.toFixed(1)}% → ${current.toFixed(1)}%`
      : `${current.toFixed(1)}%`;

    const yticks = (data.yTicks || []).map(tick =>
      `<span class="timestep-ytick-label" style="bottom:${(100 - parseFloat(tick.y)).toFixed(1)}%">${esc(tick.label)}</span>`
    ).join('');
    const gridH = (data.yTicks || []).map(tick =>
      `<line x1="0" y1="${esc(tick.y)}" x2="100" y2="${esc(tick.y)}" class="timestep-grid-h" />`
    ).join('');

    const baselineCurve = data.compare && data.baselineLinePath
      ? `<path class="timestep-curve-baseline" d="${esc(data.baselineLinePath)}"></path>` : '';
    const weightLine = data.weighting !== 'uniform'
      ? `<polyline class="timestep-curve-weight" points="${esc(data.weightPoints)}"></polyline>` : '';
    const baselineLegend = data.compare
      ? `<span><i class="legend-baseline"></i><span>${t('timestepPreview.baseline')}</span></span>` : '';
    const weightLegend = data.weighting !== 'uniform'
      ? `<span><i class="legend-weight"></i><span>${t('timestepPreview.lossWeight')}</span></span>` : '';
    const inspectTitle = data.fixedTimestep != null
      ? `<span class="timestep-inspect-title">${t('timestepPreview.fixedDistribution')}</span>`
      : `<span class="timestep-inspect-title timestep-help-target" tabindex="0" aria-describedby="timestep-density-help">${t('timestepPreview.relativeDensity')}<span id="timestep-density-help" class="timestep-help-popup" role="tooltip">${t('timestepPreview.densityHint')}</span></span>`;
    // The timestep axis runs from 1000 on the left to 0 on the right.
    const hasRange = Number.isFinite(data.percentile10) && Number.isFinite(data.percentile90);
    const rangeLeft = hasRange ? Number(Math.max(0, Math.min(100, 100 - data.percentile90 / 10)).toFixed(1)) : 0;
    const rangeRight = hasRange ? Number(Math.max(rangeLeft, Math.min(100, 100 - data.percentile10 / 10)).toFixed(1)) : 0;
    const rangeWidth = Number((rangeRight - rangeLeft).toFixed(1));
    const rangeLabel = (value, position, axisPosition, variant = '') => `<span class="timestep-range-label${variant}" style="left:${position}%;transform:translateX(${axisPosition < 10 ? 0 : axisPosition > 90 ? -100 : -50}%)">${esc(value)}</span>`;
    const rangeLabels = rangeWidth === 0
      ? rangeLabel(data.percentile10, 0, rangeLeft)
      : rangeLabel(data.percentile90, 0, rangeLeft, ' timestep-range-label--endpoint')
        + rangeLabel(data.percentile10, 100, rangeRight, ' timestep-range-label--endpoint')
        + rangeLabel(`${data.percentile10}–${data.percentile90}`, 50, (rangeLeft + rangeRight) / 2, ' timestep-range-label--compact');
    const rangeOverlay = hasRange
      ? `<div class="timestep-range-overlay">
          <div class="timestep-range-dim" style="left:0;width:${rangeLeft}%"></div>
          <div class="timestep-range-dim" style="left:${rangeRight}%;right:0"></div>
          <svg class="timestep-range-guides" viewBox="0 0 100 100" preserveAspectRatio="none">
            <line class="timestep-range-guide" x1="${rangeLeft}" y1="0" x2="${rangeLeft}" y2="100" />
            ${rangeWidth > 0 ? `<line class="timestep-range-guide" x1="${rangeRight}" y1="0" x2="${rangeRight}" y2="100" />` : ''}
          </svg>
          <div class="timestep-range-values" data-preview-target="timestep-range" data-preview-anchor="region" style="left:${rangeLeft}%;width:${rangeWidth}%">${rangeLabels}</div>
        </div>` : '';

    return `
    <div class="timestep-chart-box">
      <div class="timestep-inspect-bar">
        ${inspectTitle}
        <span class="timestep-inspect-value" data-chart-readout aria-live="polite">
          <b class="ts-hover-t" data-chart-value></b><span class="ts-hover-density" data-chart-value></span>
        </span>
      </div>
      <div class="timestep-chart-yaxis">
        <div class="timestep-yaxis-ticks">${yticks}</div>
      </div>
      <div class="timestep-preview-frame">
        <div class="timestep-preview-zones" role="group" aria-label="${t('timestepPreview.zoneShare')}">
          <div class="zone-col"><span>${t('timestepPreview.structureZone')}</span><b>${esc(fmtPercent(data.baselineHighPercent, data.highPercent, data.compare))}</b></div>
          <div class="zone-col"><span>${t('timestepPreview.middleZone')}</span><b>${esc(fmtPercent(data.baselineMidPercent, data.midPercent, data.compare))}</b></div>
          <div class="zone-col"><span>${t('timestepPreview.detailZone')}</span><b>${esc(fmtPercent(data.baselineLowPercent, data.lowPercent, data.compare))}</b></div>
        </div>
      <div class="timestep-preview-chart" data-chart-plot aria-hidden="true">
        <svg class="timestep-grid-svg" viewBox="0 0 100 100" preserveAspectRatio="none">
          ${gridH}
          <line x1="25" y1="0" x2="25" y2="100" class="timestep-grid-v" />
          <line x1="50" y1="0" x2="50" y2="100" class="timestep-grid-v" />
          <line x1="75" y1="0" x2="75" y2="100" class="timestep-grid-v" />
          <line x1="33.333" y1="0" x2="33.333" y2="100" class="timestep-grid-v" />
          <line x1="66.667" y1="0" x2="66.667" y2="100" class="timestep-grid-v" />
        </svg>
        <svg class="timestep-preview-svg" viewBox="0 0 100 100" preserveAspectRatio="none">
          ${baselineCurve}
          <path class="timestep-curve-area" d="${esc(data.currentAreaPath)}"></path>
          <path class="timestep-curve-current" d="${esc(data.currentLinePath)}"></path>
          ${weightLine}
        </svg>
        <div class="timestep-median-line" style="left: ${esc(data.medianPercent)}%">
          <span class="timestep-median-tag">${t(data.fixedTimestep != null ? 'timestepPreview.fixedLabel' : 'timestepPreview.medianLabel').replace('{value}', esc(data.median))}</span>
        </div>
        <div class="timestep-hover-indicator" data-chart-indicator style="display:none"></div>
        ${rangeOverlay}
      </div>
      </div>
    </div>
    <div class="timestep-preview-axis">
      <span class="axis-left">1000</span>
      <div class="axis-mid-ticks"><span>750</span><span>500</span><span>250</span></div>
      <span class="axis-right">0</span>
    </div>
    <div class="timestep-preview-legend">
      ${baselineLegend}
      <span><i class="legend-distribution"></i><span>${t('timestepPreview.currentDistribution')}</span></span>
      ${weightLegend}
    </div>
    `;
  },

  timestepChartSample(data, progress) {
    if (data.fixedTimestep != null) return null;
    const { densities } = data;
    const index = Math.min(densities.length - 1, Math.floor(progress * densities.length));
    const density = densities[index] ?? 0;
    return [
      this.t('timestepPreview.timestepValue').replace('{value}', Math.round((1 - progress) * 1000)),
      this.t('timestepPreview.densityValue').replace('{value}', density.toFixed(5)),
    ];
  },

  openTimestepPreview(scope) {
    const available = new Set(this.timestepPreviewOptions().map(option => option.value));
    this.timestepPreviewScope = available.has(scope) ? scope : (available.has(this.timestepPreviewScope) ? this.timestepPreviewScope : 'base');
    this.timestepPreviewData = this._buildTimestepPreview(null, this.timestepPreviewScope);
    this._openManagedModal('timestepPreviewOpen');
  },

  closeTimestepPreview() {
    this._closeManagedModal('timestepPreviewOpen');
  },

  refreshTimestepPreview() {
    this.timestepPreviewData = this._buildTimestepPreview(null, this.timestepPreviewScope);
  },
};
