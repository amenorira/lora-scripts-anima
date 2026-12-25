/* Chart gestures, layer navigation and sorting. */
(function () {
  window.loraResizeInteractionsMixin = {
    // ── Chart Mounting (Zero-thrash DOM guard + Decoupled Trade-off Marker) ──
    loraResizeMountHtml(el, html) {
      if (!el || el._lrzHtml === html) return false;
      el._lrzHtml = html;
      el.innerHTML = html;
      return true;
    },

    loraResizeTradeoffHtml() {
      const sweep = this.loraResizeTradeoffSweep;
      void this.locale;
      void this.localeRevision;
      if (!sweep || !window.loraResizeCharts) return '';
      return window.loraResizeCharts.renderTradeoffChart(sweep, k => this.t(k));
    },

    loraResizeTradeoffSample(sweep, progress) {
      this._loraResizeTradeoffHoverProgress = progress;
      if (this.loraResizeTradeoffDragging) {
        return this.loraResizeTradeoffMarker.values;
      }
      return window.loraResizeCharts ? window.loraResizeCharts.sampleTradeoff(sweep, progress) : null;
    },

    _loraResizeApplyTradeoffProgress(progress, { save = false } = {}) {
      const sweep = this.loraResizeTradeoffSweep;
      if (!sweep || !window.loraResizeCharts || this.loraResizeRunning) return;
      const nextX = window.loraResizeCharts.progressToX(sweep, progress);
      const field = sweep.method === 'fixed' ? 'new_rank' : 'dynamic_param';
      this.loraResizeSetField(field, nextX, { commit: true, save });
    },

    loraResizeUpdateFromTradeoffEvent(event) {
      const plot = this._loraResizeTradeoffPlotEl || event.currentTarget?.querySelector?.('[data-chart-plot]') || event.target?.closest?.('[data-chart-plot]');
      if (!plot) return;
      this._loraResizeTradeoffPlotEl = plot;
      this._loraResizeTradeoffClientX = event.clientX;
      if (this._loraResizeTradeoffRaf === null) {
        this._loraResizeTradeoffRaf = requestAnimationFrame(() => {
          this._loraResizeTradeoffRaf = null;
          const rect = this._loraResizeTradeoffPlotRect || this._loraResizeTradeoffPlotEl?.getBoundingClientRect?.();
          if (rect?.width && Number.isFinite(this._loraResizeTradeoffClientX)) {
            const progress = Math.max(0, Math.min(1, (this._loraResizeTradeoffClientX - rect.left) / rect.width));
            this._loraResizeApplyTradeoffProgress(progress, { save: false });
          }
        });
      }
    },

    loraResizeTradeoffPointerDown(event) {
      if (event.button !== 0 || this.loraResizeRunning || this.loraResizeBusy) return;
      const plot = event.target?.closest?.('[data-chart-plot]');
      if (!plot) return;
      this.loraResizeTradeoffDragging = true;
      this._loraResizeTradeoffPlotEl = plot;
      try { event.currentTarget.setPointerCapture?.(event.pointerId); } catch (_) {}
      const rect = plot.getBoundingClientRect();
      this._loraResizeTradeoffPlotRect = rect;
      if (rect.width) {
        const progress = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
        this._loraResizeTradeoffClientX = event.clientX;
        this._loraResizeApplyTradeoffProgress(progress, { save: false });
      }
    },

    loraResizeTradeoffPointerMove(event) {
      if (!this.loraResizeTradeoffDragging) return;
      this.loraResizeUpdateFromTradeoffEvent(event);
    },

    loraResizeTradeoffPointerUp() {
      if (!this.loraResizeTradeoffDragging) return;
      const hadPendingRaf = this._loraResizeTradeoffRaf !== null;
      if (hadPendingRaf) {
        cancelAnimationFrame(this._loraResizeTradeoffRaf);
        this._loraResizeTradeoffRaf = null;
      }
      const pendingClientX = this._loraResizeTradeoffClientX;
      const rect = this._loraResizeTradeoffPlotRect || this._loraResizeTradeoffPlotEl?.getBoundingClientRect?.();
      this._loraResizeTradeoffClientX = null;
      this._loraResizeTradeoffPlotEl = null;
      this._loraResizeTradeoffPlotRect = null;
      this.loraResizeTradeoffDragging = false;
      if (hadPendingRaf && rect?.width && Number.isFinite(pendingClientX)) {
        const finalProg = Math.max(0, Math.min(1, (pendingClientX - rect.left) / rect.width));
        this._loraResizeApplyTradeoffProgress(finalProg, { save: false });
      }
      this.loraResizeSaveSettings();
    },

    loraResizeTradeoffKeydown(event) {
      if ((event.key === 'Enter' || event.key === ' ') && this._loraResizeTradeoffHoverProgress !== null) {
        event.preventDefault();
        this._loraResizeApplyTradeoffProgress(this._loraResizeTradeoffHoverProgress, { save: true });
      }
    },

    loraResizeResetChartReadout(container, clearTradeoffHover = false) {
      if (clearTradeoffHover) this._loraResizeTradeoffHoverProgress = null;
      if (!container) return;
      container.querySelectorAll('[data-chart-value][data-default-value]').forEach(el => {
        if (el.textContent !== el.dataset.defaultValue) {
          el.textContent = el.dataset.defaultValue;
        }
      });
    },

    loraResizeSyncTradeoffReadout(container, marker) {
      if (!container || !marker) return;
      if (marker.values) {
        const nodes = container.querySelectorAll('[data-chart-value]');
        const isHovering = Boolean(container.querySelector('[data-chart-readout].is-visible')) && !this.loraResizeTradeoffDragging;
        nodes.forEach((el, idx) => {
          const val = marker.values[idx] ?? '—';
          el.dataset.defaultValue = val;
          if (!isHovering && el.textContent !== val) el.textContent = val;
        });
      }
      const line = container.querySelector('[data-lrz-marker]');
      if (line) {
        line.style.left = (marker.pct ?? 0) + '%';
        line.classList.toggle('is-flipped', Boolean(marker.flipped));
        const tag = line.querySelector('[data-lrz-marker-tag]');
        if (tag && tag.textContent !== (marker.label ?? '—')) tag.textContent = marker.label ?? '—';
      }
    },

    loraResizeDistSortConfig() {
      return {
        options: [
          { v: 'model', l: this.loraResizeT('sortModelOrder') },
          { v: 'group', l: this.loraResizeT('sortModuleGroup') },
          { v: 'rank_asc', l: this.loraResizeT('sortNewRankAsc') },
          { v: 'fro_asc', l: this.loraResizeT('sortFroAsc') },
        ],
      };
    },

    loraResizeDistributionHtml() {
      // Avoid rebuilding thousands of SVG bars at 60fps while dragging Chart A; rebuild once on pointerup.
      if (this.loraResizeTradeoffDragging && this._loraResizeDistHtmlCache) {
        return this._loraResizeDistHtmlCache;
      }
      const layers = this.loraResizeSortedDistLayers();
      void this.locale;
      void this.localeRevision;
      if (!layers.length || !window.loraResizeCharts) return '';
      const sim = this.loraResizeSimulation;
      const s = this.loraResizeSettings;
      const sig = [
        this.loraResizeAnalysis?.analysis_id || this.loraResizeAnalysis?.path || '',
        s?.dynamic_method || '',
        s?.dynamic_param ?? '',
        s?.new_rank ?? '',
        s?.new_conv_rank ?? '',
        sim?.estimatedSizeBytes ?? '',
        sim?.avgFroRetained ?? '',
        layers.length,
        this.loraResizeDistView,
        this.loraResizeDistSort,
        this.locale || '',
        this.localeRevision || 0,
      ].join('|');
      if (this._loraResizeDistCacheSig === sig && this._loraResizeDistHtmlCache) {
        return this._loraResizeDistHtmlCache;
      }
      const html = window.loraResizeCharts.renderDistributionChart(
        layers,
        this.loraResizeSelectedLayerName,
        this.loraResizeDistView,
        this.loraResizeDistSort,
        k => this.t(k),
        (g, short) => this.loraResizeGroupLabel(g, short),
      );
      this._loraResizeDistCacheSig = sig;
      this._loraResizeDistHtmlCache = html;
      return html;
    },

    loraResizeSyncDistSelection(el) {
      if (!el?.querySelectorAll) return;
      const selected = this.loraResizeSelectedLayerName || '';
      el.querySelectorAll('[data-layer-name]').forEach(node => {
        node.classList.toggle('is-selected', node.dataset?.layerName === selected);
      });
    },

    loraResizeDistMouseMove(event) {
      const group = event.target?.closest?.('[data-layer-name]');
      const name = group?.dataset?.layerName || '';
      if (!name) { this.loraResizeDistHover = null; return; }
      if (this.loraResizeDistHover?.name === name) return;
      this.loraResizeDistHover = this.loraResizeSimulation?.layerByName?.get(name) || null;
    },

    loraResizeDistClick(event) {
      const name = event.target?.closest?.('[data-layer-name]')?.dataset?.layerName;
      if (!name) return;
      this.loraResizeSelectedLayerName = name;
      this.loraResizeSpectrumPicked = null;
      this.loraResizeTab = 'layers';
    },

    loraResizeJumpToModule(group) {
      this.loraResizeLayerGroup = group || 'all';
      this.loraResizeLayerSearch = '';
      this.loraResizeLayerSort = 'fro';
      this.loraResizeLayerSortDir = 'asc';
      const first = this.loraResizeFilteredLayers[0];
      if (first) this.loraResizeSelectedLayerName = first.name;
      this.loraResizeSpectrumPicked = null;
      this.loraResizeTab = 'layers';
    },

    // ── Tab 2: Layer Table & Singular Value Spectrum ────────────
    loraResizeGroupLabel(group, short = false) {
      const key = group || 'other';
      if (short) {
        const compact = { self_attn: 'Self-Attn', cross_attn: 'Cross-Attn', mlp: 'MLP', conv: 'Conv', te: 'TE' };
        if (compact[key]) return compact[key];
      }
      const base = this.loraResizeT('group_' + key);
      if (!short) return base;
      return String(base || key).replace(/[（(][^）)]*[）)]/g, '').trim() || base;
    },

    loraResizeGroupFilterConfig() {
      const sim = this.loraResizeSimulation;
      const present = new Set((sim?.perLayer || []).map(l => l.moduleGroup));
      const ordered = (window.loraResizeMath?.MODULE_GROUP_ORDER || ['self_attn', 'cross_attn', 'mlp', 'conv', 'te', 'other'])
        .filter(g => present.has(g));
      return {
        options: [
          { v: 'all', l: this.loraResizeT('group_all') },
          ...ordered.map(g => ({ v: g, l: this.loraResizeGroupLabel(g) })),
        ],
      };
    },

    loraResizeToggleLayerSort(key) {
      if (this.loraResizeLayerSort === key) {
        this.loraResizeLayerSortDir = this.loraResizeLayerSortDir === 'asc' ? 'desc' : 'asc';
      } else {
        this.loraResizeLayerSort = key;
        this.loraResizeLayerSortDir = key === 'fro' ? 'asc' : 'desc';
      }
    },

    loraResizeAriaSort(key) {
      if (this.loraResizeLayerSort !== key) return 'none';
      return this.loraResizeLayerSortDir === 'asc' ? 'ascending' : 'descending';
    },

    loraResizeSortArrow(key) {
      if (this.loraResizeLayerSort !== key) return '';
      return this.loraResizeLayerSortDir === 'asc' ? '↑' : '↓';
    },

    loraResizeSpectrumHtml() {
      const spec = this.loraResizeSpectrumData;
      void this.locale;
      void this.localeRevision;
      if (!spec || !window.loraResizeCharts) return '';
      return window.loraResizeCharts.renderSpectrumChart(spec, k => this.t(k));
    },

    loraResizeSpectrumSample(spec, progress) {
      return window.loraResizeCharts ? window.loraResizeCharts.sampleSpectrum(spec, progress, k => this.t(k)) : null;
    },

    loraResizeSpectrumClick(event) {
      if (this.loraResizeRunning || this.loraResizeBusy) return;
      const k = Number(event.target?.closest?.('[data-sv-index]')?.dataset?.svIndex);
      const spec = this.loraResizeSpectrumData;
      if (!spec || !Number.isInteger(k) || k < 1 || k > spec.n) return;
      const fro = spec.cumFro[k - 1];
      const layer = this.loraResizeSelectedLayer;
      if (this.loraResizeSettings.dynamic_method === 'fixed') {
        const useConvRank = layer?.kind === 'conv2d' && Number(this.loraResizeSettings.new_conv_rank) > 0;
        const targetField = useConvRank ? 'new_conv_rank' : 'new_rank';
        this.loraResizeSetField(targetField, k, { commit: true });
        this.loraResizeSpectrumPicked = null;
        const toastKey = useConvRank ? 'spectrumAppliedConvRank' : 'spectrumAppliedRank';
        this.toast(this.loraResizeT(toastKey).replace('{rank}', String(k)), 'success');
      } else if (fro !== null && Number.isFinite(fro)) {
        const froParam = Number(Math.max(0.5, Math.min(0.9999, fro)).toFixed(4));
        this.loraResizeSpectrumPicked = { index: k, fro, froParam };
      }
    },

    loraResizeApplySpectrumPicked() {
      const picked = this.loraResizeSpectrumPicked;
      if (!picked || this.loraResizeRunning || this.loraResizeBusy) return;
      this.loraResizeSetField('dynamic_method', 'sv_fro', { commit: true, save: false });
      this.loraResizeSetField('dynamic_param', picked.froParam, { commit: true, save: false });
      this.loraResizeSaveSettings();
      this.loraResizeSpectrumPicked = null;
    },
  };
})();
