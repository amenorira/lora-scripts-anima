/* Analysis cache, simulated ranks and layer selection. */
(function () {
  window.loraResizeSimulationMixin = {
    loraResizeSetAnalysis(analysis) {
      if (analysis && !this._loraResizeMatchesCurrentModel(analysis)) return false;
      this.loraResizeAnalysis = analysis;
      this._loraResizeSimCacheKey = '';
      this._loraResizeSweepCacheKey = '';
      this._loraResizeFilterCacheKey = '';
      this._loraResizeDistHtmlCache = '';
      this._loraResizeDistCacheSig = '';
      this._loraResizePresetCache = null;
      this.loraResizeSpectrumPicked = null;
      if (analysis?.layers?.length && !analysis.layers.some(l => l.name === this.loraResizeSelectedLayerName)) {
        this.loraResizeSelectedLayerName = analysis.layers[0].name;
      }
      return true;
    },

    get loraResizeAnalysisStale() {
      const a = this.loraResizeAnalysis;
      if (!a) return false;
      if (!this._loraResizeMatchesCurrentModel(a)) return true;
      const s = this.loraResizeSettings;
      const method = s.svd_method || 'qr';
      if ((a.svd_method || 'qr') !== method) return true;
      // Exact QR SVD produces identical spectra on CPU and CUDA; only merged/lowrank depends on niter/device.
      if (method === 'merged') {
        const curNiter = Math.max(0, Math.round(Number(s.svd_lowrank_niter ?? 2)));
        if (Number(a.svd_lowrank_niter ?? 2) !== curNiter) return true;
        if (a.device && s.device && a.device !== s.device) return true;
      }
      return false;
    },

    get loraResizeSimulation() {
      if (!this.loraResizeAnalysis || !window.loraResizeMath || !this._loraResizeMatchesCurrentModel(this.loraResizeAnalysis)) return null;
      const s = this.loraResizeSettings;
      const eff = this._loraResizeEffectiveNumericSettings();
      const key = [
        this.loraResizeAnalysis.analysis_id,
        s.dynamic_method,
        eff.new_rank,
        eff.new_conv_rank,
        eff.dynamic_param,
        s.save_precision,
      ].join('|');
      if (key === this._loraResizeSimCacheKey) return this._loraResizeSimCacheVal;
      const val = window.loraResizeMath.simulateModel(this.loraResizeAnalysis, { ...s, ...eff });
      this._loraResizeSimCacheKey = key;
      this._loraResizeSimCacheVal = val;
      return val;
    },

    get loraResizeTradeoffSweep() {
      if (!this.loraResizeAnalysis || !window.loraResizeMath) return null;
      const s = this.loraResizeSettings;
      const eff = this._loraResizeEffectiveNumericSettings();
      const method = s.dynamic_method || 'fixed';
      const extKey = method === 'sv_fro' && eff.dynamic_param < 0.85
        ? 'ext:' + Math.floor(eff.dynamic_param * 20)
        : method === 'sv_ratio' && eff.dynamic_param > 30
          ? 'ext:' + Math.ceil(eff.dynamic_param / 5)
          : method === 'fixed' && eff.new_rank > (this.loraResizeAnalysis.max_old_rank || 1)
            ? 'cap:' + eff.new_rank
            : 'std';
      const key = [
        this.loraResizeAnalysis.analysis_id,
        method,
        method === 'fixed' ? 'fixed' : eff.new_rank,
        eff.new_conv_rank,
        s.save_precision,
        extKey,
      ].join('|');
      if (key === this._loraResizeSweepCacheKey) return this._loraResizeSweepCacheVal;
      const val = window.loraResizeMath.computeTradeoffSweep(this.loraResizeAnalysis, { ...s, ...eff });
      this._loraResizeSweepCacheKey = key;
      this._loraResizeSweepCacheVal = val;
      return val;
    },

    get loraResizeTradeoffMarker() {
      const sweep = this.loraResizeTradeoffSweep;
      if (!sweep || !window.loraResizeCharts) {
        return { pct: 0, flipped: false, label: '—', values: ['—', '—', '—', '—'] };
      }
      const eff = this._loraResizeEffectiveNumericSettings();
      const curX = sweep.method === 'fixed' ? eff.new_rank : eff.dynamic_param;
      return window.loraResizeCharts.getTradeoffMarker(sweep, curX, this.loraResizeSimulation);
    },

    get loraResizeVerdict() {
      const sim = this.loraResizeSimulation;
      const sweep = this.loraResizeTradeoffSweep;
      if (!sim) return null;
      const avgFro = sim.avgFroRetained;
      const minFro = sim.minFroRetained;
      const red = sim.sizeReductionPercent;
      const rec = sweep?.recommended || null;
      let tone = 'ok';
      let titleKey = 'verdictGood';
      if (avgFro === null || (minFro !== null && minFro < 0.85) || (avgFro !== null && avgFro < 0.90)) {
        tone = 'danger';
        titleKey = 'verdictRisk';
      } else if ((minFro !== null && minFro < 0.92) || sim.cappedCount > 0 || red < 0) {
        tone = 'warn';
        titleKey = red < 0 ? 'verdictLarger' : 'verdictWarn';
      }
      const sourceIsFp32 = sim.sourcePrecision === 'float' || sim.sourcePrecision === 'fp32';
      const targetIsFp32 = sim.precision === 'float' || sim.precision === 'fp32';
      const showPrecisionTip = targetIsFp32 && (sourceIsFp32 || !this.loraResizeSettings.save_precision);
      const detail = this.loraResizeT('verdictSummary')
        .replace('{from}', this.formatBytes(sim.sourceSizeBytes))
        .replace('{to}', this.formatBytes(sim.estimatedSizeBytes))
        .replace('{delta}', (red >= 0 ? '-' : '+') + Math.abs(red).toFixed(1) + '%')
        .replace('{fro}', this.loraResizeFormatPct(avgFro, 1))
        .replace('{minFro}', this.loraResizeFormatPct(minFro, 1));
      return { tone, title: this.loraResizeT(titleKey), detail, showPrecisionTip, recommended: rec };
    },

    get loraResizeSizeSegments() {
      const sim = this.loraResizeSimulation;
      if (!sim || !(sim.sourceSizeBytes > 0)) return null;
      const base = Math.max(sim.sourceSizeBytes, sim.estimatedSizeBytes, 1);
      const retainedPct = Math.max(2, Math.min(100, (sim.estimatedSizeBytes / base) * 100));
      const shrunk = sim.estimatedSizeBytes < sim.sourceSizeBytes;
      const precSavedBytes = shrunk ? sim.precisionSavedBytes : 0;
      const rankSavedBytes = shrunk ? sim.rankSavedBytes : 0;
      const precSavedPct = shrunk ? Math.max(0, Math.min(100 - retainedPct, (precSavedBytes / base) * 100)) : 0;
      const rankSavedPct = shrunk ? Math.max(0, Math.min(100 - retainedPct - precSavedPct, (rankSavedBytes / base) * 100)) : 0;
      return {
        retainedPct: Number(retainedPct.toFixed(2)),
        precSavedPct: Number(precSavedPct.toFixed(2)),
        rankSavedPct: Number(rankSavedPct.toFixed(2)),
        retainedBytes: sim.estimatedSizeBytes,
        precSavedBytes,
        rankSavedBytes,
        sourceBytes: sim.sourceSizeBytes,
        grown: sim.estimatedSizeBytes > sim.sourceSizeBytes,
      };
    },

    get loraResizeFilteredLayers() {
      const sim = this.loraResizeSimulation;
      if (!sim?.perLayer?.length) return [];
      const key = [
        this._loraResizeSimCacheKey,
        this.loraResizeLayerSearch,
        this.loraResizeLayerGroup,
        this.loraResizeLayerSort,
        this.loraResizeLayerSortDir,
      ].join('|');
      if (key === this._loraResizeFilterCacheKey) return this._loraResizeFilterCacheVal;
      const q = this.loraResizeLayerSearch?.trim();
      const match = window.createTextMatcher(q);
      const grp = this.loraResizeLayerGroup;
      const filtered = sim.perLayer.filter(l => {
        if (grp !== 'all' && l.moduleGroup !== grp) return false;
        return !q || match(l.name + ' ' + l.shortName);
      });
      const sortKey = this.loraResizeLayerSort;
      const dir = this.loraResizeLayerSortDir === 'desc' ? -1 : 1;
      filtered.sort((a, b) => {
        if (sortKey === 'name') return a.shortName.localeCompare(b.shortName) * dir;
        if (sortKey === 'group') return a.moduleGroup.localeCompare(b.moduleGroup) * dir || a.index - b.index;
        if (sortKey === 'oldRank') return (a.oldRank - b.oldRank) * dir || a.index - b.index;
        if (sortKey === 'newRank') return (a.newRank - b.newRank) * dir || a.index - b.index;
        if (sortKey === 'fro') return ((a.froRetained ?? -1) - (b.froRetained ?? -1)) * dir || a.index - b.index;
        if (sortKey === 'bytes') return (a.newBytes - b.newBytes) * dir || a.index - b.index;
        return (a.index - b.index) * dir;
      });
      this._loraResizeFilterCacheKey = key;
      this._loraResizeFilterCacheVal = filtered;
      return filtered;
    },

    get loraResizeSelectedLayer() {
      const sim = this.loraResizeSimulation;
      if (!sim?.perLayer?.length) return null;
      return (this.loraResizeSelectedLayerName && sim.layerByName?.get(this.loraResizeSelectedLayerName))
        || sim.perLayer[0];
    },

    get loraResizeSpectrumData() {
      const layer = this.loraResizeSelectedLayer;
      if (!layer || !window.loraResizeCharts) return null;
      return window.loraResizeCharts.buildSpectrumData(layer, this.loraResizeSpectrumLog);
    },

    loraResizeSortedDistLayers() {
      const sim = this.loraResizeSimulation;
      if (!sim?.perLayer?.length) return [];
      const list = [...sim.perLayer];
      const mode = this.loraResizeDistSort;
      if (mode === 'group') {
        const orderList = window.loraResizeMath?.MODULE_GROUP_ORDER || ['self_attn', 'cross_attn', 'mlp', 'conv', 'te', 'other'];
        const order = Object.fromEntries(orderList.map((g, i) => [g, i]));
        list.sort((a, b) => (order[a.moduleGroup] ?? 9) - (order[b.moduleGroup] ?? 9) || a.index - b.index);
      } else if (mode === 'rank_asc') {
        list.sort((a, b) => a.newRank - b.newRank || a.index - b.index);
      } else if (mode === 'fro_asc') {
        list.sort((a, b) => (a.froRetained ?? -1) - (b.froRetained ?? -1) || a.index - b.index);
      }
      return list;
    },
  };
})();
