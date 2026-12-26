/* Parameter constraints, saved settings, presets and target size. */
(function () {
  const NUMERIC_LIMITS = {
    new_rank: { min: 1, max: 256, step: 1 },
    new_conv_rank: { min: 0, max: 256, step: 1 },
    svd_lowrank_niter: { min: 0, max: 10, step: 1 },
  };

  const SELECT_ALLOWED = {
    dynamic_method: ['fixed', 'sv_fro', 'sv_cumulative', 'sv_ratio'],
    save_precision: ['', 'fp16', 'bf16', 'float'],
    svd_method: ['qr', 'merged'],
  };

  window.loraResizeSettingsMixin = {
    _loraResizeNumericLimits(key) {
      return NUMERIC_LIMITS[key];
    },

    _loraResizeRestoreSettings(defaults) {
      let sameDirAsSource = false;
      try {
        const parsed = JSON.parse(localStorage.getItem('anima-lora-resize-settings') || '{}');
        sameDirAsSource = Boolean(parsed && typeof parsed === 'object' && !Array.isArray(parsed) && parsed.same_dir_as_source === true);
      } catch (_) {}
      Object.assign(this.loraResizeSettings, this.loraResizeSettingsDefaults);
      const validDevices = Array.isArray(defaults.devices) && defaults.devices.length
        ? defaults.devices.map(d => String(d.id || ''))
        : ['cuda', 'cpu'];
      const exclude = sameDirAsSource ? ['model', 'output_filename', 'output_dir'] : ['model', 'output_filename'];
      const safeSaved = window.readSavedSettings(
        'anima-lora-resize-settings',
        this.loraResizeSettingsDefaults,
        { enums: { ...SELECT_ALLOWED, device: validDevices }, exclude },
      );
      Object.assign(this.loraResizeSettings, safeSaved);
      const gpuAvailable = defaults.gpu_available ?? defaults.cuda_available;
      if (!gpuAvailable && String(this.loraResizeSettings.device || '').startsWith('cuda')) {
        this.loraResizeSettings.device = 'cpu';
      }
    },

    loraResizeSaveSettings() {
      try {
        const { model, output_dir, output_filename, ...rest } = this.loraResizeSettings;
        const cleanDir = this.loraResizeStripQuotes(output_dir);
        const payload = cleanDir ? { ...rest, output_dir: cleanDir } : rest;
        localStorage.setItem('anima-lora-resize-settings', JSON.stringify(payload));
      } catch (_) {}
    },

    _loraResizeEffectiveNumericSettings() {
      const s = this.loraResizeSettings;
      const c = this.loraResizeParamConstraints(s.dynamic_method);
      const parseIntClamped = (key, fallback) => {
        const raw = s[key];
        const lim = NUMERIC_LIMITS[key];
        if (raw === '' || raw === null || raw === undefined) return fallback;
        const n = Math.round(Number(raw));
        return Number.isFinite(n) ? Math.max(lim.min, Math.min(lim.max, n)) : fallback;
      };
      const rawParam = s.dynamic_param;
      let dynParam = c.defaultVal;
      if (rawParam !== '' && rawParam !== null && rawParam !== undefined) {
        const parsed = Number(rawParam);
        if (Number.isFinite(parsed)) dynParam = Math.max(c.min, Math.min(c.max, parsed));
      }
      return {
        new_rank: parseIntClamped('new_rank', this.loraResizeSettingsDefaults.new_rank),
        new_conv_rank: parseIntClamped('new_conv_rank', 0),
        svd_lowrank_niter: parseIntClamped('svd_lowrank_niter', this.loraResizeSettingsDefaults.svd_lowrank_niter),
        dynamic_param: dynParam,
      };
    },

    loraResizeParamConstraints(method = this.loraResizeSettings.dynamic_method) {
      if (method === 'sv_ratio') return { min: 1.1, max: 50, step: 0.5, defaultVal: 6 };
      if (method === 'sv_cumulative') return { min: 0.5, max: 0.9999, step: 0.005, defaultVal: 0.95 };
      return { min: 0.5, max: 0.9999, step: 0.005, defaultVal: 0.98 };
    },

    loraResizeSetField(key, value, { commit = false, save = true } = {}) {
      if (this.loraResizeRunning || this.loraResizeBusy) return;
      const prevValue = this.loraResizeSettings[key];

      if (key === 'model' || key === 'output_dir') {
        value = this.loraResizeStripQuotes(value);
      } else if (key in NUMERIC_LIMITS) {
        const lim = NUMERIC_LIMITS[key];
        if (value === '' || value === null || value === undefined) {
          if (!commit) {
            this.loraResizeSettings[key] = '';
            return;
          }
          value = key === 'new_conv_rank' ? 0 : this.loraResizeSettingsDefaults[key];
        } else {
          const parsed = Number(value);
          if (!Number.isFinite(parsed)) {
            if (!commit) return;
            value = key === 'new_conv_rank' ? 0 : this.loraResizeSettingsDefaults[key];
          } else {
            const rounded = Math.round(parsed);
            value = commit
              ? Math.max(lim.min, Math.min(lim.max, rounded))
              : Math.min(lim.max, rounded);
          }
        }
      } else if (key === 'dynamic_param') {
        const c = this.loraResizeParamConstraints();
        if (value === '' || value === null || value === undefined) {
          if (!commit) {
            this.loraResizeSettings[key] = '';
            return;
          }
          value = c.defaultVal;
        } else {
          const parsed = Number(value);
          if (!Number.isFinite(parsed)) {
            if (!commit) return;
            value = c.defaultVal;
          } else if (commit) {
            value = Math.max(c.min, Math.min(c.max, Number(parsed.toFixed(4))));
          } else {
            value = parsed > c.max ? c.max : parsed;
          }
        }
      }

      if (Object.is(prevValue, value)) return;
      this._loraResizeUndo[key] = prevValue;
      this.loraResizeSettings[key] = value;

      if (key === 'dynamic_method') {
        const c = this.loraResizeParamConstraints(value);
        const cur = Number(this.loraResizeSettings.dynamic_param);
        if (value === 'sv_ratio' && !(cur >= 1.1)) {
          this.loraResizeSettings.dynamic_param = c.defaultVal;
        } else if ((value === 'sv_fro' || value === 'sv_cumulative') && !(cur > 0 && cur < 1)) {
          this.loraResizeSettings.dynamic_param = c.defaultVal;
        }
        this.loraResizeSpectrumPicked = null;
      }

      if (key === 'model') {
        this._loraResizeResetModelState();
        this.loraResizeScheduleInspect();
      }

      if (save) this.loraResizeSaveSettings();
    },

    loraResizeCommitField(key) {
      if (!(key in NUMERIC_LIMITS) && key !== 'dynamic_param') return;
      this.loraResizeSetField(key, this.loraResizeSettings[key], { commit: true });
    },

    loraResizeSuggestedFilename() {
      const filename = this.loraResizeInspect?.filename
        || String(this.loraResizeSettings.model || '').replace(/\\/g, '/').split('/').pop();
      if (!filename || !window.loraResizeMath) return '';
      const eff = this._loraResizeEffectiveNumericSettings();
      return window.loraResizeMath.buildSuggestedFilename(
        filename,
        { ...this.loraResizeSettings, ...eff },
      );
    },

    loraResizePresetItems() {
      const eff = this._loraResizeEffectiveNumericSettings();
      const analysis = this.loraResizeAnalysis;
      const cacheKey = [
        analysis?.analysis_id || analysis?.path || '',
        analysis?.layers?.length || 0,
        eff.new_rank,
        eff.new_conv_rank,
        this.loraResizeSettings.save_precision || '',
        this.loraResizeSettings.dynamic_method || '',
        this.loraResizeTradeoffSweep?.recommended?.x ?? '',
        this.locale || '',
        this.localeRevision || 0,
      ].join('|');
      if (this._loraResizePresetCache?.key === cacheKey) {
        return this._loraResizePresetCache.items;
      }
      const items = [
        { key: 'mild', label: this.loraResizeT('presetMild'), preview: this.loraResizePresetPreview('mild'), recommended: false },
        { key: 'balanced', label: this.loraResizeT('presetBalanced'), preview: this.loraResizePresetPreview('balanced'), recommended: false },
        { key: 'compact', label: this.loraResizeT('presetCompact'), preview: this.loraResizePresetPreview('compact'), recommended: false },
      ];
      if (analysis && this.loraResizeTradeoffSweep?.recommended) {
        items.push({
          key: 'recommended',
          label: this.loraResizeT('presetRecommended'),
          preview: this.loraResizePresetPreview('recommended'),
          recommended: true,
        });
      }
      this._loraResizePresetCache = { key: cacheKey, items };
      return items;
    },

    loraResizePresetPreview(preset) {
      if (!this.loraResizeAnalysis || !window.loraResizeMath) return '';
      const eff = this._loraResizeEffectiveNumericSettings();
      let simSettings = null;
      if (preset === 'recommended') {
        const rec = this.loraResizeTradeoffSweep?.recommended;
        if (!rec) return '';
        simSettings = this.loraResizeSettings.dynamic_method === 'fixed'
          ? { ...this.loraResizeSettings, ...eff, new_rank: rec.x }
          : { ...this.loraResizeSettings, ...eff, dynamic_param: rec.x };
      } else {
        const param = preset === 'mild' ? 0.99 : preset === 'balanced' ? 0.98 : 0.95;
        simSettings = { ...this.loraResizeSettings, ...eff, dynamic_method: 'sv_fro', dynamic_param: param };
      }
      const sim = window.loraResizeMath.simulateModel(this.loraResizeAnalysis, simSettings, { light: true });
      if (!sim) return '';
      const red = sim.sizeReductionPercent;
      const sign = red >= 0 ? '-' : '+';
      return `${sign}${Math.abs(red).toFixed(0)}% (${this.loraResizeFormatPct(sim.avgFroRetained, 1)})`;
    },

    loraResizeApplyPreset(preset) {
      if (this.loraResizeRunning || this.loraResizeBusy) return;
      if (preset === 'recommended') {
        this.loraResizeApplyRecommended();
        return;
      }
      const targetParam = preset === 'mild' ? 0.99 : preset === 'balanced' ? 0.98 : 0.95;
      this.loraResizeSetField('dynamic_method', 'sv_fro', { commit: true, save: false });
      this.loraResizeSetField('dynamic_param', targetParam, { commit: true, save: false });
      this.loraResizeSaveSettings();
      this.loraResizeSpectrumPicked = null;
    },

    loraResizeApplyRecommended() {
      const rec = this.loraResizeTradeoffSweep?.recommended;
      if (!rec || this.loraResizeRunning || this.loraResizeBusy) return;
      const field = this.loraResizeTradeoffSweep.method === 'fixed' ? 'new_rank' : 'dynamic_param';
      this.loraResizeSetField(field, rec.x, { commit: true });
      this.loraResizeSpectrumPicked = null;
    },

    loraResizeIsPresetActive(preset) {
      const s = this.loraResizeSettings;
      const eff = this._loraResizeEffectiveNumericSettings();
      if (preset === 'recommended') {
        const rec = this.loraResizeTradeoffSweep?.recommended;
        if (!rec) return false;
        const cur = this.loraResizeTradeoffSweep.method === 'fixed' ? eff.new_rank : eff.dynamic_param;
        return Math.abs(cur - rec.x) < 1e-4;
      }
      if (preset === 'mild') return s.dynamic_method === 'sv_fro' && Math.abs(eff.dynamic_param - 0.99) < 1e-5;
      if (preset === 'balanced') return s.dynamic_method === 'sv_fro' && Math.abs(eff.dynamic_param - 0.98) < 1e-5;
      if (preset === 'compact') return s.dynamic_method === 'sv_fro' && Math.abs(eff.dynamic_param - 0.95) < 1e-5;
      return false;
    },

    loraResizeApplyTargetSize() {
      if (!this.loraResizeAnalysis || !window.loraResizeMath || this.loraResizeRunning || this.loraResizeBusy) return;
      const raw = Number(this.loraResizeTargetSizeInput);
      if (!Number.isFinite(raw) || raw <= 0) return;
      const srcBytes = Number(this.loraResizeAnalysis.file_size_bytes) || 0;
      const targetBytes = this.loraResizeTargetSizeUnit === 'pct'
        ? (srcBytes * Math.min(100, raw)) / 100
        : raw * 1024 * 1024;
      const eff = this._loraResizeEffectiveNumericSettings();
      const solved = window.loraResizeMath.findParamForTargetSize(
        this.loraResizeAnalysis,
        { ...this.loraResizeSettings, ...eff },
        targetBytes,
      );
      if (!solved) return;
      this.loraResizeSetField(solved.field, solved.value, { commit: true });
      const msgKey = solved.reached ? 'targetSizeSolved' : 'targetSizeFloor';
      this.toast(
        this.loraResizeT(msgKey)
          .replace('{size}', this.formatBytes(solved.estimatedBytes))
          .replace('{fro}', this.loraResizeFormatPct(solved.avgFro, 1)),
        solved.reached ? 'success' : 'warning',
      );
    },

    loraResizeStepDynamicParam(direction) {
      if (this.loraResizeSettings.dynamic_method === 'fixed') return;
      const c = this.loraResizeParamConstraints();
      const cur = Number(this.loraResizeSettings.dynamic_param);
      const base = Number.isFinite(cur) ? cur : c.defaultVal;
      const next = Math.max(c.min, Math.min(c.max, Number((base + direction * c.step).toFixed(4))));
      this.loraResizeSetField('dynamic_param', next, { commit: true });
    },
  };
})();
