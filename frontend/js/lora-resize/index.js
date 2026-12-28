/* LoRA Resize workspace: rank adjustment, dynamic SVD analysis, and per-layer diagnostics. */
(function () {
  function createLoraResizeDefaults() {
    return {
      model: '',
      output_dir: '',
      output_filename: '',
      save_precision: '',
      dynamic_method: 'sv_fro',
      new_rank: 32,
      dynamic_param: 0.98,
      new_conv_rank: 0,
      svd_method: 'qr',
      svd_lowrank_niter: 2,
      device: 'cuda',
      verbose: false,
    };
  }

  window.loraResizeMixin = {
    loraResizeDefaults: null,
    loraResizeSettings: createLoraResizeDefaults(),
    loraResizeSettingsDefaults: createLoraResizeDefaults(),
    _loraResizeUndo: {},
    _loraResizeFields: {},
    loraResizeTab: 'settings',
    loraResizeInspect: null,
    loraResizeInspecting: false,
    loraResizeInspectError: '',
    loraResizeAnalysis: null,
    loraResizeTask: null,
    loraResizeLogs: [],
    loraResizeLogsOpen: false,
    loraResizeBusy: false,
    loraResizeTargetSizeInput: '',
    loraResizeTargetSizeUnit: 'mb',
    loraResizeDistView: 'rank',
    loraResizeDistSort: 'group',
    loraResizeDistHover: null,
    loraResizeLayerSearch: '',
    loraResizeLayerGroup: 'all',
    loraResizeLayerSort: 'index',
    loraResizeLayerSortDir: 'asc',
    loraResizeSelectedLayerName: '',
    loraResizeSpectrumLog: false,
    loraResizeSpectrumPicked: null,
    loraResizeSplitWidth: 52,
    loraResizeTradeoffDragging: false,
    loraResizeWorkspaceLoading: false,
    loraResizeWorkspaceError: '',
    _loraResizeLoaded: false,
    _loraResizeBuildVersion: 0,
    _loraResizeInitPromise: null,
    _loraResizeModelSeq: 0,
    _loraResizeInspectSeq: 0,
    _loraResizeAnalysisSeq: 0,
    _loraResizeInspectTimer: null,
    _loraResizeTopic: null,
    _loraResizeTimer: null,
    _loraResizeRefreshing: null,
    _loraResizeTaskNeedsSync: false,
    _loraResizeDetailAttempts: 0,
    _loraResizeSimCacheKey: '',
    _loraResizeSimCacheVal: null,
    _loraResizeSweepCacheKey: '',
    _loraResizeSweepCacheVal: null,
    _loraResizeFilterCacheKey: '',
    _loraResizeFilterCacheVal: [],
    _loraResizeDistHtmlCache: '',
    _loraResizeTradeoffRaf: null,
    _loraResizeTradeoffClientX: null,
    _loraResizeTradeoffPlotEl: null,
    _loraResizeTradeoffPlotRect: null,
    _loraResizeTradeoffHoverProgress: null,

    loraResizeT(key, fallback) {
      return this.t('loraResize.' + key, fallback);
    },

    loraResizeFormatPct(ratio, digits = 1) {
      return window.loraResizeMath ? window.loraResizeMath.formatPercent(ratio, digits) : '—';
    },

    async loraResizeRequest(path, body) {
      const url = '/api/lora-resize' + path;
      const opts = body === undefined
        ? {}
        : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
      const response = await fetch(window.animaUrl(url), opts);
      let result = {};
      try { result = await response.json(); } catch (_) {}
      if (!response.ok || result.status !== 'success') {
        const error = new Error(this.localizeApiError(result, 'common.requestFailed'));
        error.status = response.status;
        error.errorCode = result.data?.errorCode || result.data?.error_code || result.error_code || '';
        error.data = result.data && typeof result.data === 'object' ? result.data : {};
        error.saveTo = error.data.save_to || '';
        error.details = this.apiErrorDetails(result);
        throw error;
      }
      return result.data;
    },

    async buildLoraResizeForm(progressToken) {
      const version = ++this._loraResizeBuildVersion;
      const isCurrent = () => this.currentRoute === 'lora-resize' && version === this._loraResizeBuildVersion;
      const host = typeof document !== 'undefined' ? document.getElementById('loraResizeWorkspaceHost') : null;
      const needsMount = !host || host.dataset.mounted !== '1' || !this._loraResizeLoaded;
      if (this.loraResizeWorkspaceLoading !== needsMount) this.loraResizeWorkspaceLoading = needsMount;
      this.loraResizeWorkspaceError = '';
      try {
        if (needsMount) {
          try {
            const template = host && host.dataset.mounted !== '1' && window.fetchWorkspaceTemplate('/anima-ui/templates/lora-resize-workspace.html');
            if (!this._loraResizeLoaded) {
              if (!this._loraResizeInitPromise) {
                this._loraResizeInitPromise = (async () => {
                  const defaults = await this.loraResizeRequest('/defaults');
                  const gpuAvailable = defaults.gpu_available ?? defaults.cuda_available;
                  this.loraResizeDefaults = defaults;
                  this.loraResizeSettingsDefaults = {
                    ...createLoraResizeDefaults(),
                    output_dir: '',
                    output_filename: '',
                    device: defaults.default_device || (gpuAvailable ? 'cuda' : 'cpu'),
                    svd_lowrank_niter: defaults.default_svd_lowrank_niter ?? 2,
                  };
                  this._loraResizeRestoreSettings(defaults);
                  const split = Number(localStorage.getItem('anima-lora-resize-split'));
                  if (Number.isFinite(split) && split >= 30 && split <= 70) this.loraResizeSplitWidth = split;
                  this._loraResizeLoaded = true;
                })().finally(() => { this._loraResizeInitPromise = null; });
              }
              await this._loraResizeInitPromise;
            }
            if (!isCurrent()) return;
            if (template) await window.mountWorkspaceTemplate(host, template, this.t('common.requestFailed'));
          } catch (error) {
            if (isCurrent()) this.loraResizeWorkspaceError = error.message;
            return;
          } finally {
            if (isCurrent()) this.loraResizeWorkspaceLoading = false;
          }
        }
        if (!isCurrent()) return;
        this.loraResizeRenderControls();
        this.realtimeSubscribe('hardware');
        this.renderLoraResizeResourceBar();

        await this._loraResizeRestoreTask(isCurrent);
        if (!isCurrent()) return;

        if (this.loraResizeStripQuotes(this.loraResizeSettings.model) && !this.loraResizeInspect && !this.loraResizeInspecting) {
          void this.loraResizeInspectModel({ quiet: true });
        }
        this.loraResizeSyncTimer();
      } finally {
        if (progressToken !== undefined) this.finishProgress?.(progressToken);
      }
    },

    stopLoraResizeWorkspace() {
      ++this._loraResizeBuildVersion;
      ++this._loraResizeInspectSeq;
      ++this._loraResizeAnalysisSeq;
      this.loraResizeInspecting = false;
      clearTimeout(this._loraResizeInspectTimer);
      this._loraResizeInspectTimer = null;
      if (this.loraResizeTradeoffDragging) this.loraResizeTradeoffPointerUp();
      this._loraResizeTradeoffHoverProgress = null;
      this._loraResizeStopTaskSync();
      if (!['tagger', 'ai-captioning', 'regularization'].includes(this.currentRoute) && !this.currentRoute.startsWith('monitor-')) {
        this.realtimeUnsubscribe('hardware');
      }
    },

    renderLoraResizeResourceBar() {
      this.renderToolResourceBar?.('loraResizeResbar', () => this.renderLoraResizeResourceBar());
    },

    loraResizeSetSplitWidth(pct) {
      const next = Math.max(30, Math.min(70, Math.round(pct)));
      this.loraResizeSplitWidth = next;
      try { localStorage.setItem('anima-lora-resize-split', String(next)); } catch (_) {}
    },
  };

  window.composeAppMixins(window.loraResizeMixin, {
    settings: window.loraResizeSettingsMixin,
    form: window.loraResizeFormMixin,
    model: window.loraResizeModelMixin,
    tasks: window.loraResizeTasksMixin,
    simulation: window.loraResizeSimulationMixin,
    interactions: window.loraResizeInteractionsMixin,
  });
})();
