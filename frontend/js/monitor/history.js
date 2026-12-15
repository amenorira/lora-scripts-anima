/* 历史列表、筛选及运行详情加载；由 monitor-core.js 装配，沿用同一份监控状态。 */
window.monitorHistoryMixin = {
  // ── History ────────────────────────────────────────────
  startHistoryRefresh() {
    this.stopHistoryRefresh();
    this._historyTimer = setInterval(() => {
      if (this.currentRoute === 'history' && !document.hidden && !this.historyLoading && !this.historyDeleting) this.loadHistory(true);
    }, 15000);
    this._historyClockTimer = setInterval(() => {
      if (this.currentRoute === 'history' && !document.hidden && this.runningTask && this._isActiveState?.(this.runningTask.status)) {
        this._patchRunningHistoryCard?.();
      }
    }, 1000);
  },

  stopHistoryRefresh() {
    if (this._historyTimer) clearInterval(this._historyTimer);
    this._historyTimer = null;
    if (this._historyClockTimer) clearInterval(this._historyClockTimer);
    this._historyClockTimer = null;
  },

  clearHistoryFilters() {
    this.historySearch = '';
    this.historyFilter = 'all';
    this.historyPage = 1;
    this.renderHistory();
    document.querySelector('.hist-search')?.focus({ preventScroll: true });
  },

  get historyPageCount() {
    return Math.max(1, Math.ceil(this.historyFilteredCount / this.historyPageSize));
  },

  historyCountText() {
    const total = this.historyItems.length;
    const matched = this.historyFilteredCount;
    if (this.historyPageCount === 1) {
      const key = matched === total ? 'historyTotal' : 'historyCountSimple';
      return window.formatMessage(this.t('monitor.' + key), { shown: matched, total });
    }
    const start = (this.historyPage - 1) * this.historyPageSize + 1;
    const end = Math.min(this.historyPage * this.historyPageSize, matched);
    const shown = start === end ? start : start + '–' + end;
    const key = matched === total ? 'historyRange' : 'historyCount';
    return window.formatMessage(this.t('monitor.' + key), { shown, matched, total });
  },

  setHistoryPage(page) {
    this.historyPage = Math.max(1, Math.min(this.historyPageCount, page));
    this.renderHistory();
    document.querySelector('.hist-toolbar')?.scrollIntoView({ block: 'start' });
    // 焦点落在页码范围，避免再次按回车直接打开配置或触发卡片操作。
    document.querySelector('.hist-results > span')?.focus({ preventScroll: true });
  },

  refreshHistory() {
    if (this.historyLoading) return;
    this._showRefreshFeedback('history');
    return this.loadHistory(false, true);
  },

  async loadHistory(background = false, manual = false) {
    if (background && (this.configSnapshotOpen || this.showConfirmModal || this.historyDeleting || this.historyReuseBusy)) return;
    if (this._historyLoaded && (this._historyRenderLocale !== this.locale || this._historyRenderLocaleRevision !== this.localeRevision)) this.renderHistory();
    const seq = ++this._historyRequestSeq;
    if (!background) this._historyProgressPending = true;
    this.historyLoading = true;
    this.historyRefreshing = manual;
    this.historyError = '';
    try {
      const historyUrl = '/api/monitor/history' + (manual ? '?refresh=true' : '');
      const r = await fetch(window.animaUrl(historyUrl));
      const d = await r.json();
      if (seq !== this._historyRequestSeq) return;
      if (d.status !== 'success') throw new Error(d.message || this.t('monitor.historyLoadError'));
      const running = d.data.running || null;
      const items = d.data.history || [];
      const itemsChanged = !this._historyLoaded || JSON.stringify(items) !== JSON.stringify(this.historyItems);
      const runningChanged = !this._historyLoaded || JSON.stringify(running) !== JSON.stringify(this.runningTask);
      if (itemsChanged || runningChanged) {
        this.runningTask = running;
        this.historyItems = items;
        this._historyLoaded = true;
        if (itemsChanged) this.renderHistory();
        else this.renderRunningHistoryCard?.();
      }
    } catch(e) {
      if (seq === this._historyRequestSeq) this.historyError = e.message || this.t('monitor.historyLoadError');
    } finally {
      if (seq === this._historyRequestSeq) {
        this.historyLoading = false;
        this.historyRefreshing = false;
        if (this._historyProgressPending) {
          this._historyProgressPending = false;
          if (!this.currentRoute || this.currentRoute === 'history') this.finishProgress();
        }
      }
    }
  },

  get filteredHistoryItems() {
    const q = this.historySearch.trim();
    const filter = this.historyFilter;
    if (!q && filter === 'all') return this.historyItems;
    const match = window.createTextMatcher(q);
    return this.historyItems.filter(h => {
      if (filter !== 'all' && (h.status || 'unknown') !== filter) return false;
      if (!q) return true;
      return match([h.name, h.model, h.dataset, h.time, h.artifact_dir, h.profile_label, h.network, h.optimizer].join(' '));
    });
  },

  deleteHistoryRun(runDir) {
    if (!runDir || this.historyDeleting) return;
    const record = this.historyItems.find(item => item.run_dir === runDir);
    const identity = record ? [record.name, record.time].filter(Boolean).join(' · ') : runDir;
    this.openConfirm({
      title: this.t('monitor.confirmDeleteRunTitle'), context: identity,
      message: this.t('monitor.confirmDeleteRun'), tone: 'danger',
      actionLabel: this.t('monitor.confirmDeleteRunAction'),
      onConfirm: () => this._deleteHistoryRun(runDir),
    });
  },

  async _deleteHistoryRun(runDir) {
    if (this.historyDeleting) return;
    this.historyDeleting = runDir;
    try {
      this.startProgress();
      const r = await fetch(window.animaUrl('/api/monitor/history/delete'), {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_dir: runDir })
      });
      const j = await r.json();
      if (j.status === 'success') {
        this.toast(this.t('monitor.runDeleted'), 'success');
      } else {
        this.toast(this.localizeApiError(j, 'monitor.deleteFailed'), 'error', { details: this.apiErrorDetails(j) });
      }
    } catch(e) {
      this.toast(this.t('monitor.deleteFailed'), 'error');
    } finally {
      await this.loadHistory();
      this.historyDeleting = '';
      this.finishProgress();
    }
  },

  // ── Run Detail (查看历史训练) ─────────────────────────
  _runDetailAbort: null,

  _abortRunDetailFetch() {
    if (this._runDetailAbort) {
      this._runDetailAbort.abort();
      this._runDetailAbort = null;
    }
  },

  async viewRunDetail(runDir, fromRoute = false, tab = 'overview') {
    /** 查看指定历史训练的详情（图表 + 日志 + 配置） */
    if (!fromRoute) {
      this.navigate('monitor-dashboard', { run: runDir });
      return;
    }
    this._invalidatePreviewRequest();
    const seq = ++this._runDetailRequestSeq;
    this._abortRunDetailFetch();
    this._logSliceRequestSeq++;
    this._resetLogPage();
    this.logFullQuery = '';
    this.logFullMatchIdx = -1;
    this.logFullLoading = false;
    this._logFullSourceKey = 'run:' + runDir;
    this.selectedRunDir = runDir;
    this.runDetailData = null;
    this.lossDataVersion++;
    this.trainParams = [];
    this.trainParamsVersion++;
    this.previews = [];
    this.resetSampleBrowser?.();
    this.previewsVersion++;
    this.runDetailLoading = true;
    this.runDetailError = '';
    this._resetOutputFilesForRun(runDir);
    this._resetDatasetDiagForRun?.('run:' + runDir);
    this.monitorTab = ['overview', 'logs', 'samples', 'outputs', 'dataset'].includes(tab) ? tab : 'overview';
    this.monitorParamQuery = '';
    this._shellBuilt = false;
    this._forceLogRebuild = true;
    this.pageTitle = this.t('monitor.historyDetail');
    document.title = this.pageTitle + ' | lora-scripts-anima';
    // 等待 DOM 就绪后拉取数据
    await this.$nextTick();
    if (seq !== this._runDetailRequestSeq || this.selectedRunDir !== runDir) return;
    await this._fetchRunDetail(runDir);
  },

  async _fetchRunDetail(runDir) {
    if (!runDir || this.selectedRunDir !== runDir) return;
    const requestSeq = ++this._runDetailRequestSeq;
    this._abortRunDetailFetch();
    const previewSnapshotSeq = this._previewSnapshotSeq;
    const isCurrent = () => requestSeq === this._runDetailRequestSeq && this.selectedRunDir === runDir;
    const hadError = !!this.runDetailError;
    this.runDetailError = '';
    this.runDetailLoading = true;
    if (hadError) this.renderDashboard();
    const controller = new AbortController();
    this._runDetailAbort = controller;
    let timedOut = false;
    const timeout = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, 30000);
    try {
      this.startProgress();
      const runDetailUrl = '/api/monitor/run-detail?run_dir=' + encodeURIComponent(runDir);
      const r = await fetch(window.animaUrl(runDetailUrl), { signal: controller.signal });
      if (r.ok === false) throw new Error('HTTP ' + r.status);
      const j = await r.json();
      if (!isCurrent()) return;
      if (j.status === 'success' && j.data) {
        this.runDetailData = j.data;
        this._applyOutputCount(runDir, j.data.output_count);
        this.runDetailData.perf_samples = this._mergeMonitorPerfSamples([], this._parseMonitorPerfLogs(j.data.log_lines));
        this.lossDataVersion++;
        this.trainParams = j.data.train_params || [];
        this.trainParamsVersion++;
        if (!this._applyPreviewSnapshot(j.data.previews, previewSnapshotSeq)) {
          this.runDetailData.previews = this.previews;
        }
        this._applyMonitorLogSnapshot(j.data.log_lines, j.data.log_total, false, j.data);
        this._forceLogRebuild = true;
        // 默认完整日志：末页 + 跟随（历史停在末尾；工具栏可翻页浏览全部）
        this.logFullLoading = false;
        this.logAutoScroll = true;
        this._logAtBottom = true;
      } else {
        this.runDetailError = this.localizeApiError(j, 'monitor.loadRunFailed');
        this.toast(this.runDetailError, 'error', { details: this.apiErrorDetails(j) });
      }
    } catch (e) {
      if (!isCurrent()) return;
      if (!timedOut && (e?.name === 'AbortError' || controller.signal.aborted)) return;
      this.runDetailError = this.t('monitor.runDetailError');
    } finally {
      clearTimeout(timeout);
      if (requestSeq === this._runDetailRequestSeq) this._runDetailAbort = null;
      if (isCurrent()) {
        this.runDetailLoading = false;
        this.finishProgress();
        this.renderDashboard();
      }
    }
  },

  resetRunDetailState() {
    /** 清除历史运行详情及其派生缓存，防止返回实时监控后继续显示历史数据。 */
    this._invalidatePreviewRequest();
    this._runDetailRequestSeq++;
    this._abortRunDetailFetch();
    this._logSliceRequestSeq++;
    this._resetLogPage();
    this.selectedRunDir = null;
    this.runDetailData = null;
    this.runDetailLoading = false;
    this.runDetailError = '';
    this.lossDataVersion++;
    this.trainParams = [];
    this.trainParamsVersion++;
    this.monitorParamQuery = '';
    this.previews = [];
    this.resetSampleBrowser?.();
    this.previewsVersion++;
    this.previewStep = 0;
    this._resetOutputFilesForRun('');
    this._resetDatasetDiagForRun?.('');
    this.logFullQuery = '';
    this.logFullMatchIdx = -1;
    this.logFullLoading = false;
    this._shellBuilt = false;
    this._forceLogRebuild = true;
    this._logFullLoaded = false;
    this._logFullNeedsResync = false;
    this._logFullSlide = false;
    this._logFullSourceKey = '';
  },
};
