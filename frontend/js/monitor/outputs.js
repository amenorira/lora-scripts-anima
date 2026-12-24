/* 输出文件加载、筛选、排序与下载；由 monitor-core.js 装配，沿用同一份监控状态。 */
window.monitorOutputsMixin = {
  outputRefreshFeedback: false, _outputRefreshFeedbackTimer: null,
  outputCanReveal: false,
  outputFilesDeleting: false,
  _outputFilesAbort: null,

  _abortOutputFilesFetch() {
    if (this._outputFilesAbort) {
      this._outputFilesAbort.abort();
      this._outputFilesAbort = null;
    }
  },

  _resetOutputFilesForRun(runDir) {
    if (this._outputRefreshFeedbackTimer) clearTimeout(this._outputRefreshFeedbackTimer);
    this._outputRefreshFeedbackTimer = null;
    this.outputRefreshFeedback = false;
    this._outputFilesRequestSeq++;
    this._abortOutputFilesFetch();
    this._outputFilesRunDir = runDir || '';
    this.outputFiles = [];
    this.outputCanReveal = false;
    this.outputFilesDeleting = false;
    this.outputFilesVersion++;
    this.outputFilesSelected = {};
    this.outputFilesError = '';
    this.outputFilesLoading = false;
    this._outputFilesLoaded = false;
    this._outputFilesKnownCount = 0;
    this._outputFilesNeedsRefresh = false;
  },

  _applyOutputCount(runDir, count) {
    if (this._outputFilesRunDir !== runDir) this._resetOutputFilesForRun(runDir);
    if (Number.isInteger(count) && count >= 0 && count !== this._outputFilesKnownCount) {
      this._outputFilesKnownCount = count;
      this._outputCountVersion++;
      this._outputFilesNeedsRefresh = true;
    }
  },

  // ── Output Files ──────────────────────────────────────
  refreshOutputFiles() {
    const runDir = this.currentOutputRunDir;
    if (!runDir || this.outputFilesLoading) return;
    if (this._outputFilesRunDir !== runDir) this._resetOutputFilesForRun(runDir);
    // As with sample refresh, keep fast local requests visibly responsive
    // without delaying their results or subsequent refreshes.
    this._showRefreshFeedback('output');
    return this.loadOutputFiles();
  },

  async loadOutputFiles() {
    const runDir = this.currentOutputRunDir;
    if (!runDir) {
      this._outputFilesRequestSeq++;
      this._abortOutputFilesFetch();
      this.outputFiles = [];
      this.outputFilesSelected = {};
      this.outputFilesLoading = false;
      this.outputFilesError = 'noRun';
      return;
    }
    if (this._outputFilesRunDir !== runDir) this._resetOutputFilesForRun(runDir);
    if (this.outputFilesLoading) {
      this._outputFilesNeedsRefresh = true;
      return;
    }
    this._outputFilesNeedsRefresh = false;
    const requestSeq = ++this._outputFilesRequestSeq;
    this._abortOutputFilesFetch();
    const countVersion = this._outputCountVersion;
    const previousFiles = JSON.stringify(this.outputFiles);
    this.outputFilesLoading = true;
    this.renderDashboard();
    const controller = new AbortController();
    this._outputFilesAbort = controller;
    let timedOut = false;
    const timeout = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, 30000);
    try {
      const outputsUrl = '/api/monitor/outputs?run_dir=' + encodeURIComponent(runDir);
      const r = await fetch(window.animaUrl(outputsUrl), { signal: controller.signal });
      if (r.ok === false) throw new Error('HTTP ' + r.status);
      const j = await r.json();
      if (requestSeq !== this._outputFilesRequestSeq || runDir !== this.currentOutputRunDir) return;
      this._outputFilesLoaded = true;
      if (j.status === 'success') {
        this.outputFiles = j.data || [];
        this.outputCanReveal = j.meta?.can_reveal === true;
        const paths = new Set(this.outputFiles.map(file => file.path));
        this.outputFilesSelected = Object.fromEntries(this.selectedOutputFiles.filter(path => paths.has(path)).map(path => [path, true]));
        if (countVersion === this._outputCountVersion) {
          if (this._outputFilesKnownCount !== this.outputFiles.length) this._outputCountVersion++;
          this._outputFilesKnownCount = this.outputFiles.length;
        }
        else this._outputFilesNeedsRefresh = true;
        this.outputFilesError = '';
        const target = this.currentArtifactData();
        target.artifact_available = true;
        if (j.meta && j.meta.artifact_dir) target.artifact_dir = j.meta.artifact_dir;
      } else {
        this.outputFiles = [];
        this.outputFilesSelected = {};
        this.outputFilesError = (j.data && j.data.artifact_available === false)
          ? 'artifactUnavailable'
          : 'loadFailed';
        if (this.outputFilesError === 'artifactUnavailable') {
          const target = this.currentArtifactData();
          target.artifact_available = false;
          if (j.data && j.data.artifact_dir) target.artifact_dir = j.data.artifact_dir;
        }
      }
    } catch (e) {
      if (requestSeq !== this._outputFilesRequestSeq || runDir !== this.currentOutputRunDir) return;
      if (!timedOut && (e?.name === 'AbortError' || controller.signal.aborted)) return;
      this._outputFilesLoaded = true;
      this.outputFiles = [];
      this.outputFilesSelected = {};
      this.outputFilesError = 'loadFailed';
    } finally {
      clearTimeout(timeout);
      if (requestSeq === this._outputFilesRequestSeq) this._outputFilesAbort = null;
      if (requestSeq === this._outputFilesRequestSeq && runDir === this.currentOutputRunDir) {
        this.outputFilesLoading = false;
        if (JSON.stringify(this.outputFiles) !== previousFiles) this.outputFilesVersion++;
        this.renderDashboard();
      }
    }
  },

  toggleOutputFile(path) {
    if (this.outputFilesSelected[path]) {
      delete this.outputFilesSelected[path];
    } else {
      this.outputFilesSelected[path] = true;
    }
    this.renderDashboard();
  },

  selectAllOutputFiles() {
    this._visibleOutputFiles().forEach(f => { this.outputFilesSelected[f.path] = true; });
    this.renderDashboard();
  },

  deselectAllOutputFiles() {
    this.outputFilesSelected = {};
    this.renderDashboard();
  },

  _renderOutputSelectionToolsHtml(t, {
    selectedCount,
    totalCount,
    selectedBytes,
    hiddenSelected,
    runActive,
    deletableSelectedCount,
    canUseFiles,
  }) {
    let html = '';
    if (selectedCount > 0) {
      html += '<span class="m-output-selection-count" role="status">' + this.esc(t('selected')) + ' <strong>' + selectedCount + '</strong> / ' + totalCount + ', ' + this.esc(this._formatFileSize(selectedBytes));
      if (hiddenSelected > 0) html += '<small>' + this.esc(t('hiddenSelectedOutputs').replace('{n}', hiddenSelected)) + '</small>';
      html += '</span><button type="button" id="outputClearSelection" class="btn btn-sm btn-secondary" @click="deselectAllOutputFiles()">' + this.esc(t('clearSelection')) + '</button>';
      if (!runActive) {
        const deleteDisabled = this.outputFilesLoading || this.outputFilesDeleting || !deletableSelectedCount;
        html += '<button type="button" id="outputDeleteSelected" class="btn btn-sm btn-secondary m-output-delete"' + (deleteDisabled ? ' disabled' : '') + ' @click="deleteSelectedOutputs()" :disabled="outputFilesLoading || outputFilesDeleting || !deletableSelectedOutputFiles.length">' + this.esc(t('deleteSelected')) + '</button>';
      }
    }
    html += '<button type="button" id="outputDownload" class="btn btn-sm btn-primary m-output-download"' + (this.outputFilesLoading || !canUseFiles ? ' disabled' : '') + ' @click="' + (selectedCount ? 'downloadSelectedOutputs()' : 'downloadAllOutputs()') + '" :disabled="outputFilesLoading || ' + (!canUseFiles) + '"><span' + (selectedCount ? ' class="is-hidden"' : '') + '>' + this.esc(t('downloadAll')) + '</span><span' + (!selectedCount ? ' class="is-hidden"' : '') + '>' + this.esc(t('downloadSelected')) + '</span></button>';
    return html;
  },

  _patchOutputSelection(panel, t, freshlyRendered = false) {
    if (!panel) return;
    const toolsEl = panel.querySelector?.('.m-output-selection-tools');
    if (!toolsEl) {
      panel._outputToolsSig = '';
      panel._outputSelectionKey = '';
      return;
    }
    const d = this.currentArtifactData();
    const runDir = this.currentOutputRunDir;
    const artifactUnavailable = !!runDir && (d.artifact_available === false || this.outputFilesError === 'artifactUnavailable');
    const canUseFiles = !!runDir && !artifactUnavailable && this.outputFiles.length > 0;
    const visibleFiles = this._visibleOutputFiles();
    const selectedPaths = this.selectedOutputFiles;
    const selectedCount = selectedPaths.length;
    const selectedBytes = selectedCount > 0 ? this.selectedOutputBytes : 0;
    const deletableSelectedCount = (this.deletableSelectedOutputFiles ?? selectedPaths).length;
    const runActive = this._isOutputRunActive();
    const hiddenSelected = selectedCount - visibleFiles.filter(f => this.outputFilesSelected[f.path]).length;
    const toolsSig = [
      this._shellLocale || '',
      selectedCount,
      this.outputFiles.length,
      selectedBytes,
      hiddenSelected,
      runActive ? 1 : 0,
      deletableSelectedCount,
      this.outputFilesLoading ? 1 : 0,
      this.outputFilesDeleting ? 1 : 0,
      canUseFiles ? 1 : 0,
    ].join(':');
    const selectionKey = selectedPaths.join('\0');
    if (freshlyRendered) {
      panel._outputToolsSig = toolsSig;
      panel._outputSelectionKey = selectionKey;
      return;
    }
    if (panel._outputToolsSig !== toolsSig) {
      panel._outputToolsSig = toolsSig;
      const activeEl = typeof document !== 'undefined' ? document.activeElement : null;
      const activeId = (activeEl && toolsEl.contains?.(activeEl)) ? activeEl.id : '';
      toolsEl.innerHTML = this._renderOutputSelectionToolsHtml(t, {
        selectedCount,
        totalCount: this.outputFiles.length,
        selectedBytes,
        hiddenSelected,
        runActive,
        deletableSelectedCount,
        canUseFiles,
      });
      if (activeId) {
        const target = (typeof document !== 'undefined' && document.getElementById?.(activeId))
          || toolsEl.querySelector?.('#' + activeId);
        if (target && !target.disabled) target.focus?.({ preventScroll: true });
        else panel.querySelector?.('.ui-search input')?.focus?.({ preventScroll: true });
      }
    }
    if (panel._outputSelectionKey !== selectionKey) {
      panel._outputSelectionKey = selectionKey;
      const selectedIds = new Set(selectedPaths.map(path => 'outputSelect-' + encodeURIComponent(path)));
      panel.querySelectorAll?.('.output-item')?.forEach?.(item => {
        const checkbox = item.querySelector?.('input[type="checkbox"]');
        if (!checkbox || !checkbox.id?.startsWith('outputSelect-')) return;
        const isSelected = selectedIds.has(checkbox.id);
        item.classList?.toggle?.('selected', isSelected);
        if (checkbox.checked !== isSelected) checkbox.checked = isSelected;
        if (isSelected) checkbox.setAttribute?.('checked', '');
        else checkbox.removeAttribute?.('checked');
      });
    }
  },

  _isOutputItemDeletable(item) {
    if (!item || item.deletable === false) return false;
    if (item.deletable === true) return true;
    const rel = String(item.path ?? item.rel_path ?? '').trim().replace(/\\/g, '/');
    return rel !== 'task_meta.json';
  },

  get selectedOutputFiles() {
    return Object.keys(this.outputFilesSelected).filter(k => this.outputFilesSelected[k]);
  },

  get selectedOutputBytes() {
    const selected = this.outputFilesSelected || {};
    return (this.outputFiles || []).reduce((sum, file) => (
      selected[file.path] ? sum + (Number(file.size) || 0) : sum
    ), 0);
  },

  get deletableSelectedOutputFiles() {
    const byPath = new Map((this.outputFiles || []).map(file => [file.path, file]));
    return this.selectedOutputFiles.filter(path => this._isOutputItemDeletable(byPath.get(path) || { path }));
  },

  get deletableSelectedOutputBytes() {
    const selected = this.outputFilesSelected || {};
    return (this.outputFiles || []).reduce((sum, file) => (
      selected[file.path] && this._isOutputItemDeletable(file) ? sum + (Number(file.size) || 0) : sum
    ), 0);
  },

  _normalizeRunPath(value) {
    return String(value || '').trim().replace(/\\/g, '/').replace(/\/+$/, '');
  },

  _isOutputRunActive() {
    if (!this.selectedRunDir) {
      const state = String(this.monitorData?.state || '').toUpperCase();
      return !!this.trainingActive || state === 'RUNNING' || state === 'CREATED';
    }
    const detailState = String(this.runDetailData?.state || '').toUpperCase();
    if (detailState === 'RUNNING' || detailState === 'CREATED') return true;
    if (this.trainingActive && this.monitorData?.run_dir
        && this._normalizeRunPath(this.selectedRunDir) === this._normalizeRunPath(this.monitorData.run_dir)) {
      return true;
    }
    return false;
  },

  deleteSelectedOutputs() {
    const runDir = this.currentOutputRunDir;
    const files = this.deletableSelectedOutputFiles;
    if (!runDir || !files.length || this.outputFilesDeleting || this._isOutputRunActive()) return;
    const sizeText = this._formatFileSize(this.deletableSelectedOutputBytes);
    const runDelete = () => this._performDeleteOutputs(runDir, files);
    return this.openConfirm({
      title: this.t('monitor.deleteOutputsTitle'),
      message: this.t('monitor.deleteOutputsMessage')
        .replace('{count}', String(files.length))
        .replace('{size}', sizeText),
      fields: [{ label: this.t('monitor.deleteOutputsFiles'), items: files }],
      tone: 'danger',
      actionLabel: this.t('monitor.deleteSelected'),
      onConfirm: runDelete,
    });
  },

  async _performDeleteOutputs(runDir, files) {
    if (!runDir || !files.length || this.outputFilesDeleting) return;
    this.outputFilesDeleting = true;
    this.renderDashboard?.();
    try {
      const url = window.animaUrl('/api/monitor/outputs/delete');
      const response = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_dir: runDir, files }),
      });
      const body = await response.json().catch(() => ({}));
      const detailMsg = typeof body.detail === 'string' ? body.detail : '';
      if (response.status === 409) {
        this.toast(this.localizeApiError?.(body, 'monitor.deleteOutputsRunning') || body.message || detailMsg || this.t('monitor.deleteOutputsRunning'), 'error');
        return;
      }
      if (!response.ok || body.status !== 'success') {
        this.toast(this.localizeApiError?.(body, 'monitor.deleteOutputsFailed') || body.message || detailMsg || this.t('monitor.deleteOutputsFailed'), 'error');
        return;
      }
      const data = body.data && typeof body.data === 'object' ? body.data : body;
      const deletedList = Array.isArray(data.deleted) ? data.deleted : files;
      const deletedCount = deletedList.length;
      const freedBytes = Number(data.freed_bytes) || 0;
      const errors = Array.isArray(data.errors) ? data.errors : [];
      const nextSelected = { ...this.outputFilesSelected };
      deletedList.forEach(p => { delete nextSelected[p]; });
      this.outputFilesSelected = nextSelected;
      const msg = this.t('monitor.deleteOutputsDone')
        .replace('{count}', String(deletedCount))
        .replace('{size}', this._formatFileSize(freedBytes));
      if (errors.length) {
        const details = errors.map(err => {
          if (typeof err === 'string') return err;
          const target = err?.file || err?.path;
          return target ? `${target}: ${err.error || err.message || ''}` : JSON.stringify(err);
        }).join('\n');
        this.toast(msg, 'warning', { details });
      } else {
        this.toast(msg, 'success');
      }
      await this.loadOutputFiles();
    } catch (_) {
      this.toast(this.t('monitor.deleteOutputsFailed'), 'error');
    } finally {
      this.outputFilesDeleting = false;
      this.renderDashboard?.();
    }
  },

  // 首屏详情与产物事件直接更新总数，列表保持按需加载；0 是有效结果。
  get outputTabCount() {
    return this._outputFilesRunDir === this.currentOutputRunDir && this.currentArtifactData().artifact_available !== false
      ? this._outputFilesKnownCount : 0;
  },

  _hasOutputStates() {
    return (this.outputFiles || []).some(file => file.category === 'state');
  },

  _visibleOutputFiles() {
    const match = window.createTextMatcher(this.outputSearch);
    const hasStates = this._hasOutputStates();
    const filter = (this.outputFilter === 'states' && !hasStates) ? 'all' : (this.outputFilter || 'all');
    return (this.outputFiles || []).filter(file => {
      const cat = file.category;
      if (filter === 'models' && cat !== 'model') return false;
      if (filter === 'states' && cat !== 'state') return false;
      if (filter === 'others' && (cat === 'model' || cat === 'state')) return false;
      return match(file.name);
    });
  },

  _sortedOutputs() {
    const files = this._visibleOutputFiles();
    const models = files.filter(f => f.category === 'model');
    const states = files.filter(f => f.category === 'state');
    const others = files.filter(f => f.category !== 'model' && f.category !== 'state');
    const sortFiles = (items, key, direction) => items.slice().sort((a, b) => {
      const dir = direction === 'desc' ? -1 : 1;
      let va, vb;
      if (key === 'loss') {
        if (a.ckpt_loss == null || b.ckpt_loss == null) return (a.ckpt_loss == null ? 1 : 0) - (b.ckpt_loss == null ? 1 : 0);
        va = (a.ckpt_loss == null) ? Infinity : a.ckpt_loss;
        vb = (b.ckpt_loss == null) ? Infinity : b.ckpt_loss;
      } else if (key === 'step') {
        // Keep step and epoch on separate scales. Known steps come first in either direction.
        for (const field of ['ckpt_step', 'ckpt_epoch']) {
          va = a[field]; vb = b[field];
          if (va == null && vb == null) continue;
          if (va == null) return 1;
          if (vb == null) return -1;
          return (va - vb) * dir;
        }
        return 0;
      } else if (key === 'time') {
        va = a.mtime || 0; vb = b.mtime || 0;
      } else if (key === 'size') {
        va = a.size || 0; vb = b.size || 0;
      } else if (key === 'type') {
        va = (a.category || (a.name || '').split('.').pop() || '').toLowerCase();
        vb = (b.category || (b.name || '').split('.').pop() || '').toLowerCase();
        if (va < vb) return -dir;
        if (va > vb) return dir;
        return 0;
      } else {
        va = (a.name || '').toLowerCase(); vb = (b.name || '').toLowerCase();
        if (va < vb) return -dir;
        if (va > vb) return dir;
        return 0;
      }
      return (va - vb) * dir;
    });
    return {
      models: sortFiles(models, this.outputModelSortKey || 'loss', this.outputModelSortDir || 'asc'),
      states: sortFiles(states, this.outputStateSortKey || 'time', this.outputStateSortDir || 'desc'),
      others: sortFiles(others, this.outputOtherSortKey || 'time', this.outputOtherSortDir || 'desc'),
    };
  },

  setOutputSort(group, key) {
    const keyField = group === 'models' ? 'outputModelSortKey' : (group === 'states' ? 'outputStateSortKey' : 'outputOtherSortKey');
    const dirField = group === 'models' ? 'outputModelSortDir' : (group === 'states' ? 'outputStateSortDir' : 'outputOtherSortDir');
    if (this[keyField] === key) {
      this[dirField] = this[dirField] === 'asc' ? 'desc' : 'asc';
    } else {
      this[keyField] = key;
      this[dirField] = (key === 'loss' || key === 'name' || key === 'type') ? 'asc' : 'desc';
    }
    this.renderDashboard();
  },

  setOutputFilter(filter) {
    if (!['all', 'models', 'states', 'others'].includes(filter)) return;
    this.outputFilter = filter;
    this.renderDashboard();
  },

  resumeFromOutputState(relPath, step = null) {
    if (!this.selectedRunDir || !relPath || this.historyReuseBusy) return;
    const baseDir = String(this.currentArtifactData()?.artifact_dir || '').replace(/[\\/]+$/, '');
    const sep = baseDir.includes('\\') ? '\\' : '/';
    const cleanRel = String(relPath).replace(/^[\\/]+/, '').replace(/[\\/]/g, sep);
    const fullPath = baseDir ? baseDir + sep + cleanRel : cleanRel;
    return this.reuseConfig(this.selectedRunDir, null, fullPath, step == null ? null : Number(step));
  },

  setOutputSearch(value) {
    this.outputSearch = String(value || '');
    this.renderDashboard();
  },

  clearOutputFilters() {
    this.outputSearch = '';
    this.outputFilter = 'all';
    this.renderDashboard();
  },

  // 用隐藏 iframe 触发下载：附件直接走浏览器下载，错误响应则捕获 JSON 提示用户
  _triggerDownload(url, options = {}) {
    window.triggerSafeDownload(url, {
      frameId: options.frameId || 'anima-output-download-frame',
      isCurrent: options.isCurrent,
      onError: options.onError || (result => {
        this.toast(this.localizeApiError(result, 'common.requestFailed'), 'error', {
          details: this.apiErrorDetails(result),
        });
      }),
    });
  },

  async downloadSelectedOutputs() {
    const runDir = this.currentOutputRunDir;
    if (!runDir) return;
    const selected = this.selectedOutputFiles;
    if (selected.length === 1) { this.downloadSingleOutput(selected[0]); return; }
    if (!selected.length) {
      this.toast(this.t('monitor.selectFilesFirst'));
      return;
    }
    const query = new URLSearchParams({run_dir: runDir});
    selected.forEach(path => query.append('path', path));
    this.toast(this.t('monitor.preparingDownload'));
    this._triggerDownload('/api/monitor/outputs/download?' + query);
  },

  async downloadAllOutputs() {
    const runDir = this.currentOutputRunDir;
    if (!runDir) return;
    this.toast(this.t('monitor.preparingDownload'));
    this._triggerDownload('/api/monitor/outputs/download?run_dir=' + encodeURIComponent(runDir));
  },

  async revealOutputFile(path) {
    const runDir = this.currentOutputRunDir;
    if (!this.outputCanReveal || !runDir || !path) return;
    try {
      const query = new URLSearchParams({run_dir: runDir, path});
      const revealUrl = '/api/monitor/outputs/reveal?' + query;
      const response = await fetch(window.animaUrl(revealUrl), {method: 'POST'});
      const result = await response.json();
      if (!response.ok || result.status !== 'success') this.toast(this.localizeApiError(result, 'errors.monitorRevealFailed'), 'error');
    } catch {
      this.toast(this.t('errors.monitorRevealFailed'), 'error');
    }
  },

  downloadSingleOutput(path) {
    if (!path) return;
    const runDir = this.currentOutputRunDir;
    if (!runDir) return;
    const item = (this.outputFiles || []).find(file => file.path === path);
    if (item?.is_dir) {
      this.toast(this.t('monitor.preparingDownload'));
      this._triggerDownload('/api/monitor/outputs/download?run_dir=' + encodeURIComponent(runDir) + '&path=' + encodeURIComponent(path));
      return;
    }
    this._triggerDownload('/api/monitor/outputs/download-file?run_dir=' + encodeURIComponent(runDir) + '&path=' + encodeURIComponent(path));
  },
};
