/* 输出文件加载、筛选、排序、分组选择与下载删除；由 monitor/core.js 装配。 */
window.monitorOutputsMixin = {
  outputRefreshFeedback: false, _outputRefreshFeedbackTimer: null,
  outputCanReveal: false,
  outputFilesDeleting: false,
  _outputFilesAbort: null,
  _outputLastCheckedPath: '',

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
    this._outputLastCheckedPath = '';
    this.outputCollapsedGroups = { samples: true };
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

  refreshOutputFiles() {
    const runDir = this.currentOutputRunDir;
    if (!runDir || this.outputFilesLoading) return;
    if (this._outputFilesRunDir !== runDir) this._resetOutputFilesForRun(runDir);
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
      this._outputFilesLoaded = true;
      this.outputFilesError = 'noRun';
      this.renderDashboard?.();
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
        } else {
          this._outputFilesNeedsRefresh = true;
        }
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

  // ── 分组与勾选 ──────────────────────────────────────────
  _outputGroupOf(file) {
    const cat = file?.category;
    if (cat === 'model') return 'models';
    if (cat === 'state') return 'states';
    if (cat === 'sample') return 'samples';
    return 'others';
  },

  _outputGroupCollapsed(group) {
    if (this.outputFilter !== 'all' || String(this.outputSearch || '').trim()) return false;
    return !!(this.outputCollapsedGroups && this.outputCollapsedGroups[group]);
  },

  toggleOutputGroupCollapsed(group) {
    const prev = this.outputCollapsedGroups || { samples: true };
    this.outputCollapsedGroups = { ...prev, [group]: !prev[group] };
    this.renderDashboard();
  },

  toggleOutputFile(path, event) {
    if (!path) return;
    const nextState = !this.outputFilesSelected[path];
    if (event?.shiftKey && this._outputLastCheckedPath && this._outputLastCheckedPath !== path && typeof document !== 'undefined') {
      const panel = document.querySelector?.('.m-tab-panel[data-tab="outputs"]');
      const ordered = panel
        ? Array.from(panel.querySelectorAll?.('.output-item[data-path]') || []).map(el => el.dataset?.path).filter(Boolean)
        : [];
      const a = ordered.indexOf(this._outputLastCheckedPath);
      const b = ordered.indexOf(path);
      if (a >= 0 && b >= 0) {
        const [start, end] = a < b ? [a, b] : [b, a];
        for (let i = start; i <= end; i++) {
          if (nextState) this.outputFilesSelected[ordered[i]] = true;
          else delete this.outputFilesSelected[ordered[i]];
        }
        this._outputLastCheckedPath = path;
        this.renderDashboard();
        return;
      }
    }
    if (nextState) this.outputFilesSelected[path] = true;
    else delete this.outputFilesSelected[path];
    this._outputLastCheckedPath = path;
    this.renderDashboard();
  },

  toggleOutputGroupSelection(group, checked) {
    const items = this._visibleOutputFiles().filter(f => this._outputGroupOf(f) === group);
    if (!items.length) return;
    const shouldSelect = checked === undefined
      ? !items.every(f => this.outputFilesSelected[f.path])
      : Boolean(checked);
    items.forEach(f => {
      if (shouldSelect) this.outputFilesSelected[f.path] = true;
      else delete this.outputFilesSelected[f.path];
    });
    this.renderDashboard();
  },

  selectOutputPreset(preset) {
    const all = this.outputFiles || [];
    let targets = [];
    if (preset === 'nonBestModels') {
      const models = all.filter(f => f.category === 'model');
      const bestPath = this._bestCheckpointPath ? this._bestCheckpointPath(models) : null;
      if (!bestPath) return;
      targets = models.filter(f => f.ckpt_type !== 'final' && f.path !== bestPath);
    } else if (preset === 'allStates') {
      targets = all.filter(f => f.category === 'state');
    }
    if (!targets.length) return;
    this.outputFilesSelected = Object.fromEntries(targets.map(f => [f.path, true]));
    this.renderDashboard();
  },

  selectAllOutputFiles() {
    this._visibleOutputFiles().forEach(f => { this.outputFilesSelected[f.path] = true; });
    this.renderDashboard();
  },

  deselectAllOutputFiles() {
    this.outputFilesSelected = {};
    this._outputLastCheckedPath = '';
    this.renderDashboard();
  },

  _renderOutputDockHtml(t, {
    selectedCount,
    totalCount,
    selectedBytes,
    hiddenSelected,
    runActive,
    deletableSelectedCount,
    deletableSelectedBytes,
    protectedSelectedCount,
    singleNonDir,
  }) {
    if (!selectedCount) return '';
    let html = '<div class="m-output-dock-info">';
    html += '<span class="m-output-selection-count" role="status">'
      + this.esc(t('selected')) + ' <strong>' + selectedCount + '</strong> / ' + totalCount
      + ' <span class="m-output-dock-bytes">' + this.esc(this._formatFileSize(selectedBytes)) + '</span>';
    if (hiddenSelected > 0) {
      html += '<small>' + this.esc(t('hiddenSelectedOutputs').replace('{n}', hiddenSelected)) + '</small>';
    }
    if (!runActive && protectedSelectedCount > 0) {
      const hint = deletableSelectedCount > 0
        ? t('outputProtectedSkipped').replace('{n}', protectedSelectedCount)
        : t('outputAllProtectedHint');
      html += '<small class="m-output-dock-muted">' + this.esc(hint) + '</small>';
    }
    html += '</span></div><div class="m-output-dock-actions">';
    if (runActive) {
      html += '<span class="m-output-dock-running-hint">' + this.esc(t('outputDeleteRunningHint')) + '</span>';
    } else {
      const deleteDisabled = this.outputFilesLoading || this.outputFilesDeleting || !deletableSelectedCount;
      const deleteLabel = deletableSelectedCount > 0
        ? t('outputDeleteWithSize').replace('{size}', this._formatFileSize(deletableSelectedBytes))
        : t('deleteSelected');
      const deleteTitle = !deletableSelectedCount && protectedSelectedCount > 0 ? t('outputProtectedHint') : '';
      html += '<button type="button" id="outputDeleteSelected" class="btn btn-sm btn-secondary m-output-delete"'
        + (deleteTitle ? ' title="' + this.esc(deleteTitle) + '"' : '')
        + (deleteDisabled ? ' disabled' : '')
        + ' @click="deleteSelectedOutputs()" :disabled="outputFilesLoading || outputFilesDeleting || !deletableSelectedOutputFiles.length">'
        + this.esc(deleteLabel) + '</button>';
    }
    html += '<button type="button" id="outputDownloadSelected" class="btn btn-sm btn-primary"'
      + (this.outputFilesLoading ? ' disabled' : '')
      + ' @click="downloadSelectedOutputs()" :disabled="outputFilesLoading">'
      + this.esc(t('downloadSelected')) + '</button>';
    html += '<button type="button" id="outputClearSelection" class="btn btn-sm btn-secondary" @click="deselectAllOutputFiles()">'
      + this.esc(t('clearSelection')) + '</button>';
    return html + '</div>';
  },

  _patchOutputSelection(panel, t, freshlyRendered = false) {
    if (!panel) return;
    const dockEl = panel.querySelector?.('.m-output-dock');
    const visibleFiles = this._visibleOutputFiles();
    const selectedPaths = this.selectedOutputFiles;
    const selectedCount = selectedPaths.length;
    const selectedBytes = selectedCount > 0 ? this.selectedOutputBytes : 0;
    const deletableList = this.deletableSelectedOutputFiles ?? selectedPaths;
    const deletableSelectedCount = deletableList.length;
    const deletableSelectedBytes = deletableSelectedCount > 0 ? this.deletableSelectedOutputBytes : 0;
    const protectedSelectedCount = Math.max(0, selectedCount - deletableSelectedCount);
    const runActive = this._isOutputRunActive();
    const hiddenSelected = selectedCount - visibleFiles.filter(f => this.outputFilesSelected[f.path]).length;
    const singleFile = selectedCount === 1 ? (this.outputFiles || []).find(f => f.path === selectedPaths[0]) : null;
    const singleNonDir = !!(singleFile && !singleFile.is_dir);

    // 同步分组三态复选框（含首次渲染，因为 indeterminate 不能靠 HTML 属性声明）
    const selectedSet = new Set(selectedPaths);
    const groupStats = { models: [0, 0], states: [0, 0], samples: [0, 0], others: [0, 0] };
    visibleFiles.forEach(f => {
      const g = this._outputGroupOf(f);
      groupStats[g][0]++;
      if (selectedSet.has(f.path)) groupStats[g][1]++;
    });
    panel.querySelectorAll?.('.m-output-group-cb')?.forEach?.(cb => {
      const g = cb.dataset?.group;
      if (!g || !groupStats[g]) return;
      const [total, sel] = groupStats[g];
      const all = total > 0 && sel === total;
      const some = sel > 0 && sel < total;
      if (cb.checked !== all) cb.checked = all;
      if (all) cb.setAttribute?.('checked', '');
      else cb.removeAttribute?.('checked');
      cb.indeterminate = some;
    });

    if (!dockEl) {
      panel._outputDockSig = '';
      panel._outputSelectionKey = '';
      return;
    }

    const dockSig = [
      this._shellLocale || '',
      selectedCount,
      this.outputFiles.length,
      selectedBytes,
      hiddenSelected,
      runActive ? 1 : 0,
      deletableSelectedCount,
      deletableSelectedBytes,
      protectedSelectedCount,
      singleNonDir ? 1 : 0,
      this.outputFilesLoading ? 1 : 0,
      this.outputFilesDeleting ? 1 : 0,
    ].join(':');
    const selectionKey = selectedPaths.join('\0');

    if (freshlyRendered) {
      panel._outputDockSig = dockSig;
      panel._outputSelectionKey = selectionKey;
      return;
    }
    if (panel._outputDockSig !== dockSig) {
      panel._outputDockSig = dockSig;
      const activeEl = typeof document !== 'undefined' ? document.activeElement : null;
      const activeId = (activeEl && dockEl.contains?.(activeEl)) ? activeEl.id : '';
      dockEl.hidden = selectedCount === 0;
      if (selectedCount === 0) dockEl.setAttribute?.('hidden', '');
      else dockEl.removeAttribute?.('hidden');
      dockEl.innerHTML = this._renderOutputDockHtml(t, {
        selectedCount,
        totalCount: this.outputFiles.length,
        selectedBytes,
        hiddenSelected,
        runActive,
        deletableSelectedCount,
        deletableSelectedBytes,
        protectedSelectedCount,
        singleNonDir,
      });
      if (activeId) {
        const target = (typeof document !== 'undefined' && document.getElementById?.(activeId))
          || dockEl.querySelector?.('#' + activeId);
        if (target && !target.disabled && !dockEl.hidden) target.focus?.({ preventScroll: true });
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

  _confirmDeleteOutputs(runDir, files, bytes, { single = false } = {}) {
    const sizeText = this._formatFileSize(bytes);
    return this.openConfirm({
      title: this.t(single ? 'monitor.deleteOutputSingleTitle' : 'monitor.deleteOutputsTitle'),
      message: this.t('monitor.deleteOutputsMessage')
        .replace('{count}', String(files.length))
        .replace('{size}', sizeText),
      fields: [{ label: this.t('monitor.deleteOutputsFiles'), items: files }],
      tone: 'danger',
      actionLabel: this.t(single ? 'monitor.outputDeleteSingle' : 'monitor.deleteSelected'),
      onConfirm: () => this._performDeleteOutputs(runDir, files),
    });
  },

  deleteSelectedOutputs() {
    const runDir = this.currentOutputRunDir;
    const files = this.deletableSelectedOutputFiles;
    if (!runDir || !files.length || this.outputFilesDeleting || this._isOutputRunActive()) return;
    return this._confirmDeleteOutputs(runDir, files, this.deletableSelectedOutputBytes);
  },

  deleteSingleOutput(path) {
    const runDir = this.currentOutputRunDir;
    if (!runDir || !path || this.outputFilesDeleting || this._isOutputRunActive()) return;
    const item = (this.outputFiles || []).find(file => file.path === path);
    if (!item || !this._isOutputItemDeletable(item)) return;
    return this._confirmDeleteOutputs(runDir, [path], Number(item.size) || 0, { single: true });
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

  get outputTabCount() {
    return this._outputFilesRunDir === this.currentOutputRunDir && this.currentArtifactData().artifact_available !== false
      ? this._outputFilesKnownCount : 0;
  },

  _hasOutputStates() {
    return (this.outputFiles || []).some(file => file.category === 'state');
  },

  _hasOutputSamples() {
    return (this.outputFiles || []).some(file => file.category === 'sample');
  },

  _activeOutputFilter() {
    const f = this.outputFilter || 'all';
    if (f === 'states' && !this._hasOutputStates()) return 'all';
    if (f === 'samples' && !this._hasOutputSamples()) return 'all';
    return f;
  },

  _visibleOutputFiles() {
    const match = window.createTextMatcher(this.outputSearch);
    const filter = this._activeOutputFilter();
    return (this.outputFiles || []).filter(file => {
      const group = this._outputGroupOf(file);
      if (filter !== 'all' && group !== filter) return false;
      const ckptText = file.ckpt_type === 'final'
        ? 'final'
        : (file.ckpt_epoch != null ? 'epoch ' + file.ckpt_epoch : '')
          + (file.ckpt_step != null ? ' step ' + file.ckpt_step : '');
      const haystack = [file.name || '', file.path || '', ckptText].filter(Boolean).join(' ');
      return match(haystack);
    });
  },

  _sortedOutputs() {
    const files = this._visibleOutputFiles();
    const groups = { models: [], states: [], samples: [], others: [] };
    files.forEach(f => { groups[this._outputGroupOf(f)].push(f); });
    const sortFiles = (items, key, direction) => items.slice().sort((a, b) => {
      const dir = direction === 'desc' ? -1 : 1;
      if (key === 'loss') {
        const na = a.ckpt_loss == null || !Number.isFinite(Number(a.ckpt_loss));
        const nb = b.ckpt_loss == null || !Number.isFinite(Number(b.ckpt_loss));
        if (na || nb) return (na ? 1 : 0) - (nb ? 1 : 0);
        return (Number(a.ckpt_loss) - Number(b.ckpt_loss)) * dir;
      }
      if (key === 'step') {
        const fa = a.ckpt_type === 'final';
        const fb = b.ckpt_type === 'final';
        if (fa !== fb) return (fa ? 1 : -1) * dir;
        for (const field of ['ckpt_step', 'ckpt_epoch']) {
          const va = a[field], vb = b[field];
          if (va == null && vb == null) continue;
          if (va == null) return 1;
          if (vb == null) return -1;
          if (va !== vb) return (va - vb) * dir;
        }
        return ((a.mtime || 0) - (b.mtime || 0)) * dir;
      }
      if (key === 'time') return ((a.mtime || 0) - (b.mtime || 0)) * dir;
      if (key === 'size') return ((a.size || 0) - (b.size || 0)) * dir;
      if (key === 'type') {
        const va = (a.category || (a.name || '').split('.').pop() || '').toLowerCase();
        const vb = (b.category || (b.name || '').split('.').pop() || '').toLowerCase();
        return va === vb ? 0 : (va < vb ? -dir : dir);
      }
      const va = (a.name || '').toLowerCase();
      const vb = (b.name || '').toLowerCase();
      return va === vb ? 0 : (va < vb ? -dir : dir);
    });
    return {
      models: sortFiles(groups.models, this.outputModelSortKey || 'step', this.outputModelSortDir || 'desc'),
      states: sortFiles(groups.states, this.outputStateSortKey || 'step', this.outputStateSortDir || 'desc'),
      samples: sortFiles(groups.samples, this.outputSampleSortKey || 'time', this.outputSampleSortDir || 'desc'),
      others: sortFiles(groups.others, this.outputOtherSortKey || 'time', this.outputOtherSortDir || 'desc'),
    };
  },

  _outputSortFields(group) {
    const map = {
      models: ['outputModelSortKey', 'outputModelSortDir'],
      states: ['outputStateSortKey', 'outputStateSortDir'],
      samples: ['outputSampleSortKey', 'outputSampleSortDir'],
      others: ['outputOtherSortKey', 'outputOtherSortDir'],
    };
    return map[group] || map.others;
  },

  setOutputSort(group, key) {
    const [keyField, dirField] = this._outputSortFields(group);
    if (this[keyField] === key) {
      this[dirField] = this[dirField] === 'asc' ? 'desc' : 'asc';
    } else {
      this[keyField] = key;
      this[dirField] = (key === 'loss' || key === 'name' || key === 'type') ? 'asc' : 'desc';
    }
    this.renderDashboard();
  },

  setOutputFilter(filter) {
    if (!['all', 'models', 'states', 'samples', 'others'].includes(filter)) return;
    this.outputFilter = filter;
    this.renderDashboard();
  },

  resumeFromOutputState(relPath, step = null) {
    const runDir = this.currentOutputRunDir;
    if (!runDir || !relPath || this.historyReuseBusy || this._isOutputRunActive()) return;
    const baseDir = String(this.currentArtifactData()?.artifact_dir || '').replace(/[\\/]+$/, '');
    const sep = baseDir.includes('\\') ? '\\' : '/';
    const cleanRel = String(relPath).replace(/^[\\/]+/, '').replace(/[\\/]/g, sep);
    const fullPath = baseDir ? baseDir + sep + cleanRel : cleanRel;
    return this.reuseConfig(runDir, null, fullPath, step == null ? null : Number(step));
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
    const query = new URLSearchParams({ run_dir: runDir });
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
      const query = new URLSearchParams({ run_dir: runDir, path });
      const response = await fetch(window.animaUrl('/api/monitor/outputs/reveal?' + query), { method: 'POST' });
      const result = await response.json();
      if (!response.ok || result.status !== 'success') this.toast(this.localizeApiError(result, 'errors.monitorRevealFailed'), 'error');
    } catch {
      this.toast(this.t('errors.monitorRevealFailed'), 'error');
    }
  },

  async openOutputDir() {
    const runDir = this.currentOutputRunDir;
    if (!this.outputCanReveal || !runDir) return;
    try {
      const query = new URLSearchParams({ run_dir: runDir });
      const response = await fetch(window.animaUrl('/api/monitor/outputs/reveal?' + query), { method: 'POST' });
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
