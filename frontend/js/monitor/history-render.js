/* 历史记录与配置快照、复用交互；由 monitor-render.js 装配。 */
window.monitorHistoryRenderMixin = {
  // ═══════════════════════════════════════════════════════════
  //  历史记录页（运行中横向信息卡 + 历史记录搜索 / 筛选 / 删除 / 下载）
  // ═══════════════════════════════════════════════════════════
  _runningCardProgress(r) {
    const t = (k, fb) => this.tMonitor(k, fb);
    const live = this.monitorData;
    const sameLiveTask = !!(r?.id && live && (this.liveTaskId === r.id || live.active_task?.id === r.id));
    const liveStep = sameLiveTask ? (Number(live.step) || 0) : 0;
    const taskStep = Number(r?.step) || 0;
    const preferLive = sameLiveTask && liveStep >= taskStep;
    const pick = key => {
      const liveVal = sameLiveTask ? live[key] : undefined;
      const taskVal = r?.[key];
      const hasLive = liveVal != null && liveVal !== '';
      const hasTask = taskVal != null && taskVal !== '';
      if (preferLive && hasLive) return liveVal;
      if (hasTask) return taskVal;
      return hasLive ? liveVal : null;
    };

    const isCreated = r?.status === 'CREATED';
    const paused = !!(r?.id && this.controlTask === r.id && this.controlState?.state === 'paused');
    const step = Number(pick('step')) || 0;
    const totalSteps = Number(pick('total_steps')) || 0;
    const rawPercentVal = pick('percent');
    const rawPercent = rawPercentVal != null ? Number(rawPercentVal) : (totalSteps > 0 ? (step / totalSteps) * 100 : NaN);
    const hasProgress = !isCreated && (
      (totalSteps > 0 && (step > 0 || (Number.isFinite(rawPercent) && rawPercent > 0)))
      || (Number.isFinite(rawPercent) && rawPercent > 0)
    );
    const percent = hasProgress ? Math.max(0, Math.min(100, Number.isFinite(rawPercent) ? rawPercent : 0)) : 0;
    const percentText = Number.isInteger(percent) ? percent + '%' : percent.toFixed(1) + '%';

    const elapsedRaw = pick('elapsed');
    const elapsedSec = !isCreated && !paused && elapsedRaw && this._observeMonitorClock
      ? this._observeMonitorClock({ state: 'RUNNING', elapsed: elapsedRaw })
      : (elapsedRaw && this._monitorDurationSeconds ? this._monitorDurationSeconds(elapsedRaw) : null);
    const elapsedText = (elapsedSec != null || elapsedRaw)
      ? (this._formatMonitorDuration ? this._formatMonitorDuration(elapsedRaw || '', elapsedSec) : String(elapsedRaw))
      : '';
    const etaRaw = !isCreated && !paused ? pick('eta') : null;
    const etaText = etaRaw
      ? (this._formatMonitorDuration ? this._formatMonitorDuration(etaRaw) : String(etaRaw))
      : '';

    let elapsedDisplay = '';
    let etaDisplay = '';
    if (elapsedText && elapsedText !== '—') {
      elapsedDisplay = t('elapsed') + ' ' + elapsedText;
      if (etaText && etaText !== '—') etaDisplay = t('estimatedRemaining') + ' ' + etaText;
    } else if (r?.time) {
      elapsedDisplay = String(r.time);
    }

    const stepsMode = r?.duration_mode === 'steps' || (!(Number(r?.epochs) > 0) && Number(r?.steps) > 0);
    const epochRaw = pick('epoch');
    let progressValue;
    if (hasProgress) {
      if (stepsMode) {
        progressValue = step + ' / ' + (totalSteps || r?.steps || '—');
      } else if (epochRaw != null && String(epochRaw).trim() !== '') {
        let epText = String(epochRaw).trim();
        const plannedEpochs = Number(r?.epochs);
        if (!epText.includes('/') && Number.isInteger(plannedEpochs) && plannedEpochs > 0) {
          epText = epText + ' / ' + plannedEpochs;
        } else {
          epText = epText.replace(/\s*\/\s*/, ' / ');
        }
        progressValue = t('epochProgress') + ' ' + epText;
      } else if (totalSteps > 0) {
        progressValue = step + ' / ' + totalSteps;
      } else {
        progressValue = percentText;
      }
    } else {
      const plannedLabel = stepsMode ? t('snapshotSteps') : t('historyEpochs');
      const planned = stepsMode ? r?.steps : r?.epochs;
      const plannedText = planned != null && String(planned).trim() !== '' && String(planned) !== '?' ? String(planned) : '—';
      progressValue = plannedLabel + ' ' + plannedText;
    }

    const statusLabel = paused
      ? this.t('control.paused')
      : t(isCreated ? 'created' : 'trainingInProgress');

    return {
      isCreated,
      paused,
      hasProgress,
      percent,
      percentText: hasProgress ? percentText : '',
      indeterminate: !hasProgress && !paused,
      statusLabel,
      elapsedText: elapsedDisplay,
      etaText: etaDisplay,
      progressValue,
    };
  },

  _runningCardSignature(r) {
    return [
      this.locale, this.localeRevision,
      r.id, r.status, r.run_dir, r.name, r.model, r.dataset,
      r.lr, r.dim, r.alpha, r.epochs, r.steps, r.duration_mode,
      r.profile_label, r.network, r.optimizer,
      r.artifact_available, r.artifact_dir, r.time,
    ].map(v => v ?? '').join('|');
  },

  renderRunningHistoryCard(force = false) {
    const host = document.getElementById('historyRunning');
    if (!host) return;
    const r = this.runningTask;
    const hasRunning = !!(r && this._isActiveState(r.status));
    if (!hasRunning) {
      host.hidden = true;
      if (host.innerHTML) host.innerHTML = '';
      this._runningCardSig = '';
      return;
    }

    host.hidden = false;
    const sig = this._runningCardSignature(r);
    if (!force && this._runningCardSig === sig && host.querySelector?.('.history-running')) {
      this._patchRunningHistoryCard();
      return;
    }

    const t = (k, fb) => this.tMonitor(k, fb);
    const live = this._runningCardProgress(r);
    const artifactOffline = r.artifact_available === false;
    const runDirJs = this.esc(this.escapeJsString(r.run_dir || ''));
    const name = r.name || r.id || '';
    const modelName = (r.model || '').split(/[\\\/]/).pop() || this.t('common.unknown');
    const tags = [r.profile_label, r.network, r.optimizer].filter(Boolean);
    const lrText = this._formatLearningRate ? this._formatLearningRate(r.lr, r.lr ?? '—') : String(r.lr ?? '—');
    const dimText = r.dim == null || r.dim === '' || r.dim === '?' ? '—' : String(r.dim);
    const alphaText = r.alpha == null || r.alpha === '' || r.alpha === '?' ? '—' : String(r.alpha);

    let html = '<div class="card history-card history-running' + (artifactOffline ? ' history-artifact-offline' : '') + '"';
    html += ' @pointerdown="_historyCardPointer = { x: $event.clientX, y: $event.clientY }"';
    html += ' @click="_openRunningDashboard($event)">';

    // 顶行：左侧任务名与状态徽章紧邻同轴，右侧操作按钮同排对齐
    html += '<div class="hist-running-head">';
    html += '<div class="hist-running-identity" role="button" tabindex="0" aria-label="' + this.esc(t('viewDashboard') + ': ' + name) + '"';
    html += ' @keydown.enter.prevent="navigate(\'monitor-dashboard\')" @keydown.space.prevent="navigate(\'monitor-dashboard\')">';
    html += '<h2 class="hist-name" title="' + this.esc(name) + '">' + this.esc(name) + '</h2>';
    html += '<div class="hist-running-badges">';
    html += '<span class="m-badge m-badge-ok badge-running' + (live.paused ? ' is-paused' : '') + '" data-running-field="status"><i aria-hidden="true"></i><span data-running-field="status-label">' + this.esc(live.statusLabel) + '</span></span>';
    if (artifactOffline) html += '<span class="m-badge m-badge-danger"><i aria-hidden="true"></i>' + this.esc(t('artifactOffline')) + '</span>';
    html += '</div></div>';
    html += '<div class="hist-running-actions">';
    html += '<button type="button" id="history-running-dashboard" class="hist-action hist-action-primary" @click.stop="navigate(\'monitor-dashboard\')">' + this.esc(t('viewDashboard')) + '</button>';
    if (r.run_dir) {
      html += '<button type="button" id="history-running-config" class="hist-action hist-action-secondary" @click.stop="viewSnapshot(\'' + runDirJs + '\')">' + this.esc(t('viewConfig')) + '</button>';
      html += '<button type="button" id="history-running-reuse" class="hist-action hist-action-secondary" :disabled="!!historyReuseBusy" @click.stop="reuseConfig(\'' + runDirJs + '\')" x-text="t(historyReuseBusy === \'' + runDirJs + '\' ? \'monitor.copyingConfig\' : \'monitor.reuseConfig\')">' + this.esc(t('reuseConfig')) + '</button>';
    }
    html += '</div></div>';

    // 主体：左配置信息 · 中静态参数 · 右实时进度（靠留白分组，无装饰框线）
    html += '<div class="hist-running-body">';
    html += '<div class="hist-running-meta-group">';
    if (tags.length) {
      html += '<div class="hist-tags hist-running-tags">';
      tags.forEach((label, i) => {
        html += '<span class="hist-tag' + (i === 0 ? ' hist-tag-profile' : '') + '" title="' + this.esc(label) + '">' + this.esc(label) + '</span>';
      });
      html += '</div>';
    }
    html += '<div class="hist-running-paths">';
    html += '<span class="hist-meta hist-running-meta hist-truncate" title="' + this.esc(modelName) + '" x-loop-marquee.bounce><span><span class="hist-meta-key">' + this.esc(t('historyModel')) + '</span>' + this.esc(modelName) + '</span></span>';
    if (r.dataset) {
      html += '<span class="hist-meta hist-running-meta">' + this._historyDatasetPath(r.dataset, t) + '</span>';
    }
    html += '</div>';
    if (artifactOffline && r.artifact_dir) {
      html += '<div class="hist-artifact is-offline">' + this.esc(r.artifact_dir) + '</div>';
    }
    html += '</div>';

    html += '<dl class="hist-stats hist-running-stats">';
    html += '<div><dt>' + this.esc(t('historyLR')) + '</dt><dd>' + this.esc(lrText) + '</dd></div>';
    html += '<div><dt>' + this.esc(t('snapshotRankAlpha')) + '</dt><dd>' + this.esc(dimText + ' / ' + alphaText) + '</dd></div>';
    html += '</dl>';

    html += '<div class="hist-running-progress-group">';
    html += '<div class="hist-running-progress-head">';
    html += '<span class="hist-running-progress-value" data-running-field="progress-value">' + this.esc(live.progressValue) + '</span>';
    html += '<span class="hist-running-progress-percent" data-running-field="progress-percent"' + (live.percentText ? '' : ' hidden') + '>' + this.esc(live.percentText) + '</span>';
    html += '</div>';
    html += '<div class="hist-running-progress" role="progressbar" aria-valuemin="0" aria-valuemax="100"'
      + (live.indeterminate ? '' : ' aria-valuenow="' + Math.round(live.percent) + '"')
      + ' data-running-field="progress-track">';
    html += '<div class="hist-running-progress-fill' + (live.indeterminate ? ' is-indeterminate' : '') + (live.paused ? ' is-paused' : '')
      + '" data-running-field="progress-fill" style="width:' + (live.indeterminate ? 28 : live.percent) + '%"></div>';
    html += '</div>';
    html += '<div class="hist-running-timing" data-running-field="timing"' + ((live.elapsedText || live.etaText) ? '' : ' hidden') + '>';
    html += '<span data-running-field="elapsed"' + (live.elapsedText ? '' : ' hidden') + '>' + this.esc(live.elapsedText) + '</span>';
    html += '<span data-running-field="eta"' + (live.etaText ? '' : ' hidden') + '>' + this.esc(live.etaText) + '</span>';
    html += '</div>';
    html += '</div>';
    html += '</div>';
    html += '</div>';

    const activeId = host.contains?.(document.activeElement) ? document.activeElement.id : '';
    host.innerHTML = html;
    if (activeId) document.getElementById(activeId)?.focus({ preventScroll: true });
    this._runningCardSig = sig;
  },

  _patchRunningHistoryCard() {
    const host = document.getElementById('historyRunning');
    if (!host || host.hidden) return;
    const r = this.runningTask;
    if (!r || !this._isActiveState(r.status)) {
      this.renderRunningHistoryCard();
      return;
    }
    const card = host.querySelector?.('.history-running');
    if (!card) {
      this.renderRunningHistoryCard(true);
      return;
    }
    const live = this._runningCardProgress(r);
    const statusBadge = card.querySelector('[data-running-field="status"]');
    if (statusBadge) statusBadge.classList.toggle('is-paused', live.paused);
    const statusLabel = card.querySelector('[data-running-field="status-label"]');
    if (statusLabel && statusLabel.textContent !== live.statusLabel) statusLabel.textContent = live.statusLabel;
    const timingEl = card.querySelector('[data-running-field="timing"]');
    if (timingEl) timingEl.hidden = !(live.elapsedText || live.etaText);
    const elapsedEl = card.querySelector('[data-running-field="elapsed"]');
    if (elapsedEl) {
      elapsedEl.hidden = !live.elapsedText;
      if (elapsedEl.textContent !== live.elapsedText) elapsedEl.textContent = live.elapsedText;
    }
    const etaEl = card.querySelector('[data-running-field="eta"]');
    if (etaEl) {
      etaEl.hidden = !live.etaText;
      if (etaEl.textContent !== live.etaText) etaEl.textContent = live.etaText;
    }
    const valueEl = card.querySelector('[data-running-field="progress-value"]');
    if (valueEl && valueEl.textContent !== live.progressValue) valueEl.textContent = live.progressValue;
    const percentEl = card.querySelector('[data-running-field="progress-percent"]');
    if (percentEl) {
      percentEl.hidden = !live.percentText;
      if (percentEl.textContent !== live.percentText) percentEl.textContent = live.percentText;
    }
    const trackEl = card.querySelector('[data-running-field="progress-track"]');
    if (trackEl) {
      if (live.indeterminate) trackEl.removeAttribute('aria-valuenow');
      else trackEl.setAttribute('aria-valuenow', String(Math.round(live.percent)));
    }
    const fillEl = card.querySelector('[data-running-field="progress-fill"]');
    if (fillEl) {
      fillEl.classList.toggle('is-indeterminate', live.indeterminate);
      fillEl.classList.toggle('is-paused', live.paused);
      const nextWidth = (live.indeterminate ? 28 : live.percent) + '%';
      if (fillEl.style.width !== nextWidth) fillEl.style.width = nextWidth;
    }
  },

  _historyDatasetPath(path, t, peers) {
    const {prefix, context, common} = window.directoryPathParts(String(path), peers);
    return '<span class="hist-path" title="' + this.esc(path) + '"><span class="hist-meta-key">' + this.esc(t('dataset')) + '</span>'
      + '<span class="hist-path-value" x-loop-marquee.bounce><span>'
      + '<span class="hist-truncate' + (prefix.length > 5 ? ' hist-path-prefix' : '') + '">' + this.esc(prefix) + '</span>'
      + '<span class="hist-path-tail"><span><bdi>' + this.esc(context) + '</bdi></span>'
      + (common ? '<span><bdi>' + this.esc(common) + '</bdi></span>' : '')
      + '</span></span></span></span>';
  },

  _historyStatusBadge(status, t, detail = false) {
    const labels = { completed: 'statusCompleted', failed: 'statusFailed', terminated: 'statusTerminated', stopped: 'statusStopped' };
    const danger = status === 'failed' || (detail && status === 'terminated');
    const tone = status === 'completed' ? 'ok' : danger ? 'danger' : 'muted';
    return '<span class="m-badge m-badge-' + tone + '"><i aria-hidden="true"></i>' + this.esc(t(labels[status] || 'statusUnknown')) + '</span>';
  },

  renderHistory() {
    this.renderRunningHistoryCard?.();
    const el = document.getElementById('historyList');
    if (!el) return;
    const t = (k, fb) => this.tMonitor(k, fb);
    const filteredItems = this.filteredHistoryItems;
    this.historyFilteredCount = filteredItems.length;
    this.historyPage = Math.max(1, Math.min(this.historyPage, Math.ceil(filteredItems.length / this.historyPageSize) || 1));
    const items = filteredItems.slice((this.historyPage - 1) * this.historyPageSize, this.historyPage * this.historyPageSize);
    const hasHistory = items && items.length;

    let html = '';

    if (!hasHistory) {
      const filtered = this.historySearch.trim() || this.historyFilter !== 'all';
      html += '<div class="dashboard-empty hist-empty"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="11" cy="11" r="7"/><path d="m16 16 5 5"/></svg><p>' + this.esc(t(filtered ? 'historyNoMatches' : 'historyNoRecords')) + '</p><p class="m-empty-sub">' + this.esc(t(filtered ? 'historyChangeFilters' : 'historyWillAppear')) + '</p>';
      html += '</div>';
    } else {
      // 在整份记录中比较，避免筛选或换页后同一路径的显示内容改变。
      const datasets = new Set(this.historyItems.map(h => window.directoryPathKey(h.dataset)));
      html += '<div class="history-grid">';
      items.forEach(h => {
        const runDirJs = this.esc(this.escapeJsString(h.run_dir || ''));
        const controlId = this.esc('history-' + encodeURIComponent(h.run_dir || ''));
        const artifactOffline = h.artifact_available === false;
        const unavailable = h.deletion_pending ? ' disabled' : '';
        const configAvailable = !!h.run_dir && !h.deletion_pending;
        html += '<div class="card history-card' + (artifactOffline ? ' history-artifact-offline' : '') + '">';
        html += '<div class="hist-card-content' + (configAvailable ? ' is-clickable' : '') + '"';
        if (configAvailable) {
          html += ' id="' + controlId + '-card" role="button" tabindex="0" aria-label="' + this.esc(t('viewConfig') + ': ' + (h.name || h.run_dir)) + '"';
          html += ' @pointerdown="_historyCardPointer = { x: $event.clientX, y: $event.clientY }"';
          html += ' @click="_viewHistoryCardSnapshot(\'' + runDirJs + '\', $event)" @keydown.enter.prevent="$el.click()" @keydown.space.prevent="$el.click()"';
        }
        html += '>';
        html += '<div class="hist-card-head">';
        const name = this.esc(h.name || '');
        html += '<h2 class="hist-name" title="' + name + '">' + name.replace(/_/g, '_<wbr>') + '</h2>';
        html += this._historyStatusBadge(h.status, t);
        if (artifactOffline) html += '<span class="m-badge m-badge-danger"><i aria-hidden="true"></i>' + this.esc(t('artifactOffline')) + '</span>';
        html += '</div>';
        html += '<div class="hist-card-body">';
        html += '<div class="hist-timing"><time class="hist-time">' + this.esc(h.time) + '</time>';
        if (h.duration) html += '<span class="hist-duration">' + this.esc(t('totalDuration')) + ' ' + this.esc(this._formatMonitorDuration(h.duration)) + '</span>';
        html += '</div><div class="hist-tags">';
        [h.profile_label, h.network, h.optimizer].filter(Boolean).forEach((label, i) => {
          html += '<span class="hist-tag' + (i === 0 ? ' hist-tag-profile' : '') + '" title="' + this.esc(label) + '">' + this.esc(label) + '</span>';
        });
        html += '</div><div class="hist-meta hist-truncate" title="' + this.esc(h.model || '') + '" x-loop-marquee.bounce><span><span class="hist-meta-key">' + this.esc(t('historyModel')) + '</span>' + this.esc(h.model || '') + '</span></div>';
        html += '<dl class="hist-stats">';
        [[t('historyLR'), this._formatLearningRate(h.lr, h.lr ?? '—')], [t('snapshotRankAlpha'), String(h.dim ?? '—') + ' / ' + (h.alpha === '' ? '—' : h.alpha ?? '—')], [t('historyEpochs'), h.epochs]].forEach(([label, value]) => {
          html += '<div><dt>' + this.esc(label) + '</dt><dd>' + this.esc(value ?? '—') + '</dd></div>';
        });
        html += '</dl>';
        if (h.dataset) html += '<div class="hist-dataset">' + this._historyDatasetPath(h.dataset, t, datasets) + '</div>';
        if (artifactOffline && h.artifact_dir) html += '<div class="hist-artifact is-offline">' + this.esc(h.artifact_dir) + '</div>';
        if (h.deletion_pending || h.warning) html += '<p class="hist-warning">' + this.esc(t(h.deletion_pending ? 'historyCleanupPending' : 'historyResultUnreadable')) + '</p>';
        html += '</div></div>';
        if (h.run_dir) {
          html += '<div class="hist-actions">';
          html += '<button class="hist-action hist-action-primary" @click.stop="viewRunDetail(\'' + runDirJs + '\')"' + unavailable + '>' + this.esc(t('viewDetails')) + '</button>';
          html += '<button id="' + controlId + '-config" class="hist-action hist-action-secondary" @click.stop="viewSnapshot(\'' + runDirJs + '\')"' + unavailable + '>' + this.esc(t('viewConfig')) + '</button>';
          html += '<button id="' + controlId + '-reuse" class="hist-action hist-action-secondary hist-action-reuse loop-marquee-host" :disabled="!!historyReuseBusy || ' + !!h.deletion_pending + '" :title="t(historyReuseBusy === \'' + runDirJs + '\' ? \'monitor.copyingConfig\' : \'monitor.reuseConfig\')" @click.stop="reuseConfig(\'' + runDirJs + '\')"><span class="hist-action-label" x-loop-marquee.bounce><span x-text="t(historyReuseBusy === \'' + runDirJs + '\' ? \'monitor.copyingConfig\' : \'monitor.reuseConfig\')">' + this.esc(t('reuseConfig')) + '</span></span></button>';
          html += '<div class="hist-icon-actions">';
          const downloadTitle = artifactOffline ? t('artifactOfflineHint') : t('downloadAll');
          html += '<button class="hist-action hist-action-icon hist-download" @click.stop="downloadRunOutputs(\'' + runDirJs + '\')" title="' + this.esc(downloadTitle) + '" aria-label="' + this.esc(downloadTitle) + '"' + (artifactOffline ? ' disabled' : '') + '><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg></button>';
          const deleteLabel = t(h.deletion_pending ? 'retryCleanup' : 'deleteHistoryOnly');
          html += '<button id="' + controlId + '-delete" class="hist-action hist-action-icon hist-delete" :disabled="!!historyDeleting" @click.stop="deleteHistoryRun(\'' + runDirJs + '\')" title="' + this.esc(deleteLabel) + '" aria-label="' + this.esc(deleteLabel) + '"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg></button>';
          html += '</div></div>';
        }
        html += '</div>';
      });
      html += '</div>';
    }

    const activeId = el.contains?.(document.activeElement) ? document.activeElement.id : '';
    el.innerHTML = html;
    if (activeId) document.getElementById(activeId)?.focus({ preventScroll: true });
    this._historyRenderLocale = this.locale;
    this._historyRenderLocaleRevision = this.localeRevision;
  },

  _isHistoryCardTextSelection(event) {
    const press = this._historyCardPointer;
    this._historyCardPointer = null;
    if (event?.detail && press && Math.hypot(event.clientX - press.x, event.clientY - press.y) >= 4) {
      const selection = window.getSelection?.();
      if (selection?.isCollapsed === false && selection.containsNode(event.currentTarget, true)) return true;
    }
    return false;
  },

  _openRunningDashboard(event) {
    if (event?.target?.closest?.('.hist-running-actions')) return;
    if (this._isHistoryCardTextSelection(event)) return;
    this.navigate('monitor-dashboard');
  },

  _viewHistoryCardSnapshot(runDir, event) {
    if (this._isHistoryCardTextSelection(event)) return;
    this.viewSnapshot(runDir);
  },

  async downloadRunOutputs(runDir) {
    if (!runDir) return;
    this._triggerDownload('/api/monitor/outputs/download?run_dir=' + encodeURIComponent(runDir));
  },

  async _fetchConfigSnapshot(runDir, signal) {
    const url = '/api/monitor/config-from-run?run_dir=' + encodeURIComponent(runDir);
    const response = await fetch(window.animaUrl(url), { signal });
    if (response.ok === false) throw new Error(this.t('monitor.configLoadError'));
    return response.json();
  },

  async viewSnapshot(runDir) {
    if (!runDir) return;
    const t = (k, fb) => this.tMonitor(k, fb);
    this._snapshotAbort?.abort();
    this._snapshotAbort = new AbortController();
    const seq = ++this._snapshotRequestSeq;
    this.configSnapshotRunDir = runDir;
    this._currentSnapshot = null;
    this.configSnapshotError = '';
    this.configSnapshotLoading = true;
    this.configSnapshotOpen = true;
    const body = document.getElementById('configSnapshotBody');
    if (body) body.scrollTop = 0;
    try {
      const j = await this._fetchConfigSnapshot(runDir, this._snapshotAbort.signal);
      if (seq !== this._snapshotRequestSeq) return;
      if (j.status !== 'success' || !j.data) {
        this.configSnapshotError = this.localizeApiError(j, 'monitor.configLoadError');
        return;
      }
      this.showSnapshotModal(j.data);
    } catch (e) {
      if (seq === this._snapshotRequestSeq && e.name !== 'AbortError') this.configSnapshotError = t('configLoadError');
    } finally {
      if (seq === this._snapshotRequestSeq) {
        this.configSnapshotLoading = false;
        this._snapshotAbort = null;
      }
    }
  },

  _readSnapshotYamlQuoted(line, start, quote, continuation = false) {
    let i = start + (continuation ? 0 : 1);
    while (i < line.length) {
      if (quote === '"' && line[i] === '\\') {
        if (i + 1 === line.length) return { end: line.length, closed: false, escapedBreak: true };
        i += 2; continue;
      }
      if (line[i] === quote) {
        if (quote === "'" && line[i + 1] === "'") { i += 2; continue; }
        return { end: i + 1, closed: true, escapedBreak: false };
      }
      i++;
    }
    return { end: line.length, closed: false, escapedBreak: false };
  },

  // Highlight the snapshot without parsing or rewriting its contents. Every
  // token is escaped before it is inserted into the modal's HTML.
  _highlightSnapshotYaml(source) {
    const span = (type, text) => '<span class="yaml-' + type + '">' + this.esc(text) + '</span>';
    const findKey = (line, start, inFlow) => {
      if (start >= line.length || line[start] === '[' || line[start] === '{') return null;
      let end = start;
      const quotedKey = line[start] === '"' || line[start] === "'";
      if (quotedKey) {
        const quoted = this._readSnapshotYamlQuoted(line, start, line[start]);
        if (!quoted.closed) return null;
        end = quoted.end;
      } else {
        while (end < line.length) {
          const char = line[end];
          if (char === '#' && (end === start || /\s/.test(line[end - 1]))) return null;
          if (inFlow && /[\[\]{},]/.test(char)) return null;
          if (char === ':' && (end + 1 === line.length || /\s/.test(line[end + 1]) || (inFlow && /[\[\]{},]/.test(line[end + 1])))) break;
          end++;
        }
        while (end > start && /[ \t]/.test(line[end - 1])) end--;
      }
      let colon = end;
      while (/[ \t]/.test(line[colon] || '')) colon++;
      if (end === start || line[colon] !== ':' || (colon + 1 < line.length && !/\s/.test(line[colon + 1]) && !(inFlow && (quotedKey || /[\[\]{},]/.test(line[colon + 1]))))) return null;
      return { end, colon };
    };

    const parts = String(source).split(/(\r\n|\r|\n)/);
    const html = [];
    const flow = [];
    let quote = null;
    let blockIndent = null;
    let plainIndent = null;
    for (let part = 0; part < parts.length; part += 2) {
      const line = parts[part];
      const indent = (line.match(/^[ \t]*/) || [''])[0].length;
      if (plainIndent !== null) {
        if (/^[ \t]*$/.test(line)) {
          html.push(this.esc(line));
          if (part + 1 < parts.length) html.push(parts[part + 1]);
          continue;
        }
        if (indent > plainIndent && line[indent] !== '#') {
          const content = line.slice(indent);
          const comment = content.match(/(^|[ \t])#/);
          const commentAt = comment ? comment.index + comment[1].length : content.length;
          html.push(this.esc(line.slice(0, indent)), span('string', content.slice(0, commentAt)));
          if (comment) { html.push(span('comment', content.slice(commentAt))); plainIndent = null; }
          if (part + 1 < parts.length) html.push(parts[part + 1]);
          continue;
        }
        plainIndent = null;
      }
      if (blockIndent !== null && (/^[ \t]*$/.test(line) || indent > blockIndent)) {
        html.push(span('string', line));
      } else {
        blockIndent = null;
        let i = 0;
        if (!quote && !flow.length) {
          const prefix = (line.match(/^[ \t]*(?:[-?](?:[ \t]+|$))?/) || [''])[0];
          html.push(this.esc(prefix));
          i = prefix.length;
          const key = findKey(line, i, false);
          if (key) {
            html.push(span('key', line.slice(i, key.end)), this.esc(line.slice(key.end, key.colon + 1)));
            i = key.colon + 1;
          }
          const sequenceItem = !key && /-[ \t]+$/.test(prefix);
          if (key || sequenceItem) {
            const value = line.slice(i).trimStart();
            if (value && !/^[\[\]{}"'|>!&*#%@`]/.test(value) && !/(?:^|[ \t])#/.test(value)) {
              plainIndent = key ? prefix.length : indent;
            }
          }
        }
        while (i < line.length) {
          if (quote) {
            const quoted = this._readSnapshotYamlQuoted(line, i, quote, true);
            html.push(span('string', line.slice(i, quoted.end)));
            i = quoted.end;
            if (quoted.closed) quote = null;
            continue;
          }
          const char = line[i];
          if (/[ \t]/.test(char)) { html.push(this.esc(char)); i++; continue; }
          if (char === '#' && (i === 0 || /\s/.test(line[i - 1]))) {
            html.push(span('comment', line.slice(i)));
            break;
          }
          if (flow.length && flow[flow.length - 1].map && flow[flow.length - 1].expectKey) {
            const key = findKey(line, i, true);
            if (key) {
              html.push(span('key', line.slice(i, key.end)), this.esc(line.slice(key.end, key.colon + 1)));
              i = key.colon + 1;
              flow[flow.length - 1].expectKey = false;
              continue;
            }
          }
          if (char === '"' || char === "'") {
            const quoted = this._readSnapshotYamlQuoted(line, i, char);
            html.push(span('string', line.slice(i, quoted.end)));
            i = quoted.end;
            if (!quoted.closed) quote = char;
            continue;
          }
          if (char === '[' || char === '{') {
            flow.push({ map: char === '{', expectKey: char === '{' });
            html.push(this.esc(char)); i++; continue;
          }
          if (flow.length && (char === ']' || char === '}')) {
            flow.pop(); html.push(this.esc(char)); i++; continue;
          }
          if (flow.length && char === ',') {
            if (flow[flow.length - 1].map) flow[flow.length - 1].expectKey = true;
            html.push(this.esc(char)); i++; continue;
          }
          if (/[!&*]/.test(char)) {
            const meta = line.slice(i).match(/^[!&*][^\s\[\]{},]+/);
            if (meta) { html.push(span('meta', meta[0])); i += meta[0].length; continue; }
          }
          let end = i;
          while (end < line.length) {
            if (line[end] === '#' && (end === 0 || /\s/.test(line[end - 1]))) break;
            if (flow.length && /[\[\]{},]/.test(line[end])) break;
            end++;
          }
          // A malformed flow delimiter must still make progress.
          if (end === i) { html.push(this.esc(line[i++])); continue; }
          const text = line.slice(i, end);
          const value = text.replace(/[ \t]+$/, '');
          let type = 'string';
          if (/^(?:true|false|null|~)$/i.test(value)) type = 'constant';
          else if (/^[+-]?(?:(?:0x[\da-f_]+|0o[0-7_]+|0b[01_]+)|(?:\d[\d_]*(?:\.[\d_]*)?|\.[\d_]+)(?:e[+-]?\d+)?|\.inf|\.nan)$/i.test(value)) type = 'number';
          else if (/^(?:---|\.\.\.)$/.test(value)) type = 'meta';
          else if (/^[|>](?:[+-]?[1-9]?|[1-9][+-]?)$/.test(value) && !flow.length) { type = 'meta'; blockIndent = indent; }
          html.push(span(type, value), this.esc(text.slice(value.length)));
          i = end;
        }
      }
      if (part + 1 < parts.length) html.push(parts[part + 1]);
    }
    return html.join('');
  },

  // A YAML plain/quoted scalar folds ordinary continuation lines into spaces.
  // Reflow only prompt values here; block scalars and real blank lines retain
  // their original boundaries. The DOM still contains the original text.
  _renderSnapshotLines(source, highlightedHtml, format) {
    const parts = String(source).split(/(\r\n|\r|\n)/);
    const rendered = highlightedHtml.split(/(\r\n|\r|\n)/);
    const html = [];
    const promptScalar = line => {
      const match = line.match(/^([ ]*)((?:-[ ]+)?)(?:positive_prompts|negative_prompts|krea_sample_prompts):[ \t]+(\S.*)$/);
      if (!match) return null;
      const value = match[3];
      const keyIndent = match[1].length + match[2].length;
      if (value[0] === '"' || value[0] === "'") {
        const state = this._readSnapshotYamlQuoted(value, 0, value[0]);
        return state.closed || state.escapedBreak ? null : { indent: keyIndent, quote: value[0] };
      }
      if (/^[|>!&*\[\]{},%@`]/.test(value) || /(?:^|[ \t])#|:(?=[ \t]|$)|[ \t]$/.test(value)) return null;
      return { indent: keyIndent, quote: null };
    };
    const removeLeadingIndent = (lineHtml, indent) => {
      const stringTag = '<span class="yaml-string">';
      if (lineHtml.startsWith(stringTag + indent)) return stringTag + lineHtml.slice(stringTag.length + indent.length);
      return lineHtml.startsWith(indent) ? lineHtml.slice(indent.length) : null;
    };

    for (let i = 0; i < parts.length; i += 2) {
      const line = parts[i];
      let lineHtml = rendered[i];
      const promptKey = /^[ \t]*(?:-[ \t]+)?<span class="yaml-key">(?:positive_prompts|negative_prompts|krea_sample_prompts)<\/span>/.test(lineHtml);
      const scalar = (format === 'yaml' || format === 'yml') && promptKey ? promptScalar(line) : null;
      if (scalar) {
        while (i + 2 < parts.length) {
          const next = parts[i + 2];
          const match = next.match(/^([ ]+)(\S.*)$/);
          if (!match || match[1].length <= scalar.indent) break;
          const value = match[2];
          if (!scalar.quote && /(?:^|[ \t])#|:(?=[ \t]|$)|[ \t]$/.test(value)) break;
          const rest = removeLeadingIndent(rendered[i + 2], match[1]);
          if (rest === null) break;
          const state = scalar.quote ? this._readSnapshotYamlQuoted(value, 0, scalar.quote, true) : null;
          // A trailing backslash in a double-quoted line escapes the break.
          // Skip space folding at that boundary.
          if (state?.escapedBreak) break;
          lineHtml += '<span class="m-config-fold">' + parts[i + 1] + match[1] + '</span>' + rest;
          i += 2;
          if (state?.closed) break;
        }
      }
      if (line) {
        let indent = 0;
        for (const char of line) {
          if (char === ' ') indent++;
          else if (char === '\t') indent += 8 - indent % 8;
          else break;
        }
        html.push('<span class="m-config-line" style="--config-indent:' + indent + '">' + lineHtml + '</span>');
      }
      if (i + 1 < parts.length) html.push('<br><span class="m-config-newline">' + parts[i + 1] + '</span>');
    }
    return html.join('');
  },

  _copySnapshotSelection(event, pre) {
    const selection = window.getSelection?.();
    if (event.defaultPrevented || !event.clipboardData || !selection || selection.isCollapsed || selection.rangeCount !== 1) return;
    const range = selection.getRangeAt(0);
    if (!pre.contains(range.commonAncestorContainer)) return;
    event.clipboardData.setData('text/plain', range.cloneContents().textContent);
    event.preventDefault();
  },

  snapshotTitle() {
    const runDir = this.configSnapshotRunDir || '';
    return this._currentSnapshot?.name
      || this.historyItems?.find(item => item.run_dir === runDir)?.name
      || String(runDir).replace(/\\/g, '/').split('/').pop()
      || '';
  },

  _initSnapshotPathScroll(content) {
    const path = content.querySelector?.('.snapshot-dataset-path');
    const label = path?.querySelector?.('.snapshot-path-text');
    if (!path || !label) return null;
    return window.initLoopMarquee?.(path, label) || null;
  },

  _initSnapshotDisclosure(content) {
    const details = content.querySelector?.('.snapshot-raw details');
    const summary = details?.querySelector?.('summary');
    const panel = details?.querySelector?.('.snapshot-raw-panel');
    if (!details || !summary || !panel) return null;
    let expanded = details.open;
    let animation = null;
    const stopAnimation = () => {
      if (!animation) return;
      animation.onfinish = null;
      animation.cancel();
      animation = null;
    };
    const resetPanel = () => { panel.style.height = ''; panel.style.overflow = ''; };
    const toggle = event => {
      event.preventDefault();
      const fromHeight = details.open ? panel.getBoundingClientRect().height : 0;
      stopAnimation();
      expanded = !expanded;
      summary.setAttribute('aria-expanded', String(expanded));
      const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches;
      if (reduced || typeof panel.animate !== 'function') {
        details.open = expanded;
        resetPanel();
        return;
      }
      if (expanded) details.open = true;
      // Restore the natural size before measuring, even if the previous motion
      // was interrupted. No intermediate size is painted before the new effect.
      resetPanel();
      const bodyHeight = document.getElementById('configSnapshotBody')?.clientHeight || panel.scrollHeight;
      // A long YAML file can be much taller than the scrollable modal. Animate
      // only the visible height so its disclosure doesn't finish in a flash.
      const visibleHeight = Math.min(panel.scrollHeight, Math.max(200, bodyHeight));
      const from = Math.min(fromHeight, visibleHeight);
      const to = expanded ? visibleHeight : 0;
      if (Math.abs(from - to) < 1) {
        details.open = expanded;
        resetPanel();
        return;
      }
      panel.style.height = `${to}px`;
      panel.style.overflow = 'hidden';
      const current = panel.animate([{ height: `${from}px` }, { height: `${to}px` }], {
        duration: expanded ? 220 : 180,
        easing: 'cubic-bezier(.1, .78, .21, 1)',
      });
      animation = current;
      current.onfinish = () => {
        if (animation !== current) return;
        animation = null;
        details.open = expanded;
        resetPanel();
      };
    };
    summary.addEventListener('click', toggle);
    return () => { stopAnimation(); resetPanel(); summary.removeEventListener('click', toggle); };
  },

  showSnapshotModal(snapshot) {
    const content = document.getElementById('configSnapshotContent');
    if (!content) return;
    const t = (k, fb) => this.tMonitor(k, fb);

    let html = '';
    if (snapshot.config_warning || snapshot.reuse_error) html += '<p class="hist-warning">' + this.esc(snapshot.reuse_error || snapshot.config_warning) + '</p>';
    if (snapshot.params) {
      const p = snapshot.params;
      const present = value => value != null && String(value).trim() !== '';
      const basename = value => {
        const path = String(value);
        return path.replace(/\\/g, '/').replace(/\/+$/, '').split('/').pop() || path;
      };
      const model = this._monitorSnapshotParamModel(snapshot, t);
      const display = model.byField;
      const source = (...keys) => keys.map(key => display.get(key)).find(param => present(param?.raw));
      const sources = [
        [source('dit', 'pretrained_model_name_or_path')],
        [source('dataset_config', 'train_data_dir'), true],
        [source('network_weights')],
      ].filter(([param]) => param);
      const dimFromWeights = String(p.dim_from_weights).toLowerCase() === 'true';
      const stepsMode = p.krea_training_duration_mode === 'steps' || !(Number(p.max_train_epochs) > 0);
      const items = ['model_train_type', 'network_module', ...(p.network_module === 'lycoris.kohya' ? ['lycoris_algo'] : []),
        ...(dimFromWeights ? ['dim_from_weights'] : ['network_dim', 'network_alpha']),
        'learning_rate', 'optimizer_type', stepsMode ? 'max_train_steps' : 'max_train_epochs',
        'train_batch_size', 'gradient_accumulation_steps', 'resolution']
        .map(key => key === 'model_train_type' ? model.profileRow : display.get(key)).filter(param => present(param?.raw));

      if (sources.length || items.length) {
        html += '<div class="snapshot-overview">';
        if (sources.length) {
          html += '<dl class="snapshot-sources">';
          sources.forEach(([param, isDataset]) => {
            const value = param.raw;
            html += '<div><dt>' + this.esc(param.label) + '</dt>';
            if (isDataset) {
              html += '<dd class="snapshot-dataset-path" tabindex="0" title="' + this.esc(value) + '"><span class="snapshot-path-text">' + this.esc(value) + '</span></dd>';
            } else {
              html += '<dd title="' + this.esc(value) + '">' + this.esc(basename(value)) + '</dd>';
            }
            html += '</div>';
          });
          html += '</dl>';
        }
        if (items.length) {
          html += '<dl class="snapshot-params">';
          items.forEach(it => {
            html += '<div><dt>' + this.esc(it.label) + '</dt><dd title="' + this.esc(it.raw) + '">' + this.esc(it.value) + '</dd></div>';
          });
          html += '</dl>';
        }
        html += '</div>';
      }
    }
    if (snapshot.content) {
      html += '<div class="snapshot-raw"><details open><summary class="m-details-summary" aria-expanded="true"><svg class="snapshot-raw-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="m9 18 6-6-6-6"/></svg>' + this.esc(t('rawConfig')) + ' <span class="snapshot-format">' + this.esc((snapshot.config_format || 'toml').toUpperCase()) + '</span></summary>';
      const format = String(snapshot.config_format || 'toml').toLowerCase();
      const configHtml = format === 'yaml' || format === 'yml' ? this._highlightSnapshotYaml(snapshot.content) : this.esc(snapshot.content);
      html += '<div class="snapshot-raw-panel"><pre class="m-config-pre">' + this._renderSnapshotLines(snapshot.content, configHtml, format) + '</pre></div></details>';
      html += '<button type="button" class="btn btn-sm btn-ghost snapshot-raw-copy">' + this.esc(t('snapshotCopyRaw')) + '</button></div>';
    }

    this._snapshotCopyCleanup?.();
    this._snapshotCopyCleanup = null;
    this._snapshotPathCleanup?.();
    this._snapshotDisclosureCleanup?.();
    content.innerHTML = html;
    this._snapshotPathCleanup = this._initSnapshotPathScroll(content);
    this._snapshotDisclosureCleanup = this._initSnapshotDisclosure(content);
    content.querySelector?.('.snapshot-raw-copy')?.addEventListener?.('click', () => this.copyConfigContent());
    const pre = content.querySelector?.('.m-config-pre');
    if (pre && document.addEventListener) {
      const copyDocument = document;
      const onCopy = event => this._copySnapshotSelection(event, pre);
      copyDocument.addEventListener('copy', onCopy);
      this._snapshotCopyCleanup = () => copyDocument.removeEventListener('copy', onCopy);
    }
    const body = document.getElementById('configSnapshotBody');
    if (body) body.scrollTop = 0;
    content.scrollTop = 0;
    this._currentSnapshot = snapshot;
    this.configSnapshotRunDir = snapshot.run_dir || this.configSnapshotRunDir;
    this.configSnapshotLoading = false;
    this.configSnapshotError = '';
    this.configSnapshotOpen = true;
  },

  closeSnapshotModal() {
    this._snapshotCopyCleanup?.();
    this._snapshotCopyCleanup = null;
    this._snapshotPathCleanup?.();
    this._snapshotPathCleanup = null;
    this._snapshotDisclosureCleanup?.();
    this._snapshotDisclosureCleanup = null;
    ++this._snapshotRequestSeq;
    this._snapshotAbort?.abort();
    this._snapshotAbort = null;
    this.configSnapshotOpen = false;
    this.configSnapshotLoading = false;
  },

  cancelHistoryInteractions() {
    this._historyCardPointer = null;
    this.closeSnapshotModal();
    // A fetched configuration can be cancelled. Once applying starts, let the
    // form update finish atomically, but do not navigate away from the user's new page.
    if (!this._historyReuseApplying) {
      ++this._reuseRequestSeq;
      this._reuseAbort?.abort();
      this._reuseAbort = null;
      this.historyReuseBusy = '';
    }
    if (this.previewLightboxOpen) this.closePreviewLightbox();
  },

  copyConfigContent() {
    if (this._currentSnapshot?.content) return this.copyMonitorParamValue(this._currentSnapshot.content);
  },

  async reuseConfig(runDir, snapshot = null, resumeState = '', resumeStep = null) {
    if (this.historyReuseBusy || !runDir) return;
    const t = (k, fb) => this.tMonitor(k, fb);
    const seq = ++this._reuseRequestSeq;
    const request = this._beginConfigImport();
    this.historyReuseBusy = runDir;
    this._reuseAbort = new AbortController();
    let errorDetails = '';
    try {
      this.startProgress();
      // A cancelled or invalid snapshot can return before the fields arrive.
      // Keep snapshot errors first and only apply a fully validated import.
      const fields = window.loadTrainingFields();
      fields.catch(() => {});
      const j = snapshot ? { status: 'success', data: snapshot } : await this._fetchConfigSnapshot(runDir, this._reuseAbort.signal);
      if (seq !== this._reuseRequestSeq || !request.sourceIsCurrent()) return;
      if (j.status !== 'success' || !j.data?.reuse_params) {
        errorDetails = this.apiErrorDetails(j);
        throw new Error(j.data?.reuse_error || this.localizeApiError(j, 'monitor.configLoadError'));
      }
      const [, ready] = await Promise.all([fields, request.ready()]);
      if (!ready || seq !== this._reuseRequestSeq || !request.sourceIsCurrent()) return;
      this._ensureTrainingSession?.('train-basic');
      // When startup restore is disabled, some saved profiles are intentionally
      // absent from the in-memory undo snapshot. Keep their original storage
      // values too, so undo can recover a profile replaced by this import.
      const preserveUnloaded = this._preserveUnloadedTrainingDrafts ||
        (this.autoLoadHistory === false && !this._trainingSessionRoute);
      let storedDrafts = null;
      if (preserveUnloaded && typeof localStorage !== 'undefined') {
        try {
          storedDrafts = Object.fromEntries([
            'anima-form-train-basic', 'anima-form-profiles-train-basic',
            'anima-form-profile-sources-v1-train-basic',
          ].map(key => [key, localStorage.getItem(key)]));
        } catch (e) { /* Storage may be unavailable. */ }
      }
      const undo = JSON.parse(JSON.stringify({
        form: this.form, drafts: this._profileFormDrafts, sources: this._profileFieldSources,
        fieldSources: this._fieldSources,
        lockStashes: this._profileLockStashes || {},
        lockStash: this._lockStash || {},
        activeLockedKeys: this._profileActiveLockedKeys || {},
        activeLocked: this._activeLockedKeys || {},
        documentId: this._trainingDocumentId,
        formHistory: this.formHistory, formHistoryIdx: this.formHistoryIdx, formDefaults: this.formDefaults,
        storedDrafts, preserveUnloaded, editedProfiles: Array.from(this._sessionEditedProfiles || []),
      }));
      this._historyReuseApplying = true;
      // After a profile switch, navigation cancels only the redirect, not the pending form write.
      const applied = await this._applyImportedFlatConfig(j.data.reuse_params, request.isLatest);
      if (applied === false || !request.isLatest() || (applied && this.form !== applied)) return;
      if (resumeState) this.form.resume = resumeState;
      this._trainingDocumentId = null;
      this._historyReuseUndo = undo;
      const sourceName = j.data.name || runDir;
      this.historyReuseSource = sourceName;
      this.historyResumeMeta = resumeState ? { source: sourceName, step: resumeStep, path: resumeState } : null;
      const ignored = this._lastConfigImportIgnoredFields || [];
      const adjusted = this._lastConfigImportAdjustedFields || [];
      this.historyReuseWarning = [
        j.data.config_warning,
        adjusted.length ? this.t('common.importedWithCapabilityAdjustments').replace('{items}', this._formatImportCapabilityAdjustments?.(adjusted) || adjusted.map(item => `${item.key} → ${item.to}`).join(', ')) : '',
        ignored.length ? this.t('common.importedWithIgnoredFields').replace('{fields}', ignored.join(', ')) : '',
      ].filter(Boolean).join('\n');
      if (this.historyReuseWarning) this.toast(this.historyReuseWarning, 'warning');
      else if (!resumeState) this.toast(t('configLoaded'), 'success');
      if (request.isCurrent()) {
        if (this._routeScrollPositions) this._routeScrollPositions['train-basic'] = 0;
        this.navigate('train-basic');
      }
    } catch (e) {
      if (seq === this._reuseRequestSeq && request.isCurrent() && e.name !== 'AbortError') this.toast(e.message || t('configLoadError'), 'error', { details: errorDetails });
    } finally {
      if (seq === this._reuseRequestSeq) {
        this.historyReuseBusy = '';
        this._historyReuseApplying = false;
        this._reuseAbort = null;
        this.finishProgress();
      }
    }
  },

  reuseConfigFromSnapshot(runDir) {
    const snapshot = this._currentSnapshot;
    if (!snapshot?.reuse_params || this.historyReuseBusy) return;
    this.closeSnapshotModal();
    if (runDir) this.reuseConfig(runDir, snapshot);
  },

  dismissHistoryReuse() {
    this.historyReuseSource = '';
    this.historyReuseWarning = '';
    this.historyResumeMeta = null;
    this._historyReuseUndo = null;
  },

  async undoHistoryReuse() {
    const undo = this._historyReuseUndo;
    if (!undo || this.historyReuseBusy) return;
    this.historyReuseBusy = 'undo';
    this._historyReuseApplying = true;
    try {
      if (await this._applyImportedFlatConfig(undo.form, undefined, { skipCapabilityAdjust: true }) === false) return;
      this._profileFormDrafts = undo.drafts || {};
      this._profileFieldSources = undo.sources || {};
      this._fieldSources = undo.fieldSources || {};
      this._profileLockStashes = undo.lockStashes || {};
      const restoredType = this.form?.model_train_type || this._activeTrainType;
      this._lockStash = undo.lockStash
        ? { ...undo.lockStash }
        : (restoredType && this._profileLockStashes[restoredType] ? this._profileLockStashes[restoredType] : {});
      if (restoredType) this._profileLockStashes[restoredType] = this._lockStash;
      this._profileActiveLockedKeys = undo.activeLockedKeys || {};
      this._activeLockedKeys = undo.activeLocked
        ? { ...undo.activeLocked }
        : (restoredType && this._profileActiveLockedKeys[restoredType] ? this._profileActiveLockedKeys[restoredType] : {});
      if (restoredType) this._profileActiveLockedKeys[restoredType] = this._activeLockedKeys;
      this._trainingDocumentId = undo.documentId || null;
      if (undo.formDefaults) this.formDefaults = undo.formDefaults;
      this.formHistory = undo.formHistory || [this.formDefaults];
      this.formHistoryIdx = undo.formHistoryIdx ?? 0;
      if (undo.preserveUnloaded) this._sessionEditedProfiles = new Set(undo.editedProfiles || []);
      if (undo.storedDrafts && typeof localStorage !== 'undefined') {
        Object.entries(undo.storedDrafts).forEach(([key, value]) => {
          if (value === null) localStorage.removeItem(key);
          else localStorage.setItem(key, value);
        });
      } else {
        this._persistProfileDrafts?.();
        this._persistProfileFieldSources?.();
      }
      this.rebuildForm?.();
      this.dismissHistoryReuse();
      this.toast(this.t('monitor.historyReuseUndone'), 'success');
    } catch (e) {
      this.toast(this.t('monitor.restoreConfigError'), 'error');
    } finally {
      this.historyReuseBusy = '';
      this._historyReuseApplying = false;
    }
  },

};
