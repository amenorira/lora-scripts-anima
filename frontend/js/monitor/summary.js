/* 训练摘要、配置快照与数值动画；由 monitor-render.js 装配。 */
window.monitorSummaryMixin = {
  // ═══════════════════════════════════════════════════════════
  //  概览标签
  // ═══════════════════════════════════════════════════════════

  _patchOverviewStatus(root, d, t, isHistory) {
    if (!d || !root) return;
    const motionContext = [isHistory ? this.selectedRunDir : (this.liveTaskId || d.active_task?.id || 'live'), isHistory, this._shellLocale || ''].join('|');
    const animate = !isHistory && root.dataset.motionContext === motionContext;
    root.dataset.motionContext = motionContext;
    root._metricMotion = animate;
    const { state, completed, terminal, running } = this._summaryStatus(d, isHistory);
    const liveControl = !isHistory && this.liveTaskId && this.controlTask === this.liveTaskId ? this.controlState : null;
    const reported = liveControl?.progress;
    const paused = liveControl?.state === 'paused';
    const total = Number(d.total_steps) || 0;
    const step = completed && total ? total : (Number(d.step) || 0);
    const stepSlot = String(Math.max(total, step)).length + 'ch';
    if (root.style.getPropertyValue('--m-step-slot') !== stepSlot) root.style.setProperty('--m-step-slot', stepSlot);
    const rawPercent = d.percent != null ? Number(d.percent) : (total ? step / total * 100 : 0);
    const percent = completed ? 100 : Math.max(0, Math.min(100, Number.isFinite(rawPercent) ? rawPercent : 0));
    const lossSeries = this._summaryLossSeries();
    const lrSeries = window.selectMonitorLearningRateSeries(this.monitorLossSeries);
    const lrPoints = lrSeries && Array.isArray(lrSeries.points) ? lrSeries.points : [];
    const lrLatest = lrSeries && (lrSeries.latest != null ? Number(lrSeries.latest) : (lrPoints.length ? Number(lrPoints[lrPoints.length - 1].value) : null));
    const lrMax = lrSeries && (lrSeries.max != null ? Number(lrSeries.max) : (lrPoints.length ? Math.max(...lrPoints.map(point => Number(point.value)).filter(Number.isFinite)) : null));
    const lrRange = terminal && lrPoints.length >= 2 && Number.isFinite(lrMax) && Number.isFinite(lrLatest);
    const stateLabels = { RUNNING: t('trainingInProgress'), CREATED: t('created'), FINISHED: t('finished'), FAILED: t('statusFailed'), TERMINATED: t('terminated'), UNKNOWN: t('statusUnknown'), IDLE: t('standby') };
    const set = (key, value) => {
      const el = root.querySelector('[data-summary-field="' + key + '"]');
      if (el) {
        // 仅指标读数滚动；进度与说明文字直接更新，避免整块摘要都在跳动。
        if (['loss', 'lr', 'speed'].includes(key)) this._patchMonitorNumber(el, value, animate);
        else if (el.textContent !== String(value)) el.textContent = String(value);
      }
    };
    const status = root.querySelector('[data-summary-state]');
    if (status) {
      const command = liveControl?.command;
      const transition = running && command?.status === 'pending' && {pause:'pausing', resume:'resuming', stop:'stopping'}[command.action];
      const phase = transition || (running && paused ? 'paused' : state.toLowerCase());
      const label = transition || phase === 'paused' || phase === 'stopped' ? this.t('control.' + phase) : stateLabels[state] || state;
      status.dataset.phase = phase;
      if (status.textContent !== label) status.textContent = label;
    }
    const stop = root.querySelector('[data-summary-stop]');
    if (stop) stop.hidden = isHistory || !this._isActiveState(state);
    const errorBtn = root.querySelector('[data-summary-error-btn]');
    if (errorBtn) errorBtn.hidden = state !== 'FAILED';
    const toggle = root.querySelector('[data-summary-toggle]');
    if (toggle) {
      const allowed = running && liveControl?.allowed;
      const action = allowed && (allowed.includes('resume') ? 'resume' : allowed.includes('pause') ? 'pause' : '');
      toggle.hidden = !action;
      if (action) {
        toggle.dataset.action = action;
        toggle.classList.toggle('m-cmd-resume', action === 'resume');
        toggle.classList.toggle('btn-secondary', action !== 'resume');
        toggle.setAttribute('aria-label', this.t('control.' + action));
        const label = toggle.querySelector('span');
        const text = this.t('control.' + action + 'Button');
        if (label.textContent !== text) label.textContent = text;
      }
    }
    const notice = root.querySelector('[data-summary-notice]');
    if (notice) {
      // Only UNKNOWN (no progress body rendered) uses the fallback strip; run failures render inline in the status pill.
      const showUnknown = !isHistory && (this.realtimeTaskStateUnknown || state === 'UNKNOWN');
      notice.hidden = !showUnknown;
      notice.textContent = showUnknown ? t('taskStateUnknown') : '';
    }
    set('step', step + ' / ' + (total || '—') + ' ' + t('stepsUnit'));
    set('percent', Number.isInteger(percent) ? percent + '%' : percent.toFixed(1) + '%');
    const epochInfo = this._parseEpochProgress(d, total, step, completed, percent);
    const epoch = String(d.epoch ?? '—').trim() || '—';
    const epochProgress = epochInfo.totalEpochs > 0
      ? ((epochInfo.currentEpoch > 0 ? epochInfo.currentEpoch : '—') + '/' + epochInfo.totalEpochs)
      : epoch;
    set('epoch', t('epochProgress') + ' ' + epochProgress);
    const epochBar = root.querySelector('[data-summary-epoch-bar]');
    const epochFill = root.querySelector('[data-summary-epoch-fill]');
    const epochStepsEl = root.querySelector('[data-summary-field="epoch-steps"]');
    const showActiveEpochBar = epochInfo.currentEpoch > 0 && epochInfo.epochTotal > 0 && !completed;
    if (epochBar) epochBar.hidden = !showActiveEpochBar;
    if (epochFill && showActiveEpochBar) {
      const fillWidth = Math.round(epochInfo.epochFraction * 100) + '%';
      if (epochFill.style.width !== fillWidth) epochFill.style.width = fillWidth;
    }
    if (epochStepsEl) {
      let epochStepsText = '';
      if (showActiveEpochBar) {
        epochStepsText = t('epochStepsProgress')
          .replace('{step}', String(epochInfo.epochStep))
          .replace('{total}', String(epochInfo.epochTotal));
      } else if (epochInfo.stepsPerEpoch > 0 && epochInfo.totalEpochs > 0) {
        epochStepsText = t('stepsPerEpoch').replace('{n}', String(epochInfo.stepsPerEpoch));
      }
      epochStepsEl.hidden = !epochStepsText;
      if (epochStepsText && epochStepsEl.textContent !== epochStepsText) epochStepsEl.textContent = epochStepsText;
    }
    const live = running && !paused;
    const lossPoints = this._cleanLossPoints(lossSeries?.diagnostic_points?.length ? lossSeries.diagnostic_points : lossSeries?.points);
    const seriesLoss = lossPoints.at(-1);
    const metricsStep = reported?.metrics_step ?? reported?.step;
    const latestLoss = this._summaryCurrentLoss(reported, seriesLoss, lossSeries?.latest_wall_time);
    const avgLossSeries = this.monitorLossSeries.find(item => item.tag === 'loss/average');
    const avgLossPoints = this._cleanLossPoints(avgLossSeries?.diagnostic_points?.length ? avgLossSeries.diagnostic_points : avgLossSeries?.points);
    const latestAvgLoss = avgLossPoints.at(-1) || (Number.isFinite(avgLossSeries?.latest) ? { value: Number(avgLossSeries.latest) } : null);
    // 左卡在实时态按每次批次采样顺次推进（同一步的多次 micro-batch 也依次左推，不原地覆盖上下抽动）；
    // 缺少 loss/current 与当前读数时保持 null，允许迷你图回退到 avgLossSeries。
    const liveLossTape = !isHistory && (lossPoints.length || latestLoss)
      ? this._syncLiveLossTape(root, motionContext, lossPoints, latestLoss)
      : null;
    const shownLoss = isHistory ? latestLoss : (liveLossTape?.at(-1) || latestLoss);
    set('loss', shownLoss ? this._formatDiagnosticValue(shownLoss.value) : (d.loss != null ? d.loss : '—'));
    // 每次实际显示新采样时记录比较基准；批量到达的中间采样不冒充上次读数。
    const displayedLoss = root._displayedLoss;
    const sameLossContext = displayedLoss?.context === motionContext;
    const sampleChanged = !sameLossContext || displayedLoss.point?.id !== shownLoss?.id
      || (shownLoss?.id == null && (displayedLoss.point?.step !== shownLoss?.step || displayedLoss.point?.value !== shownLoss?.value));
    if (isHistory || sampleChanged) {
      root._displayedLoss = {
        context: motionContext,
        point: shownLoss,
        trend: this._summaryLossChange(lossSeries, isHistory ? undefined : (sameLossContext ? (displayedLoss.point ?? null) : null), shownLoss),
      };
    }
    const lossTrend = root._displayedLoss.trend;
    const lossChange = root.querySelector('[data-summary-loss-change]');
    if (lossChange) {
      lossChange.hidden = !lossTrend;
      if (lossTrend) this._patchLossChange(lossChange, lossTrend.percent, t(isHistory ? 'lossVsPreviousSample' : 'lossVsPreviousDisplay'), animate);
    }
    const lossMetaText = shownLoss ? t('lossUpdatedAt').replace('{n}', shownLoss.step) : t('recentLoss');
    set('loss-meta', lossMetaText);
    const showReportedLr = Number.isFinite(reported?.lr) && metricsStep >= (lrPoints.at(-1)?.step ?? 0);
    set('lr', this._formatLearningRate(showReportedLr ? reported.lr : lrLatest ?? (isHistory ? null : d.lr), '—'));
    const lrRangeEl = root.querySelector('[data-summary-field="lr-range"]');
    if (lrRangeEl) {
      lrRangeEl.hidden = !lrRange;
      if (lrRange) lrRangeEl.textContent = t('lrPeak') + ' ' + this._formatLearningRate(lrMax, '—');
    }
    set('lr-meta', this._summarySchedulerMeta(t, total) || (lrRange && completed && lrLatest === 0 ? t('schedulerFinished') : ''));
    const telemetrySamples = this._summaryTelemetrySamples(isHistory).samples;
    const latestSpeed = telemetrySamples.at(-1)?.speed;
    set('speed', latestSpeed || '—');
    const validSpeeds = telemetrySamples.map(sample => sample.speedSec).filter(value => Number.isFinite(value) && value > 0);
    const avgSpeedSec = validSpeeds.length >= 2 ? validSpeeds.reduce((sum, value) => sum + value, 0) / validSpeeds.length : null;
    const speedLabel = avgSpeedSec ? t('speedAvgShort').replace('{v}', this._formatSpeedFromSeconds(avgSpeedSec, latestSpeed))
      : t(!isHistory && running && !paused ? 'currentSpeed' : 'lastSpeed');
    set('speed-meta', speedLabel);
    this._patchSummaryTime(root, d, t, isHistory, animate);
    const progress = root.querySelector('[data-overview-progress]');
    if (progress) {
      progress.style.width = percent + '%';
      progress.parentElement.setAttribute('aria-valuenow', String(percent));
      progress.parentElement.classList.toggle('is-error', state === 'FAILED');
    }
    this._patchSummarySampling(root, d, liveControl, running, paused, isHistory, t);
    this._patchSummaryLossProfile(root, lossSeries || avgLossSeries, latestAvgLoss?.value ?? null, live, t, animate, liveLossTape);
    this._patchSummaryLrProfile(root, lrSeries, total, live, t);
    const matrixVersion = [this.lossDataVersion, this.trainParamsVersion, total, step, percent, d.epoch, d.steps_per_epoch, live, completed, motionContext].join('|');
    if (root.dataset.matrixVersion !== matrixVersion) {
      root.dataset.matrixVersion = matrixVersion;
      this._patchSummaryTimeViz(root, d, total, step, percent, completed, live, t, animate);
    }
    this._bindSummaryVizInteractions(root);
    this._patchSummaryTelemetry(root, t, isHistory, live);
    this._patchTrainingDiagnostics(root, t, d, isHistory);
  },

  _patchSummaryTime(root, d, t, isHistory, animate) {
    const { terminal, running } = this._summaryStatus(d, isHistory);
    const result = terminal && d.train_result;
    const paused = !isHistory && running && this.controlState?.state === 'paused';
    const elapsed = !isHistory && running && !paused ? this._observeMonitorClock(d) : this._monitorDurationSeconds(d.elapsed);
    const duration = this._formatMonitorDuration(result?.duration_str || d.elapsed || '—', result ? result.duration_sec : elapsed);
    const eta = d.eta ? this._formatMonitorDuration(d.eta) : '';
    const showRemaining = running && !paused && !!eta;
    const endedAt = result?.ended_at ? this._formatRunEndTime(result.ended_at) : '';
    const formattedEnd = endedAt ? String(endedAt).replace(/^(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})$/, '$1\n$2') : '';
    const timeMeta = showRemaining ? t('elapsed') + ' ' + duration : (formattedEnd ? t('endedAt') + ' ' + formattedEnd : '');
    for (const [key, value] of [
      ['time-label', t(showRemaining ? 'estimatedRemaining' : running ? 'elapsed' : 'totalDuration')],
      ['time', showRemaining ? eta : duration],
      ['time-meta', timeMeta],
    ]) {
      const element = root.querySelector('[data-summary-field="' + key + '"]');
      if (!element) continue;
      if (key === 'time') this._patchMonitorNumber(element, value, animate);
      else if (element.textContent !== value) element.textContent = value;
    }
  },

  _renderOverviewTab(d, t, isHistory) {
    let html = '';
    html += '<div class="m-overview-grid">';
    html += this._overviewMetricsHtml(d, t, isHistory);
    html += this._trainingDiagnosticsHtml(t);
    html += '</div>';
    return html + '<div data-overview-params>' + this._overviewParamsHtml(d, t, isHistory) + '</div>';
  },

  _overviewParamsHtml(d, t, isHistory) {
    if (this.trainParams.length) return this._parametersConsoleHtml(t, d);
    if (this._summaryStatus(d, isHistory).running) return '';
    return '<div class="m-console-card m-empty-params"><div class="m-card-heading"><span>' + this.esc(t('trainingConfig')) + '</span></div><div class="dashboard-empty dashboard-empty-compact"><p>' + this.esc(t(isHistory ? 'noSavedParams' : 'noParamsHint')) + '</p></div></div>';
  },

  _overviewMetricsHtml(d, t, isHistory) {
    const { state } = this._summaryStatus(d, isHistory);
    let html = '<section class="m-console-card m-overview-metrics">';
    html += '<div class="m-card-heading m-summary-heading"><div class="m-summary-title"><span>' + this.esc(t('runSummary')) + '</span>' + (isHistory ? '' : '<span class="m-summary-state" data-summary-state role="status"></span>') + '</div>';
    html += '<div class="m-summary-actions">';
    if (!isHistory) {
      html += `
        <button type="button" class="btn btn-sm btn-secondary m-summary-command" data-summary-toggle hidden
          :aria-disabled="controlSubmitting || controlState?.command?.status === 'pending' || trainingStopping === liveTaskId"
          @click="submitTrainingControl($el.dataset.action)">
          <svg viewBox="0 0 16 16" aria-hidden="true"><g class="m-icon-pause"><rect x="3.5" y="3" width="3.2" height="10" rx="0.8"/><rect x="9.3" y="3" width="3.2" height="10" rx="0.8"/></g><path class="m-icon-resume" d="M4.5 3.1a.6.6 0 0 1 .9-.52l8.1 4.9a.6.6 0 0 1 0 1.04l-8.1 4.9a.6.6 0 0 1-.9-.52z"/></svg><span></span>
        </button>
        <button type="button" class="btn btn-sm btn-secondary m-summary-command m-cmd-stop" data-summary-stop hidden aria-haspopup="dialog"
          aria-label="${this.esc(t('stopTraining'))}" :disabled="trainingStopping === (liveTaskId || taskId)" @click="stopTraining()">
          <svg viewBox="0 0 16 16" aria-hidden="true"><rect x="3.5" y="3.5" width="9" height="9" rx="1.2"/></svg><span>${this.esc(this.t('control.stopButton'))}</span>
        </button>`;
    }
    html += `<button type="button" class="btn btn-sm btn-secondary m-summary-command m-cmd-error-log" data-summary-error-btn hidden @click="openSummaryErrorLog()">${this.esc(t('viewErrorLog'))}</button>`;
    if (isHistory || this._isActiveState(state)) html += this._summaryActionMenuHtml(isHistory);
    html += '</div></div>';
    if (!isHistory) html += '<div class="m-summary-notice" data-summary-notice hidden role="alert"></div>';
    if (!isHistory && state === 'UNKNOWN') return html + '</section>';
    if (!isHistory && state === 'IDLE') {
      html += '<div class="m-idle-hero"><span class="m-idle-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v9l6 3"/><circle cx="12" cy="12" r="9"/></svg></span><div><strong>' + this.esc(t('noTraining')) + '</strong></div></div>';
      html += '<button type="button" class="btn btn-primary m-start-training" @click="navigate(\'train-basic\')">' + this.esc(t('goToTraining')) + '</button>';
      if (d.last_config && d.last_config.name) {
        const lc = d.last_config;
        html += '<div class="m-last-run"><span>' + this.esc(t('lastTraining')) + '</span><strong>' + this.esc(lc.name) + '</strong><small>' + this.esc([lc.model, t('historyLR') + ' ' + (lc.lr || '--'), t('historyEpochs') + ' ' + (lc.epochs || '--')].filter(Boolean).join(', ')) + '</small></div>';
      }
      html += '</section>';
      return html;
    }
    html += '<div class="m-summary-progress"><div class="m-summary-progress-top"><div class="m-summary-progress-label-row"><span>' + this.esc(t('overallProgress')) + '</span>';
    html += '<span class="m-sampling-inline" data-sampling-inline hidden role="status" aria-live="polite" @click="$el.classList.contains(\'is-clickable\') && openSummaryErrorLog($el.dataset.errorLine)" @keydown.enter.prevent="$el.classList.contains(\'is-clickable\') && openSummaryErrorLog($el.dataset.errorLine)" @keydown.space.prevent="$el.classList.contains(\'is-clickable\') && openSummaryErrorLog($el.dataset.errorLine)">'
      + '<span class="m-sampling-inline-icon" aria-hidden="true"><svg class="m-sampling-ring" data-sampling-ring viewBox="0 0 16 16">'
      + '<circle class="m-sampling-ring-track" cx="8" cy="8" r="5.6"/>'
      + '<circle class="m-sampling-ring-arc" data-sampling-ring-arc cx="8" cy="8" r="5.6"/>'
      + '</svg><svg class="m-sampling-alert-icon" data-sampling-alert-icon hidden viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="8" cy="8" r="6"/><path d="M8 5v3.5"/><circle cx="8" cy="11.2" r="0.65" fill="currentColor" stroke="none"/></svg></span>'
      + '<span class="m-sampling-inline-text" data-sampling-text></span>'
      + '<span class="m-sampling-inline-num" data-sampling-num hidden></span>'
      + '</span>';
    html += '</div><div class="m-summary-progress-figures"><strong data-summary-field="step"></strong><b data-summary-field="percent"></b></div></div>';
    html += '<div class="m-overview-progress" role="progressbar" aria-label="' + this.esc(t('overallProgress')) + '" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0"><i data-overview-progress></i></div>';
    html += '<div class="m-summary-progress-bottom"><div class="m-epoch-inline"><span data-summary-field="epoch"></span><span class="m-epoch-mini-bar" data-summary-epoch-bar hidden aria-hidden="true"><i data-summary-epoch-fill></i></span><span class="m-epoch-steps" data-summary-field="epoch-steps" hidden></span></div>';
    if (!isHistory) html += `<span role="status" x-text="controlTask === liveTaskId && controlState?.command?.status === 'pending' && ['save','save_state'].includes(controlState.command.action) ? t('control.' + controlState.command.action + 'Pending') : (controlState?.state === 'paused' && controlState.replica ? t('control.replica') : '')"></span>`;
    html += '</div></div>';
    html += '<div class="m-live-metrics">';
    html += this._summaryTileHtml('loss', t('currentLoss'), t('recentLoss'), t('lossPulseHint'));
    html += this._summaryTileHtml('lr', t('lr'), '', t('lrRecordedProfileHint'));
    html += this._summaryTileHtml('speed', t('speed'), t('currentSpeed'), t('speedCadenceHint'));
    html += this._summaryTileHtml('time', t('elapsed'), '');
    html += '</div></section>';
    return html;
  },

  _summaryActionMenuHtml(isHistory) {
    if (isHistory) {
      return `<button type="button" class="btn btn-sm btn-secondary m-summary-command" data-control-action="restore"
        x-show="runDetailData?.resume_state" x-cloak :disabled="!!historyReuseBusy"
        @click="reuseConfig(selectedRunDir, null, runDetailData.resume_state, runDetailData.resume_step)"
        x-text="runDetailData?.resume_step == null ? t('control.resumeFrom') : t('control.resumeStep').replace('{step}', runDetailData.resume_step)"></button>`;
    }
    const label = this.esc(this.t('control.more'));
    const visible = "liveTaskId && controlTask === liveTaskId && ['sample','save','save_state'].some(a => controlState?.allowed?.includes(a))";
    const sampleIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="1.5"/><path d="m4 17 5-5 3 3 3-4 6 7"/></svg>';
    const saveIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 2 2 7l10 5 10-5-10-5z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/></svg>';
    const stateIcon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>';
    const items = `<button type="button" role="menuitem" tabindex="-1" data-control-action="sample"
        x-show="controlState?.allowed?.includes('sample')"
        :disabled="controlSubmitting || controlState?.command?.status === 'pending'"
        @click="close(); openTrainingControl('sample')">${sampleIcon}<span x-text="t('control.previewTitle')"></span></button>
      <button type="button" role="menuitem" tabindex="-1" data-control-action="save"
        x-show="controlState?.allowed?.includes('save')"
        :disabled="controlSubmitting || controlState?.command?.status === 'pending'"
        @click="close(); submitTrainingControl('save')">${saveIcon}<span x-text="t('control.save')"></span></button>
      <button type="button" role="menuitem" tabindex="-1" data-control-action="save_state"
        x-show="controlState?.allowed?.includes('save_state')"
        :disabled="controlSubmitting || controlState?.command?.status === 'pending'"
        @click="close(); submitTrainingControl('save_state')">${stateIcon}<span x-text="t('control.save_state')"></span></button>`;
    return `<div class="m-summary-menu" x-data="actionMenu" x-show="${visible}" x-cloak :class="{open}" @keydown="key($event)" @focusout="focusOut($event)">
      <button type="button" class="btn btn-sm btn-secondary m-summary-command" data-summary-menu x-ref="trigger" title="${label}" aria-label="${label}" aria-haspopup="menu" :aria-expanded="open" aria-controls="summary-action-list" @click="toggle()">
        <svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="3.2" cy="8" r="1.35"/><circle cx="8" cy="8" r="1.35"/><circle cx="12.8" cy="8" r="1.35"/></svg>
      </button>
      <div id="summary-action-list" class="field-menu-popup" x-ref="menu" x-show="open" :class="{'is-positioned':positioned}" :inert="!open" role="menu" aria-label="${label}" x-cloak>${items}</div>
    </div>`;
  },

  // 所有卡片共用生命周期解释；状态只影响文案与交互，不改变曲线的指标定义。
  _summaryStatus(d, isHistory) {
    let state = isHistory ? 'UNKNOWN' : (d.state || 'IDLE');
    if (isHistory && d.train_result && d.train_result.status) {
      const status = String(d.train_result.status).toUpperCase();
      state = { COMPLETED: 'FINISHED', FINISHED: 'FINISHED', ERROR: 'FAILED', TIMEOUT: 'FAILED', FAILED: 'FAILED', TERMINATED: 'TERMINATED', STOPPED: 'STOPPED' }[status] || 'UNKNOWN';
    }
    return { state, running: state === 'RUNNING', completed: state === 'FINISHED', terminal: isHistory || ['FINISHED', 'FAILED', 'TERMINATED', 'STOPPED'].includes(state) };
  },

  openSummaryErrorLog(lineNo) {
    const target = Number(lineNo) || Number(this.logErrorLine) || 0;
    if (target > 0 && this.logTotal > 0 && typeof this._pauseLogFollow === 'function') {
      this._pauseLogFollow();
    }
    this.setMonitorTab?.('logs');
    if (target > 0 && typeof this.gotoLogLine === 'function') {
      void this.gotoLogLine(target);
    } else if (typeof this.setLogLevel === 'function' && (this.logErrorCount > 0 || this.logErrorLines > 0)) {
      this.setLogLevel('error');
    }
  },

  _classifySummaryError(d, isHistory, t) {
    const candidates = [];
    for (const src of [
      this.logErrorHeadline,
      !isHistory ? d?.error_msg : null,
      isHistory ? d?.train_result?.error : null,
    ]) {
      const text = String(src || '').trim();
      if (text && !candidates.includes(text)) candidates.push(text);
    }
    const line = Number(this.logErrorLine) || null;
    const matchers = [
      [/\b(?:cuda|hip)\s+out of memory\b|OutOfMemoryError/i, 'errSummaryOom'],
      [/ModuleNotFoundError|ImportError|DLL load failed|\btriton\b|\bflash_attn\b/i, 'errSummaryDependency'],
      [/loss became nan|\bnan\b.*(?:detected|loss|grad|abort)|nan or inf/i, 'errSummaryNan'],
      [/SafetensorError|state_dict|pre-scaled FP8|size mismatch|invalid header|deserializ/i, 'errSummaryWeightFormat'],
      [/UnidentifiedImageError|no captioned images|cache outputs changed|truncated|broken data stream/i, 'errSummaryDataset'],
      [/FileNotFoundError|No such file or directory|not found|cache.*missing/i, 'errSummaryFileMissing'],
      [/ValueError|unrecognized arguments|cannot be combined|TOMLDecodeError/i, 'errSummaryConfig'],
    ];
    let label = '';
    for (const text of candidates) {
      for (const [pattern, key] of matchers) {
        if (pattern.test(text)) {
          label = t(key);
          break;
        }
      }
      if (label) break;
    }
    if (!label) {
      for (const text of candidates) {
        const excMatch = text.match(/\b([A-Za-z_][\w.]*(?:Error|Exception))\b/);
        if (excMatch) {
          label = excMatch[1];
          break;
        }
      }
    }
    if (!label) {
      for (const text of candidates) {
        const exitMatch = text.match(/(?:exited with code|exit code)\s+(-?\d+)/i);
        if (exitMatch) {
          label = t('errSummaryExitCode').replace('{code}', exitMatch[1]);
          break;
        }
      }
    }
    if (!label && isHistory && Number.isInteger(d?.train_result?.exit_code) && d.train_result.exit_code !== 0) {
      label = t('errSummaryExitCode').replace('{code}', String(d.train_result.exit_code));
    }
    const detail = candidates[0] || '';
    if (!label) {
      if (detail) label = detail.length > 28 ? detail.slice(0, 27) + '…' : detail;
      else label = t('errSummaryGeneric');
    }
    return { label, line, detail };
  },

  _resolveSummarySamplingState(d, liveControl, running, paused, isHistory) {
    if (isHistory || !running || paused) return null;
    if (d?.sampling && d.sampling.phase) return d.sampling;
    const cmd = liveControl?.command;
    if (cmd && cmd.status === 'pending' && cmd.action === 'sample') {
      return {
        phase: cmd.phase === 'encoding' ? 'encoding' : 'queued',
        image_index: 0,
        image_total: null,
        step: 0,
        total_steps: 0,
      };
    }
    return null;
  },

  _resolveSummaryActivityState(d, liveControl, state, running, paused, isHistory) {
    if (isHistory || paused || (!this._isActiveState?.(state) && !running)) return null;
    const cmd = liveControl?.command;
    if (cmd && cmd.status === 'pending') {
      if (cmd.action === 'save') return { phase: 'saving_checkpoint', current: null, total: null, percent: null, unit: '' };
      if (cmd.action === 'save_state') return { phase: 'saving_state', current: null, total: null, percent: null, unit: '' };
    }
    if (d?.activity && d.activity.phase) return d.activity;
    if (state === 'CREATED') return { phase: 'starting', current: null, total: null, percent: null, unit: '' };
    return null;
  },

  _formatSummaryActivityPill(activity, t) {
    const phaseKeyMap = {
      starting: 'activityStarting',
      reading_captions: 'activityReadingCaptions',
      scanning_images: 'activityScanningImages',
      building_buckets: 'activityBuildingBuckets',
      checking_cache: 'activityCheckingCache',
      caching_latents: 'activityCachingLatents',
      caching_text: 'activityCachingText',
      encoding_prompts: 'activityEncodingPrompts',
      loading_text_encoder: 'activityLoadingTextEncoder',
      loading_vae: 'activityLoadingVae',
      loading_model: 'activityLoadingModel',
      quantizing_fp8: 'activityQuantizingFp8',
      merging_weights: 'activityMergingWeights',
      loading_lora: 'activityLoadingLora',
      preparing_optimizer: 'activityPreparingOptimizer',
      resuming_state: 'activityResumingState',
      compiling: 'activityCompiling',
      warming_up: 'activityWarmingUp',
      validating: 'activityValidating',
      saving_checkpoint: 'activitySavingCheckpoint',
      saving_state: 'activitySavingState',
    };
    const label = t(phaseKeyMap[activity.phase] || 'activityStarting');
    const cur = Number(activity.current);
    const tot = Number(activity.total);
    const pct = Number(activity.percent);
    const hasCount = Number.isFinite(cur) && Number.isFinite(tot) && tot > 0;
    const hasPct = Number.isFinite(pct) && pct >= 0;
    let numText = '';
    let determinatePct = null;

    if (activity.unit === 'percent' && hasPct) {
      numText = Math.min(100, Math.round(pct)) + '%';
      determinatePct = Math.max(0, Math.min(100, pct));
    } else if (hasCount) {
      numText = cur + '/' + tot;
      determinatePct = Math.max(0, Math.min(100, (cur * 100) / tot));
    } else if (activity.unit === 'batches' && Number.isFinite(cur) && cur > 0) {
      numText = t('activityBatches').replace('{n}', String(cur));
    }
    return { label, numText, determinatePct };
  },

  _patchSummarySampling(root, d, liveControl, running, paused, isHistory, t) {
    const inline = root.querySelector('[data-sampling-inline]');
    if (!inline) return;

    const { state } = this._summaryStatus(d, isHistory);
    const sampling = this._resolveSummarySamplingState(d, liveControl, running, paused, isHistory);
    const activity = sampling ? null : this._resolveSummaryActivityState(d, liveControl, state, running, paused, isHistory);
    const nonFatal = (!isHistory && running && !paused && !sampling && !activity && d?.non_fatal_warning)
      ? d.non_fatal_warning : null;
    const isFailed = state === 'FAILED';

    let mode = '';
    let label = '';
    let numText = '';
    let determinatePct = null;
    let titleText = '';
    let errorLine = '';

    if (isFailed) {
      const err = this._classifySummaryError(d, isHistory, t);
      mode = 'error';
      label = err.label;
      numText = err.line ? t('logLineAt').replace('{n}', String(err.line)) : '';
      titleText = err.detail || err.label;
      errorLine = err.line ? String(err.line) : '';
    } else if (sampling) {
      mode = 'progress';
      const phase = String(sampling.phase || 'sampling');
      const imageIndex = Number(sampling.image_index) || 0;
      const imageTotal = Number(sampling.image_total) || 0;
      const step = Number(sampling.step) || 0;
      const totalSteps = Number(sampling.total_steps) || 0;
      const multi = imageTotal > 1 && imageIndex > 0;
      const hasSteps = phase === 'sampling' && totalSteps > 0;

      if (phase === 'encoding') label = t('samplingEncoding');
      else if (phase === 'queued') label = t('samplingQueued');
      else if (phase === 'decoding') label = multi ? t('samplingDecodingCount').replace('{i}', imageIndex).replace('{n}', imageTotal) : t('samplingDecoding');
      else label = multi ? t('samplingRunningCount').replace('{i}', imageIndex).replace('{n}', imageTotal) : t('samplingRunning');

      if (hasSteps) {
        numText = t('samplingSteps').replace('{step}', step).replace('{total}', totalSteps);
        determinatePct = Math.max(0, Math.min(100, step * 100 / totalSteps));
      }
    } else if (activity) {
      mode = 'progress';
      const formatted = this._formatSummaryActivityPill(activity, t);
      label = formatted.label;
      numText = formatted.numText;
      determinatePct = formatted.determinatePct;
    } else if (nonFatal) {
      mode = 'warn';
      label = nonFatal.kind === 'sample_failed' ? t('warnLastSampleFailed') : (nonFatal.detail || t('warnNonFatal'));
      const warnLine = Number(nonFatal.line) || Number(this.logErrorLine) || 0;
      numText = warnLine > 0 ? t('logLineAt').replace('{n}', String(warnLine)) : '';
      titleText = nonFatal.detail || label;
      errorLine = warnLine > 0 ? String(warnLine) : '';
    }

    if (!mode) {
      if (!inline.hidden) inline.hidden = true;
      return;
    }
    if (inline.hidden) inline.hidden = false;

    const isAlert = mode === 'error' || mode === 'warn';
    inline.classList.toggle('is-error', mode === 'error');
    inline.classList.toggle('is-warn', mode === 'warn');
    inline.classList.toggle('is-clickable', isAlert);
    inline.setAttribute('role', isAlert ? 'button' : 'status');
    if (isAlert) {
      inline.setAttribute('tabindex', '0');
      if (titleText) inline.setAttribute('title', titleText);
      if (inline.dataset) inline.dataset.errorLine = errorLine;
    } else {
      inline.removeAttribute?.('tabindex');
      inline.removeAttribute?.('title');
      if (inline.dataset) delete inline.dataset.errorLine;
    }

    const textEl = inline.querySelector('[data-sampling-text]');
    if (textEl && textEl.textContent !== label) textEl.textContent = label;
    const numEl = inline.querySelector('[data-sampling-num]');
    if (numEl) {
      numEl.hidden = !numText;
      if (numText && numEl.textContent !== numText) numEl.textContent = numText;
    }

    const ring = inline.querySelector('[data-sampling-ring]');
    const arc = inline.querySelector('[data-sampling-ring-arc]');
    const alertIcon = inline.querySelector('[data-sampling-alert-icon]');
    if (alertIcon) alertIcon.hidden = !isAlert;
    if (ring) {
      ring.hidden = isAlert;
      if (!isAlert) {
        const indeterminate = determinatePct == null;
        ring.classList.toggle('is-spin', indeterminate);
        if (arc) {
          const circ = 2 * Math.PI * 5.6;
          const dasharray = indeterminate ? '12 24' : circ.toFixed(2);
          const dashoffset = indeterminate ? '0' : (circ * (1 - determinatePct / 100)).toFixed(2);
          if (arc.getAttribute('stroke-dasharray') !== dasharray) arc.setAttribute('stroke-dasharray', dasharray);
          if (arc.getAttribute('stroke-dashoffset') !== dashoffset) arc.setAttribute('stroke-dashoffset', dashoffset);
        }
      }
    }
  },

  _summaryTileHtml(key, label, meta, scaleHint = '') {
    let html = '<div class="m-live-metric m-live-metric-' + key + '"' + (scaleHint ? ' title="' + this.esc(scaleHint) + '"' : '') + '>';
    html += '<div class="m-metric-head"><span class="m-metric-label">' + this._monitorIconHtml(key) + '<span' + (key === 'time' ? ' data-summary-field="time-label"' : '') + '>' + this.esc(label) + '</span></span><span class="m-metric-hud" data-summary-hud aria-hidden="true"></span></div>';
    html += '<div class="m-metric-reading"><strong data-summary-field="' + key + '">—</strong>';
    if (key === 'loss') html += '<span class="m-metric-change" data-summary-loss-change hidden></span>';
    if (key === 'lr') html += '<span class="m-metric-range" data-summary-field="lr-range" hidden></span>';
    html += '</div><div class="m-metric-viz m-metric-viz-' + key + '" data-summary-viz="' + key + '" hidden></div>';
    html += '<small data-summary-field="' + key + '-meta">' + this.esc(meta) + '</small>';
    return html + '</div>';
  },

  _summaryTelemetrySamples(isHistory) {
    const source = [isHistory, isHistory ? this.selectedRunDir : (this.liveTaskId || this.monitorData?.active_task?.id || 'live')].join('|');
    const version = [source, isHistory ? this._runDetailRequestSeq : this._monitorPerfVersion].join('|');
    const samples = isHistory ? this.runDetailData?.perf_samples : this.monitorPerfSamples;
    return { version, samples: (samples || []).slice(-40) };
  },

  _formatSpeedFromSeconds(seconds, sampleText = '') {
    if (!Number.isFinite(seconds) || seconds <= 0) return '—';
    const preferItPerSec = /it\/s/i.test(String(sampleText || '')) || seconds < 1;
    if (preferItPerSec) return (1 / seconds).toFixed(2) + 'it/s';
    return seconds.toFixed(2) + 's/it';
  },

  _downsampleSeriesPoints(points, maxPoints = 72) {
    if (!Array.isArray(points) || points.length <= maxPoints) return points || [];
    const lastIndex = points.length - 1;
    let minIdx = 0, maxIdx = 0;
    for (let i = 1; i < points.length; i++) {
      if (points[i].value < points[minIdx].value) minIdx = i;
      if (points[i].value > points[maxIdx].value) maxIdx = i;
    }
    const indices = new Set([0, lastIndex, minIdx, maxIdx]);
    const stride = lastIndex / Math.max(1, maxPoints - 1);
    for (let i = 0; i < maxPoints; i++) indices.add(Math.min(lastIndex, Math.round(i * stride)));
    return Array.from(indices).sort((a, b) => a - b).map(i => points[i]);
  },

  // 单调限幅平滑样条：保证折线顺滑有机，且在预热拐点与平直段绝不过冲。
  _smoothSplinePath(coords, tension = 0.2) {
    if (!coords.length) return '';
    if (coords.length === 1) return `M${coords[0].x.toFixed(1)} ${coords[0].y.toFixed(1)}`;
    if (coords.length === 2) return `M${coords[0].x.toFixed(1)} ${coords[0].y.toFixed(1)} L${coords[1].x.toFixed(1)} ${coords[1].y.toFixed(1)}`;
    let d = `M${coords[0].x.toFixed(1)} ${coords[0].y.toFixed(1)}`;
    for (let i = 0; i < coords.length - 1; i++) {
      const p0 = coords[Math.max(0, i - 1)];
      const p1 = coords[i];
      const p2 = coords[i + 1];
      const p3 = coords[Math.min(coords.length - 1, i + 2)];
      const minY = Math.min(p1.y, p2.y);
      const maxY = Math.max(p1.y, p2.y);
      const cp1x = Math.min(p2.x, p1.x + (p2.x - p0.x) * tension);
      const cp1y = Math.max(minY, Math.min(maxY, p1.y + (p2.y - p0.y) * tension));
      const cp2x = Math.max(p1.x, p2.x - (p3.x - p1.x) * tension);
      const cp2y = Math.max(minY, Math.min(maxY, p2.y - (p3.y - p1.y) * tension));
      d += ` C${cp1x.toFixed(1)} ${cp1y.toFixed(1)} ${cp2x.toFixed(1)} ${cp2y.toFixed(1)} ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
    }
    return d;
  },

  // 与 CSS --ease-out: cubic-bezier(0.22, 1, 0.36, 1) 保持同频，避免 rAF 曲线与 CSS 动效脱节。
  _easeOutMonitor(t) {
    if (t <= 0) return 0;
    if (t >= 1) return 1;
    let u = t;
    for (let i = 0; i < 4; i++) {
      const inv = 1 - u;
      const x = 3 * inv * inv * u * 0.22 + 3 * inv * u * u * 0.36 + u * u * u;
      const dx = 3 * inv * inv * 0.22 + 6 * inv * u * (0.36 - 0.22) + 3 * u * u * (1 - 0.36);
      if (dx < 1e-6) break;
      u = Math.max(0, Math.min(1, u - (x - t) / dx));
    }
    return 1 - (1 - u) ** 3;
  },

  // 用同一纵轴投影移动微图的曲线、填充、端点与悬停标记。连续采样从屏幕当前帧接续。
  _transitionSummaryProjection(host, scale, offset, live, buildPainter) {
    const previous = host._summaryProjection;
    if (previous?.frame != null) cancelAnimationFrame(previous.frame);
    const state = {scale, offset, frame: null};
    host._summaryProjection = state;
    if (!previous || !live || !this._monitorMotionAllowed()
        || (previous.scale === scale && previous.offset === offset)) return;
    const paint = buildPainter();
    const start = performance.now();
    const frame = now => {
      state.frame = null;
      if (!host.isConnected || host.hidden || host._summaryProjection !== state) return;
      const fraction = this._monitorMotionAllowed() && !host.closest('[hidden]')
        ? Math.max(0, Math.min(1, (now - start) / 260)) : 1;
      const remaining = 1 - this._easeOutMonitor(fraction);
      state.scale = scale + (previous.scale - scale) * remaining;
      state.offset = offset + (previous.offset - offset) * remaining;
      paint(value => state.offset + value * state.scale);
      if (fraction < 1) state.frame = requestAnimationFrame(frame);
    };
    frame(start);
  },

  _summaryLrPainter(host, primary, future) {
    const line = host.querySelector('.m-lr-past');
    const area = host.querySelector('.m-lr-area');
    const forecast = host.querySelector('.m-lr-future');
    const markers = host.querySelectorAll('.m-lr-dot, .m-lr-pulse');
    const guides = host.querySelectorAll('.m-viz-guide'), dots = host.querySelectorAll('.m-viz-hover-dot');
    return project => {
      const toY = value => Math.max(0, Math.min(92, project(Math.max(0, value))));
      const coords = primary.map(point => ({x: point.x, y: toY(point.value)}));
      const last = coords.at(-1);
      const path = this._smoothSplinePath(coords, 0.14);
      line.setAttribute('d', path);
      area.setAttribute('d', path + ` L${last.x.toFixed(1)} 92 L${coords[0].x.toFixed(1)} 92 Z`);
      if (forecast && future.length >= 2) {
        forecast.setAttribute('d', this._smoothSplinePath(future.map(p => ({x: p.x, y: toY(p.value)})), 0.16));
      }
      markers.forEach(node => node.setAttribute('cy', last.y.toFixed(1)));
      coords.forEach(({y}, i) => {
        guides[i].setAttribute('y1', Math.max(10, y - 6).toFixed(1));
        dots[i].setAttribute('cy', y.toFixed(1));
      });
    };
  },

  // Match by sample id (monotonic batch seq in live mode, step in history) so each sample keeps its identity as the 30-point window moves.
  _transitionLossTrace(host, target, targetMean, live, paint) {
    const keyOf = p => p.id ?? p.step;
    const previous = host._lossTrace;
    const motion = live && this._monitorMotionAllowed();
    if (motion && previous && previous.targetMean === targetMean
        && previous.target.length === target.length && target.every((p, i) =>
          keyOf(p) === keyOf(previous.target[i]) && p.y === previous.target[i].y)) return;
    if (previous?.frame != null) cancelAnimationFrame(previous.frame);
    const state = {target, targetMean, points: target, mean: targetMean, frame: null};
    host._lossTrace = state;
    if (!motion || !previous || keyOf(previous.target.at(-1)) > keyOf(target.at(-1))
        || keyOf(previous.target.at(-1)) < keyOf(target[0])) {
      paint(target, targetMean);
      return;
    }
    const targetFirstKey = keyOf(target[0]);
    const newById = new Map(target.map(p => [keyOf(p), p]));
    // Frequent retargets can outlast the whole window. Drop departing points
    // once they are indistinguishable at the path's 0.1-unit precision.
    const old = [];
    for (const point of previous.points) {
      const last = old.at(-1);
      if (last && keyOf(point) < targetFirstKey && Math.abs(point.x - last.x) < .05
          && Math.abs(point.y - last.y) < .05) continue;
      old.push(point);
    }
    const oldById = new Map(old.map(p => [keyOf(p), p]));
    // New samples emerge from the previous tip. Departing samples merge into
    // the left edge. For a snapshot that backfills a gap, start on the segment.
    const position = (points, id) => {
      const i = points.findIndex(p => keyOf(p) >= id);
      if (i < 0) return points.at(-1);
      if (i === 0) return points[0];
      const a = points[i - 1], b = points[i];
      const f = (id - keyOf(a)) / (keyOf(b) - keyOf(a));
      return {x: a.x + (b.x - a.x) * f, y: a.y + (b.y - a.y) * f};
    };
    const ids = [...new Set([...oldById.keys(), ...newById.keys()])].sort((a, b) => a - b);
    const pairs = ids.map(id => {
      const src = newById.get(id) || oldById.get(id);
      return {
        id, step: src.step,
        from: oldById.get(id) || position(old, id),
        to: newById.get(id) || position(target, id),
      };
    });
    const start = performance.now();
    const frame = now => {
      state.frame = null;
      if (!host.isConnected || host._lossTrace !== state) return;
      const progress = this._monitorMotionAllowed() && !host.closest('[hidden]')
        ? Math.min(1, Math.max(0, (now - start) / 260)) : 1;
      const remaining = 1 - this._easeOutMonitor(progress);
      state.points = progress === 1 ? target : pairs.map(({id, step, from, to}) => ({
        id, step, x: to.x + (from.x - to.x) * remaining, y: to.y + (from.y - to.y) * remaining,
      }));
      state.mean = targetMean + (previous.mean - targetMean) * remaining;
      paint(state.points, state.mean);
      if (progress < 1) state.frame = requestAnimationFrame(frame);
    };
    frame(start);
  },

  _sameLossSampleValue(a, b) {
    if (!Number.isFinite(a) || !Number.isFinite(b)) return a === b;
    // TensorBoard 使用 float32，控制状态为 float64；过滤同一次采样的精度尾差。
    if (Math.abs(a - b) <= Math.max(1e-6, Math.abs(a) * 1e-5)) return true;
    return this._formatDiagnosticValue(a) === this._formatDiagnosticValue(b);
  },

  // 实时左卡按批次采样顺序推进（同一步的多次 micro-batch 依次左推，不原地覆盖上下抽动）。
  _syncLiveLossTape(root, context, seriesPoints, latestLoss, maxKeep = 31) {
    let tape = root._lossPulseTape;
    if (tape?.context !== context) {
      let seq = 0;
      const items = (seriesPoints || []).slice(-maxKeep).map(pt => ({
        id: ++seq,
        step: pt.step,
        value: pt.value,
        wall_time: Number.isFinite(pt.wall_time) ? pt.wall_time : null,
      }));
      tape = { context, seq, items };
      root._lossPulseTape = tape;
    }
    const pushPoint = (step, value, wallTime = null) => {
      tape.items.push({ id: ++tape.seq, step, value, wall_time: Number.isFinite(wallTime) ? wallTime : null });
      if (tape.items.length > maxKeep) tape.items.splice(0, tape.items.length - maxKeep);
    };
    let tail = tape.items.at(-1);
    if (seriesPoints?.length) {
      if (!tail) {
        for (const pt of seriesPoints.slice(-maxKeep)) pushPoint(pt.step, pt.value, pt.wall_time);
      } else {
        // 刷新/回填时若控制进度先于 HTTP 快照到达，把早于首点的历史采样补到采样带头部。
        const room = maxKeep - tape.items.length;
        if (room > 0) {
          const firstStep = tape.items[0].step;
          const prefix = seriesPoints.filter(pt => pt.step < firstStep).slice(-room);
          if (prefix.length) {
            const baseId = tape.items[0].id - prefix.length;
            tape.items.unshift(...prefix.map((pt, i) => ({
              id: baseId + i,
              step: pt.step,
              value: pt.value,
              wall_time: Number.isFinite(pt.wall_time) ? pt.wall_time : null,
            })));
          }
        }
        const lastStep = tail.step;
        const limitStep = Number.isFinite(latestLoss?.step) ? latestLoss.step : Infinity;
        for (const pt of seriesPoints) {
          if (pt.step > lastStep && pt.step < limitStep) pushPoint(pt.step, pt.value, pt.wall_time);
        }
      }
      tail = tape.items.at(-1);
    }
    if (latestLoss && Number.isFinite(latestLoss.step) && Number.isFinite(latestLoss.value)) {
      const latestTime = Number.isFinite(latestLoss.wall_time) ? latestLoss.wall_time : null;
      if (!tail || latestLoss.step > tail.step) {
        pushPoint(latestLoss.step, latestLoss.value, latestTime);
      } else if (latestLoss.step === tail.step) {
        // 忽略时间戳更旧的迟到回包，以及同一次采样的 float32/float64 尾数误差。
        const stale = latestTime !== null && tail.wall_time !== null && latestTime < tail.wall_time;
        if (!stale && !this._sameLossSampleValue(latestLoss.value, tail.value)) {
          pushPoint(latestLoss.step, latestLoss.value, latestTime);
        } else if (!stale && latestTime !== null && (tail.wall_time === null || latestTime > tail.wall_time)) {
          tail.wall_time = latestTime;
        }
      }
    }
    return tape.items;
  },

  // 青色 · 右下底边漫入式 Loss 平滑波形（左侧渐隐融入，无悬空底线）
  _patchSummaryLossProfile(root, series, avgValue, isLiveRunning, t, animate, liveTape = null) {
    const host = root.querySelector('[data-summary-viz="loss"]');
    if (!host) return;
    const source = series?.diagnostic_points?.length ? series.diagnostic_points : series?.points;
    const locale = this._shellLocale || '';
    const context = root.dataset.motionContext || '';
    const useTape = Array.isArray(liveTape);
    const tapeFirstId = useTape && liveTape.length ? liveTape[0].id : null;
    const tapeTailId = useTape && liveTape.length ? liveTape[liveTape.length - 1].id : null;
    const tapeLen = useTape ? liveTape.length : 0;
    const hasSvg = !!host.querySelector('.m-loss-profile-svg');
    const last = host._profile;
    if (last && last.context === context && last.locale === locale && last.live === isLiveRunning && last.useTape === useTape) {
      const sameTape = useTape && last.tapeFirstId === tapeFirstId && last.tapeTailId === tapeTailId && last.tapeLen === tapeLen;
      // 实时态无新采样进入时忽略 avgValue 单独微调，避免波形原地抖动；其他情况全字段比对。
      if ((isLiveRunning && hasSvg && sameTape)
          || (last.source === source && last.avgValue === avgValue && (!useTape || sameTape))) {
        return;
      }
    }
    host._profile = { source, avgValue, live: isLiveRunning, locale, context, useTape, tapeFirstId, tapeTailId, tapeLen };
    const maxPoints = 30;
    const cleaned = useTape
      ? liveTape
      : this._cleanLossPoints(source).map(pt => ({ id: pt.step, step: pt.step, value: pt.value }));
    const raw = cleaned.slice(-maxPoints);
    if (raw.length < 2) {
      if (host._lossTrace?.frame != null) cancelAnimationFrame(host._lossTrace.frame);
      host.hidden = true;
      host.innerHTML = '';
      delete host._lossPulseId;
      delete host._lossTrace;
      delete host._hoverIdx;
      host.closest?.('.m-live-metric')?.querySelector('[data-summary-hud]')?.classList.remove('is-visible');
      return;
    }
    // 因果两点平滑用于轮廓造型：每点仅依赖自身与前一点，新点到来时历史波形不回缩变形；悬停仍显示真实单步值。
    const prior = cleaned.length > maxPoints ? cleaned[cleaned.length - maxPoints - 1] : null;
    const display = raw.map((pt, i) => {
      const prev = i > 0 ? raw[i - 1].value : (prior ? prior.value : pt.value);
      const smooth = prev * 0.24 + pt.value * 0.76;
      return { id: pt.id, step: pt.step, value: pt.value, yVal: smooth };
    });
    const yVals = display.map(p => p.yVal);
    const meanVal = Number.isFinite(avgValue) ? avgValue : yVals.reduce((s, v) => s + v, 0) / yVals.length;
    const minV = Math.min(...yVals, meanVal);
    const maxV = Math.max(...yVals, meanVal);
    const pad = Math.max((maxV - minV) * 0.24, Math.abs(meanVal) * 0.1, 1e-6);
    const low = Math.max(0, minV - pad * 0.85);
    const high = maxV + pad;
    const span = Math.max(high - low, 1e-9);
    const vbW = 200, vbH = 92;
    const xStart = 6, xEnd = 188;
    const slotStep = (xEnd - xStart) / (maxPoints - 1);
    const toX = idx => xEnd - (display.length - 1 - idx) * slotStep;
    const toY = v => 72 - ((v - low) / span) * 42;
    const coords = display.map((pt, i) => ({ id: pt.id, x: toX(i), y: toY(pt.yVal), step: pt.step, value: pt.value }));
    const lastPt = coords[coords.length - 1];
    const meanY = Math.max(24, Math.min(76, toY(meanVal)));
    const gradId = 'm-loss-grad-' + (this.selectedRunDir ? 'h' : 'l');
    const guideId = 'm-loss-guide-' + (this.selectedRunDir ? 'h' : 'l');
    host.hidden = false;
    if (!host.querySelector('.m-loss-profile-svg')) {
      host.innerHTML = `<svg class="m-viz-svg m-loss-profile-svg" viewBox="0 0 ${vbW} ${vbH}" preserveAspectRatio="xMaxYMax meet" aria-hidden="true">
        <defs>
          <linearGradient id="${gradId}" gradientUnits="userSpaceOnUse" x1="0" y1="22" x2="0" y2="${vbH}">
            <stop offset="0%" stop-color="var(--accent)" stop-opacity=".1"/>
            <stop offset="100%" stop-color="var(--accent)" stop-opacity="0"/>
          </linearGradient>
          <linearGradient id="${guideId}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="var(--accent)" stop-opacity=".72"/>
            <stop offset="100%" stop-color="var(--accent)" stop-opacity="0"/>
          </linearGradient>
        </defs>
        <line class="m-loss-mean-line" x1="${xStart}" x2="${xEnd}"/>
        <path class="m-loss-area" fill="url(#${gradId})"/>
        <path class="m-loss-line"/>
        <g class="m-loss-tip">
          <circle class="m-loss-pulse" cx="0" cy="0" r="5.6"/>
          <circle class="m-loss-dot" cx="0" cy="0" r="2.9"/>
        </g>
        <g data-loss-hits></g>
      </svg>`;
    }
    const tip = host.querySelector('.m-loss-tip');
    const pulse = host.querySelector('.m-loss-pulse');
    pulse.style.display = isLiveRunning ? '' : 'none';
    const dot = host.querySelector('.m-loss-dot');
    const line = host.querySelector('.m-loss-line');
    const area = host.querySelector('.m-loss-area');
    const mean = host.querySelector('.m-loss-mean-line');
    const hits = host.querySelector('[data-loss-hits]');
    const existing = new Map(Array.from(hits.children, node => [Number(node.dataset.vizIdx), node]));
    const markers = new Map();
    host._hudIndexChars = String(Math.round(lastPt.step)).length;
    host._hudValueChars = 0;
    for (const pt of coords) {
      let item = existing.get(pt.id);
      if (!item) {
        hits.insertAdjacentHTML('beforeend', `<g class="m-viz-item" data-viz-kind="step"><rect class="m-viz-hit" y="14" height="${vbH - 14}"/><line class="m-viz-guide" y2="${vbH}" stroke="url(#${guideId})"/><circle class="m-viz-hover-dot is-loss" r="3.4"/></g>`);
        item = hits.lastElementChild;
        item.dataset.vizIdx = String(pt.id);
      }
      existing.delete(pt.id);
      const stepText = String(Math.round(pt.step));
      if (item.dataset.vizNum !== stepText) item.dataset.vizNum = stepText;
      const value = this._formatDiagnosticValue(pt.value);
      if (item.dataset.vizVal !== value) item.dataset.vizVal = value;
      host._hudValueChars = Math.max(host._hudValueChars, value.length);
      markers.set(pt.id, item.children);
    }
    for (const item of existing.values()) item.remove();
    if (!markers.has(Number(host._hoverIdx))) delete host._hoverIdx;
    const tile = host.closest?.('.m-live-metric');
    if (tile) {
      const avgNote = Number.isFinite(avgValue) ? ' (' + t('lossAvgShort').replace('{v}', this._formatDiagnosticValue(avgValue)) + ')' : '';
      tile.setAttribute('title', t('lossPulseHint') + avgNote);
    }
    this._transitionLossTrace(host, coords, meanY, isLiveRunning && animate, (points, guideY) => {
      const path = this._smoothSplinePath(points, .2);
      const firstX = points[0].x.toFixed(1);
      line.setAttribute('d', path);
      area.setAttribute('d', path + ` L${xEnd} ${vbH} L${firstX} ${vbH} Z`);
      mean.setAttribute('x1', firstX);
      mean.setAttribute('y1', guideY.toFixed(1));
      mean.setAttribute('y2', guideY.toFixed(1));
      tip?.setAttribute('transform', `translate(${xEnd} ${points.at(-1).y.toFixed(1)})`);
      points.forEach((pt, i) => {
        const marker = markers.get(pt.id ?? pt.step);
        if (!marker) return;
        const {x, y} = pt;
        const [hit, guide, hoverDot] = marker;
        const left = i ? (points[i - 1].x + x) / 2 : Math.max(xStart, x - slotStep / 2);
        const right = i + 1 < points.length ? (points[i + 1].x + x) / 2 : xEnd;
        hit.setAttribute('x', left.toFixed(1));
        hit.setAttribute('width', (right - left).toFixed(1));
        guide.setAttribute('x1', x.toFixed(1));
        guide.setAttribute('x2', x.toFixed(1));
        guide.setAttribute('y1', Math.max(16, y - 6).toFixed(1));
        hoverDot.setAttribute('cx', x.toFixed(1));
        hoverDot.setAttribute('cy', y.toFixed(1));
      });
    });
    this._restoreSummaryVizHover(host);
    if (animate && isLiveRunning && lastPt.id > host._lossPulseId && this._monitorMotionAllowed()) {
      for (const anim of dot?.getAnimations?.() || []) anim.cancel();
      dot?.animate?.(
        [{ transform: 'scale(1.45)', opacity: .72 }, { transform: 'scale(1)', opacity: 1 }],
        { duration: 260, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' }
      );
    }
    host._lossPulseId = lastPt.id;
  },

  // 紫色 · 学习率全程调度曲线（确定性调度器预测虚线轨迹 + 实线已记录轨迹）
  _projectLrSchedule(lrPoints, totalSteps) {
    if (!lrPoints.length || !totalSteps) return [];
    const last = lrPoints[lrPoints.length - 1];
    if (!Number.isFinite(last.step) || !Number.isFinite(last.value) || last.step >= totalSteps) return [];
    const { params, scheduler, rawWarmup, optimizer, adaptive, parameterScaled } = this._summarySchedule();
    if (adaptive || parameterScaled || optimizer.endsWith('schedulefree') || params.get('lr_scheduler_type')) return [];
    if (!['constant', 'constant_with_warmup', 'linear', 'cosine', 'cosine_with_restarts', 'polynomial', 'inverse_sqrt'].includes(scheduler)) return [];
    for (const key of params.keys()) {
      if (key.startsWith('lr_scheduler_args.') && !(scheduler === 'polynomial' && key === 'lr_scheduler_args.lr_end')) return [];
    }
    const run = this.selectedRunDir ? this.runDetailData : this.monitorData;
    if (!run?.gpu_processes && (rawWarmup > 0 || scheduler === 'inverse_sqrt')) return [];
    const schedulerSteps = totalSteps * (run?.gpu_processes || 1);
    const warmup = rawWarmup > 0 && rawWarmup < 1 ? Math.floor(rawWarmup * schedulerSteps) : rawWarmup;
    const curve = {
      scheduler, totalSteps: schedulerSteps, warmupFraction: warmup / schedulerSteps,
      cycles: Number(params.get('lr_scheduler_num_cycles') ?? 1),
      power: Number(params.get('lr_scheduler_power') ?? 1),
      timescale: Number(params.get('lr_scheduler_timescale') ?? (warmup || 10000)),
      endRatio: Number(params.get('lr_scheduler_args.lr_end') ?? 1e-7) / Number(params.get('learning_rate')),
    };
    if (scheduler === 'polynomial' && !(curve.endRatio >= 0 && curve.endRatio < 1 && curve.power > 0 && warmup < schedulerSteps)) return [];
    const factorAt = step => window.trainingLrPreviewMixin._lrPreviewMultiplier(step / totalSteps, curve);
    const scale = last.value / factorAt(last.step);
    if (!Number.isFinite(scale) || scale <= 0) return [];
    const steps = new Set([totalSteps]);
    const add = step => { if (step > last.step && step <= totalSteps) steps.add(step); };
    for (let i = 1; i < 24; i++) add(last.step + (totalSteps - last.step) * i / 24);
    const warmupEnd = totalSteps * curve.warmupFraction;
    add(warmupEnd);
    if (scheduler === 'cosine_with_restarts' && warmupEnd < totalSteps) {
      const period = (totalSteps - warmupEnd) / curve.cycles;
      const first = Math.max(0, Math.floor((last.step - warmupEnd) / period));
      if (!Number.isSafeInteger(curve.cycles) || curve.cycles < 1 || curve.cycles - first > 24) return [];
      for (let i = first; i < curve.cycles; i++) {
        const start = warmupEnd + i * period;
        add(Math.ceil(start));
        add(start + period / 2);
        add(Math.ceil(warmupEnd + (i + 1) * period) - 1);
      }
    }
    return [last, ...Array.from(steps).sort((a, b) => a - b).map(step => ({step, value: factorAt(step) * scale}))];
  },

  _summaryLrHitEdges(points, xStart, xEnd) {
    const radius = 6;
    const minWidth = 3;
    const edgePadding = gap => gap < minWidth ? radius : Math.min(radius, gap / 2);
    const edges = [Math.max(xStart, points[0].x - edgePadding(points[1].x - points[0].x))];
    for (let i = 1; i < points.length; i++) edges.push((points[i - 1].x + points[i].x) / 2);
    edges.push(Math.min(xEnd, points.at(-1).x + edgePadding(points.at(-1).x - points.at(-2).x)));

    // Share a small neighborhood when several samples land on the same screen pixel.
    // Keep the midpoint boundaries to neighboring, well-separated samples.
    for (let first = 0; first < points.length;) {
      let last = first;
      while (last + 1 < points.length && points[last + 1].x - points[last].x < minWidth) last++;
      if (last > first) {
        let left = Math.max(edges[first], points[first].x - radius);
        const right = Math.min(edges[last + 1], points[last].x + radius);
        const width = Math.min(minWidth, (right - left) / (last - first + 1));
        for (let i = first + 1; i <= last; i++) {
          left = Math.min(right - (last - i + 1) * width, Math.max(left + width, edges[i]));
          edges[i] = left;
        }
      }
      first = last + 1;
    }
    return edges;
  },

  _patchSummaryLrProfile(root, lrSeries, totalSteps, isLiveRunning, t) {
    const host = root.querySelector('[data-summary-viz="lr"]');
    if (!host) return;
    const source = lrSeries?.points || lrSeries?.diagnostic_points;
    const run = this.selectedRunDir ? this.runDetailData : this.monitorData;
    const version = [totalSteps, run?.gpu_processes, this.trainParamsVersion, isLiveRunning, this._shellLocale || ''].join('|');
    if (host._profile?.version === version && host._profile.source === source) return;
    host._profile = { source, version };
    const allPoints = this._cleanLossPoints(source);
    if (allPoints.length < 2) {
      if (host._summaryProjection?.frame != null) cancelAnimationFrame(host._summaryProjection.frame);
      host.hidden = true;
      host.innerHTML = '';
      delete host._summaryProjection;
      delete host._hoverIdx;
      const tile = host.closest?.('.m-live-metric');
      tile?.querySelector('[data-summary-hud]')?.classList.remove('is-visible');
      tile?.removeAttribute('title');
      return;
    }
    const past = this._downsampleSeriesPoints(allPoints, 64);
    const future = this._projectLrSchedule(past, totalSteps);
    const minStep = past[0].step <= Math.max(20, (totalSteps || 0) * 0.08) ? 0 : past[0].step;
    let maxStep;
    if (totalSteps > 0) {
      maxStep = Math.max(totalSteps, past[past.length - 1].step, minStep + 1);
    } else {
      const stepPitch = this._medianStepPitch(past);
      maxStep = Math.max(past[past.length - 1].step, minStep + stepPitch * 29, minStep + 1);
    }
    const maxVal = Math.max(...past.map(p => p.value), ...future.map(p => p.value), 1e-12) * 1.15;
    const vbW = 200, vbH = 92;
    const xStart = 6, xEnd = 188;
    const toX = s => xStart + ((s - minStep) / (maxStep - minStep)) * (xEnd - xStart);
    const toY = v => 72 - (Math.max(0, v) / maxVal) * 52;
    const pastCoords = past.map(p => ({ x: toX(p.step), y: toY(p.value), step: p.step, value: p.value }));
    const pastD = this._smoothSplinePath(pastCoords, 0.14);
    const lastPt = pastCoords[pastCoords.length - 1];
    const firstPt = pastCoords[0];
    const areaD = pastD + ` L${lastPt.x.toFixed(1)} ${vbH} L${firstPt.x.toFixed(1)} ${vbH} Z`;
    const futureCoords = future.map(p => ({ x: toX(p.step), y: toY(p.value), value: p.value }));
    const futureD = futureCoords.length >= 2 ? this._smoothSplinePath(futureCoords, 0.16) : '';
    const gradId = 'm-lr-grad-' + (this.selectedRunDir ? 'h' : 'l');
    const guideId = 'm-lr-guide-' + (this.selectedRunDir ? 'h' : 'l');
    host._hudIndexChars = String(Math.round(maxStep)).length;
    host._hudValueChars = 0;
    const hitEdges = this._summaryLrHitEdges(pastCoords, xStart, xEnd);
    const lrHits = pastCoords.map((pt, idx) => {
      const v = this._formatLearningRate(pt.value, '—');
      host._hudValueChars = Math.max(host._hudValueChars, v.length);
      const left = hitEdges[idx];
      const width = hitEdges[idx + 1] - left;
      return `<g class="m-viz-item" data-viz-idx="${idx}" data-viz-kind="step" data-viz-num="${Math.round(pt.step)}" data-viz-val="${this.esc(v)}"><rect class="m-viz-hit" x="${left}" y="6" width="${width}" height="${vbH - 6}"/><line class="m-viz-guide" x1="${pt.x.toFixed(1)}" x2="${pt.x.toFixed(1)}" y1="${Math.max(10, pt.y - 6).toFixed(1)}" y2="${vbH}" stroke="url(#${guideId})"/><circle class="m-viz-hover-dot is-lr" cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="3.4"/></g>`;
    }).join('');
    host.hidden = false;
    const existingSvg = host.querySelector('.m-lr-profile-svg');
    if (existingSvg && existingSvg.querySelector('[data-lr-hits]') && typeof document?.createElementNS === 'function') {
      existingSvg.querySelector('.m-lr-area')?.setAttribute('d', areaD);
      const futureEl = existingSvg.querySelector('.m-lr-future');
      if (futureEl) {
        if (futureD) { futureEl.setAttribute('d', futureD); futureEl.removeAttribute('display'); }
        else futureEl.setAttribute('display', 'none');
      }
      existingSvg.querySelector('.m-lr-past')?.setAttribute('d', pastD);
      const dotEl = existingSvg.querySelector('.m-lr-dot');
      if (dotEl) { dotEl.setAttribute('cx', lastPt.x.toFixed(1)); dotEl.setAttribute('cy', lastPt.y.toFixed(1)); }
      let pulseEl = existingSvg.querySelector('.m-lr-pulse');
      if (isLiveRunning) {
        if (!pulseEl && dotEl) {
          pulseEl = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
          pulseEl.setAttribute('class', 'm-lr-pulse');
          pulseEl.setAttribute('r', '5.6');
          existingSvg.insertBefore(pulseEl, dotEl);
        }
        if (pulseEl) { pulseEl.setAttribute('cx', lastPt.x.toFixed(1)); pulseEl.setAttribute('cy', lastPt.y.toFixed(1)); }
      } else if (pulseEl) {
        pulseEl.remove();
      }
      const hitsGroup = existingSvg.querySelector('[data-lr-hits]');
      if (hitsGroup) hitsGroup.innerHTML = lrHits;
    } else {
      host.innerHTML = `<svg class="m-viz-svg m-lr-profile-svg" viewBox="0 0 ${vbW} ${vbH}" preserveAspectRatio="xMaxYMax meet" aria-hidden="true">
        <defs>
          <linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="var(--section-training)" stop-opacity=".1"/>
            <stop offset="100%" stop-color="var(--section-training)" stop-opacity="0"/>
          </linearGradient>
          <linearGradient id="${guideId}" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="var(--lr-viz-color)" stop-opacity=".72"/>
            <stop offset="100%" stop-color="var(--lr-viz-color)" stop-opacity="0"/>
          </linearGradient>
        </defs>
        <path class="m-lr-area" fill="url(#${gradId})" d="${areaD}"/>
        <path class="m-lr-future" d="${futureD}"${futureD ? '' : ' display="none"'}/>
        <path class="m-lr-past" d="${pastD}"/>
        ${isLiveRunning ? `<circle class="m-lr-pulse" cx="${lastPt.x.toFixed(1)}" cy="${lastPt.y.toFixed(1)}" r="5.6"/>` : ''}
        <circle class="m-lr-dot" cx="${lastPt.x.toFixed(1)}" cy="${lastPt.y.toFixed(1)}" r="2.9"/>
        <g data-lr-hits>${lrHits}</g>
      </svg>`;
    }
    const tile = host.closest?.('.m-live-metric');
    if (tile) tile.setAttribute('title', t(futureD ? 'lrScheduleProfileHint' : 'lrRecordedProfileHint'));
    this._transitionSummaryProjection(host, -52 / maxVal, 72, isLiveRunning && root._metricMotion,
      () => this._summaryLrPainter(host, pastCoords, futureCoords));
    this._restoreSummaryVizHover(host);
  },

  // 近期速度趋势，掉速的采样点标黄。
  _patchSummaryTelemetry(root, t, isHistory, isLiveRunning) {
    const telemetry = this._summaryTelemetrySamples(isHistory);
    const version = [telemetry.version, isLiveRunning ? 1 : 0, this._shellLocale || ''].join('|');
    if (root.dataset.telemetryVersion === version) return;
    root.dataset.telemetryVersion = version;
    const host = root.querySelector('[data-summary-viz="speed"]');
    if (!host) return;
    const samples = telemetry.samples.filter(s => Number.isFinite(s.speedSec) && s.speedSec > 0).slice(-26);
    const tile = host.closest?.('.m-live-metric');
    if (samples.length < 2) {
      host.hidden = true;
      host.innerHTML = '';
      delete host._speedStep;
      tile?.removeAttribute('title');
      return;
    }

    let svg = host.querySelector('.m-speed-profile-svg');
    host._hudIndexChars = String(samples.at(-1)?.step || 0).length;
    host._hudValueChars = 0;
    const rates = samples.map(s => 1 / s.speedSec);
    const avgRate = rates.reduce((sum, rate) => sum + rate, 0) / rates.length;
    const vbW = 200, vbH = 92;
    const maxBarH = 62;
    const baseBarH = 44;
    const count = rates.length;
    const barW = 3.8;
    const xRight = 188;
    const stepX = Math.min(7.2, (xRight - 10) / Math.max(1, count - 1));
    const xStart = xRight - stepX * (count - 1);
    const gradId = 'm-speed-bar-grad-' + (isHistory ? 'h' : 'l');
    const slowGradId = 'm-speed-slow-grad-' + (isHistory ? 'h' : 'l');
    if (!svg) {
      host.insertAdjacentHTML('afterbegin', `<svg class="m-viz-svg m-speed-profile-svg" viewBox="0 0 ${vbW} ${vbH}" preserveAspectRatio="xMaxYMax meet" aria-hidden="true">
      <defs>
        <linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="var(--speed-viz-color)" stop-opacity=".72"/>
          <stop offset="68%" stop-color="var(--speed-viz-color)" stop-opacity=".24"/>
          <stop offset="100%" stop-color="var(--speed-viz-color)" stop-opacity="0"/>
        </linearGradient>
        <linearGradient id="${slowGradId}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="var(--warning)" stop-opacity=".8"/>
          <stop offset="68%" stop-color="var(--warning)" stop-opacity=".24"/>
          <stop offset="100%" stop-color="var(--warning)" stop-opacity="0"/>
        </linearGradient>
      </defs>
      <g data-speed-bars></g>
    </svg>`);
      svg = host.querySelector('.m-speed-profile-svg');
    }
    svg.classList.toggle('is-live', isLiveRunning);
    const bars = svg.querySelector('[data-speed-bars]');
    const keys = samples.map(s => String(s.step));
    const visible = new Set(keys);
    for (const item of Array.from(bars.children)) {
      if (!visible.has(item._sampleKey)) item.remove();
    }
    const previous = new Map(Array.from(bars.children, bar => [bar._sampleKey, bar]));
    let next = bars.firstElementChild;
    samples.forEach((sample, idx) => {
      const key = keys[idx];
      let item = previous.get(key);
      if (!item) {
        item = document.createElementNS(svg.namespaceURI, 'g');
        item.setAttribute('class', 'm-viz-item m-speed-bar-item');
        item.dataset.vizKind = 'step';
        item._sampleKey = key;
        item.innerHTML = `<rect class="m-viz-hit" y="10"/><rect class="m-speed-bar" x="${-barW / 2}" width="${barW}" rx="1.9"/><circle class="m-speed-hover-dot" cx="0" r="2"/>`;
      }
      if (item === next) next = next.nextElementSibling;
      else bars.insertBefore(item, next);
      const rel = rates[idx] / Math.max(avgRate, 1e-6);
      const barH = Math.max(12, Math.min(maxBarH, baseBarH + (rel - 1) * baseBarH * 1.45));
      const y = vbH - barH;
      const value = sample.speed;
      const [hit, bar, dot] = item.children;
      item.style.transform = `translateX(${(xStart + idx * stepX).toFixed(1)}px)`;
      item.classList.toggle('is-latest', idx === count - 1);
      item.classList.toggle('is-slow', rel < 0.8);
      item.dataset.vizIdx = String(idx);
      item.dataset.vizNum = String(Math.round(sample.step));
      item.dataset.vizVal = value;
      host._hudValueChars = Math.max(host._hudValueChars, value.length);
      hit.setAttribute('x', (-stepX / 2).toFixed(1));
      hit.setAttribute('width', Math.max(stepX, barW + 2).toFixed(1));
      hit.setAttribute('height', String(vbH - 10));
      bar.setAttribute('y', y.toFixed(1));
      bar.setAttribute('height', barH.toFixed(1));
      bar.setAttribute('fill', `url(#${rel < 0.8 ? slowGradId : gradId})`);
      bar.style.setProperty('--bar-alpha', (0.46 + idx / (count - 1) * 0.52).toFixed(2));
      dot.setAttribute('cy', Math.max(12, y - 5).toFixed(1));
    });
    host.hidden = false;
    tile?.setAttribute('title', t('speedCadenceHint'));
    this._restoreSummaryVizHover(host);
    const latestStep = samples.at(-1)?.step;
    if (isLiveRunning && latestStep > host._speedStep && this._monitorMotionAllowed()) {
      host.querySelector('.m-speed-bar-item.is-latest .m-speed-bar')?.animate?.(
        [{ transform: 'scaleY(0.76)', opacity: .65 }, { transform: 'scaleY(1)', opacity: 1 }],
        { duration: 260, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' }
      );
    }
    host._speedStep = latestStep;
  },

  _parseEpochProgress(d, totalSteps, step, completed, percent) {
    const raw = String(d.epoch ?? '').trim();
    const match = raw.match(/^(\d+)\s*(?:\/\s*(\d+))?$/);
    const paramEpochs = Number((this.trainParams || []).find(param => param.key === 'max_train_epochs')?.value);
    let currentEpoch = match ? Number(match[1]) : 0;
    const totalEpochs = match && match[2] ? Number(match[2]) : (Number.isInteger(paramEpochs) && paramEpochs > 0 ? paramEpochs : 0);
    const explicitPerEpoch = Number(d.steps_per_epoch);
    const stepsPerEpoch = (Number.isInteger(explicitPerEpoch) && explicitPerEpoch > 0)
      ? explicitPerEpoch
      : (totalEpochs > 0 && totalSteps > 0 ? Math.max(1, Math.round(totalSteps / totalEpochs)) : 0);
    if (!currentEpoch && totalEpochs > 0) {
      if (completed || percent >= 99.9) {
        currentEpoch = totalEpochs;
      } else if (stepsPerEpoch > 0 && step > 0) {
        currentEpoch = Math.min(totalEpochs, Math.floor((step - 1) / stepsPerEpoch) + 1);
      }
    }
    let epochStep = 0;
    let epochTotal = stepsPerEpoch;
    let epochFraction = 0;
    if (completed || percent >= 99.9) {
      epochFraction = 1;
      if (stepsPerEpoch > 0) {
        const doneBefore = Math.max(0, (Math.max(1, totalEpochs || currentEpoch) - 1) * stepsPerEpoch);
        epochTotal = totalSteps > doneBefore ? Math.min(stepsPerEpoch, totalSteps - doneBefore) : stepsPerEpoch;
        epochStep = epochTotal;
      }
    } else if (stepsPerEpoch > 0 && currentEpoch > 0 && step >= 0) {
      const doneBefore = Math.max(0, currentEpoch - 1) * stepsPerEpoch;
      epochTotal = totalSteps > doneBefore ? Math.min(stepsPerEpoch, totalSteps - doneBefore) : stepsPerEpoch;
      epochStep = Math.max(0, Math.min(epochTotal, step - doneBefore));
      epochFraction = Math.max(step > doneBefore ? 0.06 : 0, Math.min(1, epochStep / Math.max(1, epochTotal)));
    } else if (totalEpochs > 0) {
      epochFraction = Math.max(0.1, Math.min(1, (percent / 100) * totalEpochs - Math.max(0, currentEpoch - 1)));
    }
    return { currentEpoch, totalEpochs, stepsPerEpoch, epochStep, epochTotal, epochFraction };
  },

  // 自适应正方形矩阵排布：在可用矩形内求解最大方块边长，尽量一轮一格（至多 400 格），仅极端轮数才分桶。
  _computeAdaptiveEpochGrid(totalEpochs, hasStepFallback, availW = 148, availH = 64) {
    const minDirectCell = 3.5;
    const solveForCount = count => {
      const maxCell = count <= 10 ? 13 : (count <= 20 ? 11.5 : 10.5);
      let best = null;
      const maxRows = Math.min(count, 14);
      for (let rows = 1; rows <= maxRows; rows++) {
        const cols = Math.ceil(count / rows);
        const rough = Math.min(availW / cols, availH / rows);
        const gap = rough >= 10.5 ? 3 : (rough >= 6.2 ? 2 : (rough >= 4.4 ? 1.5 : 1));
        const maxW = (availW - (cols - 1) * gap) / cols;
        const maxH = (availH - (rows - 1) * gap) / rows;
        const size = Math.min(maxCell, maxW, maxH);
        if (size <= 0) continue;
        const waste = (rows * cols - count) / Math.max(1, cols);
        const landscapeBonus = cols >= rows ? 0.04 : 0;
        const score = size * (1 - waste * 0.22 + landscapeBonus);
        if (!best || score > best.score) {
          best = { cols, rows, size, gap, score };
        }
      }
      return best;
    };

    if (totalEpochs >= 1 && totalEpochs <= 400) {
      const direct = solveForCount(totalEpochs);
      if (direct && direct.size >= minDirectCell) {
        const radius = direct.size >= 9 ? 2 : (direct.size >= 5.5 ? 1.5 : 1);
        return { useDirectEpochs: true, blockCount: totalEpochs, cols: direct.cols, size: direct.size, gap: direct.gap, radius };
      }
    }
    if (totalEpochs > 0 || hasStepFallback) {
      const bucketCount = totalEpochs > 100 ? 120 : 40;
      const packed = solveForCount(bucketCount) || { cols: 10, size: 9, gap: 2 };
      const radius = packed.size >= 9 ? 2 : (packed.size >= 5.5 ? 1.5 : 1);
      return { useDirectEpochs: false, blockCount: bucketCount, cols: packed.cols, size: packed.size, gap: packed.gap, radius };
    }
    return { useDirectEpochs: false, blockCount: 0, cols: 0, size: 0, gap: 0, radius: 2 };
  },

  // 琥珀色 · 迅雷式轮次/进度正方形矩阵（自适应一轮一格，实时推进时从总进度条飞入新块）
  _patchSummaryTimeViz(root, d, totalSteps, step, percent, completed, isLiveRunning, t, animate) {
    const host = root.querySelector('[data-summary-viz="time"]');
    if (!host) return;
    const { currentEpoch, totalEpochs, epochStep, epochTotal, epochFraction } = this._parseEpochProgress(d, totalSteps, step, completed, percent);

    const tile = host.closest?.('.m-live-metric');
    const tileW = tile?.clientWidth || 268;
    const leftTextW = Math.max(
      tile?.querySelector('.m-metric-reading')?.offsetWidth || 0,
      tile?.querySelector('small[data-summary-field="time-meta"]')?.offsetWidth || 0,
      86,
    );
    const availW = Math.max(106, Math.min(200, tileW - leftTextW - 38));
    const availH = 56;
    const prevState = host._matrixState;
    const sameContext = prevState?.context === root.dataset.motionContext;
    const epochSeries = this.monitorLossSeries.find(item => item.tag === 'loss/epoch_average')?.points;
    const legacyEpochSeries = this.monitorLossSeries.find(item => item.tag === 'loss/epoch')?.points;
    const directVersion = [currentEpoch, totalEpochs, completed, percent >= 99.9, isLiveRunning, availW, this._shellLocale || ''].join('|');
    host._epochReflowArgs = [d, totalSteps, step, percent, completed, isLiveRunning, t];
    if (prevState && sameContext && prevState.directVersion === directVersion
        && prevState.epochSeries === epochSeries && prevState.legacyEpochSeries === legacyEpochSeries) {
      const activeCell = prevState.activeCell;
      const fill = activeCell?.querySelector('.m-epoch-fill');
      if (fill) fill.style.width = Math.round(epochFraction * 100) + '%';
      if (activeCell && epochTotal > 0 && activeCell.dataset.vizValKind !== 'loss') {
        if (currentEpoch > 0) activeCell.dataset.vizNum = String(currentEpoch);
        activeCell.dataset.vizVal = `${epochStep}/${epochTotal} ${t('stepsUnit')}`;
        if (host._hoverIdx != null && String(host._hoverIdx) === activeCell.dataset.vizIdx) {
          this._showSummaryVizHud(host, activeCell);
        }
      }
      if (activeCell && animate && step > prevState.step && this._monitorMotionAllowed()) {
        this._launchProgressBlockFlight(root, activeCell, false);
      }
      prevState.step = step;
      return;
    }
    const layout = this._computeAdaptiveEpochGrid(totalEpochs, totalSteps > 0 || percent > 0, availW, availH);
    const { useDirectEpochs, blockCount, cols, size, gap, radius } = layout;
    if (!blockCount) {
      host._matrixState = null;
      host.hidden = true;
      host.innerHTML = '';
      return;
    }

    let doneCount = 0;
    let activeIdx = -1;
    const epochLossMap = new Map();
    if (useDirectEpochs) {
      for (const source of [epochSeries, legacyEpochSeries]) {
        for (const point of this._cleanLossPoints(source)) {
          const epoch = Math.round(point.step);
          if (!epochLossMap.has(epoch)) epochLossMap.set(epoch, point.value);
        }
      }
    }
    const cellData = [];
    host._hudIndexChars = useDirectEpochs ? String(totalEpochs).length : 0;
    host._hudValueChars = 0;
    for (let i = 1; i <= blockCount; i++) {
      let isDone = false;
      let isActive = false;
      let fillPct = 0;
      let vizKind = '';
      let vizNum = '';
      let vizVal = '';
      let vizValKind = '';
      if (useDirectEpochs) {
        isDone = completed || (currentEpoch > 0 && i < currentEpoch) || (i === currentEpoch && percent >= 99.9);
        isActive = !isDone && isLiveRunning && i === currentEpoch;
        fillPct = isActive ? Math.round(epochFraction * 100) : 0;
        const lossVal = epochLossMap.get(i);
        if (Number.isFinite(lossVal)) {
          vizKind = 'epoch';
          vizNum = String(i);
          vizVal = this._formatDiagnosticValue(lossVal);
          vizValKind = 'loss';
        } else if (isActive && epochTotal > 0) {
          vizKind = 'epoch';
          vizNum = String(i);
          vizVal = `${epochStep}/${epochTotal} ${t('stepsUnit')}`;
        } else {
          vizKind = 'epoch';
          vizVal = `${i} / ${totalEpochs}`;
        }
      } else {
        const blockPct = 100 / blockCount;
        const startPct = (i - 1) * blockPct;
        const endPct = i * blockPct;
        isDone = completed || percent >= endPct - 0.05;
        isActive = !isDone && isLiveRunning && percent > startPct;
        fillPct = isActive ? Math.max(8, Math.min(100, Math.round(((percent - startPct) / blockPct) * 100))) : 0;
        if (totalEpochs > 0) {
          const epStart = Math.max(1, Math.floor(((i - 1) / blockCount) * totalEpochs) + 1);
          const epEnd = Math.min(totalEpochs, Math.ceil((i / blockCount) * totalEpochs));
          vizKind = 'epoch';
          vizVal = epStart === epEnd ? `${epStart}` : `${epStart}–${epEnd}`;
        } else if (totalSteps > 0) {
          const sStart = Math.max(1, Math.floor(((i - 1) / blockCount) * totalSteps) + 1);
          const sEnd = Math.min(totalSteps, Math.ceil((i / blockCount) * totalSteps));
          vizKind = 'step';
          vizVal = `${sStart}–${sEnd}`;
        } else {
          vizVal = `${Math.round(endPct)}%`;
        }
      }
      if (isDone) doneCount++;
      const prefixLen = vizValKind === 'loss' ? (t('loss') + ' ').length : 0;
      host._hudValueChars = Math.max(host._hudValueChars, prefixLen + vizVal.length);
      if (isActive) activeIdx = i - 1;
      const tone = blockCount > 1 ? (0.82 + ((i - 1) / (blockCount - 1)) * 0.18).toFixed(2) : '1';
      cellData.push({ idx: i - 1, isDone, isActive, fillPct, vizKind, vizNum, vizVal, vizValKind, tone });
    }

    host.hidden = false;
    const existingMatrix = host.querySelector('.m-epoch-matrix');
    const existingCells = existingMatrix?.children;
    if (existingMatrix && existingCells && existingCells.length === blockCount) {
      // 格数不变时原地更新各格状态，保留悬停态与进行中格的平滑填充过渡，绝不因重建 DOM 闪烁。
      existingMatrix.style.setProperty('--block-cols', String(cols));
      existingMatrix.style.setProperty('--block-size', size.toFixed(2) + 'px');
      existingMatrix.style.setProperty('--block-gap', gap + 'px');
      existingMatrix.style.setProperty('--block-radius', radius + 'px');
      for (const item of cellData) {
        const cell = existingCells[item.idx];
        if (!cell) continue;
        cell.style.setProperty('--cell-tone', item.tone);
        cell.dataset.vizKind = item.vizKind;
        cell.dataset.vizNum = item.vizNum;
        cell.dataset.vizVal = item.vizVal;
        cell.dataset.vizValKind = item.vizValKind;
        if (cell.dataset.sealing === '1') continue;
        cell.classList.toggle('is-done', item.isDone);
        cell.classList.toggle('is-active', item.isActive);
        let fill = cell.querySelector('.m-epoch-fill');
        if (item.isActive) {
          if (!fill) {
            fill = document.createElement('i');
            fill.className = 'm-epoch-fill';
            cell.appendChild(fill);
          }
          fill.style.width = item.fillPct + '%';
        } else if (fill) {
          fill.remove();
        }
      }
    } else {
      const cells = cellData.map(item => {
        const cls = 'm-block-cell m-epoch-cell' + (item.isDone ? ' is-done' : item.isActive ? ' is-active' : '');
        const inner = item.isActive ? `<i class="m-epoch-fill" style="width:${item.fillPct}%"></i>` : '';
        return `<span class="${cls}" style="--cell-tone:${item.tone}" data-block-index="${item.idx}" data-viz-idx="${item.idx}" data-viz-kind="${this.esc(item.vizKind)}" data-viz-num="${this.esc(item.vizNum)}" data-viz-val="${this.esc(item.vizVal)}" data-viz-val-kind="${this.esc(item.vizValKind)}">${inner}</span>`;
      }).join('');
      const matrixStyle = `--block-cols:${cols};--block-size:${size.toFixed(2)}px;--block-gap:${gap}px;--block-radius:${radius}px`;
      host.innerHTML = `<div class="m-block-matrix m-epoch-matrix" style="${matrixStyle}">${cells}</div>`;
    }
    this._restoreSummaryVizHover(host);
    host._matrixState = { context: root.dataset.motionContext, doneCount, step, epochSeries, legacyEpochSeries,
      directVersion: useDirectEpochs ? directVersion : null,
      activeCell: activeIdx < 0 ? null : host.querySelector(`[data-block-index="${activeIdx}"]`) };
    host._epochLayoutArgs = { totalEpochs, hasStepFallback: totalSteps > 0 || percent > 0, blockCount, tileW };

    if (animate && isLiveRunning && sameContext && this._monitorMotionAllowed()) {
      const completedNewBlock = doneCount > prevState.doneCount;
      const steppedForward = step > (prevState.step || 0);
      if (completedNewBlock) {
        const targetIndex = Math.min(blockCount - 1, doneCount - 1);
        const targetCell = host.querySelector(`[data-block-index="${targetIndex}"]`);
        this._launchProgressBlockFlight(root, targetCell, true);
      } else if (steppedForward && activeIdx >= 0) {
        const targetCell = host.querySelector(`[data-block-index="${activeIdx}"]`);
        this._launchProgressBlockFlight(root, targetCell, false);
      }
    }
  },

  // 飞块落位动效：从顶部总进度条当前末端“生”出一个色块，弧线飞入并落位到方块矩阵对应格。
  _launchProgressBlockFlight(root, targetCell, isFullBlock) {
    if (!root || !targetCell || !document.body || !Element.prototype.animate) return;
    if (root._flightBusy && !isFullBlock) return;
    const bar = root.querySelector('[data-overview-progress]');
    if (!bar) return;
    const barRect = bar.getBoundingClientRect();
    const cellRect = targetCell.getBoundingClientRect();
    if (!barRect.width || !cellRect.width || !cellRect.height) return;

    root._flightBusy = true;
    const sx = Math.max(barRect.left + 4, barRect.right - 3);
    const sy = barRect.top + barRect.height / 2;
    const ex = cellRect.left + cellRect.width / 2;
    const ey = cellRect.top + cellRect.height / 2;
    const mx = sx + (ex - sx) * 0.48 + 16;
    const my = sy + (ey - sy) * 0.32 - 14;

    const flyer = document.createElement('span');
    flyer.className = 'm-flying-block' + (isFullBlock ? ' is-full' : ' is-micro');
    const w = isFullBlock ? Math.max(6, cellRect.width) : 4.5;
    const h = isFullBlock ? Math.max(6, cellRect.height) : 4.5;
    flyer.style.width = w + 'px';
    flyer.style.height = h + 'px';
    flyer.style.left = '0px';
    flyer.style.top = '0px';
    document.body.appendChild(flyer);

    let sealingFill = null;
    if (isFullBlock) {
      // 飞行途中保持当前格处于将满未满的亮态，绝不闪暗，等飞块落位瞬间封满。
      targetCell.dataset.sealing = '1';
      targetCell.classList.remove('is-done');
      targetCell.classList.add('is-active');
      sealingFill = targetCell.querySelector('.m-epoch-fill');
      if (!sealingFill) {
        sealingFill = document.createElement('i');
        sealingFill.className = 'm-epoch-fill';
        targetCell.appendChild(sealingFill);
      }
      sealingFill.style.width = '88%';
    }
    const duration = isFullBlock ? 400 : 340;
    const anim = flyer.animate([
      {
        transform: `translate(${(sx - w / 2).toFixed(1)}px, ${(sy - h / 2).toFixed(1)}px) scale(0.75)`,
        backgroundColor: 'var(--accent)',
        opacity: isFullBlock ? 0.96 : 0.85,
      },
      {
        transform: `translate(${(mx - w / 2).toFixed(1)}px, ${(my - h / 2).toFixed(1)}px) scale(${isFullBlock ? 1.12 : 1.05})`,
        backgroundColor: 'color-mix(in srgb, var(--accent) 42%, var(--section-optimizer))',
        opacity: 1,
        offset: 0.46,
      },
      {
        transform: `translate(${(ex - w / 2).toFixed(1)}px, ${(ey - h / 2).toFixed(1)}px) scale(1)`,
        backgroundColor: 'var(--section-optimizer)',
        opacity: isFullBlock ? 1 : 0.9,
      },
    ], { duration, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' });

    const cleanup = () => {
      flyer.remove();
      root._flightBusy = false;
      if (isFullBlock) {
        delete targetCell.dataset.sealing;
        sealingFill?.remove();
        targetCell.classList.remove('is-active');
        targetCell.classList.add('is-done');
        targetCell.animate?.(
          [{ transform: 'scale(1.18)', filter: 'brightness(1.16)' }, { transform: 'scale(1)', filter: 'brightness(1)' }],
          { duration: 200, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' }
        );
      } else {
        targetCell.animate?.(
          [{ filter: 'brightness(1.15)' }, { filter: 'brightness(1)' }],
          { duration: 160, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' }
        );
      }
    };
    anim.onfinish = cleanup;
    anim.oncancel = cleanup;
  },

  _showSummaryVizHud(host, item, visible = true) {
    const hud = host.closest('.m-live-metric')?.querySelector('[data-summary-hud]');
    if (!hud) return;
    const kind = item.dataset.vizKind || '';
    const num = item.dataset.vizNum || '';
    const valKind = item.dataset.vizValKind || '';
    const value = item.dataset.vizVal || '';
    const label = kind === 'step' ? this.tMonitor('stepLabel')
      : kind === 'epoch' ? this.tMonitor('epoch') : '';
    const indexWidth = (host._hudIndexChars || 1) + 'ch';
    hud.style.setProperty('--m-index-slot', kind === 'step' ? `max(var(--m-step-slot, 1ch), ${indexWidth})` : indexWidth);
    hud.style.setProperty('--m-value-slot', (host._hudValueChars || 1) + 'ch');
    const keyHtml = (kind === 'step' || kind === 'epoch') && (num || host._hudIndexChars)
      ? `${this.esc(label)} <span class="m-hud-index">${this.esc(num)}</span>`
      : this.esc(label);
    const valHtml = valKind === 'loss'
      ? `<span class="m-hud-prefix">${this.esc(this.tMonitor('loss'))} </span>${this.esc(value)}`
      : this.esc(value);
    hud.innerHTML = (label ? `<span class="m-metric-hud-key">${keyHtml}</span>` : '')
      + `<b class="m-metric-hud-val">${valHtml}</b>`;
    hud.classList.toggle('is-visible', visible);
  },

  _restoreSummaryVizHover(host) {
    if (host._hoverIdx == null) {
      // Reserve the readout's intrinsic width before the pointer enters the graph.
      const sample = host.querySelector('[data-viz-idx]');
      if (sample) this._showSummaryVizHud(host, sample, false);
      return;
    }
    const item = host.querySelector(`[data-viz-idx="${host._hoverIdx}"]`);
    if (!item) return;
    host.querySelectorAll('.is-hovered').forEach(el => { if (el !== item) el.classList.remove('is-hovered'); });
    item.classList.add('is-hovered');
    this._showSummaryVizHud(host, item);
  },

  // 左卡右上角常驻 HUD 槽位：悬停微图时在右上角报数，不替换左下说明文字；跨方块间隙及实时步数更新时保持高亮与读数不闪烁。
  _bindSummaryVizInteractions(root) {
    const grid = root.querySelector('.m-live-metrics');
    if (!grid || grid._vizBound) return;
    grid._vizBound = true;
    const clearTile = tile => {
      if (!tile) return;
      const viz = tile.querySelector('[data-summary-viz]');
      if (viz) delete viz._hoverIdx;
      const hud = tile.querySelector('[data-summary-hud]');
      if (hud) hud.classList.remove('is-visible');
      tile.querySelectorAll('.is-hovered').forEach(el => el.classList.remove('is-hovered'));
    };
    grid.addEventListener('pointerover', event => {
      const item = event.target.closest?.('[data-viz-val]');
      if (!item) return;
      const viz = item.closest('[data-summary-viz]');
      if (viz) {
        viz._hoverIdx = item.dataset.vizIdx ?? null;
        viz.querySelectorAll('.is-hovered').forEach(el => {
          if (el !== item) el.classList.remove('is-hovered');
        });
        item.classList.add('is-hovered');
        this._showSummaryVizHud(viz, item);
      }
    });
    grid.addEventListener('pointerout', event => {
      const viz = event.target.closest?.('[data-summary-viz]');
      if (!viz) return;
      // 只要指针仍在同一个微图容器内（包括方块之间的间隙），就不清空读数和高亮，彻底杜绝闪烁。
      if (event.relatedTarget && viz.contains(event.relatedTarget)) return;
      clearTile(viz.closest('.m-live-metric'));
    });
    grid.addEventListener('mouseleave', () => {
      grid.querySelectorAll('.m-live-metric').forEach(clearTile);
    });

    // 侧边栏折叠或窗口缩放时，零重绘更新轮次正方形矩阵的行列与边长。
    const timeTile = grid.querySelector('.m-live-metric-time');
    if (timeTile && typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(() => {
        const host = timeTile.querySelector('[data-summary-viz="time"]');
        const meta = host?._epochLayoutArgs;
        if (!meta || host.hidden) return;
        const nextW = Math.round(timeTile.clientWidth || 0);
        if (nextW <= 120 || Math.abs(nextW - (meta.tileW || 0)) < 10) return;
        meta.tileW = nextW;
        const leftTextW = Math.max(
          timeTile.querySelector('.m-metric-reading')?.offsetWidth || 0,
          timeTile.querySelector('small[data-summary-field="time-meta"]')?.offsetWidth || 0,
          86,
        );
        const availW = Math.max(106, Math.min(200, nextW - leftTextW - 38));
        const layout = this._computeAdaptiveEpochGrid(meta.totalEpochs, meta.hasStepFallback, availW, 56);
        if (!layout.blockCount) return;
        if (layout.blockCount !== meta.blockCount && host._epochReflowArgs) {
          this._patchSummaryTimeViz(root, ...host._epochReflowArgs, false);
          return;
        }
        const matrix = host.querySelector('.m-epoch-matrix');
        if (matrix) {
          matrix.style.setProperty('--block-cols', String(layout.cols));
          matrix.style.setProperty('--block-size', layout.size.toFixed(2) + 'px');
          matrix.style.setProperty('--block-gap', layout.gap + 'px');
          matrix.style.setProperty('--block-radius', layout.radius + 'px');
        }
      });
      ro.observe(timeTile);
      (root._overviewROs ||= []).push(ro);
    }
  },

  _monitorIconHtml(kind) {
    const paths = {
      loss: '<path d="M2 13c3-9 6-9 9 0s6 9 11 0"/>',
      lr: '<path d="M4 19V11m5 8V5m5 14v-9m5 9V7"/>',
      speed: '<path d="M4 17a9 9 0 1 1 16 0m-8-2 4-6"/><circle cx="12" cy="15" r="1"/>',
      time: '<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 2"/>',
    };
    return '<svg class="m-monitor-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + (paths[kind] || '') + '</svg>';
  },

  // 仅用于摘要：逐次 Loss 与诊断区的平均趋势各司其职。
  _summaryLossSeries() {
    return this.monitorLossSeries.find(item => item.tag === 'loss/current');
  },

  _summaryCurrentLoss(reported, tensorboardPoint, tensorboardTime) {
    const tbPoint = tensorboardPoint
      ? {
        ...tensorboardPoint,
        ...(Number.isFinite(tensorboardPoint.wall_time)
          ? {}
          : Number.isFinite(tensorboardTime) ? { wall_time: tensorboardTime } : {}),
      }
      : tensorboardPoint;
    if (!Number.isFinite(reported?.loss)) return tbPoint;
    const step = reported.metrics_step ?? reported.step;
    if (tbPoint && (step < tbPoint.step || (step === tbPoint.step
      && Number.isFinite(tensorboardTime) && Number.isFinite(reported.metrics_time)
      && reported.metrics_time < tensorboardTime))) return tbPoint;
    if (!Number.isFinite(step)) return tbPoint;
    return Number.isFinite(reported.metrics_time)
      ? { step, value: reported.loss, wall_time: reported.metrics_time }
      : { step, value: reported.loss };
  },

  _summaryLossChange(series, previousPoint, displayedPoint) {
    const points = this._cleanLossPoints(series?.diagnostic_points?.length ? series.diagnostic_points : series?.points);
    const latest = displayedPoint ?? points.at(-1);
    const baseline = previousPoint === undefined ? points.at(-2) : previousPoint;
    if (!latest || !baseline || latest.step < baseline.step) return null;
    const previous = baseline.value;
    if (Math.abs(previous) < 1e-12) return null;
    const percent = (latest.value - previous) / Math.abs(previous) * 100;
    return Number.isFinite(percent) ? { percent } : null;
  },

  _summarySchedule() {
    const cached = this._summaryScheduleCache;
    if (cached && cached.source === this.trainParams && cached.version === this.trainParamsVersion) return cached;
    const params = new Map((this.trainParams || []).map(item => [item.key, item.value]));
    const optimizer = String(params.get('optimizer_type') || '').trim().toLowerCase().split('.').pop();
    // 训练配置中的 optimizer_args 已展开为独立条目；旧配置可能保留表单字段。
    const optimizerArg = (name, ...legacyKeys) => {
      for (const key of ['optimizer_args.' + name, ...legacyKeys]) {
        if (params.has(key)) return params.get(key);
      }
      return null;
    };
    const enabled = value => ['true', '1'].includes(String(value).trim().toLowerCase());
    const relativeStep = optimizerArg('relative_step', 'adafactor_relative_step');
    const warmupInit = optimizerArg('warmup_init', 'adafactor_warmup_init');
    const adaptive = ['automagic', 'automagic3', 'automagic4', 'automagic5', 'emosens', 'prodigyplus', 'prodigyplusschedulefree'].includes(optimizer)
      || optimizer === 'prodigy' || optimizer.startsWith('dadapt')
      || (optimizer === 'adafactor' && (relativeStep == null || enabled(relativeStep) || enabled(warmupInit)));
    const externalAdaptive = optimizer === 'prodigy' || optimizer.startsWith('dadapt');
    const scaleParameter = optimizerArg('scale_parameter', 'adafactor_scale_parameter');
    const parameterScaled = optimizer === 'adafactor' && (scaleParameter == null || enabled(scaleParameter));
    return this._summaryScheduleCache = { source: this.trainParams, version: this.trainParamsVersion, params,
      optimizer, optimizerArg, adaptive, externalAdaptive, parameterScaled,
      scheduler: String(params.get('lr_scheduler') || '').trim().toLowerCase(),
      rawWarmup: Number(params.get('lr_warmup_steps') ?? 0) };
  },

  _summarySchedulerMeta(t, totalSteps) {
    const { params, scheduler, optimizer, optimizerArg, adaptive, externalAdaptive, parameterScaled } = this._summarySchedule();
    if (adaptive && !externalAdaptive) return t('lrAdaptive');
    const rateMode = externalAdaptive ? 'lrAdaptive' : parameterScaled ? 'lrParameterScaled' : '';

    // RAdamScheduleFree uses rectification for its warmup and has no warmup_steps argument.
    if (optimizer === 'radamschedulefree') return 'Schedule-Free';
    if (['adamwschedulefree', 'sgdschedulefree'].includes(optimizer)) {
      const raw = optimizerArg('warmup_steps', 'schedulefree_warmup_steps');
      const warmup = raw == null || raw === '' ? 0 : Number(raw);
      const detail = Number.isFinite(warmup) && warmup >= 0
        ? (warmup > 0 ? t('lrWarmupSteps').replace('{n}', Math.floor(warmup)) : t('lrNoWarmup')) : '';
      return ['Schedule-Free', detail].filter(Boolean).join(', ');
    }

    if (!scheduler) return rateMode ? t(rateMode) : '';
    const labels = { constant: 'lrScheduleConstant', constant_with_warmup: 'lrScheduleWarmup', linear: 'lrScheduleLinear', cosine: 'lrScheduleCosine', cosine_with_restarts: 'lrScheduleRestarts', polynomial: 'lrSchedulePolynomial', inverse_sqrt: 'lrScheduleInverseSqrt' };
    const label = rateMode && scheduler === 'constant' ? t('lrScheduleConstantShort')
      : labels[scheduler] ? t(labels[scheduler]) : String(scheduler);
    const raw = params.get('lr_warmup_steps');
    if (rateMode) {
      const description = t(rateMode) + ', ' + t('lrExternalSchedule').replace('{scheduler}', label);
      const warmup = Number(raw);
      if (raw == null || raw === '' || !Number.isFinite(warmup) || warmup <= 0 || scheduler === 'constant') return description;
      const detail = warmup < 1 && !totalSteps ? t('lrWarmupPercent').replace('{n}', +(warmup * 100).toFixed(2))
        : t('lrWarmupSteps').replace('{n}', warmup < 1 ? Math.floor(warmup * totalSteps) : Math.floor(warmup));
      return description + ', ' + detail;
    }
    if (raw == null || raw === '' || !Number.isFinite(Number(raw))) return label;
    const warmup = Number(raw);
    const detail = warmup > 0
      ? (warmup < 1 && !totalSteps ? t('lrWarmupPercent').replace('{n}', +(warmup * 100).toFixed(2)) : t('lrWarmupSteps').replace('{n}', warmup < 1 ? Math.floor(warmup * totalSteps) : Math.floor(warmup)))
      : t('lrNoWarmup');
    return label + ', ' + detail;
  },

  _monitorMotionAllowed() {
    return !document.hidden && !window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  },

  // 最终文本始终立即生效；动画仅覆盖数字外观，不插值业务数据、不排队。
  _patchMonitorNumber(element, value, animate, numericValue = null) {
    const text = String(value);
    const previous = element.dataset.metricValue;
    const previousNumber = Number(element.dataset.metricNumber);
    const hasNumericValue = Number.isFinite(numericValue);
    const numericDirection = hasNumericValue && Number.isFinite(previousNumber)
      ? (numericValue >= previousNumber ? -1 : 1) : null;
    // 显示文本可能不含正负号；即使幅度不变，也要记录最新符号供下一次比较。
    if (hasNumericValue) element.dataset.metricNumber = String(numericValue);
    else delete element.dataset.metricNumber;
    const allowed = animate && this._monitorMotionAllowed();
    if (!allowed) {
      for (const animation of element.getAnimations?.({ subtree: true }) || []) animation.cancel();
    }
    if (previous === text) return;
    element.dataset.metricValue = text;
    for (const animation of element.getAnimations?.({ subtree: true }) || []) animation.cancel();
    if (!allowed || previous == null || !element.animate || previous.replace(/\d/g, '#') !== text.replace(/\d/g, '#')) {
      element.textContent = text;
      return;
    }
    const accessible = document.createElement('span');
    accessible.className = 'm-number-accessible';
    accessible.textContent = text;
    const visual = document.createElement('span');
    visual.setAttribute('aria-hidden', 'true');
    visual.className = 'm-number-visual';
    const tracks = [];
    // 按每个数字组的整体方向滚动，进位时保持一致。
    let direction = numericDirection ?? -1;
    for (let index = 0; index < text.length; index++) {
      const char = text[index];
      if (numericDirection === null && /\d/.test(char) && (index === 0 || !/[\d.]/.test(text[index - 1]))) {
        const nextNumber = parseFloat(text.slice(index));
        const oldNumber = parseFloat(previous.slice(index));
        const sign = index > 0 && /[-−]/.test(text[index - 1]) ? -1 : 1;
        direction = nextNumber * sign >= oldNumber * sign ? -1 : 1;
      }
      if (!/\d/.test(char) || char === previous[index]) {
        visual.appendChild(document.createTextNode(char));
        continue;
      }
      const slot = document.createElement('span');
      slot.className = 'm-number-slot';
      const incoming = document.createElement('span');
      incoming.className = 'm-number-incoming';
      incoming.textContent = char;
      const outgoing = document.createElement('span');
      outgoing.className = 'm-number-outgoing';
      outgoing.textContent = previous[index];
      slot.append(incoming, outgoing);
      visual.appendChild(slot);
      tracks.push({ incoming, outgoing, direction });
    }
    element.replaceChildren(accessible, visual);
    const options = { duration: 260, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' };
    for (const { incoming, outgoing, direction: travel } of tracks) {
      incoming.animate([{ transform: `translateY(${-travel * 100}%)`, opacity: .25 }, { transform: 'translateY(0)', opacity: 1 }], options);
      const exit = outgoing.animate([{ transform: 'translateY(0)', opacity: 1 }, { transform: `translateY(${travel * 100}%)`, opacity: 0 }], options);
      exit.onfinish = exit.oncancel = () => outgoing.remove();
    }
  },

  _patchLossChange(element, percent, caption, animate) {
    const rounded = Number(percent.toFixed(1));
    const direction = rounded > 0 ? 'up' : rounded < 0 ? 'down' : 'flat';
    if (!element.querySelector('[data-loss-delta]')) {
      element.innerHTML = '<svg class="m-change-arrow" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 10h12m-5-5 5 5-5 5"/></svg><span data-loss-delta></span><span class="m-change-caption"></span>';
    }
    const arrow = element.querySelector('.m-change-arrow');
    const angle = { up: -45, down: 45, flat: 0 };
    const previous = element.dataset.direction;
    element.dataset.direction = direction;
    if (arrow) {
      for (const animation of arrow.getAnimations?.() || []) animation.cancel();
      arrow.style.transform = `rotate(${angle[direction]}deg)`;
      if (animate && previous && previous !== direction && this._monitorMotionAllowed() && arrow.animate) {
        arrow.animate([{ transform: `rotate(${angle[previous]}deg)` }, { transform: `rotate(${angle[direction]}deg)` }], { duration: 240, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' });
      }
    }
    const number = element.querySelector('[data-loss-delta]');
    this._patchMonitorNumber(number, Math.abs(rounded).toFixed(1) + '%', animate, rounded);
    element.querySelector('.m-change-caption').textContent = caption;
    element.setAttribute('aria-label', caption + ' ' + (rounded > 0 ? '+' : rounded < 0 ? '−' : '') + Math.abs(rounded).toFixed(1) + '%');
  },

  _formatLearningRate(value, fallback) {
    if (value == null || value === '') return fallback;
    const number = Number(value);
    if (!Number.isFinite(number)) return fallback;
    if (number === 0 || Math.abs(number) >= 0.01) return String(number);
    const [mantissa, exponent] = number.toExponential(3).split('e');
    return Number(mantissa) + 'e' + Number(exponent);
  },

  _formatMonitorDuration(value, durationSeconds = null) {
    const raw = String(value == null ? '' : value).trim();
    const seconds = durationSeconds !== null && durationSeconds !== '' && Number.isFinite(Number(durationSeconds))
      ? Number(durationSeconds) : this._monitorDurationSeconds(raw);
    if (seconds === null) return raw || '—';
    const total = Math.max(0, Math.floor(seconds));
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor(total % 3600 / 60);
    const remainder = total % 60;
    const pad = part => String(part).padStart(2, '0');
    return hours ? hours + ':' + pad(minutes) + ':' + pad(remainder) : minutes + ':' + pad(remainder);
  },

  _formatRunEndTime(value) {
    const date = new Date(value);
    if (!Number.isFinite(date.getTime())) return '';
    const pad = number => String(number).padStart(2, '0');
    return date.getFullYear() + '-' + pad(date.getMonth() + 1) + '-' + pad(date.getDate())
      + ' ' + pad(date.getHours()) + ':' + pad(date.getMinutes()) + ':' + pad(date.getSeconds());
  },

  // 配置只在快照/语言变化时整理；不读取当前训练表单，也不在指标 tick 中重建。
  _monitorParamModel(t) {
    const locale = [this.locale, this.localeRevision].join(':');
    const cached = this._monitorParamCache;
    const snapshot = this.selectedRunDir ? this.runDetailData : this.monitorData;
    const values = new Map((this.trainParams || []).map(param => [param.key, param.value]));
    const profile = snapshot?.training_profile || snapshot?.config?.model_train_type || values.get('model_train_type')
      || ({ 'networks.lora_anima': 'anima-lora', 'networks.lora_generic': 'moss-image-lora', 'amecore.lora_krea2': 'krea2-lora', 'networks.lora': 'sdxl-lora' }[values.get('network_module')] || '')
      || (cached?.params === this.trainParams ? cached.profile : '');
    const cachedSchema = window.Alpine?.raw ? window.Alpine.raw(cached?.schema) : cached?.schema;
    if (cached?.params === this.trainParams && cached.version === this.trainParamsVersion && cached.locale === locale && cached.profile === profile && cachedSchema === window.TRAIN_SECTIONS) return cached;
    return this._monitorParamCache = { ...this._buildMonitorParamModel(this.trainParams || [], profile, t),
      params: this.trainParams, version: this.trainParamsVersion, locale, profile, schema: window.TRAIN_SECTIONS };
  },

  _buildMonitorParamModel(params, profile, t) {
    const values = new Map(params.map(param => [param.key, param.value]));
    const fields = (window.getVisibleSections?.(profile) || window.TRAIN_SECTIONS || []).flatMap(section => section.fields || []);
    const definitions = new Map(fields.map(field => [field.key, field]));
    const display = window.trainingFieldDisplay;
    const translate = (key, fallback) => this.t(key, fallback);
    const argumentsByKind = { network_args: new Map(), optimizer_args: new Map(), lr_scheduler_args: new Map() };
    const module = values.get('network_module');
    const indexArgument = (kind, argument, field) => {
      if (!argument) return;
      const index = argumentsByKind[kind];
      if (!index.has(argument)) index.set(argument, []);
      index.get(argument).push(field);
    };
    for (const field of fields) {
      indexArgument('optimizer_args', field.argKey, field);
      indexArgument('lr_scheduler_args', field.schedulerArg, field);
      if (field.networkModules?.includes(module)) indexArgument('network_args', field.networkArgByModule?.[module] || field.networkArg, field);
    }
    const argumentField = (kind, argument) => {
      const candidates = argumentsByKind[kind]?.get(argument) || [];
      const driver = kind === 'optimizer_args' ? 'optimizer_type' : kind === 'lr_scheduler_args' ? 'lr_scheduler' : 'network_module';
      const selected = String(values.get(driver) || '').toLowerCase();
      return candidates.find(field => [field.showIf, ...(field.showIfAny || [])].flat(Infinity)
        .some(condition => condition?.key === driver && [condition.eq, ...(condition.or || [])]
          .some(value => value != null && String(value).toLowerCase() === selected)))
        || (candidates.length === 1 ? candidates[0] : definitions.get(argument));
    };
    // 只匹配已知选项对应的原生字面量；未知参数保留原文，不执行配置内容。
    const nativeOptionMatches = (value, raw) => {
      const text = raw.trim().toLowerCase();
      if (value === null) return text === 'none' || text === 'null';
      if (typeof value !== 'string') return String(value).toLowerCase() === text;
      return [value, JSON.stringify(value), "'" + value.replace(/\\/g, '\\\\').replace(/'/g, "\\'") + "'"]
        .some(literal => literal.toLowerCase() === text);
    };
    const formatParam = param => {
      const key = param.key || param.label_raw || param.label || '';
      const [namespace, ...argumentParts] = key.split('.');
      const argument = argumentParts.join('.');
      const native = Object.hasOwn(argumentsByKind, namespace);
      const literal = namespace === 'optimizer_args' || namespace === 'lr_scheduler_args';
      const field = native ? argumentField(namespace, argument) : definitions.get(key);
      const fieldKey = field?.key || (native ? argument : key);
      const labelKey = field?.descKey || param.desc_key || ('field.' + fieldKey);
      const translated = display?.label(field || { key: fieldKey, descKey: labelKey }, profile, translate).text || t(labelKey, '');
      const label = translated && translated !== labelKey && translated !== fieldKey ? translated : (param.label_raw || param.label || fieldKey);
      const raw = String(param.value ?? '');
      const input = literal && field ? String(param.string_value ?? raw) : raw;
      let value = input;
      const trainType = key === 'model_train_type' && (this.trainTypes || window.trainingCoreMixin?.trainTypes || []).find(type => type.v === raw);
      const options = [...(field?.options || []), ...(field?.groups || []).flatMap(group => group.options || [])]
        .filter(option => !display || display.optionApplies(option, profile));
      const option = options.find(option => String(option.v) === input)
        || options.find(option => String(option.v).toLowerCase() === input.toLowerCase())
        || (literal && options.find(option => nativeOptionMatches(
          Object.hasOwn(field.optimizerArgValues || {}, option.v) ? field.optimizerArgValues[option.v] : option.v, input)));
      if (trainType) value = trainType.l;
      else if (option && display) value = display.optionLabel(option, translate);
      else if (/^(true|false)$/i.test(input) || ((field?.type || param.type) === 'toggle' && /^(0|1)$/.test(input))) value = t(/^(true|1)$/i.test(input) ? 'paramEnabled' : 'paramDisabled');
      const displayKey = field?.argKey || fieldKey;
      return { ...param, key, fieldKey, displayKey, label, raw, value, search: [label, key, fieldKey, displayKey, raw, value].join(' ') };
    };
    const rows = params.map(formatParam);
    const byField = new Map(rows.map(row => [row.fieldKey, row]));
    const profileRow = byField.get('model_train_type') || (profile ? formatParam({ key: 'model_train_type', value: profile }) : null);
    return { rows, profileRow, byKey: new Map(rows.map(row => [row.key, row])), byField };
  },

  _monitorSnapshotParamModel(snapshot, t) {
    const profile = snapshot.training_profile || snapshot.params?.model_train_type || snapshot.reuse_params?.model_train_type || '';
    if (Array.isArray(snapshot.train_params)) return this._buildMonitorParamModel(snapshot.train_params, profile, t);
    const params = [];
    for (const [key, value] of Object.entries(snapshot.params || {})) {
      if (value == null || value === '') continue;
      if (['network_args', 'optimizer_args', 'lr_scheduler_args'].includes(key) && Array.isArray(value)) {
        for (const argument of value) {
          const text = String(argument).trim();
          if (!text) continue;
          const separator = text.indexOf('=');
          const name = (separator < 0 ? text : text.slice(0, separator)).trim();
          params.push({ key: key + '.' + name, label_raw: name, value: separator < 0 ? 'true' : text.slice(separator + 1).trim() });
        }
      } else params.push({ key, value: Array.isArray(value) ? value.join(', ') : String(value) });
    }
    return this._buildMonitorParamModel(params, profile, t);
  },

  _monitorParamSummary(t, model) {
    const p = model.byField;
    const raw = key => p.get(key)?.raw;
    const present = key => raw(key) != null && raw(key) !== '';
    const enabled = key => /^(true|1)$/i.test(raw(key) || '');
    const groups = [];
    let rows = [];
    const field = key => { if (present(key)) rows.push(p.get(key)); };
    const group = title => { if (rows.length) groups.push({ title: t(title), rows }); rows = []; };
    if (model.profileRow) rows.push(model.profileRow);
    field('network_module');
    if (raw('network_module') === 'lycoris.kohya') field('lycoris_algo');
    field('dim_from_weights');
    if (!enabled('dim_from_weights')) { field('network_dim'); field('network_alpha'); }
    field('lokr_factor');
    group('paramNetwork');

    const stepsMode = !(Number(raw('max_train_epochs')) > 0);
    field(stepsMode ? 'max_train_steps' : 'max_train_epochs');
    field('train_batch_size');
    field('gradient_accumulation_steps');
    field('resolution');
    field('enable_bucket');
    field('seed');
    group('paramTraining');

    field('learning_rate');
    field('unet_lr');
    field('text_encoder_lr');
    field('text_encoder_lr1');
    field('text_encoder_lr2');
    field('optimizer_type');
    field('lr_scheduler');
    field('lr_warmup_steps');
    group('paramOptimization');

    field('mixed_precision');
    field('gradient_checkpointing');
    field('cpu_offload_checkpointing');
    field('unsloth_offload_checkpointing');
    field('cache_latents');
    field('cache_latents_to_disk');
    field('cache_text_encoder_outputs');
    field('cache_text_encoder_outputs_to_disk');
    field('blocks_to_swap');
    group('paramPerformance');
    return groups;
  },

  _parametersConsoleHtml(t, d = {}) {
    const context = this.selectedRunDir || d.run_dir || this.liveTaskId || d.active_task?.id || '';
    if (this._monitorParamContext !== context) {
      this._monitorParamContext = context;
      this.monitorParamQuery = '';
      this.monitorParamsExpanded = false;
    }
    const model = this._monitorParamModel(t);
    const p = model.byKey;
    let html = '<section class="m-console-card m-parameters-console"><div class="m-card-heading m-param-heading"><div><span>' + this.esc(t('trainingConfig')) + '</span></div>';
    html += '<div class="m-param-actions"><button type="button" class="btn btn-sm btn-secondary" :disabled="!currentOutputRunDir" @click="viewSnapshot(currentOutputRunDir)">' + this.esc(t('viewRawConfig')) + '</button>';
    html += '<button type="button" class="btn btn-sm btn-primary" :disabled="!currentOutputRunDir || !!historyReuseBusy" @click="reuseConfig(currentOutputRunDir)" x-text="t(historyReuseBusy === currentOutputRunDir ? \'monitor.copyingConfig\' : \'monitor.reuseRunConfig\')">' + this.esc(t('reuseRunConfig')) + '</button></div></div>';
    const source = (...keys) => keys.map(key => p.get(key)).find(param => param?.raw);
    const datasetConfig = source('dataset_config');
    const sources = [source('pretrained_model_name_or_path'), datasetConfig || source('train_data_dir'), source('network_weights')].filter(Boolean);
    if (sources.length) {
      html += '<dl class="m-param-sources">';
      for (const param of sources) {
        const label = param.label;
        const basename = param.raw.replace(/\\/g, '/').replace(/\/+$/, '').split('/').pop() || param.raw;
        html += '<div><dt>' + this.esc(label) + '</dt><dd><strong>' + this.esc(basename) + '</strong>';
        if (basename !== param.raw) html += '<span>' + this.esc(param.raw) + '</span>';
        html += '</dd><button type="button" class="btn-icon" data-config-value="' + this.esc(param.raw) + '" @click="copyMonitorParamValue($el.dataset.configValue)" title="' + this.esc(t('paramCopyPath')) + '" aria-label="' + this.esc(t('paramCopyPath') + ': ' + label) + '"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/></svg></button></div>';
      }
      html += '</dl>';
    }
    const groups = this._monitorParamSummary(t, model);
    if (groups.length) {
      html += '<div class="m-param-summary">';
      for (const group of groups) {
        html += '<section><h3>' + this.esc(group.title) + '</h3><dl>';
        for (const row of group.rows) html += '<div><dt title="' + this.esc(row.displayKey) + '">' + this.esc(row.label) + '</dt><dd>' + this.esc(row.value) + '</dd></div>';
        html += '</dl></section>';
      }
      html += '</div>';
    }
    html += '<details class="m-param-all" @toggle="toggleMonitorParams($el)"' + (this.monitorParamsExpanded ? ' open' : '') + '><summary><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="m9 5 7 7-7 7"/></svg><span>' + this.esc(t('allParams')) + '</span><small>' + model.rows.length + ' ' + this.esc(t('items')) + '</small></summary><div data-param-body></div></details></section>';
    return html;
  },

  initMonitorParams(panel) {
    const details = panel.querySelector('.m-param-all');
    if (details?.open) this.toggleMonitorParams(details);
  },

  toggleMonitorParams(details) {
    // 移除旧面板时可能还有待发送的 toggle 事件，不让它污染新记录。
    if (!details.isConnected) return;
    this.monitorParamsExpanded = details.open;
    if (!details.open) return;
    const body = details.querySelector('[data-param-body]');
    if (!body.firstElementChild) {
      const t = (key, fallback) => this.tMonitor(key, fallback);
      const model = this._monitorParamModel(t);
      let html = '<div class="m-param-toolbar">'
        + this._monitorSearchHtml(t('parameterSearch'), this.monitorParamQuery, 'monitorParamQuery=$event.target.value;filterMonitorParams()', false)
        + '<span class="m-param-match" data-param-match role="status"></span></div>';
      html += '<table class="m-param-table"><thead><tr><th scope="col">' + this.esc(t('paramName')) + '</th><th scope="col">' + this.esc(t('paramValue')) + '</th></tr></thead><tbody>';
      for (const row of model.rows) {
        html += '<tr data-param-row data-search="' + this.esc(row.search) + '"><th scope="row">' + this.esc(row.label);
        if (row.label !== row.displayKey) html += '<small title="' + this.esc(row.key) + '">' + this.esc(row.displayKey) + '</small>';
        html += '</th><td>' + this.esc(row.value) + '</td></tr>';
      }
      html += '</tbody></table><p class="m-param-empty" data-param-empty hidden>' + this.esc(t('paramNoMatches')) + '</p>';
      body.innerHTML = html;
      body._paramRows = Array.from(body.querySelectorAll('[data-param-row]'));
    }
    this.filterMonitorParams();
  },

  filterMonitorParams() {
    const root = document.getElementById('monitorTabContent')?.querySelector('[data-param-body]');
    if (!root?.firstElementChild) return;
    const query = String(this.monitorParamQuery || '').trim().replace(/^--/, '');
    const match = window.createTextMatcher(query);
    let matches = 0;
    for (const row of root._paramRows || []) {
      const show = match(row.dataset.search);
      if (row.hidden === show) row.hidden = !show;
      if (show) matches++;
    }
    root.querySelector('[data-param-match]').textContent = matches + ' ' + this.tMonitor(query ? 'matches' : 'items');
    root.querySelector('[data-param-empty]').hidden = matches > 0;
  },

  copyMonitorParamValue(value) {
    return this.copyWithToast(value, 'common.copied', 'common.requestFailed');
  },
};
