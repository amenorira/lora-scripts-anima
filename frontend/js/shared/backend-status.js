/* ================================================================
   backend-status.js — Global backend status indicator & read-only popover
   Mixin merged into animaApp Alpine component
   ================================================================ */
(function () {
  'use strict';

  const RECENT_DONE_TTL_MS = 90000;
  const HARDWARE_STALE_MS = 3000;
  const RING_CIRCUMFERENCE = 2 * Math.PI * 9;
  const TERMINAL_DISCARD_STATUSES = new Set(['FAILED', 'TERMINATED', 'STOPPED', 'CANCELLED']);
  const SIGNAL_LIT_BY_GRADE = { ok: 3, warn: 2, danger: 1, offline: 0 };
  const INSTALL_KIND_LABELS = {
    'xformers-install': 'xFormers',
    'triton-install': 'Triton',
    'flash-attn-install': 'FlashAttention',
    'moss-acceleration-install': 'MOSS Acceleration',
  };

  function _basename(path) {
    if (!path) return '';
    const trimmed = String(path).replace(/[\\/]+$/, '');
    if (!trimmed) return '';
    const parts = trimmed.split(/[\\/]/);
    return parts[parts.length - 1] || trimmed;
  }

  function _toFiniteNumber(val) {
    if (val === null || val === undefined || val === '' || typeof val === 'boolean') return null;
    if (typeof val === 'string' && !val.trim()) return null;
    const num = Number(val);
    return Number.isFinite(num) ? num : null;
  }

  function _clampPct(val) {
    const num = _toFiniteNumber(val);
    if (num === null) return null;
    return Math.max(0, Math.min(100, Math.round(num)));
  }

  function _floorDownloadPct(current, total, allowHundred = false) {
    const cur = _toFiniteNumber(current);
    const tot = _toFiniteNumber(total);
    if (cur === null || tot === null || tot <= 0 || cur < 0) return null;
    const raw = Math.max(0, Math.min(100, Math.floor(cur * 100 / tot)));
    return (!allowHundred || cur < tot) ? Math.min(99, raw) : raw;
  }

  function _formatSpeedMb(mbPerSec) {
    const num = _toFiniteNumber(mbPerSec);
    if (num === null || num <= 0) return '';
    if (num >= 1) return num.toFixed(1) + ' MB/s';
    const kb = num * 1024;
    if (kb >= 1) return Math.round(kb) + ' KB/s';
    return Math.max(1, Math.round(kb * 1024)) + ' B/s';
  }

  function _formatSpeedBytes(bytesPerSec) {
    const num = _toFiniteNumber(bytesPerSec);
    if (num === null || num <= 0) return '';
    return _formatSpeedMb(num / (1024 * 1024));
  }

  function _formatCompactElapsed(disconnectedAtMs) {
    const startMs = _toFiniteNumber(disconnectedAtMs);
    if (startMs === null || startMs <= 0) return '';
    const elapsed = Math.max(0, Math.floor((Date.now() - startMs) / 1000));
    if (elapsed < 60) return elapsed + 's';
    if (elapsed < 3600) {
      const m = Math.floor(elapsed / 60);
      const s = elapsed % 60;
      return m + 'm ' + s + 's';
    }
    const h = Math.floor(elapsed / 3600);
    const m = Math.floor((elapsed % 3600) / 60);
    return h + 'h ' + m + 'm';
  }

  function _detectBrowserOs() {
    if (typeof navigator === 'undefined' || !navigator) return '';
    const raw = String(
      (navigator.userAgentData && navigator.userAgentData.platform)
      || navigator.platform
      || navigator.userAgent
      || '',
    ).toLowerCase();
    if (!raw) return '';
    if (raw.includes('mac') || raw.includes('darwin')) return 'darwin';
    if (raw.includes('win')) return 'win32';
    if (raw.includes('linux') || raw.includes('x11') || raw.includes('cros')) return 'linux';
    return '';
  }

  function _toEpochMs(raw) {
    const num = _toFiniteNumber(raw);
    if (num === null || num <= 0) return null;
    return num < 1e12 ? num * 1000 : num;
  }

  function _resolveLocalTerminalMs(rawTerminal, serverNowRaw, localNowMs) {
    const terminalMs = _toEpochMs(rawTerminal);
    if (terminalMs === null) return localNowMs;
    const serverNowMs = _toEpochMs(serverNowRaw);
    if (serverNowMs !== null) {
      const ageMs = Math.max(0, serverNowMs - terminalMs);
      return localNowMs - ageMs;
    }
    return Math.min(localNowMs, terminalMs);
  }

  function _trackedTaskPct(entry) {
    if (!entry || entry.status === 'FINISHED') return null;
    const data = entry.data || {};
    const kind = entry.kind;
    if (kind === 'model-download') {
      const p = data.progress || {};
      const phase = String(p.phase || '');
      if (phase === 'retrying') return null;
      const rawTotal = _toFiniteNumber(p.file_total ?? p.file_count);
      const fileTotal = Math.max(1, (rawTotal > 0 ? rawTotal : 0) || (Array.isArray(p.batch) ? p.batch.length : 0) || 1);
      const fileIndex = Math.max(0, _toFiniteNumber(p.file_index) || 0);
      const totalBytes = _toFiniteNumber(p.total);
      const donePhase = phase === 'file_done' || phase === 'done';
      const curBytes = phase === 'assembling' ? _toFiniteNumber(p.assembled) : _toFiniteNumber(p.downloaded);
      if (phase === 'assembling' && !(curBytes > 0 && totalBytes > 0)) return null;
      if (!(totalBytes > 0) && fileIndex === 0) return null;
      const curPct = _floorDownloadPct(curBytes, totalBytes, donePhase) ?? 0;
      const allDone = phase === 'done' || (donePhase && fileIndex + 1 >= fileTotal);
      return Math.max(0, Math.min(allDone ? 100 : 99, Math.floor((fileIndex * 100 + curPct) / fileTotal)));
    }
    if (kind === 'regularization') {
      const total = _toFiniteNumber(data.total);
      if (total === null || total <= 0) return null;
      const completed = Math.max(0, _toFiniteNumber(data.completed) || 0);
      const excluded = Math.max(0, _toFiniteNumber(data.excluded) || 0);
      const steps = _toFiniteNumber(data.steps);
      const step = _toFiniteNumber(data.step);
      const partial = (steps !== null && steps > 0 && step !== null && step > 0)
        ? Math.min(1, step / steps)
        : 0;
      return _clampPct((completed + excluded + partial) * 100 / total);
    }
    if (kind === 'tagger') {
      const total = _toFiniteNumber(data.total);
      if (total === null || total <= 0) return null;
      const current = Math.max(0, _toFiniteNumber(data.current) || 0);
      return _clampPct(current * 100 / total);
    }
    if (kind === 'lora_resize_analyze' || kind === 'lora_resize_execute') {
      const p = data.progress || {};
      const direct = _clampPct(p.percent);
      if (direct !== null) return direct;
      const total = _toFiniteNumber(p.total);
      const current = _toFiniteNumber(p.current);
      if (total !== null && total > 0 && current !== null && current >= 0) {
        return _clampPct(current * 100 / total);
      }
      return null;
    }
    if (Object.prototype.hasOwnProperty.call(INSTALL_KIND_LABELS, kind)) {
      const p = data.progress || {};
      if (p.stage === 'downloading') {
        const dlPct = _floorDownloadPct(p.downloaded, p.total, false);
        if (dlPct !== null) return dlPct;
      }
      return _clampPct(p.percent);
    }
    return null;
  }

  window.backendStatusMixin = {
    backendStatusPopoverOpen: false,
    backendTrackedTasks: {},
    _backendRecentTrainingDone: null,
    _backendStatusCleanupTimer: null,
    _backendPopoverNativeSupported: null,
    _backendPopoverToggleBound: false,
    _backendPopoverOutsideHandler: null,
    _backendPopoverKeyHandler: null,
    _backendHardwareFetchInFlight: null,

    initBackendStatusPopover() {
      const supported = typeof HTMLElement !== 'undefined'
        && 'popover' in HTMLElement.prototype
        && typeof HTMLElement.prototype.showPopover === 'function';
      this._backendPopoverNativeSupported = supported;
      if (!supported || typeof document === 'undefined') return;
      const popover = document.getElementById('backendStatusPopover');
      if (!popover || this._backendPopoverToggleBound) return;
      this._backendPopoverToggleBound = true;
      popover.addEventListener('beforetoggle', (event) => {
        if (event && event.newState === 'open') {
          this._pruneExpiredBackendTasks();
        }
      });
      popover.addEventListener('toggle', (event) => {
        this._onBackendStatusPopoverState(event && event.newState === 'open');
      });
    },

    get backendStatusPopoverFallbackOpen() {
      return !this._backendPopoverNativeSupported && this.backendStatusPopoverOpen;
    },

    onBackendStatusTriggerClick(event) {
      if (this._backendPopoverNativeSupported) return;
      event?.stopPropagation?.();
      this._setBackendStatusPopoverOpen(!this.backendStatusPopoverOpen);
    },

    _detachBackendPopoverFallbackListeners() {
      if (typeof document === 'undefined') return;
      if (this._backendPopoverOutsideHandler) {
        document.removeEventListener('click', this._backendPopoverOutsideHandler);
        this._backendPopoverOutsideHandler = null;
      }
      if (this._backendPopoverKeyHandler) {
        document.removeEventListener('keydown', this._backendPopoverKeyHandler);
        this._backendPopoverKeyHandler = null;
      }
    },

    _setBackendStatusPopoverOpen(open) {
      if (this._backendPopoverNativeSupported) return;
      const next = !!open;
      if (this.backendStatusPopoverOpen === next) return;
      this._detachBackendPopoverFallbackListeners();
      this._onBackendStatusPopoverState(next);
      if (typeof document === 'undefined' || !next) return;
      this._backendPopoverOutsideHandler = (e) => {
        const popover = document.getElementById('backendStatusPopover');
        const trigger = document.getElementById('backendStatusBtn');
        if ((popover && popover.contains(e.target)) || (trigger && trigger.contains(e.target))) return;
        this._setBackendStatusPopoverOpen(false);
      };
      this._backendPopoverKeyHandler = (e) => {
        if (e.key === 'Escape') this._setBackendStatusPopoverOpen(false);
      };
      document.addEventListener('click', this._backendPopoverOutsideHandler);
      document.addEventListener('keydown', this._backendPopoverKeyHandler);
    },

    _refreshBackendStatusHardwareIfStale() {
      const stale = !this._hardwareSampledAt || (Date.now() - this._hardwareSampledAt > HARDWARE_STALE_MS);
      const confirmedNoGpu = !!this._hardwareReceived && !this.gpuInfo;
      if (!confirmedNoGpu && stale && this.realtimeState === 'online' && typeof fetch === 'function') {
        void this._fetchBackendStatusHardwareOnce();
      }
    },

    _onBackendStatusPopoverState(open) {
      const next = !!open;
      this.backendStatusPopoverOpen = next;
      if (next) {
        this._pruneExpiredBackendTasks();
        this.realtimeSubscribe?.('hardware', 'backend-status-popover');
        this._refreshBackendStatusHardwareIfStale();
      } else {
        this.realtimeUnsubscribe?.('hardware', 'backend-status-popover');
      }
    },

    async _fetchBackendStatusHardwareOnce() {
      if (this._backendHardwareFetchInFlight) return this._backendHardwareFetchInFlight;
      const expectedInstanceId = this.realtimeInstanceId;
      const request = (async () => {
        try {
          const url = window.animaUrl ? window.animaUrl('/api/realtime/state?hardware=true') : '/api/realtime/state?hardware=true';
          const response = await fetch(url, { cache: 'no-store' });
          if (!response || !response.ok) return;
          const body = await response.json();
          if (!body || body.status !== 'success' || !body.data) return;
          const data = body.data;
          if (expectedInstanceId && data.server_instance_id && data.server_instance_id !== expectedInstanceId) return;
          if (data.server) this._applyRealtimeServerMeta?.(data.server);
          if (data.hardware && this.backendStatusPopoverOpen && this.realtimeState === 'online') {
            this.handleRealtimeHardware?.(data.hardware);
          }
        } catch (_) {}
      })().finally(() => {
        if (this._backendHardwareFetchInFlight === request) {
          this._backendHardwareFetchInFlight = null;
        }
      });
      this._backendHardwareFetchInFlight = request;
      return request;
    },

    get backendConnectionMode() {
      if (typeof window !== 'undefined' && typeof window.isRemoteOrigin === 'function' && window.isRemoteOrigin()) {
        return 'remote';
      }
      if (this.realtimeServerRemoteEnv || this.realtimeServerHeadless) {
        return 'remote';
      }
      if (this.realtimeServerWsl) {
        return 'local';
      }
      const serverPlatform = String(this.realtimeServerPlatform || '').toLowerCase();
      const browserOs = _detectBrowserOs();
      if (serverPlatform && browserOs && serverPlatform !== browserOs) {
        return 'remote';
      }
      return 'local';
    },

    get backendConnectionModeLabel() {
      return this.t(this.backendConnectionMode === 'remote' ? 'common.backendRemote' : 'common.backendLocal');
    },

    get backendRttGrade() {
      if (this.realtimeState === 'offline') return 'offline';
      if (this.realtimeState !== 'online') return '';
      const rtt = _toFiniteNumber(this.realtimeRttMs);
      if (rtt === null) return '';
      if (rtt >= 350) return 'danger';
      if (rtt >= 120) return 'warn';
      return 'ok';
    },

    get backendSignalLitCount() {
      return SIGNAL_LIT_BY_GRADE[this.backendRttGrade] || 0;
    },

    get backendHeaderRttText() {
      if (this.realtimeState === 'offline') {
        // Read backendDisconnectedDuration so Alpine re-evaluates every second tick.
        const fallbackText = this.backendDisconnectedDuration;
        const compact = _formatCompactElapsed(this.backendDisconnectedAt);
        return compact || fallbackText || this.t('common.backendReconnecting');
      }
      if (this.realtimeState !== 'online') return '--';
      const rtt = _toFiniteNumber(this.realtimeRttMs);
      if (rtt !== null) return Math.round(rtt) + ' ms';
      return '--';
    },

    get backendPopoverNote() {
      if (this.realtimeState === 'offline') return this.t('common.backendReconnectingNote');
      if (this.realtimeState === 'degraded' || this.realtimeState === 'connecting') return this.t('common.backendDelayedNote');
      return '';
    },

    applyRealtimeBackendStatusSnapshot(snapshot) {
      const tracked = snapshot && snapshot.tasks && Array.isArray(snapshot.tasks.tracked)
        ? snapshot.tasks.tracked
        : null;
      if (!tracked) return;
      const now = Date.now();
      const serverNow = snapshot.server_now ?? snapshot.hardware?.sampled_at ?? null;
      const next = {};
      for (const task of tracked) {
        if (!task || !task.task_id || !task.kind || task.kind === 'training') continue;
        const normalized = this._normalizeTrackedEntry(task, now, serverNow);
        if (normalized) next[normalized.taskId] = normalized;
      }
      this.backendTrackedTasks = next;
      this._scheduleBackendTaskCleanup();
    },

    handleRealtimeBackendStatusEvent(event) {
      if (!event || event.type !== 'server.tracked_task') return;
      const payload = event.payload || {};
      if (!payload.task_id || !payload.kind || payload.kind === 'training') return;
      const now = Date.now();
      const normalized = this._normalizeTrackedEntry(payload, now, event.emitted_at);
      const next = { ...(this.backendTrackedTasks || {}) };
      if (normalized) next[normalized.taskId] = normalized;
      else delete next[String(payload.task_id)];
      this.backendTrackedTasks = next;
      this._scheduleBackendTaskCleanup();
    },

    _normalizeTrackedEntry(entry, now, serverNow) {
      const status = String(entry.status || '').toUpperCase();
      if (TERMINAL_DISCARD_STATUSES.has(status)) {
        return null;
      }
      let terminalAtMs = null;
      if (status === 'FINISHED') {
        terminalAtMs = _resolveLocalTerminalMs(entry.terminal_at, serverNow, now);
        if (now - terminalAtMs > RECENT_DONE_TTL_MS) return null;
      }
      return {
        taskId: String(entry.task_id),
        kind: String(entry.kind),
        status: status || 'RUNNING',
        data: (entry.data && typeof entry.data === 'object') ? entry.data : {},
        terminalAtMs,
      };
    },

    resetRealtimeBackendStatusState() {
      this.backendTrackedTasks = {};
      this._backendRecentTrainingDone = null;
      if (this._backendStatusCleanupTimer) {
        clearTimeout(this._backendStatusCleanupTimer);
        this._backendStatusCleanupTimer = null;
      }
    },

    recordRecentTrainingCompletion() {
      this._backendRecentTrainingDone = { finishedAtMs: Date.now() };
      this._scheduleBackendTaskCleanup();
    },

    clearRecentTrainingCompletion() {
      if (!this._backendRecentTrainingDone) return;
      this._backendRecentTrainingDone = null;
      this._scheduleBackendTaskCleanup();
    },

    _pruneExpiredBackendTasks() {
      const now = Date.now();
      let changed = false;
      const current = this.backendTrackedTasks || {};
      const next = {};
      for (const [id, entry] of Object.entries(current)) {
        if (entry && entry.terminalAtMs != null && now - entry.terminalAtMs > RECENT_DONE_TTL_MS) {
          changed = true;
          continue;
        }
        next[id] = entry;
      }
      if (changed) this.backendTrackedTasks = next;
      if (this._backendRecentTrainingDone && now - this._backendRecentTrainingDone.finishedAtMs > RECENT_DONE_TTL_MS) {
        this._backendRecentTrainingDone = null;
      }
    },

    _scheduleBackendTaskCleanup() {
      if (this._backendStatusCleanupTimer) {
        clearTimeout(this._backendStatusCleanupTimer);
        this._backendStatusCleanupTimer = null;
      }
      const now = Date.now();
      let soonest = Infinity;
      for (const entry of Object.values(this.backendTrackedTasks || {})) {
        if (entry && entry.terminalAtMs != null) {
          soonest = Math.min(soonest, entry.terminalAtMs + RECENT_DONE_TTL_MS - now);
        }
      }
      if (this._backendRecentTrainingDone) {
        soonest = Math.min(soonest, this._backendRecentTrainingDone.finishedAtMs + RECENT_DONE_TTL_MS - now);
      }
      if (!Number.isFinite(soonest)) return;
      const delay = Math.max(250, soonest + 50);
      this._backendStatusCleanupTimer = setTimeout(() => {
        this._backendStatusCleanupTimer = null;
        this._pruneExpiredBackendTasks();
        this._scheduleBackendTaskCleanup();
      }, delay);
    },

    _backendOwnedControlState() {
      const ctrl = this.controlState;
      if (!ctrl || typeof ctrl !== 'object') return null;
      if (this.controlTask && this.liveTaskId && this.controlTask !== this.liveTaskId) return null;
      return ctrl;
    },

    _backendTrainingProgress() {
      const control = this._backendOwnedControlState();
      const ctrl = control && control.progress && typeof control.progress === 'object' ? control.progress : null;
      const mon = this.monitorData && typeof this.monitorData === 'object' ? this.monitorData : {};
      const ctrlStep = ctrl ? _toFiniteNumber(ctrl.step) : null;
      const monStep = _toFiniteNumber(mon.step);
      const ctrlTotal = ctrl ? _toFiniteNumber(ctrl.total_steps) : null;
      const monTotal = _toFiniteNumber(mon.total_steps);

      // Prefer whichever source has a newer step; on ties prefer monitorData (live WS stream).
      const preferMon = monStep !== null && (
        ctrlStep === null || monStep > ctrlStep || (monStep === ctrlStep && (monTotal || 0) >= (ctrlTotal || 0))
      );
      const primary = preferMon ? mon : (ctrl || mon);
      const fallback = preferMon ? (ctrl || {}) : mon;

      const step = _toFiniteNumber(primary.step) ?? _toFiniteNumber(fallback.step);
      const total = _toFiniteNumber(primary.total_steps) ?? _toFiniteNumber(fallback.total_steps);
      let pct = null;
      const primaryPct = _clampPct(primary.percent);
      const fallbackPct = _clampPct(fallback.percent);
      if (primaryPct !== null && (primaryPct > 0 || (total !== null && total > 0))) {
        pct = primaryPct;
      } else if (fallbackPct !== null && (fallbackPct > 0 || (total !== null && total > 0))) {
        pct = fallbackPct;
      } else if (step !== null && total !== null && total > 0) {
        pct = _clampPct(step * 100 / total);
      }

      const paused = !!(control && control.state === 'paused');
      const lossNum = _toFiniteNumber(primary.loss) ?? _toFiniteNumber(fallback.loss);
      const lossText = lossNum !== null ? lossNum.toFixed(4) : '--';
      const etaRaw = preferMon ? (mon.eta || ctrl?.eta) : (ctrl?.eta || mon.eta);
      return {
        pct,
        paused,
        stepText: (step !== null && total !== null && total > 0) ? (step + '/' + total) : '--',
        etaText: paused ? this.t('control.paused') : (etaRaw ? String(etaRaw) : '--'),
        lossText,
      };
    },

    _trackedTaskTitle(kind) {
      if (kind === 'model-download') return this.t('common.backendTaskModelDownload');
      if (kind === 'regularization') return this.t('common.backendTaskRegularization');
      if (kind === 'tagger') return this.t('common.backendTaskTagger');
      if (kind === 'lora_resize_analyze' || kind === 'lora_resize_execute') return this.t('common.backendTaskLoraResize');
      if (Object.prototype.hasOwnProperty.call(INSTALL_KIND_LABELS, kind)) return this.t('common.backendTaskEnvInstall');
      return kind;
    },

    _trackedTaskShortTitle(kind) {
      if (kind === 'model-download') return this.t('common.backendStatusModelDownload');
      if (kind === 'regularization') return this.t('common.backendStatusRegularization');
      if (kind === 'tagger') return this.t('common.backendStatusTagger');
      if (kind === 'lora_resize_analyze' || kind === 'lora_resize_execute') return this.t('common.backendStatusLoraResize');
      if (Object.prototype.hasOwnProperty.call(INSTALL_KIND_LABELS, kind)) return this.t('common.backendStatusEnvInstall');
      return kind;
    },

    _formatTrackedTaskItem(entry) {
      const data = entry.data || {};
      const kind = entry.kind;
      const done = entry.status === 'FINISHED';
      const title = this._trackedTaskTitle(kind);
      const pct = done ? null : _trackedTaskPct(entry);
      let detailLeft = '';
      let detailRight = done ? this.t('common.backendTaskJustFinished') : '';
      let detailLeftMono = true;
      let detailRightMono = false;

      if (kind === 'model-download') {
        const p = data.progress || {};
        detailLeft = _basename(p.filename || '');
        if (!done) {
          const speed = _formatSpeedMb(p.speed);
          detailRight = p.phase === 'assembling'
            ? (speed ? `${this.t('environment.animaModel.assembling')} ${speed}` : this.t('environment.animaModel.assembling'))
            : p.phase === 'retrying' ? this.t('environment.animaModel.retrying')
            : (speed || this.t('common.backendTaskDownloading'));
        }
      } else if (kind === 'regularization') {
        const total = Math.max(0, _toFiniteNumber(data.total) || 0);
        const completed = Math.max(0, _toFiniteNumber(data.completed) || 0);
        const excluded = Math.max(0, _toFiniteNumber(data.excluded) || 0);
        const finishedCount = Math.min(total, completed + excluded);
        detailLeft = total > 0 ? (finishedCount + ' / ' + total) : '';
        if (!done) {
          detailRight = this.t('common.backendTaskGenerating');
        }
      } else if (kind === 'tagger') {
        const total = Math.max(0, _toFiniteNumber(data.total) || 0);
        const current = Math.max(0, _toFiniteNumber(data.current) || 0);
        const countText = total > 0 ? (current + ' / ' + total) : '';
        const modelId = data.model_id ? String(data.model_id).trim() : '';
        if (!done && modelId) {
          detailLeft = modelId;
          detailLeftMono = false;
          detailRight = countText || this.t('common.backendTaskProcessing');
          detailRightMono = !!countText;
        } else {
          detailLeft = countText;
          if (!done) {
            detailRight = this.t('common.backendTaskProcessing');
          }
        }
      } else if (kind === 'lora_resize_analyze' || kind === 'lora_resize_execute') {
        const result = data.result && typeof data.result === 'object' ? data.result : null;
        detailLeft = _basename((result && (result.save_to || result.resolved_save_to)) || data.model_path || data.resolved_path || '');
        if (!done) {
          detailRight = this.t('common.backendTaskProcessing');
        }
      } else if (Object.prototype.hasOwnProperty.call(INSTALL_KIND_LABELS, kind)) {
        detailLeft = INSTALL_KIND_LABELS[kind];
        if (!done) {
          const p = data.progress || {};
          detailRight = p.stage === 'downloading'
            ? (_formatSpeedBytes(p.speed) || this.t('common.backendTaskDownloading'))
            : this.t('common.backendTaskInstalling');
        }
      } else if (!done) {
        detailRight = this.t('common.backendTaskProcessing');
      }

      return {
        key: entry.taskId,
        kind,
        isTraining: false,
        paused: false,
        done,
        title,
        pct,
        pctText: done ? this.t('common.backendTaskDone') : (pct != null ? pct + '%' : ''),
        detailLeft,
        detailRight,
        detailLeftMono,
        detailRightMono,
      };
    },

    get backendStatusTasks() {
      const items = [];
      if (this.trainingActive) {
        const progress = this._backendTrainingProgress();
        items.push({
          key: 'training:active',
          kind: 'training',
          isTraining: true,
          paused: progress.paused,
          done: false,
          title: this.t('common.backendTaskTraining'),
          pct: progress.pct,
          pctText: progress.pct != null ? progress.pct + '%' : '',
          stepText: progress.stepText,
          etaText: progress.etaText,
          lossText: progress.lossText,
        });
      }

      const activeTracked = [];
      const doneTracked = [];
      let hasRegTracked = false;
      for (const entry of Object.values(this.backendTrackedTasks || {})) {
        if (!entry) continue;
        if (entry.status === 'FINISHED') {
          doneTracked.push(entry);
        } else {
          activeTracked.push(entry);
          if (entry.kind === 'regularization') hasRegTracked = true;
        }
      }
      for (const entry of activeTracked) {
        items.push(this._formatTrackedTaskItem(entry));
      }
      if (this.regularizationActive && !hasRegTracked) {
        items.push({
          key: 'regularization:active',
          kind: 'regularization',
          isTraining: false,
          paused: false,
          done: false,
          title: this.t('common.backendTaskRegularization'),
          pct: null,
          pctText: '',
          detailLeft: '',
          detailRight: this.t('common.backendTaskGenerating'),
        });
      }
      if (!this.trainingActive && this._backendRecentTrainingDone) {
        items.push({
          key: 'training:recent-done',
          kind: 'training',
          isTraining: false,
          paused: false,
          done: true,
          title: this.t('common.backendTaskTraining'),
          pct: null,
          pctText: this.t('common.backendTaskDone'),
          detailLeft: '',
          detailRight: this.t('common.backendTaskJustFinished'),
        });
      }
      doneTracked.sort((a, b) => (b.terminalAtMs || 0) - (a.terminalAtMs || 0));
      for (const entry of doneTracked) {
        items.push(this._formatTrackedTaskItem(entry));
      }
      return items;
    },

    get backendActiveTaskCount() {
      let count = this.trainingActive ? 1 : 0;
      let hasRegTracked = false;
      for (const entry of Object.values(this.backendTrackedTasks || {})) {
        if (!entry || entry.status === 'FINISHED') continue;
        count++;
        if (entry.kind === 'regularization') hasRegTracked = true;
      }
      if (this.regularizationActive && !hasRegTracked) count++;
      return count;
    },

    get backendTasksSectionMeta() {
      const count = this.backendActiveTaskCount;
      if (count > 0) return this.t('common.backendTasksRunning', null, { n: count });
      return this.t('common.backendTasksRecentDone');
    },

    get backendPrimaryProgress() {
      if (this.realtimeState === 'offline') return 0;
      if (this.trainingActive) {
        const trainingPct = this._backendTrainingProgress().pct;
        if (trainingPct != null && trainingPct > 0) return Math.min(100, trainingPct);
      }
      for (const entry of Object.values(this.backendTrackedTasks || {})) {
        if (!entry || entry.status === 'FINISHED') continue;
        const pct = _trackedTaskPct(entry);
        if (pct != null && pct > 0) return Math.min(100, pct);
      }
      return 0;
    },

    get backendRingDashoffset() {
      const pct = this.backendPrimaryProgress;
      return pct > 0 ? RING_CIRCUMFERENCE * (1 - pct / 100) : RING_CIRCUMFERENCE;
    },

    get backendStatusFullLabel() {
      if (this.realtimeState === 'offline') return this.t('common.backendDisconnected');
      if (this.realtimeState === 'degraded' || this.realtimeState === 'connecting') return this.t('common.backendDelayed');
      if (this.trainingActive) {
        const ctrl = this._backendOwnedControlState();
        return this.t(ctrl && ctrl.state === 'paused' ? 'control.paused' : 'common.trainingInProgress');
      }
      if (this.regularizationActive) return this.t('common.regularizationInProgress');
      for (const entry of Object.values(this.backendTrackedTasks || {})) {
        if (entry && entry.status !== 'FINISHED') return this._trackedTaskTitle(entry.kind);
      }
      return this.t('common.backendConnected');
    },

    get backendStatusLabel() {
      if (this.realtimeState === 'offline') return this.t('common.backendStatusDisconnected');
      if (this.realtimeState === 'degraded' || this.realtimeState === 'connecting') return this.t('common.backendStatusDelayed');
      if (this.trainingActive) {
        const ctrl = this._backendOwnedControlState();
        return this.t(ctrl && ctrl.state === 'paused' ? 'control.paused' : 'common.backendStatusTraining');
      }
      if (this.regularizationActive) return this.t('common.backendStatusRegularization');
      for (const entry of Object.values(this.backendTrackedTasks || {})) {
        if (entry && entry.status !== 'FINISHED') return this._trackedTaskShortTitle(entry.kind);
      }
      return this.t('common.backendStatusConnected');
    },

    get backendPopoverTitle() {
      if (this.realtimeState === 'online' && !this.trainingActive && this.backendActiveTaskCount > 1) {
        return this.t('common.backendTaskInProgress');
      }
      return this.backendStatusFullLabel;
    },

    get backendStatusTriggerClass() {
      const online = this.realtimeState === 'online';
      const ctrl = this._backendOwnedControlState();
      const paused = online && !!this.trainingActive && !!(ctrl && ctrl.state === 'paused');
      const active = online && this.backendActiveTaskCount > 0;
      return {
        connected: online && !active,
        paused,
        training: active && !paused,
        degraded: this.realtimeState === 'degraded' || this.realtimeState === 'connecting',
        disconnected: this.realtimeState === 'offline',
      };
    },

    get backendStatusGpu() {
      const raw = this.gpuInfo;
      if (!raw || typeof raw !== 'object') return null;
      let gpu = raw;
      let isMulti = false;
      if (Array.isArray(raw.gpus)) {
        const valid = raw.gpus.filter(item => item && typeof item === 'object');
        if (!valid.length) return null;
        isMulti = valid.length > 1;
        const gpus = valid.map((item, i) => item.index == null ? { ...item, index: -1 - i } : item);
        const found = gpus.find(item => item.index === this.selectedGpuIndex);
        gpu = found || gpus[0];
      }
      const loadNum = _toFiniteNumber(gpu.gpu_load_pct);
      const hasLoad = loadNum !== null;
      const loadPct = hasLoad ? Math.max(0, Math.min(100, Math.round(loadNum))) : 0;
      const vramTotal = _toFiniteNumber(gpu.vram_total_mb);
      const hasVram = vramTotal !== null && vramTotal > 0;
      const vramUsed = Math.max(0, _toFiniteNumber(gpu.vram_used_mb) || 0);
      const vramPct = hasVram ? Math.max(0, Math.min(100, Math.round(vramUsed * 100 / vramTotal))) : 0;
      const vramGrade = vramPct >= 90 ? 'danger' : vramPct >= 75 ? 'warn' : 'ok';
      const tempNum = _toFiniteNumber(gpu.temperature_c);
      const temp = tempNum !== null ? Math.round(tempNum) : null;
      const tempGrade = temp === null ? 'ok' : (temp >= 85 ? 'danger' : temp >= 70 ? 'warn' : 'ok');
      const powerNum = _toFiniteNumber(gpu.power_w);
      const power = powerNum !== null ? Math.round(powerNum) : null;
      const rawName = typeof gpu.name === 'string' ? gpu.name.trim() : '';
      if (!rawName && !hasLoad && !hasVram && temp === null && power === null) return null;
      const baseName = rawName || 'GPU';
      const gpuIndex = _toFiniteNumber(gpu.index);
      const hasMultiIndex = isMulti && gpuIndex !== null && gpuIndex >= 0;
      const name = hasMultiIndex
        ? ('GPU ' + gpuIndex + ': ' + baseName)
        : baseName;
      const shortLabel = hasMultiIndex ? ('GPU ' + gpuIndex) : 'GPU';
      return {
        name,
        shortLabel,
        hasLoad,
        loadPct,
        loadPctText: hasLoad ? loadPct + '%' : '',
        hasVram,
        vramPct,
        vramPctText: hasVram ? vramPct + '%' : '',
        vramGrade,
        vramText: hasVram ? (vramUsed / 1024).toFixed(1) + '/' + (vramTotal / 1024).toFixed(1) + 'G' : '',
        temp,
        tempGrade,
        tempText: temp !== null ? temp + '°' : '',
        power,
        powerText: power !== null ? power + 'W' : '',
        hasMeta: hasVram || temp !== null || power !== null,
        hasMeters: hasVram || hasLoad,
      };
    },
  };
})();
