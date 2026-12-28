/* Normalized log records, server-backed filtering/search, progress folding, and Option B follow controls.
   Loaded before monitor core/render. */
window.monitorLogCoreMixin = {
  // ── Log helpers ────────────────────────────────────────
  async copyLogs() {
    const lines = this.logFullLines || [];
    if (!lines.length) return;
    try {
      await window.copyToClipboard(lines.join('\n'));
    } catch {
      return this.toast(this.t('common.failed'), 'error');
    }
    const n = lines.length;
    if (!Array.isArray(this.logLineNumbers)) {
      const from = (this.logFullOffset || 0) + 1;
      const to = from + n - 1;
      this.toast(this.t('monitor.logCopiedRange').replace('{from}', String(from)).replace('{to}', String(to)).replace('{n}', String(n)));
    } else {
      this.toast(this.t('monitor.logCopiedCount').replace('{n}', String(n)));
    }
  },
  async copyLogErrorSummary() {
    const lines = this.logFullLines || [];
    const target = Number(this.logErrorLine);
    const isSparse = this.logLevel !== 'all' || this.logOnlyMatches || Array.isArray(this.logLineNumbers);
    if (target > 0) {
      if (!isSparse && lines.length) {
        const idx = this._findIndexForOriginalLine(target);
        if (idx >= 0) {
          const snippet = lines.slice(Math.max(0, idx - 2), Math.min(lines.length, idx + 25)).join('\n');
          return this.copyWithToast(snippet);
        }
      }
      if (this._hasLogSource()) {
        const sourceKey = this._currentLogSourceKey();
        try {
          const j = await this._requestLogSlice({
            runDir: this._logSliceRunDir(),
            taskId: this._logSliceTaskId(),
            offset: Math.max(0, target - 3),
            limit: 30,
            q: '',
            level: 'all',
            onlyMatches: false,
          });
          if (sourceKey !== this._currentLogSourceKey()) return;
          if (j && j.status === 'success' && j.data && Array.isArray(j.data.lines) && j.data.lines.length) {
            return this.copyWithToast(j.data.lines.join('\n'));
          }
        } catch (_) {
          if (sourceKey !== this._currentLogSourceKey()) return;
          /* Fall back to headline or current tail. */
        }
      }
    }
    const fallback = this.logErrorHeadline || (this.monitorData && this.monitorData.error_msg) || lines.slice(-30).join('\n');
    if (fallback) return this.copyWithToast(fallback);
  },
  _logPageSize() { return (window.UI_CONSTANTS && window.UI_CONSTANTS.LOG && window.UI_CONSTANTS.LOG.FULL_PAGE_SIZE) || 1000; },
  _logMaxWindowSize() {
    const foldActive = !!(this.logFoldProgress && this.logLevel === 'all' && !this.logOnlyMatches);
    return foldActive ? 10000 : 4000;
  },

  _resetLogPage() {
    if (this._logSearchTimer) clearTimeout(this._logSearchTimer);
    if (this._logJumpFlashTimer) clearTimeout(this._logJumpFlashTimer);
    if (this._logEdgeHintTimer) clearTimeout(this._logEdgeHintTimer);
    this._logSearchTimer = null;
    this._logJumpFlashTimer = null;
    this._logEdgeHintTimer = null;
    this.logFullLines = [];
    this.logLineNumbers = null;
    this.logFullOffset = 0;
    this.logTotal = 0;
    this.logFilteredTotal = 0;
    this._liveLogEnd = 0;
    this.logFullQuery = '';
    this.logFullMatchIdx = -1;
    this.logFullMatches = [];
    this.logFullMatchesTruncated = false;
    this._logFullResultQuery = '';
    this._logFullResultLevel = 'all';
    this.logLevel = 'all';
    this.logOnlyMatches = false;
    this.logAutoScroll = true;
    this._logAtBottom = true;
    this._logFullLoaded = false;
    this._logFullNeedsResync = false;
    this._logFullSlide = false;
    this._logManualPause = false;
    this._logSlideDeferred = false;
    this._logRestoreScroll = null;
    this._logSavedScroll = null;
    this.logWarnCount = 0;
    this.logWarnLines = 0;
    this.logErrorCount = 0;
    this.logErrorLines = 0;
    this.logErrorLine = null;
    this.logErrorHeadline = '';
    this.logFileSize = 0;
    this.logFileName = '';
    this.logUnreadCount = 0;
    this._logPausedAtTotal = 0;
    this.logAtTop = true;
    this.logAtBottom = true;
    this.logEdgeLoadingDir = '';
    this.logGotoOpen = false;
    this.logGotoValue = '';
    this.logPinnedLine = null;
    this._logJumpFlashLine = null;
    this._logScrollTarget = null;
    this._logScrollToBottomOnce = false;
    this._logEdgeLoading = false;
    this._logPendingScrollAnchor = null;
    this._logExpandedBursts = {};
    this._logExpandedRepeats = {};
  },

  _updateLogUnreadCount(total, prevTotal = 0) {
    const isSparse = this.logLevel !== 'all' || this.logOnlyMatches;
    if (isSparse) {
      const base = this._logPausedAtTotal || prevTotal || 0;
      this.logUnreadCount = Math.max(0, total - base);
    } else {
      const loadedEnd = (this.logFullOffset || 0) + (this.logFullLines ? this.logFullLines.length : 0);
      this.logUnreadCount = Math.max(0, total - loadedEnd);
    }
  },

  _saveLogTabScroll(panel) {
    const container = panel?.querySelector?.('#monitorDashboardLogs')
      || (typeof document !== 'undefined' ? document.getElementById('monitorDashboardLogs') : null);
    if (!container) return;
    this._logSavedScroll = {
      top: container.scrollTop || 0,
      left: container.scrollLeft || 0,
    };
  },

  _restoreLogTabScroll(contentEl) {
    const saved = this._logSavedScroll;
    this._logSavedScroll = null;
    if (!saved) return;
    const container = contentEl?.querySelector?.('#monitorDashboardLogs');
    if (!container) return;
    this._setLogScrollTop(container, saved.top);
    container.scrollLeft = saved.left || 0;
  },

  _applyLogMetadata(meta) {
    if (!meta || typeof meta !== 'object') return;
    if (meta.warn_count !== undefined) this.logWarnCount = Number(meta.warn_count) || 0;
    else if (meta.log_warn_count !== undefined) this.logWarnCount = Number(meta.log_warn_count) || 0;
    if (meta.warn_lines !== undefined) this.logWarnLines = Number(meta.warn_lines) || 0;
    else if (meta.log_warn_lines !== undefined) this.logWarnLines = Number(meta.log_warn_lines) || 0;
    if (meta.error_count !== undefined) this.logErrorCount = Number(meta.error_count) || 0;
    else if (meta.log_error_count !== undefined) this.logErrorCount = Number(meta.log_error_count) || 0;
    if (meta.error_lines !== undefined) this.logErrorLines = Number(meta.error_lines) || 0;
    else if (meta.log_error_lines !== undefined) this.logErrorLines = Number(meta.log_error_lines) || 0;
    if (meta.error_line !== undefined) this.logErrorLine = meta.error_line || null;
    else if (meta.log_error_line !== undefined) this.logErrorLine = meta.log_error_line || null;
    if (meta.error_headline !== undefined) this.logErrorHeadline = meta.error_headline || '';
    else if (meta.log_error_headline !== undefined) this.logErrorHeadline = meta.log_error_headline || '';
    if (meta.file_size !== undefined) this.logFileSize = Number(meta.file_size) || 0;
    else if (meta.log_file_size !== undefined) this.logFileSize = Number(meta.log_file_size) || 0;
    if (meta.file_name !== undefined) this.logFileName = meta.file_name || '';
    else if (meta.log_file_name !== undefined) this.logFileName = meta.log_file_name || '';
  },

  _applyMonitorLogSnapshot(lines = [], total = 0, preserveFull = false, meta = null) {
    const isSparse = this.logLevel !== 'all' || this.logOnlyMatches;
    const onTail = !this.logTotal || (this.logFullOffset + this.logFullLines.length >= this.logTotal);
    const prevTotal = this.logTotal || 0;
    const prevWarnLines = this.logWarnLines || 0;
    const prevErrorLines = this.logErrorLines || 0;
    const prevErrorHeadline = this.logErrorHeadline || '';
    const canReuseWindow = !!(preserveFull && this._logFullLoaded && !isSparse && !this.logLineNumbers && this.logFullLines.length > 0 && total >= prevTotal);
    preserveFull = (isSparse && this._logFullLoaded)
      || (preserveFull && total >= this.logTotal
        && (isSparse || !((this.logAutoScroll || this._logAtBottom) && onTail)));
    this._applyLogMetadata(meta);
    if (preserveFull && this.isLogLiveMode() && !this.logAutoScroll && total > prevTotal) {
      this._updateLogUnreadCount(total, prevTotal);
    }
    this.logTotal = total;
    if (!isSparse) this.logFilteredTotal = total;
    this._logObservationVersion = (this._logObservationVersion || 0) + 1;
    this._liveLogEnd = total;
    if (preserveFull) {
      if (isSparse && (this.logAutoScroll || this._logAtBottom)) {
        const sparseChanged = (this.logLevel === 'warn' && this.logWarnLines !== prevWarnLines)
          || (this.logLevel === 'error' && (this.logErrorLines !== prevErrorLines || this.logErrorHeadline !== prevErrorHeadline))
          || (this.logOnlyMatches && total !== prevTotal);
        if (sparseChanged) this._logFullNeedsResync = true;
      }
      return;
    }
    const snapLines = lines.slice(-this._logPageSize());
    const snapOffset = Math.max(0, total - snapLines.length);
    let rebuilt = true;
    if (canReuseWindow && snapOffset <= this.logFullOffset + this.logFullLines.length) {
      const winCap = Math.max(this._logPageSize(), this._logMaxWindowSize());
      const merged = this._mergeRealtimeLogPage(
        this.logFullLines,
        this.logFullOffset,
        { lines: snapLines, offset: snapOffset, log_total: total, reset: false },
        winCap,
      );
      this.logFullOffset = merged.offset;
      rebuilt = merged.changed;
    } else {
      this.logFullLines = snapLines;
      this.logLineNumbers = null;
      this.logFullOffset = snapOffset;
    }
    this.logFilteredTotal = total;
    this._logFullLoaded = true;
    this._logFullNeedsResync = false;
    this._logFullSlide = false;
    if (rebuilt) this._forceLogRebuild = true;
  },

  // HTTP 尾页与 WS 重放可能交叠；按绝对行号替换/追加，文本相同的真实新行也保留。
  _mergeRealtimeLogPage(target, offset, data, cap) {
    const lines = Array.isArray(data.lines) ? data.lines : [];
    const incomingOffset = data.offset;
    const end = offset + target.length;
    const gap = incomingOffset > end;
    const reset = data.reset || gap || data.log_total < end;
    const skip = reset ? 0 : Math.max(0, offset - incomingOffset);
    const index = reset ? 0 : Math.max(0, incomingOffset - offset);
    const incoming = lines.slice(skip);
    if (!reset && incomingOffset + lines.length <= offset) return { offset, changed: false, gap: false };
    const replaced = reset || incoming.some((line, i) => index + i < target.length && target[index + i] !== line);
    const changed = replaced || index + incoming.length !== target.length;
    if (changed) target.splice(index, target.length - index, ...incoming);
    const trimmed = Math.max(0, target.length - cap);
    if (trimmed) target.splice(0, trimmed);
    return { offset: (reset ? incomingOffset : offset) + trimmed, changed, gap };
  },

  _needsLogTailFetch() {
    return !this.logFullLoading && (!this._logFullLoaded || (this._logFullNeedsResync && (this.logAutoScroll || this._logAtBottom)));
  },

  // ── 日志源与模式判定 ────────────────────────────────────
  _logSliceRunDir() { return this.selectedRunDir || (!this.liveTaskId && this.currentOutputRunDir) || null; },
  _logSliceTaskId() {
    if (this.selectedRunDir) return null;
    if (this.monitorData && this.monitorData.active_task) return this.monitorData.active_task.id || null;
    if (this.runningTask) return this.runningTask.id || null;
    return this.taskId || null;
  },
  _currentLogSourceKey() {
    const runDir = this._logSliceRunDir();
    if (runDir) return 'run:' + runDir;
    const taskId = this._logSliceTaskId();
    return taskId ? 'task:' + taskId : '';
  },
  _hasLogSource() { return !!this._currentLogSourceKey(); },
  isLogLiveMode() {
    if (this.selectedRunDir) return false;
    const st = (this.monitorData && this.monitorData.state) || '';
    return st === 'RUNNING' || st === 'CREATED';
  },
  logEffectiveTotal() {
    if (this.logLevel !== 'all' || this.logOnlyMatches) return Number(this.logFilteredTotal) || 0;
    return Number(this.logTotal) || 0;
  },
  isOnLogTailWindow() {
    const eff = this.logEffectiveTotal();
    if (!eff) return true;
    return (this.logFullOffset + (this.logFullLines ? this.logFullLines.length : 0)) >= eff;
  },
  canLogJumpToTop() {
    if (this.logFullLoading) return false;
    const hasLines = this.logEffectiveTotal() > 0 && (this.logFullLines || []).length > 0;
    return !!(hasLines && (this.logFullOffset > 0 || !this.logAtTop));
  },
  canLogJumpToBottom() {
    if (this.logFullLoading) return false;
    const hasLines = this.logEffectiveTotal() > 0 && (this.logFullLines || []).length > 0;
    if (!hasLines) return false;
    if (this.isLogLiveMode() && !this.logAutoScroll) return true;
    return !this.isOnLogTailWindow() || !this.logAtBottom;
  },
  _logShowErrorStrip() {
    if (!this.logErrorLine && !this.logErrorHeadline) return false;
    if (this.selectedRunDir) {
      const status = String(this.runDetailData?.train_result?.status || '').toLowerCase();
      return status === 'failed' || status === 'error' || this.logErrorCount > 0;
    }
    const st = (this.monitorData && this.monitorData.state) || '';
    return st === 'FAILED' || !!this.monitorData?.has_error || (this.logErrorCount > 0 && !this.isLogLiveMode());
  },
  _logErrorStripIsResolved() {
    if (this.selectedRunDir) {
      const status = String(this.runDetailData?.train_result?.status || '').toLowerCase();
      return status === 'completed' || status === 'finished';
    }
    return String((this.monitorData && this.monitorData.state) || '').toUpperCase() === 'FINISHED';
  },
  logDownloadTitle() {
    const base = this.t('monitor.downloadFullLog');
    if (this.logFileName && this.logFileSize > 0 && typeof this._formatFileSize === 'function') {
      return `${base} (${this.logFileName} ${this._formatFileSize(this.logFileSize)})`;
    }
    if (this.logFileName) return `${base} (${this.logFileName})`;
    return base;
  },

  _findIndexForOriginalLine(lineNo) {
    if (Array.isArray(this.logLineNumbers)) return this.logLineNumbers.indexOf(lineNo);
    const idx = lineNo - 1 - (this.logFullOffset || 0);
    return (idx >= 0 && idx < (this.logFullLines || []).length) ? idx : -1;
  },

  // ── 跟随与定位状态机（方案 B）────────────────────────────
  _pauseLogFollow(manual = false) {
    if (manual) this._logManualPause = true;
    if (!this.isLogLiveMode()) {
      this.logAutoScroll = false;
      this._logAtBottom = false;
      return;
    }
    if (this.logAutoScroll) {
      this._logPausedAtTotal = this.logTotal || 0;
      this.logUnreadCount = 0;
    }
    this.logAutoScroll = false;
    this._logAtBottom = false;
  },

  toggleLogFollow() {
    if (!this.isLogLiveMode()) {
      this.logJumpToBottom();
      return;
    }
    if (this.logAutoScroll) {
      this._pauseLogFollow(true);
      return;
    }
    this.followFullTail({ fetchNow: !this.isOnLogTailWindow() || this._logFullNeedsResync || this.logUnreadCount > 0 });
  },

  logJumpToBottom() {
    this.logGotoOpen = false;
    if (!this._hasLogSource()) return;
    this._logManualPause = false;
    if (this.isLogLiveMode()) {
      this.followFullTail({ fetchNow: !this.isOnLogTailWindow() || this._logFullNeedsResync || this.logUnreadCount > 0 });
      return;
    }
    this._logScrollTarget = null;
    this._logScrollToBottomOnce = true;
    if (!this.isOnLogTailWindow()) {
      this.fetchLogSlice({ tail: true, scrollToBottom: true });
      return;
    }
    this._logScrollToBottomOnce = false;
    this._scrollLogsToBottomSafe?.();
  },

  followFullTail(opts) {
    opts = opts || {};
    if (!this._hasLogSource()) {
      if (!opts.silent) this.toast(this.t('monitor.logSliceNoSource'), 'error');
      return;
    }
    this.logAutoScroll = true;
    this._logAtBottom = true;
    this._logManualPause = false;
    this.logUnreadCount = 0;
    this._logPausedAtTotal = this.logTotal || 0;
    this._logScrollTarget = null;
    this._logFullNeedsResync = true;
    if (opts.fetchNow) {
      this._logFullNeedsResync = false;
      this._logFullLoaded = true;
      this.fetchLogSlice({ tail: true, silent: !!opts.silent });
      return;
    }
    this._scrollLogsToBottomSafe?.();
    this.renderDashboard();
  },

  _onLogTaskCompleted(newState) {
    if (this.selectedRunDir || !this._hasLogSource()) return;
    if (this.logAutoScroll) {
      this._logFullNeedsResync = false;
      this.fetchLogSlice({ tail: true, silent: true });
    }
  },

  // ── 后端分页 / 筛选 / 搜索请求 ─────────────────────────
  async _requestLogSlice({ runDir, taskId, offset = 0, limit, q = '', level = 'all', onlyMatches = false, matchIdx = null, anchorLine = null, tail = false }) {
    const params = new URLSearchParams();
    if (runDir) params.set('run_dir', runDir);
    else params.set('task_id', taskId);
    params.set('offset', String(Math.max(0, offset)));
    params.set('limit', String(limit));
    params.set('q', q);
    if (level !== 'all') params.set('level', level);
    if (onlyMatches && q) params.set('only_matches', 'true');
    if (matchIdx !== null && q) params.set('match_idx', String(matchIdx));
    if (anchorLine != null) params.set('anchor_line', String(anchorLine));
    if (tail) params.set('tail', 'true');

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 15000);
    try {
      const r = await fetch(window.animaUrl('/api/monitor/log-slice?' + params.toString()), { signal: controller.signal });
      return await r.json();
    } finally {
      clearTimeout(timeout);
    }
  },

  async fetchLogSlice(opts) {
    opts = opts || {};
    const limit = this._logPageSize();
    const runDir = this._logSliceRunDir();
    const taskId = this._logSliceTaskId();
    if (!runDir && !taskId) {
      this.logFullLoading = false;
      if (!opts.silent) this.toast(this.t('monitor.logSliceNoSource'), 'error');
      return;
    }
    const requestSeq = ++this._logSliceRequestSeq;
    const eventVersion = this._logObservationVersion || 0;
    const sourceKey = runDir ? ('run:' + runDir) : ('task:' + taskId);
    const inputAtStart = opts._inputAtStart ?? this.logFullQuery;
    const q = (opts.q !== undefined) ? opts.q : this.logFullQuery;
    const level = (opts.level !== undefined) ? opts.level : (this.logLevel || 'all');
    const onlyMatches = (opts.onlyMatches !== undefined) ? !!opts.onlyMatches : !!this.logOnlyMatches;

    let offset = this.logFullOffset;
    let sendMatchIdx = null;
    const rawAnchorLine = opts.anchorLine != null ? Number(opts.anchorLine) : NaN;
    const sendAnchorLine = Number.isFinite(rawAnchorLine) ? Math.max(1, Math.floor(rawAnchorLine)) : null;
    if (opts.offset !== undefined) {
      offset = opts.offset;
    } else if (opts.matchIdx !== undefined) {
      if (this.logFullMatches.length && q === this._logFullResultQuery && level === 'all' && (this._logFullResultLevel || 'all') === 'all' && !onlyMatches) {
        const m = this.logFullMatches[opts.matchIdx];
        offset = Math.max(0, m - Math.floor(limit / 3));
        this.logFullMatchIdx = opts.matchIdx;
      } else {
        sendMatchIdx = opts.matchIdx;
      }
    } else if (sendAnchorLine != null) {
      offset = (level === 'all' && !onlyMatches)
        ? Math.max(0, sendAnchorLine - 1 - Math.floor(limit / 3))
        : 0;
    } else if (opts.tail) {
      offset = 0;
    }

    this.logFullLoading = true;
    this.renderDashboard();
    try {
      const j = await this._requestLogSlice({
        runDir, taskId, offset, limit, q, level, onlyMatches, matchIdx: sendMatchIdx, anchorLine: sendAnchorLine, tail: !!opts.tail,
      });
      if (requestSeq !== this._logSliceRequestSeq || sourceKey !== this._currentLogSourceKey()) return;
      if (j.status === 'success' && j.data) {
        const d = j.data;
        const nextLines = d.lines || [];
        const nextLineNumbers = Array.isArray(d.line_numbers) ? d.line_numbers : null;
        const nextMatches = d.match_indices || [];

        // 兼容旧后端或测试 mock（未处理 match_idx 参数时，回退至二次翻页）。
        if (opts.matchIdx !== undefined && nextMatches.length && !onlyMatches) {
          const idx = Math.max(0, Math.min(opts.matchIdx, nextMatches.length - 1));
          const target = nextMatches[idx];
          const inWindow = nextLineNumbers
            ? nextLineNumbers.includes(target + 1)
            : (target >= d.offset && target < d.offset + nextLines.length);
          if (!inWindow) {
            await this.fetchLogSlice({
              anchorLine: target + 1,
              q,
              level,
              onlyMatches,
              _inputAtStart: inputAtStart,
              _matchIdx: idx,
            });
            return;
          }
        }

        this._applyLogMetadata(d);
        this.logFullOffset = d.offset;
        const updatedDuringRequest = eventVersion !== (this._logObservationVersion || 0);
        this.logTotal = updatedDuringRequest && !this.selectedRunDir ? Math.max(this.logTotal, d.total) : d.total;
        this.logFilteredTotal = (d.filtered_total !== undefined) ? d.filtered_total : this.logTotal;
        this.logFullLines = nextLines;
        this.logLineNumbers = nextLineNumbers;
        this.logFullMatches = nextMatches;
        this.logFullMatchesTruncated = !!d.matches_truncated;
        this._logFullResultQuery = q;
        this._logFullResultLevel = level;
        this.logLevel = level;
        this.logOnlyMatches = onlyMatches;
        if (this.logFullQuery === inputAtStart) this.logFullQuery = q;
        this._logFullSourceKey = sourceKey;

        if (opts._matchIdx !== undefined) {
          this.logFullMatchIdx = opts._matchIdx;
        } else if (opts.matchIdx === undefined) {
          const cur = this.logFullMatches.findIndex(mi => (
            nextLineNumbers ? nextLineNumbers.includes(mi + 1) : (mi >= d.offset && mi < d.offset + nextLines.length)
          ));
          this.logFullMatchIdx = cur;
        } else {
          this.logFullMatchIdx = this.logFullMatches.length
            ? Math.max(0, Math.min(opts.matchIdx, this.logFullMatches.length - 1))
            : -1;
        }

        if (opts.targetLineNo != null) {
          this._clearCollapsedBurstOverridesForLine(opts.targetLineNo);
          this._logScrollTarget = opts.targetLineNo - 1;
          this._logScrollToBottomOnce = false;
          this._triggerLogJumpFlash?.(opts.targetLineNo);
        } else if ((opts.matchIdx !== undefined || opts._matchIdx !== undefined) && this.logFullMatchIdx >= 0) {
          const matchLineNo = this.logFullMatches[this.logFullMatchIdx] + 1;
          this._clearCollapsedBurstOverridesForLine(matchLineNo);
          this._logScrollTarget = matchLineNo - 1;
          this._logScrollToBottomOnce = false;
        } else {
          this._logScrollTarget = null;
          if (opts.scrollToBottom) this._logScrollToBottomOnce = true;
          else if (opts.offset !== undefined) this._logScrollToBottomOnce = false;
        }

        this._logPendingScrollAnchor = opts._preserveAnchor || null;
        this._forceLogRebuild = true;
        this._logFullSlide = false;
        if (opts.tail) {
          this.logUnreadCount = 0;
          this._logPausedAtTotal = this.logTotal;
          if (updatedDuringRequest) this._logFullNeedsResync = true;
        }
        this._logObservationVersion = (this._logObservationVersion || 0) + 1;
      } else if (!opts.silent) {
        this.toast(this.localizeApiError(j, 'monitor.logSliceError'), 'error', { details: this.apiErrorDetails(j) });
      }
    } catch (e) {
      if (requestSeq !== this._logSliceRequestSeq) return;
      if (!opts.silent) this.toast(this.t('monitor.logSliceError'), 'error');
    } finally {
      if (requestSeq === this._logSliceRequestSeq) {
        this.logFullLoading = false;
        this.renderDashboard();
      }
    }
  },

  _clearCollapsedBurstOverridesForLine(lineNo) {
    const map = this._logExpandedBursts;
    if (!map) return;
    const container = typeof document !== 'undefined' ? document.getElementById('monitorDashboardLogs') : null;
    const folds = container?.querySelectorAll?.('.log-fold-row[data-burst-start]') || [];
    let matchedDomBurst = false;
    for (let i = 0; i < folds.length; i++) {
      const s = Number(folds[i].dataset?.burstStart) || 0;
      const e = Number(folds[i].dataset?.burstEnd) || 0;
      if (lineNo >= s && lineNo <= e) {
        matchedDomBurst = true;
        if (map[s] === false) delete map[s];
      }
    }
    if (!matchedDomBurst) {
      for (const k of Object.keys(map)) {
        if (map[k] === false) delete map[k];
      }
    }
  },

  // ── 筛选、搜索、视图开关与跳行 ─────────────────────────
  setLogLevel(level) {
    const next = ['all', 'warn', 'error'].includes(level) ? level : 'all';
    if (next === this.logLevel) return;
    this.logLevel = next;
    this.logGotoOpen = false;
    this._logScrollTarget = null;
    if (!this._hasLogSource()) {
      this._forceLogRebuild = true;
      this.renderDashboard();
      return;
    }
    const q = this.logFullQuery.trim();
    if (q) {
      this.fetchLogSlice({ level: next, matchIdx: 0, silent: true });
      return;
    }
    if (this.isLogLiveMode() && this.logAutoScroll) {
      this.fetchLogSlice({ level: next, tail: true, silent: true });
    } else if (next === 'all') {
      this.fetchLogSlice({ level: next, tail: true, scrollToBottom: true, silent: true });
    } else {
      this._logAtBottom = false;
      this.fetchLogSlice({ level: next, offset: 0, silent: true });
    }
  },

  _preserveLogScroll() {
    if (typeof document === 'undefined') return;
    const container = document.getElementById('monitorDashboardLogs');
    if (container) this._logRestoreScroll = container.scrollTop;
  },

  _loadLogViewPreferences() {
    try {
      const raw = globalThis.localStorage?.getItem('anima-log-view');
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (typeof saved?.foldProgress === 'boolean') this.logFoldProgress = saved.foldProgress;
      if (typeof saved?.wordWrap === 'boolean') this.logWordWrap = saved.wordWrap;
    } catch (_) { /* Keep defaults if storage is unavailable or invalid. */ }
  },

  _saveLogViewPreferences() {
    try {
      globalThis.localStorage?.setItem('anima-log-view', JSON.stringify({
        foldProgress: !!this.logFoldProgress,
        wordWrap: !!this.logWordWrap,
      }));
    } catch (_) { /* Controls remain usable without storage. */ }
  },

  setLogFoldProgress(enabled) {
    if (this.logLevel !== 'all' || this.logOnlyMatches) return;
    const next = !!enabled;
    if (next === this.logFoldProgress) return;
    if (!(this.isLogLiveMode() && this.logAutoScroll)) {
      this._logPendingScrollAnchor = this._captureLogScrollAnchor?.('up') || null;
      if (!this._logPendingScrollAnchor) this._preserveLogScroll();
    }
    this.logFoldProgress = next;
    this._saveLogViewPreferences();
    this._forceLogRebuild = true;
    this.renderDashboard();
  },

  setLogWordWrap(enabled) {
    const next = !!enabled;
    if (next === this.logWordWrap) return;
    const followLive = this.isLogLiveMode() && this.logAutoScroll;
    const container = typeof document !== 'undefined' ? document.getElementById('monitorDashboardLogs') : null;
    const anchor = (!followLive && container) ? (this._captureLogScrollAnchor?.('up') || null) : null;
    this.logWordWrap = next;
    this._saveLogViewPreferences();
    if (container) {
      container.classList.toggle('is-wrap', this.logWordWrap);
      if (anchor) this._setLogScrollTop(container, c => this._restoreLogScrollAnchor(c, anchor));
      else if (followLive) this._setLogScrollTop(container, container.scrollHeight);
      else this._updateLogScrollFlags(container);
    }
    if (container && typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(() => this._maybeAutoFillLogViewport(container));
    }
  },

  toggleLogOnlyMatches() {
    if (!this.logFullQuery.trim()) return;
    const next = !this.logOnlyMatches;
    this.logOnlyMatches = next;
    const idx = this.logFullMatchIdx >= 0 ? this.logFullMatchIdx : 0;
    this._pauseLogFollow();
    this.fetchLogSlice({ q: this.logFullQuery.trim(), onlyMatches: next, matchIdx: idx });
  },

  onLogSearchInput(val) {
    const prevQuery = this.logFullQuery;
    this.logFullQuery = val;
    if (this._logSearchTimer) clearTimeout(this._logSearchTimer);
    const trimmed = String(val || '').trim();
    if (!trimmed) {
      this.clearLogSearch(prevQuery);
      return;
    }
    this._logSearchTimer = setTimeout(() => {
      this._logSearchTimer = null;
      this.searchFullLog(this.logFullQuery);
    }, 240);
  },

  onLogSearchEnter(shiftKey) {
    if (this._logSearchTimer) { clearTimeout(this._logSearchTimer); this._logSearchTimer = null; }
    const trimmed = String(this.logFullQuery || '').trim();
    if (!trimmed) return;
    if (trimmed === this._logFullResultQuery && this.logFullMatches.length) {
      if (shiftKey) this.logFullPrevMatch();
      else this.logFullNextMatch();
    } else {
      this.searchFullLog(trimmed);
    }
  },

  clearLogSearch(prevQuery = '') {
    if (this._logSearchTimer) { clearTimeout(this._logSearchTimer); this._logSearchTimer = null; }
    const prevOnlyMatches = !!this.logOnlyMatches;
    const hadInFlight = !!this.logFullLoading;
    const prevResultQuery = this._logFullResultQuery || '';
    const hadSearch = !!(prevQuery || this.logFullQuery || prevResultQuery || prevOnlyMatches || (this.logFullMatches && this.logFullMatches.length));
    if (!hadSearch) return;

    const anchor = this._captureLogScrollAnchor?.('up') || null;
    const activeMatchLineNo = (this.logFullMatchIdx >= 0 && this.logFullMatches[this.logFullMatchIdx] != null)
      ? (this.logFullMatches[this.logFullMatchIdx] + 1)
      : null;
    const fallbackLine = (Array.isArray(this.logLineNumbers) && this.logLineNumbers.length > 0)
      ? this.logLineNumbers[0]
      : ((this.logFullOffset || 0) + 1);
    const anchorLine = (anchor && anchor.lineNo != null)
      ? anchor.lineNo
      : (activeMatchLineNo != null ? activeMatchLineNo : fallbackLine);

    // Invalidate any in-flight search request immediately so late responses cannot re-apply highlights.
    this._logSliceRequestSeq = (this._logSliceRequestSeq || 0) + 1;
    this.logFullLoading = false;
    this.logFullQuery = '';
    this.logOnlyMatches = false;
    this.logFullMatches = [];
    this.logFullMatchesTruncated = false;
    this._logFullResultQuery = '';
    this.logFullMatchIdx = -1;
    this._logScrollTarget = null;

    if ((prevOnlyMatches || hadInFlight) && this._hasLogSource()) {
      if (this.isLogLiveMode() && this.logAutoScroll) {
        this.fetchLogSlice({ q: '', onlyMatches: false, tail: true, silent: true });
      } else {
        this.fetchLogSlice({
          q: '',
          onlyMatches: false,
          anchorLine,
          targetLineNo: null,
          _preserveAnchor: anchor ? { ...anchor, lineNo: anchorLine } : null,
          silent: true,
        });
      }
      return;
    }

    if (typeof document !== 'undefined') {
      const container = document.getElementById('monitorDashboardLogs');
      if (container && container.querySelectorAll && !Array.isArray(this.logLineNumbers)) {
        const prevTop = container.scrollTop;
        container.querySelectorAll('.log-line-match, .log-line-current-match').forEach(el => {
          el.classList?.remove?.('log-line-match', 'log-line-current-match');
        });
        container.querySelectorAll('mark').forEach(mark => {
          const parent = mark.parentNode;
          if (!parent) return;
          while (mark.firstChild) parent.insertBefore?.(mark.firstChild, mark);
          parent.removeChild?.(mark);
        });
        this._setLogScrollTop(container, prevTop);
        return;
      }
    }

    this._preserveLogScroll();
    this._forceLogRebuild = true;
    this.renderDashboard();
  },

  searchFullLog(q) {
    const query = (q !== undefined ? String(q) : '').trim();
    this._pauseLogFollow();
    if (!query) {
      this.clearLogSearch();
      return;
    }
    this.fetchLogSlice({ q: query, matchIdx: 0, onlyMatches: this.logOnlyMatches });
  },

  closeLogGoto(restoreFocus = false) {
    if (!this.logGotoOpen) return;
    this.logGotoOpen = false;
    if (restoreFocus && typeof document !== 'undefined') {
      document.getElementById('monitorLogGotoBtn')?.focus?.();
    }
  },

  _focusLogGotoInput() {
    const focusNow = () => {
      if (!this.logGotoOpen || typeof document === 'undefined') return;
      const inp = document.getElementById('monitorLogGotoInput');
      if (inp) { inp.focus(); inp.select(); }
    };
    // Alpine x-show unhides on a macrotask (setTimeout) after initial hide; queue after it so focus always lands.
    if (typeof this.$nextTick === 'function') {
      this.$nextTick(() => setTimeout(focusNow, 0));
    } else {
      setTimeout(focusNow, 0);
    }
  },

  toggleLogGoto() {
    this.logGotoOpen = !this.logGotoOpen;
    if (this.logGotoOpen) this._focusLogGotoInput();
  },

  async gotoLogLine(rawLineNo) {
    const s = String(rawLineNo ?? '').trim();
    if (!s || this.logTotal <= 0) return;
    const n = Number(s);
    if (!Number.isFinite(n) || Math.floor(n) < 1) return;
    const lineNo = Math.min(this.logTotal || 1, Math.floor(n));
    this.logGotoOpen = false;
    this.logGotoValue = '';
    this._pauseLogFollow();
    // Clear any manual collapse overrides so jumping into a folded burst always reveals the target line.
    this._clearCollapsedBurstOverridesForLine(lineNo);
    const needResetFilter = this.logLevel !== 'all' || this.logOnlyMatches;
    if (!needResetFilter) {
      const idx = this._findIndexForOriginalLine(lineNo);
      if (idx >= 0) {
        this._logSliceRequestSeq = (this._logSliceRequestSeq || 0) + 1;
        this._logFullNeedsResync = false;
        this.logFullLoading = false;
        this._logScrollTarget = lineNo - 1;
        this._logScrollToBottomOnce = false;
        this._triggerLogJumpFlash?.(lineNo);
        this._forceLogRebuild = true;
        this.renderDashboard();
        return;
      }
    }
    const limit = this._logPageSize();
    const offset = Math.max(0, (lineNo - 1) - Math.floor(limit / 3));
    await this.fetchLogSlice({
      offset,
      level: 'all',
      onlyMatches: false,
      targetLineNo: lineNo,
    });
  },

  jumpToLogError() {
    if (this.logErrorLine) this.gotoLogLine(this.logErrorLine);
  },

  async logFullFirstPage() {
    this.logGotoOpen = false;
    if (this.logFullLoading || this.logEffectiveTotal() <= 0) return;
    const sourceKey = this._currentLogSourceKey();
    this._pauseLogFollow();
    this._logScrollTarget = null;
    this._logScrollToBottomOnce = false;
    if (this.logFullOffset > 0) await this.fetchLogSlice({ offset: 0 });
    if (sourceKey !== this._currentLogSourceKey()) return;
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => this._scrollLogsToTop?.());
    else this._scrollLogsToTop?.();
  },

  _setLogEdgeHint(direction) {
    this.logEdgeLoadingDir = direction || '';
    if (typeof document === 'undefined') return;
    const container = document.getElementById('monitorDashboardLogs');
    const inner = container?.querySelector?.('.log-lines');
    if (!inner) return;
    const prevTop = container.scrollTop;
    const prevHeight = container.scrollHeight;
    inner.querySelectorAll?.('.log-edge-loading')?.forEach(el => {
      if (typeof el.remove === 'function') el.remove();
      else el.parentNode?.removeChild?.(el);
    });
    const hideEdgeMore = direction === 'up' && (this.logFullOffset || 0) > 0;
    inner.querySelectorAll?.('.log-edge-more')?.forEach(el => {
      el.hidden = hideEdgeMore;
    });
    if (hideEdgeMore) {
      const hint = document.createElement('div');
      hint.className = 'log-edge-loading';
      hint.textContent = this.t('monitor.logLoadingEarlier');
      if (typeof inner.prepend === 'function') inner.prepend(hint);
      else if (typeof inner.insertBefore === 'function') inner.insertBefore(hint, inner.firstChild);
      else inner.appendChild(hint);
    } else if (direction === 'down' && !this.isOnLogTailWindow()) {
      const hint = document.createElement('div');
      hint.className = 'log-edge-loading';
      hint.textContent = this.t('monitor.logLoadingLater');
      inner.appendChild(hint);
    }
    const delta = container.scrollHeight - prevHeight;
    if (delta !== 0 && prevTop > 0) {
      this._setLogScrollTop?.(container, Math.max(0, prevTop + delta));
    }
  },

  async _loadAdjacentLogChunk(direction, opts = {}) {
    if (this._logEdgeLoading || this.logFullLoading || !this._hasLogSource()) return;
    const isUp = direction === 'up';
    const preserveFollow = !!opts.preserveFollow;
    if (isUp && this.logFullOffset <= 0) return;
    if (!isUp && this.isOnLogTailWindow()) return;

    const step = this._logPageSize();
    const curStart = this.logFullOffset || 0;
    const curLen = (this.logFullLines || []).length;
    const reqOffset = isUp ? Math.max(0, curStart - step) : (curStart + curLen);
    const reqLimit = isUp ? (curStart - reqOffset) : step;
    if (reqLimit <= 0) return;

    const runDir = this._logSliceRunDir();
    const taskId = this._logSliceTaskId();
    if (!runDir && !taskId) return;

    const sourceKey = runDir ? ('run:' + runDir) : ('task:' + taskId);
    const requestSeq = this._logSliceRequestSeq;
    const q = this._logFullResultQuery || '';
    const level = this.logLevel || 'all';
    const onlyMatches = !!this.logOnlyMatches;

    this._logEdgeLoading = true;
    if (this._logEdgeHintTimer) clearTimeout(this._logEdgeHintTimer);
    this._logEdgeHintTimer = setTimeout(() => {
      if (this._logEdgeLoading && requestSeq === this._logSliceRequestSeq) {
        this._setLogEdgeHint(direction);
      }
    }, 160);

    let rebuilt = false;
    try {
      const j = await this._requestLogSlice({
        runDir, taskId, offset: reqOffset, limit: reqLimit, q, level, onlyMatches,
      });
      if (requestSeq !== this._logSliceRequestSeq
        || sourceKey !== this._currentLogSourceKey()
        || level !== (this.logLevel || 'all')
        || onlyMatches !== !!this.logOnlyMatches
        || q !== (this._logFullResultQuery || '')) {
        return;
      }
      if (j.status !== 'success' || !j.data) return;
      const d = j.data;
      const incoming = d.lines || [];
      const incomingNums = Array.isArray(d.line_numbers) ? d.line_numbers : null;
      if (!incoming.length) return;

      const keepTailFollow = preserveFollow && this.isLogLiveMode() && this.logAutoScroll && this.isOnLogTailWindow();
      const anchor = keepTailFollow ? null : (this._captureLogScrollAnchor?.(direction) || null);
      const maxWin = this._logMaxWindowSize();
      const curLines = this.logFullLines || [];
      const curNums = Array.isArray(this.logLineNumbers) ? this.logLineNumbers : null;
      // Re-read current window bounds after await: live WS updates may have shifted logFullOffset or length.
      const liveStart = this.logFullOffset || 0;
      const liveLen = curLines.length;

      const trimLogWindow = (lines, nums, baseOffset, trimFront) => {
        let nextOffset = baseOffset;
        if (lines.length > maxWin) {
          if (trimFront) {
            const drop = lines.length - maxWin;
            lines.splice(0, drop);
            if (nums) nums.splice(0, drop);
            nextOffset += drop;
          } else {
            lines.length = maxWin;
            if (nums) nums.length = maxWin;
          }
        }
        return nextOffset;
      };

      if (isUp) {
        if (d.offset >= liveStart || (d.offset + incoming.length) < liveStart) return;
        if (!preserveFollow) this._pauseLogFollow();
        const take = liveStart - d.offset;
        const merged = incoming.slice(0, take).concat(curLines);
        const mergedNums = (curNums || incomingNums)
          ? (incomingNums || []).slice(0, take).concat(curNums || [])
          : null;
        this.logFullOffset = trimLogWindow(merged, mergedNums, d.offset, keepTailFollow);
        this.logFullLines = merged;
        this.logLineNumbers = mergedNums;
      } else {
        const liveEnd = liveStart + liveLen;
        if (d.offset > liveEnd || (d.offset + incoming.length) <= liveEnd) return;
        const skip = liveEnd - d.offset;
        const merged = curLines.concat(incoming.slice(skip));
        const mergedNums = (curNums || incomingNums)
          ? (curNums || []).concat((incomingNums || []).slice(skip))
          : null;
        this.logFullOffset = trimLogWindow(merged, mergedNums, liveStart, true);
        this.logFullLines = merged;
        this.logLineNumbers = mergedNums;
      }

      this._applyLogMetadata(d);
      const prevTotal = this.logTotal || 0;
      this.logTotal = Math.max(prevTotal, d.total || 0);
      this.logFilteredTotal = (d.filtered_total !== undefined) ? d.filtered_total : this.logTotal;
      if (!isUp && this.isLogLiveMode() && !this.logAutoScroll) {
        this._updateLogUnreadCount(this.logTotal, prevTotal);
      }
      this._logPendingScrollAnchor = anchor;
      this.logEdgeLoadingDir = '';
      this._forceLogRebuild = true;
      this._logFullSlide = false;
      this._logObservationVersion = (this._logObservationVersion || 0) + 1;
      rebuilt = true;
    } catch (_) {
      // Silent edge-fetch failure keeps current viewport untouched.
    } finally {
      if (this._logEdgeHintTimer) { clearTimeout(this._logEdgeHintTimer); this._logEdgeHintTimer = null; }
      this._logEdgeLoading = false;
      if (rebuilt) {
        this.renderDashboard();
      } else if (this.logEdgeLoadingDir) {
        this._setLogEdgeHint('');
      }
    }
  },
  _jumpToMatchIdx(targetIdx) {
    const matchRow = this.logFullMatches[targetIdx];
    const targetLineNo = matchRow != null ? matchRow + 1 : null;
    if (targetLineNo != null && this._findIndexForOriginalLine(targetLineNo) >= 0) {
      this.logFullMatchIdx = targetIdx;
      this._clearCollapsedBurstOverridesForLine(targetLineNo);
      const container = typeof document !== 'undefined' ? document.getElementById('monitorDashboardLogs') : null;
      const targetNode = container?.querySelector?.(`.log-line[data-line-no="${targetLineNo}"]`);
      if (targetNode) {
        container.querySelectorAll?.('.log-line-current-match')?.forEach(el => {
          el.classList?.remove?.('log-line-current-match');
        });
        targetNode.classList?.add?.('log-line-current-match');
        if (typeof targetNode.getBoundingClientRect === 'function' && typeof container.getBoundingClientRect === 'function') {
          this._setLogScrollTop(container, c => {
            c.scrollTop += targetNode.getBoundingClientRect().top - c.getBoundingClientRect().top
              - (c.clientHeight - (targetNode.offsetHeight || 0)) / 2;
          });
        }
        return;
      }
      this._logScrollTarget = matchRow;
      this._logScrollToBottomOnce = false;
      this._forceLogRebuild = true;
      this.renderDashboard();
      return;
    }
    this.fetchLogSlice({ matchIdx: targetIdx });
  },
  logFullPrevMatch() {
    if (this.logFullLoading || this.logFullQuery.trim() !== this._logFullResultQuery || !this.logFullMatches.length) return;
    let idx = this.logFullMatchIdx;
    if (idx < 0) idx = this.logFullMatches.length;
    idx = idx - 1;
    if (idx < 0) idx = this.logFullMatches.length - 1;
    this._pauseLogFollow();
    this._jumpToMatchIdx(idx);
  },
  logFullNextMatch() {
    if (this.logFullLoading || this.logFullQuery.trim() !== this._logFullResultQuery || !this.logFullMatches.length) return;
    let idx = this.logFullMatchIdx + 1;
    if (idx >= this.logFullMatches.length) idx = 0;
    this._pauseLogFollow();
    this._jumpToMatchIdx(idx);
  },
};

window.monitorLogRenderMixin = {
  // ═══════════════════════════════════════════════════════════
  //  日志标签外壳（与采样预览 / 输出文件同源 .m-view-header + 方案 B 贴底条）
  // ═══════════════════════════════════════════════════════════
  _logsTabShellHtml(t) {
    let html = '<div class="m-section m-logs-section">';

    // 1. Native .m-view-header toolbar
    html += '<div class="m-view-header m-logs-header">';

    // Left: single segmented severity filter
    html += '<div class="m-segmented" role="group" aria-label="' + this.esc(t('logLevelFilter')) + '">';
    html += '<button type="button" class="m-segmented-btn" :class="{ active: logLevel === \'all\' }" @click="setLogLevel(\'all\')">' + this.esc(t('logLevelAll')) + '</button>';
    html += '<button type="button" class="m-segmented-btn m-seg-warn" :class="{ active: logLevel === \'warn\' }" @click="setLogLevel(\'warn\')">' + this.esc(t('logLevelWarn'))
      + '<span class="m-log-seg-cnt" :class="{ \'has-items\': logWarnCount > 0 }" x-show="logWarnCount > 0" x-text="logWarnCount"></span></button>';
    html += '<button type="button" class="m-segmented-btn m-seg-error" :class="{ active: logLevel === \'error\' }" @click="setLogLevel(\'error\')">' + this.esc(t('logLevelError'))
      + '<span class="m-log-seg-cnt" :class="{ \'has-items\': logErrorCount > 0 }" x-show="logErrorCount > 0" x-text="logErrorCount"></span></button>';
    html += '</div>';

    // Middle: native search box with inline match nav
    html += '<div class="m-log-search">';
    html += '<svg class="m-log-search-icon" viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="7.5"/><path d="m20 20-3.8-3.8"/></svg>';
    html += '<input id="monitorLogSearchInput" type="text" class="m-log-search-input" :value="logFullQuery" placeholder="' + this.esc(t('searchFullLog'))
      + '" @input="onLogSearchInput($event.target.value)" @keydown.enter.prevent="onLogSearchEnter($event.shiftKey)" @keydown.escape.prevent="clearLogSearch()">';
    html += '<span class="m-log-match-badge" x-show="logFullQuery.trim()" :class="{ \'is-stale\': logFullLoading || logFullQuery.trim() !== _logFullResultQuery }" x-text="(logFullLoading || logFullQuery.trim() !== _logFullResultQuery) ? \'…\' : (logFullMatches.length ? logFullMatchText() : t(\'monitor.noResults\'))"></span>';
    html += '<button type="button" class="m-log-search-mini" x-show="logFullQuery.trim()" @click="logFullPrevMatch()" :disabled="logFullLoading || logFullQuery.trim() !== _logFullResultQuery || !logFullMatches.length" title="' + this.esc(t('logPrevMatch')) + '">&#8249;</button>';
    html += '<button type="button" class="m-log-search-mini" x-show="logFullQuery.trim()" @click="logFullNextMatch()" :disabled="logFullLoading || logFullQuery.trim() !== _logFullResultQuery || !logFullMatches.length" title="' + this.esc(t('logNextMatch')) + '">&#8250;</button>';
    html += '<button type="button" class="m-log-search-mini m-log-only-match" x-show="logFullQuery.trim()" :class="{ active: logOnlyMatches }" @click="toggleLogOnlyMatches()" title="' + this.esc(t('logOnlyMatchesHint')) + '">' + this.esc(t('logOnlyMatches')) + '</button>';
    html += '<button type="button" class="m-log-search-mini m-log-search-clear" x-show="logFullQuery.trim()" @click="clearLogSearch()" title="' + this.esc(t('logClearSearch')) + '" aria-label="' + this.esc(t('logClearSearch')) + '">&times;</button>';
    html += '</div>';

    // Right: 3 clearly separated control groups (native compact switches | Go to & Follow | Copy & Download)
    html += '<div class="m-log-right-tools">';

    // Group 1: Native compact switches (Auto fold / Auto wrap)
    html += '<label class="m-log-switch" :class="{ \'is-disabled\': logLevel !== \'all\' || logOnlyMatches || logTotal <= 0 }" title="' + this.esc(t('logFoldProgressHint')) + '">';
    html += '<span>' + this.esc(t('logFoldProgress')) + '</span>';
    html += '<span class="toggle"><input type="checkbox" role="switch" :checked="logFoldProgress && logLevel === \'all\' && !logOnlyMatches" :disabled="logLevel !== \'all\' || logOnlyMatches || logTotal <= 0" @change="setLogFoldProgress($event.target.checked)"><span class="toggle-track"><span class="toggle-thumb"></span></span></span>';
    html += '</label>';

    html += '<label class="m-log-switch" title="' + this.esc(t('logWordWrapHint')) + '">';
    html += '<span>' + this.esc(t('logWordWrap')) + '</span>';
    html += '<span class="toggle"><input type="checkbox" role="switch" :checked="logWordWrap" @change="setLogWordWrap($event.target.checked)"><span class="toggle-track"><span class="toggle-thumb"></span></span></span>';
    html += '</label>';

    html += '<span class="m-log-sep" aria-hidden="true"></span>';

    // Group 2: Segmented navigation (Top / Bottom / Go to...) & Live-only Option B Follow
    html += '<div class="m-log-goto-wrap" @click.outside="logGotoOpen = false" @keydown.escape.prevent.stop="closeLogGoto(true)">';
    html += '<div class="m-segmented m-log-nav-seg" role="group" aria-label="' + this.esc(t('logGotoLine')) + '">';
    html += '<button type="button" class="m-segmented-btn m-log-nav-btn" :disabled="!canLogJumpToTop()" @click="logFullFirstPage()" title="' + this.esc(t('firstPage')) + '">';
    html += '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 4h14"/><path d="M12 20V8"/><polyline points="6 14 12 8 18 14"/></svg>';
    html += '<span>' + this.esc(t('firstPage')) + '</span></button>';
    html += '<button type="button" class="m-segmented-btn m-log-nav-btn" :disabled="!canLogJumpToBottom()" @click="logJumpToBottom()" :title="isLogLiveMode() && !logAutoScroll ? t(\'monitor.logResumeLatest\') : t(\'monitor.logBottom\')">';
    html += '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 20h14"/><path d="M12 4v12"/><polyline points="6 10 12 16 18 10"/></svg>';
    html += '<span>' + this.esc(t('logBottom')) + '</span></button>';
    html += '<button id="monitorLogGotoBtn" type="button" class="m-segmented-btn m-log-nav-btn" :disabled="logTotal <= 0 || logFullLoading" :aria-expanded="logGotoOpen ? \'true\' : \'false\'" @click="toggleLogGoto()" title="' + this.esc(t('logGotoLineHint')) + '">' + this.esc(t('logGotoLine')) + '</button>';
    html += '</div>';
    html += '<div class="m-log-goto-pop" x-show="logGotoOpen" x-cloak>';
    html += '<span class="m-log-goto-label">' + this.esc(t('logLineNumber')) + '</span>';
    html += '<input id="monitorLogGotoInput" type="number" min="1" :max="Math.max(1, logTotal)" x-model="logGotoValue" :placeholder="logTotal > 0 ? (\'1 - \' + logTotal) : \'\'" @keydown.enter.prevent="gotoLogLine(logGotoValue)" @keydown.escape.prevent.stop="closeLogGoto(true)">';
    html += '<button type="button" class="btn btn-sm btn-secondary" @click="gotoLogLine(logGotoValue)">' + this.esc(t('logJump')) + '</button>';
    html += '</div></div>';

    html += '<button type="button" class="btn btn-sm btn-ghost m-log-toggle m-log-follow-btn" x-show="isLogLiveMode()" :class="{ active: logAutoScroll }" @click="toggleLogFollow()" :title="logAutoScroll ? t(\'monitor.logFollowActiveHint\') : t(\'monitor.logFollowPausedHint\')">';
    html += '<i class="m-log-state-mark" :class="logAutoScroll ? \'is-live\' : \'is-paused\'" aria-hidden="true"></i>';
    html += '<span>' + this.esc(t('logFollowShort')) + '</span></button>';

    html += '<span class="m-log-sep" aria-hidden="true"></span>';

    // Group 3: Universal utility icons (Copy / Download)
    html += '<button type="button" class="btn-icon m-log-icon-btn" @click="copyLogs()" :disabled="logEffectiveTotal() <= 0 || logFullLoading" title="' + this.esc(t('copyPage')) + '" aria-label="' + this.esc(t('copyPage')) + '">';
    html += '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="12" height="12" rx="1.5"/><path d="M5 15H4a1.5 1.5 0 0 1-1.5-1.5V4.5A1.5 1.5 0 0 1 4 3h9a1.5 1.5 0 0 1 1.5 1.5V5"/></svg></button>';

    html += '<button type="button" class="btn-icon m-log-icon-btn" @click="downloadLogs()" :disabled="!_hasLogSource() || logTotal <= 0" :title="logDownloadTitle()" aria-label="' + this.esc(t('downloadFullLog')) + '">';
    html += '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 19v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg></button>';

    html += '</div></div>'; // end right-tools & header

    // 2. Standalone Log Panel (error strip + clean viewport + Option B docked bottom notice)
    html += '<div class="m-log-panel">';
    html += '<div class="m-log-error-strip" :class="{ \'is-resolved\': _logErrorStripIsResolved() }" x-show="_logShowErrorStrip()" x-cloak>';
    html += '<div class="m-log-error-summary">';
    html += '<strong class="m-log-error-label">' + this.esc(t('logErrorDetected')) + '</strong>';
    html += '<span class="m-log-error-msg" :title="logErrorHeadline" x-text="logErrorHeadline"></span>';
    html += '<span class="m-log-error-line" x-show="logErrorLine" x-text="t(\'monitor.logLineAt\').replace(\'{n}\', logErrorLine)"></span>';
    html += '</div>';
    html += '<div class="m-log-error-actions">';
    html += '<button type="button" class="btn btn-sm btn-secondary" x-show="logErrorLine" @click="jumpToLogError()">' + this.esc(t('logJumpError')) + '</button>';
    html += '<button type="button" class="btn btn-sm btn-secondary" @click="copyLogErrorSummary()">' + this.esc(t('logCopyError')) + '</button>';
    html += '</div></div>';

    html += '<div class="m-log-viewport-wrap">';
    html += '<div id="monitorDashboardLogs" class="monitor-logs-container" :class="{ \'is-wrap\': logWordWrap }"></div>';
    html += '</div>'; // end viewport-wrap

    // Option B Docked Bottom Notice (visible ONLY in live mode when auto-follow is paused)
    html += '<div class="m-log-dock-notice" x-show="isLogLiveMode() && !logAutoScroll && logTotal > 0" x-cloak>';
    html += '<div class="m-log-dock-info">';
    html += '<span>' + this.esc(t('logFollowPausedNotice')) + '</span>';
    html += '<span class="m-log-dock-unread" x-show="logUnreadCount > 0" x-text="t(\'monitor.logUnreadLines\').replace(\'{n}\', logUnreadCount > 999 ? \'999+\' : logUnreadCount)"></span>';
    html += '</div>';
    html += '<button type="button" class="btn btn-sm btn-primary m-log-dock-btn" @click="logJumpToBottom()">' + this.esc(t('logResumeLatest')) + '</button>';
    html += '</div>';

    html += '</div></div>';
    return html;
  },

  _hasLogTextSelection(container) {
    if (!container || typeof window === 'undefined' || !window.getSelection) return false;
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || !String(sel).trim()) return false;
    try {
      return !!(container.contains?.(sel.anchorNode) || container.contains?.(sel.focusNode));
    } catch (_) {
      return false;
    }
  },

  _renderLogs(contentEl, d, t, shouldRebuildShell, restoreTabScroll = false) {
    if (!this._logPrefsLoaded) {
      this._logPrefsLoaded = true;
      this._loadLogViewPreferences();
    }
    const shellInDom = !!contentEl.querySelector('#monitorDashboardLogs');
    if (shouldRebuildShell || !shellInDom || this._builtLogLocale !== this._shellLocale) {
      this._builtLogLocale = this._shellLocale;
      contentEl.innerHTML = this._logsTabShellHtml(t);
      this._forceLogRebuild = true;
      this._bindLogScroll(contentEl);
      this._ensureLogShortcuts();
    }
    if (this._needsLogTailFetch()) {
      this._logFullNeedsResync = false;
      if (this._hasLogSource()) {
        this._logFullLoaded = true;
        this.fetchLogSlice({ tail: true, silent: true });
      }
    }
    if (this._forceLogRebuild || this._logFullSlide) {
      const container = contentEl.querySelector('#monitorDashboardLogs');
      if (!this._forceLogRebuild && this._logFullSlide && this._hasLogTextSelection(container)) {
        this._logSlideDeferred = true;
        this._logFullSlide = false;
      } else {
        this._logSlideDeferred = false;
        this._populateFullLogs(contentEl, !this._forceLogRebuild);
        this._forceLogRebuild = false;
        this._logFullSlide = false;
      }
    } else if (restoreTabScroll && this._logSavedScroll) {
      this._restoreLogTabScroll(contentEl);
    }
  },

  _triggerLogJumpFlash(lineNo) {
    if (this._logJumpFlashTimer) clearTimeout(this._logJumpFlashTimer);
    this._logJumpFlashLine = lineNo || null;
    if (!lineNo) { this._logJumpFlashTimer = null; return; }
    this._logJumpFlashTimer = setTimeout(() => {
      this._logJumpFlashTimer = null;
      this._clearLogJumpFlash();
    }, 2200);
  },

  _clearLogJumpFlash() {
    if (this._logJumpFlashTimer) { clearTimeout(this._logJumpFlashTimer); this._logJumpFlashTimer = null; }
    if (this._logJumpFlashLine == null) return;
    this._logJumpFlashLine = null;
    if (typeof document !== 'undefined') {
      const container = document.getElementById('monitorDashboardLogs');
      container?.querySelectorAll('.log-line-jump-flash').forEach(el => el.classList.remove('log-line-jump-flash'));
    }
  },

  _setPinnedLine(lineNo) {
    const prev = this.logPinnedLine;
    const next = (lineNo == null || prev === lineNo) ? null : lineNo;
    this.logPinnedLine = next;
    if (typeof document === 'undefined') return;
    const container = document.getElementById('monitorDashboardLogs');
    if (!container || typeof container.querySelectorAll !== 'function') return;
    if (prev != null) {
      container.querySelectorAll(`.log-line[data-line-no="${prev}"]`).forEach(el => {
        el.classList?.remove?.('log-line-pinned');
      });
    }
    if (next != null) {
      container.querySelectorAll(`.log-line[data-line-no="${next}"]`).forEach(el => {
        if (!el.classList?.contains?.('log-line-current-match') && !el.classList?.contains?.('log-line-jump-flash')) {
          el.classList?.add?.('log-line-pinned');
        }
      });
    }
  },

  _ensureLogShortcuts() {
    if (this._logKeyHandler || typeof window === 'undefined' || !window.addEventListener) return;
    this._logKeyHandler = (e) => {
      if (this.currentRoute !== 'monitor-dashboard' || this.monitorTab !== 'logs') return;
      if (document.querySelector('dialog[open]')) return;
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === 'f') {
        const inp = document.getElementById('monitorLogSearchInput');
        if (inp) { e.preventDefault(); inp.focus(); inp.select(); }
      } else if (mod && e.key.toLowerCase() === 'g') {
        if (this.logTotal > 0) {
          e.preventDefault();
          this.logGotoOpen = true;
          this._focusLogGotoInput();
        }
      } else if (e.key === 'Escape') {
        if (this.logGotoOpen) {
          e.preventDefault();
          this.closeLogGoto(true);
          return;
        }
        const tag = (document.activeElement && document.activeElement.tagName || '').toLowerCase();
        if (tag === 'input' || tag === 'textarea') return;
        this._clearLogJumpFlash();
        if (this.logPinnedLine != null) {
          this._setPinnedLine(null);
        }
      }
    };
    window.addEventListener('keydown', this._logKeyHandler);
    if (!this._logSelectionHandler && typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
      this._logSelectionHandler = () => {
        if (!this._logSlideDeferred) return;
        const container = document.getElementById('monitorDashboardLogs');
        if (!this._hasLogTextSelection(container)) {
          this._logSlideDeferred = false;
          this._logFullSlide = true;
          this.scheduleRender?.();
        }
      };
      document.addEventListener('selectionchange', this._logSelectionHandler);
    }
  },

  // ── 日志行结构解析 & 进度折叠 ──────────────────────────
  _PROGRESS_BAR_RE: /^\s*(steps|Sampling):\s+\d{1,3}%\|[^|]*\|\s*(\d+)\s*\/\s*(\d+)(.*)$/i,
  _TRACEBACK_RE: /^\s*Traceback \(most recent call last\):/i,
  _STANDALONE_ERR_RE: /(?:CUDA out of memory|OutOfMemoryError|exited with code [1-9])/i,
  _EXC_PREFIX_RE: /^[A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit):/,
  _WARNING_LINE_RE: /(?:(?:^[ \t]*\[[^\s\]]+\]|\|[^|\r\n]*)-WARNING:|^[ \t]*W\d{4}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?\b|(?:^|:\s*)(?:Syntax|User|Future|Deprecation|PendingDeprecation|Runtime|Resource|Import|Bytes|Unicode)Warning:)/,

  _parseLogRecord(line) {
    const text = String(line || '').trimEnd();
    const match = text.match(/^(?:(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:[.,]\d+)?|\[\d{2}\/\d{2}\/\d{2} \d{2}:\d{2}:\d{2}\])\s+|([ \t]*))(DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL|FATAL)\s+(.*)$/);
    if (!match) return null;
    const source = match[4].match(/^(.*\S)[ \t]+([\w.-]+\.py:\d+)$/);
    const message = source ? source[1].trimEnd() : match[4];
    const location = source ? source[2] : '';
    return {
      timestamp: match[1] || '',
      indent: match[2] || '',
      level: match[3],
      message,
      source: location,
      key: [match[3], message, location].join('\u0000'),
    };
  },

  _parseElapsedSeconds(text) {
    const raw = String(text || '').trim();
    const m = raw.match(/^(?:(\d+):)?(\d{1,2}):(\d{2})$/);
    if (!m) return null;
    const hours = m[1] ? Number(m[1]) : 0;
    const mins = Number(m[2]);
    const secs = Number(m[3]);
    if (!Number.isFinite(hours) || !Number.isFinite(mins) || !Number.isFinite(secs)) return null;
    return hours * 3600 + mins * 60 + secs;
  },

  _formatElapsedDuration(totalSeconds) {
    const sec = Math.round(Number(totalSeconds));
    if (!Number.isFinite(sec) || sec <= 0) return '';
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = sec % 60;
    const pad2 = n => String(n).padStart(2, '0');
    return h > 0 ? `${h}:${pad2(m)}:${pad2(s)}` : `${pad2(m)}:${pad2(s)}`;
  },

  _parseProgressBarMeta(line) {
    const m = String(line || '').match(this._PROGRESS_BAR_RE);
    if (!m) return null;
    const kind = m[1].toLowerCase();
    const tail = m[4];
    const speedM = tail.match(/([0-9.]+\s*(?:s\/it|it\/s))/i);
    const elapsedM = tail.match(/\[([^<\]]+)/);
    const meta = {
      kind,
      cur: Number(m[2]),
      total: Number(m[3]),
      speed: speedM ? speedM[1].replace(/\s+/g, '') : '',
      elapsed: elapsedM ? elapsedM[1].trim() : '',
    };
    if (kind === 'steps') {
      const lossM = tail.match(/avr_loss=([+-]?(?:nan|inf|[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?))/i);
      meta.loss = lossM ? lossM[1] : '';
    }
    return meta;
  },

  _classifyDisplaySeverity(line, prevSeverity, record) {
    const rec = record !== undefined ? record : this._parseLogRecord(line);
    if (rec) {
      const lv = rec.level.toUpperCase();
      if (lv === 'ERROR' || lv === 'CRITICAL' || lv === 'FATAL') return 'error';
      if (lv === 'WARNING' || lv === 'WARN') return 'warn';
      return 'normal';
    }
    if (!line || !line.trim()) return 'normal';
    if (this._TRACEBACK_RE.test(line)) return 'error';
    if (prevSeverity === 'error' && (/^[ \t]/.test(line) || /^[A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit)(?::|$)/.test(line.trim()))) {
      return 'error';
    }
    if (this._STANDALONE_ERR_RE.test(line) || this._EXC_PREFIX_RE.test(line.trim())) return 'error';
    if (this._WARNING_LINE_RE.test(line)) return 'warn';
    return 'normal';
  },

  _coalesceRichLogLines(lines, baseOffset, search = '', activeLine = null) {
    const entries = [];
    const needle = search.toLowerCase();
    const sparseNums = Array.isArray(this.logLineNumbers) ? this.logLineNumbers : null;
    (lines || []).forEach((line, index) => {
      const text = String(line || '');
      const record = this._parseLogRecord(text);
      const key = record ? record.key : null;
      const lineNo = sparseNums ? sparseNums[index] : ((baseOffset || 0) + index + 1);
      const last = entries[entries.length - 1];
      if (key && last && key === last.key && last.endLineNo + 1 === lineNo) {
        last.count++;
        last.endLineNo = lineNo;
        last.lastTime = record.timestamp;
        last.items.push({ lineNo, text, record });
        if (lineNo - 1 === activeLine || (activeLine == null && needle && text.toLowerCase().includes(needle))) {
          last.text = text;
          last.record = record;
          last.displayLineNo = lineNo;
        }
      } else {
        entries.push({
          text, record, key, count: 1, lineNo, endLineNo: lineNo, displayLineNo: lineNo,
          firstTime: record?.timestamp || '', lastTime: record?.timestamp || '',
          items: [{ lineNo, text, record }],
        });
      }
    });
    return entries;
  },

  _buildDisplayItems(lines, baseOffset, search, activeLine) {
    const coalesced = this._coalesceRichLogLines(lines, baseOffset, search, activeLine);
    const foldEnabled = !!(this.logFoldProgress && this.logLevel === 'all' && !this.logOnlyMatches);
    if (!foldEnabled) return coalesced.map(e => ({ type: 'line', entry: e }));

    const result = [];
    let i = 0;
    const n = coalesced.length;
    const isLiveTail = this.isLogLiveMode() && this.isOnLogTailWindow();
    const expandedBursts = this._logExpandedBursts || (this._logExpandedBursts = {});

    while (i < n) {
      const item = coalesced[i];
      const barMeta = item.count === 1 ? this._parseProgressBarMeta(item.text) : null;
      if (!barMeta) {
        // Suppress orphan blank lines directly adjacent to a progress burst.
        if (!item.text.trim()) {
          const prevWasBurst = result.length && result[result.length - 1].type === 'burst';
          const nextIsBar = (i + 1 < n) && coalesced[i + 1].count === 1 && !!this._parseProgressBarMeta(coalesced[i + 1].text);
          if (prevWasBurst || nextIsBar) { i++; continue; }
        }
        result.push({ type: 'line', entry: item });
        i++;
        continue;
      }

      // Gather contiguous lines of the same progress kind (steps or sampling), tolerating stray blank lines between them.
      const kind = barMeta.kind;
      const burstItems = [{ entry: item, meta: barMeta }];
      let j = i + 1;
      while (j < n) {
        const nextItem = coalesced[j];
        if (!nextItem.text.trim()) {
          if (j + 1 < n && coalesced[j + 1].count === 1) {
            const lookahead = this._parseProgressBarMeta(coalesced[j + 1].text);
            if (lookahead && lookahead.kind === kind) { j++; continue; }
          }
          break;
        }
        const nextMeta = nextItem.count === 1 ? this._parseProgressBarMeta(nextItem.text) : null;
        if (!nextMeta || nextMeta.kind !== kind) break;
        burstItems.push({ entry: nextItem, meta: nextMeta });
        j++;
      }

      if (burstItems.length < 2) {
        result.push({ type: 'line', entry: item });
        i = j;
        continue;
      }

      // Check if this burst sits at the live active tail (only trailing blank lines after it).
      let trailingOnlyBlank = true;
      for (let k = j; k < n; k++) {
        if (coalesced[k].text.trim()) { trailingOnlyBlank = false; break; }
      }
      const isActiveTailBurst = isLiveTail && trailingOnlyBlank;

      const startLineNo = burstItems[0].entry.lineNo;
      const endLineNo = burstItems[burstItems.length - 1].entry.endLineNo;
      if (expandedBursts[startLineNo] === undefined) {
        for (const k of Object.keys(expandedBursts)) {
          const kn = Number(k);
          if (kn > startLineNo && kn <= endLineNo) {
            expandedBursts[startLineNo] = expandedBursts[k];
            delete expandedBursts[k];
            break;
          }
        }
      }
      const containsTarget = activeLine != null && (activeLine + 1) >= startLineNo && (activeLine + 1) <= endLineNo;
      const explicitState = expandedBursts[startLineNo];
      if (containsTarget && this._logScrollTarget != null && explicitState === undefined) {
        expandedBursts[startLineNo] = true;
      }
      const isExpanded = explicitState !== undefined ? !!explicitState : containsTarget;

      const foldItems = isActiveTailBurst ? burstItems.slice(0, -1) : burstItems;
      if (foldItems.length > 0) {
        const firstMeta = foldItems[0].meta;
        const lastMeta = foldItems[foldItems.length - 1].meta;
        let lossStart = '';
        let lossEnd = '';
        for (let k = 0; k < foldItems.length; k++) {
          if (foldItems[k].meta.loss) { lossStart = foldItems[k].meta.loss; break; }
        }
        for (let k = foldItems.length - 1; k >= 0; k--) {
          if (foldItems[k].meta.loss) { lossEnd = foldItems[k].meta.loss; break; }
        }
        let duration = '';
        if (kind === 'steps') {
          let firstSec = null;
          let lastSec = null;
          for (let k = 0; k < foldItems.length; k++) {
            const s = this._parseElapsedSeconds(foldItems[k].meta.elapsed);
            if (s != null) { firstSec = s; break; }
          }
          for (let k = foldItems.length - 1; k >= 0; k--) {
            const s = this._parseElapsedSeconds(foldItems[k].meta.elapsed);
            if (s != null) { lastSec = s; break; }
          }
          if (firstSec != null && lastSec != null && lastSec > firstSec) {
            duration = this._formatElapsedDuration(lastSec - firstSec);
          }
        }
        const totalVal = lastMeta.total;
        const toVal = lastMeta.cur;
        const incomplete = kind === 'sampling' && !isActiveTailBurst && totalVal > 0 && toVal < totalVal;
        const lossNonFinite = !!lossEnd && /^(?:[+-]?nan|[+-]?inf)$/i.test(lossEnd);
        result.push({
          type: 'burst',
          kind,
          activeTail: isActiveTailBurst,
          startLineNo,
          endLineNo: foldItems[foldItems.length - 1].entry.endLineNo,
          fromVal: firstMeta.cur,
          toVal,
          totalVal,
          lineCount: foldItems.length,
          speed: lastMeta.speed || firstMeta.speed,
          lossStart,
          loss: lossEnd,
          lossNonFinite,
          duration,
          elapsed: lastMeta.elapsed || firstMeta.elapsed || '',
          incomplete,
          expanded: isExpanded,
          entries: foldItems.map(bi => bi.entry),
        });
      }
      if (isActiveTailBurst) {
        result.push({ type: 'line', entry: burstItems[burstItems.length - 1].entry, isLiveTailLine: true });
      }
      i = j;
    }
    return result;
  },

  _captureLogScrollAnchor(direction) {
    if (typeof document === 'undefined') return null;
    const container = document.getElementById('monitorDashboardLogs');
    if (!container) return null;
    const scrollTop = container.scrollTop;
    const rows = container.querySelectorAll('.log-line[data-line-no], .log-fold-row[data-burst-start]');
    let anchorLineNo = null;
    let deltaTop = 0;
    for (let i = 0; i < rows.length; i++) {
      const el = rows[i];
      if (el.offsetTop + el.offsetHeight >= scrollTop) {
        anchorLineNo = Number(el.dataset.lineNo || el.dataset.burstStart) || null;
        deltaTop = el.offsetTop - scrollTop;
        break;
      }
    }
    return {
      direction,
      lineNo: anchorLineNo,
      deltaTop,
      prevScrollHeight: container.scrollHeight,
      prevScrollTop: scrollTop,
    };
  },

  _restoreLogScrollAnchor(container, anchor) {
    if (!container || !anchor) return false;
    if (anchor.lineNo != null) {
      let target = container.querySelector(`.log-line[data-line-no="${anchor.lineNo}"]`);
      if (!target) {
        const folds = container.querySelectorAll('.log-fold-row[data-burst-start]');
        for (let i = 0; i < folds.length; i++) {
          const s = Number(folds[i].dataset.burstStart) || 0;
          const e = Number(folds[i].dataset.burstEnd) || 0;
          if (anchor.lineNo >= s && anchor.lineNo <= e) { target = folds[i]; break; }
        }
      }
      if (target) {
        container.scrollTop = Math.max(0, target.offsetTop - anchor.deltaTop);
        return true;
      }
    }
    if (anchor.direction === 'up') {
      const delta = container.scrollHeight - anchor.prevScrollHeight;
      container.scrollTop = Math.max(0, anchor.prevScrollTop + Math.max(0, delta));
      return true;
    }
    container.scrollTop = anchor.prevScrollTop;
    return true;
  },

  _maybeAutoFillLogViewport(container) {
    if (!container || this._logEdgeLoading || this.logFullLoading || !this._hasLogSource()) return;
    if (container.clientHeight <= 0) return;
    if ((this.logFullLines || []).length >= this._logMaxWindowSize()) return;
    if (container.scrollHeight > container.clientHeight + 160) return;
    if (this.logFullOffset > 0 && this.isOnLogTailWindow()) {
      void this._loadAdjacentLogChunk('up', { preserveFollow: true });
    } else if (!this.isOnLogTailWindow()) {
      void this._loadAdjacentLogChunk('down', { preserveFollow: true });
    }
  },

  _currentLogRenderContext(scrollTargetLine = null) {
    const search = this._logFullResultQuery || '';
    const matches = this.logFullMatches || [];
    const activeMatchLine = (search && this.logFullMatchIdx >= 0 && matches.length)
      ? matches[this.logFullMatchIdx]
      : null;
    const matchSet = search ? new Set(matches) : null;
    return {
      search,
      activeMatchLine,
      matchSet,
      scrollTargetLine: scrollTargetLine != null ? scrollTargetLine : activeMatchLine,
      activeNode: null,
    };
  },

  // ── 完整日志渲染（留白行号、语法着色、F3 吸顶折叠、无感边缘续载）──
  _populateFullLogs(contentEl, keepScrollTop = false) {
    const container = contentEl.querySelector('#monitorDashboardLogs');
    if (!container) return;

    const offset = this.logFullOffset || 0;
    const lines = this.logFullLines || [];
    const burstRenderCtx = this._currentLogRenderContext(this._logScrollTarget);
    const { search, activeMatchLine, matchSet, scrollTargetLine } = burstRenderCtx;

    // Dynamic gutter width so 6-digit line numbers never misalign
    const maxDigits = String(Math.max(this.logTotal || 0, offset + lines.length, 999)).length;
    container.style.setProperty('--log-gutter-w', Math.max(50, maxDigits * 8 + 22) + 'px');

    if (this.logFullLoading && !lines.length) {
      container.innerHTML = '<div class="log-empty dashboard-empty"><p>' + this.esc(this._logEmptyMessage(true)) + '</p></div>';
      return;
    }
    if (!lines.length) {
      const msg = (this.logLevel !== 'all' || this.logOnlyMatches)
        ? this.t('monitor.logFilterEmpty')
        : this._logEmptyMessage(false);
      container.innerHTML = '<div class="log-empty dashboard-empty"><p>' + this.esc(msg) + '</p></div>';
      return;
    }

    const displayItems = this._buildDisplayItems(lines, offset, search, scrollTargetLine);
    const expandedRepeats = this._logExpandedRepeats || (this._logExpandedRepeats = {});
    const prevTop = container.scrollTop;

    const inner = document.createElement('div');
    inner.className = 'log-lines';

    // Subtle non-intrusive loading hint only when an edge auto-fetch takes > 160ms
    if (this.logEdgeLoadingDir === 'up' && offset > 0) {
      const topHint = document.createElement('div');
      topHint.className = 'log-edge-loading';
      topHint.textContent = this.t('monitor.logLoadingEarlier');
      inner.appendChild(topHint);
    }

    let activeNode = null;
    let prevSeverity = 'normal';

    const appendEntryNodes = (targetParent, entry) => {
      if (entry.count > 1 && expandedRepeats[entry.lineNo]) {
        entry.items.forEach((sub, idx) => {
          const sev = this._classifyDisplaySeverity(sub.text, prevSeverity, sub.record);
          prevSeverity = sev;
          const matched = !!(matchSet && matchSet.has(sub.lineNo - 1));
          const isCurrentMatch = activeMatchLine != null && activeMatchLine === (sub.lineNo - 1);
          const isTarget = scrollTargetLine != null && scrollTargetLine === (sub.lineNo - 1);
          const node = this._buildLogLineDom(
            sub.text, search, this._lineClass(sev, matched, isCurrentMatch, sub.lineNo, sub.lineNo),
            sub.lineNo, idx === 0 ? -entry.count : 1, null, sub.record,
          );
          if (isTarget) activeNode = node;
          targetParent.appendChild(node);
        });
        return;
      }

      const sev = this._classifyDisplaySeverity(entry.text, prevSeverity, entry.record);
      prevSeverity = sev;
      const matched = !!(matchSet && entry.items?.some(sub => matchSet.has(sub.lineNo - 1)));
      const { node, isTarget } = this._renderLogEntryNode(entry, search, { matchSet, activeMatchLine, scrollTargetLine, matched }, sev);
      if (isTarget) activeNode = node;
      targetParent.appendChild(node);
    };

    for (let idx = 0; idx < displayItems.length; idx++) {
      const item = displayItems[idx];
      if (item.type === 'burst') {
        prevSeverity = 'normal';
        const group = document.createElement('div');
        group.className = 'log-burst-group' + (item.expanded ? ' is-expanded' : '');
        group.dataset.burstStart = String(item.startLineNo);
        group.appendChild(this._buildFoldRowDom(item, group));
        if (item.expanded) {
          group.appendChild(this._buildBurstLinesBox(item, burstRenderCtx));
          if (!activeNode && burstRenderCtx.activeNode) activeNode = burstRenderCtx.activeNode;
        }
        inner.appendChild(group);
        continue;
      }
      appendEntryNodes(inner, item.entry);
    }

    const effTotal = this.logEffectiveTotal();
    const remainingBelow = Math.max(0, effTotal - (offset + lines.length));
    if (this.logEdgeLoadingDir === 'down' && remainingBelow > 0) {
      const botHint = document.createElement('div');
      botHint.className = 'log-edge-loading';
      botHint.textContent = this.t('monitor.logLoadingLater');
      inner.appendChild(botHint);
    }

    container.replaceChildren(inner);

    // Escape hatch when window hits max capacity or content doesn't overflow enough to scroll up
    if (offset > 0 && this.logEdgeLoadingDir !== 'up'
      && (lines.length >= this._logMaxWindowSize() || (container.clientHeight > 0 && container.scrollHeight <= container.clientHeight + 40))) {
      const moreBtn = document.createElement('button');
      moreBtn.type = 'button';
      moreBtn.className = 'log-edge-more';
      moreBtn.textContent = this.t('monitor.logLoadEarlier');
      moreBtn.addEventListener('click', () => { void this._loadAdjacentLogChunk('up'); });
      if (typeof inner.prepend === 'function') inner.prepend(moreBtn);
      else if (typeof inner.insertBefore === 'function') inner.insertBefore(moreBtn, inner.firstChild);
    }

    const anchor = this._logPendingScrollAnchor;
    this._logPendingScrollAnchor = null;

    if (anchor) {
      this._setLogScrollTop(container, c => this._restoreLogScrollAnchor(c, anchor));
    } else if (this._logScrollTarget != null && activeNode) {
      this._setLogScrollTop(container, c => {
        c.scrollTop += activeNode.getBoundingClientRect().top - c.getBoundingClientRect().top
          - (c.clientHeight - activeNode.offsetHeight) / 2;
      });
    } else if (this._logRestoreScroll != null) {
      this._setLogScrollTop(container, this._logRestoreScroll);
    } else if (this._logScrollToBottomOnce || (this.isLogLiveMode() && this.logAutoScroll) || (this._logAtBottom && !this.isLogLiveMode() && !keepScrollTop)) {
      this._scrollLogsToBottomSafe();
    } else {
      this._setLogScrollTop(container, keepScrollTop ? prevTop : 0);
    }
    this._logScrollTarget = null;
    this._logScrollToBottomOnce = false;
    this._logRestoreScroll = null;
    this._logSavedScroll = null;
    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(() => this._maybeAutoFillLogViewport(container));
    }
  },

  _lineClass(severity, matched, isCurrentMatch, lineNo, endLineNo = lineNo) {
    const cls = [];
    if (severity === 'error') cls.push('log-line-error');
    else if (severity === 'warn') cls.push('log-line-warn');
    if (matched) cls.push('log-line-match');
    if (isCurrentMatch) cls.push('log-line-current-match');
    const inFlash = this._logJumpFlashLine != null && this._logJumpFlashLine >= lineNo && this._logJumpFlashLine <= endLineNo;
    if (inFlash) cls.push('log-line-jump-flash');
    if (this.logPinnedLine != null && this.logPinnedLine >= lineNo && this.logPinnedLine <= endLineNo && !isCurrentMatch && !inFlash) cls.push('log-line-pinned');
    return cls.join(' ');
  },

  _renderLogEntryNode(entry, search, ctx, sev) {
    const matchSet = ctx?.matchSet || null;
    const activeMatchLine = ctx?.activeMatchLine ?? null;
    const scrollTargetLine = ctx?.scrollTargetLine ?? null;
    const matched = ctx?.matched !== undefined ? ctx.matched : !!(matchSet && matchSet.has(entry.lineNo - 1));
    const isCurrentMatch = activeMatchLine != null && activeMatchLine >= entry.lineNo - 1 && activeMatchLine <= entry.endLineNo - 1;
    const isTarget = scrollTargetLine != null && scrollTargetLine >= entry.lineNo - 1 && scrollTargetLine <= entry.endLineNo - 1;
    const node = this._buildLogLineDom(
      entry.text, search, this._lineClass(sev, matched, isCurrentMatch, entry.lineNo, entry.endLineNo),
      entry.displayLineNo || entry.lineNo, entry.count, entry, entry.record,
    );
    return { node, isTarget };
  },

  _runBurstHeightAnim(group, linesBox, keyframes, options, onFinish) {
    linesBox.style.contain = 'layout style paint';
    linesBox.style.overflow = 'hidden';
    const anim = linesBox.animate(keyframes, options);
    const token = { anim, linesBox };
    group._burstAnim = token;
    anim.finished.catch(() => {}).finally(() => {
      if (group._burstAnim !== token) return;
      group._burstAnim = null;
      if (!group.isConnected) return;
      onFinish(anim);
    });
  },

  _appendBurstEntries(linesBox, burst, ctx, startIdx, endIdx) {
    const entries = burst.entries || [];
    const from = Math.max(0, startIdx || 0);
    const to = Math.min(entries.length, endIdx == null ? entries.length : endIdx);
    if (from >= to) return;
    const search = ctx?.search || '';
    let prevSeverity = linesBox._lastSeverity || 'normal';
    const frag = typeof document.createDocumentFragment === 'function' ? document.createDocumentFragment() : null;
    const target = frag || linesBox;
    const guideTitle = this.t('monitor.logFoldGuideCollapseHint');
    for (let i = from; i < to; i++) {
      const entry = entries[i];
      prevSeverity = this._classifyDisplaySeverity(entry.text, prevSeverity, entry.record);
      const { node, isTarget } = this._renderLogEntryNode(entry, search, ctx, prevSeverity);
      const gutter = node.firstChild;
      if (gutter && gutter.className === 'log-gutter') {
        const guide = document.createElement('span');
        guide.className = 'log-fold-guide';
        guide.title = guideTitle;
        guide.setAttribute('aria-hidden', 'true');
        gutter.appendChild(guide);
      }
      if (isTarget && ctx) ctx.activeNode = node;
      target.appendChild(node);
    }
    if (frag) linesBox.appendChild(frag);
    linesBox._lastSeverity = prevSeverity;
    linesBox._renderedCount = to;
  },

  _buildBurstLinesBox(burst, ctx, maxInitial = Infinity) {
    const linesBox = document.createElement('div');
    linesBox.className = 'log-burst-lines';
    linesBox._renderedCount = 0;
    linesBox._lastSeverity = 'normal';
    const entries = burst.entries || [];
    this._appendBurstEntries(linesBox, burst, ctx, 0, Math.min(entries.length, maxInitial));
    return linesBox;
  },

  _trimBurstLinesForCollapse(linesBox, keepCount) {
    const children = linesBox?.children;
    if (!children || linesBox._renderedCount !== children.length) return;
    if (children.length <= keepCount) return;
    while (linesBox.children.length > keepCount && linesBox.lastElementChild) {
      linesBox.lastElementChild.remove();
    }
    linesBox._renderedCount = linesBox.children.length;
    linesBox._lastSeverity = 'normal';
  },

  _toggleBurstGroup(group, burst, expand) {
    const map = this._logExpandedBursts || (this._logExpandedBursts = {});
    map[burst.startLineNo] = expand;
    burst.expanded = expand;

    const container = typeof document !== 'undefined' ? document.getElementById('monitorDashboardLogs') : null;
    if (!group || !group.isConnected) {
      this._preserveLogScroll();
      this._forceLogRebuild = true;
      this.renderDashboard();
      return;
    }

    // Measure live height before cancelling any in-flight animation for seamless retargeting.
    let existingBox = group.querySelector('.log-burst-lines');
    const interruptedH = (group._burstAnim && existingBox) ? existingBox.getBoundingClientRect().height : null;
    if (group._burstAnim) {
      const prev = group._burstAnim;
      group._burstAnim = null;
      prev.anim?.cancel();
      if (prev.linesBox) {
        prev.linesBox.style.overflow = '';
        prev.linesBox.style.height = '';
        prev.linesBox.style.contain = '';
      }
    }

    const btn = group.querySelector('.log-fold-row');
    const hint = btn?.querySelector('.log-fold-hint');
    if (btn) {
      btn.classList.toggle('is-expanded', expand);
      btn.setAttribute('aria-expanded', expand ? 'true' : 'false');
    }
    group.classList.toggle('is-expanded', expand);
    if (hint) {
      hint.textContent = expand
        ? this.t('monitor.logCollapse')
        : (burst.lineCount > 0 ? this.t('monitor.logFoldLines').replace('{n}', String(burst.lineCount)) : this.t('monitor.logExpand'));
    }

    const reduced = typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches;
    const canAnimate = !reduced && typeof Element !== 'undefined' && typeof Element.prototype.animate === 'function';
    const entries = burst.entries || [];
    const viewH = container ? (container.clientHeight || 480) : 480;
    const visibleCap = Math.max(24, Math.ceil(viewH / 18) + 6);

    if (expand) {
      if (this.isLogLiveMode() && this.logAutoScroll && !burst.activeTail) {
        this._pauseLogFollow();
      }
      const ctx = this._currentLogRenderContext(null);
      // Build only the visible viewport slice before animating so 150-1000 row bursts stay 60fps;
      // remaining off-screen rows append silently below the fold once the curtain opens.
      const linesBox = existingBox || this._buildBurstLinesBox(burst, ctx, canAnimate && container ? visibleCap : Infinity);
      if (!existingBox) group.appendChild(linesBox);
      if ((linesBox._renderedCount ?? entries.length) < Math.min(entries.length, canAnimate && container ? visibleCap : entries.length)) {
        this._appendBurstEntries(linesBox, burst, ctx, linesBox._renderedCount || 0, canAnimate && container ? visibleCap : entries.length);
      }

      if (canAnimate && container) {
        const fullH = linesBox.scrollHeight;
        const capH = Math.max(24, Math.min(fullH, viewH));
        const fromH = interruptedH != null ? Math.min(interruptedH, capH) : 0;
        const fromOpacity = interruptedH != null && capH > 0 ? Math.min(1, fromH / capH) : 0;
        this._runBurstHeightAnim(group, linesBox, [
          { height: `${fromH}px`, paddingTop: fromH > 0 ? '2px' : '0px', paddingBottom: fromH > 0 ? '2px' : '0px', opacity: fromOpacity },
          { height: `${capH}px`, paddingTop: '2px', paddingBottom: '2px', opacity: 1 },
        ], { duration: 180, easing: 'cubic-bezier(.1, .78, .21, 1)' }, () => {
          linesBox.style.overflow = '';
          linesBox.style.height = '';
          linesBox.style.contain = '';
          if ((linesBox._renderedCount ?? entries.length) < entries.length) {
            this._appendBurstEntries(linesBox, burst, this._currentLogRenderContext(null), linesBox._renderedCount || 0, entries.length);
          }
          this._updateLogScrollFlags(container);
        });
      } else {
        if ((linesBox._renderedCount ?? entries.length) < entries.length) {
          this._appendBurstEntries(linesBox, burst, ctx, linesBox._renderedCount || 0, entries.length);
        }
      }
      if (container) {
        this._updateLogScrollFlags(container);
      }
      return;
    }

    // Collapse path: anchor cleanly if header was stuck at top, trim off-screen rows, then glide closed.
    if (!existingBox) {
      if (container) {
        this._updateLogScrollFlags(container);
      }
      return;
    }

    const groupTop = group.offsetTop;
    const groupHeight = group.offsetHeight;
    const wasSticky = !!(container && container.scrollTop > groupTop);
    const fullH = existingBox.scrollHeight;
    let startH = interruptedH != null ? interruptedH : Math.min(fullH, viewH);
    if (wasSticky && interruptedH == null && container && btn) {
      // Keep below-burst content gliding smoothly up from its current visible position.
      const remainingVisible = (groupTop + groupHeight) - container.scrollTop - btn.offsetHeight;
      startH = Math.max(32, Math.min(fullH, viewH, remainingVisible));
    }

    const anchorStickyTop = (deductHeight = 0) => {
      if (!wasSticky || !container) return;
      this._setLogScrollTop(container, groupTop);
      if (this.isLogLiveMode() && this.logAutoScroll
        && (container.scrollHeight - deductHeight - container.scrollTop - container.clientHeight) >= 24) {
        this._pauseLogFollow();
      }
    };

    if (canAnimate && startH > 0) {
      const keepCount = Math.max(24, Math.ceil(startH / 18) + 6);
      this._trimBurstLinesForCollapse(existingBox, keepCount);
      // Clip before anchorStickyTop reads scrollHeight so the buffered rows below startH cannot pause live follow.
      existingBox.style.contain = 'layout style paint';
      existingBox.style.overflow = 'hidden';
      existingBox.style.height = `${startH}px`;
      anchorStickyTop(startH);
      const fromOpacity = interruptedH != null ? Math.max(0.25, Math.min(1, startH / Math.max(24, Math.min(fullH, viewH)))) : 1;
      this._runBurstHeightAnim(group, existingBox, [
        { height: `${startH}px`, paddingTop: '2px', paddingBottom: '2px', opacity: fromOpacity },
        { height: '0px', paddingTop: '0px', paddingBottom: '0px', opacity: 0 },
      ], { duration: 150, easing: 'cubic-bezier(0.22, 1, 0.36, 1)', fill: 'forwards' }, anim => {
        anim.cancel();
        existingBox.remove();
        if (container) {
          this._updateLogScrollFlags(container);
        }
      });
    } else {
      existingBox.remove();
      anchorStickyTop(0);
      if (container) {
        this._updateLogScrollFlags(container);
      }
    }
  },

  _createFoldChevronEl() {
    if (typeof document !== 'undefined' && typeof document.createElementNS === 'function') {
      const ns = 'http://www.w3.org/2000/svg';
      const svg = document.createElementNS(ns, 'svg');
      svg.setAttribute('class', 'log-fold-chevron');
      svg.setAttribute('viewBox', '0 0 24 24');
      svg.setAttribute('fill', 'none');
      svg.setAttribute('stroke', 'currentColor');
      svg.setAttribute('stroke-width', '2.1');
      svg.setAttribute('stroke-linecap', 'round');
      svg.setAttribute('stroke-linejoin', 'round');
      svg.setAttribute('aria-hidden', 'true');
      const path = document.createElementNS(ns, 'path');
      path.setAttribute('d', 'm9 5 7 7-7 7');
      svg.appendChild(path);
      return svg;
    }
    const span = document.createElement('span');
    span.className = 'log-fold-chevron';
    return span;
  },

  _createFoldProgressBarEl(burst) {
    const track = document.createElement('span');
    track.className = 'log-fold-bar';
    track.setAttribute('aria-hidden', 'true');
    const total = Math.max(1, Number(burst.totalVal) || 1);
    const fromVal = Math.max(0, Number(burst.fromVal) || 0);
    const toVal = Math.max(0, Number(burst.toVal) || 0);
    const fromPct = Math.max(0, Math.min(100, (fromVal / total) * 100));
    const toPct = Math.max(0, Math.min(100, (toVal / total) * 100));
    const isIncomplete = !!burst.incomplete;
    const isDone = toVal >= total && !isIncomplete;

    if (burst.kind === 'steps' && fromPct > 0 && toPct > fromPct) {
      const prev = document.createElement('span');
      prev.className = 'log-fold-bar-prev' + (isDone ? ' is-done' : '');
      prev.style.width = `${toPct.toFixed(1)}%`;
      const visDelta = Math.max(9, toPct - fromPct);
      const visLeft = Math.max(0, toPct - visDelta);
      const delta = document.createElement('span');
      delta.className = 'log-fold-bar-delta' + (isDone ? ' is-done' : '');
      delta.style.left = `${visLeft.toFixed(1)}%`;
      delta.style.width = `${visDelta.toFixed(1)}%`;
      track.append(prev, delta);
    } else {
      const fill = document.createElement('span');
      fill.className = 'log-fold-bar-fill' + (isIncomplete ? ' is-warn' : (isDone ? ' is-done' : ''));
      fill.style.width = `${toPct.toFixed(1)}%`;
      track.appendChild(fill);
    }
    return track;
  },

  _buildFoldRowDom(burst, group = null) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'log-fold-row' + (burst.expanded ? ' is-expanded' : '');
    btn.setAttribute('aria-expanded', burst.expanded ? 'true' : 'false');
    btn.dataset.burstStart = String(burst.startLineNo);
    btn.dataset.burstEnd = String(burst.endLineNo);
    btn._burstRef = burst;

    const total = Math.max(1, Number(burst.totalVal) || 1);
    const pct = ((Math.max(0, Number(burst.toVal) || 0) / total) * 100).toFixed(1).replace(/\.0$/, '');
    const deltaSteps = Math.max(0, (Number(burst.toVal) || 0) - (Number(burst.fromVal) || 0));
    const baseRangeHint = this.t('monitor.logFoldRangeHint')
      .replace('{from}', String(burst.startLineNo))
      .replace('{to}', String(burst.endLineNo));
    const detailHint = burst.kind === 'steps'
      ? this.t('monitor.logFoldStepsTooltip')
        .replace('{range}', baseRangeHint)
        .replace('{lines}', this.t('monitor.logFoldLines').replace('{n}', String(burst.lineCount)))
        .replace('{pct}', pct)
        .replace('{delta}', String(deltaSteps))
      : this.t('monitor.logFoldSamplingTooltip')
        .replace('{range}', baseRangeHint)
        .replace('{lines}', this.t('monitor.logFoldLines').replace('{n}', String(burst.lineCount)))
        .replace('{pct}', pct);
    btn.title = detailHint;

    const gutter = document.createElement('span');
    gutter.className = 'log-gutter';
    gutter.textContent = String(burst.startLineNo);

    const isIncomplete = !!burst.incomplete;
    const isNonFiniteLoss = !!burst.lossNonFinite;
    const body = document.createElement('span');
    body.className = 'log-fold-body'
      + (isNonFiniteLoss ? ' is-danger' : (isIncomplete ? ' is-warn' : ''));

    const caret = this._createFoldChevronEl();

    const title = document.createElement('span');
    title.className = 'log-fold-title';
    if (burst.kind === 'sampling') {
      title.textContent = burst.activeTail ? this.t('monitor.logFoldSamplingActive') : this.t('monitor.logFoldSampling');
    } else {
      title.textContent = burst.activeTail ? this.t('monitor.logFoldStepsActive') : this.t('monitor.logFoldSteps');
    }

    const bar = this._createFoldProgressBarEl(burst);

    const range = document.createElement('span');
    range.className = 'log-fold-stat log-fold-stat-strong' + (isIncomplete ? ' is-warn' : '');
    if (burst.kind === 'sampling' && burst.fromVal === 0 && !burst.activeTail) {
      range.textContent = isIncomplete
        ? `${burst.toVal}/${burst.totalVal} ${this.t('monitor.logFoldIncomplete')}`
        : `${burst.toVal}/${burst.totalVal}`;
    } else {
      range.textContent = `${burst.fromVal}–${burst.toVal}/${burst.totalVal}`;
    }

    body.append(caret, title, bar, range);

    if (!burst.activeTail) {
      if (burst.kind === 'steps') {
        if (burst.duration) {
          const dur = document.createElement('span');
          dur.className = 'log-fold-stat';
          dur.textContent = burst.duration;
          body.appendChild(dur);
        }
        if (burst.speed) {
          const spd = document.createElement('span');
          spd.className = 'log-fold-stat';
          spd.textContent = burst.speed;
          body.appendChild(spd);
        }
        if (burst.loss) {
          const lossWrap = document.createElement('span');
          lossWrap.className = 'log-fold-stat';
          const lbl = document.createElement('span');
          lbl.className = 'log-fold-label';
          lbl.textContent = 'loss ';
          lossWrap.appendChild(lbl);
          const hasDelta = !!burst.lossStart && burst.lossStart !== burst.loss
            && !/^(?:[+-]?nan|[+-]?inf)$/i.test(burst.lossStart);
          if (hasDelta) {
            lossWrap.appendChild(document.createTextNode(`${burst.lossStart} → `));
          }
          const endEl = document.createElement('span');
          if (isNonFiniteLoss) {
            endEl.className = 'log-fold-loss-danger';
          } else if (hasDelta) {
            const sNum = Number(burst.lossStart);
            const eNum = Number(burst.loss);
            if (Number.isFinite(sNum) && Number.isFinite(eNum) && eNum < sNum) {
              endEl.className = 'log-fold-loss-down';
            }
          }
          endEl.textContent = burst.loss;
          lossWrap.appendChild(endEl);
          body.appendChild(lossWrap);
        }
      } else {
        if (burst.elapsed) {
          const elp = document.createElement('span');
          elp.className = 'log-fold-stat';
          elp.textContent = burst.elapsed;
          body.appendChild(elp);
        }
        if (burst.speed) {
          const spd = document.createElement('span');
          spd.className = 'log-fold-stat';
          spd.textContent = burst.speed;
          body.appendChild(spd);
        }
      }
    }

    const hint = document.createElement('span');
    hint.className = 'log-fold-hint';
    hint.textContent = burst.expanded
      ? this.t('monitor.logCollapse')
      : (burst.lineCount > 0 ? this.t('monitor.logFoldLines').replace('{n}', String(burst.lineCount)) : this.t('monitor.logExpand'));
    body.appendChild(hint);

    btn.append(gutter, body);
    btn.addEventListener('click', () => {
      const hostGroup = group || btn.closest?.('.log-burst-group') || null;
      this._toggleBurstGroup(hostGroup, burst, !burst.expanded);
    });
    return btn;
  },

  _buildLogLineDom(line, search, extraClass, lineNo, count = 1, entry = null, parsedRecord = undefined) {
    const div = document.createElement('div');
    div.className = 'log-line' + (extraClass ? ' ' + extraClass : '');
    if (lineNo != null) div.dataset.lineNo = String(lineNo);

    const gutter = document.createElement('span');
    gutter.className = 'log-gutter';
    gutter.textContent = lineNo != null ? String(lineNo) : '';
    if (lineNo != null) {
      gutter.title = this.t('monitor.logPinLineHint').replace('{n}', String(lineNo));
    }
    div.appendChild(gutter);

    const span = document.createElement('span');
    span.className = 'log-line-text';
    const record = parsedRecord !== undefined ? parsedRecord : (entry && 'record' in entry ? entry.record : this._parseLogRecord(line));
    if (record) {
      span.className += record.source ? ' log-line-text-split' : '';
      const main = document.createElement('span');
      main.className = 'log-line-main';
      this._renderStructuredRecord(main, record, search);
      span.appendChild(main);
      if (record.source) {
        const src = document.createElement('span');
        src.className = 'log-line-source';
        // Crisp muted gray source location; still marks search hits if user searches filename.
        src.textContent = record.source;
        if (search) this._overlaySearchMarks(src, search);
        span.appendChild(src);
      }
      if (count > 1 || count < 0) {
        const repBtn = document.createElement('button');
        repBtn.type = 'button';
        repBtn.className = 'log-repeat-count';
        if (count < 0) {
          repBtn.textContent = this.t('monitor.logCollapse');
        } else {
          repBtn.textContent = '×' + count + ' ' + this.t('monitor.logExpand');
          if (entry) {
            const range = `${entry.lineNo}–${entry.endLineNo}`;
            const times = entry.firstTime ? ` ${entry.firstTime}–${entry.lastTime}` : '';
            repBtn.title = `${this.t('monitor.logRepeatPage')}: ${count} (${range})${times}`;
          }
        }
        repBtn.addEventListener('click', (ev) => {
          ev.stopPropagation();
          const map = this._logExpandedRepeats || (this._logExpandedRepeats = {});
          const repeatKey = entry ? entry.lineNo : lineNo;
          if (map[repeatKey]) delete map[repeatKey];
          else map[repeatKey] = true;
          this._preserveLogScroll();
          this._forceLogRebuild = true;
          this.renderDashboard();
        });
        main.appendChild(repBtn);
      }
    } else {
      const cleanLine = String(line).trimEnd();
      this._highlightLogLine(span, cleanLine, search);
    }
    div.appendChild(span);
    return div;
  },

  _renderStructuredRecord(rootEl, record, search) {
    const frag = document.createDocumentFragment();
    if (record.timestamp) {
      const ts = document.createElement('span');
      ts.className = 'log-ts';
      ts.textContent = record.timestamp;
      frag.appendChild(ts);
      frag.appendChild(document.createTextNode(' '));
    } else if (record.indent) {
      frag.appendChild(document.createTextNode(record.indent));
    }
    const lv = record.level.toUpperCase();
    const lvlSpan = document.createElement('span');
    let lvlCls = 'log-lvl log-lvl-INFO';
    if (/^(ERROR|CRITICAL|FATAL)$/.test(lv)) lvlCls = 'log-lvl log-lvl-ERROR';
    else if (/^(WARNING|WARN)$/.test(lv)) lvlCls = 'log-lvl log-lvl-WARN';
    else if (lv === 'DEBUG') lvlCls = 'log-lvl log-lvl-DEBUG';
    lvlSpan.className = lvlCls;
    lvlSpan.textContent = record.level.padEnd(8, ' ');
    frag.appendChild(lvlSpan);
    frag.appendChild(document.createTextNode(' '));

    const bodyFrag = this._tokenizeBodyFragment(record.message);
    frag.appendChild(bodyFrag);
    if (search) this._overlaySearchMarks(frag, search);
    rootEl.appendChild(frag);
  },

  _logEmptyMessage(isLoading) {
    if (isLoading) return this.t('monitor.loading');
    if (this.selectedRunDir) return this.t('monitor.noLogsHistoryHint');
    const state = (this.monitorData && this.monitorData.state) || 'IDLE';
    if (state === 'RUNNING' || state === 'CREATED') return this.t('monitor.noLogsRunningHint');
    return this.t('monitor.noLogsIdleHint');
  },

  logFullMatchText() {
    const n = this.logFullMatches ? this.logFullMatches.length : 0;
    return (this.logFullMatchIdx >= 0 ? (this.logFullMatchIdx + 1) : 0) + '/' + n + (this.logFullMatchesTruncated ? '+' : '');
  },

  _updateLogScrollFlags(container) {
    if (!container) return;
    this.logAtTop = container.scrollTop <= 4;
    this.logAtBottom = (container.scrollHeight - container.scrollTop - container.clientHeight) < 24;
  },

  _setLogScrollTop(container, targetOrFn) {
    if (!container) return;
    this._logProgrammaticScroll = true;
    if (typeof targetOrFn === 'function') targetOrFn(container);
    else container.scrollTop = targetOrFn;
    this._updateLogScrollFlags(container);
    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(() => { this._logProgrammaticScroll = false; });
    } else {
      this._logProgrammaticScroll = false;
    }
  },

  _scrollLogsToBottomSafe() {
    const container = document.getElementById('monitorDashboardLogs');
    if (!container) return;
    this._setLogScrollTop(container, container.scrollHeight);
  },

  _scrollLogsToTop() {
    const container = document.getElementById('monitorDashboardLogs');
    if (!container) return;
    this._logAtBottom = false;
    this.logAutoScroll = false;
    this._setLogScrollTop(container, 0);
  },

  _disconnectLogRO() {
    if (this._logResizeObserver) {
      this._logResizeObserver.disconnect();
      this._logResizeObserver = null;
    }
  },

  _bindLogScroll(contentEl) {
    this._disconnectLogRO();
    const container = contentEl.querySelector('#monitorDashboardLogs');
    if (!container) return;
    if (typeof ResizeObserver !== 'undefined') {
      const ro = new ResizeObserver(() => {
        if (!container.isConnected || !container.clientHeight) return;
        this._updateLogScrollFlags(container);
      });
      ro.observe(container);
      this._logResizeObserver = ro;
    }
    container.onclick = (ev) => {
      const guide = ev?.target?.closest?.('.log-fold-guide');
      if (guide) {
        const hostGroup = guide.closest?.('.log-burst-group');
        const foldBtn = hostGroup?.querySelector?.('.log-fold-row');
        if (hostGroup && foldBtn?._burstRef) {
          ev.stopPropagation();
          this._toggleBurstGroup(hostGroup, foldBtn._burstRef, false);
          return;
        }
      }
      const gutter = ev?.target?.closest?.('.log-gutter');
      if (gutter) {
        const lineEl = gutter.closest?.('.log-line');
        const lineNo = Number(lineEl?.dataset?.lineNo);
        if (lineEl?.dataset?.lineNo != null && Number.isFinite(lineNo)) {
          ev.stopPropagation();
          this._setPinnedLine(lineNo);
          return;
        }
      }
      if (this._logJumpFlashLine != null) this._clearLogJumpFlash();
    };
    container.onmouseover = (ev) => {
      const guide = ev?.target?.closest?.('.log-fold-guide');
      const activeBox = guide?.closest?.('.log-burst-lines') || null;
      const prevBox = container._hoveredGuideBox || null;
      if (prevBox && prevBox !== activeBox) {
        prevBox.classList?.remove?.('is-guide-hover');
      }
      if (activeBox) {
        activeBox.classList?.add?.('is-guide-hover');
      }
      container._hoveredGuideBox = activeBox;
    };
    container.onmouseleave = () => {
      if (container._hoveredGuideBox) {
        container._hoveredGuideBox.classList?.remove?.('is-guide-hover');
        container._hoveredGuideBox = null;
      }
    };
    container.onscroll = () => {
      if (this._logProgrammaticScroll) return;
      const st = container.scrollTop;
      const bottomDist = container.scrollHeight - st - container.clientHeight;
      const atTop = st <= 4;
      const atBottom = bottomDist < 24;
      this.logAtTop = atTop;
      this.logAtBottom = atBottom;

      const onTail = this.isOnLogTailWindow();
      const hasSearchLock = !!String(this.logFullQuery || '').trim() || this._logScrollTarget != null;
      this._logAtBottom = atBottom && onTail && (!hasSearchLock || this.logAutoScroll);

      if (this.isLogLiveMode()) {
        if (this.logAutoScroll && (!atBottom || !onTail)) {
          this._pauseLogFollow(false);
        } else if (!this.logAutoScroll) {
          if (!atBottom || !onTail) this._logManualPause = false;
          else if (!hasSearchLock && !this._logManualPause) {
            this.logAutoScroll = true;
            this.logUnreadCount = 0;
            this._logPausedAtTotal = this.logTotal || 0;
            if (this._logFullNeedsResync) {
              this._logFullNeedsResync = false;
              this.fetchLogSlice({ tail: true, silent: true });
            }
          }
        }
      }

      // Seamless bidirectional edge auto-loading (zero click-to-load banners).
      if (!this._logEdgeLoading && !this.logFullLoading) {
        if (st < 220 && this.logFullOffset > 0) {
          void this._loadAdjacentLogChunk('up');
        } else if (bottomDist < 220 && !onTail) {
          void this._loadAdjacentLogChunk('down');
        }
      }
    };
    if (!container._logWheelBound && typeof container.addEventListener === 'function') {
      container._logWheelBound = true;
      container.addEventListener('wheel', (ev) => {
        if (ev.deltaY < 0 && this.isLogLiveMode() && this.logAutoScroll
            && (container.scrollHeight > container.clientHeight || this.logFullOffset > 0)) {
          this._pauseLogFollow(false);
        }
        if (this._logEdgeLoading || this.logFullLoading) return;
        const bottomDist = container.scrollHeight - container.scrollTop - container.clientHeight;
        if (ev.deltaY < 0 && container.scrollTop <= 0 && this.logFullOffset > 0) {
          void this._loadAdjacentLogChunk('up');
        } else if (ev.deltaY > 0 && bottomDist <= 1 && !this.isOnLogTailWindow()) {
          void this._loadAdjacentLogChunk('down');
        }
      }, { passive: true });
    }
  },

  // ═══════════════════════════════════════════════════════════
  //  VSCode-2026 Fixed Syntax Tokenizer (Preserves color under search!)
  //  Groups: 1=str 2=url 3=domain 4=hex 5=ts 6=path 7=mod 8=exc
  //          9=const 10=num 11=unit 12=kw 13=empty 14=stack
  // ═══════════════════════════════════════════════════════════
  _LOG_BODY_TOKEN_RE: (() => {
    const ts   = '(?:\\d{4}[-/]\\d{2}[-/]\\d{2}[ T]\\d{2}:\\d{2}:\\d{2}(?:[.,]\\d+)?(?:Z|[+-]\\d{2}:?\\d{2})?|\\b\\d{2}:\\d{2}:\\d{2}(?:[.,]\\d+)?\\b)';
    const winPath = '[A-Za-z]:\\\\(?:[\\w.\\u4e00-\\u9fff@()-]+(?: [\\w.\\u4e00-\\u9fff@()-]+){0,3}\\\\){0,12}[\\w.\\u4e00-\\u9fff@()-]+(?: [\\w.\\u4e00-\\u9fff@()-]+)?\\.(?:py|toml|json|yaml|yml|txt|log|safetensors|pt|pth|ckpt|bin|png|jpg|webp|csv|tsv|pb|h5|onnx|js|ts|exe)(?::\\d+)?';
    const posixPath = '(?:[A-Za-z]:\\\\|\\/)?(?:[\\w.\\u4e00-\\u9fff@()-]+[\\/\\\\]){0,12}(?:[\\w@()-]+\\.){1,8}(?:py|toml|json|yaml|yml|txt|log|safetensors|pt|pth|ckpt|bin|png|jpg|webp|csv|tsv|pb|h5|onnx|js|ts|exe)(?::\\d+)?';
    const path = '(?:' + winPath + '|' + posixPath + ')';
    const mod  = '\\b[a-zA-Z_]\\w*(?:\\.[a-zA-Z_]\\w+){1,10}\\b';
    const exc  = '\\b[A-Z]\\w*(?:Error|Exception|Warning|Fault)\\b';
    const cnst = '\\b(?:True|False|None|true|false|null|undefined|NaN|Inf(?:inity)?|N\\/A)\\b';
    const num  = '(?:(?<![\\w.])(?:[+-]?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)|(?<=\\b\\d+x)\\d+)';
    const unit = '(?<=\\d)(?:it\\/s|s\\/it|[sm]s|us|ns|GiB|MiB|KiB|GB|MB|KB|TB|B|%)';
    // Narrow real failure keywords — never match plain "memory" inside "memory_efficient_attention".
    const kw   = '\\b(?:Traceback|CUDA out of memory|OOM)\\b';
    return new RegExp(
      '(`[^`]*`|"[^"]*"|(?<!\\w)\'(?:\\\\.|[^\'\\\\\\r\\n])*\'(?!\\w))' +
      '|(https?:\\/\\/[^\\s,;)\\]}>]+)' +
      '|((?:\\bwww\\.(?:[\\w-]+\\.)+[a-z]{2,}(?:\\/[^\\s,;)\\]}>]*)?|\\b(?:[\\w-]+\\.){1,8}(?:com|org|net|io|dev|co|ai|app)(?![\\w])\\/[^\\s,;)\\]}>]*))' +
      '|(\\b[0-9a-f]{40}\\b|\\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\\b|\\b0x[0-9a-fA-F]+\\b)' +
      '|(' + ts + ')' +
      '|(' + path + ')' +
      '|(' + mod + ')' +
      '|(' + exc + ')' +
      '|(' + cnst + ')' +
      '|(' + num + ')' +
      '|(' + unit + ')' +
      '|(' + kw + ')' +
      '|(\\{\\s*\\}|\\[\\s*\\])' +
      '|(^\\s*at\\s+)',
      'g'
    );
  })(),

  _LOG_BODY_TOKEN_CLASSES: [
    null, 'log-str', 'log-url', 'log-url', 'log-hex', 'log-ts',
    'log-path', 'log-module', 'log-exc', 'log-const', 'log-num',
    'log-unit', 'log-kw', 'log-punct', 'log-exc',
  ],

  _tokenizeBodyFragment(text) {
    const frag = document.createDocumentFragment();
    const re = this._LOG_BODY_TOKEN_RE;
    const classes = this._LOG_BODY_TOKEN_CLASSES;
    re.lastIndex = 0;
    let lastIdx = 0;
    let m;
    while ((m = re.exec(text)) !== null) {
      if (m.index > lastIdx) frag.appendChild(document.createTextNode(text.slice(lastIdx, m.index)));
      let cls = '';
      for (let g = 1; g < classes.length; g++) {
        if (m[g] !== undefined) { cls = classes[g]; break; }
      }
      if (cls) {
        const span = document.createElement('span');
        span.className = cls;
        span.textContent = m[0];
        frag.appendChild(span);
      } else {
        frag.appendChild(document.createTextNode(m[0]));
      }
      lastIdx = re.lastIndex;
    }
    if (lastIdx < text.length) frag.appendChild(document.createTextNode(text.slice(lastIdx)));
    return frag;
  },

  _highlightLogLine(rootEl, lineText, search) {
    const frag = document.createDocumentFragment();
    const barM = String(lineText).match(/^(\s*(?:steps|Sampling|read caption|caching latents)?[^|]*?)(\d{1,3}%)\|([#-]+)\|(.*)$/i);
    if (barM) {
      if (barM[1]) frag.appendChild(document.createTextNode(barM[1]));
      const pct = document.createElement('span');
      pct.className = 'log-num';
      pct.textContent = barM[2];
      frag.appendChild(pct);
      frag.appendChild(document.createTextNode('|'));
      const filled = barM[3].replace(/-+$/, '');
      const rem = barM[3].slice(filled.length);
      if (filled) {
        const done = document.createElement('span');
        done.className = 'log-bar-done';
        done.textContent = filled;
        frag.appendChild(done);
      }
      if (rem) {
        const rest = document.createElement('span');
        rest.className = 'log-bar-rem';
        rest.textContent = rem;
        frag.appendChild(rest);
      }
      frag.appendChild(document.createTextNode('|'));
      frag.appendChild(this._tokenizeBodyFragment(barM[4]));
    } else {
      frag.appendChild(this._tokenizeBodyFragment(String(lineText)));
    }
    if (search) this._overlaySearchMarks(frag, search);
    rootEl.appendChild(frag);
  },

  // Overlay <mark> onto syntax-highlighted DOM (including across token boundaries) without losing token colors.
  _overlaySearchMarks(rootNode, search) {
    const lower = String(search || '').toLowerCase();
    if (!lower) return;
    const textNodes = [];
    let fullText = '';
    const collect = (node) => {
      for (let child = node.firstChild; child; child = child.nextSibling) {
        if (child.nodeType === 3) {
          const val = child.nodeValue || '';
          const start = fullText.length;
          fullText += val;
          textNodes.push({ node: child, start, end: fullText.length, val });
        } else if (child.nodeType === 1) {
          collect(child);
        }
      }
    };
    collect(rootNode);
    if (!fullText) return;
    const lowerFull = fullText.toLowerCase();
    const ranges = [];
    let pos = lowerFull.indexOf(lower);
    while (pos !== -1) {
      ranges.push([pos, pos + lower.length]);
      pos = lowerFull.indexOf(lower, pos + lower.length);
    }
    if (!ranges.length) return;

    let rIdx = 0;
    for (const entry of textNodes) {
      while (rIdx < ranges.length && ranges[rIdx][1] <= entry.start) rIdx++;
      if (rIdx >= ranges.length) break;
      if (ranges[rIdx][0] >= entry.end) continue;

      const rep = document.createDocumentFragment();
      let cursor = 0;
      let k = rIdx;
      while (k < ranges.length && ranges[k][0] < entry.end) {
        const segStart = Math.max(0, ranges[k][0] - entry.start);
        const segEnd = Math.min(entry.val.length, ranges[k][1] - entry.start);
        if (segStart > cursor) rep.appendChild(document.createTextNode(entry.val.slice(cursor, segStart)));
        if (segEnd > segStart) {
          const mark = document.createElement('mark');
          mark.textContent = entry.val.slice(segStart, segEnd);
          rep.appendChild(mark);
        }
        cursor = segEnd;
        if (ranges[k][1] <= entry.end) k++;
        else break;
      }
      if (cursor < entry.val.length) rep.appendChild(document.createTextNode(entry.val.slice(cursor)));
      entry.node.parentNode.replaceChild(rep, entry.node);
    }
  },

  downloadLogs() {
    const runDir = this._logSliceRunDir();
    const taskId = this._logSliceTaskId();
    if (!runDir && !taskId) {
      this.toast(this.t('monitor.logSliceNoSource'), 'error');
      return;
    }
    const params = new URLSearchParams();
    if (runDir) params.set('run_dir', runDir);
    else params.set('task_id', taskId);
    const sourceKey = this._currentLogSourceKey();
    window.triggerSafeDownload('/api/monitor/log-download?' + params.toString(), {
      frameId: 'monitor-log-download-frame',
      isCurrent: () => sourceKey === this._currentLogSourceKey(),
      onError: result => {
        this.toast(this.localizeApiError(result, 'monitor.logDownloadFailed'), 'error', { details: this.apiErrorDetails(result) });
      },
    });
  },
};
