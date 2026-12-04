/* Task restoration, requests, realtime updates and polling. */
(function () {
  const MAX_DETAIL_ATTEMPTS = 3;

  window.loraResizeTasksMixin = {
    get loraResizeRunning() {
      return ['created', 'running'].includes(this.loraResizeTask?.status);
    },

    get loraResizeProgress() {
      const p = this.loraResizeTask?.progress;
      if (!p) return 0;
      if (Number.isFinite(Number(p.percent))) return Math.max(0, Math.min(100, Number(p.percent)));
      if (p.total > 0) return Math.max(0, Math.min(100, (p.current / p.total) * 100));
      return 0;
    },

    _loraResizeTaskErrorText(task) {
      if (!task) return '';
      if (task.error_code) {
        return this.localizeApiError(
          { error_code: task.error_code, message: task.error || '' },
          'errors.loraResizeInternalError',
        );
      }
      return task.error || '';
    },

    _loraResizeGetTrackedTaskId() {
      if (this.loraResizeTask?.task_id) return this.loraResizeTask.task_id;
      try { return sessionStorage.getItem('anima-lora-resize-task-id') || ''; } catch (_) { return ''; }
    },

    _loraResizeSetTrackedTaskId(taskId) {
      try {
        if (taskId) sessionStorage.setItem('anima-lora-resize-task-id', String(taskId));
        else sessionStorage.removeItem('anima-lora-resize-task-id');
      } catch (_) {}
    },

    loraResizeClearStaleTask() {
      if (this.loraResizeRunning) return;
      this.loraResizeTask = null;
      this.loraResizeLogs = [];
      this.loraResizeLogsOpen = false;
      this.loraResizeSyncTimer();
      this._loraResizeSetTrackedTaskId('');
    },

    async _loraResizeRestoreTask(isCurrent) {
      const prevTask = this.loraResizeTask;
      const trackedTaskId = this._loraResizeGetTrackedTaskId();
      const applyRestoredTask = task => {
        const curModel = this.loraResizeStripQuotes(this.loraResizeSettings.model);
        const taskActive = ['created', 'running'].includes(task.status);
        const matchesCurrent = this._loraResizeMatchesCurrentModel(task);
        if (task.model_path && (!curModel || !matchesCurrent)) {
          if (curModel && !taskActive) {
            this.loraResizeTask = null;
            this.loraResizeLogs = [];
            this._loraResizeSetTrackedTaskId('');
            return;
          }
          if (!matchesCurrent) this._loraResizeResetModelState();
          this.loraResizeSettings.model = task.model_path;
        }
        this.loraResizeApplyTask(task);
        const prevWasRunning = prevTask?.task_id === task.task_id && ['created', 'running'].includes(prevTask.status);
        if (!prevWasRunning && task.status === 'done' && task.task_type === 'analyze' && task.analysis_id
            && this.loraResizeAnalysis?.analysis_id !== task.analysis_id
            && this._loraResizeMatchesCurrentModel(task)) {
          void this.loraResizeLoadAnalysis(task.analysis_id);
        }
      };
      try {
        const latest = await this.loraResizeRequest('/task');
        if (!isCurrent()) return;
        if (latest && latest.task_id && ['created', 'running'].includes(latest.status)) {
          applyRestoredTask(latest);
        } else if (latest && latest.task_id && trackedTaskId && latest.task_id === trackedTaskId) {
          applyRestoredTask(latest);
        } else if (trackedTaskId) {
          try {
            const ownTask = await this.loraResizeRequest('/tasks/' + encodeURIComponent(trackedTaskId) + '?include_analysis=false');
            if (!isCurrent()) return;
            if (ownTask && ownTask.task_id) {
              applyRestoredTask(ownTask);
            } else {
              this.loraResizeTask = null;
              this.loraResizeLogs = [];
              this._loraResizeSetTrackedTaskId('');
            }
          } catch (error) {
            if (!isCurrent()) return;
            if (error.status === 404 || error.errorCode === 'loraResizeTaskNotFound') {
              this.loraResizeTask = null;
              this.loraResizeLogs = [];
              this._loraResizeSetTrackedTaskId('');
            }
          }
        } else {
          this.loraResizeTask = null;
          this.loraResizeLogs = [];
        }
      } catch (_) {}
    },

    _loraResizeStopTaskSync() {
      if (this._loraResizeTimer) {
        clearInterval(this._loraResizeTimer);
        this._loraResizeTimer = null;
      }
      if (this._loraResizeTopic) {
        this.realtimeUnsubscribe(this._loraResizeTopic);
        this._loraResizeTopic = null;
      }
    },

    async loraResizeAnalyze() {
      if (this.loraResizeRunning || this.loraResizeBusy) return;
      const modelPath = this.loraResizeStripQuotes(this.loraResizeSettings.model);
      if (!modelPath) {
        this.toast(this.loraResizeT('selectModelFirst'), 'warning');
        return;
      }
      const eff = this._loraResizeEffectiveNumericSettings();
      const modelSeq = this._loraResizeModelSeq;
      const analysisSeq = ++this._loraResizeAnalysisSeq;
      this.loraResizeBusy = true;
      try {
        const data = await this.loraResizeRequest('/analyze', {
          model_path: modelPath,
          svd_method: this.loraResizeSettings.svd_method || 'qr',
          svd_lowrank_niter: this.loraResizeSettings.svd_method === 'merged' ? eff.svd_lowrank_niter : null,
          device: this.loraResizeSettings.device || null,
        });
        if (analysisSeq !== this._loraResizeAnalysisSeq || modelSeq !== this._loraResizeModelSeq || this.currentRoute !== 'lora-resize') {
          return;
        }
        const canonicalModel = data.analysis?.model_path || data.model_path;
        if (canonicalModel && !this.loraResizeInspect && canonicalModel !== this.loraResizeSettings.model) {
          this.loraResizeSettings.model = canonicalModel;
        }
        if (data.cached && data.analysis) {
          if (this.loraResizeSetAnalysis(data.analysis)) {
            this.toast(this.loraResizeT('analyzeCached'), 'success');
          }
        } else if (data.task_id) {
          this.loraResizeLogs = [];
          this.loraResizeApplyTask({
            task_id: data.task_id,
            task_type: 'analyze',
            status: data.status || 'running',
            model_path: data.model_path || this.loraResizeStripQuotes(this.loraResizeSettings.model) || modelPath,
            resolved_path: data.resolved_path || this.loraResizeInspect?.resolved_path || null,
            progress: { current: 0, total: this.loraResizeInspect?.total_layers || 0, percent: 0, current_layer: '' },
            logs: [],
            analysis_id: data.analysis_id || null,
          });
          await this.loraResizeRefreshTask();
        }
      } catch (error) {
        if (analysisSeq === this._loraResizeAnalysisSeq && modelSeq === this._loraResizeModelSeq && this.currentRoute === 'lora-resize') {
          this.toast(error.message, 'error');
        }
      } finally {
        this.loraResizeBusy = false;
      }
    },

    async loraResizeLoadAnalysis(analysisId) {
      if (!analysisId) return;
      const modelSeq = this._loraResizeModelSeq;
      const analysisSeq = ++this._loraResizeAnalysisSeq;
      try {
        const data = await this.loraResizeRequest('/analysis/' + encodeURIComponent(analysisId));
        if (analysisSeq !== this._loraResizeAnalysisSeq || modelSeq !== this._loraResizeModelSeq || this.currentRoute !== 'lora-resize') {
          return;
        }
        if (data && this._loraResizeMatchesCurrentModel(data)) this.loraResizeSetAnalysis(data);
      } catch (error) {
        if (analysisSeq !== this._loraResizeAnalysisSeq || modelSeq !== this._loraResizeModelSeq || this.currentRoute !== 'lora-resize') {
          return;
        }
        this.toast(error.message, 'error');
      }
    },

    async loraResizeExecute(overwrite = false) {
      if (this.loraResizeRunning || this.loraResizeBusy) return;
      const modelPath = this.loraResizeStripQuotes(this.loraResizeSettings.model);
      if (!modelPath) {
        this.toast(this.loraResizeT('selectModelFirst'), 'warning');
        return;
      }
      for (const k of ['new_rank', 'new_conv_rank', 'dynamic_param', 'svd_lowrank_niter']) {
        this.loraResizeCommitField(k);
      }
      if (this.loraResizeIsSameAsSource()) {
        this.toast(this.loraResizeT('overwriteSourceBlocked'), 'error');
        return;
      }
      const version = this._loraResizeBuildVersion;
      const s = this.loraResizeSettings;
      const eff = this._loraResizeEffectiveNumericSettings();
      const payload = {
        model_path: modelPath,
        output_dir: this.loraResizeStripQuotes(s.output_dir) || null,
        output_filename: this.loraResizeNormalizeOutputFilename(s.output_filename) || null,
        new_rank: eff.new_rank,
        new_conv_rank: eff.new_conv_rank > 0 ? eff.new_conv_rank : null,
        save_precision: s.save_precision || null,
        device: s.device || null,
        verbose: !!s.verbose,
        dynamic_method: s.dynamic_method || 'fixed',
        dynamic_param: s.dynamic_method && s.dynamic_method !== 'fixed' ? eff.dynamic_param : null,
        svd_method: s.svd_method || 'qr',
        svd_lowrank_niter: s.svd_method === 'merged' ? eff.svd_lowrank_niter : null,
        overwrite: !!overwrite,
      };

      this.loraResizeBusy = true;
      try {
        const data = await this.loraResizeRequest('/execute', payload);
        if (version !== this._loraResizeBuildVersion || this.currentRoute !== 'lora-resize') return;
        this.loraResizeLogs = [];
        this.loraResizeApplyTask({
          task_id: data.task_id,
          task_type: 'execute',
          status: data.status || 'running',
          model_path: this.loraResizeStripQuotes(this.loraResizeSettings.model) || modelPath,
          resolved_path: this.loraResizeInspect?.resolved_path || null,
          progress: { current: 0, total: this.loraResizeInspect?.total_layers || 0, percent: 0, current_layer: '' },
          logs: [],
          result: null,
        });
        await this.loraResizeRefreshTask();
      } catch (error) {
        if (version !== this._loraResizeBuildVersion || this.currentRoute !== 'lora-resize') return;
        if ((error.errorCode === 'loraResizeTargetExists' || error.errorCode === 'target_exists') && !overwrite) {
          this.loraResizeBusy = false;
          const confirmPath = error.saveTo || this.loraResizeTargetPath();
          const choice = await this.openConfirm({
            title: this.loraResizeT('overwriteConfirmTitle'),
            message: this.loraResizeT('overwriteConfirmMessage').replace('{path}', confirmPath),
            tone: 'danger',
            actionLabel: this.loraResizeT('overwriteConfirmAction'),
          });
          if (choice === 'confirm' && version === this._loraResizeBuildVersion && this.currentRoute === 'lora-resize') {
            await this.loraResizeExecute(true);
          }
          return;
        }
        this.toast(error.message, 'error');
      } finally {
        this.loraResizeBusy = false;
      }
    },

    async loraResizeCancel() {
      if (!this.loraResizeRunning || !this.loraResizeTask?.task_id) return;
      try {
        await this.loraResizeRequest('/tasks/' + encodeURIComponent(this.loraResizeTask.task_id) + '/cancel', {});
        this._loraResizeTaskNeedsSync = true;
        await this.loraResizeRefreshTask();
      } catch (error) {
        this.toast(error.message, 'error');
      }
    },

    loraResizeApplyTask(task) {
      if (!task?.task_id || !task.status) return;
      const prev = this.loraResizeTask;
      const sameTask = prev?.task_id === task.task_id;
      const terminalStatuses = ['done', 'failed', 'cancelled'];
      if (sameTask) {
        if (terminalStatuses.includes(prev.status) && !terminalStatuses.includes(task.status)) return;
        if (task.updated_at != null && prev.updated_at != null && task.updated_at < prev.updated_at) return;
        if (!terminalStatuses.includes(task.status) && !terminalStatuses.includes(prev.status)
            && prev.progress?.total > 0 && task.progress?.total === prev.progress.total
            && Number(task.progress?.current || 0) < Number(prev.progress?.current || 0)
            && !(task.updated_at != null && prev.updated_at != null && task.updated_at > prev.updated_at)) {
          return;
        }
      }

      const wasRunning = sameTask ? ['created', 'running'].includes(prev?.status) : false;
      if (!sameTask) this._loraResizeDetailAttempts = 0;
      this.loraResizeTask = {
        ...(sameTask ? prev : {}),
        ...task,
        realtime_truncated: Boolean(task.realtime_truncated),
      };
      this._loraResizeSetTrackedTaskId(task.task_id);
      if (Array.isArray(task.logs)) this.loraResizeLogs = task.logs;

      const nowRunning = this.loraResizeRunning;
      const topic = this.currentRoute === 'lora-resize' && nowRunning ? 'task:' + task.task_id : null;
      if (topic !== this._loraResizeTopic) {
        if (this._loraResizeTopic) this.realtimeUnsubscribe(this._loraResizeTopic);
        this._loraResizeTopic = topic;
        if (topic) this.realtimeSubscribe(topic);
      }
      this.loraResizeSyncTimer();

      if (task.analysis && this._loraResizeMatchesCurrentModel(task.analysis)) {
        this.loraResizeSetAnalysis(task.analysis);
      }

      if (wasRunning && !nowRunning) {
        if (task.status === 'done') {
          if (task.task_type === 'analyze') {
            if (!task.analysis && task.analysis_id && this._loraResizeMatchesCurrentModel(task)) {
              void this.loraResizeLoadAnalysis(task.analysis_id);
            }
            this.toast(this.loraResizeT('analyzeDone'), 'success');
          } else if (task.task_type === 'execute') {
            this.toast(this.loraResizeT('executeDone'), 'success');
          }
        } else if (task.status === 'failed' && (task.error || task.error_code)) {
          this.toast(this._loraResizeTaskErrorText(task), 'error');
        } else if (task.status === 'cancelled') {
          this.toast(this.loraResizeT('taskCancelled'));
        }
      }
    },

    loraResizeSyncTimer() {
      const needsPoll = this.currentRoute === 'lora-resize' && (this.loraResizeRunning
        ? this._loraResizeTaskNeedsSync || !this.realtimeReady || this.realtimeState !== 'online'
        : this._loraResizeNeedsFullSync(this.loraResizeTask) && this._loraResizeDetailAttempts < MAX_DETAIL_ATTEMPTS);
      if (needsPoll) {
        if (!this._loraResizeTimer) {
          this._loraResizeTimer = setInterval(() => void this.loraResizeRefreshTask(), 2000);
        }
      } else if (this._loraResizeTimer) {
        clearInterval(this._loraResizeTimer);
        this._loraResizeTimer = null;
      }
    },

    async loraResizeRefreshTask() {
      const taskId = this.loraResizeTask?.task_id;
      if (!taskId || this._loraResizeRefreshing === taskId || this.currentRoute !== 'lora-resize') return;
      const recovering = this._loraResizeNeedsFullSync(this.loraResizeTask);
      if (recovering) {
        if (this._loraResizeDetailAttempts >= MAX_DETAIL_ATTEMPTS) return;
        ++this._loraResizeDetailAttempts;
      }
      this._loraResizeRefreshing = taskId;
      try {
        const data = await this.loraResizeRequest('/tasks/' + encodeURIComponent(taskId) + '?include_analysis=false');
        if (this.currentRoute !== 'lora-resize' || this.loraResizeTask?.task_id !== taskId) return;
        this._loraResizeTaskNeedsSync = false;
        this.loraResizeApplyTask(data);
      } catch (error) {
        if (this.currentRoute !== 'lora-resize' || this.loraResizeTask?.task_id !== taskId) return;
        if (error.status === 404 || error.errorCode === 'loraResizeTaskNotFound') {
          this._loraResizeTaskNeedsSync = false;
          this.loraResizeTask = null;
          this.loraResizeLogs = [];
          this._loraResizeSetTrackedTaskId('');
          if (this._loraResizeTopic) {
            this.realtimeUnsubscribe(this._loraResizeTopic);
            this._loraResizeTopic = null;
          }
        } else if (recovering && this._loraResizeDetailAttempts >= MAX_DETAIL_ATTEMPTS) {
          this.toast(error.message, 'error');
        }
      } finally {
        if (this._loraResizeRefreshing === taskId) {
          this._loraResizeRefreshing = null;
          this.loraResizeSyncTimer();
        }
      }
    },

    _loraResizeNeedsFullSync(task) {
      if (!task?.task_id) return false;
      const terminal = ['done', 'failed', 'cancelled'].includes(task.status);
      if (!terminal) return false;
      return Boolean(task.realtime_truncated)
        || (task.status === 'done' && task.task_type === 'execute' && !task.result);
    },

    _loraResizeApplyRealtimeTask(data) {
      if (!data?.task_id || data.task_id !== this.loraResizeTask?.task_id) return;
      this._loraResizeTaskNeedsSync = false;
      this.loraResizeApplyTask(data);
      if (this._loraResizeNeedsFullSync(this.loraResizeTask)) void this.loraResizeRefreshTask();
    },

    handleRealtimeLoraResizeEvent(event) {
      if (this.currentRoute !== 'lora-resize' || event?.topic !== this._loraResizeTopic) return;
      if (['task.status', 'task.progress', 'task.result'].includes(event.type) && event.payload?.data?.task_id) {
        this._loraResizeApplyRealtimeTask(event.payload.data);
      }
    },

    applyRealtimeLoraResizeSnapshot(snapshot) {
      if (this.currentRoute !== 'lora-resize' || !this.loraResizeRunning) return;
      const taskId = this.loraResizeTask?.task_id;
      const tracked = snapshot?.tasks?.tracked?.find(t => t.task_id === taskId);
      if (tracked?.data?.task_id) {
        this._loraResizeApplyRealtimeTask(tracked.data);
      }
    },

    resetRealtimeLoraResizeState() {
      const wasRunning = this.loraResizeRunning;
      this._loraResizeRefreshing = null;
      this._loraResizeTaskNeedsSync = false;
      this._loraResizeDetailAttempts = 0;
      this._loraResizeStopTaskSync();
      if (wasRunning) {
        this.loraResizeTask = null;
        this.loraResizeLogs = [];
        this._loraResizeSetTrackedTaskId('');
      }
      return wasRunning;
    },

    loraResizePhaseLabel() {
      const t = this.loraResizeTask;
      if (!t) return this.loraResizeT('status_idle');
      if (t.status === 'running' || t.status === 'created') {
        return this.loraResizeT(t.task_type === 'analyze' ? 'status_analyzing' : 'status_executing');
      }
      return this.loraResizeT('status_' + (t.status || 'idle'));
    },

    loraResizeStatusClass() {
      const s = this.loraResizeTask?.status;
      if (s === 'done') return 'done';
      if (s === 'failed') return 'error';
      if (s === 'cancelled') return 'cancelled';
      if (s === 'running' || s === 'created') return 'running';
      return 'idle';
    },

    loraResizeWorkspaceLog() {
      const lines = this.loraResizeLogs || [];
      return {
        key: this.loraResizeTask?.task_id || '',
        title: this.loraResizeT('logs'),
        phase: this.loraResizePhaseLabel(),
        running: this.loraResizeRunning,
        open: this.loraResizeLogsOpen,
        lines,
        hasLogs: lines.length > 0,
        error: this.loraResizeTask?.status === 'failed' ? this._loraResizeTaskErrorText(this.loraResizeTask) : '',
        empty: this.loraResizeT('logsEmpty'),
        entries: () => window.workspaceLogEntries(lines, raw => {
          const str = String(raw ?? '');
          const match = str.match(/^\s*\[?(\d{2}:\d{2}:\d{2})\]?\s*(.*)$/);
          const message = match?.[2] ?? str;
          const level = /error|fail|exception|traceback/i.test(message) ? 'error'
            : /warn/i.test(message) ? 'warning' : /done|saved|complete/i.test(message) ? 'success' : '';
          return {time: match?.[1] || '', message, level};
        }),
      };
    },

    async loraResizeClearTask() {
      if (this.loraResizeRunning) return;
      try {
        await this.loraResizeRequest('/clear', {});
      } catch (_) {}
      this.loraResizeClearStaleTask();
    },
  };
})();
