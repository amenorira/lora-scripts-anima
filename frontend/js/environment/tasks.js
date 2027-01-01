/* 环境任务订阅与收尾；由 environment-core.js 装配，共享该工作区的状态。 */
(() => {
  const ENV_TASK_SLOTS = {
    'xformers-install': 'xf',
    'flash-attn-install': 'fa',
    'triton-install': 'triton',
    'moss-acceleration-install': 'mossAccel',
    'model-download': 'animaModel',
  };
  const ENV_SLOTS = Object.values(ENV_TASK_SLOTS);
  const slotIdKey = slot => (slot === 'animaModel' ? 'animaModelJobId' : slot + 'InstallJobId');
  const slotBusyKey = slot => (slot === 'animaModel' ? 'animaModelBusy' : slot + 'Busy');

  window.environmentTasksMixin = {
    // ── Realtime task bridge ─────────────────────────────
    _setEnvironmentRealtimeTask(slot, jobId) {
      window.syncRealtimeTopic(this, '_envRealtimeTopics', jobId ? 'task:' + jobId : null, slot);
    },

    _environmentSlotForTopic(topic) {
      if (!topic || !this._envRealtimeTopics) return null;
      return Object.keys(this._envRealtimeTopics).find(slot => this._envRealtimeTopics[slot] === topic) || null;
    },

    handleRealtimeEnvironmentEvent(event) {
      if (!event || (event.type !== 'task.status' && event.type !== 'task.progress')) return;
      const slot = this._environmentSlotForTopic(event.topic);
      if (!slot) return;
      const envelope = event.payload || {};
      this._applyEnvironmentRealtimeUpdate(slot, envelope.data || {}, envelope.status || '');
    },

    applyRealtimeEnvironmentSnapshot(snapshot, options) {
      const tracked = Array.isArray(snapshot?.tasks?.tracked) ? snapshot.tasks.tracked : null;
      if (!tracked) return;
      const seenIds = new Set();
      for (const task of tracked) {
        if (task?.task_id) seenIds.add(task.task_id);
        const slot = ENV_TASK_SLOTS[task.kind];
        if (!slot) continue;
        const idKey = slotIdKey(slot);
        if (this[idKey] && this[idKey] !== task.task_id) continue;
        if (['CREATED', 'RUNNING'].includes(task.status)) {
          this[idKey] = task.task_id;
          this[slotBusyKey(slot)] = true;
          this._setEnvironmentRealtimeTask(slot, task.task_id);
        } else if (!this[idKey]) continue;
        this._applyEnvironmentRealtimeUpdate(slot, task.data || {}, task.status || '');
      }
      const partialTopics = options?.topics?.length ? options.topics : null;
      for (const slot of ENV_SLOTS) {
        const idKey = slotIdKey(slot);
        const jobId = this[idKey];
        if (!jobId || seenIds.has(jobId) || (partialTopics && !partialTopics.includes('task:' + jobId))) continue;
        this[slotBusyKey(slot)] = false;
        this[idKey] = null;
        this._setEnvironmentRealtimeTask(slot, null);
        if (slot === 'animaModel') this.animaModelProgress = this.animaModelAggregate = null;
        this.finishProgress?.();
        const refresh = this[slot + 'Refresh'];
        if (typeof refresh === 'function') void Promise.resolve(refresh.call(this, true)).catch(() => {});
        else this.scheduleEnvironmentRender?.();
      }
    },

    resetRealtimeEnvironmentState() {
      const unknown = this.t('monitor.taskStateUnknown');
      let hadTasks = false;
      for (const slot of ENV_SLOTS) {
        const idKey = slotIdKey(slot);
        const busyKey = slotBusyKey(slot);
        const active = !!(this[busyKey] || this[idKey]);
        if (active) {
          hadTasks = true;
          this[slot + 'Error'] = unknown;
        }
        this[busyKey] = false;
        this[idKey] = null;
        this._setEnvironmentRealtimeTask(slot, null);
      }
      this.scheduleEnvironmentRender();
      return hadTasks;
    },

    _applyEnvironmentRealtimeUpdate(slot, data, normalizedStatus) {
      const terminal = ['FINISHED', 'FAILED', 'TERMINATED'].includes(normalizedStatus) || !!data.done;
      const failed = normalizedStatus === 'FAILED' || data.success === false || (data.returncode != null && data.returncode !== 0)
        || (data.progress && (data.progress.stage === 'error' || data.progress.phase === 'error'));
      if (slot === 'animaModel') {
        this.animaModelProgress = data.progress || this.animaModelProgress;
        this.animaModelLog = Array.isArray(data.log) ? data.log.join('\n') : (data.log || this.animaModelLog);
        this.animaModelAggregate = this._computeAnimaAggregate(this.animaModelProgress);
      } else {
        this[slot + 'InstallLog'] = data.lines || this[slot + 'InstallLog'];
        this[slot + 'InstallElapsed'] = data.elapsed || 0;
        if ((slot === 'fa' || slot === 'xf' || slot === 'triton') && data.progress) {
          this[slot + 'Progress'] = data.progress;
        }
      }
      if (!terminal) {
        this.scheduleEnvironmentRender();
        return;
      }
      this._finalizeEnvironmentRealtimeTask(slot, data, failed).catch(() => {});
    },

    // 任务收尾：先刷新状态（silent refresh 会清掉 error 字段），失败时再写回错误，
    // 保证失败原因常驻可见，不被紧随其后的 refresh 吞掉。
    async _finalizeEnvironmentRealtimeTask(slot, data, failed) {
      this[slotBusyKey(slot)] = false;
      this[slotIdKey(slot)] = null;
      this._setEnvironmentRealtimeTask(slot, null);
      const fallbackKey = slot === 'animaModel' ? 'environment.animaModel.failed' : 'environment.installFailed';
      const fallback = this.t(fallbackKey);
      const resolveError = (payload, raw) => {
        if (payload?.error_code && typeof this.localizeApiError === 'function') {
          const localized = this.localizeApiError(payload, fallbackKey);
          const details = typeof this.apiErrorDetails === 'function' ? this.apiErrorDetails(payload) : '';
          return details && details !== localized ? `${localized}\n${details}` : localized;
        }
        return raw || fallback;
      };
      let errMsg = null;
      if (slot === 'animaModel') {
        const prog = data.progress || {};
        const errSource = prog.error_code ? prog : data;
        const rawModel = prog.error || (Array.isArray(data.log) && data.log[data.log.length - 1]);
        errMsg = failed ? resolveError(errSource, rawModel) : null;
        if (failed) {
          const toastMsg = errSource?.error_code && typeof this.localizeApiError === 'function'
            ? this.localizeApiError(errSource, fallbackKey)
            : fallback;
          this.toast(toastMsg, 'error');
        }
      } else if (failed) {
        const prog = data.progress || {};
        const errSource = data.error_code ? data : (prog.error_code ? prog : data);
        const raw = data.error || prog.error_summary || (slot === 'triton'
          ? ((Array.isArray(data.lines) && data.lines[data.lines.length - 1]) || data.lines || this.tritonInstallLog)
          : data.lines);
        errMsg = resolveError(errSource, raw);
      }
      await Promise.resolve(this[slot + 'Refresh'](true)).catch(() => {});
      if (failed) this[slot + 'Error'] = errMsg;
      if (slot !== 'animaModel' && typeof this.loadSystemCapabilities === 'function') {
        await this.loadSystemCapabilities(true).catch(() => {});
        if (typeof this.updateReadonlyStates === 'function' && this.form) {
          this.updateReadonlyStates(true);
        }
      }
      if (slot === 'triton') await Promise.resolve(this.mossAccelRefresh?.(true)).catch(() => {});
      this.finishProgress();
      this.scheduleEnvironmentRender();
    },
  };
})();
