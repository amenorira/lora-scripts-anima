/* 运行组件状态刷新与安装操作；由 environment-core.js 装配，共享该工作区的状态。 */
window.environmentComponentsMixin = {
  async _refreshComponentStatus(slot, silent) {
    const loader = this._componentStatusLoader(slot);
    try {
      loader.apply(await loader.load());
    } catch (error) { loader.fail(error); }
    if (this.currentRoute !== 'environment') return;
    if (silent) this.scheduleEnvironmentRender();
    else {
      this.renderEnvironment();
      if (slot === 'xf' || slot === 'triton') this.finishProgress();
    }
  },

  faRefresh(silent) { return this._refreshComponentStatus('fa', silent); },

  async faInstall() {
    if (this.faBusy) return;
    this.faBusy = true; this.faError = null; this.faInstallLog = ''; this.faInstallElapsed = 0;
    this.faProgress = { stage: 'resolving' };
    this._envForceOpen('fa'); this.renderEnvironment();
    try {
      const response = await fetch(window.animaUrl('/api/flash-attn/install'), { method: 'POST' });
      const result = await response.json();
      if (!response.ok || !result.success || !result.job_id) throw new Error(this.localizeApiError(result, 'environment.installFailed'));
      this.faInstallJobId = result.job_id;
      this._setEnvironmentRealtimeTask('fa', result.job_id);
    } catch (error) {
      this.faBusy = false; this.faError = error.message || String(error); this.renderEnvironment();
    }
  },

  // ── xformers Methods ────────────────────────────────
  xfRefresh(silent) { return this._refreshComponentStatus('xf', silent); },

  async xfInstall() {
    if (this.xfBusy || this.xfStatus?.can_install === false) return;
    this.xfBusy = true; this.xfError = null; this.xfInstallLog = ''; this.xfInstallElapsed = 0; this.xfProgress = { stage: 'probing' }; this._envForceOpen('xf'); this.startProgress(); this.renderEnvironment();
    try { const r = await fetch(window.animaUrl('/api/xformers/install'),{method:'POST'}); const result = await r.json();
      if (result.success && result.job_id) { this.xfInstallJobId = result.job_id; this._setEnvironmentRealtimeTask('xf', result.job_id); }
      else { this.xfBusy = false; this.xfError = this.localizeApiError(result, 'environment.installFailed'); this.finishProgress(); this.renderEnvironment(); }
    } catch (e) { this.xfBusy = false; this.xfError = String(e); this.finishProgress(); this.renderEnvironment(); }
  },

  // ── Triton Methods ──────────────────────────────────
  tritonRefresh(silent) { return this._refreshComponentStatus('triton', silent); },

  async tritonInstall() {
    if (this.tritonBusy || this.tritonStatus?.can_install === false) return;
    this.tritonBusy = true; this.tritonError = null; this.tritonInstallLog = ''; this.tritonInstallElapsed = 0; this.tritonProgress = { stage: 'probing' }; this._envForceOpen('triton'); this.startProgress(); this.renderEnvironment();
    try {
      const r = await fetch(window.animaUrl('/api/triton/install'), { method: 'POST' });
      const result = await r.json();
      if (result.success && result.job_id) { this.tritonInstallJobId = result.job_id; this._setEnvironmentRealtimeTask('triton', result.job_id); }
      else { this.tritonBusy = false; this.tritonError = this.localizeApiError(result, 'environment.installFailed'); this.toast(this.tritonError, 'error'); this.finishProgress(); this.renderEnvironment(); }
    } catch (e) { this.tritonBusy = false; this.tritonError = String(e); this.toast(this.tritonError, 'error'); this.finishProgress(); this.renderEnvironment(); }
  },

  mossAccelRefresh(silent) { return this._refreshComponentStatus('mossAccel', silent); },

  async mossAccelInstall() {
    if (this.mossAccelBusy || this.mossAccelStatus?.can_install === false) return;
    this.mossAccelBusy = true; this.mossAccelError = null;
    this.mossAccelInstallLog = ''; this.mossAccelInstallElapsed = 0;
    this._envForceOpen('mossAccel'); this.startProgress(); this.renderEnvironment();
    try {
      const response = await fetch(window.animaUrl('/api/moss-acceleration/install'), { method: 'POST' });
      const result = await response.json();
      if (!response.ok || !result.success || !result.job_id) throw new Error(this.localizeApiError(result, 'environment.installFailed'));
      this.mossAccelInstallJobId = result.job_id;
      this._setEnvironmentRealtimeTask('mossAccel', result.job_id);
    } catch (error) {
      this.mossAccelBusy = false; this.mossAccelError = error.message || String(error);
      this.finishProgress(); this.renderEnvironment();
    }
  },

  async mossAccelSetEnabled(enabled) {
    if (this._mossAccelToggling || this.mossAccelBusy) return;
    this._mossAccelToggling = true;
    this.mossAccelError = null;
    try {
      const response = await fetch(window.animaUrl('/api/moss-acceleration/enabled'), {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ enabled }),
      });
      const result = await response.json();
      if (!response.ok || !result.success) throw new Error(this.localizeApiError(result, 'environment.operationFailed'));
      // A read started while the write was pending can still contain the old setting.
      this.mossAccelStatusRequest = null;
      this.mossAccelStatus = result.data;
      this.mossAccelError = null;
    } catch (error) { this.mossAccelError = error.message || String(error); }
    finally { this._mossAccelToggling = false; }
    this.renderEnvironment();
  },
};
