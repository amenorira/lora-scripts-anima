/* 模型文件下载与进度；由 environment-core.js 装配，共享该工作区的状态。 */
window.environmentModelsMixin = {
  // ── Anima 模型下载 Methods ──────────────────────────
  async animaModelRefresh(silent) {
    const request = this.animaModelRequest = Symbol('animaModel');
    this.animaModelError = null;
    // 手动刷新时清掉过期任务进度：旧 progress 残留（phase='done'+batch）会让
    // 手动删除的文件被误报为"失败"（bug 3）。silent（任务收尾）时保留，供失败行标红。
    if (!silent && !this.animaModelBusy) { this.animaModelProgress = null; this.animaModelAggregate = null; }
    try {
      const r = await fetch(window.animaUrl('/api/anima-model/status'));
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const data = await r.json();
      if (request !== this.animaModelRequest) return;
      this.animaModelStatus = data.files || null;
      this.animaModelDestDir = data.dest_dir || 'models/';
    } catch (e) {
      if (request !== this.animaModelRequest) return;
      this.animaModelError = String(e); this.animaModelStatus = null;
    }
    if (this.currentRoute !== 'environment') return;
    if (silent) this.scheduleEnvironmentRender(); else { this.renderEnvironment(); this.finishProgress(); }
  },

  async animaModelDownload(file, group) {
    if (this.animaModelBusy) return; // 防止重复点击
    // 界面只允许逐文件下载，拦截陈旧入口的空文件批量调用。
    if (!file) return;
    this.animaModelBusy = true; this.animaModelError = null;
    this.animaModelLog = '';
    this.animaModelProgress = { group: group || (this.animaModelStatus || []).find(f => f.filename === file)?.group, filename: file, batch: [file], phase: 'connecting', file_index: 0, file_total: 1 };
    this.animaModelAggregate = null;
    this.animaModelLogOpen = false;  // 新任务默认收起日志，用户可手动展开
    if (group === 'Krea 2') this._envForceOpen('krea2');
    else if (group === 'Anima') this._envForceOpen('animaModel');
    else if (group === 'Train Use') this._envForceOpen('trainUse');
    else if (group === 'MOSS-Image') this._envForceOpen('moss');
    else { this._envForceOpen('animaModel'); this._envForceOpen('krea2'); }
    this.startProgress(); this.renderEnvironment();
    try {
      const body = JSON.stringify({file: file || null, group: group || null});
      const r = await fetch(window.animaUrl('/api/anima-model/download'), {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body
      });
      const result = await r.json();
      if (result.success && result.job_id) {
        this.animaModelJobId = result.job_id;
        this._setEnvironmentRealtimeTask('animaModel', result.job_id);
      } else {
        this.animaModelBusy = false;
        const details = this.apiErrorDetails(result);
        this.animaModelError = this.localizeApiError(result, 'environment.animaModel.failed') + (details ? '\n' + details : '');
        this.finishProgress(); this.renderEnvironment();
      }
    } catch (e) {
      this.animaModelBusy = false;
      this.animaModelError = String(e);
      this.finishProgress(); this.renderEnvironment();
    }
  },

  _downloadPct(current, total, allowHundred = false) {
    if (!(total > 0) || !(current >= 0)) return 0;
    const raw = Math.max(0, Math.min(100, Math.floor(current * 100 / total)));
    return (!allowHundred || current < total) ? Math.min(99, raw) : raw;
  },

  // 由后端 progress dict 计算批量整体进度（已完成文件按 100% 计，未完成不提前进位到 100%）。
  _computeAnimaAggregate(p) {
    if (!p) return null;
    const fileTotal = p.file_total || p.batch?.length || 1;
    const fileIndex = p.file_index != null ? p.file_index : 0;
    const phase = p.phase || '';
    const fileFinished = phase === 'file_done' || phase === 'done';
    const curPct = fileFinished ? 100
      : phase === 'assembling' ? 99
      : phase === 'retrying' ? 0
      : this._downloadPct(p.downloaded, p.total, false);
    const allDone = phase === 'done' || (fileFinished && fileIndex + 1 >= fileTotal);
    return {
      pct: Math.max(0, Math.min(allDone ? 100 : 99, Math.floor((fileIndex * 100 + curPct) / fileTotal))),
      fileIndex: fileIndex + 1,
      fileTotal,
      label: p.filename || '',
      phase,
    };
  },
};
