/* ================================================================
   monitor-core.js — Shared state, task lifecycle and realtime dispatch
   Mixin merged into animaApp Alpine component
   Previews, outputs, history and metrics compose into the same state owner.
   ================================================================ */

window.monitorCoreMixin = {
  // ── State ──────────────────────────────────────────────
  monitorData: null, monitorDetailError: false,
  previewsVersion: 0, trainParamsVersion: 0,
  runDetailLoading: false, runDetailError: '',
  gpuInfo: null, sysInfo: null, _hardwareSampledAt: 0, _hardwareReceived: false, _hardwareBarDirty: false, lossSeries: [], lossDataVersion: 0, trainParams: [],
  previews: [], previewStep: 0, previewsLoading: false, historyItems: [], runningTask: null,
  // Refresh ownership and cacheable snapshot freshness advance independently.
  _previewRequestSeq: 0, _previewSnapshotSeq: 0, _previewRefreshPending: false,
  weakNetworkMode: true,
  _previewMediaQueue: [], _previewMediaAbort: null, _previewMediaLoading: false, _previewMediaPaused: false, _previewMediaObjectUrls: [], _previewMediaGeneration: 0,
  configSnapshotOpen: false, configSnapshotLoading: false, configSnapshotError: '', configSnapshotRunDir: '',
  _currentSnapshot: null, _snapshotRequestSeq: 0, _snapshotAbort: null, _reuseRequestSeq: 0, _reuseAbort: null,
  historyReuseBusy: '', _historyReuseApplying: false,
  historyReuseSource: '', historyReuseWarning: '', historyResumeMeta: null, _historyReuseUndo: null,
  _historyCardPointer: null,
  logAutoScroll: true, monitorTab: 'overview',
  monitorChartMode: 'window',
  monitorChartShowLr: false,
  monitorParamQuery: '',
  monitorParamsExpanded: false,
  _monitorParamContext: null, _monitorParamCache: null,
  outputFiles: [], outputFilesVersion: 0, outputFilesLoading: false, outputFilesSelected: {}, _outputFilesLoaded: false,
  outputFilesError: '', _outputFilesRunDir: '', _outputFilesRequestSeq: 0,
  _outputFilesKnownCount: 0, _outputCountVersion: 0,
  outputSearch: '', outputFilter: 'all',
  outputCollapsedGroups: { samples: true },
  outputModelSortKey: 'step', outputModelSortDir: 'desc',
  outputStateSortKey: 'step', outputStateSortDir: 'desc',
  outputSampleSortKey: 'time', outputSampleSortDir: 'desc',
  outputOtherSortKey: 'time', outputOtherSortDir: 'desc',
  _renderRAF: null,  // requestAnimationFrame 节流标记

  // ── 日志增量渲染状态 ──
  _logAtBottom: true,          // 用户当前是否在底部（决定追加后是否滚底）

  // ── 完整日志模式（后端分页 / 筛选 / 折叠 / 方案 B 跟随）状态 ──
  logFullLines: [],            // 当前窗口行
  logLineNumbers: null,        // 稀疏视图（筛选/仅匹配）时的 1-based 原始行号数组
  logFullOffset: 0,            // 当前窗口起始偏移
  logFullMatches: [],          // 全文件搜索匹配行号（0-based）
  logFullMatchesTruncated: false,
  logFullQuery: '',            // 当前搜索词
  _logFullResultQuery: '',     // 已返回的匹配所属的搜索词
  _logFullResultLevel: 'all',  // 已返回的匹配所属的级别筛选
  logFullMatchIdx: -1,         // 当前定位的匹配在 logFullMatches 中的下标
  logFullLoading: false,
  logTotal: 0,                 // 当前日志源的规范化总行数
  logFilteredTotal: 0,         // 当前筛选/仅匹配下的总行数
  logLevel: 'all',             // 'all' | 'warn' | 'error'
  logOnlyMatches: false,       // 搜索时仅显示匹配行
  logFoldProgress: true,       // 自动折叠连续 steps: 与 Sampling: 进度行
  logWordWrap: true,           // 长行自动换行（默认开启并记忆）
  _logPrefsLoaded: false,
  logWarnCount: 0,             // 全文件警告事件数
  logWarnLines: 0,             // 全文件警告实际行数
  logErrorCount: 0,            // 全文件错误事件数
  logErrorLines: 0,            // 全文件错误实际行数
  logErrorLine: null,          // 主错误所在 1-based 行号
  logErrorHeadline: '',        // 主错误摘要
  logFileSize: 0,              // 日志文件字节大小
  logFileName: '',             // 日志文件名
  logUnreadCount: 0,           // 暂停跟随期间新增的行数
  _logPausedAtTotal: 0,        // 暂停跟随时的总行数基线
  logAtTop: true,              // 滚动条是否在当前窗口顶端
  logAtBottom: true,           // 滚动条是否在当前窗口底端
  logEdgeLoadingDir: '',       // '' | 'up' | 'down'（慢请求边缘轻提示）
  logGotoOpen: false,          // 跳转到行弹窗开关
  logGotoValue: '',            // 跳转到行输入值
  logPinnedLine: null,         // 点击行号标记的 1-based 书签行号
  _logJumpFlashLine: null,     // 跳转后 2s 瞬时柔光高亮的 1-based 行号
  _logJumpFlashTimer: null,
  _logScrollToBottomOnce: false,
  _logRestoreScroll: null,
  _logSavedScroll: null,
  _logManualPause: false,
  _logSlideDeferred: false,
  _logEdgeLoading: false,
  _logEdgeHintTimer: null,
  _logPendingScrollAnchor: null,
  _logProgrammaticScroll: false,
  _logSearchTimer: null,
  _logExpandedBursts: null,
  _logExpandedRepeats: null,
  _logResizeObserver: null,
  _logKeyHandler: null,
  _liveLogEnd: 0,              // 实时日志尾部行号，HTTP 翻页不更新。
  _logFullLoaded: false,       // full 模式末页是否已加载（首屏/重连自动拉取用）
  _logFullNeedsResync: false,  // 实时重连后需全量 resync（防丢事件）
  _logFullSlide: false,        // full 模式实时增量 slide 待执行
  _logSliceRequestSeq: 0,      // 日志分页请求序号；切换实时/历史源时丢弃过期响应
  _logFullSourceKey: '',       // 当前完整日志缓冲所属的 task/run，切页时用于安全复用

  // ── 历史页筛选状态 ──
  historySearch: '', historyFilter: 'all', historyPage: 1, historyPageSize: 30, historyFilteredCount: 0,
  historyLoading: false, historyRefreshing: false, historyRefreshFeedback: false,
  historyError: '', historyDeleting: '', _historyLoaded: false, _historyRefreshFeedbackTimer: null,
  _historyRequestSeq: 0, _historyTimer: null, _historyClockTimer: null, _runningCardSig: '', _historyTaskSignature: null, _historyProgressPending: false,

  // ── 节流渲染：每帧最多渲染一次 Dashboard ──
  scheduleRender() {
    if (this._renderRAF) return; // 已有待处理的渲染
    this._renderRAF = requestAnimationFrame(() => {
      this._renderRAF = null;
      if (this.currentRoute === 'monitor-dashboard') {
        this.renderDashboard();
      }
    });
  },
  setMonitorTab(tab, focusTab) {
    const tabs = ['overview', 'logs', 'samples', 'outputs', 'dataset'];
    if (!tabs.includes(tab)) return;
    this.monitorTab = tab;
    if (this.selectedRunDir && window.location?.hash) {
      const hash = '#monitor-dashboard?run=' + encodeURIComponent(this.selectedRunDir) + '&tab=' + tab;
      window.history.replaceState(window.history.state, '', hash);
    }
    this.renderDashboard();
    if (focusTab) {
      requestAnimationFrame(() => {
        const tabEl = document.getElementById('monitor-tab-' + tab);
        if (tabEl) tabEl.focus();
      });
    }
  },
  moveMonitorTab(delta) {
    const tabs = ['overview', 'logs', 'samples', 'outputs', 'dataset'];
    const current = Math.max(0, tabs.indexOf(this.monitorTab));
    const next = (current + delta + tabs.length) % tabs.length;
    this.setMonitorTab(tabs[next], true);
  },
  _prevState: null,

  // ── Realtime subscription state ────────────────────────
  _monitorRealtimeTopic: null,
  _monitorRealtimeDetailGeneration: 0,
  _monitorRealtimeDetailRequest: null,
  monitorPerfSamples: null,
  _monitorPerfVersion: 0,
  _monitorProgressVersion: 0,
  _monitorClockTimer: null,
  _monitorClockSample: null,

  get monitorLossSeries() {
    return this.selectedRunDir ? (this.runDetailData?.tensorboard_loss || []) : this.lossSeries;
  },

  // ── History run detail ─────────────────────────────────
  selectedRunDir: null,   // 当前查看的历史训练 run_dir（null = 查看实时）
  runDetailData: null,    // 历史训练详情缓存
  _runDetailRequestSeq: 0,

  // ── 当前输出文件列表对应的 run 目录（live 用 monitorData.run_dir / output_dir，历史用 selectedRunDir）──
  get currentOutputRunDir() {
    if (this.selectedRunDir) return this.selectedRunDir;
    const raw = this.monitorData && (this.monitorData.run_dir || this.monitorData.output_dir);
    if (!raw) return '';
    // 规范化为正斜杠路径，兼容相对路径 output/<run> 及外部绝对路径（如 Google Drive / RunPod）
    let od = String(raw).trim().replace(/\\/g, '/').replace(/^\.\//, '');
    if (od.length > 1) od = od.replace(/\/+$/, '');
    if (!od || od === '.' || od === '/' || od === 'output' || od === './output' || /^[A-Za-z]:\/?$/.test(od)) {
      return '';
    }
    return od;
  },

  currentArtifactData() {
    return this.selectedRunDir ? (this.runDetailData || {}) : (this.monitorData || {});
  },

  _setMonitorRealtimeTask(taskId) {
    const next = taskId ? 'task:' + taskId : null;
    if (next && this.currentRoute === 'monitor-dashboard' && !this.selectedRunDir) this.realtimeSubscribe('artifacts');
    else this.realtimeUnsubscribe('artifacts');
    window.syncRealtimeTopic(this, '_monitorRealtimeTopic', next);
  },

  // ── 训练状态所有权 ─────────────────────────────────────
  // 训练生命周期状态（在训/终态/空闲）只有一个事实来源：对
  // /api/realtime/state 的串行轮询；统一由 _applyTaskView 应用状态。
  // WebSocket 只负责流式数据（日志/loss/硬件/进度），不做状态拼装，
  // 迟到事件与过期响应仍需通过任务边界和请求版本检查后再应用。
  liveTaskId: null,
  liveTaskBoundaryAt: 0,      // 最近一次所有权变更（claim/release）的本地时刻
  _statePollTimer: null,
  _statePollInFlight: false,
  _statePollDiscard: false,

  claimLiveTask(taskId) {
    const id = String(taskId || '').trim();
    if (!id) return;
    if (id !== this.liveTaskId) {
      // 历史浏览也会切换任务所有权；仅清理实时采样，不触碰正在查看的历史内容。
      this.monitorPerfSamples = [];
      this._monitorPerfVersion++;
      this.lossSeries = [];
      this.lossDataVersion++;
      this.monitorData = { active_task: { id }, detail: false, run_dir: '', output_dir: '' };
    }
    this.liveTaskId = id;
    this.taskId = id;
    this.activeTaskId = id;
    this.liveTaskBoundaryAt = Date.now();
    this.clearRecentTrainingCompletion?.();
    this._setMonitorRealtimeTask(id);
  },

  releaseLiveTask() {
    this.liveTaskId = null;
    this.taskId = null;
    this.activeTaskId = null;
    this.liveTaskBoundaryAt = Date.now();
  },

  // 训练状态的唯一写入方：侧栏（training mixin 字段）与仪表盘（monitorData）
  // 永远一起更新，不会出现两处各写各的导致的不同步。
  _applyTaskView(status, label) {
    const code = String(status || 'IDLE').toUpperCase();
    const active = code === 'CREATED' || code === 'RUNNING';
    if (active) this.clearRecentTrainingCompletion?.();
    this.trainingActive = active;
    this.trainingBlocked = active;
    this.isTraining = active;
    this.isIdle = !active;
    const keys = {
      CREATED: 'monitor.created', RUNNING: 'monitor.training',
      FINISHED: 'monitor.finished', TERMINATED: 'monitor.terminated', STOPPED: 'control.stopped',
      FAILED: 'monitor.error', UNKNOWN: 'monitor.taskStateUnknown', IDLE: 'monitor.idle',
    };
    this.statusText = label || (keys[code] ? this.t(keys[code]) : code);
    if (!this.monitorData || typeof this.monitorData !== 'object') this.monitorData = {};
    const changed = this.monitorData.state !== code || this.monitorData.state_label !== this.statusText;
    this.monitorData.state = code;
    this.monitorData.state_label = this.statusText;
    this._prevState = code;
    if (changed && !this.selectedRunDir && this.currentRoute === 'monitor-dashboard') this.scheduleRender();
  },

  _scheduleTrainingStatePoll(delay) {
    clearTimeout(this._statePollTimer);
    this._statePollTimer = setTimeout(async () => {
      this._statePollTimer = null;
      try { await this._pollTrainingState(); }
      finally {
        const delay = document.hidden ? 10000 : this.liveTaskId || this.regularizationActive ? 1500 : 5000;
        this._scheduleTrainingStatePoll(delay);
      }
    }, delay);
  },

  _wakeTrainingStatePoll() {
    if (!this._statePollInFlight) this._scheduleTrainingStatePoll(0);
  },

  async _pollTrainingState() {
    if (this._statePollInFlight) return;
    this._statePollInFlight = true;
    this._statePollDiscard = false;
    const requestedAt = Date.now(), requestedInstanceId = this.realtimeInstanceId;
    let timeout, snapshot;
    try {
      const controller = new AbortController();
      timeout = setTimeout(() => controller.abort(), 12000);
      const rawUrl = '/api/realtime/state?hardware=' + !this.realtimeReady + (this.liveTaskId ? '&task_id=' + encodeURIComponent(this.liveTaskId) : '');
      const url = window.animaUrl(rawUrl);
      const response = await fetch(url, { cache: 'no-store', signal: controller.signal });
      if (response.status === 401) {
        this._handleRealtimeAuthRequired?.();
        return;
      }
      if (!response.ok) throw new Error('state request failed');
      const body = await response.json();
      if (body.status !== 'success' || !body.data) throw new Error('invalid state response');
      snapshot = body.data;
    } catch (_) { return; }
    finally {
      clearTimeout(timeout);
      this._statePollInFlight = false;
    }
    this._recordRealtimeHttpResult(true);
    const nextId = snapshot.server_instance_id;
    if (this.realtimeInstanceId !== requestedInstanceId && nextId !== this.realtimeInstanceId) return;
    const restarted = !!nextId && !!this.realtimeInstanceId && nextId !== this.realtimeInstanceId;
    const identified = !!nextId && !this.realtimeInstanceId;
    if (restarted || identified) {
      this.realtimeInstanceId = nextId;
      this._saveRealtimeInstanceId();
      if (restarted) this._handleRealtimeServerRestart();
    }
    if (snapshot && snapshot.server) this._applyRealtimeServerMeta?.(snapshot.server);
    // WS 掉线时资源圆环仍有数据（状态轮询顺带带回硬件采样）。
    if (!this.realtimeReady && snapshot.hardware) this.handleRealtimeHardware(snapshot.hardware);
    this.applyRegularizationActivity(snapshot, requestedAt);
    if (!this._statePollDiscard) this._applyManagedTrainingState(snapshot, requestedAt);
    if (restarted || (identified && (this.liveTaskId || !this.currentOutputRunDir))) void this.refreshMonitorRealtimeDetail();
  },

  _applyManagedTrainingState(snapshot, requestedAt) {
    // 任务归属在请求发出后发生变化时，跳过这份旧任务列表。
    if (requestedAt != null && requestedAt < (this.liveTaskBoundaryAt || 0)) return;
    const managed = snapshot && snapshot.tasks && snapshot.tasks.managed || [];
    const historySignature = managed.filter(Boolean).map(task => task.id + ':' + task.status).join('|');
    if (this.currentRoute === 'history' && this._historyTaskSignature !== null && this._historyTaskSignature !== historySignature) {
      void this.loadHistory(true);
    }
    this._historyTaskSignature = historySignature;
    const active = managed.find(task => task && task.id
      && (task.status === 'CREATED' || task.status === 'RUNNING')) || null;
    const activeId = active ? active.id : '';
    const prevId = this.liveTaskId;

    if (activeId && activeId !== prevId) {
      // History owns the visible buffers, but must not freeze global training state.
      if (this.selectedRunDir) {
        this.claimLiveTask(activeId);
        this._applyTaskView(active.status);
        this.applyTrainingControl?.(activeId, active.control || null);
        this.realtimeTaskStateUnknown = false;
        return;
      }
      // 任务边界（新启动/页面刷新恢复/他处启动）：清理上一轮残留并切换订阅。
      this.beginLiveMonitorTask(activeId, active.status);
      this.applyTrainingControl?.(activeId, active.control || null);
      return;
    }
    if (!activeId && prevId) {
      // 拥有的任务已到终态。注册表只驱逐终态任务，所以"列表里没有"或
      // "已是终态"都可作为结算依据（终态事件丢失时由这里兜底）。
      const finished = managed.find(task => task && task.id === prevId) || null;
      if (finished?.control) this.applyTrainingControl?.(prevId, finished.control);
      this.controlDialog = '';
      this.controlState = null;
      const status = finished ? finished.status : 'IDLE';
      const prevStatus = this._prevState;
      this.releaseLiveTask();
      this._setMonitorRealtimeTask(null);
      this._applyTaskView(status);
      if (finished) {
        if (finished.status === 'FINISHED') this.recordRecentTrainingCompletion?.();
        else this.clearRecentTrainingCompletion?.();
        this.handleTaskCompletion(prevStatus, finished.status);
      }
      if (!this.selectedRunDir && this.currentRoute === 'monitor-dashboard') void this.refreshMonitorRealtimeDetail();
      return;
    }
    if (active) {
      // 同一任务：同步状态（如 CREATED → RUNNING），进度字段由 WS 流维护。
      this._applyTaskView(active.status);
      if (active.control) this.applyTrainingControl?.(activeId, active.control);
      this._setMonitorRealtimeTask(active.id);
      this.realtimeTaskStateUnknown = false;
      return;
    }
    if (!this.realtimeTaskStateUnknown && !this.trainingStarting
      && (this.isTraining || this.trainingActive)) {
      // 没有任务却仍处于"训练中"视图：启动实际失败等场景，回到空闲。
      // 启动请求在途（trainingStarting）时不矫正，避免闪烁。
      this._applyTaskView('IDLE');
    }
  },

  handleRealtimeMonitorEvent(event) {
    if (!event) return;
    if (event.type === 'hardware.sample') {
      this.handleRealtimeHardware(event.payload);
      return;
    }
    if (event.topic === 'artifacts') {
      if (event.type === 'task.artifacts' && event.payload?.task_id === this.liveTaskId) {
        this.handleRealtimeTaskArtifacts(event.payload);
      }
      return;
    }
    if (!this._monitorRealtimeTopic || event.topic !== this._monitorRealtimeTopic) return;
    const payload = event.payload || {};
    // task.status / task.result 不在这里消费：生命周期状态由轮询统一结算，
    // 这里只处理流式增量（进度/日志/指标/产物）。
    if (event.type === 'task.progress') this.handleRealtimeTaskProgress(payload);
    else if (event.type === 'task.log') this.handleRealtimeTaskLog(payload);
    else if (event.type === 'task.metrics') this.handleRealtimeTaskMetrics(payload);
  },

  handleRealtimeResyncRequired(topics) {
    if (this.selectedRunDir) return;
    const currentTopic = this._monitorRealtimeTopic;
    if (!Array.isArray(topics) || topics.length === 0 || (currentTopic && topics.includes(currentTopic))) {
      this._logFullNeedsResync = true;
    }
  },

  applyRealtimeMonitorSnapshot(snapshot, versions = null) {
    const hardware = snapshot && snapshot.hardware;
    if (hardware) this.handleRealtimeHardware(hardware);
    if (this.selectedRunDir) return;

    const monitor = snapshot && snapshot.monitor;
    if (!monitor) return;
    const managed = snapshot && snapshot.tasks && snapshot.tasks.managed || [];
    const active = managed.find(task => task && ['CREATED', 'RUNNING'].includes(task.status));
    const taskWasLostOnRestart = this.realtimeTaskStateUnknown && !active;
    const next = Object.assign({}, monitor);
    const hasMonitorDetail = next.detail === true || taskWasLostOnRestart;
    // Compact transport snapshots contain placeholder zeros, not progress.
    if (!hasMonitorDetail) return;
    const snapshotTaskId = next.active_task && next.active_task.id || active && active.id || '';
    // Transport idle does not erase the run the user is still inspecting.
    if (!snapshotTaskId && this.currentOutputRunDir && ['FINISHED', 'FAILED', 'TERMINATED', 'STOPPED'].includes(this.monitorData && this.monitorData.state)) return;
    if (this.liveTaskId && snapshotTaskId !== this.liveTaskId) return;
    const nextLogSourceKey = snapshotTaskId ? 'task:' + snapshotTaskId : '';
    const isSparseLog = this.logLevel !== 'all' || this.logOnlyMatches;
    const reusingFullLog = !!(
      nextLogSourceKey
      && this._logFullSourceKey === nextLogSourceKey
      && this._logFullLoaded
      && (this.logFullLines.length || isSparseLog)
    );

    if (nextLogSourceKey && this._logFullSourceKey && this._logFullSourceKey !== nextLogSourceKey) {
      this._resetLogPage();
      this._logSliceRequestSeq++;
      this.logFullLoading = false;
    }
    if (nextLogSourceKey) this._logFullSourceKey = nextLogSourceKey;

    if (taskWasLostOnRestart) {
      // A fresh backend has no in-memory ownership of the old process. Do not
      // turn its absence into an idle/completed claim from disk state.
      next.state = 'UNKNOWN';
      next.state_label = this.t('monitor.taskStateUnknown');
      next.active_task = null;
      next.tensorboard_loss = [];
      next.log_lines = [];
      next.previews = [];
      next.train_params = [];
      next.sampling = null;
      next.activity = null;
      next.non_fatal_warning = null;
    }

    // HTTP detail must not overwrite lifecycle state owned by the task poll.
    if (this.monitorData && this.monitorData.state) {
      next.state = this.monitorData.state;
      next.state_label = this.monitorData.state_label;
    }
    const current = this.monitorData || {};
    const sameTask = !taskWasLostOnRestart && !!snapshotTaskId
      && snapshotTaskId === (current.active_task?.id || this.liveTaskId);
    const liveStep = Number(current.step) || 0, snapshotStep = Number(next.step) || 0;
    const progressChanged = versions?.progress != null && versions.progress !== this._monitorProgressVersion;
    if (sameTask && (liveStep > snapshotStep || (progressChanged && liveStep === snapshotStep))) {
      for (const key of ['step', 'total_steps', 'percent', 'loss', 'lr', 'epoch', 'steps_per_epoch', 'eta', 'elapsed']) {
        if (current[key] != null && current[key] !== '') next[key] = current[key];
      }
      if (Object.prototype.hasOwnProperty.call(current, 'sampling')) {
        next.sampling = current.sampling ?? null;
      }
      if (Object.prototype.hasOwnProperty.call(current, 'activity')) {
        next.activity = current.activity ?? null;
      }
      if (Object.prototype.hasOwnProperty.call(current, 'non_fatal_warning')) {
        next.non_fatal_warning = current.non_fatal_warning ?? null;
      }
    }
    if (sameTask && current.has_error) {
      next.has_error = true;
      next.error_msg = current.error_msg || next.error_msg;
    }
    this.monitorData = next;
    this._observeMonitorClock(next);
    const tail = next.log_lines || [];
    const offset = Math.max(0, (next.log_total || 0) - tail.length);
    this._ingestMonitorPerfSamples(this._parseMonitorPerfLogs(tail, offset));
    if (next.gpu) this.gpuInfo = next.gpu;
    if (next.system) this.sysInfo = next.system;
    if (hasMonitorDetail) {
      const incoming = Array.isArray(next.tensorboard_loss) ? next.tensorboard_loss : [];
      this.lossSeries = sameTask ? this._mergeMonitorMetricSnapshot(incoming, versions?.pendingLoss) : incoming;
      next.tensorboard_loss = this.lossSeries;
      this.lossDataVersion++;
      const nextParams = Array.isArray(next.train_params) ? next.train_params : [];
      const prevParams = Array.isArray(this.trainParams) ? this.trainParams : [];
      if (nextParams.length !== prevParams.length || JSON.stringify(nextParams) !== JSON.stringify(prevParams)) {
        this.trainParams = nextParams;
        this.trainParamsVersion++;
      }
      if (!versions || versions.logs === (this._logObservationVersion || 0)) {
        this._applyMonitorLogSnapshot(next.log_lines, next.log_total, reusingFullLog, next);
      }
      if (!this._applyPreviewSnapshot(next.previews, versions?.previews ?? this._previewSnapshotSeq)) {
        next.previews = this.previews;
      }
    }
    const liveOutputRunDir = this.currentOutputRunDir;
    if (!versions || versions.outputs === (this._outputCountVersion || 0)) this._applyOutputCount(liveOutputRunDir, next.output_count);

    // 生命周期状态（state/statusText/isTraining…）由轮询写入方负责，
    // 这里只回填快照携带的详情内容（曲线/日志/样本/参数/目录）。
    if (this.currentRoute === 'monitor-dashboard') {
      this.renderDashboard();
      this.finishProgress();
    }
  },

  resetRealtimeMonitorState() {
    this._invalidatePreviewRequest();
    this.closePreviewLightbox();
    const wasRunning = !!(
      (this.monitorData && this.monitorData.state === 'RUNNING')
      || this._monitorRealtimeTopic
      || this.isTraining
      || this.runningTask
    );
    this._setMonitorRealtimeTask(null);
    this._prevState = null;
    this.releaseLiveTask();
    this.monitorData = { state: 'UNKNOWN', state_label: this.t('monitor.taskStateUnknown') };
    this._monitorClockSample = null;
    this.gpuInfo = null;
    this.sysInfo = null;
    this._hardwareSampledAt = 0;
    this._hardwareReceived = false;
    this.runningTask = null;
    this.taskId = null;
    this.monitorPerfSamples = [];
    this._monitorPerfVersion++;
    this.lossSeries = [];
    this.lossDataVersion++;
    if (this.selectedRunDir) {
      // Historical data is disk-backed and must remain readable across a
      // backend restart. Only the hidden live state above belongs to the old
      // in-memory server instance.
      if (this.currentRoute === 'monitor-dashboard') this.scheduleRender();
      return wasRunning;
    }
    this._resetLogPage();
    this._logFullSourceKey = '';
    this.trainParams = [];
    this.trainParamsVersion++;
    this.previews = [];
    this.resetSampleBrowser?.();
    this.previewsVersion++;
    this.previewStep = 0;
    this._resetOutputFilesForRun('');
    this._resetDatasetDiagForRun?.('');
    this._cancelPreviewMediaQueue();
    this._releasePreviewMediaObjectUrls();
    this._logFullNeedsResync = true;
    if (this.currentRoute === 'monitor-dashboard') this.scheduleRender();
    return wasRunning;
  },

  beginLiveMonitorTask(taskId, status) {
    /** Establish a new live-task boundary before any progress event arrives. */
    const id = String(taskId || '').trim();
    if (!id) return;
    const code = String(status || 'CREATED').toUpperCase();
    this._runDetailRequestSeq++;
    this.selectedRunDir = null;
    this.runDetailData = null;
    this.resetRealtimeMonitorState();
    this.claimLiveTask(id);
    this.realtimeTaskStateUnknown = false;
    this._applyTaskView(code);
    this.monitorData.active_task.status = code;
    this._logFullSourceKey = 'task:' + id;
    if (this.currentRoute === 'monitor-dashboard') {
      this.renderDashboard();
      if (!this.selectedRunDir) void this.refreshMonitorRealtimeDetail();
    }
  },

  handleTaskCompletion(prevState, newState) {
    const outcomes = {FINISHED: 'monitor.trainCompleted', FAILED: 'monitor.trainFailed', TERMINATED: 'monitor.trainTerminated', STOPPED: 'control.stopped'};
    if (!this.selectedRunDir) {
      this._datasetDiagNeedsRefresh = true;
      this._stopDatasetDiagPolling?.();
      if (this.currentRoute === 'monitor-dashboard' && this.monitorTab === 'dataset') {
        void this.loadDatasetDiagnostics?.({ silent: true, force: true });
      }
      this._onLogTaskCompleted?.(newState);
    }
    if (!['RUNNING', 'CREATED'].includes(prevState) || !outcomes[newState]) return;
    const msg = this.t(outcomes[newState]);
    this.toast(msg, newState === 'FAILED' ? 'error' : 'info');
    if (this.desktopNotifications && 'Notification' in window && Notification.permission === 'granted') {
      new Notification('lora-scripts-anima', { body: msg });
    }
    if (this._titleFlashTimer) { clearInterval(this._titleFlashTimer); this._titleFlashTimer = null; }
    const origTitle = this._titleFlashOrig || document.title;
    this._titleFlashOrig = origTitle;
    let flashCount = 0;
    this._titleFlashTimer = setInterval(() => {
      document.title = flashCount % 2 === 0 ? msg : origTitle;
      flashCount++;
      if (flashCount >= 6) {
        clearInterval(this._titleFlashTimer);
        this._titleFlashTimer = null;
        this._titleFlashOrig = '';
        document.title = origTitle;
      }
    }, 800);
  },

  _clearTitleFlash() {
    if (this._titleFlashTimer) {
      clearInterval(this._titleFlashTimer);
      this._titleFlashTimer = null;
      if (this._titleFlashOrig) document.title = this._titleFlashOrig;
    }
    this._titleFlashOrig = '';
  },

  _sameSamplingProgress(a, b) {
    if (a === b) return true;
    if (!a || !b) return false;
    return a.phase === b.phase
      && a.image_index === b.image_index
      && a.image_total === b.image_total
      && a.step === b.step
      && a.total_steps === b.total_steps;
  },

  _sameActivityProgress(a, b) {
    if (a === b) return true;
    if (!a || !b) return false;
    return a.phase === b.phase
      && a.current === b.current
      && a.total === b.total
      && a.percent === b.percent
      && a.unit === b.unit;
  },

  _sameWarningState(a, b) {
    if (a === b) return true;
    if (!a || !b) return false;
    return a.kind === b.kind && a.detail === b.detail && a.line === b.line;
  },

  handleRealtimeTaskProgress(data) {
    if (!data || !data.data) return;
    const progress = data.data;
    if (progress.step != null && this.monitorData?.step > progress.step) return;

    // 只合并事件中实际存在的有效字段，避免增量日志用 null 清空旧状态。
    if (this.monitorData) {
      let changed = false;
      const fields = ['step', 'total_steps', 'percent', 'loss', 'lr', 'epoch', 'steps_per_epoch', 'eta', 'elapsed', 'has_error', 'error_msg'];
      fields.forEach(key => {
        if (Object.prototype.hasOwnProperty.call(progress, key) && progress[key] != null && progress[key] !== '') {
          if (this.monitorData[key] !== progress[key]) changed = true;
          this.monitorData[key] = progress[key];
        }
      });
      if (Object.prototype.hasOwnProperty.call(progress, 'sampling')) {
        const nextSampling = progress.sampling && typeof progress.sampling === 'object' ? progress.sampling : null;
        if (!this._sameSamplingProgress(this.monitorData.sampling || null, nextSampling)) {
          this.monitorData.sampling = nextSampling;
          changed = true;
        }
      }
      if (Object.prototype.hasOwnProperty.call(progress, 'activity')) {
        const nextActivity = progress.activity && typeof progress.activity === 'object' ? progress.activity : null;
        if (!this._sameActivityProgress(this.monitorData.activity || null, nextActivity)) {
          this.monitorData.activity = nextActivity;
          changed = true;
        }
      }
      if (Object.prototype.hasOwnProperty.call(progress, 'non_fatal_warning')) {
        const nextWarn = progress.non_fatal_warning && typeof progress.non_fatal_warning === 'object' ? progress.non_fatal_warning : null;
        if (!this._sameWarningState(this.monitorData.non_fatal_warning || null, nextWarn)) {
          this.monitorData.non_fatal_warning = nextWarn;
          changed = true;
        }
      }
      if (changed) this._monitorProgressVersion++;
      this._observeMonitorClock(this.monitorData);
    }
    if (!this.selectedRunDir && this.currentRoute === 'monitor-dashboard') this.scheduleRender();
    else if (this.currentRoute === 'history') this._patchRunningHistoryCard?.();
  },

  handleRealtimeTaskLog(data) {
    if (!data || !data.data) return;
    const logData = data.data;
    if (!Number.isInteger(logData.log_total) || logData.log_total < 0 || !Number.isInteger(logData.offset) || logData.offset < 0) return;
    this._ingestMonitorPerfSamples(this._parseMonitorPerfLogs(logData.lines, logData.offset), logData.reset);
    if (this.selectedRunDir) return;
    this._logObservationVersion = (this._logObservationVersion || 0) + 1;
    const eventSourceKey = this._monitorRealtimeTopic || '';

    if (eventSourceKey && this._logFullSourceKey && this._logFullSourceKey !== eventSourceKey) {
      this._resetLogPage();
      this._logSliceRequestSeq++;
      this.logFullLoading = false;
      this._logFullNeedsResync = true;
    }
    if (eventSourceKey) this._logFullSourceKey = eventSourceKey;

    // 详情快照可能已经包含队列中的旧推送；总数不能被这类重放倒退。
    if (!logData.reset && logData.log_total < this.logTotal) return;
    const prevTotal = this.logTotal || 0;
    const prevWarnCount = this.logWarnCount || 0;
    const prevWarnLines = this.logWarnLines || 0;
    const prevErrorCount = this.logErrorCount || 0;
    const prevErrorLines = this.logErrorLines || 0;
    const prevErrorHeadline = this.logErrorHeadline || '';
    this._applyLogMetadata(logData);

    const isSparse = this.logLevel !== 'all' || this.logOnlyMatches;
    const atLastPage = !prevTotal || (this.logFullOffset + this.logFullLines.length >= (isSparse ? this.logFilteredTotal : prevTotal));
    const following = this.logAutoScroll || this._logAtBottom;
    if (logData.reset) {
      this._logSliceRequestSeq++;
      this.logFullLoading = false;
      this.logFullMatches = [];
      this._logFullResultQuery = '';
      this.logFullMatchIdx = -1;
      this._logFullNeedsResync = false;
      this.logUnreadCount = 0;
      this._logPausedAtTotal = 0;
    }
    const gap = logData.offset > this._liveLogEnd;
    this._liveLogEnd = logData.log_total;
    this.logTotal = logData.log_total;
    if (!isSparse) this.logFilteredTotal = logData.log_total;
    if (logData.truncated || gap) this._logFullNeedsResync = true;

    if (!following && !logData.reset && logData.log_total > prevTotal) {
      this._updateLogUnreadCount(logData.log_total, prevTotal);
    }

    // 总数始终更新；只有当前末页正在跟随且非稀疏筛选态时才增量合并分页内容。
    if (!isSparse && ((atLastPage && following && !logData.truncated) || logData.reset)) {
      const winCap = Math.max(this._logPageSize(), this._logMaxWindowSize());
      const full = this._mergeRealtimeLogPage(this.logFullLines, this.logFullOffset, logData, winCap);
      this.logFullOffset = full.offset;
      if (logData.reset || full.gap) this._forceLogRebuild = true;
      if (full.gap) this._logFullNeedsResync = true;
      if (full.changed) this._logFullSlide = !this._forceLogRebuild;
    } else if (isSparse && following) {
      const severityChanged = (this.logLevel === 'warn' && (this.logWarnCount > prevWarnCount || this.logWarnLines > prevWarnLines))
        || (this.logLevel === 'error' && (this.logErrorCount > prevErrorCount || this.logErrorLines > prevErrorLines || this.logErrorHeadline !== prevErrorHeadline));
      if (severityChanged || this.logOnlyMatches || logData.reset) {
        this._logFullNeedsResync = true;
      }
    }
    if (this.currentRoute === 'monitor-dashboard') this.scheduleRender();
  },

  _renderActiveResourceBar() {
    if (!this.selectedRunDir && this.currentRoute === 'monitor-dashboard') {
      this.renderMonitorResourceBar?.();
    } else if (['tagger', 'ai-captioning'].includes(this.currentRoute)) {
      this.renderTaggerResourceBar?.();
    } else if (this.currentRoute === 'regularization') {
      this.renderRegularizationResourceBar?.();
    } else if (this.currentRoute === 'lora-resize') {
      this.renderLoraResizeResourceBar?.();
    }
  },

  handleRealtimeHardware(data) {
    if (!data) return;
    const hw = data;

    this.gpuInfo = hw.gpu || null;
    this.sysInfo = hw.system || null;
    this._hardwareSampledAt = Date.now();
    this._hardwareReceived = true;

    if (typeof document !== 'undefined' && document.hidden) {
      this._hardwareBarDirty = true;
      return;
    }
    this._hardwareBarDirty = false;
    this._renderActiveResourceBar();
  },

  flushDeferredHardwareResourceBar() {
    if (!this._hardwareBarDirty) return;
    if (typeof document !== 'undefined' && document.hidden) return;
    this._hardwareBarDirty = false;
    this._renderActiveResourceBar();
  },


  handleRealtimeTaskArtifacts(data) {
    // No one can see this list off the dashboard; defer its full metadata
    // refresh until the page is opened, where the detail snapshot hydrates it.
    if (!data || this.selectedRunDir || this.currentRoute !== 'monitor-dashboard') return;
    // Keep the socket payload small. Fetch the cacheable metadata list when an
    // artifact event arrives.
    this._outputCountVersion++;
    this._applyOutputCount(this.currentOutputRunDir, data.output_count);
    this._outputFilesNeedsRefresh = true;
    this.scheduleRender();
    if (data.previews_changed !== false) this._previewRefreshPending = true;
    if (this._previewRefreshPending && !this.previewsLoading) void this.refreshPreviews(false);
  },

  startMonitorRealtime() {
    this.stopMonitorRealtime();
    this._startMonitorClock();
    this.realtimeSubscribe('hardware');
    if (!this.selectedRunDir) this._setMonitorRealtimeTask(this.liveTaskId);
    if (!this.monitorData) this.monitorData = { state: 'IDLE', state_label: this.t('monitor.idle') };
    this.renderDashboard();
    // HTTP detail also works when the socket has never connected.
    void this.refreshMonitorRealtimeDetail();
  },
  async refreshMonitorRealtimeDetail(afterPending = false) {
    if (this.currentRoute !== 'monitor-dashboard' || this.selectedRunDir) return;
    const runDir = this.currentOutputRunDir;
    const taskId = this.liveTaskId, boundary = this.liveTaskBoundaryAt;
    const historical = !taskId && runDir;
    const instanceId = historical ? null : this.realtimeInstanceId;
    const key = JSON.stringify([instanceId, taskId, runDir, boundary]);
    const pending = this._monitorRealtimeDetailRequest;
    if (pending && pending.key === key && pending.generation === this._monitorRealtimeDetailGeneration) {
      if (!afterPending) return pending.promise;
      pending.followup ||= pending.promise.then(() => {
        if (pending.generation === this._monitorRealtimeDetailGeneration) return this.refreshMonitorRealtimeDetail();
      });
      return pending.followup;
    }
    if (pending) pending.controller.abort();
    const generation = ++this._monitorRealtimeDetailGeneration;
    this.monitorDetailError = false;
    const versions = { logs: this._logObservationVersion || 0, outputs: this._outputCountVersion || 0, progress: this._monitorProgressVersion || 0, previews: this._previewSnapshotSeq };
    versions.pendingLoss = new Map();
    const request = { key, generation, controller: new AbortController(), promise: null, pendingLoss: versions.pendingLoss };
    const isCurrent = () => this.currentRoute === 'monitor-dashboard' && !this.selectedRunDir
      && generation === this._monitorRealtimeDetailGeneration && this.liveTaskId === taskId
      && this.liveTaskBoundaryAt === boundary && this.currentOutputRunDir === runDir
      && (historical || this.realtimeInstanceId === instanceId);
    request.promise = (async () => {
      const rawUrl = historical ? '/api/monitor/run-detail?run_dir=' + encodeURIComponent(runDir)
        : '/api/realtime/monitor-detail';
      const url = window.animaUrl(rawUrl);
      const timeout = historical ? null : setTimeout(() => request.controller.abort(), 10000);
      let body;
      try {
        for (let attempt = 0; ; attempt++) {
          try {
            const response = await fetch(url, { signal: request.controller.signal });
            body = await response.json();
            if (!response.ok || body.status !== 'success' || !body.data) throw new Error('monitor detail unavailable');
            break;
          } catch (error) {
            if (attempt || !isCurrent() || request.controller.signal.aborted) throw error;
          }
        }
      } catch (_) {
        if (isCurrent()) { this.monitorDetailError = true; this.finishProgress(); }
        return;
      } finally {
        if (timeout) clearTimeout(timeout);
        if (this._monitorRealtimeDetailRequest?.generation === generation) this._monitorRealtimeDetailRequest = null;
      }
      if (!isCurrent()) return;
      if (historical) {
        this.applyRealtimeMonitorSnapshot({ monitor: Object.assign({}, body.data, {
          detail: true, active_task: this.monitorData.active_task,
        }) }, versions);
        this._logFullNeedsResync = true;
        this._outputFilesNeedsRefresh = true;
        this.renderDashboard();
      } else if (!instanceId || body.data.server_instance_id === instanceId) {
        this.applyRealtimeMonitorSnapshot(body.data, versions);
      }
    })();
    this._monitorRealtimeDetailRequest = request;
    return request.promise;
  },
  stopMonitorRealtime() {
    this._clearTitleFlash?.();
    this.monitorDetailError = false;
    this._invalidatePreviewRequest();
    this._sampleLayoutAction++;
    this._cancelSampleGridMotion?.(this._sampleOverviewPanel?.()?.querySelector('.preview-grid'));
    this._disconnectSampleExpansionUI?.();
    // Invalidate a detail request that is still fetching disk-backed data.
    if (this._monitorClockTimer) clearInterval(this._monitorClockTimer);
    this._monitorClockTimer = null;
    this._monitorRealtimeDetailGeneration++;
    this._monitorRealtimeDetailRequest?.controller.abort();
    this.realtimeUnsubscribe('hardware');
    this.realtimeUnsubscribe('artifacts');
    // 任务订阅由训练生命周期管理；离开页面只暂停绘制，继续维护当前任务的曲线。
    if (this._renderRAF) { cancelAnimationFrame(this._renderRAF); this._renderRAF = null; }
    this._dashboardRendered = false;
    this._shellBuilt = false;
    this._logFullSlide = false;
    this._cancelPreviewMediaQueue();
    this._releasePreviewMediaObjectUrls();
    this.closePreviewLightbox();
    this._suspendDatasetDiagnostics?.();
    this.closeDatasetDiagModal?.();
    this._disconnectOverviewROs?.();
    this._disconnectDatasetDiagUI?.();
    this._disconnectLogRO?.();
  },

};

window.composeAppMixins(window.monitorCoreMixin, {
  logs: window.monitorLogCoreMixin,
  previews: window.monitorPreviewsMixin,
  monitorOutputsMixin: window.monitorOutputsMixin,
  monitorHistoryMixin: window.monitorHistoryMixin,
  monitorMetricsMixin: window.monitorMetricsMixin,
  monitorDatasetDiagMixin: window.monitorDatasetDiagMixin,
});
