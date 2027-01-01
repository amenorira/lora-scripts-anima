/* ================================================================
   updater.js — Built-in application updater mixin
   Handles background/manual update checks, cross-version changelog
   preview, preflight validation, and graceful restart polling.
   ================================================================ */
(function () {
  'use strict';

  const VALID_INTERVALS = ['startup', '6h', 'daily', 'weekly', 'off'];
  const RESTART_POLL_MS = 1500;
  const RESTART_TIMEOUT_MS = 240000;

  window.normalizeUpdateCheckInterval = function normalizeUpdateCheckInterval(value) {
    const raw = typeof value === 'string' ? value.trim().toLowerCase() : '6h';
    return VALID_INTERVALS.includes(raw) ? raw : '6h';
  };

  window.updaterMixin = {
    updaterStatus: null,
    updaterChecking: false,
    updaterPreflighting: false,
    updaterPreflightError: '',
    updaterModalOpen: false,
    updaterPhase: 'confirm', // 'confirm' | 'applying' | 'restarting' | 'timeout' | 'error'
    updaterApplyError: '',
    updaterManualReveal: false,
    updaterJustUpdatedVersion: '',
    _updaterStatusSeq: 0,
    _updaterPreflightSeq: 0,
    _updaterBootIdBefore: '',
    _updaterRestartStartedAt: 0,
    _updaterPollTimer: null,
    _updaterPeriodicTimer: null,
    _updaterInitialSyncTimer: null,
    _updaterProgressToken: null,
    _updaterNoticeHandled: false,

    initUpdater() {
      void this.refreshUpdaterStatus({ handleNotices: true });

      // 后端调度器在启动 5 秒后执行自动检查，前端 8 秒后做一次轻量只读同步（零子进程）
      if (!this._updaterInitialSyncTimer) {
        this._updaterInitialSyncTimer = setTimeout(() => {
          this._updaterInitialSyncTimer = null;
          if (this.updateCheckInterval === 'off') return;
          if (this.updaterChecking || this.updaterPreflighting) return;
          if (this.updaterPhase === 'applying' || this.updaterPhase === 'restarting') return;
          void this.refreshUpdaterStatus({ handleNotices: false });
        }, 8000);
      }

      if (!this._updaterPeriodicTimer) {
        this._updaterPeriodicTimer = setInterval(() => {
          if (this.updateCheckInterval === 'off') return;
          if (this.updaterChecking || this.updaterPreflighting) return;
          if (this.updaterPhase === 'applying' || this.updaterPhase === 'restarting') return;
          void this.refreshUpdaterStatus({ handleNotices: false });
        }, 300000);
      }
    },

    get updaterHasVisibleUpdate() {
      const s = this.updaterStatus;
      if (!s || !s.has_update) return false;
      if (this.updateCheckInterval === 'off' && !this.updaterManualReveal) return false;
      return true;
    },

    get updaterBrandTitle() {
      const base = this.t('nav.home');
      if (!this.updaterHasVisibleUpdate) return base;
      const target = this.updaterStatus?.target_version || '';
      return this.t('updater.brandTooltip').replace('{version}', target);
    },

    get updaterPendingEntries() {
      if (!this.updaterHasVisibleUpdate) return [];
      const entries = this.updaterStatus?.changelog?.entries;
      return Array.isArray(entries) ? entries : [];
    },

    get updaterPendingCommits() {
      if (!this.updaterHasVisibleUpdate) return [];
      const commits = this.updaterStatus?.changelog?.commits;
      return Array.isArray(commits) ? commits : [];
    },

    get updaterHeroSummary() {
      const s = this.updaterStatus;
      if (!s || !this.updaterHasVisibleUpdate) return '';
      const reason = s.apply_block_reason;
      if (reason === 'active_tasks') return this.t('updater.summaryBlockedTasks');
      if (reason === 'dirty_worktree') return this.t('updater.summaryDirtyRepo');
      if (reason === 'not_git_repo') return this.t('updater.summaryZipInstall');
      if (reason === 'branch_diverged') return this.t('updater.summaryDiverged');
      if (reason === 'origin_mismatch' || reason === 'upstream_mismatch' || reason === 'detached_head') {
        return this.t('updater.summaryUnsupportedBranch');
      }
      if (reason === 'remote_auth_required') return this.t('updater.summaryAuthRequired');
      if (reason === 'not_managed_launcher') return this.t('updater.summaryManualLauncher');

      const relCount = this.updaterPendingEntries.length;
      const behind = Number(s.behind || 0);
      if (relCount > 1) {
        return this.t('updater.summaryCrossReleases')
          .replace('{releases}', String(relCount))
          .replace('{commits}', String(behind));
      }
      return behind > 0 ? this.t('updater.summaryBehindCommits').replace('{commits}', String(behind)) : '';
    },

    get updaterHeroDepsNote() {
      const s = this.updaterStatus;
      if (!s || !this.updaterHasVisibleUpdate || !s.can_apply || !s.deps_changed) return '';
      return this.t('updater.summaryDepsChanged');
    },

    get updaterHeroWarnTone() {
      const s = this.updaterStatus;
      if (!s || !this.updaterHasVisibleUpdate) return false;
      return !s.can_apply;
    },

    get updaterHeaderSummaryLine() {
      const summary = this.updaterHeroSummary;
      const deps = this.updaterHeroDepsNote;
      if (summary && deps) {
        const sep = this.locale === 'zh-CN' ? '，' : (this.locale === 'ja-JP' ? '、' : ', ');
        return `${summary}${sep}${deps}`;
      }
      return summary || deps || '';
    },

    get updaterIdleStatusText() {
      if (this.updaterHasVisibleUpdate) return '';
      const s = this.updaterStatus;
      if (!s) return '';
      if (s.check_error) return this.t('updater.headerCheckFailed');
      if (this.updateCheckInterval === 'off' && !this.updaterManualReveal) {
        return this.t('updater.headerAutoOff');
      }
      return s.checked ? this.t('updater.headerUpToDate') : '';
    },

    get updaterIdleStatusTone() {
      if (this.updaterStatus?.check_error) return 'warn';
      return 'muted';
    },

    get updaterIntervalNote() {
      return this.updateCheckInterval === 'off' ? this.t('updater.intervalNoteOff') : '';
    },

    get updaterSettingsSummary() {
      const s = this.updaterStatus;
      if (this.updaterChecking) return this.t('updater.checking');
      if (!s) return this.t('updater.statusNotChecked');
      if (this.updaterHasVisibleUpdate) {
        return this.t('updater.statusAvailable').replace('{version}', s.target_version || '');
      }
      if (s.check_error) return this.t('updater.statusCheckFailed');
      if (this.updateCheckInterval === 'off' && !this.updaterManualReveal) {
        return this.t('updater.statusAutoOff');
      }
      return s.checked ? this.t('updater.statusUpToDate') : this.t('updater.statusNotChecked');
    },

    get updaterLauncherStatusText() {
      const s = this.updaterStatus;
      if (!s) return '';
      if (!s.is_git) return this.t('updater.metaZipInstall');
      if (s.managed_launcher) {
        return this.t('updater.metaManaged').replace('{launcher}', s.launcher_kind || 'launcher');
      }
      return this.t('updater.metaUnmanaged');
    },

    updaterPreflightItems() {
      const s = this.updaterStatus;
      if (!s) return [];
      const items = [];

      if (!s.is_git) {
        items.push({ tone: 'err', text: this.t('updater.checkNotGit') });
      } else if (s.repo_block_reason === 'origin_mismatch') {
        items.push({ tone: 'err', text: this.t('updater.checkOriginMismatch') });
      } else if (s.repo_block_reason === 'detached_head' || s.repo_block_reason === 'upstream_mismatch') {
        items.push({ tone: 'err', text: this.t('updater.checkBranchMismatch').replace('{branch}', s.branch || 'HEAD') });
      } else if (s.repo_block_reason === 'incomplete_recovery') {
        items.push({ tone: 'err', text: this.t('updater.checkIncompleteMarker').replace('{marker}', s.incomplete_marker || '') });
      } else if (s.diverged) {
        items.push({ tone: 'err', text: this.t('updater.checkDiverged').replace('{ahead}', String(s.ahead || 0)).replace('{behind}', String(s.behind || 0)) });
      } else {
        const relCount = this.updaterPendingEntries.length;
        const behind = Number(s.behind || 0);
        const spanText = relCount > 1
          ? this.t('updater.checkFastForwardCross')
            .replace('{branch}', s.branch || 'main')
            .replace('{releases}', String(relCount))
            .replace('{commits}', String(behind))
          : this.t('updater.checkFastForward')
            .replace('{branch}', s.branch || 'main')
            .replace('{commits}', String(behind));
        items.push({ tone: 'ok', text: spanText });
      }

      if (s.is_git) {
        const dirty = Array.isArray(s.dirty_files) ? s.dirty_files : [];
        if (dirty.length > 0) {
          const preview = dirty.slice(0, 4).join(', ') + (dirty.length > 4 ? ` (+${dirty.length - 4})` : '');
          items.push({ tone: 'err', text: this.t('updater.checkDirtyWorktree').replace('{files}', preview) });
        } else {
          items.push({ tone: 'ok', text: this.t('updater.checkCleanWorktree') });
        }
      }

      const blockers = Array.isArray(s.blocking_tasks) ? s.blocking_tasks : [];
      if (blockers.length > 0) {
        const names = blockers.map(item => item.title || item.kind).slice(0, 3).join(', ');
        items.push({ tone: 'err', text: this.t('updater.checkActiveTasks').replace('{tasks}', names) });
      } else {
        items.push({ tone: 'ok', text: this.t('updater.checkNoActiveTasks') });
      }

      if (!s.request_allowed) {
        items.push({ tone: 'err', text: this.t('updater.checkRemoteAuthRequired') });
      } else if (s.is_git) {
        if (!s.managed_launcher) {
          items.push({ tone: 'warn', text: this.t('updater.checkUnmanagedLauncher') });
        } else if (s.deps_changed) {
          items.push({ tone: 'warn', text: this.t('updater.checkDepsChanged').replace('{files}', (s.changed_dep_files || []).join(', ')) });
        } else {
          items.push({ tone: 'ok', text: this.t('updater.checkFastRestart') });
        }
      }

      return items;
    },

    updaterBlockGuidance() {
      const s = this.updaterStatus;
      if (!s || s.can_apply) return '';
      const map = {
        not_git_repo: 'updater.guideNotGit',
        dirty_worktree: 'updater.guideDirtyWorktree',
        active_tasks: 'updater.guideActiveTasks',
        not_managed_launcher: 'updater.guideUnmanaged',
        remote_auth_required: 'updater.guideRemoteAuth',
        branch_diverged: 'updater.guideDiverged',
        origin_mismatch: 'updater.guideOriginMismatch',
        upstream_mismatch: 'updater.guideBranchMismatch',
        detached_head: 'updater.guideBranchMismatch',
        incomplete_recovery: 'updater.guideIncomplete',
      };
      const key = map[s.apply_block_reason];
      return key ? this.t(key) : '';
    },

    async refreshUpdaterStatus({ handleNotices = false, preflight = false } = {}) {
      if (!preflight && this.updaterPreflighting) return 'stale';
      const seq = ++this._updaterStatusSeq;
      try {
        const params = new URLSearchParams({ locale: this.locale || 'zh-CN' });
        if (this.updaterManualReveal) params.set('reveal', '1');
        if (preflight) params.set('preflight', '1');
        const res = await fetch(window.animaUrl(`/api/updater/status?${params.toString()}`), {
          cache: 'no-store',
        });
        if (!res.ok) return seq === this._updaterStatusSeq ? 'error' : 'stale';
        const body = await res.json();
        if (body.status !== 'success' || !body.data) {
          return seq === this._updaterStatusSeq ? 'error' : 'stale';
        }
        if (seq !== this._updaterStatusSeq) return 'stale';
        const prevVisible = this.updaterHasVisibleUpdate;
        this.updaterStatus = body.data;
        const targetVer = body.data.just_updated?.to_version || body.data.current_version || '';
        const syncResult = this.syncAppVersion(targetVer, { syncSelection: false, preserveBuild: true });
        const prevJustUpdated = this.updaterJustUpdatedVersion;
        if (handleNotices && !this._updaterNoticeHandled) {
          this._handlePostRestartNotices(body.data);
        }
        const justUpdatedNow = !!this.updaterJustUpdatedVersion && this.updaterJustUpdatedVersion !== prevJustUpdated;
        if (!syncResult.reloadedChangelog && typeof this.syncHomeSelectedRelease === 'function') {
          this.syncHomeSelectedRelease({
            preferIncoming: !prevVisible && this.updaterHasVisibleUpdate,
            preferCurrent: !this.updaterHasVisibleUpdate && (justUpdatedNow || syncResult.versionChanged),
          });
        }
        return 'ok';
      } catch (_) {
        return seq === this._updaterStatusSeq ? 'error' : 'stale';
      }
    },

    syncAppVersion(rawVersion, { syncSelection = true, preserveBuild = false } = {}) {
      const clean = String(rawVersion || '').trim();
      if (!clean || clean === '...' || clean === 'dev') {
        return { versionChanged: false, reloadedChangelog: false };
      }
      const extractBase = (v) => {
        const s = String(v || '').trim();
        if (!s || s === '...' || s === 'dev') return '';
        const m = s.match(/^v?\d+\.\d+\.(?:[0-9a-f]{5}|\d+)(?=-|$)/i);
        return (m ? m[0] : s).replace(/^v/i, '');
      };
      const normalized = /^\d/.test(clean) ? ('v' + clean) : clean;
      const prevNorm = extractBase(typeof this.displayVersion === 'function' ? this.displayVersion() : this.version);
      const nextNorm = extractBase(normalized);

      if (prevNorm === nextNorm) {
        if (!preserveBuild) this.version = normalized;
        return { versionChanged: false, reloadedChangelog: false };
      }

      this.version = normalized;
      if (
        this.updaterJustUpdatedVersion
        && String(this.updaterJustUpdatedVersion).trim().replace(/^v/i, '') !== nextNorm
      ) {
        this.updaterJustUpdatedVersion = '';
      }

      const entries = Array.isArray(this.homeChangelogEntries) ? this.homeChangelogEntries : [];
      const hasEntry = entries.some((e) => e && String(e.version || '').trim().replace(/^v/i, '') === nextNorm);
      if (entries.length > 0 && !hasEntry && typeof this.loadHomeChangelog === 'function') {
        void this.loadHomeChangelog(true, { preferCurrent: true });
        return { versionChanged: true, reloadedChangelog: true };
      }
      if (syncSelection && typeof this.syncHomeSelectedRelease === 'function' && !this.updaterHasVisibleUpdate) {
        this.syncHomeSelectedRelease({ preferCurrent: true });
      }
      return { versionChanged: true, reloadedChangelog: false };
    },

    _handlePostRestartNotices(data) {
      if (!data) return;
      this._updaterNoticeHandled = true;
      const canDismiss = !!data.request_allowed;
      if (data.last_update_error?.message) {
        this.toast(
          this.t('updater.lastUpdateFailed').replace('{error}', data.last_update_error.message),
          'error',
        );
        if (canDismiss) {
          void fetch(window.animaUrl('/api/updater/dismiss-notice'), { method: 'POST' }).catch(() => {});
        }
        return;
      }
      if (data.just_updated?.to_version) {
        this.updaterJustUpdatedVersion = data.just_updated.to_version;
        this.toast(
          this.t('updater.updatedSuccess').replace('{version}', data.just_updated.to_version),
          'success',
        );
        if (canDismiss) {
          void fetch(window.animaUrl('/api/updater/dismiss-notice'), { method: 'POST' }).catch(() => {});
        }
      }
    },

    async checkForUpdates(force = true, { silent = false } = {}) {
      if (this.updaterChecking) return;
      this.updaterChecking = true;
      try {
        const locale = this.locale || 'zh-CN';
        const res = await fetch(window.animaUrl('/api/updater/check'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ force: !!force, locale }),
        });
        if (!res.ok) throw new Error('HTTP ' + res.status);
        const body = await res.json();
        if (body.status !== 'success' || !body.data) {
          throw new Error(body.message || this.t('updater.checkFailed'));
        }
        ++this._updaterStatusSeq;
        this.updaterStatus = body.data;
        if (force) this.updaterManualReveal = true;
        if (body.data.has_update) this.updaterJustUpdatedVersion = '';
        if (typeof this.syncHomeSelectedRelease === 'function') {
          this.syncHomeSelectedRelease({ preferIncoming: !!body.data.has_update });
        }

        if (!silent) {
          if (body.data.check_error) {
            this.toast(this.t('updater.checkFailedDetail').replace('{error}', body.data.check_error), 'warning');
          } else if (body.data.has_update) {
            this.toast(this.t('updater.foundNewVersion').replace('{version}', body.data.target_version || ''), 'info');
          } else {
            this.toast(this.t('updater.alreadyUpToDate').replace('{version}', body.data.current_version || ''), 'success');
          }
        }
      } catch (err) {
        if (!silent) {
          this.toast(this.t('updater.checkFailedDetail').replace('{error}', err?.message || 'network error'), 'warning');
        }
      } finally {
        this.updaterChecking = false;
      }
    },

    openUpdaterModal() {
      if (this.updaterPhase === 'applying' || this.updaterPhase === 'restarting') {
        this.updaterModalOpen = true;
        return Promise.resolve();
      }
      this.updaterPhase = 'confirm';
      this.updaterApplyError = '';
      this.updaterPreflightError = '';
      this.updaterModalOpen = true;
      const preflightSeq = ++this._updaterPreflightSeq;
      this.updaterPreflighting = true;
      return this._runUpdaterModalPreflight(preflightSeq);
    },

    async _runUpdaterModalPreflight(preflightSeq) {
      try {
        const outcome = await this.refreshUpdaterStatus({ handleNotices: false, preflight: true });
        if (preflightSeq !== this._updaterPreflightSeq) return;
        if (outcome === 'error') {
          this.updaterPreflightError = this.t('updater.preflightFailed');
        }
      } finally {
        if (preflightSeq === this._updaterPreflightSeq) {
          this.updaterPreflighting = false;
        }
      }
    },

    closeUpdaterModal() {
      if (this.updaterPhase === 'applying' || this.updaterPhase === 'restarting') return;
      this._stopUpdaterPolling();
      ++this._updaterPreflightSeq;
      this.updaterPreflighting = false;
      this.updaterPreflightError = '';
      this.updaterModalOpen = false;
      this.updaterPhase = 'confirm';
      this.updaterApplyError = '';
    },

    async confirmApplyUpdate() {
      if (
        this.updaterPreflighting
        || this.updaterPreflightError
        || this.updaterPhase === 'applying'
        || this.updaterPhase === 'restarting'
      ) return;
      this.updaterPhase = 'applying';
      this.updaterApplyError = '';
      if (typeof this.startProgress === 'function') {
        this._updaterProgressToken = this.startProgress({ immediate: true, slow: true });
      }
      try {
        const locale = this.locale || 'zh-CN';
        const res = await fetch(window.animaUrl('/api/updater/apply'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ locale }),
        });
        const body = await res.json().catch(() => ({}));
        if (!res.ok || body.status !== 'success') {
          this.updaterPhase = 'error';
          this.updaterApplyError = body.message || this.t('updater.applyFailed');
          if (body.data?.status) {
            ++this._updaterStatusSeq;
            this.updaterStatus = body.data.status;
          }
          this._finishUpdaterProgress();
          return;
        }
        this._updaterBootIdBefore = body.data?.boot_id || this.updaterStatus?.boot_id || '';
        this.updaterPhase = 'restarting';
        this._updaterRestartStartedAt = Date.now();
        this._startUpdaterRestartPoll();
      } catch (err) {
        this.updaterPhase = 'error';
        this.updaterApplyError = err?.message || this.t('updater.applyFailed');
        this._finishUpdaterProgress();
      }
    },

    _finishUpdaterProgress() {
      if (this._updaterProgressToken && typeof this.finishProgress === 'function') {
        this.finishProgress(this._updaterProgressToken);
      }
      this._updaterProgressToken = null;
    },

    _stopUpdaterPolling(finishProgress = true) {
      if (this._updaterPollTimer) {
        clearTimeout(this._updaterPollTimer);
        this._updaterPollTimer = null;
      }
      if (finishProgress) this._finishUpdaterProgress();
    },

    _startUpdaterRestartPoll() {
      this._stopUpdaterPolling(false);
      const poll = async () => {
        if (this.updaterPhase !== 'restarting') return;
        if (Date.now() - this._updaterRestartStartedAt > RESTART_TIMEOUT_MS) {
          this.updaterPhase = 'timeout';
          this._finishUpdaterProgress();
          return;
        }
        try {
          const res = await fetch(window.animaUrl('/api/health'), { cache: 'no-store' });
          if (res.ok) {
            const data = await res.json().catch(() => null);
            const nextBootId = data?.boot_id || '';
            if (nextBootId && nextBootId !== this._updaterBootIdBefore) {
              this._stopUpdaterPolling();
              window.location.reload();
              return;
            }
          }
        } catch (_) {
          // Expected while server is restarting.
        }
        this._updaterPollTimer = setTimeout(poll, RESTART_POLL_MS);
      };
      this._updaterPollTimer = setTimeout(poll, RESTART_POLL_MS);
    },

    reloadPageNow() {
      window.location.reload();
    },
  };
})();
