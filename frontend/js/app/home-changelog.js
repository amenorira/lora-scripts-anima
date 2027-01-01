/* ================================================================
   home-changelog.js — Home release workbench & image lightbox
   Loads the full lightweight release index from /api/changelog/index
   (with the current release body included on first paint) and lazily
   fetches individual release bodies on demand from /api/changelog/entry.
   ================================================================ */

window.homeChangelogMixin = {
  homeChangelogEntries: [],
  homeChangelogLoading: false,
  homeChangelogError: '',
  homeChangelogEntryLoading: false,
  homeChangelogEntryError: '',
  homeChangelogLocale: '',
  homeChangelogEffectiveLocale: '',
  homeSelectedReleaseId: '',
  homeLightboxOpen: false,
  homeLightboxSrc: '',
  homeLightboxAlt: '',
  _homeChangelogRequestId: 0,
  _homeChangelogAbort: null,
  _homeEntryRequestId: 0,
  _homeEntryAbort: null,

  stepHomeRelease(delta, railEl) {
    const ids = this.homeSelectableReleaseIds;
    if (!ids.length) return;
    const currentIdx = ids.indexOf(this.homeSelectedReleaseId);
    if (currentIdx < 0) return;
    const nextIdx = Math.max(0, Math.min(ids.length - 1, currentIdx + delta));
    if (nextIdx === currentIdx) return;
    const nextId = ids[nextIdx];
    this.selectHomeRelease(nextId);
    if (railEl && typeof railEl.querySelectorAll === 'function') {
      const focusNext = () => {
        const target = Array.from(railEl.querySelectorAll('.home-rail-item'))
          .find((btn) => btn.dataset && btn.dataset.releaseId === nextId);
        if (target && typeof target.focus === 'function') target.focus();
      };
      if (typeof this.$nextTick === 'function') this.$nextTick(focusNext);
      else focusNext();
    }
  },

  get homeHasIncomingGroup() {
    if (!this.updaterHasVisibleUpdate) return false;
    return this.updaterPendingEntries.length > 0 || this.updaterPendingCommits.length > 0;
  },

  get homeCurrentHistoryReleaseId() {
    if (!this.homeChangelogEntries.length) return '';
    const currentIdx = this.homeChangelogEntries.findIndex(
      (entry, idx) => this.isCurrentChangelogEntry(entry, idx),
    );
    const entry = currentIdx >= 0 ? this.homeChangelogEntries[currentIdx] : this.homeChangelogEntries[0];
    return entry?.id ? 'history:' + entry.id : '';
  },

  get homeCanJumpToCurrent() {
    const currentId = this.homeCurrentHistoryReleaseId;
    return !!(currentId && this.homeSelectedReleaseId && this.homeSelectedReleaseId !== currentId);
  },

  get homeSelectableReleaseIds() {
    const ids = [];
    if (this.updaterHasVisibleUpdate) {
      const pending = this.updaterPendingEntries;
      if (pending.length > 1) ids.push('all-incoming');
      for (const entry of pending) {
        if (entry && entry.id) ids.push('incoming:' + entry.id);
      }
      if (pending.length === 0 && this.updaterPendingCommits.length > 0) {
        ids.push('incoming-commits');
      }
    }
    for (const entry of this.homeChangelogEntries) {
      if (entry && entry.id) ids.push('history:' + entry.id);
    }
    return ids;
  },

  get homeReleasePickerOptions() {
    const options = [];
    if (this.updaterHasVisibleUpdate) {
      const pending = this.updaterPendingEntries;
      if (pending.length > 1) {
        options.push({
          id: 'all-incoming',
          label: `${this.t('updater.allIncomingTitle')} (${this.t('updater.allIncomingCount').replace('{count}', String(pending.length))})`,
        });
      }
      pending.forEach((entry, idx) => {
        if (!entry || !entry.id) return;
        const tag = idx === 0 ? this.t('updater.latestAvailableTag') : this.t('updater.pendingVersionTag');
        options.push({
          id: 'incoming:' + entry.id,
          label: `${entry.version} — ${tag}`,
        });
      });
      if (pending.length === 0 && this.updaterPendingCommits.length > 0) {
        options.push({
          id: 'incoming-commits',
          label: `${this.updaterStatus?.target_version || ''} — ${this.t('updater.unreleasedCommitsTag')}`,
        });
      }
    }
    this.homeChangelogEntries.forEach((entry, idx) => {
      if (!entry || !entry.id) return;
      const isJustUpdated = this.isJustUpdatedChangelogEntry(entry);
      const isCurrent = this.isCurrentChangelogEntry(entry, idx);
      const suffix = isJustUpdated
        ? ` — ${this.t('home.justUpdatedShort')}`
        : (isCurrent ? ` — ${this.t('home.currentShort')}` : (entry.date ? ` (${entry.date})` : ''));
      options.push({
        id: 'history:' + entry.id,
        label: `${entry.version}${suffix}`,
      });
    });
    return options;
  },

  get homeSelectedReleaseKind() {
    const id = this.homeSelectedReleaseId;
    if (!id) return '';
    if (id === 'all-incoming' && this.updaterHasVisibleUpdate && this.updaterPendingEntries.length > 1) {
      return 'all-incoming';
    }
    if (id === 'incoming-commits' && this.updaterHasVisibleUpdate && this.updaterPendingEntries.length === 0 && this.updaterPendingCommits.length > 0) {
      return 'incoming-commits';
    }
    if (id.startsWith('incoming:') && this.updaterHasVisibleUpdate) {
      const raw = id.slice('incoming:'.length);
      if (this.updaterPendingEntries.some((entry) => entry && entry.id === raw)) return 'incoming-entry';
    }
    if (id.startsWith('history:')) {
      const raw = id.slice('history:'.length);
      if (this.homeChangelogEntries.some((entry) => entry && entry.id === raw)) return 'history-entry';
    }
    return '';
  },

  get homeSelectedReleaseEntry() {
    const kind = this.homeSelectedReleaseKind;
    const id = this.homeSelectedReleaseId;
    if (kind === 'incoming-entry') {
      const raw = id.slice('incoming:'.length);
      return this.updaterPendingEntries.find((entry) => entry && entry.id === raw) || null;
    }
    if (kind === 'history-entry') {
      const raw = id.slice('history:'.length);
      return this.homeChangelogEntries.find((entry) => entry && entry.id === raw) || null;
    }
    return null;
  },

  get homeSelectedReleaseIndex() {
    const kind = this.homeSelectedReleaseKind;
    const id = this.homeSelectedReleaseId;
    if (kind === 'incoming-entry') {
      const raw = id.slice('incoming:'.length);
      return this.updaterPendingEntries.findIndex((entry) => entry && entry.id === raw);
    }
    if (kind === 'history-entry') {
      const raw = id.slice('history:'.length);
      return this.homeChangelogEntries.findIndex((entry) => entry && entry.id === raw);
    }
    return -1;
  },

  _abortHomeEntryFetch() {
    if (this._homeEntryAbort) {
      try { this._homeEntryAbort.abort(); } catch (_) {}
      this._homeEntryAbort = null;
    }
    this._homeEntryRequestId += 1;
    this.homeChangelogEntryLoading = false;
    this.homeChangelogEntryError = '';
  },

  async ensureHomeHistoryEntryLoaded(entryId, { force = false } = {}) {
    if (!entryId) return;
    const idx = this.homeChangelogEntries.findIndex((item) => item && item.id === entryId);
    if (idx < 0) return;
    const existing = this.homeChangelogEntries[idx];
    if (!force && typeof existing.html === 'string') {
      this._abortHomeEntryFetch();
      return;
    }

    if (this._homeEntryAbort) {
      try { this._homeEntryAbort.abort(); } catch (_) {}
      this._homeEntryAbort = null;
    }

    const requestId = ++this._homeEntryRequestId;
    const controller = typeof AbortController === 'function' ? new AbortController() : null;
    this._homeEntryAbort = controller;
    this.homeChangelogEntryLoading = true;
    this.homeChangelogEntryError = '';

    const locale = this.homeChangelogLocale || this.locale || 'zh-CN';
    try {
      const url = `/api/changelog/entry/${encodeURIComponent(entryId)}?locale=${encodeURIComponent(locale)}`;
      const response = await fetch(
        window.animaUrl(url),
        controller ? { signal: controller.signal } : undefined,
      );
      if (!response.ok) throw new Error('HTTP ' + response.status);
      const body = await response.json();
      if (body.status !== 'success' || !body.data || !body.data.entry) {
        throw new Error(body.message || this.t('home.changelogError'));
      }
      if (requestId !== this._homeEntryRequestId) return;
      const targetIdx = this.homeChangelogEntries.findIndex((item) => item && item.id === entryId);
      if (targetIdx >= 0) {
        const merged = { ...this.homeChangelogEntries[targetIdx], ...body.data.entry };
        const nextList = this.homeChangelogEntries.slice();
        nextList[targetIdx] = merged;
        this.homeChangelogEntries = nextList;
      }
    } catch (error) {
      if (error && error.name === 'AbortError') return;
      if (requestId !== this._homeEntryRequestId) return;
      this.homeChangelogEntryError = this.t('home.changelogError');
    } finally {
      if (requestId === this._homeEntryRequestId) {
        this.homeChangelogEntryLoading = false;
        if (this._homeEntryAbort === controller) this._homeEntryAbort = null;
      }
    }
  },

  retrySelectedHomeEntry() {
    if (this.homeSelectedReleaseKind !== 'history-entry') return;
    const rawId = this.homeSelectedReleaseId.slice('history:'.length);
    void this.ensureHomeHistoryEntryLoaded(rawId, { force: true });
  },

  syncHomeSelectedRelease({ preferIncoming = false, preferCurrent = false } = {}) {
    const ids = this.homeSelectableReleaseIds;
    if (!ids.length) {
      this.homeSelectedReleaseId = '';
      this._abortHomeEntryFetch();
      return;
    }
    if (!preferIncoming && !preferCurrent && this.homeSelectedReleaseId && ids.includes(this.homeSelectedReleaseId)) {
      if (this.homeSelectedReleaseId.startsWith('history:')) {
        void this.ensureHomeHistoryEntryLoaded(this.homeSelectedReleaseId.slice('history:'.length));
      }
      return;
    }
    if (this.updaterHasVisibleUpdate) {
      if (this.updaterPendingEntries.length > 1) {
        this.homeSelectedReleaseId = 'all-incoming';
        this._abortHomeEntryFetch();
        return;
      }
      if (this.updaterPendingEntries.length === 1 && this.updaterPendingEntries[0]?.id) {
        this.homeSelectedReleaseId = 'incoming:' + this.updaterPendingEntries[0].id;
        this._abortHomeEntryFetch();
        return;
      }
      if (this.updaterPendingCommits.length > 0) {
        this.homeSelectedReleaseId = 'incoming-commits';
        this._abortHomeEntryFetch();
        return;
      }
    }
    const fallbackId = this.homeCurrentHistoryReleaseId || ids[0];
    this.homeSelectedReleaseId = fallbackId;
    if (fallbackId.startsWith('history:')) {
      void this.ensureHomeHistoryEntryLoaded(fallbackId.slice('history:'.length));
    }
  },

  selectHomeRelease(id, { scroll = true, scrollRail = false } = {}) {
    if (!id) return;
    const ids = this.homeSelectableReleaseIds;
    if (!ids.includes(id)) return;
    const changed = id !== this.homeSelectedReleaseId;
    this.homeSelectedReleaseId = id;

    if (id.startsWith('history:')) {
      void this.ensureHomeHistoryEntryLoaded(id.slice('history:'.length));
    } else {
      this._abortHomeEntryFetch();
    }

    if (scroll && changed) {
      const scroller = typeof document !== 'undefined' ? document.getElementById('mainContent') : null;
      if (scroller && scroller.scrollTop > 120) {
        const reduced = typeof window !== 'undefined' && typeof window.matchMedia === 'function'
          && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        if (typeof scroller.scrollTo === 'function') {
          scroller.scrollTo({ top: 0, behavior: reduced ? 'auto' : 'smooth' });
        } else {
          scroller.scrollTop = 0;
        }
      }
    }

    if (scrollRail && typeof document !== 'undefined') {
      const scrollTargetIntoView = () => {
        const railScroll = document.getElementById('homeRailScroll');
        if (!railScroll || typeof railScroll.querySelectorAll !== 'function') return;
        const target = Array.from(railScroll.querySelectorAll('.home-rail-item'))
          .find((btn) => btn.dataset && btn.dataset.releaseId === id);
        if (target && typeof target.scrollIntoView === 'function') {
          const reduced = typeof window !== 'undefined' && typeof window.matchMedia === 'function'
            && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
          target.scrollIntoView({ block: 'nearest', behavior: reduced ? 'auto' : 'smooth' });
        }
      };
      if (typeof this.$nextTick === 'function') this.$nextTick(scrollTargetIntoView);
      else scrollTargetIntoView();
    }
  },

  jumpToCurrentHomeRelease() {
    const currentId = this.homeCurrentHistoryReleaseId;
    if (!currentId) return;
    this.selectHomeRelease(currentId, { scroll: true, scrollRail: true });
  },

  formatHomeShortDate(dateStr) {
    if (!dateStr || typeof dateStr !== 'string') return '';
    const trimmed = dateStr.trim();
    const match = trimmed.match(/^(\d{4})-(\d{2}-\d{2})$/);
    if (!match) return trimmed;
    const latestDate = this.homeChangelogEntries[0]?.date || '';
    const latestYear = latestDate.slice(0, 4);
    if (latestYear && match[1] !== latestYear) {
      return `${match[1].slice(2)}-${match[2]}`;
    }
    return match[2];
  },

  async loadHomeChangelog(force = false, { preferCurrent = false } = {}) {
    const locale = this.locale || 'zh-CN';
    if (!force && this.homeChangelogLocale === locale && this.homeChangelogEntries.length > 0) {
      this.syncHomeSelectedRelease({ preferCurrent });
      return;
    }

    if (this._homeChangelogAbort) {
      try { this._homeChangelogAbort.abort(); } catch (_) {}
      this._homeChangelogAbort = null;
    }
    this._abortHomeEntryFetch();

    const requestId = ++this._homeChangelogRequestId;
    const controller = typeof AbortController === 'function' ? new AbortController() : null;
    this._homeChangelogAbort = controller;
    this.homeChangelogLoading = true;
    this.homeChangelogError = '';

    try {
      const currentVer = typeof this.displayVersion === 'function' ? this.displayVersion() : '';
      const params = new URLSearchParams({ locale });
      if (currentVer && currentVer !== '...' && currentVer !== 'dev') {
        params.set('version', currentVer);
      }
      const url = `/api/changelog/index?${params.toString()}`;
      const response = await fetch(
        window.animaUrl(url),
        controller ? { signal: controller.signal } : undefined,
      );
      if (!response.ok) throw new Error('HTTP ' + response.status);
      const body = await response.json();
      if (body.status !== 'success' || !body.data) {
        throw new Error(body.message || this.t('home.changelogError'));
      }
      if (requestId !== this._homeChangelogRequestId) return;
      this.homeChangelogEntries = Array.isArray(body.data.entries) ? body.data.entries : [];
      this.homeChangelogLocale = locale;
      this.homeChangelogEffectiveLocale = body.data.effective_locale || locale;
      this.syncHomeSelectedRelease({ preferCurrent });
    } catch (error) {
      if (error && error.name === 'AbortError') return;
      if (requestId !== this._homeChangelogRequestId) return;
      this.homeChangelogError = this.t('home.changelogError');
    } finally {
      if (requestId === this._homeChangelogRequestId) {
        this.homeChangelogLoading = false;
        if (this._homeChangelogAbort === controller) this._homeChangelogAbort = null;
      }
    }
  },

  isJustUpdatedChangelogEntry(entry) {
    if (!entry || !this.updaterJustUpdatedVersion) return false;
    const target = String(this.updaterJustUpdatedVersion).trim().replace(/^v/i, '');
    const ver = String(entry.version || '').trim().replace(/^v/i, '');
    return !!target && ver === target;
  },

  isCurrentChangelogEntry(entry, index) {
    if (!entry) return false;
    const current = typeof this.displayVersion === 'function' ? this.displayVersion() : '';
    if (current && current !== '...' && current !== 'dev') {
      return String(entry.version || '').trim().replace(/^v/i, '') === String(current).trim().replace(/^v/i, '');
    }
    return index === 0;
  },

  onHomeChangelogClick(event) {
    const img = event && event.target && typeof event.target.closest === 'function'
      ? event.target.closest('img.home-changelog-img')
      : null;
    if (!img) return;
    const src = img.getAttribute('src') || img.src || '';
    if (!src) return;
    this.homeLightboxSrc = src;
    this.homeLightboxAlt = img.getAttribute('alt') || '';
    this.homeLightboxOpen = true;
  },

  closeHomeLightbox() {
    this.homeLightboxOpen = false;
  },

  clearHomeLightbox() {
    if (this.homeLightboxOpen) return;
    this.homeLightboxSrc = '';
    this.homeLightboxAlt = '';
  },
};
