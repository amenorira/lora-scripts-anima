/* Built-in desktop file/folder browser controller & native picker bridge.
 * Depends on file-picker/model.js and file-picker/api.js.
 * Composed into trainingCoreMixin with property descriptors intact.
 */
(() => {
  const _filteredCache = new WeakMap();
  const _selectionCache = new WeakMap();
  const M = () => window.filePickerModel;
  const API = () => window.filePickerApi;

  window.trainingFilePicker = {
    // ── Modal & Scene State ────────────────────────────────
    showFilePickerModalFlag: false,
    _pickerKey: '',
    _pickerRole: '',
    _pickerKind: '',
    _pickerRoot: '',
    _pickerTarget: null,

    // ── Navigation & Listing State ─────────────────────────
    _pickerBrowsePath: '',
    _pickerParentPath: null,
    _pickerBreadcrumbs: [],
    _pickerBackStack: [],
    _pickerForwardStack: [],
    _pickerCurrent: '',
    _pickerSelectedPath: '',
    _pickerFiles: [],
    _pickerDirSummary: null,
    _pickerFilter: '',
    _pickerRecursive: false,
    _pickerShowAll: false,
    _pickerSortBy: 'name',
    _pickerSortAsc: true,
    _pickerShowHistoryRuns: false,

    // ── Sidebar Roots State ────────────────────────────────
    _pickerExternalOpen: false,
    _pickerProjectRoots: [],
    _pickerExternalRoots: [],
    _pickerRootsLoaded: false,
    _pickerSmartStateCount: '',

    // ── Sub-mode State Machine ('idle' | 'editPath' | 'mkdir') ─
    _pickerSubMode: 'idle',
    _pickerPathDraft: '',
    _pickerMkdirName: '',
    _pickerMkdirBusy: false,
    _pickerSuppressOverlayClose: false,

    // ── Async Status & Race Guards ─────────────────────────
    _pickerLoading: false,
    _pickerStatsLoading: false,
    _pickerError: '',
    _pickerRequestSeq: 0,
    _pickerStatsSeq: 0,
    _pickerMkdirSeq: 0,
    _nativePickerRequestSeq: 0,
    pickerRefreshFeedback: false,
    _pickerRefreshFeedbackTimer: null,

    _invalidateTrainingPickers() {
      this._nativePickerRequestSeq++;
      this.closeFilePickerModal();
    },

    // ── Native OS Picker ───────────────────────────────────
    async localFilePicker(key, role, target = null) {
      if (this._nativePickerBusy) return;
      const type = ['file-model', 'file-model-saved', 'file-lora'].includes(role) ? 'model-file' : 'folder';
      const requestSeq = ++this._nativePickerRequestSeq;
      const form = this.form, route = this.currentRoute, profile = form.model_train_type, value = form[key];
      const isCurrent = () => requestSeq === this._nativePickerRequestSeq
        && this.form === form && this.currentRoute === route
        && this.form.model_train_type === profile
        && (target ? target.isCurrent() : this.form[key] === value);
      return this.pickNativePath(type, isCurrent, path => target ? target.setValue(path) : this.setField(key, path));
    },

    // ── Open / Close / Refresh ─────────────────────────────
    builtinFilePicker(key, role, target = null) {
      const m = M();
      const kind = m.resolveKind(key, role);
      const mode = m.getMode(kind);

      this._pickerRole = role;
      this._pickerTarget = target;
      this._pickerKey = key;
      this._pickerKind = kind;
      this._pickerRoot = mode.root;
      this._pickerFilter = '';
      this._pickerRecursive = false;
      this._pickerShowAll = false;
      this._pickerSortBy = kind === 'state-dir' ? 'mtime' : 'name';
      this._pickerSortAsc = kind !== 'state-dir';
      this._pickerShowHistoryRuns = false;
      this._pickerExternalOpen = false;
      this._pickerBackStack = [];
      this._pickerForwardStack = [];
      this._pickerFiles = [];
      this._pickerDirSummary = null;
      this._pickerSelectedPath = '';
      this._pickerError = '';
      this._pickerResetSubMode();

      const rawCur = this._pickerFieldRawPath();
      this._pickerCurrent = m.normalizePath(rawCur);
      this._pickerBrowsePath = m.initialBrowsePath(kind, rawCur);
      this._pickerBreadcrumbs = m.defaultBreadcrumbs(this._pickerBrowsePath, this.t('common.pickerSmartStates'));
      this._pickerParentPath = null;

      this.showFilePickerModalFlag = true;
      return this._refreshPickerList({ opening: true });
    },

    closeFilePickerModal() {
      this._pickerRequestSeq++;
      this._pickerStatsSeq++;
      this._pickerLoading = false;
      this._pickerStatsLoading = false;
      this.showFilePickerModalFlag = false;
      this._pickerTarget = null;
      this._pickerResetSubMode();
      if (this._pickerRefreshFeedbackTimer != null && typeof clearTimeout === 'function') {
        clearTimeout(this._pickerRefreshFeedbackTimer);
      }
      this._pickerRefreshFeedbackTimer = null;
      this.pickerRefreshFeedback = false;
    },

    refreshFilePicker() {
      if (!this.showFilePickerModalFlag || !this._pickerKind || this._pickerLoading || this._pickerMkdirBusy) return;
      this._showRefreshFeedback?.('picker');
      return this._refreshPickerList();
    },

    retryFilePicker() {
      if (this.showFilePickerModalFlag && this._pickerKind) return this._refreshPickerList();
    },

    _pickerResetSubMode() {
      this._pickerMkdirSeq++;
      this._pickerSubMode = 'idle';
      this._pickerPathDraft = '';
      this._pickerMkdirName = '';
      this._pickerMkdirBusy = false;
      this._pickerSuppressOverlayClose = false;
    },

    // ── Mode & Predicate Helpers ───────────────────────────
    _pickerMode(kind = this._pickerKind) { return M().getMode(kind); },
    _pickerIsDirKind(kind = this._pickerKind) { return this._pickerMode(kind).isDir; },
    pickerShowsDatasetStats() { return this._pickerMode().datasetStats; },
    pickerIsTrainingOutputDir() { return this._pickerKind === 'output-dir' && !this._pickerTarget; },
    pickerCanMkdir() { return this._pickerMode().canMkdir && !this._pickerError; },
    pickerSplitPath(path) { return M().splitPath(path); },
    pickerIsImageFile(f) { return M().isImageFile(f); },
    pickerCaptionPct(f) { return M().captionPct(f); },
    pickerStateProgressText(f) { return M().stateProgressText(f); },
    pickerHighlightName(name) { return M().highlightName(name, this._pickerFilter); },
    _pickerFormatDate(ts) { return M().formatDate(ts); },

    _pickerFieldRawPath() {
      return String(this._pickerTarget ? this._pickerTarget.getValue() : (this.form ? this.form[this._pickerKey] : '') || '').trim();
    },

    pickerIsCurrent(f) {
      return !!this._pickerCurrent && M().normalizePath(f && f.path) === this._pickerCurrent;
    },

    pickerShowCurrentBadge(f) {
      return this._pickerKind !== 'output-dir' && this.pickerIsCurrent(f);
    },

    pickerIsSelected(f) {
      return !!this._pickerSelectedPath && !!f && M().normalizePath(f.path) === M().normalizePath(this._pickerSelectedPath);
    },

    pickerIsSelectable(f) {
      return !!f && (!this._pickerIsDirKind() || f.type === 'dir');
    },

    // 只读派生索引（与可见有序条目保持严格同步，供单测断言与键盘导航共用）
    get _pickerIndex() {
      if (!this._pickerSelectedPath) return -1;
      const norm = M().normalizePath(this._pickerSelectedPath);
      return this._pickerVisibleOrderedEntries().findIndex(f => M().normalizePath(f.path) === norm);
    },

    // ── Sidebar Roots ──────────────────────────────────────
    async _pickerLoadRoots() {
      if (this._pickerRootsLoaded) return;
      const data = await API().fetchRoots();
      if (data) this._applyPickerRoots(data);
    },

    _applyPickerRoots(data) {
      this._pickerProjectRoots = Array.isArray(data.project_roots) ? data.project_roots : [];
      this._pickerExternalRoots = Array.isArray(data.external_roots) ? data.external_roots : [];
      this._pickerRootsLoaded = true;
    },

    pickerSidebarRoots() {
      const byKey = new Map((this._pickerProjectRoots || []).map(r => [r.key, r]));
      return this._pickerMode().sidebarRoots.map(key => {
        if (key === '__SMART_STATES__') {
          return {
            id: '__SMART_STATES__', label: this.t('common.pickerSmartStates'),
            path: '__SMART_STATES__', realPath: '', smart: true, count: this._pickerSmartStateCount || '',
          };
        }
        const info = byKey.get(key);
        const path = info ? info.path : './' + key;
        return { id: path, label: key, path, realPath: info ? info.real_path : '', smart: false, count: '' };
      });
    },

    pickerIsSideRootActive(rootId) {
      if (rootId === '__SMART_STATES__') return this._pickerBrowsePath === '__SMART_STATES__';
      return M().normalizePath(this._pickerBrowsePath) === M().normalizePath(rootId);
    },

    pickerIsExternalActive(extPath) {
      const ext = M().normalizePath(extPath).toLowerCase();
      return !!ext && M().matchExternalRoot(this._pickerBrowsePath, this._pickerExternalRoots) === ext;
    },

    // ── Filtering, Sorting & Grouping ──────────────────────
    get filteredPickerFiles() {
      const filter = (this._pickerFilter || '').trim().toLowerCase();
      const list = Array.isArray(this._pickerFiles) ? this._pickerFiles : [];
      const sortBy = this._pickerSortBy || 'name';
      const sortAsc = !!this._pickerSortAsc;
      const isFlat = this._pickerRecursive || this._pickerBrowsePath === '__SMART_STATES__';
      const isDataset = this.pickerShowsDatasetStats();
      const hasBrowsePath = !!this._pickerBrowsePath;

      const cache = _filteredCache.get(this);
      if (
        cache && cache.list === list && cache.filter === filter
        && cache.sortBy === sortBy && cache.sortAsc === sortAsc
        && cache.isFlat === isFlat && cache.isDataset === isDataset
        && cache.hasBrowsePath === hasBrowsePath
      ) {
        return cache.result;
      }

      const result = M().filterAndSort(list, { filter, sortBy, sortAsc, isFlat, isDataset, hasBrowsePath });
      _filteredCache.set(this, { list, filter, sortBy, sortAsc, isFlat, isDataset, hasBrowsePath, result });
      return result;
    },

    pickerPrimaryEntries() {
      const all = this.filteredPickerFiles;
      return (this.pickerIsTrainingOutputDir() && !(this._pickerFilter || '').trim())
        ? all.filter(f => !f.is_run_dir)
        : all;
    },

    pickerHistoryEntries() {
      return (this.pickerIsTrainingOutputDir() && !(this._pickerFilter || '').trim())
        ? this.filteredPickerFiles.filter(f => !!f.is_run_dir)
        : [];
    },

    _pickerVisibleOrderedEntries() {
      const primary = this.pickerPrimaryEntries();
      const history = this._pickerShowHistoryRuns ? this.pickerHistoryEntries() : [];
      return [...primary, ...history].filter(f => this.pickerIsSelectable(f));
    },

    pickerToggleSort(col) {
      if (col === 'meta' && !this.pickerMetaColumnTitle()) return;
      if (this._pickerSortBy === col) this._pickerSortAsc = !this._pickerSortAsc;
      else {
        this._pickerSortBy = col;
        this._pickerSortAsc = col === 'name';
      }
    },

    // ── Display Text & Selection Summary ───────────────────
    pickerTitle() {
      const label = (this._pickerTarget && this._pickerTarget.label) || this._pickerFieldLabel(this._pickerKey);
      return M().formatTitle(this.t('common.pickerSelect'), label);
    },

    _pickerFieldLabel(key) {
      const trainType = (this.form && this.form.model_train_type) || 'anima-lora';
      const field = this._fieldDefinition ? this._fieldDefinition(key, trainType) : null;
      if (!field || !field.descKey) return key || '';
      const suffix = this._trainingTranslationSuffix ? this._trainingTranslationSuffix(trainType) : '';
      const specific = suffix ? this.t(field.descKey + suffix) : '';
      if (specific && specific !== field.descKey + suffix) return specific;
      return this.t(field.descKey) || key || '';
    },

    pickerExtHint() {
      const exts = this._pickerMode().exts;
      return exts ? exts.join('  ') : '';
    },

    pickerMetaColMode() {
      return this._pickerBrowsePath === '__SMART_STATES__' ? 'wide' : this._pickerMode().metaCol;
    },

    pickerMetaColumnTitle() {
      if (this._pickerBrowsePath === '__SMART_STATES__') return this.t('common.pickerColProgressSize');
      if (this.pickerShowsDatasetStats()) return this.t('common.pickerColDataset');
      if (!this._pickerIsDirKind()) return this.t('common.pickerColSize');
      return '';
    },

    pickerEmptyText() {
      const q = (this._pickerFilter || '').trim();
      return q ? this.t('common.pickerNoMatch').replace('{query}', () => q) : this.t('common.pickerEmptyDirHint');
    },

    pickerSizeText(f) {
      return window.formatBytes(f && (f.size_bytes ?? f.size), { mode: 'compact' });
    },

    pickerSubpathText(f) {
      if (!f) return '';
      if (this._pickerBrowsePath === '__SMART_STATES__' && f.run_name) return String(f.run_name);
      if (this._pickerRecursive && f.rel_dir) return String(f.rel_dir) + '/';
      return '';
    },

    pickerDirContextInfo() {
      if (this._pickerLoading || this._pickerError) return null;
      if (this.pickerIsTrainingOutputDir() && this._pickerBrowsePath !== '__SMART_STATES__') {
        return {
          kind: 'dest-dir',
          isCurrent: !!this._pickerCurrent && M().normalizePath(this._pickerBrowsePath) === this._pickerCurrent,
        };
      }
      if (this.pickerShowsDatasetStats() && this._pickerDirSummary && this._pickerDirSummary.images > 0) {
        const images = this._pickerDirSummary.images;
        const captioned = this._pickerDirSummary.captioned || 0;
        return { kind: 'dataset-leaf', images, captioned, complete: captioned >= images };
      }
      return null;
    },

    pickerEffectiveSelection() {
      const kind = this._pickerKind;
      const isTrainingOutputDir = this.pickerIsTrainingOutputDir();
      const browsePath = this._pickerBrowsePath;
      const root = this._pickerRoot;
      const files = this._pickerFiles;
      const selectedPath = this._pickerSelectedPath;
      const filter = this._pickerFilter;
      const showHistoryRuns = this._pickerShowHistoryRuns;
      const hasError = !!this._pickerError;
      const locale = this.locale || '';

      const c = _selectionCache.get(this);
      if (
        c && c.kind === kind && c.isTrainingOutputDir === isTrainingOutputDir
        && c.browsePath === browsePath && c.root === root && c.files === files
        && c.selectedPath === selectedPath && c.filter === filter
        && c.showHistoryRuns === showHistoryRuns && c.hasError === hasError && c.locale === locale
      ) {
        return c.result;
      }

      const result = M().resolveEffectiveSelection(
        { kind, isTrainingOutputDir, browsePath, root, files, selectedPath, filter, showHistoryRuns, hasError },
        k => this.t(k),
      );
      _selectionCache.set(this, { kind, isTrainingOutputDir, browsePath, root, files, selectedPath, filter, showHistoryRuns, hasError, locale, result });
      return result;
    },

    pickerFooterFacts() {
      const sel = this.pickerEffectiveSelection();
      if (!sel.path) return [];
      if (sel.kind === 'dest-sub' || sel.kind === 'dest-dir') {
        if (sel.isHistoryRun) return [this.t('common.pickerHistoryRunWarn')];
        if (!this.pickerIsTrainingOutputDir()) return [];
        return [this.t('common.pickerOutputTargetPreview').replace('{path}', () => sel.path.replace(/\/+$/, ''))];
      }
      const e = sel.entry;
      if (!e) return [];
      if (e.is_state) {
        const parts = [];
        if (e.run_name) parts.push(String(e.run_name));
        if (e.epoch != null) parts.push(this.t('monitor.sampleEpoch').replace('{n}', e.epoch));
        if (e.step != null) parts.push(this.t('monitor.sampleStep').replace('{n}', e.step));
        const sz = this.pickerSizeText(e);
        if (sz) parts.push(sz);
        return parts;
      }
      if (e.type === 'dir' && typeof e.images === 'number') {
        const parts = [e.images + ' ' + this.t('common.pickerImagesUnit')];
        if (e.images > 0) parts.push((e.captioned || 0) + ' ' + this.t('common.pickerCaptionedUnit'));
        if (e.subsets > 0) parts.push(this.t('common.pickerSubsetsCount').replace('{n}', e.subsets));
        return parts;
      }
      if (e.type !== 'dir') {
        const parts = [];
        const sz = this.pickerSizeText(e);
        if (sz) parts.push(sz);
        if (e.mtime) parts.push(this.t('common.pickerModified') + ' ' + this._pickerFormatDate(e.mtime));
        return parts;
      }
      return [];
    },

    // ── Navigation & Path Bar ──────────────────────────────
    pickerNavigate(targetPath, { record = true, highlightPath = '', manual = false } = {}) {
      if (!targetPath || !this.showFilePickerModalFlag || this._pickerMkdirBusy) return;
      const changed = M().normalizePath(this._pickerBrowsePath) !== M().normalizePath(targetPath);
      if (manual) {
        if (this._pickerLoading) return;
        this._pickerResetSubMode();
        return this._refreshPickerList({ targetPath, recordHistory: record && changed, manual: true });
      }
      if (record && this._pickerBrowsePath && changed) {
        this._pickerBackStack = [...this._pickerBackStack.slice(-29), this._pickerBrowsePath];
        this._pickerForwardStack = [];
      }
      if (changed || highlightPath) {
        this._pickerFilter = '';
        this._pickerRecursive = false;
      }
      this._pickerBrowsePath = targetPath;
      this._pickerSelectedPath = '';
      this._pickerResetSubMode();
      return this._refreshPickerList({ highlightPath });
    },

    pickerGoBack() {
      if (!this._pickerBackStack.length || this._pickerLoading || this._pickerMkdirBusy) return;
      const prev = this._pickerBackStack[this._pickerBackStack.length - 1];
      this._pickerBackStack = this._pickerBackStack.slice(0, -1);
      this._pickerForwardStack = [...this._pickerForwardStack, this._pickerBrowsePath];
      return this.pickerNavigate(prev, { record: false });
    },

    pickerGoForward() {
      if (!this._pickerForwardStack.length || this._pickerLoading || this._pickerMkdirBusy) return;
      const next = this._pickerForwardStack[this._pickerForwardStack.length - 1];
      this._pickerForwardStack = this._pickerForwardStack.slice(0, -1);
      this._pickerBackStack = [...this._pickerBackStack, this._pickerBrowsePath];
      return this.pickerNavigate(next, { record: false });
    },

    pickerGoUp() {
      if (!this._pickerParentPath || this._pickerLoading || this._pickerMkdirBusy) return;
      return this.pickerNavigate(this._pickerParentPath);
    },

    pickerToggleShowAll() {
      if (this._pickerLoading) return;
      this._pickerShowAll = !this._pickerShowAll;
      return this._refreshPickerList();
    },

    pickerSetRecursive(enabled) {
      if (this._pickerLoading) return;
      this._pickerRecursive = !!enabled;
      return this._refreshPickerList();
    },

    pickerStartEditPath() {
      if (this._pickerLoading || this._pickerMkdirBusy) return;
      if (this._pickerSubMode === 'mkdir') this.pickerCloseMkdir();
      this._pickerPathDraft = this._pickerBrowsePath === '__SMART_STATES__' ? './output' : (this._pickerBrowsePath || '');
      this._pickerSubMode = 'editPath';
      this.$nextTick(() => {
        const inp = document.getElementById('pickerPathInput');
        if (inp) {
          inp.focus();
          if (typeof inp.select === 'function') inp.select();
        }
      });
    },

    pickerCancelEditPath() {
      if (this._pickerSubMode !== 'editPath') return;
      this._pickerSubMode = 'idle';
      this.$nextTick(() => this._pickerScrollCrumbsToEnd());
      this._pickerRestoreDialogFocus();
    },

    pickerCommitEditPath() {
      const val = String(this._pickerPathDraft || '').trim();
      this._pickerSubMode = 'idle';
      if (!val) {
        this._pickerRestoreDialogFocus();
        return;
      }
      return this.pickerNavigate(val, { manual: true });
    },

    pickerHandleOverlayMousedown() {
      if (this._pickerSubMode === 'editPath') {
        this._pickerSuppressOverlayClose = true;
        this.pickerCancelEditPath();
      } else if (this._pickerSubMode === 'mkdir') {
        this._pickerSuppressOverlayClose = true;
        if (!this._pickerMkdirBusy) this.pickerCloseMkdir();
      } else {
        this._pickerSuppressOverlayClose = false;
      }
    },

    pickerHandleOverlayClick() {
      if (this._pickerSuppressOverlayClose) {
        this._pickerSuppressOverlayClose = false;
        return;
      }
      this.closeFilePickerModal();
    },

    // ── Inline Create Directory ────────────────────────────
    pickerOpenMkdir() {
      if (!this.pickerCanMkdir() || this._pickerLoading || this._pickerMkdirBusy) return;
      this._pickerSubMode = 'mkdir';
      this._pickerMkdirName = '';
      this.$nextTick(() => document.getElementById('pickerMkdirInput')?.focus());
    },

    pickerCloseMkdir() {
      const wasOpen = this._pickerSubMode === 'mkdir';
      this._pickerMkdirSeq++;
      if (wasOpen) this._pickerSubMode = 'idle';
      this._pickerMkdirName = '';
      this._pickerMkdirBusy = false;
      if (wasOpen && this.showFilePickerModalFlag) this._pickerRestoreDialogFocus();
    },

    async pickerSubmitMkdir() {
      const name = String(this._pickerMkdirName || '').trim();
      if (!name || !this.showFilePickerModalFlag || this._pickerMkdirBusy || !this.pickerCanMkdir()) return;
      const requestSeq = ++this._pickerMkdirSeq;
      this._pickerMkdirBusy = true;
      try {
        const parent = this._pickerBrowsePath || this._pickerRoot || './train';
        const data = await API().createFolder(parent, name, this.t('common.pickerMkdirFailed'));
        if (requestSeq !== this._pickerMkdirSeq) return;
        this._pickerSubMode = 'idle';
        this._pickerMkdirName = '';
        this._pickerFilter = '';
        this._pickerMkdirBusy = false;
        this.toast?.(this.t('common.pickerMkdirDone').replace('{name}', () => data.name || name), 'success');
        if (this._pickerKind === 'output-dir' && data.path) {
          await this.pickerNavigate(data.path);
        } else {
          await this._refreshPickerList({ highlightPath: data.path });
        }
      } catch (e) {
        if (requestSeq === this._pickerMkdirSeq) this.toast?.(e.message || this.t('common.pickerMkdirFailed'), 'error');
      } finally {
        if (requestSeq === this._pickerMkdirSeq) this._pickerMkdirBusy = false;
      }
    },

    // ── Selection & Activation ─────────────────────────────
    pickerSelectRow(f) {
      if (!f || !this.pickerIsSelectable(f)) return;
      this._pickerBlurControlToDialog();
      this._pickerSelectedPath = f.path;
    },

    pickerClearSelectionOnBlank(e) {
      if (e && e.target !== e.currentTarget) return;
      this._pickerSelectedPath = '';
    },

    pickerActivateRow(f) {
      if (!f) return;
      if (f.type === 'dir') return this.pickerNavigate(f.path);
      if (!this._pickerIsDirKind()) this.pickFileFromModal(f);
    },

    pickerConfirmSelection() {
      if (this._pickerLoading || this._pickerError) return;
      const sel = this.pickerEffectiveSelection();
      if (!sel.path) return;
      this.pickFileFromModal({ path: sel.path });
    },

    pickFileFromModal(file) {
      const chosen = file && (file.path || file.name);
      if (!chosen) return;
      if (this._pickerTarget) this._pickerTarget.setValue(chosen);
      else if (typeof this.setField === 'function') this.setField(this._pickerKey, chosen);
      this.closeFilePickerModal();
    },

    // ── Data Fetching & Async Stats ────────────────────────
    _pickerCommitManualTarget(resolvedPath, recordHistory) {
      if (recordHistory && this._pickerBrowsePath && M().normalizePath(this._pickerBrowsePath) !== M().normalizePath(resolvedPath)) {
        this._pickerBackStack = [...this._pickerBackStack.slice(-29), this._pickerBrowsePath];
        this._pickerForwardStack = [];
      }
      this._pickerStatsSeq++;
      this._pickerStatsLoading = false;
      this._pickerFilter = '';
      this._pickerRecursive = false;
      this._pickerSelectedPath = '';
      this._pickerError = '';
      this._pickerBrowsePath = resolvedPath;
    },

    _pickerHandleMissingOnOpen(queryPath) {
      const normCur = M().normalizePath(queryPath);
      const normRoot = M().normalizePath(this._pickerRoot);
      if (normCur !== normRoot) {
        this._pickerBrowsePath = this._pickerRoot;
        this._pickerLoading = false;
        return this._refreshPickerList({ opening: true });
      }
      if (this._pickerKind === 'reg-dir' && normCur !== 'train') {
        this._pickerBrowsePath = './train';
        this._pickerLoading = false;
        return this._refreshPickerList({ opening: false });
      }
      return null;
    },

    _pickerScheduleDirStats() {
      const seen = new Set();
      const paths = [];
      for (const e of [...this.pickerPrimaryEntries(), ...(this._pickerFiles || [])]) {
        if (e.type === 'dir' && typeof e.images !== 'number' && !seen.has(e.path)) {
          seen.add(e.path);
          paths.push(e.path);
        }
      }
      if (paths.length) this._fetchPickerDirStats(paths);
    },

    async _refreshPickerList({ opening = false, highlightPath = '', targetPath = '', recordHistory = false, manual = false } = {}) {
      if (!this.showFilePickerModalFlag || !this._pickerKind) return;
      const m = M();
      const mode = this._pickerMode();
      const queryPath = targetPath || this._pickerBrowsePath || this._pickerRoot || './models';
      const requestSeq = ++this._pickerRequestSeq;
      if (!manual) {
        this._pickerStatsSeq++;
        this._pickerStatsLoading = false;
        this._pickerError = '';
      }
      this._pickerLoading = true;

      if (opening) {
        this.$nextTick(() => {
          if (requestSeq === this._pickerRequestSeq) document.getElementById('pickerFilterInput')?.focus();
        });
      }

      try {
        const isSmartStates = queryPath === '__SMART_STATES__';
        const payload = isSmartStates
          ? await API().fetchSmartStates()
          : await API().fetchDirectory({
              path: queryPath,
              mode: mode.apiMode,
              exts: mode.exts,
              showAll: this._pickerShowAll,
              recursive: manual ? false : this._pickerRecursive,
              includeRoots: !this._pickerRootsLoaded,
            });
        if (requestSeq !== this._pickerRequestSeq || !this.showFilePickerModalFlag) return;

        if (payload.roots && typeof payload.roots === 'object') this._applyPickerRoots(payload.roots);
        else if (isSmartStates && !this._pickerRootsLoaded) this._pickerLoadRoots();

        let entries;
        let usedModernFsApi = false;

        if (isSmartStates) {
          const rawFiles = Array.isArray(payload.files) ? payload.files : (Array.isArray(payload) ? payload : []);
          entries = rawFiles.map(item => ({ ...item, type: 'dir', is_state: true }));
          if (manual) this._pickerCommitManualTarget('__SMART_STATES__', recordHistory);
          this._pickerSmartStateCount = String(entries.length);
          this._pickerParentPath = null;
          this._pickerBreadcrumbs = m.defaultBreadcrumbs('__SMART_STATES__', this.t('common.pickerSmartStates'));
          this._pickerDirSummary = null;
        } else if (Array.isArray(payload.files) && !Array.isArray(payload.entries)) {
          const fallbackType = mode.isDir ? 'dir' : 'file';
          entries = payload.files.map(item => ({ type: item.type || fallbackType, ...item }));
          this._pickerDirSummary = null;
        } else {
          usedModernFsApi = true;
          if (payload.exists === false) {
            if (manual) {
              this.toast?.(this.t('common.pickerPathNotFound').replace('{path}', () => queryPath), 'error');
              this._pickerRestoreDialogFocus();
              return;
            }
            if (opening) {
              const fallback = this._pickerHandleMissingOnOpen(queryPath);
              if (fallback) return fallback;
            }
            this._pickerFiles = [];
            this._pickerDirSummary = null;
            this._pickerSelectedPath = '';
            this._pickerParentPath = payload.parent_path || null;
            this._pickerBreadcrumbs = Array.isArray(payload.breadcrumbs) && payload.breadcrumbs.length
              ? payload.breadcrumbs
              : m.defaultBreadcrumbs(queryPath);
            throw new Error(this.t('common.pickerPathNotFound').replace('{path}', () => queryPath));
          }

          entries = Array.isArray(payload.entries) ? payload.entries : [];
          const resolvedPath = payload.current_path || queryPath;
          if (manual) this._pickerCommitManualTarget(resolvedPath, recordHistory);
          else this._pickerBrowsePath = resolvedPath;

          const backTop = this._pickerBackStack[this._pickerBackStack.length - 1];
          if (backTop && m.normalizePath(backTop) === m.normalizePath(resolvedPath)) {
            this._pickerBackStack = this._pickerBackStack.slice(0, -1);
          }
          this._pickerParentPath = payload.parent_path || null;
          this._pickerBreadcrumbs = Array.isArray(payload.breadcrumbs) && payload.breadcrumbs.length
            ? payload.breadcrumbs
            : m.defaultBreadcrumbs(resolvedPath);
          this._pickerDirSummary = payload.dir_summary || null;
        }

        this._pickerFiles = entries;

        if (opening) {
          this._pickerCurrent = m.normalizePath(this._pickerFieldRawPath());
          if (m.matchExternalRoot(this._pickerBrowsePath, this._pickerExternalRoots)) {
            this._pickerExternalOpen = true;
          }
        }

        const targetHighlight = highlightPath
          ? m.normalizePath(highlightPath)
          : (opening && this._pickerKind !== 'output-dir' ? this._pickerCurrent : '');
        const matched = targetHighlight
          ? this._pickerVisibleOrderedEntries().find(f => m.normalizePath(f.path) === targetHighlight)
          : null;
        if (matched) this._pickerSelectedPath = matched.path;
        else if (!highlightPath) this._pickerSelectedPath = '';

        this.$nextTick(() => {
          if (requestSeq !== this._pickerRequestSeq || typeof document === 'undefined') return;
          this._pickerScrollCrumbsToEnd();
          if (!opening) this._pickerRestoreDialogFocus();
          const active = document.querySelector(opening ? '.picker-row.is-selected, .picker-row.is-current' : '.picker-row.is-selected');
          active?.scrollIntoView({ block: opening ? 'center' : 'nearest' });
        });

        if (usedModernFsApi && mode.datasetStats && !this._pickerRecursive) {
          this._pickerScheduleDirStats();
        }
      } catch (e) {
        if (requestSeq !== this._pickerRequestSeq || !this.showFilePickerModalFlag) return;
        const msg = e.message || this.t('common.fileBrowserFailed');
        if (manual) {
          this.toast?.(msg, 'error');
          this._pickerRestoreDialogFocus();
          return;
        }
        this._pickerError = msg;
        if (this._pickerBrowsePath && this._pickerBrowsePath !== '__SMART_STATES__') {
          const lastCrumb = this._pickerBreadcrumbs[this._pickerBreadcrumbs.length - 1];
          if (!lastCrumb || m.normalizePath(lastCrumb.path) !== m.normalizePath(this._pickerBrowsePath)) {
            this._pickerBreadcrumbs = m.defaultBreadcrumbs(this._pickerBrowsePath);
            this._pickerParentPath = m.parentDirOf(this._pickerBrowsePath) || null;
          }
        }
        this._pickerRestoreDialogFocus();
      } finally {
        if (requestSeq === this._pickerRequestSeq) this._pickerLoading = false;
      }
    },

    async _fetchPickerDirStats(paths) {
      const statsSeq = ++this._pickerStatsSeq;
      const listSeq = this._pickerRequestSeq;
      this._pickerStatsLoading = true;
      try {
        const statsMap = await API().fetchDirStats(paths);
        if (!statsMap || statsSeq !== this._pickerStatsSeq || listSeq !== this._pickerRequestSeq || !this.showFilePickerModalFlag) return;
        this._pickerFiles = (this._pickerFiles || []).map(item => {
          const st = statsMap[item.path];
          return st ? { ...item, images: st.images, captioned: st.captioned, subsets: st.subsets || 0 } : item;
        });
      } catch (_) {
      } finally {
        if (statsSeq === this._pickerStatsSeq) this._pickerStatsLoading = false;
      }
    },

    // ── Focus & Keyboard Shortcuts ─────────────────────────
    _pickerRestoreDialogFocus() {
      if (!this.showFilePickerModalFlag) return;
      this.$nextTick(() => {
        if (!this.showFilePickerModalFlag || typeof document === 'undefined') return;
        const dialog = document.getElementById('pickerModal');
        if (dialog && typeof dialog.contains === 'function' && !dialog.contains(document.activeElement)) {
          const input = document.getElementById('pickerFilterInput');
          if (input && !input.disabled) input.focus();
          else if (typeof dialog.focus === 'function') dialog.focus({ preventScroll: true });
        }
      });
    },

    _pickerBlurControlToDialog() {
      if (typeof document === 'undefined') return;
      const active = document.activeElement;
      if (active && (active.tagName === 'BUTTON' || active.type === 'checkbox')) {
        document.getElementById('pickerModal')?.focus?.({ preventScroll: true });
      }
    },

    _pickerScrollCrumbsToEnd() {
      if (typeof document === 'undefined') return;
      const crumbs = document.querySelector('#pickerModal .picker-crumbs');
      if (crumbs) crumbs.scrollLeft = crumbs.scrollWidth;
    },

    pickerHandleKeydown(e) {
      if (!this.showFilePickerModalFlag || !e) return;
      if (e.isComposing || e.keyCode === 229) return;
      const key = e.key;

      if (this._pickerSubMode === 'editPath') {
        if (key === 'Escape') {
          e.preventDefault();
          e.stopPropagation();
          this.pickerCancelEditPath();
        }
        return;
      }
      if (this._pickerSubMode === 'mkdir') {
        if (key === 'Escape') {
          e.preventDefault();
          e.stopPropagation();
          if (!this._pickerMkdirBusy) this.pickerCloseMkdir();
          return;
        }
        if (e.target && (e.target.id === 'pickerMkdirInput' || (typeof e.target.closest === 'function' && e.target.closest('.is-creating')))) {
          return;
        }
      }

      const tag = e.target && e.target.tagName;
      const inInput = (tag === 'INPUT' && e.target.type !== 'checkbox') || tag === 'TEXTAREA' || tag === 'SELECT';

      if ((e.ctrlKey || e.metaKey) && key && key.toLowerCase() === 'l') {
        e.preventDefault();
        this.pickerStartEditPath();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && key && key.toLowerCase() === 'f') {
        e.preventDefault();
        document.getElementById('pickerFilterInput')?.focus();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && key === 'Enter') {
        e.preventDefault();
        this.pickerConfirmSelection();
        return;
      }
      if (key === 'Escape' && this._pickerFilter && !this._pickerError) {
        e.preventDefault();
        e.stopPropagation();
        this._pickerFilter = '';
        return;
      }
      if (key === 'ArrowDown') { this.pickerMove(1, e); return; }
      if (key === 'ArrowUp') { this.pickerMove(-1, e); return; }
      if (key === 'Enter') { this.pickerConfirm(e); return; }
      if (
        key === 'Backspace'
        && !e.repeat
        && !e.ctrlKey && !e.metaKey && !e.altKey
        && (!inInput || (e.target && e.target.id === 'pickerFilterInput' && !this._pickerFilter))
        && this._pickerParentPath
      ) {
        e.preventDefault();
        this.pickerGoUp();
      }
    },

    pickerMove(delta, e) {
      if (!this.showFilePickerModalFlag || this._pickerLoading || this._pickerError) return;
      const entries = this._pickerVisibleOrderedEntries();
      const n = entries.length;
      if (!n) return;
      if (e) e.preventDefault();
      let i = this._pickerIndex + delta;
      if (i < 0) i = n - 1;
      if (i >= n) i = 0;
      this._pickerBlurControlToDialog();
      this._pickerSelectedPath = entries[i].path;
      this.$nextTick(() => {
        document.querySelector('.picker-row.is-selected')?.scrollIntoView({ block: 'nearest' });
      });
    },

    pickerConfirm(e) {
      if (!this.showFilePickerModalFlag || this._pickerLoading || this._pickerError) return;
      if (e && e.target && (e.target.tagName === 'BUTTON' || e.target.type === 'checkbox')) return;
      const entries = this._pickerVisibleOrderedEntries();
      const curIdx = this._pickerIndex;
      if (curIdx >= 0 && curIdx < entries.length) {
        if (e) e.preventDefault();
        return this.pickerActivateRow(entries[curIdx]);
      }
      if ((this._pickerFilter || '').trim()) {
        if (e) e.preventDefault();
        if (entries.length) return this.pickerActivateRow(entries[0]);
        return;
      }
      if (this._pickerIsDirKind()) {
        if (e) e.preventDefault();
        return this.pickerConfirmSelection();
      }
    },
  };
})();
