/* ================================================================
   training-core.js — Form lifecycle, profile switching and history
   Composes focused modules into the animaApp Alpine component
   ================================================================ */

window.trainingCoreMixin = {
  // ── State ──────────────────────────────────────────────
  form: {},
  formDefaults: {},
  formHistory: [],
  formHistoryIdx: -1,
  _activeTrainType: '',

  _trainTypePanel: null,
  _profileWatcherSetupHandle: null,
  _profileWatcherSetupUsesIdle: false,

  _formSaveTimer: null,
  _trainingLocaleRefreshSeq: 0,
  _trainFormFocusedControl: null,
  _trainingLocaleScrollSnapshot: null,
  _trainFormMountedRoute: '',
  _trainFormLocale: '',
  _trainingSessionRoute: '',
  _preserveUnloadedTrainingDrafts: false,
  _sessionEditedProfiles: null,
  _trainTypeSwitchFrame: null,
  _trainTypeSwitchCommitFrame: null,
  _pendingTrainType: '',
  lrPreviewOpen: false,
  lrPreviewData: null,
  datasetRepeatDrafts: {},
  datasetRepeatDraftDir: null,
  datasetRepeatApplying: false,
  datasetRepeatLastApplied: null,
  datasetRepeatFailure: null,

  // Training state
  trainingBlocked: false,
  activeTaskId: null,
  systemCapabilities: null,
  _systemCapabilitiesPromise: null,
  _systemCapabilitiesSeq: 0,

  _latestCapabilitiesRequest: null,
  _capabilitiesAppliedSeq: 0,

  async loadSystemCapabilities(force = false) {
    if (!force && this._systemCapabilitiesPromise) return (await this._systemCapabilitiesPromise) || this.systemCapabilities;
    if (!force && this.systemCapabilities) return this.systemCapabilities;
    if (typeof fetch !== 'function') return null;
    const url = window.animaUrl('/api/system/capabilities' + (force ? '?refresh_packages=true' : ''));
    const seq = ++this._systemCapabilitiesSeq;
    const request = (async () => {
      let data;
      try {
        const response = await fetch(url, { signal: globalThis.AbortSignal?.timeout?.(35000) });
        const payload = response.ok ? await response.json() : null;
        data = payload?.capabilities ? payload : payload?.data;
      } catch (_) { /* Keep the last verified snapshot on transient failures. */ }
      const valid = !!(data?.backend && data.capabilities && typeof data.capabilities === 'object' && !Array.isArray(data.capabilities));
      if (seq !== this._systemCapabilitiesSeq) {
        const newer = await this._latestCapabilitiesRequest;
        if (newer) return newer;
        if (valid && (!this.systemCapabilities || seq > this._capabilitiesAppliedSeq)) {
          this.systemCapabilities = data;
          this._capabilitiesAppliedSeq = seq;
          return data;
        }
        return null;
      }
      if (!valid) return null;
      this.systemCapabilities = data;
      this._capabilitiesAppliedSeq = seq;
      return this.systemCapabilities;
    })();
    this._latestCapabilitiesRequest = request;
    this._systemCapabilitiesPromise = request;
    try { return await request; }
    finally { if (seq === this._systemCapabilitiesSeq) this._systemCapabilitiesPromise = null; }
  },

  trainTypes: [
    { v: 'anima-lora', l: 'Anima LoRA', dKey: 'field.model_train_typeHint_anima' },
    { v: 'moss-image-lora', l: 'MOSS-Image LoRA', dKey: 'field.model_train_typeHint_moss' },
    { v: 'sdxl-lora', l: 'SDXL LoRA', dKey: 'field.model_train_typeHint_sdxl' },
    { v: 'krea2-lora', l: 'Krea 2 LoRA', dKey: 'field.model_train_typeHint_krea2' },
  ],
  currentTrainTypeLabel: 'Anima LoRA',

  _watchTrainingState(getter, callback) {
    let active = true;
    // $watch is tied to the app root and doesn't return an unsubscribe handle.
    // Training listeners need to stop when their form/profile is replaced.
    const unwatch = window.Alpine.watch(getter, (value, oldValue) => {
      if (active) callback(value, oldValue);
    });
    return () => {
      if (!active) return;
      // A callback may already be queued separately from its released effect.
      active = false;
      unwatch();
    };
  },

  _effectTrainingState(track, callback) {
    const alpine = window.Alpine;
    if (!alpine || typeof alpine.effect !== 'function' || typeof alpine.release !== 'function') {
      return this._watchTrainingState(track, callback);
    }
    let active = true;
    let first = true;
    const runner = alpine.effect(() => {
      if (!active) return;
      track();
      if (first) {
        first = false;
        return;
      }
      queueMicrotask(() => {
        if (active) callback();
      });
    });
    return () => {
      if (!active) return;
      active = false;
      alpine.release(runner);
    };
  },

  _clearProfileFieldWatchers() {
    this._cancelProfileFieldWatcherSetup();
    this._disposeKreaDitFormatWatcher();
    this._cancelReadonlyDomUpdate();
    ['_showIfWatchers', '_readonlyWatchers'].forEach(key => {
      (this[key] || []).forEach(stop => { if (typeof stop === 'function') stop(); });
      this[key] = [];
    });
  },

  _cancelProfileFieldWatcherSetup() {
    if (this._profileWatcherSetupHandle === null) return;
    if (this._profileWatcherSetupUsesIdle && typeof cancelIdleCallback === 'function') {
      cancelIdleCallback(this._profileWatcherSetupHandle);
    } else {
      clearTimeout(this._profileWatcherSetupHandle);
    }
    this._profileWatcherSetupHandle = null;
    this._profileWatcherSetupUsesIdle = false;
  },

  _scheduleProfileFieldWatchers(trainType) {
    this._cancelProfileFieldWatcherSetup();
    const setup = () => {
      this._profileWatcherSetupHandle = null;
      this._profileWatcherSetupUsesIdle = false;
      if ((this.form.model_train_type || this._activeTrainType) !== trainType) return;
      this.setupShowIfWatchers();
      this.setupReadonlyWatchers();
      this.setupKreaDitFormatWatcher();
    };
    if (typeof requestIdleCallback === 'function') {
      this._profileWatcherSetupUsesIdle = true;
      this._profileWatcherSetupHandle = requestIdleCallback(setup, { timeout: 120 });
    } else {
      this._profileWatcherSetupHandle = setTimeout(setup, 0);
    }
  },

  _trainTypePanelIsReady(trainType) {
    const panel = this._trainTypePanel;
    return !!panel
      && panel.dataset.trainType === trainType
      && panel.getAttribute('data-panel-ready') === '1'
      && panel.dataset.panelLocale === String(this.locale || '');
  },

  _commitTrainTypeSwitch(target) {
    if (target && target !== this.form.model_train_type) {
      this._switchInProgress = true;
      try { this.switchTrainType(target); } finally { this._switchInProgress = false; }
    }
  },

  _scheduleTrainTypeSwitch(value) {
    // Reuse the mounted profile only; other profiles keep data drafts, not effects.
    if (this._trainTypePanelIsReady(value)) {
      this._cancelScheduledTrainTypeSwitch();
      this._commitTrainTypeSwitch(value);
      return;
    }

    this._pendingTrainType = value;
    const formElement = document.getElementById('trainForm');
    if (formElement) {
      formElement.classList.add('train-type-switching');
      formElement.setAttribute('aria-busy', 'true');
    }
    if (this._trainTypeSwitchFrame !== null || this._trainTypeSwitchCommitFrame !== null) return;

    const raf = typeof requestAnimationFrame === 'function'
      ? requestAnimationFrame
      : callback => setTimeout(callback, 0);
    // 两帧分离：第一帧先让下拉关闭和旧表单淡出完成绘制；第二帧才执行
    // 较重的 DOM/Alpine 重建，避免点击事件本身长时间无响应。
    this._trainTypeSwitchFrame = raf(() => {
      this._trainTypeSwitchFrame = null;
      this._trainTypeSwitchCommitFrame = raf(() => {
        this._trainTypeSwitchCommitFrame = null;
        const target = this._pendingTrainType;
        this._pendingTrainType = '';
        this._commitTrainTypeSwitch(target);
        raf(() => {
          const currentForm = document.getElementById('trainForm');
          if (currentForm) {
            currentForm.classList.remove('train-type-switching');
            currentForm.removeAttribute('aria-busy');
          }
        });
      });
    });
  },

  _cancelScheduledTrainTypeSwitch() {
    const cancel = typeof cancelAnimationFrame === 'function'
      ? cancelAnimationFrame
      : clearTimeout;
    if (this._trainTypeSwitchFrame !== null) cancel(this._trainTypeSwitchFrame);
    if (this._trainTypeSwitchCommitFrame !== null) cancel(this._trainTypeSwitchCommitFrame);
    this._trainTypeSwitchFrame = null;
    this._trainTypeSwitchCommitFrame = null;
    this._pendingTrainType = '';
    const formElement = document.getElementById('trainForm');
    if (formElement) {
      formElement.classList.remove('train-type-switching');
      formElement.removeAttribute('aria-busy');
    }
  },

  _setupTrainTypeWatcher() {
    this._trainTypeWatcher?.();
    this._trainTypeWatcher = this._watchTrainingState(() => this.form.model_train_type, (newVal, oldVal) => {
      if (newVal !== oldVal && newVal !== this._activeTrainType && !this._switchInProgress) {
        this._switchInProgress = true;
        try { this.switchTrainType(newVal); } finally { this._switchInProgress = false; }
      }
    });
  },

  switchTrainType(v) {
    this._invalidateTrainingPickers();
    const tt = this.trainTypes.find(t => t.v === v);
    this.currentTrainTypeLabel = tt ? tt.l : '';

    // 旧类型的字段 watcher 若留到 form 整体替换之后再释放，会先针对新对象
    // 执行一轮旧规则（显隐扫描、只读刷新、自动值联动），造成重复渲染。
    this._clearProfileFieldWatchers();
    if (v !== this._activeTrainType) {
      this._destroyTrainTypePanel();
      this._clearLycorisPanel?.();
      clearTimeout(this._stepEstimateTimer);
      this._stepEstimateTimer = null;
      this._stepEstimateRequestSeq += 1;
      this._stepEstimateSignature = '';
      this.stepEstimate = null;
      this.stepEstimateError = null;
      this.stepEstimateLoading = false;
    }

    // 每个训练类型拥有独立草稿。切出时保存当前类型，第一次切入新类型时从
    // 该类型的 registry 默认值创建；切回来时仅恢复它自己的字段，避免同名
    // 参数（优化器、学习率、保存设置等）跨训练核心相互污染。
    const previousType = this._activeTrainType;
    if (previousType && previousType !== v) {
      this._captureProfileDraft(previousType, { ...this.form, model_train_type: previousType });
      this._captureProfileFieldSources(previousType);
      this._captureProfileLockStash?.(previousType);
    }
    const newDefaults = this._buildFormDefaults(v);
    const nextDraft = this._profileFormDrafts[v] || null;
    this.form = this._profileFormFromDraft(v, newDefaults, nextDraft);
    this._activateProfileFieldSources(v, newDefaults, nextDraft, !!nextDraft);
    this._activateProfileLockStash?.(v);
    if (v === 'krea2-lora') this._applyKrea2ModelDefaults(this.form, newDefaults);
    this._normalizeProfileSelectValues(v, newDefaults);
    this.formDefaults = { ...newDefaults };
    this._activeTrainType = v;

    // Keep the validated MOSS algorithm from its own draft. Krea's module
    // is musubi-specific and must never inherit an sd-scripts selection.
    const targetMod = ['moss-image-lora', 'krea2-lora'].includes(v) ? this.form.network_module : this._defaultNetworkModule(v);
    if (this.form.network_module !== targetMod) this.form.network_module = targetMod;
    this._reconcileTrainingForm?.({ mode: 'init', skipUi: true });
    this._syncKrea2CacheDir();
    this._captureProfileDraft(v, this.form, newDefaults);
    this._persistProfileDrafts();
    this._persistProfileFieldSources();
    this.formHistory = [{ ...this.form }];
    this.formHistoryIdx = 0;

    // Re-render form with new train type
    if (v === 'krea2-lora' && this.subsetWorkbenchOpen) this.closeSubsetWorkbench?.();
    this._refreshTrainingOptionErrors();
    this.renderTrainingForm(v, null);
    this._scheduleProfileFieldWatchers(v);
    this.updateToml();
    // 防御：renderTrainingForm 用 innerHTML 重建了 animaSelect 组件，Alpine 异步初始化。
    // 在下一个 tick 再次确保 network_module 与训练类型一致，防止组件初始化时读到旧值
    // 导致下拉显示已被 Anima 选项分组过滤掉的原始值 networks.lora。
    const switchedForm = this.form;
    this.$nextTick(() => {
      if (this.form !== switchedForm || this.form.model_train_type !== v) return;
      if (this.form.network_module !== targetMod) {
        this.form.network_module = targetMod;
        this.updateToml();
      }
      if (v !== 'krea2-lora') this.initSubsetOrb?.();
    });
  },

  suspendTrainForm(route) {
    if (!route || route !== this._trainFormMountedRoute) return;
    this._cancelKreaDitFormatCheck();

    this._invalidateTrainingPickers();
    this._cancelScheduledTrainTypeSwitch();
    clearTimeout(this._formSaveTimer);
    this._formSaveTimer = null;
    this._captureProfileDraft(this._activeTrainType || this.form.model_train_type, this.form);
    this._persistProfileDrafts(route);
    this._persistProfileFieldSources(route);
    this._persistActiveTrainingForm(route);

    this._saveTrainingScrollPosition?.(route);
    this._cancelTrainingPreflight(true);
    this._cancelPendingPreviewTimers?.();
    this.stopSectionScroll();
    this.disposeSubsetOrb?.();
    if (this.subsetWorkbenchOpen) this.closeSubsetWorkbench?.();
    if (this.timestepPreviewOpen) this.closeTimestepPreview?.();
  },

  _cancelPendingPreviewTimers() {
    this.cancelShapeEstimate?.();
    if (this._tomlDebounceTimer) { clearTimeout(this._tomlDebounceTimer); this._tomlDebounceTimer = null; }
    if (this._tomlPreviewIdleHandle !== null && this._tomlPreviewIdleHandle !== undefined) {
      if (typeof window.cancelIdleCallback === 'function') window.cancelIdleCallback(this._tomlPreviewIdleHandle);
      this._tomlPreviewIdleHandle = null;
    }
  },

  _disposeTrainForm() {
    this._invalidateTrainingPickers();
    this._disposeKreaDitFormatWatcher();
    this._cancelScheduledTrainTypeSwitch();
    this._cancelProfileFieldWatcherSetup();
    this._cancelReadonlyDomUpdate();
    clearTimeout(this._formSaveTimer);
    this._formSaveTimer = null;
    if (this._trainFormMountedRoute) {
      this._captureProfileDraft(this._activeTrainType || this.form.model_train_type, this.form);
      this._persistProfileDrafts(this._trainFormMountedRoute);
      this._persistProfileFieldSources(this._trainFormMountedRoute);
      this._persistActiveTrainingForm(this._trainFormMountedRoute);
    }

    const dispose = (key) => {
      if (typeof this[key] === 'function') this[key]();
      this[key] = null;
    };
    dispose('_formWatcher');
    dispose('_trainTypeWatcher');
    ['_showIfWatchers', '_readonlyWatchers'].forEach(key => {
      (this[key] || []).forEach(stop => { if (typeof stop === 'function') stop(); });
      this[key] = [];
    });
    this._cancelTrainingPreflight();
    this._cancelPendingPreviewTimers?.();
    clearTimeout(this._conditionalMotionTimer);
    this._conditionalMotionTimer = null;
    this._conditionalMotionQueue = null;
    this._conditionalMotionEpoch += 1;
    this.stopSectionScroll();
    this.disposeSubsetOrb?.();
    if (this.subsetWorkbenchOpen) this.closeSubsetWorkbench?.();

    this._destroyTrainTypePanel();
    this._clearLycorisPanel?.();
    const container = document.getElementById('trainFormContent');
    if (container) container.replaceChildren();
    this.sectionNavList = [];
    this.activeSection = '';
    this._trainFormMountedRoute = '';
    this._trainFormLocale = '';
    this._trainFormFocusedControl = null;
    this._trainingLocaleScrollSnapshot = null;
    this._trainingLocaleRefreshSeq += 1;
  },

  _syncTomlPreviewImmediate() {
    const syncToml = () => this.updateToml?.({ immediate: true });
    if (typeof queueMicrotask === 'function') queueMicrotask(syncToml);
    else this.$nextTick?.(syncToml);
  },

  _resumeTrainForm(route) {
    const container = document.getElementById('trainFormContent');
    if (!container || !container.childElementCount) return false;
    if (this._trainFormMountedRoute !== route) return false;
    if (this._trainFormLocale !== this.locale) this.refreshTrainingLocale();

    const activeType = this.form && this.form.model_train_type;
    if (activeType) this._normalizeProfileSelectValues(activeType);

    this.buildSectionNav();
    this.refreshTrainingRealtimeState();
    this.scheduleStepEstimate();
    this.scheduleShapeEstimate?.();
    this.scheduleOutputPathInfo();
    this._syncTomlPreviewImmediate();
    this.scheduleKreaDitFormatCheck();
    this.$nextTick?.(() => this.initSubsetOrb?.());
    if (!this.systemCapabilities && typeof this.loadSystemCapabilities === 'function') {
      this.loadSystemCapabilities().then(caps => {
        if (caps && this._trainFormMountedRoute === route) {
          this._applyLateCapabilityDefaults?.();
          this.updateReadonlyStates?.(true);
        }
      }).catch(() => {});
    }

    return true;
  },

  // ── Training Form ──────────────────────────────────────
  _initializeTrainingFormState(r, sameSession, applyPendingPath = false) {
    const cfg = ROUTE_CONFIG[r] || {};
    const routeTrainType = cfg.trainType || 'anima-lora';

    const savedKey = 'anima-form-' + r;
    let saved = null;
    if (sameSession) {
      // A locale change can rebuild the form; retain this session's edits even
      // when restoring an earlier session was disabled at startup.
      saved = { ...this.form };
    } else {
      this._trainingSessionRoute = r;
      this._preserveUnloadedTrainingDrafts = this.autoLoadHistory === false;
      this._sessionEditedProfiles = new Set();
      if (this._preserveUnloadedTrainingDrafts) {
        this._profileFormDrafts = {};
        this._profileFieldSources = {};
        this._profileLockStashes = {};
        this._profileActiveLockedKeys = {};
      } else {
        try { const raw = localStorage.getItem(savedKey); if (raw) saved = JSON.parse(raw); } catch (e) {}
        this._profileFormDrafts = this._loadProfileDrafts(r);
        this._profileFieldSources = this._loadProfileFieldSources(r);
        this._profileLockStashes = this._loadProfileLockStashes?.(r) || {};
        this._profileActiveLockedKeys = {};
      }
    }
    this._optimizerDrafts = {};

    // Use saved train type if valid, otherwise fall back to route default
    const validTrainTypes = this.trainTypes.map(t => t.v);
    let trainType = routeTrainType;
    if (saved && saved.model_train_type && validTrainTypes.includes(saved.model_train_type)) {
      trainType = saved.model_train_type;
    }

    const defaults = this._buildFormDefaults(trainType);
    const savedProfileDraft = this._profileFormDrafts[trainType] || {};
    const mergedSavedDraft = { ...savedProfileDraft, ...(saved || {}) };
    this.form = this._profileFormFromDraft(
      trainType,
      defaults,
      mergedSavedDraft
    );
    const hasSavedDraft = Object.keys(savedProfileDraft).length > 0 || !!saved;
    this._activateProfileFieldSources(trainType, defaults, mergedSavedDraft, hasSavedDraft);
    this._activateProfileLockStash?.(trainType);
    this._activeTrainType = trainType;
    this._normalizeProfileSelectValues(this.form.model_train_type, defaults);
    if (this.form.model_train_type === 'krea2-lora') {
      this._applyKrea2ModelDefaults(this.form, defaults);
    }
    this.formDefaults = { ...defaults };
    if (applyPendingPath) this.regApplyPendingTrainingPath?.();
    this._reconcileTrainingForm?.({ mode: 'init', skipUi: true });
    this._syncKrea2CacheDir();
    this._captureProfileDraft(this.form.model_train_type, this.form, defaults);
    this.formHistory = [{ ...this.form }];
    this.formHistoryIdx = 0;
    return { trainType, defaults };
  },

  // History reuse can be the first action involving the training form. Load
  // the same state a normal first mount would use, without rendering or saving.
  _ensureTrainingSession(route) {
    if (!route?.startsWith('train-') || this._trainingSessionRoute === route) return;
    this._initializeTrainingFormState(route, false);
  },

  rememberTrainingFocus(control) {
    // Repeated subset rows can disappear independently of the whole panel.
    this._trainFormFocusedControl = new WeakRef(control);
  },

  refreshTrainingLocale() {
    if (!this._trainFormMountedRoute || this._trainFormLocale === this.locale) return;
    const root = document.getElementById('trainFormContent');
    if (!root) return;
    const route = this.currentRoute;
    const scroller = route === this._trainFormMountedRoute ? document.getElementById('mainContent') : null;
    const scrollTop = scroller ? scroller.scrollTop : 0;
    const viewportTop = scroller ? scroller.getBoundingClientRect().top : 0;
    // Keep the visible field in place even if translated hints above it wrap.
    const viewportBottom = scroller ? scroller.getBoundingClientRect().bottom : 0;
    const visible = node => {
      if (node.closest('.field-hidden') || !node.getClientRects().length) return false;
      if (node.closest('.card-collapsed') && !node.matches('.card-header')) return false;
      const rect = node.getBoundingClientRect();
      return rect.height > 0 && rect.bottom > viewportTop + 16 && rect.top < viewportBottom;
    };
    const focused = this._trainFormFocusedControl?.deref();
    const anchor = scroller && scrollTop > 0
      ? (focused && root.contains(focused) && visible(focused) ? focused
        : Array.from(root.querySelectorAll('[data-field-row], .card-header')).find(visible))
      : null;
    // Consecutive changes before Alpine settles share the original position.
    const snapshot = this._trainingLocaleScrollSnapshot?.route === route
      ? this._trainingLocaleScrollSnapshot
      : { route, scroller, scrollTop, anchor, top: anchor ? anchor.getBoundingClientRect().top : 0 };
    this._trainingLocaleScrollSnapshot = snapshot;
    const seq = ++this._trainingLocaleRefreshSeq;
    this._refreshTrainingText(root);
    const lycoris = document.getElementById('lycorisConfigContent');
    if (lycoris) this._refreshTrainingText(lycoris);
    const sections = this._allSections();
    this.sectionNavList = this.sectionNavList.map(item => {
      const section = sections.find(section => section.key === item.key);
      return section ? { ...item, title: this.t(section.titleKey) } : item;
    });
    this._refreshTrainingOptionErrors();
    this._trainFormLocale = this.locale;
    if (this._trainTypePanel) this._trainTypePanel.dataset.panelLocale = String(this.locale);
    this.$nextTick(() => {
      if (seq !== this._trainingLocaleRefreshSeq) return;
      this._trainingLocaleScrollSnapshot = null;
      if (this.currentRoute !== route) return;
      if (snapshot.scroller) {
        const { scroller, anchor } = snapshot;
        scroller.scrollTop = anchor && anchor.isConnected
          ? scroller.scrollTop + anchor.getBoundingClientRect().top - snapshot.top
          : snapshot.scrollTop;
        this._updateActiveSection();
        this.positionSectionRail();
      }
    });
  },

  buildTrainForm() {
    const r = this.currentRoute;
    if (this._resumeTrainForm(r)) { this.regApplyPendingTrainingPath?.(); return; }
    const sameSession = this._trainingSessionRoute === r;
    if (this._trainFormMountedRoute) this._disposeTrainForm();
    const { trainType, defaults } = this._initializeTrainingFormState(r, sameSession, true);
    this._persistProfileDrafts(r);
    this._persistProfileFieldSources(r);

    const tt = this.trainTypes.find(t => t.v === this.form.model_train_type);
    this.currentTrainTypeLabel = tt ? tt.l : '';

    // 分组导航只依赖训练类型（_allSections → getVisibleSections），
    // 先于重量级表单渲染构建，让快速导航随页面进入动画立即可见；
    // 渲染完成后 renderTrainingForm 会再次调用以同步折叠态。
    this.buildSectionNav();

    this.renderTrainingForm(trainType, null);
    this._trainFormMountedRoute = r;
    this._trainFormLocale = this.locale;
    this.setupShowIfWatchers();
    this.setupReadonlyWatchers();
    this.setupKreaDitFormatWatcher();
    this._refreshTrainingOptionErrors?.();
    this._captureProfileDraft(this.form.model_train_type, this.form, defaults);
    this._persistProfileDrafts(r);
    this._persistProfileFieldSources(r);
    const self = this;

    if (self._formWatcher) {
      self._formWatcher();
      self._formWatcher = null;
    }
    // Keep in sync with preflight.js _trainingDatasetPayload + _stepEstimatePayload.
    const stepEstimateKeys = [
      'model_train_type', 'train_data_dir', 'caption_extension', 'enable_reg_data', 'reg_data_dir',
      'dataset_cache_dir', 'resolution', 'enable_bucket', 'bucket_no_upscale', 'min_bucket_reso',
      'max_bucket_reso', 'bucket_reso_steps', 'krea_num_repeats',
      'train_batch_size', 'gradient_accumulation_steps', 'krea_training_duration_mode',
      'max_train_epochs', 'max_train_steps', 'gpu_ids',
    ];
    const formStops = [
      self._effectTrainingState(() => {
        const f = self.form;
        if (f && typeof f === 'object') {
          for (const k in f) {
            const val = f[k];
            if (Array.isArray(val)) {
              for (let i = 0; i < val.length; i++) void val[i];
            }
          }
        }
      }, () => {
        clearTimeout(self._formSaveTimer);
        self._formSaveTimer = setTimeout(() => {
          self._formSaveTimer = null;
          self._captureProfileDraft(self._activeTrainType || self.form.model_train_type, self.form);
          self._persistProfileDrafts(r);
          self._persistProfileFieldSources(r);
          self._persistActiveTrainingForm(r);
        }, 1000);
      }),
      self._effectTrainingState(() => {
        const f = self.form;
        if (f) void f.output_dir;
      }, () => {
        self.scheduleOutputPathInfo();
      }),
      self._effectTrainingState(() => {
        const f = self.form;
        if (!f) return;
        for (const key of stepEstimateKeys) {
          const val = f[key];
          if (Array.isArray(val)) {
            for (let i = 0; i < val.length; i++) void val[i];
          }
        }
      }, () => {
        self.scheduleStepEstimate();
      }),
      self._effectTrainingState(() => {
        const f = self.form;
        if (!f) return;
        const profile = f.model_train_type || 'anima-lora';
        const keys = typeof self._shapeEstimateWatchKeys === 'function'
          ? self._shapeEstimateWatchKeys(profile)
          : ['model_train_type'];
        for (const key of keys) void f[key];
      }, () => {
        self.scheduleShapeEstimate();
      }),
    ];
    self._formWatcher = () => {
      formStops.forEach(stop => stop());
    };
    self.scheduleShapeEstimate();

    self._setupTrainTypeWatcher();

    // Synchronize the form once from the shared realtime snapshot.
    this.refreshTrainingRealtimeState();
    this.scheduleOutputPathInfo();

    // 非阻塞静默刷新可管理扩展的环境状态，
    // 供 renderField 联动提示调用；不 await，不阻塞表单首屏。
    const syncReadonlyIfMounted = () => {
      if (this._trainFormMountedRoute === r) this.updateReadonlyStates?.(true);
    };
    this.xfRefresh(true).then(syncReadonlyIfMounted).catch(() => {});
    if (typeof this.faRefresh === 'function') this.faRefresh(true).then(syncReadonlyIfMounted).catch(() => {});
    if (typeof this.tritonRefresh === 'function') this.tritonRefresh(true).then(syncReadonlyIfMounted).catch(() => {});
    if (!this.systemCapabilities && typeof this.loadSystemCapabilities === 'function') {
      this.loadSystemCapabilities().then(caps => {
        if (caps && this._trainFormMountedRoute === r) {
          this._applyLateCapabilityDefaults?.();
          this.updateReadonlyStates?.(true);
        }
      }).catch(() => {});
    }

    this.scheduleStepEstimate();
    this._syncTomlPreviewImmediate();
    this._restoreTrainingScrollPosition?.(r, trainType);
    this.$nextTick?.(() => this.initSubsetOrb?.());
  },

  _mutateTrainingPanels(callback) {
    const alpine = window.Alpine;
    if (alpine && typeof alpine.mutateDom === 'function') {
      alpine.mutateDom(callback);
    } else {
      callback();
    }
  },

  _destroyTrainTypePanel() {
    const panel = this._trainTypePanel;
    if (!panel) return;
    this._releaseTrainingControlReferences(panel);
    const alpine = window.Alpine;
    this._mutateTrainingPanels(() => {
      if (alpine && typeof alpine.destroyTree === 'function') alpine.destroyTree(panel);
      panel.remove();
    });
    this._trainTypePanel = null;
  },

  _activateTrainTypePanel(root, trainType) {
    let panel = this._trainTypePanel;
    if (panel && panel.dataset.trainType !== trainType) {
      this._destroyTrainTypePanel();
      panel = null;
    }
    if (!panel) {
      panel = document.createElement('div');
      panel.className = 'train-type-panel';
      panel.dataset.trainType = trainType;
      this._trainTypePanel = panel;
    }
    this._mutateTrainingPanels(() => {
      if (panel.parentElement !== root) root.appendChild(panel);
    });
    return panel;
  },

  renderTrainingForm(trainType, targetId) {
    const root = document.getElementById(targetId || 'trainFormContent');
    if (!root) return;
    const activeType = trainType || this.form.model_train_type || 'anima-lora';
    const container = targetId ? root : this._activateTrainTypePanel(root, activeType);

    if (!targetId && this._trainTypePanelIsReady(activeType)) {
      this._nestLevelCache = null;
      this.buildSectionNav();
      this._syncAllConditionalFields();
      return;
    }
    const sections = window.getVisibleSections(activeType);
    // 失效嵌套层级缓存（字段集随训练类型变化）
    this._nestLevelCache = null;
    this._initCollapseState(sections);
    let html = '';
      sections.forEach(section => {
      const visibleFields = section.fields.filter(f => !f.hidden);
      const allFields = this._orderFieldsByDependencies(visibleFields);

      html += `<div class="card" data-section="${section.key}" :class="{ 'card-collapsed': _sectionCollapsed['${section.key}'] }">`;
      const bodyId = `training-section-${activeType}-${section.key}`;
      html += `<button type="button" class="card-header" @click="toggleSection('${section.key}')" :aria-expanded="String(!_sectionCollapsed['${section.key}'])" aria-controls="${bodyId}">`;
      html += `<svg class="card-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="m6 9 6 6 6-6"/></svg>`;
      html += this.trainingText(section.titleKey);
      html += `</button>`;
      html += `<div id="${bodyId}" class="card-body" :inert="_sectionCollapsed['${section.key}']" :aria-hidden="_sectionCollapsed['${section.key}'] ? 'true' : null">`;
      if (section.key === 'training' && !targetId) html += this.renderStepEstimatePanel();

      // 按 FIELDS 顺序渲染字段：条件子项由 show_if 挂到触发字段下做层级缩进，不引入分组盒子。
      allFields.forEach(f => {
        html += this.renderField(f);
        if (f.key === 'network_module') {
          html += this._renderLycorisConfigRow();
        }
      });

      html += `</div></div>`;
    });
    this._replaceTrainingFormHtml(container, html);
    if (!targetId) {
      container.setAttribute('data-panel-ready', '1');
      container.dataset.panelLocale = String(this.locale || '');
    }
    // 构建右侧分组导航指示器（#1）并绑定滚动高亮
    this.buildSectionNav();
    // 整张表单刚重建时一次性同步全部条件字段。旧实现按每个条件 key
    // 重复扫描 DOM、重算计数和生成 TOML，训练类型切换时会产生明显卡顿。
    this._syncAllConditionalFields();
  },

  _openManagedModal(stateKey, afterOpen) {
    this[stateKey] = true;
    this.$nextTick(() => {
      if (typeof afterOpen === 'function') afterOpen();
    });
  },

  _closeManagedModal(stateKey) {
    this[stateKey] = false;
  },

  _replaceTrainingFormHtml(container, html) {
    this._releaseTrainingControlReferences(container);
    // 主表单和 LyCORIS 面板独立重建，各自释放旧行及其条件索引。
    delete container._conditionalRows;
    const alpine = window.Alpine;
    if (!alpine || typeof alpine.mutateDom !== 'function'
        || typeof alpine.destroyTree !== 'function' || typeof alpine.initTree !== 'function') {
      container.innerHTML = html;
      return;
    }

    // 直接 innerHTML 会让旧表单的 Alpine effects、全局事件和节点引用滞留，
    // 连续切换时 detached DOM 快速累积。先逐棵销毁，再在暂停 MutationObserver
    // 的受控更新中插入并手动初始化新树。
    alpine.mutateDom(() => {
      Array.from(container.children).forEach(child => alpine.destroyTree(child));
      container.innerHTML = html;
      Array.from(container.children).forEach(child => alpine.initTree(child));
    });
  },

  _releaseTrainingControlReferences(container) {
    const focused = this._trainFormFocusedControl?.deref();
    if (!focused || !focused.isConnected || container.contains(focused)) {
      this._trainFormFocusedControl = null;
    }
    const anchor = this._trainingLocaleScrollSnapshot?.anchor;
    if (anchor && (!anchor.isConnected || container.contains(anchor))) {
      this._trainingLocaleScrollSnapshot = null;
      this._trainingLocaleRefreshSeq += 1;
    }
  },

  _allSections() {
    return window.getVisibleSections(this.form.model_train_type || 'anima-lora');
  },

  _fieldControlKeys(key) {
    const toggleKey = this._fieldDefinition(key)?.toggleKey;
    return toggleKey ? [key, toggleKey] : [key];
  },

  _findTrainingUndo(readValue, inScope = () => true) {
    const current = JSON.stringify(readValue(this.form));
    for (let i = this.formHistoryIdx - 1; i >= 0; i--) {
      const snapshot = this.formHistory[i];
      if (!inScope(snapshot)) continue;
      const value = readValue(snapshot);
      if (JSON.stringify(value) === current) continue;
      return { index: i, value, snapshot };
    }
    return null;
  },

  _takeTrainingUndo(readValue, replaceValue, inScope = () => true) {
    const found = this._findTrainingUndo(readValue, inScope);
    if (!found) return null;
    // Consume only this control's changes. Other controls keep their history,
    // and new edits can still append to the current end of the shared list.
    this.formHistory = this.formHistory.map((entry, index) =>
      index > found.index && inScope(entry) ? replaceValue(entry, found.value, found.snapshot) : entry);
    return { value: found.value, snapshot: found.snapshot };
  },

  undoField(key) {
    if (this.formHistoryIdx <= 0) return;
    const keys = this._fieldControlKeys(key);
    const defs = keys.map(fieldKey => this._fieldDefinition?.(fieldKey)).filter(Boolean);
    if (defs.some(field => field.readonly === true || this._fieldReadonlyState?.(field)?.locked)) {
      return;
    }
    const trainType = this.form.model_train_type || this._activeTrainType || 'anima-lora';
    const baseDefaults = this._baseDefaults?.(trainType) || {};
    const inScope = this._undoFieldScope
      ? this._undoFieldScope(keys, defs, baseDefaults)
      : (snapshot => defs.every(field => !this._activeValuedLock?.(field, snapshot)));
    // A toggled input is one control: restore its text and enabled state together.
    const previous = this._findTrainingUndo(
      state => Object.fromEntries(keys.filter(fieldKey => fieldKey in state).map(fieldKey => [fieldKey, state[fieldKey]])),
      inScope,
    );
    // No earlier change remains for this control.
    if (!previous) return;
    keys.forEach(fieldKey => {
      if (!(fieldKey in previous.value)) return;
      const value = previous.value[fieldKey];
      if (fieldKey === 'optimizer_type') this._switchOptimizer(value);
      else {
        this.form[fieldKey] = value;
        this._setFieldSource(fieldKey, 'user');
      }
    });
    if (key !== 'optimizer_type') {
      this._reconcileTrainingForm?.({ mode: 'edit', changedKey: key });
    }
    this._rewriteHistoryAfterFieldUndo?.(previous.index, previous.snapshot, keys, previous.value, inScope, baseDefaults);
    if (key === 'train_data_dir') {
      this._syncKrea2CacheDir();
      this.resetDatasetRepeatDrafts?.();
      this._changeSubsetTimestepDataset(previous.snapshot.subset_timestep_offsets);
    }
    this._persistProfileFieldSources();
    this.updateToml();
    this._refreshTrainingFieldPreviews(key);
  },

  _defaultLrTimescale() {
    const warmup = Number(this.form.lr_warmup_steps) || 0;
    const explicitSteps = this.form.model_train_type === 'krea2-lora' && this.form.krea_training_duration_mode === 'steps';
    const steps = Number(explicitSteps ? this.form.max_train_steps : this.stepEstimate?.total_steps) || 10000;
    const processes = Math.max(1, Number(this.stepEstimate?.gpu_processes)
      || (Array.isArray(this.form.gpu_ids) ? this.form.gpu_ids.length : 1));
    const warmupSteps = warmup > 0 && warmup < 1 ? Math.floor(warmup * steps * processes) : warmup;
    return warmupSteps > 0 ? warmupSteps : 100;
  },

  _syncLrTimescaleDefault(editing = false) {
    const key = 'lr_scheduler_timescale';
    if (!Object.prototype.hasOwnProperty.call(this.form, key)) return;
    const value = this.form[key];
    const source = this._fieldSources?.[key];
    const fallback = this._defaultLrTimescale();
    if (editing) return;
    if (String(value ?? '').trim() !== '' && !['default', 'auto'].includes(source)) return;
    const changed = value !== fallback;
    if (changed) this.form[key] = fallback;
    if (this.formDefaults) this.formDefaults[key] = fallback;
    if (source !== 'default') this._setFieldSource(key, 'default');
    if (changed) {
      if (this.lrPreviewOpen) this.refreshLrPreview();
      this.updateTomlDebounced();
    }
  },

  resetField(key) {
    const keys = this._fieldControlKeys(key);
    const primaryField = this._fieldDefinition?.(key);
    if (primaryField && (primaryField.readonly === true || this._fieldReadonlyState?.(primaryField)?.locked)) {
      return;
    }
    const trainType = this.form.model_train_type || this._activeTrainType || 'anima-lora';
    const baseDefaults = this._baseDefaults(trainType);
    const lockStash = this._ensureActiveLockStash?.(trainType);
    const activeLocks = this._ensureActiveLockedKeys?.(trainType);
    const oldVal = this.form[key];
    let changed = false;
    keys.forEach(fieldKey => {
      if (lockStash) delete lockStash[fieldKey];
      if (activeLocks) delete activeLocks[fieldKey];
      const { value, source } = this._resolveFieldDefault(fieldKey, baseDefaults);
      if (this.form[fieldKey] !== value) changed = true;
      if (fieldKey === 'optimizer_type') {
        if (this.form.optimizer_type !== value) {
          this._switchOptimizer(value, source);
        } else {
          this._setFieldSource(fieldKey, source);
          if (this.formDefaults) this.formDefaults[fieldKey] = value;
        }
      } else {
        this.form[fieldKey] = value;
        this._setFieldSource(fieldKey, source);
        if (this.formDefaults) this.formDefaults[fieldKey] = value;
      }
    });
    if (key !== 'optimizer_type') {
      this._reconcileTrainingForm?.({ mode: 'edit', changedKey: key });
    }
    if (changed) {
      const rawForm = window.Alpine?.raw ? window.Alpine.raw(this.form) : this.form;
      this.pushHistory({ ...rawForm });
      this._runPostEditFieldHooks?.(key, oldVal, this.form[key]);
      this._refreshTrainingFieldPreviews?.(key);
      if (this.formErrors && this.formErrors[key]) this.formErrors[key] = null;
    }
    this._persistProfileFieldSources();
    if (typeof this.queueTomlPreviewChange === 'function') this.queueTomlPreviewChange(key);
    if (typeof this.updateToml === 'function') this.updateToml();
  },

  resetAllParams() {
    const typeLabel = this.currentTrainTypeLabel || this.form.model_train_type || '';
    this.openConfirm({
      title: this.t('common.resetAllConfirmTitle'),
      message: this.t('common.resetAllConfirmMessage').replace('{type}', typeLabel),
      tone: 'warning',
      actionLabel: this.t('common.resetAll'),
      onConfirm: () => this._performResetAllParams(),
    });
  },

  _performResetAllParams() {
    // 始终从当前训练类型的 registry 字段定义重新构建，不复用可能已被
    // 导入配置或参数联动修改过的 formDefaults。
    const currentTrainType = this.form.model_train_type;
    this._markTrainingDraftEdited(currentTrainType);
    this._optimizerDrafts = { ...this._optimizerDrafts, [currentTrainType]: {} };
    this._resetProfileLockStash?.(currentTrainType);
    const profileDefaults = this._buildFormDefaults(currentTrainType);
    this.formDefaults = { ...profileDefaults };
    this.form = { ...profileDefaults, model_train_type: currentTrainType };
    this._replaceProfileFieldSources(currentTrainType, profileDefaults);
    if (currentTrainType === 'krea2-lora') {
      this._applyKrea2ModelDefaults(this.form, profileDefaults);
    }
    this._normalizeProfileSelectValues(currentTrainType, profileDefaults);

    // Adjust network_module based on train type
    const targetNetworkModule = this._defaultNetworkModule(currentTrainType);
    this.form.network_module = targetNetworkModule;
    this._reconcileTrainingForm?.({ mode: 'reset', skipUi: true });
    this._activeTrainType = currentTrainType;
    this._syncKrea2CacheDir();
    this._captureProfileDraft(currentTrainType, this.form, profileDefaults);
    this._persistProfileDrafts();
    this._persistProfileFieldSources();

    this.formHistory = [{ ...this.form }];
    this.formHistoryIdx = 0;
    this.updateToml();
    this.rebuildForm({ skipReconcile: true });

    // Ensure network_module is correct after rebuild
    this.$nextTick(() => {
      this.form.network_module = targetNetworkModule;
      this._captureProfileDraft(currentTrainType, this.form, profileDefaults);
      this._persistProfileDrafts();
      this._persistProfileFieldSources();
      this.updateToml();
    });

    this.toast(this.t('common.allReset'));
  },

  pushHistory(state) {
    this.formHistory = this.formHistory.slice(0, this.formHistoryIdx + 1);
    this.formHistory.push(state);
    if (this.formHistory.length > 50) this.formHistory.shift();
    this.formHistoryIdx = this.formHistory.length - 1;
  },

  rebuildForm({ skipReconcile = false } = {}) {
    const r = this.currentRoute;
    if (!r || !r.startsWith('train-')) return;
    const activeType = this.form.model_train_type || 'anima-lora';
    const profileDefaults = this._baseDefaults(activeType);
    this._normalizeProfileSelectValues(activeType, profileDefaults);
    this._normalizeProfileSelectValues(activeType, profileDefaults, this.formDefaults);
    if (!skipReconcile) {
      this._reconcileTrainingForm?.({ mode: 'init', skipUi: true });
    }
    const cachePathChanged = this._syncKrea2CacheDir();
    this.renderTrainingForm(activeType);
    this.updateReadonlyStates();
    this._refreshTrainingOptionErrors?.();
    if (cachePathChanged) this.updateToml();
  },

  // ── Training status from the global task poll ─────
  refreshTrainingRealtimeState() {
    this.trainingBlocked = !!this.trainingActive;
    if (!this.trainingBlocked) this.activeTaskId = null;
  }
};

window.composeAppMixins(window.trainingCoreMixin, {
  fieldRelations: window.trainingFieldRelations, networkPanel: window.trainingNetworkPanel,
  fieldRenderer: window.trainingFieldRenderer, timestepPreview: window.trainingTimestepPreview,
  conditions: window.trainingConditions, sections: window.trainingSections,
  validation: window.trainingValidation, profiles: window.trainingProfiles,
  preflight: window.trainingPreflight, filePicker: window.trainingFilePicker,
  previewLoras: window.trainingPreviewLoras,
});
