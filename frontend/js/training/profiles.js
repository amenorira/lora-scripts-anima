/* Profile defaults, draft persistence and field provenance.
 * Composed into trainingCoreMixin with property descriptors intact.
 */
(() => {
let _baseDefaultsCache = null;

window.trainingProfiles = {
  _profileFormDrafts: {},
  _profileFieldSources: {},
  _fieldSources: {},
  _profileLockStashes: {},
  _lockStash: {},
  _profileActiveLockedKeys: {},
  _activeLockedKeys: {},
  // 构建指定训练类型的字段默认值字典（与 buildTrainForm 共用逻辑）。
  _defaultNetworkModule(trainType) {
    return ({
      'anima-lora': 'networks.lora_anima',
      'moss-image-lora': 'networks.lora_generic',
      'krea2-lora': 'networks.lora_krea2',
    })[trainType] || 'networks.lora';
  },

  _baseDefaults(trainType = this.form?.model_train_type || this._activeTrainType || 'anima-lora') {
    const sectionsRef = window.TRAIN_SECTIONS;
    const capsRef = this.systemCapabilities ?? null;
    const xfRef = this.xfStatus ?? null;
    const tritonRef = this.tritonStatus ?? null;
    const useCache = Boolean(sectionsRef)
      && this._buildFormDefaults === window.trainingProfiles._buildFormDefaults;
    if (useCache && _baseDefaultsCache
        && _baseDefaultsCache.sectionsRef === sectionsRef
        && _baseDefaultsCache.capsRef === capsRef
        && _baseDefaultsCache.xfRef === xfRef
        && _baseDefaultsCache.tritonRef === tritonRef
        && _baseDefaultsCache.map.has(trainType)) {
      return _baseDefaultsCache.map.get(trainType);
    }
    const defaults = this._buildFormDefaults(trainType);
    if (useCache) {
      if (!_baseDefaultsCache
          || _baseDefaultsCache.sectionsRef !== sectionsRef
          || _baseDefaultsCache.capsRef !== capsRef
          || _baseDefaultsCache.xfRef !== xfRef
          || _baseDefaultsCache.tritonRef !== tritonRef) {
        _baseDefaultsCache = { sectionsRef, capsRef, xfRef, tritonRef, map: new Map() };
      }
      _baseDefaultsCache.map.set(trainType, defaults);
    }
    return defaults;
  },

  _buildFormDefaults(trainType) {
    const defaults = {};
    const allSections = window.getVisibleSections(trainType);
    allSections.forEach(s => { s.fields.forEach(f => {
      const hasExplicitDefault = f.default !== undefined && f.default !== null && f.default !== '';
      if (hasExplicitDefault) {
        defaults[f.key] = f.default && typeof f.default === 'object'
          ? (Array.isArray(f.default) ? [...f.default] : { ...f.default })
          : f.default;
      } else if (!f.hidden) {
        if (f.type === 'toggle') defaults[f.key] = false;
        else if (f.type === 'number' || f.type === 'stepper') defaults[f.key] = '';
        else if (f.type === 'select' && f.options && f.options.length) defaults[f.key] = f.options[0].v;
        else defaults[f.key] = '';
      }
    }); });
    defaults.model_train_type = trainType;
    defaults.network_module = this._defaultNetworkModule(trainType);
    this._applyCapabilityDefaults(defaults, trainType);
    return defaults;
  },

  _applyCapabilityDefaults(defaults, trainType) {
    const caps = this.systemCapabilities;
    if (!caps || typeof caps !== 'object') return defaults;
    const backend = String(caps.backend || '').toLowerCase();
    const features = caps.capabilities || {};
    if (trainType === 'sdxl-lora' && this._envComponentState?.('xformers')?.blocked) {
      if (Object.prototype.hasOwnProperty.call(defaults, 'sdpa')) defaults.sdpa = true;
      if (Object.prototype.hasOwnProperty.call(defaults, 'xformers')) defaults.xformers = false;
    }
    if ((backend === 'rocm' || backend === 'cpu') && ['anima-lora', 'moss-image-lora', 'krea2-lora'].includes(trainType)) {
      if (Object.prototype.hasOwnProperty.call(defaults, 'cuda_allow_tf32')) defaults.cuda_allow_tf32 = false;
      if (Object.prototype.hasOwnProperty.call(defaults, 'cuda_cudnn_benchmark')) defaults.cuda_cudnn_benchmark = false;
    }
    if (features.bitsandbytes_8bit?.available === false) {
      const currentOpt = String(defaults.optimizer_type || '').toLowerCase();
      if (currentOpt === 'adamw8bit') {
        defaults.optimizer_type = 'AdamW';
      }
    }
    if (this._envComponentState?.('triton')?.blocked) {
      for (const key of ['compile_backend', 'dynamo_backend']) {
        if (Object.hasOwn(defaults, key) && this._compileUsesInductor(key, defaults)) defaults[key] = 'eager';
      }
    }
    return defaults;
  },

  _defaultFallbackOptimizer() {
    if (this.systemCapabilities?.capabilities?.bitsandbytes_8bit?.available === false) {
      return 'AdamW';
    }
    return 'AdamW8bit';
  },

  _applyLateCapabilityDefaults() {
    const trainType = this.form?.model_train_type || this._activeTrainType;
    if (!trainType || !this.form || !this.formDefaults || !this.systemCapabilities) return false;
    const nextDefaults = this._baseDefaults(trainType);
    const managedKeys = [
      'sdpa', 'xformers', 'cuda_allow_tf32', 'cuda_cudnn_benchmark',
      'optimizer_type', 'compile_backend', 'dynamo_backend',
    ];
    let valueChanged = false;
    let defaultChanged = false;
    let optimizerChanged = false;
    managedKeys.forEach(key => {
      if (!Object.prototype.hasOwnProperty.call(nextDefaults, key)) return;
      const prevDefault = this.formDefaults[key];
      const nextDefault = nextDefaults[key];
      const shouldUpdateValue = this._fieldSources?.[key] === 'default'
        && this.form[key] === prevDefault
        && nextDefault !== this.form[key];
      if (prevDefault !== nextDefault) {
        this.formDefaults[key] = nextDefault;
        defaultChanged = true;
      }
      if (shouldUpdateValue) {
        this.form[key] = nextDefault;
        valueChanged = true;
        if (key === 'optimizer_type') optimizerChanged = true;
      }
    });
    if (!valueChanged && !defaultChanged) return false;
    if (valueChanged) {
      if (optimizerChanged && typeof this._reconcileTrainingForm === 'function') {
        this._reconcileTrainingForm({ mode: 'init', skipUi: true });
      }
      if (Array.isArray(this.formHistory) && this.formHistory.length === 1 && this.formHistoryIdx === 0) {
        this.formHistory = [{ ...this.form }];
      }
      this._captureProfileDraft(trainType, this.form, nextDefaults);
      if (typeof this._persistProfileDrafts === 'function') this._persistProfileDrafts();
      if (typeof this._persistActiveTrainingForm === 'function') this._persistActiveTrainingForm();
      if (optimizerChanged && typeof this.showConditionalFields === 'function') {
        this.showConditionalFields('optimizer_type');
      }
      if (optimizerChanged && typeof this.updateReadonlyStates === 'function') {
        this.updateReadonlyStates(true);
      }
      if (optimizerChanged && typeof this._refreshTrainingOptionErrors === 'function') {
        this._refreshTrainingOptionErrors();
      }
      if (typeof this.updateToml === 'function') this.updateToml();
    } else if (defaultChanged && typeof this.updateReadonlyStates === 'function') {
      this.updateReadonlyStates(true);
    }
    return true;
  },

  _normalizeLegacyLoraMuonForm(source) {
    const normalized = source && typeof source === 'object' && !Array.isArray(source)
      ? { ...source }
      : {};
    if (normalized.optimizer_type !== 'vendor.lora_muon.LoRA_Muon') return normalized;
    const aliases = {
      lora_muon_momentum: 'momentum',
      lora_muon_ns_steps: 'ns_steps',
      lora_muon_inv_sqrt_steps: 'inv_sqrt_steps',
      lora_muon_msign_eps: 'msign_eps',
      lora_muon_inv_sqrt_eps: 'inv_sqrt_eps',
      lora_muon_inv_sqrt_gamma: 'inv_sqrt_gamma',
      lora_muon_gauge_rebalance: 'gauge_rebalance',
      lora_muon_gauge_rebalance_alpha: 'gauge_rebalance_alpha',
      lora_muon_gauge_rebalance_interval: 'gauge_rebalance_interval',
      lora_muon_gauge_power_steps: 'gauge_power_steps',
    };
    Object.entries(aliases).forEach(([legacy, canonical]) => {
      if (!Object.prototype.hasOwnProperty.call(normalized, canonical) &&
          Object.prototype.hasOwnProperty.call(normalized, legacy)) {
        normalized[canonical] = normalized[legacy];
      }
      delete normalized[legacy];
    });
    return normalized;
  },

  _profileDraftStorageKey(route = this.currentRoute) {
    return route && route.startsWith('train-') ? `anima-form-profiles-${route}` : '';
  },

  _profileFieldSourceStorageKey(route = this.currentRoute) {
    return route && route.startsWith('train-')
      ? `anima-form-profile-sources-v1-${route}`
      : '';
  },

  _loadProfileDrafts(route = this.currentRoute) {
    const storageKey = this._profileDraftStorageKey(route);
    if (!storageKey || typeof localStorage === 'undefined') return {};
    try {
      const parsed = JSON.parse(localStorage.getItem(storageKey) || '{}');
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
      const validTypes = new Set(this.trainTypes.map(item => item.v));
      return Object.fromEntries(
        Object.entries(parsed).filter(([key, value]) =>
          validTypes.has(key) && value && typeof value === 'object' && !Array.isArray(value))
      );
    } catch (e) {
      return {};
    }
  },

  _loadProfileFieldSources(route = this.currentRoute) {
    const storageKey = this._profileFieldSourceStorageKey(route);
    if (!storageKey || typeof localStorage === 'undefined') return {};
    try {
      const parsed = JSON.parse(localStorage.getItem(storageKey) || '{}');
      if (!parsed || parsed.version !== 1 || !parsed.profiles ||
          typeof parsed.profiles !== 'object' || Array.isArray(parsed.profiles)) {
        return {};
      }
      const validTypes = new Set(this.trainTypes.map(item => item.v));
      const validSources = new Set(['default', 'auto', 'user', 'import', 'saved']);
      return Object.fromEntries(
        Object.entries(parsed.profiles).filter(([trainType, sources]) =>
          validTypes.has(trainType) && sources && typeof sources === 'object' && !Array.isArray(sources)
        ).map(([trainType, sources]) => [
          trainType,
          Object.fromEntries(Object.entries(sources).map(([key, source]) => [
            key,
            source === 'preset' ? 'import' : source,
          ]).filter(([, source]) => validSources.has(source))),
        ])
      );
    } catch (e) {
      return {};
    }
  },

  _loadProfileLockStashes(route = this.currentRoute) {
    const storageKey = this._profileFieldSourceStorageKey(route);
    if (!storageKey || typeof localStorage === 'undefined') return {};
    try {
      const parsed = JSON.parse(localStorage.getItem(storageKey) || '{}');
      if (!parsed || parsed.version !== 1 || !parsed.lockStashes ||
          typeof parsed.lockStashes !== 'object' || Array.isArray(parsed.lockStashes)) {
        return {};
      }
      const validTypes = new Set(this.trainTypes.map(item => item.v));
      const validSources = new Set(['default', 'auto', 'user', 'import', 'saved']);
      return Object.fromEntries(
        Object.entries(parsed.lockStashes).filter(([trainType, stash]) =>
          validTypes.has(trainType) && stash && typeof stash === 'object' && !Array.isArray(stash)
        ).map(([trainType, stash]) => [
          trainType,
          Object.fromEntries(
            Object.entries(stash)
              .filter(([, entry]) => entry && typeof entry === 'object' && !Array.isArray(entry)
                && Object.prototype.hasOwnProperty.call(entry, 'value'))
              .map(([key, entry]) => [key, {
                value: entry.value,
                source: validSources.has(entry.source) ? entry.source : 'saved',
              }])
          ),
        ]).filter(([, stash]) => Object.keys(stash).length > 0)
      );
    } catch (e) {
      return {};
    }
  },

  _activateProfileLockStash(trainType) {
    if (!this._profileLockStashes || typeof this._profileLockStashes !== 'object') {
      this._profileLockStashes = {};
    }
    const existing = this._profileLockStashes[trainType];
    const stash = existing && typeof existing === 'object' && !Array.isArray(existing)
      ? { ...existing }
      : {};
    this._lockStash = stash;
    this._profileLockStashes[trainType] = stash;

    if (!this._profileActiveLockedKeys || typeof this._profileActiveLockedKeys !== 'object') {
      this._profileActiveLockedKeys = {};
    }
    const existingActive = this._profileActiveLockedKeys[trainType];
    const active = existingActive && typeof existingActive === 'object' && !Array.isArray(existingActive)
      ? { ...existingActive }
      : {};
    this._activeLockedKeys = active;
    this._profileActiveLockedKeys[trainType] = active;
    return stash;
  },

  _resetProfileLockStash(trainType) {
    if (!this._profileLockStashes || typeof this._profileLockStashes !== 'object') {
      this._profileLockStashes = {};
    }
    const stash = {};
    this._lockStash = stash;
    this._profileLockStashes[trainType] = stash;

    if (!this._profileActiveLockedKeys || typeof this._profileActiveLockedKeys !== 'object') {
      this._profileActiveLockedKeys = {};
    }
    const active = {};
    this._activeLockedKeys = active;
    this._profileActiveLockedKeys[trainType] = active;
    return stash;
  },

  _captureProfileLockStash(trainType) {
    if (!trainType || !this._lockStash || typeof this._lockStash !== 'object') return null;
    if (!this._profileLockStashes || typeof this._profileLockStashes !== 'object') {
      this._profileLockStashes = {};
    }
    const stash = { ...this._lockStash };
    this._profileLockStashes[trainType] = stash;
    if (!this._profileActiveLockedKeys || typeof this._profileActiveLockedKeys !== 'object') {
      this._profileActiveLockedKeys = {};
    }
    this._profileActiveLockedKeys[trainType] = this._activeLockedKeys && typeof this._activeLockedKeys === 'object'
      ? { ...this._activeLockedKeys }
      : {};
    return stash;
  },

  _ensureActiveLockStash(trainType = this.form?.model_train_type || this._activeTrainType || 'anima-lora') {
    if (!this._profileLockStashes || typeof this._profileLockStashes !== 'object') {
      this._profileLockStashes = {};
    }
    if (!this._lockStash || typeof this._lockStash !== 'object'
        || this._profileLockStashes[trainType] !== this._lockStash) {
      const existing = this._profileLockStashes[trainType];
      const stash = existing && typeof existing === 'object' && !Array.isArray(existing)
        ? existing
        : {};
      this._lockStash = stash;
      this._profileLockStashes[trainType] = stash;
    }
    return this._lockStash;
  },

  _ensureActiveLockedKeys(trainType = this.form?.model_train_type || this._activeTrainType || 'anima-lora') {
    if (!this._profileActiveLockedKeys || typeof this._profileActiveLockedKeys !== 'object') {
      this._profileActiveLockedKeys = {};
    }
    if (!this._activeLockedKeys || typeof this._activeLockedKeys !== 'object'
        || this._profileActiveLockedKeys[trainType] !== this._activeLockedKeys) {
      const existing = this._profileActiveLockedKeys[trainType];
      const active = existing && typeof existing === 'object' && !Array.isArray(existing)
        ? existing
        : {};
      this._activeLockedKeys = active;
      this._profileActiveLockedKeys[trainType] = active;
    }
    return this._activeLockedKeys;
  },

  _setIfDefaultTargets(trainType) {
    const targets = new Set();
    window.getVisibleSections(trainType).forEach(section => {
      (section.fields || []).forEach(field => {
        if (Array.isArray(field.defaultRules) && field.defaultRules.length > 0) {
          targets.add(field.key);
        }
      });
    });
    return targets;
  },

  _activateProfileFieldSources(
    trainType,
    defaults = this._buildFormDefaults(trainType),
    draft = null,
    hasLegacyDraft = false
  ) {
    const persisted = this._profileFieldSources[trainType];
    const hasPersisted = persisted && typeof persisted === 'object' && !Array.isArray(persisted);
    const sources = {};
    Object.keys(defaults).forEach(key => { sources[key] = 'default'; });

    if (hasPersisted) {
      Object.keys(defaults).forEach(key => {
        if (Object.prototype.hasOwnProperty.call(persisted, key)) sources[key] = persisted[key];
      });
    }

    if (hasLegacyDraft) {
      this._setIfDefaultTargets(trainType).forEach(key => {
        const missingMetadata = !hasPersisted || !Object.prototype.hasOwnProperty.call(persisted, key);
        if (missingMetadata && draft && Object.prototype.hasOwnProperty.call(draft, key)) {
          sources[key] = 'saved';
        }
      });
    }

    if (Object.prototype.hasOwnProperty.call(defaults, 'lr_scheduler_timescale')) {
      const timescale = draft?.lr_scheduler_timescale;
      if (String(timescale ?? '').trim() === '') {
        sources.lr_scheduler_timescale = 'default';
      } else if (!hasPersisted || !Object.prototype.hasOwnProperty.call(persisted, 'lr_scheduler_timescale')) {
        sources.lr_scheduler_timescale = 'saved';
      }
    }
    this._fieldSources = sources;
    this._profileFieldSources[trainType] = sources;
    return sources;
  },

  _replaceProfileFieldSources(trainType, defaults, explicitKeys = [], explicitSource = 'user') {
    const sources = {};
    Object.keys(defaults).forEach(key => { sources[key] = 'default'; });
    explicitKeys.forEach(key => {
      if (Object.prototype.hasOwnProperty.call(defaults, key) || key === 'model_train_type') {
        sources[key] = explicitSource;
      }
    });
    this._fieldSources = sources;
    this._profileFieldSources[trainType] = sources;
    return sources;
  },

  _captureProfileFieldSources(trainType) {
    if (!trainType || !this._fieldSources || typeof this._fieldSources !== 'object') return null;
    const sources = { ...this._fieldSources };
    this._profileFieldSources[trainType] = sources;
    return sources;
  },

  _setFieldSource(key, source, trainType = this.form.model_train_type || this._activeTrainType) {
    if (!key || !trainType) return;
    if (source === 'user') this._configImportRequestSeq++;
    if (source === 'user' || source === 'import') this._markTrainingDraftEdited(trainType);
    if (!this._fieldSources || typeof this._fieldSources !== 'object') this._fieldSources = {};
    if (!this._profileFieldSources || typeof this._profileFieldSources !== 'object') {
      this._profileFieldSources = {};
    }
    this._fieldSources[key] = source;
    this._profileFieldSources[trainType] = this._fieldSources;
  },

  _markTrainingDraftEdited(trainType = this.form?.model_train_type || this._activeTrainType) {
    if (!this._preserveUnloadedTrainingDrafts || !trainType) return;
    if (!this._sessionEditedProfiles) this._sessionEditedProfiles = new Set();
    this._sessionEditedProfiles.add(trainType);
  },

  _persistActiveTrainingForm(route = this.currentRoute) {
    if (!route || !route.startsWith('train-') || typeof localStorage === 'undefined') return;
    const trainType = this.form?.model_train_type || this._activeTrainType;
    if (this._preserveUnloadedTrainingDrafts && !this._sessionEditedProfiles?.has(trainType)) return;
    try { localStorage.setItem('anima-form-' + route, JSON.stringify(this.form)); } catch (e) {}
  },

  _profileFormFromDraft(trainType, defaults = this._buildFormDefaults(trainType), source = null) {
    const draft = this._migrateSdOptionModes(this._normalizeLegacyLoraMuonForm(
      source || this._profileFormDrafts[trainType] || {}
    ), trainType);
    const clean = { ...defaults };
    Object.keys(defaults).forEach(key => {
      if (Object.prototype.hasOwnProperty.call(draft, key)) clean[key] = draft[key];
    });
    // Older drafts stored an empty timescale; use the editable form default.
    if (String(clean.lr_scheduler_timescale ?? '').trim() === '' && defaults.lr_scheduler_timescale !== undefined) {
      clean.lr_scheduler_timescale = defaults.lr_scheduler_timescale;
    }
    clean.model_train_type = trainType;
    if (Object.hasOwn(clean, 'preview_loras') && this._normalizePreviewLoras) {
      try { clean.preview_loras = this._normalizePreviewLoras(clean.preview_loras); }
      catch (error) { clean.preview_loras = []; }
    }
    return clean;
  },

  _migrateSdOptionModes(source, trainType) {
    const values = { ...source };
    // Sparse application snapshots used the old MOSS preset. Native imports carry
    // explicit argparse defaults from config_import.py before reaching this path.
    if (trainType === 'moss-image-lora' && Object.keys(source).length) {
      if (!values.timestep_sampling) values.timestep_sampling = 'sigma';
      if (!values.weighting_scheme && values.timestep_sampling !== 'truncated_logit_normal') {
        values.weighting_scheme = 'logit_normal';
      }
    }
    if (trainType === 'krea2-lora') {
      if (typeof values.network_args_custom === 'string') {
        values.network_args_custom = values.network_args_custom.split(/\r?\n/).filter(line => {
          const match = line.match(/^\s*loraplus_lr_ratio\s*=\s*([^\s]+)\s*$/);
          if (!match || !Number.isFinite(Number(match[1])) || Number(match[1]) <= 0) return true;
          values.enable_loraplus = true;
          values.loraplus_lr_ratio = Number(match[1]);
          return false;
        }).join('\n');
      }
      return values;
    }
    if (Object.hasOwn(values, 'prompt_file')) {
      const file = String(values.prompt_file || '').trim();
      if (file) values.sample_prompts = file;
      delete values.prompt_file;
    }
    const has = key => values[key] !== undefined && values[key] !== null && values[key] !== '';
    if (!has('sample_interval_mode')) {
      const specified = ['sample_every_n_epochs', 'sample_every_n_steps'].some(key => Object.hasOwn(values, key));
      values.sample_interval_mode = has('sample_every_n_epochs') ? 'epochs'
        : has('sample_every_n_steps') ? 'steps' : specified ? 'none' : 'epochs';
    }
    if (values.cpu_offload_checkpointing || values.unsloth_offload_checkpointing || values.block_swap_h2d_only) values.gradient_checkpointing = true;
    return values;
  },

  _captureProfileDraft(trainType, source = this.form, defaults = this._buildFormDefaults(trainType)) {
    if (!trainType) return null;
    const draft = this._profileFormFromDraft(trainType, defaults, source);
    this._profileFormDrafts[trainType] = draft;
    if (trainType === (this._activeTrainType || this.form.model_train_type)) {
      this._captureProfileFieldSources(trainType);
      this._captureProfileLockStash(trainType);
    }
    return draft;
  },

  _persistProfileDrafts(route = this.currentRoute) {
    const storageKey = this._profileDraftStorageKey(route);
    if (!storageKey || typeof localStorage === 'undefined') return;
    try {
      let drafts = this._profileFormDrafts;
      if (this._preserveUnloadedTrainingDrafts) {
        if (!this._sessionEditedProfiles?.size) return;
        // Keep prior profiles that were deliberately not restored this session.
        const stored = JSON.parse(localStorage.getItem(storageKey) || '{}');
        if (!stored || typeof stored !== 'object' || Array.isArray(stored)) return;
        drafts = { ...stored };
        // Older versions only saved the active form, without per-profile drafts.
        const legacy = JSON.parse(localStorage.getItem('anima-form-' + route) || 'null');
        const legacyType = !legacy?.model_train_type || legacy.model_train_type === 'sd-lora'
          ? ((typeof ROUTE_CONFIG !== 'undefined' && ROUTE_CONFIG[route]?.trainType) || 'anima-lora')
          : legacy.model_train_type;
        if (legacy && typeof legacy === 'object' && !Array.isArray(legacy)
            && typeof legacyType === 'string' && legacyType) {
          const previous = drafts[legacyType];
          const base = previous && typeof previous === 'object' && !Array.isArray(previous) ? previous : {};
          // Active-form fields take precedence when the two old stores differ,
          // matching the normal restoration path in buildTrainForm.
          drafts[legacyType] = { ...base, ...legacy, model_train_type: legacyType };
        }
        this._sessionEditedProfiles.forEach(trainType => {
          if (Object.hasOwn(this._profileFormDrafts, trainType)) {
            drafts[trainType] = this._profileFormDrafts[trainType];
          }
        });
      }
      localStorage.setItem(storageKey, JSON.stringify(drafts));
    } catch (e) {}
  },

  _persistProfileFieldSources(route = this.currentRoute) {
    const storageKey = this._profileFieldSourceStorageKey(route);
    if (!storageKey || typeof localStorage === 'undefined') return;
    try {
      let sources = this._profileFieldSources;
      let lockStashes = this._profileLockStashes || {};
      if (this._preserveUnloadedTrainingDrafts) {
        if (!this._sessionEditedProfiles?.size) return;
        const raw = localStorage.getItem(storageKey);
        const stored = raw ? JSON.parse(raw) : { version: 1, profiles: {} };
        if (!stored || stored.version !== 1 || !stored.profiles
            || typeof stored.profiles !== 'object' || Array.isArray(stored.profiles)) return;
        sources = { ...stored.profiles };
        lockStashes = stored.lockStashes && typeof stored.lockStashes === 'object' && !Array.isArray(stored.lockStashes)
          ? { ...stored.lockStashes }
          : {};
        this._sessionEditedProfiles.forEach(trainType => {
          if (Object.hasOwn(this._profileFieldSources, trainType)) {
            sources[trainType] = this._profileFieldSources[trainType];
          }
          if (this._profileLockStashes && Object.hasOwn(this._profileLockStashes, trainType)) {
            lockStashes[trainType] = this._profileLockStashes[trainType];
          }
        });
      }
      const nonEmptyStashes = Object.fromEntries(
        Object.entries(lockStashes).filter(([, stash]) =>
          stash && typeof stash === 'object' && !Array.isArray(stash) && Object.keys(stash).length > 0
        )
      );
      const payload = { version: 1, profiles: sources };
      if (Object.keys(nonEmptyStashes).length > 0) {
        payload.lockStashes = nonEmptyStashes;
      }
      localStorage.setItem(storageKey, JSON.stringify(payload));
    } catch (e) {}
  },

  _applyKrea2ModelDefaults(target = this.form, defaults = this._buildFormDefaults('krea2-lora')) {
    ['dit', 'vae', 'text_encoder'].forEach(key => {
      if (target[key] === undefined || target[key] === null || String(target[key]).trim() === '') {
        target[key] = defaults[key];
      }
    });
  },

  _selectFieldOptions(field) {
    if (Array.isArray(field?.options) && field.options.length) return field.options;
    if (Array.isArray(field?.groups) && field.groups.length) {
      return field.groups.flatMap(group => Array.isArray(group?.options) ? group.options : []);
    }
    return [];
  },

  _canonicalizeSelectValue(field, value) {
    const aliases = field?.valueAliases;
    if (!aliases || typeof value !== 'string') return value;
    if (Object.prototype.hasOwnProperty.call(aliases, value)) return aliases[value];
    const normalized = value.trim().toLowerCase();
    return Object.prototype.hasOwnProperty.call(aliases, normalized) ? aliases[normalized] : value;
  },

  _profileSelectValues(field, trainType) {
    const group = window.TRAIN_GROUP_MAP?.[trainType];
    const visible = this._selectFieldOptions(field).filter(option => !group || !option.group || option.group === 'all'
      || (Array.isArray(option.group) ? option.group.includes(group) : option.group === group)).map(option => option.v);
    if (Array.isArray(field?.legacyValues) && field.legacyValues.length) {
      return [...visible, ...field.legacyValues];
    }
    return visible;
  },

  _normalizeProfileSelectValues(trainType, defaults = this._buildFormDefaults(trainType), target = this.form) {
    window.getVisibleSections(trainType).forEach(section => {
      section.fields.forEach(field => {
        if (field.type !== 'select') return;
        const validValues = this._profileSelectValues(field, trainType);
        if (!validValues.length) return;
        if (Object.prototype.hasOwnProperty.call(target, field.key)) {
          target[field.key] = this._canonicalizeSelectValue(field, target[field.key]);
        }
        if (!validValues.includes(target[field.key])) {
          target[field.key] = defaults[field.key] ?? validValues[0];
        }
      });
    });
  },

  _deriveKrea2CacheDir(trainDataDir) {
    const raw = String(trainDataDir ?? '').trim();
    if (!raw) return '';
    const lastBackslash = raw.lastIndexOf('\\');
    const lastSlash = raw.lastIndexOf('/');
    const separator = lastBackslash > lastSlash ? '\\' : '/';
    const base = raw.replace(/[\\/]+$/, '');
    if (!base) return separator + '.krea2-cache';
    return `${base}${separator}.krea2-cache`;
  },

  _syncKrea2CacheDir() {
    if (!this.form || this.form.model_train_type !== 'krea2-lora') return false;
    const cacheDir = this._deriveKrea2CacheDir(this.form.train_data_dir);
    const changed = this.form.dataset_cache_dir !== cacheDir;
    if (changed) this.form.dataset_cache_dir = cacheDir;
    if (this.formDefaults && this.formDefaults.dataset_cache_dir !== cacheDir) {
      this.formDefaults.dataset_cache_dir = cacheDir;
    }
    return changed;
  },
};
})();
