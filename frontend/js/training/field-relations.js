/* Training field edits, optimizer drafts and synchronous rule reconciliation.
 * Composed into trainingCoreMixin; form rendering and lifecycle stay in training-core.js.
 */
(() => {
const _ruleOrderCache = new WeakMap();

function isValuedLock(lock) {
  return Boolean(lock && Object.prototype.hasOwnProperty.call(lock, 'value') && lock.value !== undefined);
}

function collectCondKeys(cond, keys) {
  if (!cond) return;
  if (Array.isArray(cond)) {
    cond.forEach(item => collectCondKeys(item, keys));
  } else if (cond.key) {
    keys.add(cond.key);
  }
}

function cloneDefaultValue(value) {
  if (Array.isArray(value)) return [...value];
  if (value && typeof value === 'object') return { ...value };
  return value;
}

function toFiniteNumeric(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  if (!trimmed) return null;
  const num = Number(trimmed);
  return Number.isFinite(num) ? num : null;
}

function computeRuleEvalOrder(sections) {
  const ruleFields = [];
  const fieldByKey = new Map();
  const indexByKey = new Map();
  (sections || []).forEach(section => {
    (section.fields || []).forEach(field => {
      const hasValuedLock = Array.isArray(field.locks) && field.locks.some(isValuedLock);
      const hasDefaultRules = Array.isArray(field.defaultRules) && field.defaultRules.length > 0;
      if (!hasValuedLock && !hasDefaultRules) return;
      if (fieldByKey.has(field.key)) return;
      indexByKey.set(field.key, ruleFields.length);
      fieldByKey.set(field.key, field);
      ruleFields.push(field);
    });
  });

  const dependents = new Map();
  const inDegree = new Map();
  ruleFields.forEach(field => {
    dependents.set(field.key, new Set());
    inDegree.set(field.key, 0);
  });

  ruleFields.forEach(field => {
    const depKeys = new Set();
    if (Array.isArray(field.locks)) {
      field.locks.filter(isValuedLock).forEach(lock => collectCondKeys(lock.when, depKeys));
    }
    if (Array.isArray(field.defaultRules)) {
      field.defaultRules.forEach(rule => collectCondKeys(rule?.when, depKeys));
    }
    depKeys.forEach(depKey => {
      if (depKey === field.key || !fieldByKey.has(depKey)) return;
      const targets = dependents.get(depKey);
      if (!targets.has(field.key)) {
        targets.add(field.key);
        inDegree.set(field.key, inDegree.get(field.key) + 1);
      }
    });
  });

  const ready = ruleFields
    .filter(field => inDegree.get(field.key) === 0)
    .map(field => field.key);
  const ordered = [];
  while (ready.length > 0) {
    ready.sort((a, b) => indexByKey.get(a) - indexByKey.get(b));
    const key = ready.shift();
    ordered.push(fieldByKey.get(key));
    dependents.get(key).forEach(targetKey => {
      const nextDeg = inDegree.get(targetKey) - 1;
      inDegree.set(targetKey, nextDeg);
      if (nextDeg === 0) ready.push(targetKey);
    });
  }

  if (ordered.length < ruleFields.length) {
    const seen = new Set(ordered.map(field => field.key));
    ruleFields.forEach(field => {
      if (!seen.has(field.key)) ordered.push(field);
    });
  }
  return ordered;
}

window.trainingFieldRelations = {
  _optimizerDrafts: {},

  _ruleEvalOrder(sections = this._allSections()) {
    if (!Array.isArray(sections)) return [];
    let cached = _ruleOrderCache.get(sections);
    if (!cached) {
      cached = computeRuleEvalOrder(sections);
      _ruleOrderCache.set(sections, cached);
    }
    return cached;
  },

  _ruleValuesEqual(field, a, b) {
    if (a === b) return true;
    if (a === null || a === undefined || b === null || b === undefined) return false;
    if (typeof a === 'boolean' || typeof b === 'boolean') return false;
    if (field && (field.type === 'number' || field.type === 'stepper' || field.valueType === 'number')) {
      const na = toFiniteNumeric(a);
      const nb = toFiniteNumeric(b);
      if (na !== null && nb !== null) return na === nb;
    }
    return false;
  },

  _matchedDefaultRule(field, state = this.form) {
    const defaultRules = Array.isArray(field?.defaultRules) ? field.defaultRules : [];
    if (!defaultRules.length) return null;
    return defaultRules.find(rule =>
      rule && rule.value !== null && rule.value !== undefined
      && rule.when !== undefined && this._evalShowIfCond?.(rule.when, state)
    ) || null;
  },

  _fieldBaselineValue(field, state = this.form, baseDefaults = null) {
    const matched = this._matchedDefaultRule(field, state);
    if (matched) return cloneDefaultValue(matched.value);
    const defaults = baseDefaults
      || this._baseDefaults?.(state?.model_train_type || this.form?.model_train_type || this._activeTrainType || 'anima-lora')
      || {};
    return Object.prototype.hasOwnProperty.call(defaults, field.key)
      ? cloneDefaultValue(defaults[field.key])
      : '';
  },

  _undoFieldScope(keys, defs, baseDefaults) {
    const optimizerKeys = this._optimizerFieldKeySet();
    const isOptimizerField = keys.some(fieldKey => optimizerKeys.has(fieldKey));
    const activeOptimizer = this.form.optimizer_type;
    const ruleFields = defs.filter(field => Array.isArray(field.defaultRules) && field.defaultRules.length > 0);
    const currentBaselines = ruleFields.length
      ? new Map(ruleFields.map(field => [field.key, this._fieldBaselineValue(field, this.form, baseDefaults)]))
      : null;
    return snapshot => {
      if (!snapshot) return false;
      if (isOptimizerField && snapshot.optimizer_type !== activeOptimizer) return false;
      if (!defs.every(field => !this._activeValuedLock?.(field, snapshot))) return false;
      if (currentBaselines) {
        for (const field of ruleFields) {
          if (!Object.prototype.hasOwnProperty.call(snapshot, field.key)) continue;
          const snapBaseline = this._fieldBaselineValue(field, snapshot, baseDefaults);
          const curBaseline = currentBaselines.get(field.key);
          if (!this._ruleValuesEqual(field, snapBaseline, curBaseline)
              && this._ruleValuesEqual(field, snapshot[field.key], snapBaseline)) {
            return false;
          }
        }
      }
      return true;
    };
  },

  _rewriteHistoryAfterFieldUndo(afterIndex, snapshot, keys, value, inScope, baseDefaults) {
    const sections = this._allSections();
    const optimizerKeys = this._optimizerFieldKeySet(sections);
    const ordered = this._ruleEvalOrder(sections);
    const keySet = new Set(keys);
    const undoingOptimizer = keySet.has('optimizer_type');
    const undoingTrainDir = keySet.has('train_data_dir');
    const activeOptimizer = this.form.optimizer_type;

    const lastUnlockedGlobal = new Map();
    const lastUnlockedByOptimizer = new Map();
    const optimizerTracker = opt => {
      if (!lastUnlockedByOptimizer.has(opt)) lastUnlockedByOptimizer.set(opt, new Map());
      return lastUnlockedByOptimizer.get(opt);
    };

    for (const field of ordered) {
      const fieldKey = field.key;
      if (keySet.has(fieldKey)) continue;
      const isWorkspace = optimizerKeys.has(fieldKey);
      if (undoingOptimizer && isWorkspace) continue;
      const snapUnlocked = Boolean(snapshot)
        && Object.prototype.hasOwnProperty.call(snapshot, fieldKey)
        && !this._activeValuedLock?.(field, snapshot);
      if (!isWorkspace) {
        if (snapUnlocked) lastUnlockedGlobal.set(fieldKey, snapshot[fieldKey]);
        else if (Object.prototype.hasOwnProperty.call(this.form, fieldKey)) lastUnlockedGlobal.set(fieldKey, this.form[fieldKey]);
      } else {
        if (snapUnlocked && snapshot.optimizer_type !== undefined) {
          optimizerTracker(snapshot.optimizer_type).set(fieldKey, snapshot[fieldKey]);
        }
        if (activeOptimizer !== undefined && Object.prototype.hasOwnProperty.call(this.form, fieldKey)
            && !optimizerTracker(activeOptimizer).has(fieldKey)) {
          optimizerTracker(activeOptimizer).set(fieldKey, this.form[fieldKey]);
        }
      }
    }

    this.formHistory = this.formHistory.map((oldEntry, index) => {
      if (index <= afterIndex || !inScope(oldEntry)) return oldEntry;
      const nextEntry = {
        ...oldEntry,
        ...value,
        ...(undoingTrainDir && 'subset_timestep_offsets' in oldEntry
          ? { subset_timestep_offsets: { ...snapshot.subset_timestep_offsets } }
          : {}),
      };
      if (undoingOptimizer) {
        for (const wKey of optimizerKeys) {
          if (Object.prototype.hasOwnProperty.call(nextEntry, wKey)
              && Object.prototype.hasOwnProperty.call(this.form, wKey)) {
            nextEntry[wKey] = cloneDefaultValue(this.form[wKey]);
          }
        }
      }
      for (const field of ordered) {
        const fieldKey = field.key;
        if (keySet.has(fieldKey) || !Object.prototype.hasOwnProperty.call(nextEntry, fieldKey)) continue;
        const isWorkspace = optimizerKeys.has(fieldKey);
        if (undoingOptimizer && isWorkspace) continue;

        const tracker = isWorkspace ? optimizerTracker(oldEntry.optimizer_type) : lastUnlockedGlobal;
        const wasLocked = Boolean(this._activeValuedLock?.(field, oldEntry));
        const newLock = this._activeValuedLock?.(field, nextEntry);
        if (newLock) {
          nextEntry[fieldKey] = cloneDefaultValue(newLock.value);
          continue;
        }
        if (wasLocked) {
          if (tracker.has(fieldKey)) {
            nextEntry[fieldKey] = cloneDefaultValue(tracker.get(fieldKey));
          }
          continue;
        }
        const hasDefaultRules = Array.isArray(field.defaultRules) && field.defaultRules.length > 0;
        if (hasDefaultRules) {
          const oldBaseline = this._fieldBaselineValue(field, oldEntry, baseDefaults);
          const newBaseline = this._fieldBaselineValue(field, nextEntry, baseDefaults);
          if (!this._ruleValuesEqual(field, oldBaseline, newBaseline)
              && this._ruleValuesEqual(field, oldEntry[fieldKey], oldBaseline)) {
            if (tracker.has(fieldKey)) {
              nextEntry[fieldKey] = cloneDefaultValue(tracker.get(fieldKey));
            }
            continue;
          }
        }
        tracker.set(fieldKey, oldEntry[fieldKey]);
      }
      return nextEntry;
    });
  },

  _optimizerFields(sections = this._allSections()) {
    const rateKeys = new Set(['learning_rate', 'unet_lr', 'text_encoder_lr', 'optimizer_args_custom']);
    return (sections || []).flatMap(section => section.fields || [])
      .filter(field => field.argKey || rateKeys.has(field.key));
  },

  _optimizerFieldKeySet(sections = this._allSections()) {
    return new Set(this._optimizerFields(sections).map(field => field.key));
  },

  _resetOptimizerFields() {
    const trainType = this.form.model_train_type || this._activeTrainType || 'anima-lora';
    const sections = this._allSections();
    const defaults = this._baseDefaults(trainType);
    const fields = this._optimizerFields(sections);
    fields.forEach(field => {
      const value = Object.prototype.hasOwnProperty.call(defaults, field.key)
        ? cloneDefaultValue(defaults[field.key])
        : '';
      this.form[field.key] = value;
      if (this.formDefaults) this.formDefaults[field.key] = cloneDefaultValue(value);
      this._setFieldSource(field.key, 'default');
    });
  },

  _switchOptimizerWorkspace(optimizer, source = 'user') {
    const trainType = this.form.model_train_type || this._activeTrainType || 'anima-lora';
    const previous = this.form.optimizer_type;
    if (previous === optimizer) return null;
    const fields = this._optimizerFields();
    const saved = {};
    fields.forEach(({ key }) => {
      const currentSource = this._fieldSources?.[key]
        || (this.form[key] === this.formDefaults?.[key] ? 'default' : 'user');
      saved[key] = {
        value: this.form[key],
        defaultValue: this.formDefaults?.[key],
        source: currentSource,
      };
    });
    const drafts = { ...this._optimizerDrafts[trainType], [previous]: saved };
    this._optimizerDrafts = { ...this._optimizerDrafts, [trainType]: drafts };
    const restored = drafts[optimizer];
    this.form.optimizer_type = optimizer;
    this._setFieldSource('optimizer_type', source);
    this._resetOptimizerFields();
    if (restored) {
      fields.forEach(({ key }) => {
        if (!Object.prototype.hasOwnProperty.call(restored, key)) return;
        this.form[key] = restored[key].value;
        if (this.formDefaults) this.formDefaults[key] = restored[key].defaultValue;
        this._setFieldSource(key, restored[key].source);
      });
    }
    return { restored: Boolean(restored) };
  },

  _switchOptimizer(optimizer, source = 'user', { silent = false } = {}) {
    const result = this._switchOptimizerWorkspace(optimizer, source);
    if (!result) return null;
    if (!silent) {
      this.toast(this.t(result.restored ? 'field.optimizerSwitchRestored' : 'field.optimizerSwitchReset'), 'info');
    }
    const reconciled = this._reconcileTrainingForm({ mode: 'edit', changedKey: 'optimizer_type' });
    this._persistProfileFieldSources();
    return reconciled;
  },

  _reconcilePreMutualExclusions(changedKey, mode, skipUi, changedKeys) {
    const trainType = this.form.model_train_type || this._activeTrainType || 'anima-lora';
    const preAdjustments = [];
    const setAuto = (key, nextValue) => {
      if (!Object.prototype.hasOwnProperty.call(this.form, key)) return false;
      if (this.form[key] === nextValue) return false;
      this.form[key] = nextValue;
      this._setFieldSource(key, 'auto');
      changedKeys.add(key);
      return true;
    };
    const setAutoLR = (key, nextValue) => {
      const field = this._fieldDefinition?.(key);
      if (field && this._activeValuedLock?.(field)) return;
      if (setAuto(key, nextValue) && this.formDefaults) {
        this.formDefaults[key] = nextValue;
      }
    };

    // AdaFactor warmup_init requires relative_step=true; force off when relative_step is false
    // so hidden warmup_init cannot keep enable_loraplus locked or fail backend validation.
    const adafactorRelKey = trainType === 'krea2-lora' ? 'krea_adafactor_relative_step' : 'adafactor_relative_step';
    const adafactorWarmupKey = trainType === 'krea2-lora' ? 'krea_adafactor_warmup_init' : 'adafactor_warmup_init';
    if (this.form[adafactorRelKey] === false && this.form[adafactorWarmupKey] === true) {
      if (setAuto(adafactorWarmupKey, false)) {
        preAdjustments.push({ key: adafactorWarmupKey, from: true, to: false });
      }
    }

    // Checkpointing <-> offload / H2D
    const dependentKeys = trainType === 'krea2-lora'
      ? ['block_swap_h2d_only', 'gradient_checkpointing_cpu_offload']
      : ['cpu_offload_checkpointing', 'unsloth_offload_checkpointing', 'block_swap_h2d_only'];
    if (changedKey === 'gradient_checkpointing' && this.form.gradient_checkpointing === false) {
      dependentKeys.forEach(key => setAuto(key, false));
    } else if (dependentKeys.some(key => this.form[key])) {
      setAuto('gradient_checkpointing', true);
    }

    if (changedKey === 'blocks_to_swap' && Number(this.form.blocks_to_swap || 0) === 0
        && ['anima-lora', 'moss-image-lora', 'krea2-lora'].includes(trainType)) {
      setAuto('block_swap_h2d_only', false);
    }

    if (trainType === 'krea2-lora') {
      if (this.form.convrot_int8 && this.form.fp8_base) {
        if (setAuto('fp8_base', false)) {
          preAdjustments.push({ key: 'fp8_base', from: true, to: false });
          if (mode === 'edit' && !skipUi && changedKey === 'convrot_int8') {
            this.toast(this.t('field.krea_fp8ConvrotLocked'), 'warning');
          }
        }
      }
      if (!String(this.form.turbo_dit || '').trim() && this.form.turbo_dit_cache) {
        if (setAuto('turbo_dit_cache', false)) {
          preAdjustments.push({ key: 'turbo_dit_cache', from: true, to: false });
        }
      }
    }

    if (trainType === 'moss-image-lora') {
      const prevUnet = this.form.network_train_unet_only;
      if (setAuto('network_train_unet_only', true)) {
        preAdjustments.push({ key: 'network_train_unet_only', from: prevUnet, to: true });
      }
      const prevTeOnly = this.form.network_train_text_encoder_only;
      if (setAuto('network_train_text_encoder_only', false)) {
        preAdjustments.push({ key: 'network_train_text_encoder_only', from: prevTeOnly, to: false });
      }
      const prevTeLrRatio = this.form.loraplus_text_encoder_lr_ratio;
      if (setAuto('loraplus_text_encoder_lr_ratio', '')) {
        if (this.formDefaults) this.formDefaults.loraplus_text_encoder_lr_ratio = '';
        preAdjustments.push({ key: 'loraplus_text_encoder_lr_ratio', from: prevTeLrRatio, to: '' });
      }
    }

    if (['anima-lora', 'moss-image-lora', 'sdxl-lora'].includes(trainType)) {
      if (trainType === 'sdxl-lora' && this.form.xformers && this.form.sdpa) {
        if (changedKey === 'sdpa') setAuto('xformers', false);
        else setAuto('sdpa', false);
      }

      if (this.form.random_crop === true) {
        const hadCache = this.form.cache_latents === true || this.form.cache_latents_to_disk === true;
        if (setAuto('cache_latents', false)) preAdjustments.push({ key: 'cache_latents', from: true, to: false });
        if (setAuto('cache_latents_to_disk', false)) preAdjustments.push({ key: 'cache_latents_to_disk', from: true, to: false });
        if (mode === 'edit' && !skipUi && changedKey === 'random_crop' && hadCache) {
          this.toast(this.t('field.random_cropCacheDisabled'), 'warning');
        }
      }

      if (changedKey === 'cache_latents_to_disk' && this.form.cache_latents_to_disk === true && this.form.random_crop !== true) {
        setAuto('cache_latents', true);
      } else if (changedKey === 'cache_latents' && this.form.cache_latents === false) {
        setAuto('cache_latents_to_disk', false);
      }

      if (changedKey === 'network_train_unet_only' && this.form.network_train_unet_only === true) {
        setAuto('network_train_text_encoder_only', false);
        setAutoLR('text_encoder_lr', '');
      }
      if (changedKey === 'network_train_text_encoder_only' && this.form.network_train_text_encoder_only === true) {
        setAuto('network_train_unet_only', false);
        setAutoLR('unet_lr', '');
      }
      if (changedKey === 'cache_text_encoder_outputs' && this.form.cache_text_encoder_outputs === true) {
        setAuto('network_train_unet_only', true);
        setAuto('network_train_text_encoder_only', false);
        setAutoLR('text_encoder_lr', '');
      } else if (changedKey === 'cache_text_encoder_outputs' && this.form.cache_text_encoder_outputs === false) {
        setAuto('cache_text_encoder_outputs_to_disk', false);
      }
      if (changedKey === 'cache_text_encoder_outputs_to_disk' && this.form.cache_text_encoder_outputs_to_disk === true) {
        setAuto('cache_text_encoder_outputs', true);
        setAuto('network_train_unet_only', true);
        setAuto('network_train_text_encoder_only', false);
        setAutoLR('text_encoder_lr', '');
      }

      const teCacheBlocked = this.form.network_train_unet_only === false
        || this.form.network_train_text_encoder_only === true
        || this.form.shuffle_caption === true
        || Number(this.form.caption_tag_dropout_rate || 0) > 0
        || (trainType === 'sdxl-lora' && Number(this.form.caption_dropout_rate || 0) > 0)
        || Number(this.form.caption_dropout_every_n_epochs || 0) > 0;
      if (teCacheBlocked) {
        if (setAuto('cache_text_encoder_outputs', false)) {
          preAdjustments.push({ key: 'cache_text_encoder_outputs', from: true, to: false });
        }
        if (setAuto('cache_text_encoder_outputs_to_disk', false)) {
          preAdjustments.push({ key: 'cache_text_encoder_outputs_to_disk', from: true, to: false });
        }
      }
    }

    if ((changedKey === 'compile' || changedKey === 'torch_compile') && this.form[changedKey] === true) {
      const st = this._envComponentState?.('triton');
      if (st?.blocked && this._compileUsesInductor?.(changedKey)) {
        const backendKey = changedKey === 'torch_compile' ? 'dynamo_backend' : 'compile_backend';
        setAuto(backendKey, 'eager');
      }
    }

    if (trainType !== 'krea2-lora') {
      const loraMuonType = 'vendor.lora_muon.LoRA_Muon';
      const loraMuonNetwork = 'networks.lora_anima';
      if (changedKey === 'optimizer_type' && this.form.optimizer_type === loraMuonType
          && this.form.network_module !== loraMuonNetwork) {
        const prevModule = this.form.network_module;
        if (setAuto('network_module', loraMuonNetwork)) {
          preAdjustments.push({ key: 'network_module', from: prevModule, to: loraMuonNetwork });
        }
        if (mode === 'edit' && !skipUi) {
          this.toast(this.t('field.lora_muonNetworkAutoSelected'), 'warning');
        }
      }
      if (changedKey === 'network_module' && this.form.network_module !== loraMuonNetwork
          && this.form.optimizer_type === loraMuonType) {
        const fallback = this._defaultFallbackOptimizer?.() || 'AdamW8bit';
        this._switchOptimizerWorkspace(fallback, 'auto');
        changedKeys.add('optimizer_type');
        preAdjustments.push({ key: 'optimizer_type', from: loraMuonType, to: fallback });
        if (mode === 'edit' && !skipUi) {
          this.toast(this.t('field.lora_muonOptimizerAutoDisabled'), 'warning');
        }
      }
    }

    if (this.form.optimizer_type === 'vendor.emo_optimizer.emosens.EmoSens'
        && String(this.form.mixed_precision ?? 'bf16').toLowerCase() === 'fp16') {
      const prevMp = this.form.mixed_precision;
      if (setAuto('mixed_precision', 'bf16')) {
        preAdjustments.push({ key: 'mixed_precision', from: prevMp, to: 'bf16' });
      }
    }

    return preAdjustments;
  },

  _reconcileFieldRules(mode = 'edit', changedKeys = new Set()) {
    const trainType = this.form.model_train_type || this._activeTrainType || 'anima-lora';
    const sections = this._allSections();
    const baseDefaults = this._baseDefaults(trainType);
    const optimizerKeys = this._optimizerFieldKeySet(sections);
    const ordered = this._ruleEvalOrder(sections);
    const lockStash = this._ensureActiveLockStash(trainType);
    const activeLocks = this._ensureActiveLockedKeys(trainType);
    const lockChanges = [];
    const sectionByKey = new Map();
    sections.forEach(section => (section.fields || []).forEach(f => sectionByKey.set(f.key, section.key)));

    for (const field of ordered) {
      const key = field.key;
      if (!Object.prototype.hasOwnProperty.call(this.form, key)) continue;
      const isWorkspace = optimizerKeys.has(key);
      const activeLock = this._activeValuedLock(field);

      if (activeLock) {
        const prevValue = this.form[key];
        const prevSource = this._fieldSources?.[key] || 'default';
        const wasLocked = Boolean(activeLocks[key]);
        if (mode === 'edit' && !isWorkspace && !wasLocked && !Object.prototype.hasOwnProperty.call(lockStash, key)) {
          lockStash[key] = { value: prevValue, source: prevSource };
        }
        activeLocks[key] = true;
        const nextValue = activeLock.value;
        const actuallyChanged = !this._ruleValuesEqual(field, prevValue, nextValue);
        if (actuallyChanged) {
          lockChanges.push({
            key,
            from: prevValue,
            to: nextValue,
            reasonKey: activeLock.reasonKey || '',
            section: sectionByKey.get(key) || field.section || '',
            field,
          });
        }
        if (this.form[key] !== nextValue) {
          this.form[key] = nextValue;
          if (actuallyChanged) changedKeys.add(key);
        }
        this._setFieldSource(key, 'auto');
        if (this.formDefaults) this.formDefaults[key] = nextValue;
        continue;
      }

      delete activeLocks[key];

      if (!isWorkspace && Object.prototype.hasOwnProperty.call(lockStash, key)) {
        const stashed = lockStash[key];
        delete lockStash[key];
        const prevValue = this.form[key];
        if (this.form[key] !== stashed.value) {
          this.form[key] = stashed.value;
          if (!this._ruleValuesEqual(field, prevValue, stashed.value)) changedKeys.add(key);
        }
        this._setFieldSource(key, stashed.source || 'default');
      }

      const hasDefaultRules = Array.isArray(field.defaultRules) && field.defaultRules.length > 0;
      const matched = hasDefaultRules ? this._matchedDefaultRule(field) : null;
      const baseline = matched
        ? matched.value
        : (Object.prototype.hasOwnProperty.call(baseDefaults, key) ? cloneDefaultValue(baseDefaults[key]) : '');
      if (this.formDefaults) this.formDefaults[key] = cloneDefaultValue(baseline);

      const source = this._fieldSources?.[key] || 'default';
      if (hasDefaultRules ? (source === 'default' || source === 'auto') : (source === 'auto')) {
        const prevValue = this.form[key];
        if (this.form[key] !== baseline) {
          this.form[key] = cloneDefaultValue(baseline);
          if (!this._ruleValuesEqual(field, prevValue, baseline)) changedKeys.add(key);
        }
        this._setFieldSource(key, matched ? 'auto' : 'default');
      }
    }

    return lockChanges;
  },

  _reconcileTrainingForm({ mode = 'edit', changedKey = null, skipUi = false, deferReadonly = (mode === 'edit') } = {}) {
    const trainType = this.form?.model_train_type || this._activeTrainType || 'anima-lora';
    const changedKeys = new Set();

    // Stage 1: pre-rule mutual exclusions (feed into Stage 2 lock conditions)
    const preAdjustments = this._reconcilePreMutualExclusions(changedKey, mode, skipUi, changedKeys);

    // Stage 2: declarative valued locks + lockStash + soft defaultRules in topological DAG order
    const lockChanges = this._reconcileFieldRules(mode, changedKeys);

    // Stage 3: post-rule constraints, derived sync, toasts & pure DOM projections
    const postAdjustments = [];
    if (this._enforceAutomagicFusedUiConstraints({ silent: mode !== 'edit' || skipUi })) {
      changedKeys.add('automagic_fused');
      postAdjustments.push({ key: 'automagic_fused', from: true, to: false });
    }

    if (trainType === 'krea2-lora' && this._syncKrea2CacheDir?.()) {
      changedKeys.add('dataset_cache_dir');
    }
    this._syncLrTimescaleDefault?.();

    if (mode === 'edit' && !skipUi) {
      const emosensType = 'vendor.emo_optimizer.emosens.EmoSens';
      const emosensHandled = new Set();
      if (this.form.optimizer_type === emosensType) {
        const emosensItems = [];
        const gradChange = lockChanges.find(item => item.key === 'gradient_accumulation_steps');
        if (gradChange) {
          emosensHandled.add('gradient_accumulation_steps');
          emosensItems.push({ parameter: 'gradient_accumulation_steps', value: gradChange.from, required: gradChange.to });
        }
        const mpChange = preAdjustments.find(item => item.key === 'mixed_precision');
        if (mpChange) {
          emosensItems.push({ parameter: 'mixed_precision', value: mpChange.from, required: mpChange.to });
        }
        if (emosensItems.length > 0) {
          const details = emosensItems.map(item => this.t('field.emosensAdjustedValue')
            .replace('{parameter}', item.parameter)
            .replace('{value}', String(item.value))
            .replace('{required}', String(item.required)))
            .join(this.t('field.emosensConstraintSeparator'));
          this.toast(this.t('field.emosensAutoAdjusted').replace('{details}', details), 'warning');
        }
        const gpuIds = this.form.gpu_ids;
        if ((changedKey === 'optimizer_type' || changedKey === 'gpu_ids')
            && Array.isArray(gpuIds) && gpuIds.length > 1) {
          this.toast(
            this.t('field.emosensMultiGpuConflict').replace('{value}', gpuIds.join(',')),
            'warning'
          );
        }
      }

      if (changedKey) {
        const sections = this._allSections();
        const changedSection = sections.find(s => (s.fields || []).some(f => f.key === changedKey))?.key || '';
        const crossSectionNotices = lockChanges
          .filter(item => item.section && changedSection && item.section !== changedSection
            && !emosensHandled.has(item.key) && item.reasonKey
            && this._fieldShowIfMet?.(item.field) !== false)
          .map(item => {
            const label = window.trainingFieldDisplay
              ? window.trainingFieldDisplay.label(item.field, trainType, (k, fb) => this.t(k, fb)).text
              : item.key;
            return `${label}: ${this.t(item.reasonKey)}`;
          });
        if (crossSectionNotices.length > 0) {
          this.toast(crossSectionNotices.join('\n'), 'warning');
        }
      }
    }

    if (!skipUi) {
      const showIfKeys = new Set(this._allShowIfKeys?.() || []);
      const visibilityKeys = new Set();
      if (changedKey && showIfKeys.has(changedKey)) visibilityKeys.add(changedKey);
      changedKeys.forEach(k => { if (showIfKeys.has(k)) visibilityKeys.add(k); });
      visibilityKeys.forEach(k => this.showConditionalFields?.(k, { skipToml: true }));
      if (changedKeys.size > 0 && mode !== 'edit') {
        this.updateToml?.();
      } else if (visibilityKeys.size > 0 && mode === 'edit') {
        this.updateToml?.();
      }
      this.updateReadonlyStates?.(deferReadonly);
      this._refreshTrainingOptionErrors?.();
    }

    return { changedKeys, lockChanges, preAdjustments, postAdjustments };
  },

  _coerceNum(v) {
    if (typeof v === 'string' && v.trim() !== '' && !isNaN(v) && !v.includes(',')) {
      // 注意：科学计数法（如 "1e-4"）也走 Number() 转为数值。
      // 之前刻意保留为字符串会导致 TOML 写成 learning_rate="1e-4"，
      // 而 sd-scripts 经 --config_file 读 TOML 时不重跑 argparse 的 type=float，
      // 字符串 LR 直达优化器在 step() 时触发 TypeError。
      return Number(v.trim());
    }
    return v;
  },

  _automagicFusedConflicts() {
    const conflicts = [];
    const gpuIds = this.form.gpu_ids;
    const isBlank = v => v === '' || v === null || v === undefined || String(v).trim() === '';
    const accumulation = isBlank(this.form.gradient_accumulation_steps) ? 1 : this.form.gradient_accumulation_steps;
    const maxGradNorm = isBlank(this.form.max_grad_norm) ? 1 : this.form.max_grad_norm;
    const mixedPrecision = String(this.form.mixed_precision || 'bf16').toLowerCase();

    if (Number(accumulation) !== 1) {
      conflicts.push({ parameter: 'gradient_accumulation_steps', value: accumulation, required: 1 });
    }
    if (Number(maxGradNorm) !== 0) {
      conflicts.push({ parameter: 'max_grad_norm', value: maxGradNorm, required: 0 });
    }
    if (mixedPrecision === 'fp16') {
      conflicts.push({ parameter: 'mixed_precision', value: mixedPrecision, unsupported: true });
    }
    if (Array.isArray(gpuIds) && gpuIds.length > 1) {
      conflicts.push({ parameter: 'gpu_ids', value: gpuIds.join(','), singleGpu: true });
    }
    return conflicts;
  },

  _automagicFusedHasConflict(conflicts) {
    return (conflicts || this._automagicFusedConflicts()).length > 0;
  },

  _enforceAutomagicFusedUiConstraints({ silent = false } = {}) {
    if (!this.form.automagic_fused) return false;
    const conflicts = this._automagicFusedConflicts();
    if (!this._automagicFusedHasConflict(conflicts)) return false;
    this.form.automagic_fused = false;
    this._setFieldSource('automagic_fused', 'auto');
    if (!silent) {
      const details = this._automagicFusedConflictText(conflicts);
      this.toast(this.t('field.automagic_fusedAutoDisabled').replace('{details}', details), 'warning');
    }
    return true;
  },

  _automagicFusedConflictText(conflicts) {
    return conflicts.map(conflict => {
      let key = 'field.automagic_fusedConflictValue';
      if (conflict.unsupported) key = 'field.automagic_fusedConflictUnsupported';
      else if (conflict.singleGpu) key = 'field.automagic_fusedConflictSingleGpu';
      return this.t(key)
        .replace('{parameter}', conflict.parameter)
        .replace('{value}', String(conflict.value))
        .replace('{required}', String(conflict.required ?? ''));
    }).join(this.t('field.automagic_fusedConflictSeparator'));
  },

  _runPostEditFieldHooks(key, oldVal, value) {
    if (['timestep_sampling', 'weighting_scheme'].includes(key)) {
      this._refreshSubsetTimestepEditor?.();
    }
    if (key === 'train_data_dir') {
      this._syncKrea2CacheDir?.();
      if (typeof this.resetDatasetRepeatDrafts === 'function') this.resetDatasetRepeatDrafts();
      if (String(oldVal || '').trim() !== String(value || '').trim()) this._changeSubsetTimestepDataset?.();
    }
    if (key === 'dit') this.scheduleKreaDitFormatCheck?.();
    if (key === 'output_dir') this.scheduleOutputPathInfo?.();
  },

  setField(key, value, options = {}) {
    if (key.startsWith('reg__')) { this.regSetField(key.slice(5), value, options); return; }
    if (key === 'dataset_cache_dir' && this.form.model_train_type === 'krea2-lora') {
      value = this._deriveKrea2CacheDir(this.form.train_data_dir);
    }
    const oldVal = this.form[key];
    if (options.onlyIfChanged) {
      const edit = this._normalizeTrainingFieldEdit(key, value, oldVal, options);
      if (!edit) return;
      const sameValue = Object.is(edit.value, oldVal)
        || (typeof edit.value === 'number' && typeof oldVal === 'string' && oldVal.trim() !== '' && Number(oldVal) === edit.value);
      if (sameValue) return;
      value = edit.value;
    } else if (oldVal === value) {
      const field = this.findFieldDef(key);
      if (!this._fieldReadonlyState?.(field)?.locked) {
        this._setFieldSource(key, 'user');
        this._persistProfileFieldSources();
      }
      if (key === 'dit') this.scheduleKreaDitFormatCheck();
      return;
    }
    if (key === 'model_train_type' && !this._switchInProgress) {
      this._configImportRequestSeq++;
      this._scheduleTrainTypeSwitch(value);
      return;
    }
    if (!options.onlyIfChanged) {
      const edit = this._normalizeTrainingFieldEdit(key, value, oldVal, options);
      if (!edit) return;
      value = edit.value;
    }

    if (key === 'optimizer_type') {
      this._switchOptimizer(value);
    } else {
      this.form[key] = value;
      this._setFieldSource(key, 'user');
      this._reconcileTrainingForm({ mode: 'edit', changedKey: key });
    }
    if (typeof this.queueTomlPreviewChange === 'function') this.queueTomlPreviewChange(key);
    this._runPostEditFieldHooks(key, oldVal, value);
    this._refreshTrainingFieldUi(key);
  },

  _normalizeTrainingFieldEdit(key, value, oldVal, { commit = true } = {}) {
    const field = this.findFieldDef(key);
    if (field && (field.type === 'number' || field.type === 'stepper')
        && value !== '' && value !== null && value !== undefined) {
      const numVal = Number(value);
      if (!isNaN(numVal)) value = numVal;
    }

    // Enforce min/max bounds on number fields (skip empty/unset — means "disabled").
    // Defer min clamping while typing (commit: false) so multi-digit or decimal input isn't hijacked.
    if (field && field.type === 'number') {
      const constraints = this._numberConstraints(field);
      if (value === '' || value === null || value === undefined) {
        // preserve empty/unset — signals sd-scripts "not used"
      } else {
        const numVal = Number(value);
        if (!isNaN(numVal)) {
          const step = Number(constraints.step) || 0;
          const decimals = (String(step).split('.')[1] || '').length;
          if (commit && constraints.min !== undefined && numVal < constraints.min) {
            value = constraints.minExclusive && step > 0
              && (constraints.max === undefined || constraints.min + step < constraints.max)
              ? Number((constraints.min + step).toFixed(decimals))
              : constraints.min;
          }
          if (constraints.max !== undefined
              && (constraints.maxExclusive ? numVal >= constraints.max : numVal > constraints.max)) {
            value = constraints.maxExclusive && step > 0
              && (constraints.min === undefined || constraints.max - step > constraints.min)
              ? Number((constraints.max - step).toFixed(decimals))
              : constraints.max;
          }
        }
      }
    }

    const readonlyState = field && typeof this._fieldReadonlyState === 'function'
      ? this._fieldReadonlyState(field)
      : { locked: false, reasonKey: '' };
    if (readonlyState.locked && value !== oldVal) {
      if (readonlyState.reasonKey) this.toast(this.t(readonlyState.reasonKey), 'warning');
      return null;
    }

    // Normalize a manual LoKr factor of 0 to LyCORIS's automatic value, -1.
    if (key === 'lokr_factor' && value !== '' && value !== null && value !== undefined) {
      const factor = Number(value);
      if (factor === 0) value = -1;
    }

    return { value };
  },

  _refreshTrainingFieldPreviews(key) {
    if (this.timestepPreviewOpen && [
      'timestep_sampling', 'sigmoid_scale', 'discrete_flow_shift', 'weighting_scheme',
      'logit_mean', 'logit_std', 'timestep_cutoff', 'timestep_uniform_ratio', 'mode_scale', 'resolution', 'min_timestep', 'max_timestep', 'preserve_distribution_shape'
    ].includes(key)) {
      this.refreshTimestepPreview();
    }
    if (this.lrPreviewOpen && [
      'model_train_type', 'optimizer_type', 'learning_rate', 'unet_lr', 'text_encoder_lr',
      'lr_scheduler', 'lr_warmup_steps', 'lr_scheduler_num_cycles', 'lr_scheduler_power',
      'lr_decay_steps', 'lr_scheduler_timescale', 'lr_scheduler_min_lr_ratio',
      'warmup_type', 'decay_type', 'step_rules',
      'network_module', 'lycoris_algo', 'enable_loraplus', 'loraplus_lr_ratio',
      'network_train_unet_only', 'network_train_text_encoder_only', 'adafactor_relative_step',
      'krea_adafactor_relative_step', 'krea_training_duration_mode', 'max_train_steps'
    ].includes(key)) {
      this.refreshLrPreview();
    }
  },

  _refreshTrainingFieldUi(key) {
    this._refreshTrainingFieldPreviews(key);
    // The error node is reactive; rebuilding the form here would replace the
    // focused input after its first corrected keystroke.
    if (this.formErrors && this.formErrors[key]) {
      this.formErrors[key] = null;
    }
    this._refreshTrainingOptionErrors();
    // Capture the final state after all synchronous field dependencies settle.
    const rawForm = window.Alpine?.raw ? window.Alpine.raw(this.form) : this.form;
    this.pushHistory({ ...rawForm });
    this.updateTomlDebounced();
  },

  _OUTPUT_NAME_SHORT_OPTIMIZERS: Object.freeze({
    prodigyplusschedulefree: 'ppsf',
    adamwschedulefree: 'adamwsf',
    automagic3: 'automagic',
    automagic4: 'automagic4',
  }),

  _OUTPUT_NAME_GENERIC_DIRS: Object.freeze(new Set([
    'train', 'traindata', 'traindir', 'training', 'trainingdata',
    'dataset', 'datasets', 'data', 'img', 'imgs', 'image', 'images',
    'input', 'inputs', 'raw', 'src', 'source', 'pic', 'pics', 'picture', 'pictures',
    'file', 'files', 'lora', 'loras', 'kohya', 'reg', 'regdata', 'regularization',
    'output', 'outputs', 'work', 'workspace', 'project', 'projects',
    'temp', 'tmp', 'newfolder',
    '训练', '训练集', '训练数据', '训练图片', '数据集', '数据', '图片', '图像', '素材', '原图', '新建文件夹', '输出',
    '学習', '学習データ', 'データセット', '画像',
  ])),

  _OUTPUT_NAME_IGNORED_PARENTS: Object.freeze(new Set([
    'users', 'user', 'home', 'desktop', 'documents', 'downloads',
    'appdata', 'programfiles', 'windows', 'mnt', 'media', 'volumes', 'root',
    'lorascriptsanima', 'lorascripts', 'sdscripts', 'musubituner',
    'comfyui', 'webui', 'stablediffusion', 'sdwebui', 'forge',
  ])),

  _OUTPUT_NAME_GENERIC_SUBSETS: Object.freeze(new Set([
    '1girl', '1boy', 'girl', 'boy', 'woman', 'man', 'person', 'people',
    'character', 'char', 'style', 'concept', 'object', 'subject',
    'main', 'default', 'base', 'general', 'misc', 'other', 'test', 'demo', 'sample', 'subset',
  ])),

  _shortOutputNameOptimizer(raw) {
    const optimizer = String(raw || '').split('.').pop().toLowerCase().replace(/[^a-z0-9]/g, '');
    return this._OUTPUT_NAME_SHORT_OPTIMIZERS[optimizer] || optimizer;
  },

  _sanitizeOutputNameBase(raw) {
    let value = String(raw || '').trim();
    if (!value || ['.', '..'].includes(value) || /^[a-z]:$/i.test(value)) return '';
    // Only strip Kohya 1..999 repeat prefixes; keep 4-digit years such as 2026_name.
    const match = value.match(/^\d{1,3}_(.+)$/);
    if (match && match[1].trim()) value = match[1].trim();
    value = value.replace(/[<>:"/\\|?*\x00-\x1f]/g, '_').replace(/[. ]+$/, '').trim();
    return ['.', '..'].includes(value) ? '' : value;
  },

  _matchesOutputNameWordList(name, wordSet, allowNumberedSuffix = false) {
    const token = String(name || '').trim().toLowerCase().replace(/[\s\-_]+/g, '');
    if (!token) return true;
    if (wordSet.has(token)) return true;
    if (!allowNumberedSuffix) return false;
    const stripped = token.replace(/\d+$/, '');
    return stripped.length > 0 && wordSet.has(stripped);
  },

  _isGenericOutputDir(name) {
    return this._matchesOutputNameWordList(name, this._OUTPUT_NAME_GENERIC_DIRS, true);
  },

  _isIgnoredOutputParent(name) {
    return this._matchesOutputNameWordList(name, this._OUTPUT_NAME_IGNORED_PARENTS, false);
  },

  _isGenericOutputSubset(name) {
    return this._matchesOutputNameWordList(name, this._OUTPUT_NAME_GENERIC_SUBSETS, false);
  },

  _outputNameSuffix() {
    const f = this.form;
    const shortOptimizer = this._shortOutputNameOptimizer(f.optimizer_type);
    const lycoris = f.network_module === 'lycoris.kohya';
    const algorithm = lycoris ? f.lycoris_algo : {
      'networks.lora': 'lora', 'networks.lora_anima': 'lora',
      'networks.lora_generic': 'lora', 'networks.lora_krea2': 'lora',
      'networks.loha': 'loha', 'networks.lokr': 'lokr',
    }[f.network_module];
    if (!shortOptimizer || !['lora', 'loha', 'lokr'].includes(algorithm)) return '';
    const full = algorithm === 'lokr' && lycoris && f.full_matrix === true;
    const dim = this._fieldQuickActionNumber(f.network_dim, this._fieldDefinition('network_dim'));
    if (!full && dim === null) return '';
    let size = full ? 'full' : `dim${dim}`;
    if (algorithm === 'lokr') {
      // An empty factor uses the training default; full_matrix only applies to LyCORIS.
      const factor = this._fieldQuickActionNumber(f.lokr_factor === '' ? -1 : (f.lokr_factor ?? -1));
      if (factor === null || !Number.isInteger(factor) || (factor !== -1 && factor < 1)) return '';
      size = `f${factor === -1 ? 'auto' : factor}${size}`;
    }
    const algorithmSuffix = algorithm === 'lora' ? '' : `_${algorithm}`;
    return `_${shortOptimizer}${algorithmSuffix}_${size}`;
  },

  _outputNameDatasetBase() {
    const rawDir = String(this.form.train_data_dir || '').trim();
    const normalizedPath = rawDir.replace(/\\/g, '/').replace(/\/+$/, '');
    const segments = normalizedPath
      .split('/')
      .filter(seg => seg && seg !== '.' && seg !== '..' && !/^[a-z]:$/i.test(seg));
    const leafClean = this._sanitizeOutputNameBase(segments.at(-1) || '');
    if (leafClean && !this._isGenericOutputDir(leafClean)) return leafClean;

    let parentBase = '';
    const minParentIdx = Math.max(0, segments.length - 4);
    for (let i = segments.length - 2; i >= minParentIdx; i--) {
      const seg = this._sanitizeOutputNameBase(segments[i]);
      if (!seg) continue;
      if (this._isIgnoredOutputParent(seg)) break;
      if (this._isGenericOutputDir(seg)) continue;
      parentBase = seg;
      break;
    }

    const estimateMatchesDir = !this._stepEstimateTrainDataDir || this._stepEstimateTrainDataDir === rawDir;
    const trainSubsets = estimateMatchesDir
      ? ((this.stepEstimate && this.stepEstimate.subsets) || []).filter(s => s && !s.is_reg)
      : [];
    const sortedSubsets = [...trainSubsets].sort((a, b) =>
      (Number(b.sample_count || 0) - Number(a.sample_count || 0))
      || (Number(b.image_count || 0) - Number(a.image_count || 0))
    );
    const meaningfulSubsets = [];
    const fallbackSubsets = [];
    sortedSubsets.forEach(subset => {
      const clean = this._sanitizeOutputNameBase(subset.name);
      if (!clean || this._isGenericOutputDir(clean)) return;
      if (this._isGenericOutputSubset(clean)) fallbackSubsets.push(clean);
      else meaningfulSubsets.push(clean);
    });

    if (trainSubsets.length === 1 && meaningfulSubsets.length === 1) {
      return meaningfulSubsets[0];
    }
    return parentBase || meaningfulSubsets[0] || fallbackSubsets[0] || '';
  },

  suggestedOutputName() {
    const suffix = this._outputNameSuffix();
    if (!suffix) return '';
    const datasetBase = this._outputNameDatasetBase();
    return datasetBase ? `${datasetBase}${suffix}` : '';
  },

  applySuggestedOutputName() {
    const suggestion = this.suggestedOutputName();
    if (!suggestion) return;
    this.setField('output_name', suggestion);
  },

  // Declarative numeric shortcuts: { label, source, factor?, offset? } or { label, value }.
  // Read at click time; never establish a persistent link between two fields.
  _fieldQuickActionNumber(raw, field = null) {
    if (!['number', 'string'].includes(typeof raw) || String(raw).trim() === '') return null;
    const value = Number(raw);
    if (!Number.isFinite(value)) return null;
    if (!field || !['number', 'stepper'].includes(field.type)) return value;
    const constraints = this._numberConstraints(field);
    if (constraints.min !== undefined && (value < constraints.min
      || (constraints.minExclusive && value === constraints.min))) return null;
    if (constraints.max !== undefined && (value > constraints.max
      || (constraints.maxExclusive && value === constraints.max))) return null;
    const step = Number(constraints.step || 1);
    if (step > 0) {
      if (Number.isInteger(step) && !Number.isInteger(value)) return null;
      const steps = (value - Number(constraints.min ?? 0)) / step;
      if (Math.abs(steps - Math.round(steps)) > 1e-9) return null;
    }
    return value;
  },

  fieldQuickActionValue(key, index) {
    const field = this._fieldDefinition(key);
    const action = field?.quickActions?.[index];
    if (!action || !['number', 'stepper'].includes(field.type) || field.readonly
        || this._fieldReadonlyState?.(field)?.locked) return null;
    const source = action.source ? this._fieldDefinition(action.source) : null;
    if (action.source && !source) return null;
    const raw = action.source ? this.form[action.source] : action.value;
    const number = this._fieldQuickActionNumber(raw, source);
    if (number === null) return null;
    const factor = action.factor ?? 1;
    const offset = action.offset ?? 0;
    if (typeof factor !== 'number' || !Number.isFinite(factor)
        || typeof offset !== 'number' || !Number.isFinite(offset)) return null;
    return this._fieldQuickActionNumber(number * factor + offset, field);
  },

  fieldQuickActionTitle(key, index) {
    const field = this._fieldDefinition(key);
    const action = field?.quickActions?.[index];
    if (!action) return '';
    const source = action.source || String(action.value);
    const formula = `${source}${action.factor !== undefined && action.factor !== 1 ? ` × ${action.factor}` : ''}${action.offset ? ` ${action.offset < 0 ? '−' : '+'} ${Math.abs(action.offset)}` : ''}`;
    const value = this.fieldQuickActionValue(key, index);
    return value === null
      ? `${key} ← ${formula}: ${this.t('common.fieldQuickActionUnavailable')}`
      : `${this.t('common.setFieldValue').replace('{field}', key).replace('{value}', String(value))} (${formula})`;
  },

  applyFieldQuickAction(key, index) {
    const value = this.fieldQuickActionValue(key, index);
    if (value !== null) this.setField(key, value);
  },

  stepField(key, delta) {
    const raw = this.form[key];
    if (key === 'vram_limit_fraction' && (raw === '' || raw === null || raw === undefined)) {
      if (delta > 0) this.setField(key, 0.9);
      return;
    }
    const current = Number(raw) || 0;
    const field = this.findFieldDef(key);
    const constraints = this._numberConstraints(field);
    const step = constraints.step || 1;
    let newVal = current + delta;
    if (key === 'lokr_factor' && newVal === 0) newVal = delta > 0 ? 1 : -1;
    if (constraints.min !== undefined && newVal < constraints.min) newVal = constraints.min;
    if (constraints.max !== undefined && newVal > constraints.max) newVal = constraints.max;
    // Fix floating-point drift (e.g. 0.1 + 0.2 = 0.30000000000000004)
    const decimals = (String(step).split('.')[1] || '').length;
    newVal = Number(newVal.toFixed(decimals));
    if ((constraints.minExclusive && newVal <= constraints.min)
      || (constraints.maxExclusive && newVal >= constraints.max)) return;
    this.setField(key, newVal);
  },

  _resolveFieldDefault(
    key,
    defaults = this._baseDefaults(this.form.model_train_type || this._activeTrainType || 'anima-lora'),
  ) {
    if (key === 'lr_scheduler_timescale') return { value: this._defaultLrTimescale(), source: 'default' };
    const field = this._fieldDefinition?.(key);
    const activeLock = field ? this._activeValuedLock?.(field) : null;
    if (activeLock) {
      return { value: activeLock.value, source: 'auto' };
    }
    const matched = this._matchedDefaultRule(field);
    if (matched) {
      return { value: matched.value, source: 'auto' };
    }
    const value = Object.prototype.hasOwnProperty.call(defaults, key)
      ? cloneDefaultValue(defaults[key])
      : '';
    return { value, source: 'default' };
  },
};
})();
