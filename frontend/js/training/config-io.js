/* Training YAML/TOML import/export. */
window.trainingConfigIoMixin = {
  _trainingDocumentId: null,
  _configImportRequestSeq: 0,

  async downloadConfig() {
    try {
      if (!await this.ensureKreaDitFormat()) return;
      const response = await fetch(window.animaUrl('/api/training/export-config'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          form: this._collectTrainingFormSnapshot(),
          document_id: this._trainingDocumentId || null,
        }),
      });
      const data = await response.json();
      if (data.status !== 'success' || !data.data || !data.data.content) {
        throw new Error(this.localizeApiError?.(data, 'common.exportFailed') || data.message || this.t('common.exportFailed'));
      }
      const blob = new Blob([data.data.content], { type: 'application/yaml;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = data.data.filename || 'training.yaml';
      a.click();
      URL.revokeObjectURL(url);
      this._trainingDocumentId = data.data.document_id || this._trainingDocumentId || null;
      this.toast(this.t('common.downloaded'));
    } catch (error) {
      this.toast(this.t('common.requestFailed') + ': ' + error.message, 'error');
    }
  },

  importConfigFile() {
    document.getElementById('configFileInput').click();
  },

  // Check the original draft up to commit. A cross-profile commit replaces it
  // deliberately, so the next-tick check tracks the new form instead.
  _beginConfigImport() {
    const seq = ++this._configImportRequestSeq;
    const route = this.currentRoute, routeSeq = this._routeTransitionSeq;
    const form = this.form, type = form?.model_train_type, session = this._trainingSessionRoute;
    const isLatest = () => seq === this._configImportRequestSeq;
    const isCurrent = () => isLatest() && route === this.currentRoute && routeSeq === this._routeTransitionSeq;
    const sourceIsCurrent = () => isCurrent() && this.form === form
      && form?.model_train_type === type && this._trainingSessionRoute === session;
    const ready = async () => {
      const caps = await this.loadSystemCapabilities();
      if (!sourceIsCurrent()) return false;
      if (!caps) this.toast(this.t('common.importCapabilitiesFailed'), 'error');
      return !!caps;
    };
    return { isLatest, isCurrent, sourceIsCurrent, ready };
  },

  _sanitizeImportedCapabilities(imported, defaults, trainType) {
    const adjustments = [];
    const caps = this.systemCapabilities;
    const backend = String(caps?.backend || '').toLowerCase();
    const record = (key, nextValue) => {
      const prevValue = imported[key];
      if (prevValue === nextValue) return;
      imported[key] = nextValue;
      adjustments.push({ key, from: prevValue, to: nextValue });
    };

    const xformersUnsupported = this._envComponentState?.('xformers')?.blocked;
    const flashUnsupported = this._envComponentState?.('flash_attn')?.blocked;
    const tritonUnsupported = this._envComponentState?.('triton')?.blocked;
    const bnbUnavailable = caps?.capabilities?.bitsandbytes_8bit?.available === false;

    if (trainType === 'sdxl-lora' && imported.xformers === true && xformersUnsupported) {
      record('xformers', false);
      if (imported.sdpa !== true) {
        imported.sdpa = true;
        adjustments.push({ key: 'sdpa', from: false, to: true });
      }
    }
    if (Object.hasOwn(imported, 'attn_mode')) {
      if (imported.attn_mode === 'flash' && flashUnsupported) record('attn_mode', 'torch');
      else if (imported.attn_mode === 'xformers' && xformersUnsupported) record('attn_mode', 'torch');
    }
    if (Object.hasOwn(imported, 'krea_attention_backend')) {
      if (imported.krea_attention_backend === 'flash_attn' && flashUnsupported) record('krea_attention_backend', 'sdpa');
      else if (imported.krea_attention_backend === 'xformers' && xformersUnsupported) record('krea_attention_backend', 'sdpa');
    }
    for (const key of ['compile', 'torch_compile']) {
      if (tritonUnsupported && imported[key] === true && this._compileUsesInductor(key, imported)) record(key, false);
    }
    if (imported.convrot_int8_bwd === 'int8' && tritonUnsupported) {
      record('convrot_int8_bwd', 'bf16');
    }
    if (bnbUnavailable && Object.hasOwn(imported, 'optimizer_type')
        && this._isBitsandbytes8bitOptimizer?.(imported.optimizer_type)) {
      record('optimizer_type', defaults.optimizer_type || 'AdamW');
    }
    if (this._lycorisKernelBlocked?.(imported.lycoris_kernel_backend)) {
      record('lycoris_kernel_backend', defaults.lycoris_kernel_backend || 'auto');
    }
    if ((backend === 'rocm' || backend === 'cpu') && imported.automagic_use_triton === true) {
      record('automagic_use_triton', false);
    }
    if ((backend === 'rocm' || backend === 'cpu') && ['anima-lora', 'moss-image-lora', 'krea2-lora'].includes(trainType)) {
      if (imported.cuda_allow_tf32 === true) record('cuda_allow_tf32', false);
      if (imported.cuda_cudnn_benchmark === true) record('cuda_cudnn_benchmark', false);
    }
    return adjustments;
  },

  _formatImportCapabilityAdjustments(adjustments = this._lastConfigImportAdjustedFields) {
    if (!Array.isArray(adjustments) || !adjustments.length) return '';
    return adjustments.map(item => `${item.key} → ${item.to}`).join(', ');
  },

  _applyImportedFlatConfig(parsed, isCurrent, options = {}) {
    if (!isCurrent) isCurrent = this._beginConfigImport().isLatest;
    let targetForm = this.form;
    const canApply = () => isCurrent() && this.form === targetForm;
    if (!canApply()) return Promise.resolve(false);
    parsed = this._normalizeLegacyLoraMuonForm
      ? this._normalizeLegacyLoraMuonForm(parsed)
      : parsed;
    const targetRoute = this.currentRoute?.startsWith('train-') ? this.currentRoute : 'train-basic';
    const validTypes = new Set((this.trainTypes || []).map(item => item.v));
    const currentType = String(this.form && this.form.model_train_type || 'anima-lora');
    const importedType = String(parsed.model_train_type || currentType);
    if (!validTypes.has(importedType)) throw new Error(this.t('common.unsupportedTrainingType').replace('{type}', () => importedType));
    if (Object.hasOwn(parsed, 'preview_loras') && this._normalizePreviewLoras) {
      parsed = { ...parsed, preview_loras: this._normalizePreviewLoras(parsed.preview_loras) };
    }
    const migrated = { ...(this._migrateSdOptionModes ? this._migrateSdOptionModes(parsed, importedType) : parsed) };
    // Validate supplied selections before profile switching or draft persistence.
    // Draft recovery may use defaults; an import must report unsupported values.
    window.getVisibleSections(importedType).forEach(section => {
      (section.fields || []).forEach(field => {
        if (field.type !== 'select' || !Object.hasOwn(migrated, field.key)) return;
        if (typeof this._canonicalizeSelectValue === 'function') {
          migrated[field.key] = this._canonicalizeSelectValue(field, migrated[field.key]);
        }
        const validValues = this._profileSelectValues(field, importedType);
        if (!validValues.length) return;
        if (!validValues.includes(migrated[field.key])) {
          throw new Error(this.t('common.unsupportedConfigOption')
            .replace('{field}', () => field.key).replace('{value}', () => JSON.stringify(migrated[field.key])));
        }
      });
    });
    const applyValues = () => {
      if (!canApply() || (this.form.model_train_type || 'anima-lora') !== importedType) return false;
      const defaults = this._buildFormDefaults(importedType);
      const validKeys = new Set(['model_train_type']);
      window.getVisibleSections(importedType).forEach(section => {
        (section.fields || []).forEach(field => validKeys.add(field.key));
      });
      const imported = {};
      this._lastConfigImportIgnoredFields = Object.keys(parsed).filter(key =>
        !validKeys.has(key === 'prompt_file' ? 'sample_prompts' : key));
      Object.entries(migrated).forEach(([key, value]) => {
        if (validKeys.has(key)) imported[key] = value;
      });
      const adjustments = options?.skipCapabilityAdjust
        ? []
        : this._sanitizeImportedCapabilities(imported, defaults, importedType);
      this._lastConfigImportAdjustedFields = adjustments;
      const adjustedKeys = new Set(adjustments.map(item => item.key));
      const importSourceKeys = Object.keys(imported).filter(key => !adjustedKeys.has(key));
      this.form = { ...defaults, ...imported, model_train_type: importedType };
      this._markTrainingDraftEdited?.(importedType);
      this._optimizerDrafts = { ...this._optimizerDrafts, [importedType]: {} };
      this._resetProfileLockStash?.(importedType);
      this._activeTrainType = importedType;
      this._replaceProfileFieldSources(importedType, defaults, importSourceKeys, 'import');
      adjustments.forEach(({ key }) => {
        if (this.form[key] !== defaults[key]) this._setFieldSource(key, 'auto', importedType);
      });
      this._normalizeProfileSelectValues(importedType, defaults);
      this.formDefaults = { ...defaults };
      const reconciled = this._reconcileTrainingForm?.({ mode: 'import', skipUi: true });
      if (reconciled && !options?.skipCapabilityAdjust) {
        const forced = [
          ...(reconciled.preAdjustments || []),
          ...(reconciled.lockChanges || []),
          ...(reconciled.postAdjustments || []),
        ];
        forced.forEach(({ key, from, to, field }) => {
          if (!Object.hasOwn(imported, key) || adjustedKeys.has(key)) return;
          const def = field || this._fieldDefinition?.(key, importedType);
          if ((key === 'text_encoder_lr' || key === 'unet_lr') && from === ''
              && def && this._fieldShowIfMet?.(def) === false) {
            return;
          }
          adjustedKeys.add(key);
          adjustments.push({ key, from, to });
        });
      }
      if (importedType === 'krea2-lora') this._syncKrea2CacheDir();
      this._captureProfileDraft(importedType, this.form, defaults);
      // Edits after an import must undo within that configuration's dataset.
      this.formHistory = [{ ...this.form }];
      this.formHistoryIdx = 0;
      this.rebuildForm({ skipReconcile: true });
      this.updateToml();
      this._captureProfileDraft(importedType, this.form, defaults);
      // History reuse may happen away from the training route.
      if (this.currentRoute?.startsWith('train-') || this._trainingSessionRoute === targetRoute) {
        this._persistProfileDrafts(targetRoute);
        this._persistProfileFieldSources(targetRoute);
      }
      if (this.currentRoute && typeof localStorage !== 'undefined') {
        this._persistActiveTrainingForm(targetRoute);
      }
      return this.form;
    };

    if (importedType !== currentType) {
      this._switchInProgress = true;
      try { this.switchTrainType(importedType); }
      finally { this._switchInProgress = false; }
      targetForm = this.form;
      if (typeof this.$nextTick === 'function') {
        return new Promise((resolve, reject) => this.$nextTick(() => {
          try { resolve(applyValues()); } catch (error) { reject(error); }
        }));
      }
    }
    return Promise.resolve(applyValues());
  },

  handleConfigFileImport(event) {
    const file = event.target.files[0];
    if (!file) return;
    const { isCurrent, sourceIsCurrent, ready } = this._beginConfigImport();
    const form = this.form;
    const modelTrainType = this.form?.model_train_type || 'anima-lora';
    const reader = new FileReader();
    reader.onload = async (e) => {
      if (!sourceIsCurrent()) return;
      let importForm = form, importProfile = modelTrainType;
      try {
        const r = await fetch(window.animaUrl('/api/training/parse-config'), {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ content: e.target.result, model_train_type: modelTrainType })
        });
        const d = await r.json();
        if (!sourceIsCurrent()) return;
        if (d.status !== 'success') {
          throw new Error(this.localizeApiError?.(d, 'common.parseError') || d.message || this.t('common.parseError'));
        }
        const parsed = d.data.data || {};
        if (Object.keys(parsed).length === 0) throw new Error(this.t('common.invalidToml'));
        if (!await ready() || !sourceIsCurrent()) return;
        let applying;
        try { applying = this._applyImportedFlatConfig(parsed, isCurrent); }
        finally { importForm = this.form; importProfile = this.form?.model_train_type; }
        const applied = await applying;
        if (applied === false || !isCurrent() || (applied && this.form !== applied)) return;
        this.dismissHistoryReuse?.();
        this._trainingDocumentId = d.data.document_id || null;
        const ignored = this._lastConfigImportIgnoredFields || [];
        const adjusted = this._lastConfigImportAdjustedFields || [];
        const warnings = [];
        if (adjusted.length) {
          warnings.push(this.t('common.importedWithCapabilityAdjustments').replace('{items}', this._formatImportCapabilityAdjustments(adjusted)));
        }
        if (ignored.length) {
          warnings.push(this.t('common.importedWithIgnoredFields').replace('{fields}', ignored.join(', ')));
        }
        if (warnings.length) {
          this.toast(warnings.join('\n'), 'warning');
        } else {
          this.toast(this.t('common.imported'));
        }
      } catch (err) {
        if (isCurrent() && this.form === importForm && this.form?.model_train_type === importProfile) {
          this.toast(this.t('common.parseError') + ': ' + err.message, 'error');
        }
      }
    };
    reader.onerror = () => {
      if (sourceIsCurrent()) this.toast(this.t('common.parseError') + ': ' + (reader.error?.message || this.t('common.requestFailed')), 'error');
    };
    reader.readAsText(file);
    event.target.value = '';
  },

};
