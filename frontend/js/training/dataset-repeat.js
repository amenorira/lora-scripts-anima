// 数据集子集重复次数面板（= 目录名的数字前缀，sd-scripts 开训时才解析）。
// 与 training-lr-preview.js / training-shape-preview.js 同属训练表单的功能面板 mixin。
window.datasetRepeatMixin = {
  // 一行草稿的合法性、改后的次数、改后的目录名都在这里判定一次，其余取值方法都从它派生。
  // 表格每格都会求值。直接传入 subset 对象可省去按名字查找。
  datasetRepeatParse(subset) {
    const current = Number(subset.repeats || 0);
    const raw = String(this.datasetRepeatInputValue(subset)).trim();
    if (!/^\d+$/.test(raw)) return { state: 'invalid', repeats: current, nextName: '' };
    const repeats = Number(raw);
    if (repeats < 1 || repeats > 999) return { state: 'invalid', repeats: current, nextName: '' };
    if (repeats === current) return { state: 'clean', repeats: current, nextName: '' };
    const separator = subset.name.indexOf('_');
    return {
      state: 'dirty',
      repeats,
      // 目录名不带下划线时给不出合法新名，留空不预览，交给后端报明确的命名错误。
      nextName: separator < 0 ? '' : `${repeats}_${subset.name.slice(separator + 1)}`,
    };
  },

  datasetRepeatLocked(allowWhileStarting = false) {
    return !!(this.trainingActive || this.isTraining || (!allowWhileStarting && this.trainingStarting));
  },

  datasetRepeatStaleDir() {
    return !!(this._stepEstimateTrainDataDir && this._stepEstimateTrainDataDir !== this._datasetRepeatCurrentDir());
  },

  // 应用/重算在途时目录名正在变，中途再发请求会找不到子集。
  datasetRepeatReadOnly(allowWhileStarting = false) {
    return this.datasetRepeatLocked(allowWhileStarting) || !!this.datasetRepeatApplying;
  },

  datasetRepeatFailureText() {
    const failure = this.datasetRepeatFailure;
    return failure?.dir === String(this.form.train_data_dir || '').trim() ? failure.message : '';
  },

  datasetRepeatSubsets() {
    // 切换目录且新目录尚未扫描完成时，不展示旧目录的子集列表。
    if (this.datasetRepeatStaleDir()) return [];
    return ((this.stepEstimate && this.stepEstimate.subsets) || []).filter(subset => !subset.is_reg);
  },

  _datasetRepeatCurrentDir() {
    return String(this.form?.train_data_dir || '').trim();
  },

  _datasetRepeatActiveDrafts() {
    if (this.datasetRepeatDraftDir != null && this.datasetRepeatDraftDir !== this._datasetRepeatCurrentDir()) {
      return {};
    }
    return this.datasetRepeatDrafts || {};
  },

  datasetRepeatInputValue(subset) {
    const drafts = this._datasetRepeatActiveDrafts();
    return Object.prototype.hasOwnProperty.call(drafts, subset.name)
      ? drafts[subset.name]
      : String(Number(subset.repeats || 0));
  },

  datasetRepeatDisplayPrefix(subset) {
    const name = String(subset?.name || '');
    const separator = name.indexOf('_');
    if (separator < 0) return '';
    const parsed = this.datasetRepeatParse(subset);
    return parsed.state === 'dirty' ? String(parsed.repeats) : name.slice(0, separator);
  },

  datasetRepeatDisplayRest(subset) {
    const name = String(subset?.name || '');
    const separator = name.indexOf('_');
    return separator < 0 ? name : name.slice(separator);
  },

  datasetRepeatRowTitle(subset) {
    const parsed = this.datasetRepeatParse(subset);
    if (parsed.state === 'dirty') {
      return this._datasetRepeatText('datasetRepeat.originalFolder', { name: subset.name });
    }
    return String(subset?.name || '');
  },

  datasetRepeatHasMultiple() {
    return this.datasetRepeatSubsets().length > 1;
  },

  // 草稿生效后的采样数（图片数 × 生效 repeat），表格、合计、占比共用这一处算法。
  datasetRepeatSamples(subset) {
    return Number(subset.image_count || 0) * this.datasetRepeatParse(subset).repeats;
  },

  datasetRepeatSampleText(subset) {
    return String(this.datasetRepeatSamples(subset));
  },

  datasetRepeatTotalSamples() {
    return this.datasetRepeatSubsets().reduce((sum, subset) => sum + this.datasetRepeatSamples(subset), 0);
  },

  datasetRepeatImagesLabel() {
    const subsets = this.datasetRepeatSubsets();
    if (!subsets.length) return '';
    const count = subsets.reduce((sum, subset) => sum + Number(subset.image_count || 0), 0);
    return this._datasetRepeatText('datasetRepeat.imagesCount', { count });
  },

  datasetRepeatSamplesLabel() {
    const subsets = this.datasetRepeatSubsets();
    if (!subsets.length) return '';
    return this._datasetRepeatText('datasetRepeat.samplesCount', { count: this.datasetRepeatTotalSamples() });
  },

  // 与 backend/training/datasets/step_estimator.py::_registered_dataset_subsets 对齐：
  // 首轮按完整重复组注册（可能超过目标值），不足时按单张图逐轮补齐至目标值。
  _datasetRepeatRegSamples(regSubsets, targetSamples) {
    if (!regSubsets.length || targetSamples <= 0) return 0;
    let total = 0;
    let registered = 0;
    for (const subset of regSubsets) {
      const images = Math.max(0, Number(subset.image_count || 0) + Number(subset.unused_images || 0));
      const repeats = Math.max(1, Number(subset.repeats || 1));
      if (!images) continue;
      if (total >= targetSamples) break;
      const take = Math.min(images, Math.ceil((targetSamples - total) / repeats));
      total += take * repeats;
      registered += take;
    }
    return registered > 0 ? Math.max(total, targetSamples) : 0;
  },

  datasetRepeatStepDelta() {
    const est = this.stepEstimate;
    const subsets = this.datasetRepeatSubsets();
    if (!est || !subsets.length) return 0;
    const applied = subsets.reduce((sum, subset) => sum + Number(subset.sample_count || 0), 0);
    const preview = this.datasetRepeatTotalSamples();
    if (applied === preview) return 0;
    const batchSize = Math.max(1, Number(est.batch_size || 1));
    // 开启分桶且 batch_size > 1 时，步数由每个桶独立向上取整求和决定，单凭总样本无法确定准确增减方向。
    if (est.enable_bucket && batchSize > 1) return 0;
    const regSubsets = (est.subsets || []).filter(subset => subset.is_reg);
    const appliedTotal = applied + this._datasetRepeatRegSamples(regSubsets, applied);
    const previewTotal = preview + this._datasetRepeatRegSamples(regSubsets, preview);
    const gradAccum = Math.max(1, Number(est.gradient_accumulation_steps || 1));
    const gpuProcs = Math.max(1, Number(est.gpu_processes || 1));
    const epochs = Math.max(1, Number(est.epochs || 1));
    const denom = batchSize * gradAccum * gpuProcs;
    return (Math.ceil(previewTotal / denom) - Math.ceil(appliedTotal / denom)) * epochs;
  },

  datasetRepeatStepDeltaLabel() {
    const delta = this.datasetRepeatStepDelta();
    if (!delta) return '';
    return this._datasetRepeatText('datasetRepeat.stepDelta', {
      delta: `${delta > 0 ? '+' : ''}${delta}`,
    });
  },

  datasetRepeatShare(subset) {
    const total = this.datasetRepeatTotalSamples();
    if (total <= 0) return '';
    return `${((this.datasetRepeatSamples(subset) / total) * 100).toFixed(1)}%`;
  },

  datasetRepeatPendingChanges() {
    const changes = [];
    this.datasetRepeatSubsets().forEach(subset => {
      const parsed = this.datasetRepeatParse(subset);
      if (parsed.state === 'dirty') changes.push({ name: subset.name, repeats: parsed.repeats });
    });
    return changes;
  },

  datasetRepeatDirtyCount() {
    return this.datasetRepeatPendingChanges().length;
  },

  // 只要存了草稿就算数（含非法草稿）：重置按钮据此启用，否则非法草稿只能靠重新输入清掉。
  datasetRepeatHasDraft() {
    return Object.keys(this._datasetRepeatActiveDrafts()).length > 0;
  },

  datasetRepeatHasInvalidRow() {
    return this.datasetRepeatSubsets().some(subset => this.datasetRepeatParse(subset).state === 'invalid');
  },

  datasetRepeatCanApply(allowWhileStarting = false) {
    return !this.datasetRepeatReadOnly(allowWhileStarting)
      && !this.datasetRepeatHasInvalidRow()
      && this.datasetRepeatDirtyCount() > 0;
  },

  datasetRepeatApplyLabel() {
    const count = this.datasetRepeatDirtyCount();
    const label = this.t('datasetRepeat.apply');
    return count ? `${label} (${count})` : label;
  },

  // 无数据时才让位给提示文案：重算期间保留现有行，免得目录名闪一下再回来。
  datasetRepeatShowList() {
    return this.datasetRepeatSubsets().length > 0;
  },

  datasetRepeatEmptyText() {
    if (!String(this.form.train_data_dir || '').trim()) return this.t('datasetRepeat.selectDir');
    if (this.stepEstimateLoading || this.datasetRepeatStaleDir()) return this.t('datasetRepeat.loading');
    if (this.stepEstimateError) return this.stepEstimateErrorText();
    return this.t('datasetRepeat.noSubsets');
  },

  // 草稿等于磁盘值就删掉，否则会留下一条清不掉的空草稿记录。
  setDatasetRepeatDraft(subset, rawValue) {
    const next = { ...this._datasetRepeatActiveDrafts() };
    const raw = String(rawValue ?? '');
    if (raw.trim() === String(Number(subset.repeats || 0))) delete next[subset.name];
    else next[subset.name] = raw;
    this.datasetRepeatDrafts = next;
    this.datasetRepeatDraftDir = Object.keys(next).length ? this._datasetRepeatCurrentDir() : null;
  },

  stepDatasetRepeat(subset, delta, event = null) {
    const step = event?.shiftKey ? delta * 5 : delta;
    const parsed = this.datasetRepeatParse(subset);
    const current = parsed.state === 'invalid' ? Number(subset.repeats || 0) || 1 : parsed.repeats;
    this.setDatasetRepeatDraft(subset, String(Math.min(999, Math.max(1, current + step))));
  },

  handleDatasetRepeatKeydown(subset, event) {
    if (event.isComposing) return;
    if (event.key === 'Enter') {
      event.preventDefault();
      this.applyDatasetRepeatChanges();
    } else if (event.key === 'Escape') {
      event.preventDefault();
      this.resetDatasetRepeatDrafts();
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      this.stepDatasetRepeat(subset, 1, event);
    } else if (event.key === 'ArrowDown') {
      event.preventDefault();
      this.stepDatasetRepeat(subset, -1, event);
    }
  },

  balanceDatasetRepeatDrafts() {
    if (this.datasetRepeatReadOnly()) return;
    const subsets = this.datasetRepeatSubsets();
    if (subsets.length < 2) return;
    const target = Math.max(...subsets.map(s => Math.max(1, Number(s.image_count || 0)) * Math.max(1, Number(s.repeats || 1))));
    const next = {};
    subsets.forEach(s => {
      const images = Math.max(1, Number(s.image_count || 0));
      const ideal = Math.min(999, Math.max(1, Math.round(target / images)));
      if (ideal !== Number(s.repeats || 0)) next[s.name] = String(ideal);
    });
    this.datasetRepeatDrafts = next;
    this.datasetRepeatDraftDir = Object.keys(next).length ? this._datasetRepeatCurrentDir() : null;
  },

  resetDatasetRepeatDrafts() {
    this.datasetRepeatDrafts = {};
    this.datasetRepeatDraftDir = null;
  },

  datasetRepeatStatusState() {
    if (this.datasetRepeatLocked()) return 'warn';
    if (this.datasetRepeatHasInvalidRow()) return 'invalid';
    if (this.datasetRepeatDirtyCount() > 0) return 'dirty';
    return 'idle';
  },

  datasetRepeatStatusText() {
    if (this.datasetRepeatLocked()) return this.t('datasetRepeat.locked');
    if (this.datasetRepeatHasInvalidRow()) return this.t('datasetRepeat.invalidRow');
    const dirty = this.datasetRepeatDirtyCount();
    if (dirty > 0) return this._datasetRepeatText('datasetRepeat.pendingCount', { count: dirty });
    if (this.datasetRepeatUndoVisible()) return this.datasetRepeatUndoLabel();
    return this.t('datasetRepeat.hint');
  },

  datasetRepeatUndoVisible() {
    const last = this.datasetRepeatLastApplied;
    if (!last || !last.items.length) return false;
    // 换了数据集目录后，"撤销上一次应用"不再对应同一批目录。
    return last.dir === String(this.form.train_data_dir || '').trim();
  },

  datasetRepeatUndoLabel() {
    const last = this.datasetRepeatLastApplied;
    if (!last) return '';
    return this._datasetRepeatText('datasetRepeat.applied', {
      count: last.items.length,
    });
  },

  // subset_timestep_offsets 只保留现有文件夹名对应的键。改名时基于原字典迁移偏移设置，
  // 使互换或环形改名中的每个文件夹都保留自己的偏移。
  _renameSubsetTimestepOffsets(pairs) {
    const moves = new Map((pairs || [])
      .filter(item => item.oldName !== item.newName)
      .map(item => [item.oldName, item.newName]));
    if (!moves.size) return;
    const current = this.form.subset_timestep_offsets;
    if (!current || typeof current !== 'object' || Array.isArray(current)) return;

    let touched = false;
    const next = {};
    Object.entries(current).forEach(([key, value]) => {
      if (moves.has(key)) {
        // newName 为空时清除部分回滚后不再可靠的偏移。
        if (moves.get(key)) next[moves.get(key)] = value;
        touched = true;
      } else {
        next[key] = value;
      }
    });
    if (!touched) return;

    this.form.subset_timestep_offsets = next;
    this._setFieldSource('subset_timestep_offsets', 'user');
    this._persistProfileFieldSources();
    this.pushHistory({ ...this.form, subset_timestep_offsets: { ...next } });
    if (typeof this.queueTomlPreviewChange === 'function') this.queueTomlPreviewChange('subset_timestep_offsets');
    if (typeof this.updateToml === 'function') this.updateToml();
  },

  _renameDatasetRepeatProfileOffsets(pairs, dir) {
    const route = this._trainFormMountedRoute || this._trainingSessionRoute || this.currentRoute;
    const isCurrent = String(this.form.train_data_dir || '').trim() === dir;
    if (isCurrent) {
      this._renameSubsetTimestepOffsets(pairs);
      this._captureProfileDraft?.(this.form.model_train_type, this.form);
    }
    const moves = new Map(pairs.map(item => [item.oldName, item.newName]));
    const remap = draft => {
      if (!draft || String(draft.train_data_dir || '').trim() !== dir) return null;
      const offsets = draft.subset_timestep_offsets;
      if (!offsets || typeof offsets !== 'object' || Array.isArray(offsets)
          || !Object.keys(offsets).some(name => moves.has(name))) return null;
      return { ...draft, subset_timestep_offsets: Object.fromEntries(Object.entries(offsets)
        .filter(([name]) => !moves.has(name) || moves.get(name))
        .map(([name, offset]) => [moves.get(name) || name, offset])) };
    };
    const remapProfiles = (profiles, skipEdited = false) => {
      if (!profiles || typeof profiles !== 'object' || Array.isArray(profiles)) return false;
      let changed = false;
      Object.entries(profiles).forEach(([profile, draft]) => {
        if (!this.trainTypes.some(type => type.v === profile)) return;
        if (skipEdited && this._sessionEditedProfiles?.has(profile)) return;
        const updated = remap(draft);
        if (updated) { profiles[profile] = updated; changed = true; }
      });
      return changed;
    };
    for (const [draftProfile, draft] of Object.entries(this._profileFormDrafts || {})) {
      if ((isCurrent && draftProfile === this.form.model_train_type) || String(draft.train_data_dir || '').trim() !== dir) continue;
      if (!Object.keys(draft.subset_timestep_offsets || {}).some(name => moves.has(name))) continue;
      const offsets = Object.fromEntries(Object.entries(draft.subset_timestep_offsets || {})
        .filter(([name]) => !moves.has(name) || moves.get(name))
        .map(([name, offset]) => [moves.get(name) || name, offset]));
      this._profileFormDrafts[draftProfile] = { ...draft, subset_timestep_offsets: offsets };
      if (this._preserveUnloadedTrainingDrafts) this._markTrainingDraftEdited(draftProfile);
    }
    // Directory changes also apply to a pending history-reuse undo snapshot.
    const undo = this._historyReuseUndo;
    if (undo) {
      undo.form = remap(undo.form) || undo.form;
      undo.formDefaults = remap(undo.formDefaults) || undo.formDefaults;
      if (Array.isArray(undo.formHistory)) undo.formHistory = undo.formHistory.map(entry => remap(entry) || entry);
      remapProfiles(undo.drafts);
    }
    if (this._preserveUnloadedTrainingDrafts && typeof localStorage !== 'undefined') {
      // A disabled startup restore keeps historical profiles out of the form.
      // Still move their folder-keyed offsets when those folders are renamed.
      try {
        const key = this._profileDraftStorageKey(route);
        const stored = key ? JSON.parse(localStorage.getItem(key) || '{}') : {};
        const profiles = stored && typeof stored === 'object' && !Array.isArray(stored) ? stored : {};
        if (key && remapProfiles(profiles, true)) localStorage.setItem(key, JSON.stringify(profiles));
        const activeKey = route?.startsWith('train-') ? 'anima-form-' + route : '';
        if (activeKey) {
          const saved = JSON.parse(localStorage.getItem(activeKey) || 'null');
          if (!this._sessionEditedProfiles?.has(saved?.model_train_type)) {
            const updated = remap(saved);
            if (updated) localStorage.setItem(activeKey, JSON.stringify(updated));
          }
        }
        if (undo?.storedDrafts) {
          if (key && undo.storedDrafts[key] !== null && undo.storedDrafts[key] !== undefined) {
            const previousProfiles = JSON.parse(undo.storedDrafts[key]);
            if (remapProfiles(previousProfiles)) undo.storedDrafts[key] = JSON.stringify(previousProfiles);
          }
          if (activeKey && undo.storedDrafts[activeKey] !== null && undo.storedDrafts[activeKey] !== undefined) {
            const previousActive = remap(JSON.parse(undo.storedDrafts[activeKey]));
            if (previousActive) undo.storedDrafts[activeKey] = JSON.stringify(previousActive);
          }
        }
      } catch (e) { /* A storage failure must not undo a successful directory rename. */ }
    }
    this._persistProfileDrafts(route);
  },

  async _postDatasetRepeatChanges(changes, dir) {
    let response;
    let result;
    try {
      response = await fetch(window.animaUrl('/api/training/dataset-repeat'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dir, changes }),
      });
      result = await response.json();
    } catch (error) {
      // 网络层/解析失败拿不到后端 errorCode，单独包一条本地化文案。
      throw new Error(this._datasetRepeatText('datasetRepeat.errors.requestFailed', {
        message: error.message,
      }));
    }
    if (!response.ok || result.status !== 'success' || !result.data) {
      const error = new Error(this.datasetRepeatErrorText(result));
      error.datasetRepeatData = result.data;
      throw error;
    }
    return result.data;
  },

  // 请求失败也可能已改动磁盘：回滚不完整时同步实际名称，并保留人工恢复所需的信息。
  async _runDatasetRepeatChanges(changes, dir) {
    const drafts = this.datasetRepeatDrafts;
    const isCurrent = () => String(this.form.train_data_dir || '').trim() === dir;
    const estimateWasPending = this.stepEstimateLoading || this._stepEstimateTimer != null;
    if (this.datasetRepeatFailure?.dir === dir) this.datasetRepeatFailure = null;
    this.datasetRepeatApplying = true;
    this._datasetRepeatMutationDir = dir;
    clearTimeout(this._stepEstimateTimer);
    this._stepEstimateTimer = null;
    this._stepEstimateRequestSeq = (this._stepEstimateRequestSeq || 0) + 1;
    this.stepEstimateLoading = false;
    const estimateRequestSeq = this._stepEstimateRequestSeq;
    const refreshEstimateIfNeeded = async (changed) => {
      // Restore cancelled estimates and edits deferred while directory names were unstable.
      if (isCurrent() && (changed || estimateWasPending || this._stepEstimateRequestSeq !== estimateRequestSeq)) {
        await this.refreshStepEstimate();
      }
    };
    try {
      const applied = (await this._postDatasetRepeatChanges(changes, dir)).applied || [];
      this._datasetRepeatMutationDir = null;
      if (applied.length) {
        if (isCurrent() || this.datasetRepeatDrafts === drafts) this.resetDatasetRepeatDrafts();
        this._renameDatasetRepeatProfileOffsets(applied, dir);
      }
      await refreshEstimateIfNeeded(applied.length > 0);
      return applied;
    } catch (error) {
      this._datasetRepeatMutationDir = null;
      const data = error.datasetRepeatData;
      const unknown = !data?.errorCode || data.errorCode === 'failed';
      if (unknown || data.errorCode === 'rollbackFailed') {
        const names = unknown ? changes.map(item => item.name)
          : (data.recovery || []).flatMap(item => [item.oldName, item.currentName]);
        this._renameDatasetRepeatProfileOffsets(names.map(name => ({ oldName: name, newName: null })), dir);
        if (this.datasetRepeatLastApplied?.dir === dir) this.datasetRepeatLastApplied = null;
        if (isCurrent() || this.datasetRepeatDrafts === drafts) this.resetDatasetRepeatDrafts();
        this.datasetRepeatFailure = { dir, message: error.message };
      }
      await refreshEstimateIfNeeded(unknown || ['renameFailed', 'rollbackFailed'].includes(data.errorCode));
      throw error;
    } finally {
      this._datasetRepeatMutationDir = null;
      this.datasetRepeatApplying = false;
    }
  },

  async applyDatasetRepeatChanges(options = {}) {
    if (!this.datasetRepeatCanApply(Boolean(options?.allowWhileStarting))) return false;
    const changes = this.datasetRepeatPendingChanges();
    const dir = String(this.form.train_data_dir || '').trim();
    try {
      const applied = await this._runDatasetRepeatChanges(changes, dir);
      if (!applied.length) return false;
      this.datasetRepeatLastApplied = {
        dir,
        items: applied.map(item => ({ oldName: item.oldName, newName: item.newName })),
      };
      this.toast(this._datasetRepeatText('datasetRepeat.applied', {
        count: applied.length,
      }));
      return true;
    } catch (error) {
      // 校验失败或完整回滚时保留草稿；部分回滚已在上层清除失效状态。
      this.toast(error.message, 'error');
      return false;
    }
  },

  async confirmPendingDatasetRepeatBeforeStart() {
    if (this.form.model_train_type === 'krea2-lora') return true;
    if (!this.datasetRepeatHasDraft()) return true;
    if (typeof this.openConfirm !== 'function') return true;

    if (this.datasetRepeatHasInvalidRow()) {
      const choice = await this.openConfirm({
        title: this.t('datasetRepeat.unsavedTitle'),
        message: this.t('datasetRepeat.unsavedInvalidMessage'),
        actionLabel: this.t('datasetRepeat.startWithoutApply'),
        secondaryLabel: this.t('datasetRepeat.editDrafts'),
        onAfterClose: result => {
          if (result === 'secondary' && typeof this.focusTrainingField === 'function') {
            this.focusTrainingField('train_data_dir');
          }
        },
      });
      return choice === 'confirm';
    }

    const pendingRows = this.datasetRepeatSubsets()
      .map(subset => ({ subset, parsed: this.datasetRepeatParse(subset) }))
      .filter(entry => entry.parsed.state === 'dirty');
    if (!pendingRows.length) return true;

    const items = pendingRows.map(({ subset, parsed }) => this._datasetRepeatText('datasetRepeat.unsavedItemFormat', {
      oldName: subset.name,
      newName: parsed.nextName || String(parsed.repeats),
    }));
    let appliedOk = false;
    const choice = await this.openConfirm({
      title: this.t('datasetRepeat.unsavedTitle'),
      message: this._datasetRepeatText('datasetRepeat.unsavedMessage', { count: pendingRows.length }),
      fields: [{ label: this.t('datasetRepeat.unsavedListLabel'), items }],
      actionLabel: this.t('datasetRepeat.applyAndStart'),
      secondaryLabel: this.t('datasetRepeat.startWithoutApply'),
      next: async result => {
        if (result === 'confirm') {
          appliedOk = await this.applyDatasetRepeatChanges({ allowWhileStarting: true });
        }
      },
    });
    if (choice === 'confirm') return appliedOk;
    return choice === 'secondary';
  },

  async undoDatasetRepeatChanges() {
    const last = this.datasetRepeatLastApplied;
    if (!last || !last.items.length || this.datasetRepeatReadOnly()) return;
    const changes = last.items.map(item => ({
      name: item.newName,
      repeats: Number(String(item.oldName).split('_')[0]),
    }));
    try {
      const applied = await this._runDatasetRepeatChanges(changes, last.dir);
      if (!applied.length) return;
      this.datasetRepeatLastApplied = null;
      this.toast(this.t('datasetRepeat.undone'));
    } catch (error) {
      this.toast(error.message, 'error');
    }
  },

  _datasetRepeatText(key, values) {
    void this.locale;
    let text = this.t(key);
    Object.keys(values || {}).forEach(name => {
      text = text.replaceAll(`{${name}}`, () => String(values[name]));
    });
    return text;
  },

  datasetRepeatErrorText(result) {
    const data = (result && result.data) || {};
    const params = data.errorParams || {};
    const keys = {
      datasetMissing: 'datasetRepeat.errors.datasetMissing',
      subsetMissing: 'datasetRepeat.errors.subsetMissing',
      invalidSubsetName: 'datasetRepeat.errors.invalidSubsetName',
      invalidRepeats: 'datasetRepeat.errors.invalidRepeats',
      repeatsOutOfRange: 'datasetRepeat.errors.repeatsOutOfRange',
      targetExists: 'datasetRepeat.errors.targetExists',
      duplicateTarget: 'datasetRepeat.errors.duplicateTarget',
      renameFailed: 'datasetRepeat.errors.renameFailed',
      rollbackFailed: 'datasetRepeat.errors.rollbackFailed',
      trainingActive: 'datasetRepeat.errors.trainingActive',
    };
    // 未覆盖的 errorCode 走兜底，不把后端的中英双语 message 直接塞进界面。
    const key = keys[data.errorCode] || 'datasetRepeat.errors.failed';
    const message = this._datasetRepeatText(key, params);
    const recovery = (data.recovery || []).map(item => `${item.currentPath} → ${item.originalPath}`).join('\n');
    return recovery ? `${message}\n${recovery}` : message;
  },

  renderDatasetSubsets() {
    if (this.form.model_train_type === 'krea2-lora') return '';
    return `<div class="dataset-subset-panel" :class="{ 'is-locked': datasetRepeatLocked() }">
      <div class="dataset-subset-header">
        <div class="dataset-subset-title">${this.trainingText('datasetRepeat.title')}</div>
        <div class="dataset-subset-summary" x-show="datasetRepeatSubsets().length">
          <span x-text="datasetRepeatImagesLabel()"></span>
          <span :class="datasetRepeatDirtyCount() ? 'dataset-subset-summary-accent' : 'dataset-subset-summary-val'" x-text="datasetRepeatSamplesLabel()"></span>
          <span class="dataset-subset-summary-accent" x-show="datasetRepeatStepDelta() !== 0" x-text="datasetRepeatStepDeltaLabel()"></span>
        </div>
      </div>
      <div class="field-hint dataset-subset-invalid dataset-subset-failure" x-show="datasetRepeatFailureText()" x-text="datasetRepeatFailureText()"></div>
      <div class="dataset-subset-empty field-hint" x-show="!datasetRepeatShowList()" x-text="datasetRepeatEmptyText()"></div>
      <div class="dataset-subset-list" x-show="datasetRepeatShowList()">
        <div class="dataset-subset-row dataset-subset-row--head" :class="{ 'dataset-subset-row--single': !datasetRepeatHasMultiple() }">
          <span>${this.trainingText('datasetRepeat.subset')}</span>
          <span>${this.trainingText('datasetRepeat.images')}</span>
          <span>${this.trainingText('datasetRepeat.repeats')}</span>
          <span>${this.trainingText('datasetRepeat.samples')}</span>
          <span x-show="datasetRepeatHasMultiple()">${this.trainingText('datasetRepeat.share')}</span>
        </div>
        <template x-for="subset in datasetRepeatSubsets()" :key="subset.name">
          <div class="dataset-subset-row" :class="{ 'dataset-subset-row--single': !datasetRepeatHasMultiple(), 'is-dirty': datasetRepeatParse(subset).state === 'dirty', 'is-invalid': datasetRepeatParse(subset).state === 'invalid' }">
            <span class="dataset-subset-name" :title="datasetRepeatRowTitle(subset)"><span class="dataset-subset-folder" x-loop-marquee.bounce><span><span class="dataset-subset-num" x-text="datasetRepeatDisplayPrefix(subset)"></span><span x-text="datasetRepeatDisplayRest(subset)"></span></span></span></span>
            <span class="dataset-subset-meta" x-text="subset.image_count"></span>
            <div class="stepper dataset-subset-stepper" :title="t('datasetRepeat.stepHint')">
              <button type="button" @click="stepDatasetRepeat(subset, -1, $event)" :disabled="datasetRepeatReadOnly()">−</button>
              <input type="text" inputmode="numeric" autocomplete="off" :value="datasetRepeatInputValue(subset)" @focus="$event.target.select()" @input="setDatasetRepeatDraft(subset, $event.target.value)" @keydown="handleDatasetRepeatKeydown(subset, $event)" :disabled="datasetRepeatReadOnly()">
              <button type="button" @click="stepDatasetRepeat(subset, 1, $event)" :disabled="datasetRepeatReadOnly()">+</button>
            </div>
            <span class="dataset-subset-meta dataset-subset-samples" x-text="datasetRepeatSampleText(subset)"></span>
            <span class="dataset-subset-meta" x-show="datasetRepeatHasMultiple()" x-text="datasetRepeatShare(subset)"></span>
          </div>
        </template>
      </div>
      <div class="subset-panel-footer" x-show="datasetRepeatShowList()">
        <div class="subset-panel-status" :class="{ 'is-dirty': datasetRepeatStatusState() === 'dirty', 'is-warn': datasetRepeatStatusState() === 'warn', 'is-invalid': datasetRepeatStatusState() === 'invalid' }">
          <span x-text="datasetRepeatStatusText()"></span>
          <button type="button" class="subset-panel-text-btn is-accent" x-show="datasetRepeatUndoVisible() && !datasetRepeatHasDraft() && !datasetRepeatLocked()" @click="undoDatasetRepeatChanges()" :disabled="datasetRepeatReadOnly()">${this.trainingText('datasetRepeat.undo')}</button>
        </div>
        <div class="subset-panel-actions">
          <button type="button" class="subset-panel-text-btn" x-show="datasetRepeatHasMultiple()" @click="balanceDatasetRepeatDrafts()" :disabled="datasetRepeatReadOnly()" ${this.trainingI18nAttrs('datasetRepeat.balanceTitle')}>${this.trainingText('datasetRepeat.balance')}</button>
          <button type="button" class="btn btn-ghost btn-sm" x-show="datasetRepeatHasDraft()" @click="resetDatasetRepeatDrafts()" :disabled="datasetRepeatReadOnly()" ${this.trainingI18nAttrs('datasetRepeat.resetTitle')}>${this.trainingText('datasetRepeat.reset')}</button>
          <button type="button" class="btn btn-primary btn-sm dataset-subset-apply" @click="applyDatasetRepeatChanges()" :disabled="!datasetRepeatCanApply()" x-text="datasetRepeatApplyLabel()" ${this.trainingI18nAttrs('datasetRepeat.applyTitle')}></button>
        </div>
      </div>
    </div>`;
  },
};
