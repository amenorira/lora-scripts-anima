/* LyCORIS network configuration panel and native configuration preview.
 * Composed into trainingCoreMixin with property descriptors intact.
 */
window.trainingNetworkPanel = {
  lycorisModalOpen: false,
  lycorisModalMounted: false,
  _lycorisPanelFields() {
    const trainType = this.form.model_train_type || 'anima-lora';
    const sections = window.getVisibleSections(trainType) || [];
    return sections.flatMap(section => (section.fields || []))
      .filter(field => !field.hidden && field.lycorisGroup);
  },

  renderLycorisPanel() {
    const root = document.getElementById('lycorisConfigContent');
    if (!root) return;
    const fields = this._lycorisPanelFields();
    const groups = [
      ['basic', 'field.lycorisGroupBasic'],
      ['regularization', 'field.lycorisGroupRegularization'],
      ['algorithm', 'field.lycorisGroupAlgorithm'],
      ['advanced', 'field.lycorisGroupAdvanced'],
    ];
    let html = '<div class="lycoris-panel-fields">';
    groups.forEach(([group, titleKey]) => {
      const grouped = fields.filter(field => field.lycorisGroup === group)
        .sort((a, b) => (a.lycorisOrder || 0) - (b.lycorisOrder || 0));
      if (!grouped.length) return;
      html += `<section class="lycoris-field-group"><div class="lycoris-field-group-title">${this.trainingText(titleKey)}</div>`;
      const groupedKeys = new Set(grouped.map(gf => gf.key));
      grouped.forEach(field => {
        // 同组内可见的布局父字段（如 dora_wd → wd_on_output）保留子项层级缩进；
        // 布局父不在本组渲染的字段（如依赖 lycoris_algo 的跨组参数）保持平级。
        const layoutParent = this._fieldLayoutParentKey(field, groupedKeys) || null;
        const panelField = {
          ...field,
          layoutParent,
          lycorisPanel: true,
          hintKey: field.hintKeyPanel || field.hintKey,
        };
        if (!layoutParent) panelField.nested = false;
        html += this.renderField(panelField);
      });
      html += '</section>';
    });
    html += '</div>';
    this._replaceTrainingFormHtml(root, html);
    this._syncAllConditionalFields();
    this.updateReadonlyStates?.();
  },

  _clearLycorisPanel() {
    const root = typeof document !== 'undefined' ? document.getElementById?.('lycorisConfigContent') : null;
    if (!root) return;
    this._releaseTrainingControlReferences?.(root);
    delete root._conditionalRows;
    const alpine = window.Alpine;
    const clear = () => {
      if (alpine && typeof alpine.destroyTree === 'function') {
        Array.from(root.children || []).forEach(child => alpine.destroyTree(child));
      }
      if (typeof root.replaceChildren === 'function') root.replaceChildren();
      else root.innerHTML = '';
    };
    if (typeof this._mutateTrainingPanels === 'function') this._mutateTrainingPanels(clear);
    else clear();
  },

  _ensureLycorisPanel() {
    if (this.form.network_module !== 'lycoris.kohya') return;
    // 首次打开或切换训练类型后按需渲染面板；再次打开保留绑定和滚动位置。
    if (!document.getElementById('lycorisConfigContent')?.firstElementChild) this.renderLycorisPanel();
  },

  openLycorisConfig() {
    if (this.form.network_module !== 'lycoris.kohya') return;
    this._ensureLycorisPanel();
    this.lycorisModalMounted = true;
    this._openManagedModal('lycorisModalOpen');
  },

  closeLycorisConfig(afterClose) {
    if (afterClose) {
      document.getElementById('lycorisDialog')?.addEventListener('dialog-after-close',
        () => this.$nextTick(afterClose), { once: true });
    }
    this._closeManagedModal('lycorisModalOpen');
  },

  lycorisHasChanges() {
    if (this.form.network_module !== 'lycoris.kohya') return false;
    const defaults = this.formDefaults || {};
    return this._lycorisPanelFields().some(field => {
      if (typeof this._fieldShowIfMet === 'function' && !this._fieldShowIfMet(field)) return false;
      return String(this.form[field.key] ?? '') !== String(defaults[field.key] ?? '');
    });
  },

  resetLycorisFields() {
    const keys = this._lycorisPanelFields().map(field => field.key);
    if (!keys.length) return;
    const trainType = this.form.model_train_type || this._activeTrainType || 'anima-lora';
    const baseDefaults = typeof this._baseDefaults === 'function'
      ? this._baseDefaults(trainType)
      : (this.formDefaults || {});
    const lockStash = typeof this._ensureActiveLockStash === 'function'
      ? this._ensureActiveLockStash(trainType)
      : this._lockStash;
    const activeLocks = typeof this._ensureActiveLockedKeys === 'function'
      ? this._ensureActiveLockedKeys(trainType)
      : this._activeLockedKeys;
    const beforeSnapshot = JSON.stringify(keys.map(k => this.form[k]));
    keys.forEach(fieldKey => {
      if (lockStash) delete lockStash[fieldKey];
      if (activeLocks) delete activeLocks[fieldKey];
      const raw = Object.prototype.hasOwnProperty.call(baseDefaults, fieldKey)
        ? baseDefaults[fieldKey]
        : this.formDefaults?.[fieldKey];
      const value = Array.isArray(raw) ? [...raw] : (raw && typeof raw === 'object' ? { ...raw } : raw);
      this.form[fieldKey] = value;
      if (this.formDefaults) this.formDefaults[fieldKey] = value;
      if (typeof this._setFieldSource === 'function') this._setFieldSource(fieldKey, 'default');
    });
    this._reconcileTrainingForm?.({ mode: 'reset' });
    const afterSnapshot = JSON.stringify(keys.map(k => this.form[k]));
    if (afterSnapshot !== beforeSnapshot && typeof this.pushHistory === 'function') {
      const rawForm = window.Alpine?.raw ? window.Alpine.raw(this.form) : this.form;
      this.pushHistory({ ...rawForm });
    }
    if (typeof this._persistProfileFieldSources === 'function') this._persistProfileFieldSources();
    if (typeof this._syncAllConditionalFields === 'function') this._syncAllConditionalFields();
    if (typeof this.updateToml === 'function') this.updateToml();
  },

  lycorisSummaryEntries({ includeRankAlpha = false } = {}) {
    if (this.form.network_module !== 'lycoris.kohya') return [];
    const f = this.form;
    const profile = f.model_train_type || 'anima-lora';
    const isKrea = profile === 'krea2-lora';
    const algo = String(f.lycoris_algo || (isKrea ? 'lokr' : 'lora')).toLowerCase();
    const entries = [];
    const pushText = (text, field, inPanel = true) => {
      if (text) entries.push({ text, field, inPanel });
    };
    const pushPair = (keyText, valueText, field, inPanel = true) => {
      entries.push({ keyText, valueText: String(valueText), text: `${keyText} ${valueText}`, field, inPanel });
    };

    pushText(this._lycorisAlgoLabel(algo), 'lycoris_algo');

    if (isKrea) {
      pushText(this.t(`opt.krea_target_${f.krea_target_mode || 'all'}`), 'krea_target_mode', false);
    } else {
      const preset = String(f.lycoris_preset || 'full');
      pushText(preset, 'lycoris_preset');
      if (profile === 'anima-lora' && preset === 'attn-mlp' && f.lycoris_anima_sd_default === true) {
        pushText(this.t('field.lycorisSummarySdDefault'), 'lycoris_anima_sd_default');
        if (f.lycoris_anima_train_adaln === true) {
          pushText(this.t('field.lycorisSummaryAdaln'), 'lycoris_anima_train_adaln');
        }
      }
    }

    const nonEmpty = value => value !== '' && value !== null && value !== undefined;

    if (includeRankAlpha) {
      pushPair('Rank', nonEmpty(f.network_dim) ? f.network_dim : '—', 'network_dim', false);
      pushPair('Alpha', nonEmpty(f.network_alpha) ? f.network_alpha : '—', 'network_alpha', false);
    }

    const panelKeys = new Set(this._lycorisPanelFields().map(field => field.key));
    const hasField = key => panelKeys.has(key);
    const okBasic = ['lora', 'loha', 'lokr'].includes(algo);

    if (algo === 'lokr' && hasField('lokr_factor') && nonEmpty(f.lokr_factor) && String(f.lokr_factor) !== '-1') {
      pushPair('Factor', f.lokr_factor, 'lokr_factor');
    }
    if (!isKrea && hasField('conv_dim') && nonEmpty(f.conv_dim)) {
      const convAlpha = nonEmpty(f.conv_alpha) ? `/${f.conv_alpha}` : '';
      pushPair('Conv', `${f.conv_dim}${convAlpha}`, 'conv_dim');
    }
    if (algo === 'lokr' && hasField('full_matrix') && f.full_matrix === true) {
      pushText(this.t('field.lycorisSummaryFullMatrix'), 'full_matrix');
    } else if (algo === 'lokr' && hasField('decompose_both') && f.decompose_both === true) {
      pushText(this.t('field.lycorisSummaryDecomposeBoth'), 'decompose_both');
    }
    if (algo === 'lokr' && hasField('unbalanced_factorization') && f.unbalanced_factorization === true) {
      pushText(this.t('field.lycorisSummaryUnbalanced'), 'unbalanced_factorization');
    }
    if (okBasic && hasField('dora_wd') && f.dora_wd === true) {
      pushText(f.wd_on_output === false ? this.t('field.lycorisSummaryDoraInput') : 'DoRA', 'dora_wd');
    }
    if (okBasic && hasField('rs_lora') && f.rs_lora === true) {
      pushText('rsLoRA', 'rs_lora');
    }
    if (algo !== 'full' && hasField('bypass_mode') && f.bypass_mode === true) {
      pushText(this.t('field.lycorisSummaryBypass'), 'bypass_mode');
    }
    if (okBasic && hasField('use_tucker') && f.use_tucker === true) {
      pushText('Tucker', 'use_tucker');
    }
    if (okBasic && hasField('use_scalar') && f.use_scalar === true) {
      pushText('Scalar', 'use_scalar');
    }
    if (hasField('train_norm') && f.train_norm === true) {
      pushText(this.t('field.lycorisSummaryTrainNorm'), 'train_norm');
    }
    if (profile === 'anima-lora' && hasField('train_llm_adapter') && f.train_llm_adapter === true) {
      pushText('LLM Adapter', 'train_llm_adapter');
    }
    if (hasField('lycoris_kernel_backend') && nonEmpty(f.lycoris_kernel_backend) && f.lycoris_kernel_backend !== 'auto') {
      const kernelLabels = { triton: 'Triton', tilelang: 'TileLang', compile: 'Compile', torch: 'PyTorch' };
      pushText(kernelLabels[String(f.lycoris_kernel_backend)] || String(f.lycoris_kernel_backend), 'lycoris_kernel_backend');
    }
    const bypassOn = f.bypass_mode === true;
    const dropoutEffective = isKrea ? algo === 'lora' : (algo !== 'lokr' || bypassOn);
    const rankDropoutEffective = isKrea ? ['lora', 'loha'].includes(algo) : (algo !== 'lokr' || !bypassOn);
    if (hasField('dropout') && dropoutEffective && nonEmpty(f.dropout) && Number(f.dropout) > 0) {
      pushPair('Dropout', f.dropout, 'dropout');
    }
    if (hasField('rank_dropout') && rankDropoutEffective && nonEmpty(f.rank_dropout) && Number(f.rank_dropout) > 0) {
      pushPair(this.t('field.lycorisSummaryRankDropout'), f.rank_dropout, 'rank_dropout');
    }
    if (hasField('module_dropout') && nonEmpty(f.module_dropout) && Number(f.module_dropout) > 0) {
      pushPair(this.t('field.lycorisSummaryModuleDropout'), f.module_dropout, 'module_dropout');
    }

    return entries;
  },

  _lycorisEntryTooltip(fieldKey) {
    const field = this._fieldDefinition?.(fieldKey, this.form.model_train_type || 'anima-lora');
    if (!field || !window.trainingFieldDisplay) return fieldKey;
    const { text } = window.trainingFieldDisplay.label(
      field,
      this.form.model_train_type || 'anima-lora',
      (key, fallback) => this.t(key, fallback)
    );
    return text && text !== fieldKey ? `${text} (${fieldKey})` : fieldKey;
  },

  lycorisSummaryHtml({ includeRankAlpha = false, panelOnly = false } = {}) {
    return this.lycorisSummaryEntries({ includeRankAlpha })
      .map(entry => {
        const inner = entry.keyText
          ? `<span class="lycoris-summary-key">${this.esc(entry.keyText)}</span><span class="lycoris-summary-value">${this.esc(entry.valueText)}</span>`
          : this.esc(entry.text);
        const clickable = Boolean(entry.field) && (!panelOnly || entry.inPanel);
        if (!clickable) {
          return `<span class="lycoris-summary-item">${inner}</span>`;
        }
        const tip = this._lycorisEntryTooltip(entry.field);
        const escAttr = this.escapeAttr ? this.escapeAttr(tip) : this.esc(tip);
        const escField = this.escapeAttr ? this.escapeAttr(entry.field) : this.esc(entry.field);
        return `<button type="button" class="lycoris-summary-item lycoris-summary-jump" data-lycoris-field="${escField}" title="${escAttr}">${inner}</button>`;
      })
      .join('');
  },

  handleLycorisSummaryClick(event) {
    const target = event?.target?.closest?.('[data-lycoris-field]');
    const fieldKey = target?.dataset?.lycorisField;
    if (fieldKey && typeof this.focusTrainingField === 'function') {
      this.focusTrainingField(fieldKey);
    }
  },

  _renderLycorisConfigRow() {
    const dotsSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="5" r="1"/><circle cx="12" cy="12" r="1"/><circle cx="12" cy="19" r="1"/></svg>`;
    const resetSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>`;
    const layersSvg = `<svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m12 2 9 5-9 5-9-5 9-5Z"/><path d="m3 12 9 5 9-5"/><path d="m3 17 9 5 9-5"/></svg>`;
    return `<div class="field field-nested" data-nest-level="1" :class="{ 'field-changed': lycorisHasChanges() }" x-show="form.network_module === 'lycoris.kohya'" x-cloak>
      <div class="field-row">
        <div class="field-info">
          <div class="lycoris-config-label">${this.trainingText('field.lycorisParamsTitle')}</div>
          <div class="lycoris-summary-list" @click="handleLycorisSummaryClick($event)" x-html="lycorisSummaryHtml()"></div>
        </div>
        <div class="field-control">
          <button type="button" class="btn btn-preview lycoris-config-button" data-dialog-opens="lycorisDialog" @click="openLycorisConfig()">${layersSvg}${this.trainingText('field.configureLycoris')}</button>
        </div>
        <div class="field-menu-wrap" x-data="actionMenu" x-id="['field-menu']" @keydown="key($event)" @pointerenter="hoverEnter($event)" @pointerleave="hoverLeave()" @focusout="focusOut($event)">
          <button type="button" class="btn-menu" x-ref="trigger" :disabled="!lycorisHasChanges()" :aria-label="t('common.fieldActions')" aria-haspopup="menu" :aria-expanded="open" :aria-controls="mounted ? $id('field-menu') : null" @click="toggle()">${dotsSvg}</button>
          <template x-if="mounted"><div class="field-menu-popup" x-ref="menu" x-show="open" :class="{ 'is-positioned': positioned }" :inert="!open" :id="$id('field-menu')" role="menu" :aria-label="t('common.fieldActions')" x-cloak><button type="button" role="menuitem" tabindex="-1" @click="resetLycorisFields();close()">${resetSvg}<span x-text="t('field.resetLycoris')"></span></button></div></template>
        </div>
      </div>
    </div>`;
  },

  // Algo select options carry a per-value i18n key (opt.lycoris_algo_*); the
  // raw value ("lora") is a TOML literal and would confuse users who only see
  // localized labels ("LoCon") in the dropdown.
  _lycorisAlgoLabel(value) {
    const defs = (window.getVisibleSections(this.form.model_train_type || 'anima-lora') || [])
      .flatMap(section => section.fields || []);
    const field = defs.find(item => item.key === 'lycoris_algo');
    const option = (field?.options || []).find(item => item.v === value);
    return option ? this.t(option.dk, option.l || value) : (value || '');
  },
  // LyCORIS 面板字段在主表单渲染时追加"非 lycoris.kohya"条件：原生
  // networks.lora/loha/lokr 下这些字段留在主表单按各自 show_if 显示，
  // lycoris.kohya 下收进 LyCORIS 弹窗（弹窗内字段带 lycorisPanel 标记，不受此追加影响）。
  _lycorisMainFormConditions(field) {
    if (!field.lycorisGroup || field.lycorisPanel) return null;
    const mainOnly = { key: 'network_module', neq: 'lycoris.kohya' };
    const showIf = Array.isArray(field.showIf)
      ? field.showIf.concat(mainOnly)
      : (field.showIf ? [field.showIf, mainOnly] : (field.showIfAny ? undefined : [mainOnly]));
    const showIfAny = field.showIfAny
      ? field.showIfAny.map(group => group.concat(mainOnly))
      : field.showIfAny;
    return { showIf, showIfAny };
  },

  _lycorisExclusionPreview() {
    const f = this.form;
    const profile = f.model_train_type || 'anima-lora';
    if (profile !== 'anima-lora' || f.network_module !== 'lycoris.kohya') return '';
    const fields = window.getVisibleSections(profile).flatMap(section => section.fields || []);
    const preset = String(f.lycoris_preset || 'full');
    const patterns = [];
    if (preset === 'attn-mlp' && f.lycoris_anima_sd_default === true) {
      const sdField = fields.find(item => item.key === 'lycoris_anima_sd_default');
      const base = f.lycoris_anima_train_adaln === true ? sdField?.excludeNamesWithAdaln : sdField?.excludeNames;
      if (Array.isArray(base)) patterns.push(...base);
    }
    if (f.train_mlp === false) {
      const mlpField = fields.find(item => item.key === 'train_mlp');
      if (
        mlpField?.lycorisExcludePattern
        && Array.isArray(mlpField.lycorisPresets)
        && mlpField.lycorisPresets.includes(preset)
        && !patterns.includes(mlpField.lycorisExcludePattern)
      ) {
        patterns.push(mlpField.lycorisExcludePattern);
      }
    }
    return patterns.length ? 'exclude_name = [' + patterns.map(p => JSON.stringify(p)).join(', ') + ']' : '';
  },

  // LyCORIS preset files are root-level TOML documents (the kohya adapter
  // passes the selected preset name/path separately from network_args). Keep
  // this preview faithful to that schema while making the generated CLI
  // arguments explicit, so users can see both layers without changing merge
  // behavior.
  lycorisConfigPreview() {
    if (this.form.network_module !== 'lycoris.kohya') return '';
    const f = this.form;
    const algo = String(f.lycoris_algo || 'lora').toLowerCase();
    const lines = [`algo = "${algo}"`];
    if (f.model_train_type === 'krea2-lora') {
      lines.push(`krea_target_mode = ${JSON.stringify(f.krea_target_mode || 'all')}`);
      const fields = (window.getVisibleSections('krea2-lora') || []).flatMap(s => s.fields || []);
      for (const field of fields) {
        if (!this._fieldShowIfMet(field) || ['lycoris_algo', 'network_args_custom'].includes(field.key)) continue;
        if (!field.lycorisGroup && !['rank_dropout', 'module_dropout', 'krea_target_include', 'krea_target_exclude'].includes(field.key)) continue;
        const value = f[field.key];
        if (value === undefined || value === null || value === '') continue;
        lines.push(`${field.networkArg || field.key} = ${JSON.stringify(value)}`);
      }
      return lines.join('\n');
    }
    const preset = String(f.lycoris_preset || 'full');
    if (preset !== 'full') lines.push(`preset = "${preset}"`);
    const exclusion = this._lycorisExclusionPreview();
    if (exclusion) lines.push(exclusion);
    const fields = [
      ['conv_dim', f.conv_dim], ['conv_alpha', f.conv_alpha],
      ['factor', f.lokr_factor], ['dropout', f.dropout],
      ['rank_dropout', f.rank_dropout], ['module_dropout', f.module_dropout],
    ];
    fields.forEach(([key, value]) => {
      if (value === '' || value === null || value === undefined) return;
      if (key === 'factor' && algo !== 'lokr') return;
      const field = (window.getVisibleSections(this.form.model_train_type || 'anima-lora') || [])
        .flatMap(section => section.fields || []).find(item => item.key === key);
      if (field?.default !== undefined && String(value) === String(field.default)) return;
      lines.push(`${key} = ${value}`);
    });
    const bools = [
      ['enable_conv', f.conv_dim !== '' && f.conv_dim !== null && f.conv_dim !== undefined],
      ['use_tucker', f.use_tucker], ['use_scalar', f.use_scalar],
      ['decompose_both', f.decompose_both], ['full_matrix', f.full_matrix],
      ['train_norm', f.train_norm], ['weight_decompose', f.dora_wd],
      ['wd_on_output', f.wd_on_output],
      ['bypass_mode', f.bypass_mode], ['rs_lora', f.rs_lora],
      ['unbalanced_factorization', f.unbalanced_factorization],
      ['train_llm_adapter', f.train_llm_adapter],
    ];
    const DORA_OK_ALGOS = ['lora', 'loha', 'lokr'];
    bools.forEach(([key, value]) => {
      if (key === 'wd_on_output') {
        // wd_on_output 默认即 true：仅当用户显式关闭（false）且 DoRA 生效时才写出，
        // 避免默认值恒显噪音（与 adapter.py 对 dora_wd/wd_on_output 的过滤一致）。
        if (value !== false || !f.dora_wd || !DORA_OK_ALGOS.includes(algo)) return;
        lines.push('wd_on_output = false');
        return;
      }
      if (!value) return;
      if (key === 'weight_decompose' && !DORA_OK_ALGOS.includes(algo)) return;
      if (['use_tucker', 'use_scalar', 'rs_lora'].includes(key) && !['lora', 'loha', 'lokr'].includes(algo)) return;
      if (['decompose_both', 'full_matrix', 'unbalanced_factorization'].includes(key) && algo !== 'lokr') return;
      lines.push(`${key} = true`);
    });
    return lines.join('\n');
  },

  lycorisConfigPreviewHtml() {
    const raw = this.lycorisConfigPreview();
    if (!raw) return '';
    return typeof this._highlightToml === 'function'
      ? this._highlightToml(raw.split('\n'))
      : this.esc(raw);
  },

  lycorisConfigNotes() {
    const f = this.form;
    const notes = [];
    if (f.train_llm_adapter) notes.push(this.t('field.lycorisNoteTrainLlmAdapter'));
    // Full Matrix 的自动触发条件取决于每一层经过 factor 分解后的尺寸，
    // 前端没有完整模型结构时不能用固定 rank（例如 16）做静态判定。
    if (f.lycoris_algo === 'lokr' && Number(f.network_dim || 0) > 0) notes.push(this.t(
      f.model_train_type === 'krea2-lora' ? 'field.krea_lokr_rankHint' : 'field.lycorisNoteDimFullMatrix'));
    return notes.join('\n');
  },
};
