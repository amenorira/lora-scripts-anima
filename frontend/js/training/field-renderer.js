/* Training field HTML, hints, numeric constraints and dependency layout.
 * Composed into trainingCoreMixin with property descriptors intact.
 */
// Indicator defaults come from the registry, independently of imported form defaults.
window.FILLED_INDICATOR_KEYS = new Set([
  'pretrained_model_name_or_path', 'dit', 'vae', 'qwen3', 'text_encoder', 'train_data_dir', 'dataset_cache_dir',
  'output_name', 'output_dir',
]);
window.DEFAULT_DIM_KEYS = new Set([
  'pretrained_model_name_or_path', 'dit', 'vae', 'qwen3', 'text_encoder',
  'train_data_dir', 'output_name', 'output_dir',
]);

// 表单和训练记录共用名称/选项标签，显示历史值时不依赖当前表单内容。
window.trainingFieldDisplay = {
  suffix(profile) {
    return { 'moss-image-lora': '_moss', 'anima-lora': '_anima', 'sdxl-lora': '_sdxl' }[profile] || '';
  },
  label(field, profile, t) {
    const base = field.descKey || field.desc_key || ('field.' + field.key);
    const specificKey = base + this.suffix(profile);
    const specific = t(specificKey);
    const key = specific && specific !== specificKey ? specificKey : base;
    const translated = t(key);
    return { key, text: translated && translated !== key ? translated : field.key };
  },
  optionLabel(option, t) {
    const key = option.labelKey || option.dk;
    return key ? t(key, option.l) : option.l;
  },
  optionApplies(option, profile) {
    const group = window.TRAIN_GROUP_MAP?.[profile] || 'all';
    return !option.group || option.group === 'all'
      || (Array.isArray(option.group) ? option.group.includes(group) : option.group === group);
  },
};

const _SELECT_STATIC_BADGES = {
  optimizer_type: {
    adamw8bit: [['lowVram', 'ok']],
    pagedadamw8bit: [['offloadRam', 'ok']],
    came: [['lowVram', 'ok']],
    adafactor: [['lowVram', 'ok']],
    lion: [['lowLr', 'warn']],
    lion8bit: [['lowVram', 'ok'], ['lowLr', 'warn']],
    pagedlion8bit: [['offloadRam', 'ok'], ['lowLr', 'warn']],
    prodigy: [['autoLr', 'accent']],
    prodigyplusschedulefree: [['autoLr', 'accent'], ['noExtSched', 'warn']],
    radamschedulefree: [['noExtSched', 'warn']],
    adamwschedulefree: [['noExtSched', 'warn']],
    automagic3: [['experimental', 'warn']],
    automagic4: [['experimental', 'warn']],
    emosens: [['autoLr', 'accent']],
    lora_muon: [['tuneLr', 'warn']],
    soap: [['highCompute', 'warn']],
  },
  timestep_sampling: {
    sigma: [['usesWeighting', 'accent']],
    flux_shift: [['autoByRes', 'accent']],
    krea2_shift: [['autoByRes', 'accent']],
  },
  weighting_scheme: {
    sigma_sqrt: [['lossWeight', 'accent']],
    logit_normal: [['samplingDist', 'accent'], ['sigmaOnly', 'warn']],
    mode: [['samplingDist', 'accent'], ['sigmaOnly', 'warn']],
    cosmap: [['lossWeight', 'accent']],
  },
  huber_schedule: {
    snr: [['noHuberScale', 'warn']],
  },
  lycoris_preset: {
    'attn-only': [['notForAnima', 'warn']],
    'unet-convblock-only': [['unetOnly', 'warn']],
  },
  save_precision: {
    float: [['doubleSize', 'warn']],
  },
  foreach: {
    true: [['higherPeakVram', 'warn']],
  },
  adamw_fused: {
    true: [['noForeach', 'warn']],
  },
  krea_adamw_fused: {
    true: [['noForeach', 'warn']],
  },
  compile_mode: {
    'reduce-overhead': [['cudaGraph', 'accent']],
    'max-autotune': [['cudaGraph', 'accent'], ['slowCompile', 'warn']],
    'max-autotune-no-cudagraphs': [['slowCompile', 'warn']],
  },
  compile_dynamic: {
    false: [['recompileOnResize', 'warn']],
  },
  mars_type: {
    lion: [['lowLr', 'warn']],
  },
  krea_split_attn: {
    false: [['noXformers', 'warn']],
  },
  preview_sampler: {
    heun: [['secondOrder2x', 'warn']],
  },
  sample_sampler: {
    heun: [['secondOrder2x', 'warn']],
    dpm_2: [['secondOrder2x', 'warn']],
    dpm_2_a: [['secondOrder2x', 'warn']],
    lms: [['requiresScipy', 'warn']],
  },
};

if (typeof document !== 'undefined') document.addEventListener?.('alpine:init', () => {
  Alpine.directive('path-label', (label, { expression }, { effect, evaluate, cleanup }) => {
    const input = label.previousElementSibling;
    const measure = () => window.trainingFieldRenderer.syncTrainingPathLabel(label);
    const observer = new ResizeObserver(measure);
    observer.observe(input, { box: 'border-box' });
    const reveal = event => {
      if (event.button !== 0 || !input.classList.contains('path-truncated') ||
          input.matches(':focus, :disabled, .field-readonly *')) return;
      // 先对齐点击的一端，再由浏览器按鼠标位置放置光标。
      const atEnd = event.clientX >= label.getBoundingClientRect().left;
      input.focus({ preventScroll: true });
      input.scrollLeft = atEnd ? input.scrollWidth : 0;
    };
    input.addEventListener('mousedown', reveal);
    let frame;
    effect(() => {
      // 跟踪路径变更，等同一轮 :value 写回后再测量实际输入框。
      evaluate(expression);
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(measure);
    });
    cleanup(() => {
      cancelAnimationFrame(frame);
      input.removeEventListener('mousedown', reveal);
      observer.disconnect();
    });
  });
});

window.trainingFieldRenderer = {
  _resolveSelectBadges(fieldKey, value, disabledReason) {
    const mk = window.selectBadge;
    const envStatusBadge = comp => {
      const st = this._envComponentState?.(comp);
      if (!st) return null;
      if (st.installed) return mk('installed', 'ok');
      if (st.canInstall === false) return mk('unsupported', '');
      return mk('notInstalled', 'warn');
    };
    const v = String(value ?? '');
    if (fieldKey === 'attn_mode' || fieldKey === 'krea_attention_backend') {
      if (v === 'flash' || v === 'flash_attn') {
        const st = envStatusBadge('flash_attn');
        return st ? [st] : (disabledReason ? [mk('unsupported', '')] : []);
      }
      if (v === 'xformers') {
        const st = envStatusBadge('xformers');
        return st ? [st] : (disabledReason ? [mk('unsupported', '')] : []);
      }
      return [];
    }
    if (fieldKey === 'lycoris_kernel_backend') {
      if (v === 'triton') {
        const st = envStatusBadge('triton');
        return st ? [st] : [mk('requiresTriton', 'warn')];
      }
      if (v === 'tilelang') {
        if (disabledReason || this.systemCapabilities?.backend === 'rocm') return [mk('rocmUnsupported', '')];
        return [];
      }
      if (v === 'compile') return [mk('slowFirstRun', 'warn')];
      return [];
    }
    if (fieldKey === 'convrot_int8_bwd') {
      if (v === 'int8') {
        if (disabledReason) return [mk('requiresTriton', '')];
        const st = this._envComponentState?.('triton');
        if (st && st.installed) return [mk('quantNoise', 'warn')];
        return [mk('quantNoise', 'warn'), mk('requiresTriton', 'warn')];
      }
      return [];
    }
    if ((fieldKey === 'compile_backend' || fieldKey === 'dynamo_backend') && v === 'inductor') {
      if (disabledReason) return [mk('requiresTriton', '')];
      const st = this._envComponentState?.('triton');
      if (st && !st.installed) return [mk('requiresTriton', 'warn')];
      return [];
    }
    if (disabledReason) {
      return [mk('unavailable', '')];
    }
    const map = _SELECT_STATIC_BADGES[fieldKey];
    if (!map) return [];
    const lookupKey = fieldKey === 'optimizer_type' ? v.split('.').pop().toLowerCase() : v;
    const specs = map[lookupKey] || map[v];
    if (!specs || !specs.length) return [];
    // attn-only warning only applies to Anima profile
    if (fieldKey === 'lycoris_preset' && v === 'attn-only' && (this.form?.model_train_type || 'anima-lora') !== 'anima-lora') {
      return [];
    }
    return specs.map(([k, tone]) => mk(k, tone));
  },

  _trainingSelectConfig(field) {
    if (!field) return { options: [] };
    const options = items => (items || []).filter(option => window.trainingFieldDisplay.optionApplies(option, this.form.model_train_type || 'anima-lora'))
      .map(option => {
        const labelKey = option.labelKey || option.dk;
        const reason = this._adamwOptionDisabledReason?.(field.key, option.v)
          || this._capabilityOptionDisabledReason?.(field.key, option.v)
          || '';
        const resolved = { v: option.v, l: window.trainingFieldDisplay.optionLabel(option, (key, fallback) => this.t(key, fallback)), labelKey };
        if (option.dKey) resolved.dKey = option.dKey;
        if (option.dKey) resolved.d = this.t(option.dKey);
        else if (option.d) resolved.d = option.d;
        if (reason) {
          resolved.disabled = true;
          resolved.d = reason;
          delete resolved.dKey;
        }
        const badges = this._resolveSelectBadges(field.key, option.v, reason);
        if (badges.length) resolved.badges = badges;
        else if (Array.isArray(option.badges) && option.badges.length) resolved.badges = option.badges;
        return resolved;
      });
    if (field.groups?.length) {
      return { groups: field.groups.map(group => ({
        label: group.labelKey ? (this.t(group.labelKey) || group.label) : (group.label || ''),
        labelKey: group.labelKey, options: options(group.options),
      })).filter(group => group.options.length) };
    }
    return { options: options(field.options) };
  },

  // Static translations update only on locale changes, without one Alpine
  // effect per label or replacing controls (including unfinished input).
  trainingText(key, fallback = '') {
    return `<span data-training-i18n="${this.escapeAttr(key)}" data-training-i18n-fallback="${this.escapeAttr(fallback)}">${this.esc(this.t(key, fallback))}</span>`;
  },

  trainingI18nAttrs(key, fallback = '', targets = ['title', 'aria-label']) {
    return targets.map(target => ` ${target}="${this.escapeAttr(this.t(key, fallback))}" data-training-i18n-${target}="${this.escapeAttr(key)}"`).join('')
      + ` data-training-i18n-fallback="${this.escapeAttr(fallback)}"`;
  },

  _refreshTrainingText(root) {
    root.querySelectorAll('[data-training-i18n], [data-training-i18n-title], [data-training-i18n-aria-label]').forEach(node => {
      const fallback = node.dataset.trainingI18nFallback || '';
      const params = node.dataset.trainingI18nParams ? Object.entries(JSON.parse(node.dataset.trainingI18nParams)) : [];
      const translate = key => {
        let value = String(this.t(key, fallback));
        params.forEach(([name, replacement]) => {
          value = value.replaceAll(`{${name}}`, () => String(replacement));
        });
        return value;
      };
      if (node.dataset.trainingI18n) {
        const text = translate(node.dataset.trainingI18n);
        if (node.textContent !== text) node.textContent = text;
      }
      ['title', 'aria-label'].forEach(target => {
        const key = node.getAttribute('data-training-i18n-' + target);
        if (key) {
          const text = translate(key);
          if (node.getAttribute(target) !== text) node.setAttribute(target, text);
        }
      });
    });
    root.querySelectorAll('[data-training-field-label]').forEach(node => {
      const label = this.t(node.dataset.trainingFieldLabel);
      const name = node.dataset.trainingFieldName;
      const step = node.dataset.trainingFieldStep;
      node.setAttribute('aria-label', step
        ? this.t('common.' + step + 'Field').replace('{field}', `${name} ${label}`)
        : `${name}，${label}`);
    });
    root.querySelectorAll('[data-readonly-if-reason] .field-readonly-warn').forEach(node => {
      node.textContent = this.t(node.closest('[data-readonly-if-reason]').dataset.readonlyIfReason);
    });
  },

  // 选项标签解析入口：表单预览、监控参数摘要共用。
  // 值可能来自历史 TOML（大小写与下拉选项不完全一致），故精确匹配失败后按小写兜底。
  _fieldOptionLabel(fieldKey, value, fallback = '') {
    const field = this._fieldDefinition(fieldKey, this.form.model_train_type || 'anima-lora');
    if (!field) return String(value ?? fallback ?? '');
    const options = [];
    if (Array.isArray(field.options)) options.push(...field.options);
    if (Array.isArray(field.groups)) {
      field.groups.forEach(group => {
        if (Array.isArray(group.options)) options.push(...group.options);
      });
    }
    const text = String(value ?? fallback ?? '');
    const option = options.find(item => String(item.v) === String(value))
      || options.find(item => String(item.v).toLowerCase() === text.toLowerCase());
    if (!option) return text;
    return window.trainingFieldDisplay.optionLabel(option, (key, fallback) => this.t(key, fallback)) || text;
  },
  _orderFieldsByDependencies(fields) {
    const keys = new Set(fields.map(field => field.key));
    const fieldsByKey = new Map(fields.map(field => [field.key, field]));
    const children = new Map();
    const roots = [];

    fields.forEach(field => {
      const parent = this._fieldLayoutParentKey(field, keys);
      const parentField = fieldsByKey.get(parent);
      if (!parent || parent === field.key || parentField?.keepChildrenPosition) {
        roots.push(field);
        return;
      }
      if (!children.has(parent)) children.set(parent, []);
      children.get(parent).push(field);
    });

    const ordered = [];
    const visited = new Set();
    const append = field => {
      if (visited.has(field.key)) return;
      visited.add(field.key);
      ordered.push(field);
      (children.get(field.key) || []).forEach(append);
    };
    roots.forEach(append);
    fields.forEach(append);
    return ordered;
  },

  _fieldLayoutParentKey(field, availableKeys = null) {
    if (!field || field.nested === false) return null;
    const accepted = key => key && (!availableKeys || availableKeys.has(key));
    if (accepted(field.layoutParent)) return field.layoutParent;
    if (field.showIf && !Array.isArray(field.showIf)) {
      return accepted(field.showIf.key) ? field.showIf.key : null;
    }
    if (Array.isArray(field.showIf)) {
      for (let index = field.showIf.length - 1; index >= 0; index -= 1) {
        const key = field.showIf[index] && field.showIf[index].key;
        if (accepted(key)) return key;
      }
    }
    if (Array.isArray(field.showIfAny)) {
      for (const group of field.showIfAny) {
        if (!Array.isArray(group)) continue;
        for (let index = group.length - 1; index >= 0; index -= 1) {
          const key = group[index] && group[index].key;
          if (accepted(key)) return key;
        }
      }
    }
    return null;
  },
  _numberConstraints(field) {
    if (!field) return {};
    const group = window.TRAIN_GROUP_MAP[this.form.model_train_type || 'anima-lora'] || 'all';
    return { ...field, ...((field.constraintsByGroup || {})[group] || {}) };
  },

  _optimizerAutoValueMap(field, trainType = this.form.model_train_type || 'anima-lora') {
    const map = {};
    const rules = field && Array.isArray(field.autoValue) ? field.autoValue : [];
    rules.forEach(rule => {
      let optimizer = null;
      if (rule.watch && typeof rule.watch === 'object' && !Array.isArray(rule.watch)) {
        const watch = rule.watch;
        if (watch.model_train_type && String(watch.model_train_type) !== String(trainType)) return;
        const extraKeys = Object.keys(watch).filter(key => key !== 'optimizer_type' && key !== 'model_train_type');
        if (extraKeys.length > 0 || !watch.optimizer_type) return;
        optimizer = watch.optimizer_type;
      } else if (rule.watch === 'optimizer_type') {
        optimizer = rule.when;
      }
      if (optimizer === null || optimizer === undefined || rule.set === null || rule.set === undefined) return;
      if (!Object.prototype.hasOwnProperty.call(map, optimizer)) map[optimizer] = rule.set;
    });
    return map;
  },

  _fieldDefinition(fieldKey, trainType = this.form.model_train_type || 'anima-lora') {
    const sections = window.getVisibleSections
      ? window.getVisibleSections(trainType)
      : (window.TRAIN_SECTIONS || []);
    for (const section of sections) {
      const field = (section.fields || []).find(item => item.key === fieldKey);
      if (field) return field;
    }
    return null;
  },

  _trainingTranslationSuffix(trainType) {
    return window.trainingFieldDisplay.suffix(trainType);
  },

  _resolveFieldBaseHintKey(field, trainType) {
    if (!field || !field.hintKey) return '';
    const suffix = this._trainingTranslationSuffix(trainType);
    if (suffix) {
      const specificKey = field.hintKey + suffix;
      const specific = this.t(specificKey);
      if (specific && specific !== specificKey) return specificKey;
    }
    return field.hintKey;
  },

  _isFieldReadonlyWithReason(field, values) {
    if (!field) return false;
    const prev = this.form;
    const useCustomValues = values && values !== prev;
    if (useCustomValues) this.form = values;
    try {
      if (field.readonlyIf && field.readonlyIf.reasonKey && typeof this._evalShowIfCond === 'function') {
        return !!this._evalShowIfCond(field.readonlyIf);
      }
      if (field.readonlyIfAny && field.readonlyReasonKey && typeof this._readonlyIfAnyMet === 'function') {
        return !!this._readonlyIfAnyMet(field.readonlyIfAny);
      }
      return false;
    } finally {
      if (useCustomValues) this.form = prev;
    }
  },

  _resolveFieldHintOverrideKey(field, values) {
    if (!field) return '';
    if (field.key === 'learning_rate' && this._isFieldReadonlyWithReason(field, values)) {
      return null;
    }
    if (field.key === 'learning_rate' && values?.optimizer_type === 'AdaFactor') {
      const prefix = values.model_train_type === 'krea2-lora' ? 'krea_' : '';
      return values[`${prefix}adafactor_relative_step`] === true || values[`${prefix}adafactor_warmup_init`] === true
        ? 'field.learning_rateHint_adafactor_relative'
        : 'field.learning_rateHint_adafactor_manual';
    }
    if (field.key === 'network_alpha' && this._hasFullLokrFactors(values)) {
      return 'field.network_alphaHint_lokr_full';
    }
    const hintBy = field.hintKeyBy;
    if (!hintBy || !hintBy.key || !hintBy.values) return '';
    if (hintBy.key === 'lycoris_algo' && values?.network_module !== 'lycoris.kohya') return '';
    const selected = values ? values[hintBy.key] : undefined;
    return hintBy.values[String(selected)] || '';
  },

  _hasFullLokrFactors(values) {
    if (!values || values.network_module !== 'lycoris.kohya' || values.lycoris_algo !== 'lokr') {
      return false;
    }
    const groups = Array.isArray(this.shapeEstimate?.groups) ? this.shapeEstimate.groups : [];
    const lokrGroups = groups.filter(group => group && group.algo === 'lokr');
    return lokrGroups.length > 0 && lokrGroups.every(group => {
      const shapes = group.shapes || {};
      return group.w2Full === true && !Object.prototype.hasOwnProperty.call(shapes, 'lokr_w1_a');
    });
  },

  _resolveFieldHintKey(field, values, trainType) {
    const overrideKey = this._resolveFieldHintOverrideKey(field, values);
    if (overrideKey === null) return '';
    return this._resolveFieldBaseHintKey(overrideKey ? { hintKey: overrideKey } : field, trainType);
  },

  _resolveFieldHintText(field, values, trainType) {
    const key = this._resolveFieldHintKey(field, values, trainType);
    return key ? this.t(key) : '';
  },

  fieldHintText(fieldKey) {
    const trainType = this.form.model_train_type || 'anima-lora';
    return this._resolveFieldHintText(
      this._fieldDefinition(fieldKey, trainType),
      this.form,
      trainType
    );
  },

  kreaSampleModeText() {
    if (this.form.model_train_type !== 'krea2-lora' || !this.form.enable_krea_samples) return '';
    const errors = this._kreaOptionErrors();
    if (errors.turbo_dit || errors.turbo_lora || errors.convrot_int8) {
      return this.t('krea2.sampleModeConflict');
    }
    const precision = this.form.convrot_int8 ? 'ConvRot INT8' : this.form.fp8_base ? 'FP8' : 'BF16';
    const key = String(this.form.turbo_dit || '').trim() ? 'sampleModeTurboDit'
      : String(this.form.turbo_lora || '').trim() ? 'sampleModeTurboLora' : 'sampleModeRaw';
    return this.t('krea2.' + key).replace('{precision}', precision);
  },


  _renderOutputNameQuickAction(field) {
    if (field.readonly || field.key !== 'output_name' || field.type !== 'text') return '';
    return `<button type="button" class="field-quick-action" :disabled="!suggestedOutputName()" :title="suggestedOutputName() || t('common.quickNameUnavailable')" :aria-label="t('common.quickName')" @click="applySuggestedOutputName()">${this.trainingText('common.quickName')}</button>`;
  },

  _renderFieldQuickActions(field) {
    if (field.readonly) return '';
    if (!['number', 'stepper'].includes(field.type)
        || !Array.isArray(field.quickActions) || !field.quickActions.length) return '';
    const key = this.escapeJsString(field.key);
    const buttons = field.quickActions.map((action, index) => {
      const label = action.labelKey ? this.t(action.labelKey, action.label) : action.label;
      const args = this.escapeAttr(`'${key}', ${index}`);
      const title = `fieldQuickActionTitle(${args})`;
      return `<button type="button" class="field-quick-action" :disabled="fieldQuickActionValue(${args}) === null" :title="${title}" :aria-label="${title}" @click="applyFieldQuickAction(${args})">${action.labelKey ? this.trainingText(action.labelKey, action.label) : this.esc(label)}</button>`;
    }).join('');
    return `<div class="field-quick-actions">${buttons}</div>`;
  },

  syncTrainingPathLabel(label) {
    const input = label.previousElementSibling;
    const path = input.value;
    // 恢复可用宽度再测量，避免把为文件名预留的空间算作溢出。
    input.style.removeProperty('--path-tail');
    const truncated = !!path && input.clientWidth > 0 && input.scrollWidth > input.clientWidth;
    input.classList.toggle('path-truncated', truncated);
    input.title = truncated ? path : '';
    if (!truncated) return;
    const trimmed = path.replace(/[\\/]+$/, '');
    const last = Math.max(trimmed.lastIndexOf('/'), trimmed.lastIndexOf('\\')) + 1;
    // 截取末级名称时避免拆开代理对，长名称优先保留末尾版本号和扩展名。
    const filename = Array.from(path.slice(last));
    const suffix = (filename.length > 32 ? filename.slice(-24) : filename).join('');
    label.firstElementChild.textContent = suffix;
    // 开头放不下约两个字时，整行从左侧省略，避免挤出半个字符。
    const style = getComputedStyle(input);
    const prefixWidth = label.offsetLeft - input.clientLeft - parseFloat(style.paddingLeft);
    if (prefixWidth < 2 * parseFloat(style.fontSize)) label.firstElementChild.textContent = path;
    input.style.setProperty('--path-tail', label.offsetWidth + 'px');
  },

  renderField(field) {
    const val = this.form[field.key];
    const trainType = this.form.model_train_type || 'anima-lora';
    const { text: label, key: labelKey } = window.trainingFieldDisplay.label(field, trainType, (key, fallback) => this.t(key, fallback));
    const labelHtml = this.trainingText(labelKey);
    const hint = this._resolveFieldHintText(field, this.form, trainType);
    const docAnchor = field.docAnchorByProfile
      ? field.docAnchorByProfile[trainType] : field.docAnchor || '';
    const docSlug = field.docAnchorByProfile && !docAnchor ? null : field.docSlug;
    const docLink = docSlug
      ? `<button type="button" class="field-doc-link" @click.stop="openFieldDoc('${this.escapeAttr(docSlug)}','${this.escapeAttr(docAnchor)}')"${this.trainingI18nAttrs('docs.openGuide')}><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/></svg>${this.trainingText('docs.openGuide')}</button>`
      : '';
    const currentGroup = window.TRAIN_GROUP_MAP[this.form.model_train_type || 'anima-lora'] || 'all';
    let isRequired = field.required;
    if (!isRequired && field.requiredGroups && Array.isArray(field.requiredGroups)) {
      isRequired = field.requiredGroups.includes(currentGroup);
    }
    const requiredMark = isRequired ? '<span class="field-required" aria-hidden="true">*</span>' : '';
    const dataKey = field.key;
    const accessibleKey = field.argKey || dataKey;
    const fieldAriaLabel = this.escapeAttr(`${accessibleKey}，${label}`);
    const stepDownLabel = this.escapeAttr(this.t('common.decreaseField').replace('{field}', `${accessibleKey} ${label}`));
    const stepUpLabel = this.escapeAttr(this.t('common.increaseField').replace('{field}', `${accessibleKey} ${label}`));
    const labelAttrs = ` data-training-field-label="${this.escapeAttr(labelKey)}" data-training-field-name="${this.escapeAttr(accessibleKey)}"`;
    const isToggle = field.type === 'toggle';
    const toggleKey = field.toggleKey;
    const isStaticReadonly = field.readonly === true;
    const staticReadonlyAttrs = (isStaticReadonly ? ' readonly aria-readonly="true"' : '')
      + (toggleKey ? ` :disabled="!form.${toggleKey}"` : '');
    // Text/textarea/path fields get their input on a separate row (full-width)
    const isFullWidth = toggleKey || field.key === 'output_name' || field.type === 'textarea' || field.type === 'lora-list' || (field.role && field.role.startsWith('file-'));

    // ── Generate input HTML ──
    let inputHtml = '';
    if (field.type === 'lora-list') {
      inputHtml = this.previewLorasHtml();
    } else if (isToggle) {
      const previewScroll = dataKey === 'enable_preview'
        ? `; if ($event.target.checked) $nextTick(() => { if (form.enable_preview) scrollToSection('preview') })` : '';
      inputHtml = `<label class="toggle"><input type="checkbox" aria-label="${fieldAriaLabel}"${labelAttrs} :checked="form.${dataKey}" @change="setField('${dataKey}', $event.target.checked)${previewScroll}"><span class="toggle-track"><span class="toggle-thumb"></span></span></label>`;
    } else if (field.type === 'select') {
      const selectAlign = field.layout === 'stacked' ? 'left' : 'right';
      const dynamicSelectKeys = [
        'foreach', 'adamw_fused', 'krea_adamw_fused',
        'attn_mode', 'krea_attention_backend', 'optimizer_type',
        'lycoris_kernel_backend', 'convrot_int8_bwd',
        'compile_backend', 'dynamo_backend',
      ];
      const configExpression = dynamicSelectKeys.includes(dataKey)
        ? `() => _trainingSelectConfig(findFieldDef('${dataKey}'))` : `'${this.escJson(this._trainingSelectConfig(field))}'`;
      const triggerHtml = `<button type="button" class="anima-select-trigger" :class="{ focused: open }" @click="toggle($event)" aria-label="${fieldAriaLabel}"${labelAttrs} aria-haspopup="listbox" :aria-expanded="open ? 'true' : 'false'"><span class="anima-select-trigger-text" x-text="selectedLabel"></span><svg class="anima-select-chevron" :class="{ open: open }" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg></button>`;
      const menuHtml = '<template x-if="open" x-workspace-part="select-menu"></template>';
      inputHtml = `<div class="anima-select" x-data="animaSelect(${configExpression}, '${this.escapeAttr(val ?? '')}', {align:'${selectAlign}'})" @click.outside="close()" @anima-select-change="setField('${dataKey}', $event.detail.value)"><input type="hidden" aria-hidden="true" tabindex="-1" x-ref="modelInput" :value="form.${dataKey}">${triggerHtml}${menuHtml}</div>`;
    } else if (field.type === 'textarea') {
      inputHtml = `<textarea aria-label="${fieldAriaLabel}"${labelAttrs} :value="form.${dataKey}" @input="setField('${dataKey}', $event.target.value)" rows="3"${staticReadonlyAttrs}></textarea>`;
      if (dataKey === "positive_prompts") {
        inputHtml += this._positivePromptCountHint(dataKey);
      }
    } else if (field.type === 'stepper' || field.type === 'number') {
      const constraints = this._numberConstraints(field);
      const sStep = constraints.step || 1;
      const defaultOnBlur = dataKey === 'lr_scheduler_timescale'
        ? ` x-data="{ editing: false }" x-effect="_syncLrTimescaleDefault(editing)" :class="{ 'is-default': ['default', 'auto'].includes(_fieldSources?.lr_scheduler_timescale) }" @focus="editing = true" @blur="editing = false; if (String(form.${dataKey} ?? '').trim() === '') resetField('${dataKey}')"` : '';
      const numberAttrs = `${constraints.min !== undefined ? ` min="${this.escapeAttr(constraints.min)}"` : ''}${constraints.max !== undefined ? ` max="${this.escapeAttr(constraints.max)}"` : ''} step="${this.escapeAttr(sStep)}"`;
      inputHtml = `<div class="stepper"><button type="button" aria-label="${stepDownLabel}"${labelAttrs} data-training-field-step="decrease" @click="stepField('${dataKey}', -${sStep})">−</button><input type="number" aria-label="${fieldAriaLabel}"${labelAttrs} :value="form.${dataKey}" @input="setField('${dataKey}', $event.target.value)"${numberAttrs}${defaultOnBlur}${staticReadonlyAttrs}><button type="button" aria-label="${stepUpLabel}"${labelAttrs} data-training-field-step="increase" @click="stepField('${dataKey}', ${sStep})">+</button></div>`;
    } else {
      // Placeholders use the same profile defaults and auto-value rules as the form.
      const placeholders = this._optimizerAutoValueMap(field);
      if (Object.keys(placeholders).length || field.argKey) {
        const expression = JSON.stringify(placeholders).replace(/"/g, '&quot;');
        const defaultValue = JSON.stringify(field.default ?? '').replace(/"/g, '&quot;');
        inputHtml = `<input type="text" aria-label="${fieldAriaLabel}"${labelAttrs} :value="form.${dataKey}" @input="setField('${dataKey}', $event.target.value)" :placeholder="(${expression})[form.optimizer_type] ?? ${defaultValue}"${staticReadonlyAttrs}>`;
      } else if (field.placeholder) {
        inputHtml = `<input type="text" aria-label="${fieldAriaLabel}"${labelAttrs} :value="form.${dataKey}" @input="setField('${dataKey}', $event.target.value)" placeholder="${this.escapeAttr(field.placeholder)}"${staticReadonlyAttrs}>`;
      } else if (field.omitDefault && field.default !== undefined && field.default !== '' && field.default !== null) {
        // omitDefault 字段：值==默认值时不传，输入框用淡色 placeholder 提示默认值
        const _phVal = String(field.default).replace(/"/g, '&quot;');
        inputHtml = `<input type="text" aria-label="${fieldAriaLabel}"${labelAttrs} :value="form.${dataKey}" @input="setField('${dataKey}', $event.target.value)" placeholder="${_phVal}"${staticReadonlyAttrs}>`;
      } else {
        // DEFAULT_DIM_KEYS 字段：值==schema 原始默认值时加 is-default class，CSS 淡色模拟 placeholder 视觉
        // （假留空——值仍保留，不触发必填校验失败、不影响训练流程；改值后 class 移除恢复正常字色）
        // :class 属性用双引号包裹，内部字符串字面量必须用单引号，内部单引号转义为 \x27。
        const _dimCls = (window.DEFAULT_DIM_KEYS && window.DEFAULT_DIM_KEYS.has(dataKey) && field.default !== undefined && field.default !== '' && field.default !== null)
          ? ` :class="{ 'is-default': String(form.${dataKey}) === String('${String(field.default).replace(/'/g, '\\x27')}') }"`
          : '';
        inputHtml = `<input type="text" aria-label="${fieldAriaLabel}"${labelAttrs} :value="form.${dataKey}" @input="setField('${dataKey}', $event.target.value)"${_dimCls}${staticReadonlyAttrs}>`;
      }
    }

    // ── Embed file picker buttons inside input ──
    let controlHtml = '';
    if (field.role && field.role.startsWith('file-') && !isStaticReadonly) {
      inputHtml += `<span class="field-path-label" aria-hidden="true" x-path-label="form.${dataKey}"><bdi></bdi></span>`;
      const localBtnHtml = `<button type="button" class="btn-icon" x-show="localPickerAvailable" @click="localFilePicker('${dataKey}','${field.role}')" :title="t('common.localPicker')" :aria-label="t('common.browseLocal')"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg></button>`;
      controlHtml = `<div class="field-input-wrap">${inputHtml}<div class="field-input-actions">${localBtnHtml}<button type="button" class="btn-icon" @click="builtinFilePicker('${dataKey}','${field.role}')" :title="t('common.builtinBrowser')" :aria-label="t('common.searchBuiltin')"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg></button></div></div>`;
    } else {
      controlHtml = inputHtml;
    }

    // ── Reset button + popup menu (in secondary layer) ──
    const _resetSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>`;
    const _undoSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="1 4 1 10 7 10"/><path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10"/></svg>`;
    const _dotsSvg = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="5" r="1"/><circle cx="12" cy="12" r="1"/><circle cx="12" cy="19" r="1"/></svg>`;
    // Mount on first use, then retain x-show so closing keeps its exit animation.
    // Translate at mount time too: a language change does not traverse templates.
    const _menuPopupHtml = `<template x-if="mounted"><div class="field-menu-popup" x-ref="menu" x-show="open" :class="{ 'is-positioned': positioned }" :inert="!open" :id="$id('field-menu')" role="menu" :aria-label="t('common.fieldActions')" x-cloak><button type="button" role="menuitem" tabindex="-1" @click="undoField('${dataKey}');close()">${_undoSvg}<span x-text="t('common.undoField')"></span></button><button type="button" role="menuitem" tabindex="-1" @click="resetField('${dataKey}');close()">${_resetSvg}<span x-text="t('common.resetField')"></span></button></div></template>`;

    // ── Conditional display ──
    // LyCORIS 面板字段在主表单里只对原生模块（非 lycoris.kohya）显示；
    // lycoris.kohya 下它们收进 LyCORIS 弹窗（renderLycorisPanel 以 lycorisPanel 标记渲染）。
    const condField = this._lycorisMainFormConditions(field);
    const condShowIf = condField ? condField.showIf : field.showIf;
    const condShowIfAny = condField ? condField.showIfAny : field.showIfAny;
    let condClass = '';
    let condAttrs = '';
    if (condShowIf) {
      const sf = condShowIf;
      if (Array.isArray(sf)) {
        // Multi-condition AND: store JSON for evaluation
        condAttrs = ` data-show-if-all='${this.esc(JSON.stringify(sf))}'`;
        const condMet = sf.every(c => this._evalShowIfCond(c));
        condClass = condMet ? ' field-conditional' : ' field-conditional field-hidden';
      } else {
        // Single condition (existing logic)
        const parentVal = this.form[sf.key];
        let condMet = false;
        condAttrs = ` data-show-if-key="${this.escapeAttr(sf.key)}"`;
        if (sf.eq !== undefined) {
          condMet = String(parentVal) === String(sf.eq);
          condAttrs += ` data-show-if-eq="${this.escapeAttr(sf.eq)}"`;
          if (sf.or && Array.isArray(sf.or)) {
            condMet = condMet || sf.or.some(function(v) { return String(parentVal) === String(v); });
            condAttrs += ` data-show-if-or="${this.escapeAttr(sf.or.join(','))}"`;
          }
        } else if (sf.neq !== undefined) {
          condMet = String(parentVal) !== String(sf.neq) && parentVal !== null && parentVal !== undefined && parentVal !== '';
          condAttrs += ` data-show-if-neq="${this.escapeAttr(sf.neq)}"`;
        }
        condClass = condMet ? ' field-conditional' : ' field-conditional field-hidden';
      }
    } else if (condShowIfAny) {
      // OR-of-ANDs: list[list[dict]] — 任一内层 AND 组全成立即显示
      condAttrs = ` data-show-if-any='${this.esc(JSON.stringify(condShowIfAny))}'`;
      const condMet = condShowIfAny.some(group => group.every(c => this._evalShowIfCond(c)));
      condClass = condMet ? ' field-conditional' : ' field-conditional field-hidden';
    }

    // ── Readonly If ──
    let readonlyAttrs = '';
    let readonlyWarnHtml = '';
    if (field.readonlyIf) {
      const rf = field.readonlyIf;
      const parentVal = this.form[rf.key];
      let readonlyMet = false;
      readonlyAttrs = ` data-readonly-if-key="${this.escapeAttr(rf.key)}"`;
      if (rf.eq !== undefined) {
        readonlyMet = String(parentVal) === String(rf.eq);
        readonlyAttrs += ` data-readonly-if-eq="${this.escapeAttr(rf.eq)}"`;
        if (rf.or && Array.isArray(rf.or)) {
          readonlyMet = readonlyMet || rf.or.some(v => String(parentVal) === String(v));
          readonlyAttrs += ` data-readonly-if-or="${this.escapeAttr(rf.or.join(','))}"`;
        }
      } else if (rf.neq !== undefined) {
        readonlyMet = String(parentVal) !== String(rf.neq) && parentVal !== null && parentVal !== undefined && String(parentVal) !== '';
        readonlyAttrs += ` data-readonly-if-neq="${this.escapeAttr(rf.neq)}"`;
      }
      if (readonlyMet) {
        readonlyAttrs += ` data-readonly-if-active="1"`;
        const reasonText = rf.reasonKey ? this.t(rf.reasonKey) : '';
        if (reasonText) {
          readonlyWarnHtml = `<div class="field-readonly-warn">${reasonText}</div>`;
        }
      }
      if (rf.reasonKey) {
        readonlyAttrs += ` data-readonly-if-reason="${this.escapeAttr(rf.reasonKey)}"`;
      }
    }

    // ── Readonly If Any ──
    // OR clauses; nested arrays represent AND groups.
    if (!field.readonlyIf && field.readonlyIfAny && Array.isArray(field.readonlyIfAny)) {
      const met = this._readonlyIfAnyMet(field.readonlyIfAny);
      readonlyAttrs = ` data-readonly-if-any='${this.esc(JSON.stringify(field.readonlyIfAny))}'`;
      if (field.readonlyReasonKey) {
        readonlyAttrs += ` data-readonly-if-reason="${this.escapeAttr(field.readonlyReasonKey)}"`;
      }
      if (met) {
        readonlyAttrs += ` data-readonly-if-active="1"`;
        const reasonText = field.readonlyReasonKey ? this.t(field.readonlyReasonKey) : '';
        if (reasonText) {
          readonlyWarnHtml = `<div class="field-readonly-warn">${reasonText}</div>`;
        }
      }
    }

    // ── Capability one-way lock (unsupported toggles locked when OFF; imported ON stays editable to turn off) ──
    let capabilityReadonlyActive = false;
    if (!field.readonlyIf && !field.readonlyIfAny && dataKey === 'xformers') {
      readonlyAttrs = ' data-capability-readonly="1"';
      const capReason = this._capabilityReadonlyReasonKey?.(dataKey) || '';
      if (capReason) {
        capabilityReadonlyActive = true;
        readonlyAttrs += ` data-readonly-if-active="1" data-readonly-if-reason="${this.escapeAttr(capReason)}"`;
        const reasonText = this.t(capReason);
        if (reasonText) {
          readonlyWarnHtml = `<div class="field-readonly-warn">${this.esc(reasonText)}</div>`;
        }
      }
    }

    // ── Nested detection (explicit layout parent or conditional parent) ──
    // 计算嵌套层级：一个字段的层级 = 其布局父字段的层级 + 1，父级若无则为 0。
    // 这样"开关→选项→子选项"的树形层级通过递增缩进 + 加深左边框一眼可读。
    const isNested = field.section !== 'preview' && Boolean(this._fieldLayoutParentKey(field));
    const nestLevel = isNested ? this._nestLevel(field) : 0;
    const nestedClass = isNested ? ' field-nested' : '';
    const nestLevelAttr = ` data-nest-level="${nestLevel}"`;

    // ── Build body row ──
    // 优化器参数显示写入 optimizer_args 的名称，与文档和日志保持一致。
    // 表单每次只显示当前优化器的参数。
    const displayKey = field.argKey || dataKey;
    const inlineQuickAction = this._renderOutputNameQuickAction(field);
    const infoHtml = field.labelOnly
      ? `<div class="field-info"><div class="field-key">${labelHtml}${requiredMark}${docLink}</div>${field.helpKey ? `<div class="field-desc">${this.trainingText(field.helpKey)}</div>` : ''}</div>`
      : `<div class="field-info"><div class="field-key">${this.esc(displayKey)}${requiredMark}</div><div class="field-desc">${labelHtml}${docLink}</div></div>`;
    let controlSection = '';
    let fullWidthRow = '';
    if (isFullWidth) {
      // Textarea / path: info on top, input full-width below (outside field-row)
      const toggleHtml = toggleKey
        ? `<label class="toggle"><input type="checkbox" aria-label="${fieldAriaLabel}"${labelAttrs} :checked="form.${toggleKey}" @change="setField('${toggleKey}', $event.target.checked)"><span class="toggle-track"><span class="toggle-thumb"></span></span></label>`
        : '';
      const promptAction = ['positive_prompts', 'krea_sample_prompts'].includes(dataKey)
        ? `<button type="button" class="btn btn-preview btn-sm" data-dialog-opens="promptWorkbenchDialog" @click="openPromptWorkbench('${dataKey}')"><span x-text="t('promptWorkbench.open')"></span></button>` : '';
      const headerInfoHtml = inlineQuickAction
        ? `<div class="field-info-group">${infoHtml}${inlineQuickAction}</div>`
        : infoHtml;
      controlSection = headerInfoHtml + toggleHtml + (field.controlActions || '');
      fullWidthRow = (promptAction ? `<div class="pw-entry">${promptAction}</div>` : '')
        + `<div class="field-input-row">${controlHtml}</div>`;
    } else {
      // Standard: info left, control right — single flex row
      controlSection = `${infoHtml}<div class="field-control">${this._renderFieldQuickActions(field)}${controlHtml}${field.controlActions || ''}</div>`;
    }

    // ── Assemble ──
    // 绿色"已填"指示条：仅 FILLED_INDICATOR_KEYS 字段，判定非空且非 schema 原始默认值。
    // schema default 在渲染期已知，序列化为字面量拼进 Alpine 表达式（运行期无需访问 field 对象）。
    // 注意：:class 整个属性用双引号包裹，Alpine 表达式内的字符串字面量必须用单引号（双引号会截断 HTML 属性）。
    // default 值用单引号包裹，内部单引号转义为 \x27 避免破坏表达式。
    const _filledKey = `'${dataKey.replace(/'/g, '\\x27')}'`;
    const _filledDefaultLit = field.default !== undefined
      ? `'${String(field.default).replace(/'/g, '\\x27')}'`
      : 'undefined';
    const _filledExpr = `window.FILLED_INDICATOR_KEYS.has(${_filledKey}) && form.${dataKey} !== '' && form.${dataKey} !== null && form.${dataKey} !== undefined && String(form.${dataKey}) !== String(${_filledDefaultLit})`;
    const fieldMenuHtml = isStaticReadonly ? '' : `<div class="field-menu-wrap" x-data="actionMenu" x-id="['field-menu']" @keydown="key($event)" @click.outside="close(false)" @pointerenter="hoverEnter($event)" @pointerleave="hoverLeave()" @focusout="focusOut($event)">
          <button type="button" class="btn-menu" x-ref="trigger" :aria-label="t('common.fieldActions')" aria-haspopup="menu" :aria-expanded="open" :aria-controls="mounted ? $id('field-menu') : null" @click="toggle()">${_dotsSvg}</button>
          ${_menuPopupHtml}
        </div>`;
    const staticReadonlyClass = (isStaticReadonly || capabilityReadonlyActive) ? ' field-readonly' : '';
    const valueChangedExpr = `String(form.${dataKey}) !== String(formDefaults.${dataKey})`;
    const changedExpr = toggleKey
      ? `form.${toggleKey} && (${valueChangedExpr} || String(form.${toggleKey}) !== String(formDefaults.${toggleKey}))`
      : valueChangedExpr;
    const hintExpr = `fieldHintText('${this.escapeAttr(dataKey)}')`;
    const hintHtml = field.hintKeyBy
      ? `<div class="field-hint" x-show="${hintExpr}" x-text="${hintExpr}">${this.esc(hint)}</div>`
      : (hint ? `<div class="field-hint">${this.trainingText(this._resolveFieldHintKey(field, this.form, trainType))}</div>` : '');
    const kreaSampleModeHtml = trainType === 'krea2-lora' && dataKey === 'enable_krea_samples'
      ? `<div class="field-hint" data-krea-sample-mode role="status" aria-live="polite" x-show="form.enable_krea_samples" x-text="kreaSampleModeText()">${this.esc(this.kreaSampleModeText())}</div>`
      : '';
    return `<div class="field${condClass}${nestedClass}${staticReadonlyClass}" :class="{ 'field-changed': ${changedExpr}, 'field-filled': ${_filledExpr} }" data-field-row="${this.escapeAttr(dataKey)}"${condAttrs}${readonlyAttrs}${nestLevelAttr}>
      <div class="field-row${field.layout === 'stacked' && !isFullWidth ? ' is-stacked' : ''}">
        ${controlSection}
        ${fieldMenuHtml}
      </div>
      ${fullWidthRow}
      ${hintHtml}
      ${kreaSampleModeHtml}
      <template x-if="formErrors && formErrors.${dataKey}"><div class="field-error"><span x-html="fieldErrorHtml('${dataKey}')"></span></div></template>
      ${this._getEnvHint(dataKey)}
      ${this._getOutputPathHint(dataKey)}
      ${readonlyWarnHtml}
    </div>`;
  },

  _envComponentState(kind) {
    const statusMap = { flash_attn: this.faStatus, xformers: this.xfStatus, triton: this.tritonStatus };
    const status = statusMap[kind] || null;
    const cap = this.systemCapabilities?.capabilities?.[kind] || null;
    if (!status && !cap) return null;
    const installed = status ? !!status.installed : !!cap?.installed;
    let canInstall = true;
    if (status && typeof status.can_install === 'boolean') canInstall = status.can_install;
    else if (cap && typeof cap.can_install === 'boolean') canInstall = cap.can_install;
    const reason = status?.reason || cap?.reason || null;
    return { installed, canInstall, reason };
  },

  _isBitsandbytes8bitOptimizer(value = this.form?.optimizer_type) {
    const normalized = String(value || '').trim().toLowerCase();
    if (!normalized) return false;
    return ['adamw8bit', 'pagedadamw8bit', 'lion8bit', 'pagedlion8bit'].includes(normalized)
      || normalized.startsWith('bitsandbytes.optim.');
  },

  _compileUsesInductor(key, values = this.form) {
    const f = values || {};
    const backendKey = (key === 'torch_compile' || key === 'dynamo_backend') ? 'dynamo_backend' : 'compile_backend';
    return String(f[backendKey] || 'inductor').trim().toLowerCase() === 'inductor';
  },

  _capabilityOptionDisabledReason(key, value) {
    switch (key) {
      case 'attn_mode':
        if (value === 'flash') {
          const st = this._envComponentState('flash_attn');
          if (st && !st.installed && !st.canInstall) return this.t('environment.envHintFlashUnsupported');
        }
        if (value === 'xformers') {
          const st = this._envComponentState('xformers');
          if (st && !st.installed && !st.canInstall) return this.t('environment.envHintXformersUnsupported');
        }
        return '';
      case 'krea_attention_backend':
        if (value === 'flash_attn') {
          const st = this._envComponentState('flash_attn');
          if (st && !st.installed && !st.canInstall) return this.t('environment.envHintFlashUnsupported');
        }
        if (value === 'xformers') {
          const st = this._envComponentState('xformers');
          if (st && !st.installed && !st.canInstall) return this.t('environment.envHintXformersUnsupported');
        }
        return '';
      case 'optimizer_type':
        if (this.systemCapabilities?.capabilities?.bitsandbytes_8bit?.available === false
            && this._isBitsandbytes8bitOptimizer(value)) {
          return this.t('environment.envHintBitsandbytesUnavailable');
        }
        return '';
      case 'lycoris_kernel_backend':
        if (this.systemCapabilities?.backend === 'rocm' && value === 'tilelang') {
          return this.t('environment.envHintTilelangRocmUnsupported');
        }
        return '';
      case 'convrot_int8_bwd':
        if (value === 'int8') {
          const st = this._envComponentState('triton');
          if (st && !st.installed && !st.canInstall) return this.t('environment.envHintConvrotInt8BwdUnsupported');
        }
        return '';
      case 'compile_backend':
      case 'dynamo_backend':
        if (value === 'inductor') {
          const st = this._envComponentState('triton');
          if (st && !st.installed && !st.canInstall) return this.t('environment.envHintTritonUnsupported');
        }
        return '';
      default:
        return '';
    }
  },

  _capabilityReadonlyReasonKey(key) {
    if (!this.form) return '';
    if (key === 'xformers') {
      if (this.form.xformers === true) return '';
      const st = this._envComponentState('xformers');
      return st && !st.installed && !st.canInstall ? 'environment.envHintXformersUnsupported' : '';
    }
    return '';
  },

  _envHintKey(dataKey) {
    const f = this.form || {};
    switch (dataKey) {
      case 'attn_mode':
        if (f.attn_mode === 'flash') {
          const st = this._envComponentState('flash_attn');
          if (st && !st.installed) {
            return st.canInstall ? 'environment.envHintFlashNotInstalled' : 'environment.envHintFlashUnsupported';
          }
        }
        if (f.attn_mode === 'xformers') {
          const st = this._envComponentState('xformers');
          if (st && !st.installed) {
            return st.canInstall ? 'environment.envHintXformersNotInstalled' : 'environment.envHintXformersUnsupported';
          }
        }
        return '';
      case 'krea_attention_backend':
        if (f.krea_attention_backend === 'flash_attn') {
          const st = this._envComponentState('flash_attn');
          if (st && !st.installed) {
            return st.canInstall ? 'environment.envHintFlashNotInstalled' : 'environment.envHintFlashUnsupported';
          }
        }
        if (f.krea_attention_backend === 'xformers') {
          const st = this._envComponentState('xformers');
          if (st && !st.installed) {
            return st.canInstall ? 'environment.envHintXformersNotInstalled' : 'environment.envHintXformersUnsupported';
          }
        }
        return '';
      case 'xformers':
        if (f.xformers) {
          const st = this._envComponentState('xformers');
          if (st && !st.installed) {
            return st.canInstall ? 'environment.envHintXformersNotInstalled' : 'environment.envHintXformersUnsupported';
          }
        }
        return '';
      case 'compile':
      case 'torch_compile':
        if (f[dataKey] && this._compileUsesInductor(dataKey, f)) {
          const st = this._envComponentState('triton');
          if (st && !st.installed) {
            return st.canInstall ? 'environment.envHintTritonNotInstalled' : 'environment.envHintTritonUnsupported';
          }
        }
        return '';
      case 'optimizer_type':
        if (this.systemCapabilities?.capabilities?.bitsandbytes_8bit?.available === false
            && this._isBitsandbytes8bitOptimizer(f.optimizer_type)) {
          return 'environment.envHintBitsandbytesUnavailable';
        }
        return '';
      case 'lycoris_kernel_backend':
        if (this.systemCapabilities?.backend === 'rocm' && f.lycoris_kernel_backend === 'tilelang') {
          return 'environment.envHintTilelangRocmUnsupported';
        }
        return '';
      case 'convrot_int8_bwd':
        if (f.convrot_int8_bwd === 'int8') {
          const st = this._envComponentState('triton');
          if (st && !st.installed) {
            return st.canInstall ? 'environment.envHintConvrotInt8BwdTritonNotInstalled' : 'environment.envHintConvrotInt8BwdUnsupported';
          }
        }
        return '';
      default:
        return '';
    }
  },

  envHintText(dataKey) {
    switch (this._envHintKey(dataKey)) {
      case 'environment.envHintFlashNotInstalled': return this.t('environment.envHintFlashNotInstalled');
      case 'environment.envHintFlashUnsupported': return this.t('environment.envHintFlashUnsupported');
      case 'environment.envHintXformersNotInstalled': return this.t('environment.envHintXformersNotInstalled');
      case 'environment.envHintXformersUnsupported': return this.t('environment.envHintXformersUnsupported');
      case 'environment.envHintTritonNotInstalled': return this.t('environment.envHintTritonNotInstalled');
      case 'environment.envHintTritonUnsupported': return this.t('environment.envHintTritonUnsupported');
      case 'environment.envHintBitsandbytesUnavailable': return this.t('environment.envHintBitsandbytesUnavailable');
      case 'environment.envHintTilelangRocmUnsupported': return this.t('environment.envHintTilelangRocmUnsupported');
      case 'environment.envHintConvrotInt8BwdTritonNotInstalled': return this.t('environment.envHintConvrotInt8BwdTritonNotInstalled');
      case 'environment.envHintConvrotInt8BwdUnsupported': return this.t('environment.envHintConvrotInt8BwdUnsupported');
      default: return '';
    }
  },

  // ── 环境联动提示：检查当前字段值依赖的后端是否已安装或受当前 GPU 后端支持（Alpine 响应式）──
  // x-show 与扩展状态、systemCapabilities 及 form 值联动。
  _getEnvHint(dataKey) {
    switch (dataKey) {
      case 'resolution':
        return `<div class="timestep-preview-entry"><button type="button" class="btn btn-preview btn-sm" data-dialog-opens="cropPreviewDialog"
          @click="openCropPreview()"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M6 3v15h15M3 6h15v15"/></svg><span x-text="t('cropPreview.open')"></span></button></div>`;
      case 'timestep_sampling':
        return `<div class="timestep-preview-entry">
          <button type="button" class="btn btn-preview btn-sm" data-dialog-opens="timestepPreviewDialog" @click="openTimestepPreview()">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M4 19V9"/><path d="M10 19V5"/><path d="M16 19v-7"/><path d="M22 19V3"/></svg>
            <span x-text="t('timestepPreview.open')">View timestep distribution</span>
          </button>
        </div>`;
      case 'lr_scheduler':
        return `<div class="lr-preview-entry">
          <button type="button" class="btn btn-preview btn-sm" data-dialog-opens="lrPreviewDialog" @click="openLrPreview()">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M4 19V9"/><path d="M10 19V5"/><path d="M16 19v-7"/><path d="M22 19V3"/></svg>
            <span x-text="t('lrPreview.open')">View learning-rate curve</span>
          </button>
        </div>`;
      case 'network_module':
        return this._shapePreviewEntry();
      case 'attn_mode':
      case 'krea_attention_backend':
      case 'xformers':
      case 'compile':
      case 'torch_compile':
      case 'optimizer_type':
      case 'lycoris_kernel_backend':
      case 'convrot_int8_bwd': {
        const keyLit = this.escapeJsString(dataKey);
        return `<div x-show="envHintText('${keyLit}')" x-cloak class="field-hint field-hint-warn" x-text="envHintText('${keyLit}')">${this.esc(this.envHintText(dataKey))}</div>`;
      }
    }
    return '';
  },

  _getOutputPathHint(dataKey) {
    if (dataKey !== 'output_dir') return '';
    return `<div class="output-path-hint" x-show="outputPathHintVisible()" :class="outputPathStatusClass()" role="status" aria-live="polite" x-cloak>
      <div class="output-path-hint-summary"><span class="output-path-hint-dot" aria-hidden="true"></span><span x-text="outputPathSummaryText()"></span></div>
    </div>`;
  },

  // positive prompts line count hint: real-time sample count below textarea
  _positivePromptCountHint(dataKey) {
    if (this.form.model_train_type === 'moss-image-lora') return '';
    var h = [];
    h.push('<div class="field-hint field-hint-warn" x-show="(form.');
    h.push(dataKey);
    h.push(" || '').split('\\n').filter(function(l){return l.trim()}).length >= 2\"");
    h.push(" x-text=\"t('field.samplePromptsCountHint').replaceAll('{n}', (form.");
    h.push(dataKey);
    h.push(" || '').split('\\n').filter(function(l){return l.trim()}).length)\"></div>");
    return h.join('');
  },

  // esc() 定义在 utils.js（跨模块共享，monitor/environment 渲染层同样依赖）。
  // Canonical HTML escape for '-delimited attributes (also escapes single quotes).
  escapeAttr(s) { return window.escHtml(s); },
  // JS string escape for embedding values into @click="func('...')" etc.
  escapeJsString(s) { if (s == null) return ''; return String(s).replace(/\\/g,'\\\\').replace(/'/g,"\\'").replace(/\n/g,'\\n').replace(/\r/g,'\\r').replace(/\u2028/g,'\\u2028').replace(/\u2029/g,'\\u2029'); },
  escJson(obj) { try { return btoa(new TextEncoder().encode(JSON.stringify(obj)).reduce((s,b)=>s+String.fromCharCode(b),'')); } catch (e) { console.error('escJson failed:', e); return btoa('{"options":[]}'); } },

  findFieldDef(key) {
    const sections = this._allSections();
    for (const s of sections) {
      const f = s.fields.find(x => x.key === key);
      if (f) return f;
    }
    return null;
  },

  // ── Nest level: depth of explicit/conditional layout ancestry ──
  // 一个字段的层级 = 其布局父字段层级 + 1；无则为 0。
  // 用于递增缩进与左边框深浅，让"开关→选项→子选项"层级一眼可读。
  _nestLevelCache: null,
  _nestLevel(field) {
    if (!this._fieldLayoutParentKey(field)) return 0;
    // 构建一次 key→field 映射，避免重复遍历（render 时调用频繁）
    if (!this._nestLevelCache) {
      const map = {};
      this._allSections().forEach(s => s.fields.forEach(f => { map[f.key] = f; }));
      this._nestLevelCache = map;
    }
    let level = 0;
    let cur = field;
    const guard = new Set();
    while (cur && this._fieldLayoutParentKey(cur) && !guard.has(cur.key)) {
      guard.add(cur.key);
      level += 1;
      const parentKey = this._fieldLayoutParentKey(cur);
      cur = parentKey ? this._nestLevelCache[parentKey] : undefined;
    }
    return level;
  },
};
