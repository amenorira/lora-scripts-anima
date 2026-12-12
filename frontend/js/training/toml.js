/* ================================================================
   training-toml.js — TOML generation, Training start/stop
   Mixin merged into animaApp Alpine component
   ================================================================ */

window.trainingTomlMixin = {
  tomlRaw: '',
  tomlHighlighted: '',
  isTraining: false,
  trainingStarting: false,
  isIdle: true,
  taskId: null,
  statusText: 'Idle',
  _tomlDebounceTimer: null,
  _tomlPreviewIdleHandle: null,
  _tomlPreviewChangedKey: '',
  _tomlPreviewScrollFrame: null,
  _tomlPreviewUserScrollUntil: 0,

  // ── TOML ────────────────────────────────────────────────
  // 按表单分组顺序（getVisibleSections 返回 registry section_order + 字段顺序）
  // 生成 TOML 行，使预览顺序 == 参数设置面板顺序。network_args 插在 network 分组后，
  // optimizer_args 插在 optimizer 分组后。omitDefault 字段在值==默认值时跳过（不显示/不传）。
  updateToml() {
    const trainType = this.form.model_train_type || 'anima-lora';
    if (trainType === 'krea2-lora') {
      this._updateKrea2Toml();
      return;
    }
    // Export the effective settings after imports, undo and field resets as well.
    this._enforceImageAugmentationUiConstraints();
    this._enforceCheckpointingUiConstraints?.();
    this._enforceMossTextEncoderFreeze();
    if (this.form.lr_scheduler === 'piecewise_constant') this.form.lr_warmup_steps = 0;
    const allSections = window.getVisibleSections(trainType);
    const fieldByKey = new Map(
      allSections.flatMap(section => (section.fields || []).map(field => [field.key, field]))
    );

    // Collect which LyCORIS UI fields are active (visible in form based on showIf/showIfAny)
    const activeLycorisKeys = new Set();
    const networkModule = this.form.network_module || '';
    const isKohya = networkModule === 'lycoris.kohya';

    // 参数映射和字段目标由后端注册表提供，预览与训练共用同一份定义。

    // 分组桶：key=sectionKey → value=行数组。按 allSections 顺序填充再拼接，保证预览==表单顺序。
    const sectionLines = {};
    allSections.forEach(s => { sectionLines[s.key] = []; });

    const pushLine = (sectionKey, line) => {
      if (sectionLines[sectionKey]) sectionLines[sectionKey].push(line);
    };

    // Portable configs need to retain the application profile selector. The
    // backend consumes it for core routing and filters it before trainer launch.
    pushLine('model', `model_train_type = "${trainType}"`);

    // 遍历 sections → fields，按表单同序处理
    for (const section of allSections) {
      for (const f of (section.fields || [])) {
        const k = f.key;
        if (f.hidden) continue;
        if (!this._fieldShowIfMet(f)) continue;
        if (k.startsWith('_')) continue;

        const v = this.form[k];
        if ((v === '' && !f.keepEmpty) || v === null || v === undefined) continue;

        // omitDefault：值==默认值时不传/不显示（仅 registry default == sd-scripts default 的字段标记）
        if (f.omitDefault && f.default !== undefined && String(v) === String(f.default)) continue;

        // Collect LyCORIS UI fields for network_args formatting
        if (f.networkArg && f.networkModules.includes(networkModule)) {
          activeLycorisKeys.add(k);
          continue; // not added as top-level line
        }

        if (f.target && f.target !== 'toml') continue;

        if (typeof v === 'boolean') { pushLine(section.key, `${k} = ${v}`); }
        else if (typeof v === 'number') {
          const formatted = k === 'vram_limit_fraction' && Number.isInteger(v) ? v.toFixed(1) : v;
          pushLine(section.key, `${k} = ${formatted}`);
        }
        else {
          const coerced = (f.valueType || f.type) === 'number' ? this._coerceNum(v) : v;
          if (coerced !== v) {
            const formatted = k === 'vram_limit_fraction' && Number.isInteger(coerced) ? coerced.toFixed(1) : coerced;
            pushLine(section.key, `${k} = ${formatted}`);
          }
          else { pushLine(section.key, `${k} = "${String(v).replace(/\\/g,'\\\\').replace(/"/g,'\\"')}"`); }
        }
      }
    }

    // ── Build network_args（插在 network 分组末尾）──────────────
    const LORAPLUS_ARG_KEYS = [
      'loraplus_lr_ratio',
      'loraplus_unet_lr_ratio',
      'loraplus_text_encoder_lr_ratio',
    ];
    const isManagedLoraplusArg = item => {
      const key = String(item).split('=', 1)[0].trim();
      return LORAPLUS_ARG_KEYS.includes(key) || (trainType === 'moss-image-lora'
        && ['train_llm_adapter', 'train_text_embedder'].includes(key));
    };
    const netArgsArr = [];
    const netCustom = this.form.network_args_custom;
    if (netCustom && typeof netCustom === 'string') {
      netArgsArr.push(...netCustom.split('\n').map(s => s.trim()).filter(s => s && !isManagedLoraplusArg(s)));
    }
    // 合并开关注入的正则模式（与 adapter.py 的 _extract_keyed_patterns 对齐），
    // 避免与 network_args_custom 中同 key 项冲突。
    const mergePatternArg = (argKey, pattern) => {
      const idx = netArgsArr.findIndex(item => String(item).split('=', 1)[0].trim() === argKey);
      let patterns = [];
      if (idx >= 0) {
        const raw = String(netArgsArr.splice(idx, 1)[0]).split('=').slice(1).join('=').trim();
        const quoted = [...raw.matchAll(/'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)"/g)]
          .map(m => (m[1] !== undefined ? m[1] : m[2]).replace(/\\(['"\\])/g, '$1'));
        patterns = quoted.length > 0 ? quoted : (raw ? [raw] : []);
      }
      if (!patterns.includes(pattern)) patterns.push(pattern);
      const literal = '[' + patterns.map(p => `'${String(p).replace(/\\/g, '\\\\').replace(/'/g, "\\'")}'`).join(', ') + ']';
      netArgsArr.push(`${argKey}=${literal}`);
    };
    // MLP / FFN 层开关（默认开启，关闭时 → exclude_patterns），与 adapter.py 2.55 节一致
    const mlpField = fieldByKey.get('train_mlp');
    const mlpPattern = mlpField?.excludePatternByProfile?.[trainType];
    if (
      this.form.train_mlp === false
      && mlpPattern
      && Array.isArray(mlpField?.excludeModules)
      && mlpField.excludeModules.includes(networkModule)
      && this._fieldShowIfMet(mlpField)
    ) {
      mergePatternArg('exclude_patterns', mlpPattern);
    }
    // AdaLN 调制层开关（Anima）→ include_patterns，与 adapter.py 2.6 节一致：
    // 用户在 network_args_custom 手写的同 key 项必须并集合成单条，
    // 否则 sd-scripts 端 net_kwargs 同 key 后者覆盖前者，会静默丢一边。
    const adalnField = fieldByKey.get('train_adaln');
    if (this.form.train_adaln === true && adalnField?.includePattern && this._fieldShowIfMet(adalnField)) {
      mergePatternArg('include_patterns', adalnField.includePattern);
    }
    // LyCORIS UI fields → key=value
    for (const k of activeLycorisKeys) {
      const v = this.form[k];
      // 与 adapter.py _is_empty_value 对齐：跳过 None/undefined/空串/NaN。
      // 注意：布尔 False 不跳过（adapter 明确"toggle 关闭时应显式传入 false"）。
      // 默认值已在收集阶段（omitDefault）过滤，此处剩下的都是用户显式设置的非默认值。
      if (v === null || v === undefined || v === '') continue;
      if (typeof v === 'number' && isNaN(v)) continue;
      const field = fieldByKey.get(k);
      const argKey = field.networkArgByModule?.[networkModule] || field.networkArg;
      const val = typeof v === 'boolean' ? String(v).toLowerCase() : String(v);
      netArgsArr.push(`${argKey}=${val}`);
    }
    // lycoris_anima_* 是 UI-only：上游 LyCORIS 只在预设文件里消费 exclude_name
    // （create_network 无 kwargs 支持），运行时由后端把内置预设全集 + 排除规则生成
    // 匿名预设文件并以 preset=<文件路径> 生效。导出的 network_args 保持 preset=<名称>。
    // 排除规则在 LyCORIS 面板预览（lycorisConfigPreview）中可见。
    if (netArgsArr.length > 0) {
      const quoted = netArgsArr.map(s => `"${s.replace(/\\/g,'\\\\').replace(/"/g,'\\"')}"`).join(', ');
      pushLine('network', `network_args = [${quoted}]`);
    }
    // 排除规则不进 network_args（上游只在预设文件里读 exclude_name，运行时由后端
    // 生成匿名预设文件注入），在 network_args 下方以注释形式展示，便于查看。
    const exclusion = isKohya && this._lycorisExclusionPreview();
    if (exclusion) pushLine('network', '# ' + exclusion);

    // ── Build optimizer_args（插在 optimizer 分组末尾）──────────
    const optArgsArr = this._buildOptimizerArgs(this.form);
    if (optArgsArr.length > 0) {
      const quoted = optArgsArr.map(s => `"${s.replace(/\\/g,'\\\\').replace(/"/g,'\\"')}"`).join(', ');
      pushLine('optimizer', `optimizer_args = [${quoted}]`);
    }
    const schedulerArgs = this._buildSchedulerArgs(this.form);
    if (schedulerArgs.length > 0) pushLine('optimizer', `lr_scheduler_args = ${JSON.stringify(schedulerArgs)}`);

    // ── 按 section_order 拼接所有分组行 ─────────────────────────
    const lines = this._groupTomlSectionLines(allSections, sectionLines);

    this.tomlRaw = lines.join('\n') || '# ' + this.t('common.emptyParameterPreview');
    this._renderTomlPreview(lines, this.t('common.emptyParameterPreview'));
  },

  // Render the copyable Krea 2 application preset with the same TOML
  // highlighting as the SDXL and Anima previews.
  _highlightToml(lines, interactive = false) {
    return lines.map(line => {
      if (line === '') {
        return '<span class="toml-line toml-line-empty" aria-hidden="true">&nbsp;</span>';
      }
      if (line.startsWith('#')) {
        return `<span class="toml-line"><span class="toml-line-content toml-comment">${this._tomlSoftBreaks(this.esc(line))}</span></span>`;
      }
      const eq = line.indexOf('=');
      if (eq === -1) {
        return `<span class="toml-line"><span class="toml-line-content">${this._tomlSoftBreaks(this.esc(line))}</span></span>`;
      }
      const key = line.substring(0, eq).trim();
      const val = line.substring(eq + 1).trim();
      const label = this._tomlSoftBreaks(this.esc(key), true);
      const name = interactive
        ? `<button type="button" class="toml-key" aria-label="${this.esc(key)}">${label}</button>`
        : `<span class="toml-key">${label}</span>`;
      return `<span class="toml-line" data-param-key="${this.esc(key)}"><span class="toml-line-content">${name} <span class="toml-eq">=</span> ${this._highlightTomlValue(key, val)}</span></span>`;
    }).join('');
  },

  _highlightTomlValue(key, value) {
    if (['network_args', 'optimizer_args', 'lr_scheduler_args'].includes(key) && value.startsWith('[')) {
      const parts = [];
      const pattern = /"((?:\\.|[^"\\])*)"/g;
      let cursor = 0;
      let match;
      while ((match = pattern.exec(value)) !== null) {
        if (match.index > cursor) {
          parts.push(`<span class="toml-num">${this._tomlSoftBreaks(this.esc(value.slice(cursor, match.index)))}</span>`);
        }
        const argKey = String(match[1]).split('=', 1)[0].trim();
        parts.push(`<span class="toml-arg-token toml-str" data-toml-arg-key="${this.esc(argKey)}">${this._tomlSoftBreaks(this.esc(match[0]))}</span>`);
        cursor = pattern.lastIndex;
      }
      if (cursor > 0) {
        if (cursor < value.length) {
          parts.push(`<span class="toml-num">${this._tomlSoftBreaks(this.esc(value.slice(cursor)))}</span>`);
        }
        return parts.join('');
      }
    }
    const valueClass = (value.startsWith('"') || value.startsWith("'")) ? 'toml-str' : 'toml-num';
    return `<span class="${valueClass}">${this._tomlSoftBreaks(this.esc(value))}</span>`;
  },

  // Soft break opportunities keep long paths/argument lists readable without
  // introducing a horizontal scrollbar. Copying still uses tomlRaw, not this HTML.
  _tomlSoftBreaks(text, allowUnderscore) {
    const pattern = allowUnderscore ? /([_.\/,=:])/g : /([\/,=:])/g;
    return String(text).replace(pattern, '$1<wbr>');
  },

  queueTomlPreviewChange(key) {
    this._tomlPreviewChangedKey = String(key || '');
  },

  _tomlPreviewOutputKey(key) {
    const sourceKey = String(key || '');
    if (String(this.form && this.form.model_train_type || '') === 'krea2-lora') return sourceKey;
    const argTarget = this._tomlPreviewArgTarget(sourceKey);
    if (argTarget) return argTarget.paramKey;
    if (sourceKey === 'network_args_custom' || sourceKey === 'enable_loraplus' || sourceKey === 'train_mlp' || sourceKey === 'train_adaln') return 'network_args';
    if (sourceKey === 'optimizer_args_custom') return 'optimizer_args';
    return sourceKey;
  },

  _tomlPreviewArgTarget(key) {
    if (String(this.form && this.form.model_train_type || '') === 'krea2-lora') return null;
    const field = this.findFieldDef(key);
    if (field?.networkArg) return {
      paramKey: 'network_args',
      argKey: field.networkArgByModule?.[this.form.network_module] || field.networkArg,
    };
    if (field?.schedulerArg) return { paramKey: 'lr_scheduler_args', argKey: field.schedulerArg };
    if (field?.argKey) return { paramKey: 'optimizer_args', argKey: field.argKey };
    return null;
  },

  _tomlParamValues(preview) {
    const values = new Map();
    if (!preview || typeof preview.querySelectorAll !== 'function') return values;
    preview.querySelectorAll('[data-param-key]').forEach(line => {
      values.set(String(line.dataset.paramKey || ''), String(line.textContent || ''));
    });
    return values;
  },

  _bindTomlPreviewInteraction(preview) {
    if (!preview || preview._tomlInteractionBound || typeof preview.addEventListener !== 'function') return;
    const noteUserScroll = () => {
      this._tomlPreviewUserScrollUntil = Date.now() + 1800;
      if (this._tomlPreviewScrollFrame !== null && typeof window.cancelAnimationFrame === 'function') {
        window.cancelAnimationFrame(this._tomlPreviewScrollFrame);
        this._tomlPreviewScrollFrame = null;
      }
    };
    preview.addEventListener('wheel', noteUserScroll, { passive: true });
    preview.addEventListener('touchstart', noteUserScroll, { passive: true });
    preview.addEventListener('pointerdown', noteUserScroll, { passive: true });
    preview.addEventListener('click', event => {
      const key = event.target.closest('button.toml-key')?.closest('[data-param-key]')?.dataset.paramKey;
      if (!key || window.getSelection()?.toString()) return;
      // 合并生成的参数列表定位到相应主控项，不打开配置弹窗。
      const targets = { network_args: 'network_module', optimizer_args: 'optimizer_type', lr_scheduler_args: 'lr_scheduler' };
      this.focusTrainingField(targets[key] || key, { highlight: false });
    });
    preview._tomlInteractionBound = true;
  },

  _tomlArgToken(line, argKey) {
    if (!line || !argKey || typeof line.querySelectorAll !== 'function') return null;
    const matches = Array.from(line.querySelectorAll('[data-toml-arg-key]'))
      .filter(item => String(item.dataset.tomlArgKey || '') === String(argKey));
    return matches.length > 0 ? matches[matches.length - 1] : null;
  },

  _flashTomlLine(line, argKey = '') {
    if (!line || typeof line.querySelector !== 'function') return;
    const content = argKey ? this._tomlArgToken(line, argKey) : line.querySelector('.toml-line-content');
    if (!content || !content.classList) return;
    content.classList.remove('toml-change-flash');
    void content.offsetWidth;
    content.classList.add('toml-change-flash');
  },

  _scrollTomlPreview(preview, targetTop, onComplete) {
    const maxTop = Math.max(0, preview.scrollHeight - preview.clientHeight);
    const destination = Math.min(maxTop, Math.max(0, targetTop));
    const start = Number(preview.scrollTop || 0);
    const distance = destination - start;
    const reduceMotion = window.matchMedia
      && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduceMotion || Math.abs(distance) < 2 || typeof window.requestAnimationFrame !== 'function') {
      preview.scrollTop = destination;
      onComplete();
      return;
    }

    if (this._tomlPreviewScrollFrame !== null && typeof window.cancelAnimationFrame === 'function') {
      window.cancelAnimationFrame(this._tomlPreviewScrollFrame);
    }
    const duration = Math.min(420, 260 + Math.abs(distance) * 0.08);
    let startedAt = null;
    const tick = timestamp => {
      if (startedAt === null) startedAt = timestamp;
      const progress = Math.min(1, (timestamp - startedAt) / duration);
      const eased = 1 - Math.pow(1 - progress, 4);
      preview.scrollTop = start + distance * eased;
      if (progress < 1) {
        this._tomlPreviewScrollFrame = window.requestAnimationFrame(tick);
        return;
      }
      this._tomlPreviewScrollFrame = null;
      preview.scrollTop = destination;
      onComplete();
    };
    this._tomlPreviewScrollFrame = window.requestAnimationFrame(tick);
  },

  _revealTomlPreviewChange(preview, paramKey, argKey = '') {
    if (!preview || !paramKey || typeof preview.querySelectorAll !== 'function') return;
    const line = Array.from(preview.querySelectorAll('[data-param-key]'))
      .find(item => String(item.dataset.paramKey || '') === String(paramKey));
    if (!line || typeof line.getBoundingClientRect !== 'function') return;
    const target = argKey ? this._tomlArgToken(line, argKey) : line;
    if (!target || typeof target.getBoundingClientRect !== 'function') return;
    const previewRect = preview.getBoundingClientRect();
    const lineRect = target.getBoundingClientRect();
    const inset = 8;
    const visible = lineRect.top >= previewRect.top + inset
      && lineRect.bottom <= previewRect.bottom - inset;
    const flash = () => this._flashTomlLine(line, argKey);
    if (visible || Date.now() < this._tomlPreviewUserScrollUntil) {
      flash();
      return;
    }
    const lineMiddle = lineRect.top - previewRect.top + preview.scrollTop + lineRect.height / 2;
    const targetTop = lineMiddle - preview.clientHeight * 0.42;
    this._scrollTomlPreview(preview, targetTop, flash);
  },

  _renderTomlPreview(lines, emptyMessage = '') {
    const html = lines.length === 0
      ? `<span class="toml-comment"># ${this.esc(emptyMessage || this.t('common.emptyParameterPreview'))}</span>`
      : this._highlightToml(lines, true);
    this.tomlHighlighted = html;

    const applyPreview = () => {
      this._tomlPreviewIdleHandle = null;
      const preview = document.getElementById('tomlPreview');
      if (!preview) return;
      this._bindTomlPreviewInteraction(preview);
      const previousValues = preview._tomlParamValues || this._tomlParamValues(preview);
      if (preview._tomlSourceHtml !== this.tomlHighlighted) {
        preview.innerHTML = this.tomlHighlighted;
        preview._tomlSourceHtml = this.tomlHighlighted;
      }
      const nextValues = this._tomlParamValues(preview);
      preview._tomlParamValues = nextValues;

      const changedSourceKey = this._tomlPreviewChangedKey;
      this._tomlPreviewChangedKey = '';
      if (changedSourceKey) {
        const preferredKey = this._tomlPreviewOutputKey(changedSourceKey);
        const argTarget = this._tomlPreviewArgTarget(changedSourceKey);
        const changedKeys = Array.from(nextValues.keys()).filter(key =>
          !previousValues.has(key) || previousValues.get(key) !== nextValues.get(key)
        );
        const targetKey = changedKeys.includes(preferredKey) ? preferredKey : changedKeys[0];
        const targetArgKey = targetKey === preferredKey && argTarget ? argTarget.argKey : '';
        if (targetKey) this._revealTomlPreviewChange(preview, targetKey, targetArgKey);
      }
    };

    // 预览不参与训练参数计算，优先让类型下拉关闭和新表单完成首帧。
    // 非浏览器环境（单元测试）保持同步，便于确定性验证。
    if (typeof window.requestIdleCallback !== 'function') {
      applyPreview();
      return;
    }
    if (this._tomlPreviewIdleHandle !== null) {
      window.cancelIdleCallback(this._tomlPreviewIdleHandle);
    }
    this._tomlPreviewIdleHandle = window.requestIdleCallback(applyPreview, { timeout: 250 });
  },

  _groupTomlSectionLines(sections, sectionLines) {
    const lines = [];
    sections.forEach(section => {
      const grouped = sectionLines[section.key] || [];
      if (grouped.length === 0) return;
      if (lines.length > 0) lines.push('');
      lines.push(`# --- ${section.key} ---`, ...grouped);
    });
    return lines;
  },

  parameterPreviewTitle() {
    const trainType = String(this.form && this.form.model_train_type || 'anima-lora');
    const titleKeys = {
      'sdxl-lora': ['common.sdxlParameterPreview', 'SDXL Parameter Preview'],
      'anima-lora': ['common.animaParameterPreview', 'Anima Parameter Preview'],
      'moss-image-lora': ['common.mossParameterPreview', 'MOSS-Image Parameter Preview'],
      'krea2-lora': ['common.krea2ParameterPreview', 'Krea 2 Parameter Preview'],
    };
    const [key, fallback] = titleKeys[trainType] || ['common.tomlPreview', 'Parameter Preview'];
    return this.t(key, fallback);
  },

  _updateKrea2Toml() {
    // This is a portable application config. The backend writes musubi's
    // separate train and dataset TOMLs when the run is launched.
    const quote = (value) => '"' + String(value ?? '')
      .replace(/\\/g, '\\\\')
      .replace(/"/g, '\\"')
      .replace(/\r\n|\r|\n/g, '\\n') + '"';
    const valueToToml = (value, field) => {
      if (typeof value === 'boolean') return value ? 'true' : 'false';
      if (typeof value === 'number' && Number.isFinite(value)) return String(value);
      const coerced = (field.valueType || field.type) === 'number' ? this._coerceNum(value) : value;
      if (typeof coerced === 'number' && Number.isFinite(coerced)) return String(coerced);
      return quote(value);
    };
    const sections = window.getVisibleSections('krea2-lora');
    const sectionLines = {};
    sections.forEach(section => { sectionLines[section.key] = []; });
    if (sectionLines.model) sectionLines.model.push('model_train_type = "krea2-lora"');

    sections.forEach(section => {
      (section.fields || []).forEach(field => {
        if (field.hidden || field.target === 'ui' || field.key === 'model_train_type' || !this._fieldShowIfMet(field)) return;
        const value = this.form[field.key];
        if ((value === '' && !field.keepEmpty) || value === null || value === undefined) return;
        sectionLines[section.key].push(`${field.key} = ${valueToToml(value, field)}`);
      });
    });

    const lines = this._groupTomlSectionLines(sections, sectionLines);
    this.tomlRaw = lines.join('\n');
    this._renderTomlPreview(lines);
  },

  // Debounced TOML update (for x-effect binding, avoids per-keystroke recalc)
  updateTomlDebounced() {
    clearTimeout(this._tomlDebounceTimer);
    this._tomlDebounceTimer = setTimeout(() => this.updateToml(), 250);
  },

  _collectTrainingPayload() {
    this._enforceCheckpointingUiConstraints?.();
    this._enforceMossTextEncoderFreeze();
    const profile = this.form.model_train_type || 'anima-lora';
    const payload = { model_train_type: profile };
    window.getVisibleSections(profile).forEach(section => {
      (section.fields || []).forEach(field => {
        if ((profile === 'krea2-lora' && field.hidden) || !this._fieldShowIfMet(field)) return;
        const value = this.form[field.key];
        if ((value === '' && !field.keepEmpty) || value === null || value === undefined) return;
        // MOSS needs the explicit off state at the adaptation boundary to remove
        // both advanced aliases; only the generated trainer TOML omits it.
        if (field.omitDefault && field.key !== 'train_text_embedder'
          && String(value) === String(field.default)) return;
        payload[field.key] = value;
        if (field.toggleKey) payload[field.toggleKey] = !!this.form[field.toggleKey];
      });
    });
    if (this.form.gpu_ids !== undefined && this.form.gpu_ids !== null) payload.gpu_ids = this.form.gpu_ids;
    return payload;
  },

  _collectTrainingFormSnapshot() {
    return JSON.parse(JSON.stringify(this.form));
  },

  // Helper: check if a field's showIf condition is met
  _fieldShowIfMet(f) {
    const sf = f.showIf;
    if (sf) {
      if (Array.isArray(sf)) {
        // Multi-condition AND: all conditions must match
        return sf.every(c => this._evalShowIfCond(c));
      }
      // Single condition
      return this._evalShowIfCond(sf);
    }
    if (f.showIfAny) {
      // OR-of-ANDs: 任一内层 AND 组全成立
      return f.showIfAny.some(group => group.every(c => this._evalShowIfCond(c)));
    }
    return true;
  },

  copyToml() {
    return this.copyWithToast(this.tomlRaw);
  },

  // Guided fields become native scheduler args in the portable preview.
  _buildSchedulerArgs(form) {
    const fields = this._allSections().flatMap(section => section.fields || []);
    return fields.filter(field => field.schedulerArg && this._fieldShowIfMet(field)).map(field => {
      let value = form[field.key] ?? field.default;
      if (field.key === 'step_rules') {
        if (!String(value || '').trim()) return null;
        value = String(value).split(',').map(part => part.split(':').map(token => token.trim()).join(':')).join(',');
      }
      return `${field.schedulerArg}=${JSON.stringify(value)}`;
    }).filter(Boolean);
  },

  /**
   * Portable preview only. Submission keeps form fields; the backend owns merging.
   * Emit explicit values, including defaults, so library defaults cannot change them.
   */
  _buildOptimizerArgs(form) {
    const args = new Map();
    for (const line of (form.optimizer_args_custom || '').split('\n')) {
      const separator = line.indexOf('=');
      if (separator > 0) args.set(line.slice(0, separator).trim(), line.slice(separator + 1).trim());
    }
    for (const section of window.getVisibleSections(form.model_train_type || 'anima-lora')) {
      for (const field of section.fields) {
        if (!field.argKey || !this._fieldShowIfMet(field)) continue;
        const rawValue = form[field.key];
        if (rawValue === undefined || rawValue === null || rawValue === '') continue;
        if (field.key === 'foreach' && rawValue === 'auto'
            && ['AdamWScheduleFree', 'schedulefree.AdamWScheduleFree',
                'RAdamScheduleFree', 'schedulefree.RAdamScheduleFree'].includes(form.optimizer_type)) continue;
        if (field.key === 'adamw_fused' && rawValue === 'auto') continue;
        const val = field.optimizerArgValues && Object.hasOwn(field.optimizerArgValues, rawValue)
          ? field.optimizerArgValues[rawValue] : rawValue;
        const defaultValue = field.optimizerDefaults?.[form.optimizer_type];
        const comparable = Array.isArray(defaultValue)
          ? String(val).replace(/[\[\]()]/g, '').split(',').filter(item => item.trim()).map(Number)
          : typeof defaultValue === 'number' ? Number(val) : val;
        const matchesDefault = Array.isArray(defaultValue)
          ? comparable.length === defaultValue.length && comparable.every((item, i) => item === defaultValue[i])
          : comparable === defaultValue;
        if (args.has(field.argKey) && matchesDefault) continue;
        const formatted = val === null ? 'None' : typeof val === 'boolean' ? (val ? 'True' : 'False')
          : field.type === 'select' ? JSON.stringify(val) : String(val);
        args.set(field.argKey, formatted);
      }
    }
    return Array.from(args, ([key, value]) => key + '=' + value);
  },

  // ── Krea 2 cache pipeline ──────────────────────────────
  _trainingErrorText(result, fallbackKey = 'common.failed') {
    const data = result?.data || {};
    const key = data.errorCode ? `training.errors.${data.errorCode}` : '';
    let text = key ? this.t(key, '') : '';
    if (!text || text === key) return result?.message || this.t(fallbackKey);
    Object.entries(data.errorParams || {}).forEach(([name, value]) => {
      text = text.replaceAll(`{${name}}`, () => String(value));
    });
    if (data.errorCode === 'stepCalculationFailed' && data.errorParams?.estimateCode) {
      const estimateKey = `stepEstimate.errors.${data.errorParams.estimateCode}`;
      const estimateText = this._stepEstimateText(estimateKey, '', data.errorParams.estimateParams);
      if (estimateText && estimateText !== estimateKey) return `${text}\n${estimateText}`;
    }
    return text;
  },

  _showTrainingError(result, fallbackKey = 'common.failed') {
    this.toast(this._trainingErrorText(result, fallbackKey), 'error', {
      key: 'training-start-error',
      details: this.apiErrorDetails(result),
    });
  },

  async prepareKrea2Cache(confirmedPayload = null) {
    if (this.isTraining || this.trainingStarting || this.showConfirmModal || this.regularizationActive) return;
    if (!confirmedPayload && this.form.model_train_type !== 'krea2-lora') return;
    this.trainingStarting = true;
    try {
      if (!confirmedPayload) {
        if (!await this.ensureKreaDitFormat()) return;
        if (!this.validateForm()) {
          this.toast(this.t('common.formErrors'), 'error');
          return;
        }
      }
      const payload = confirmedPayload ?? this._collectTrainingPayload();
      const response = await fetch(window.animaUrl('/api/training/krea2/cache'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok || data.status !== 'success') {
        if (data.data?.errorCode === 'trainingCacheFound') {
          this._showCacheRebuildDialog(data.data, payload, next => this.prepareKrea2Cache(next), true);
        } else {
          this._showTrainingError(data, 'krea2.cachePrepareFailed');
        }
        return;
      }
      // 缓存任务也是托管任务：走同一条启动边界（清残留 + 订阅 + 轮询接管状态）。
      this._acceptTrainingStart(data.data, 'RUNNING');
      this.toast(this.t('krea2.cacheStarted'));
    } catch (error) {
      this.toast(this.t('common.requestFailed') + ': ' + error.message, 'error');
    } finally {
      this.trainingStarting = false;
      this.scheduleStepEstimate();
    }
  },

  // ── Training ───────────────────────────────────────────
  _previewPositivePrompts(payload) {
    const prompts = String(payload[payload.model_train_type === 'krea2-lora' ? 'krea_sample_prompts' : 'positive_prompts'] ?? '');
    if (!payload.enable_quality_prompts) return prompts;
    const quality = String(payload.quality_prompts ?? '').replace(/[\r\n]+/g, ', ').replace(/^[\s,，]+|[\s,，]+$/g, '');
    if (!quality || !prompts.trim()) return prompts;
    const prepend = prompt => {
      const body = prompt.replace(/^[\s,，]+/, '');
      return body.trim() ? quality + ', ' + body : prompt;
    };
    if (payload.model_train_type === 'moss-image-lora') return prepend(prompts);
    return prompts.split(/\r\n|\r|\n/).map(line => line.trim() && !line.trimStart().startsWith('#') ? prepend(line) : line).join('\n');
  },

  _previewPositivePromptItems(payload) {
    const prompts = this._previewPositivePrompts(payload).trim();
    // MOSS uses the whole multiline text as one prompt; other profiles use one per line.
    if (payload.model_train_type === 'moss-image-lora') return prompts ? [prompts] : [];
    return prompts.split(/\r\n|\r|\n/).map(line => line.trim()).filter(line => line && !line.startsWith('#'));
  },

  async startTraining(confirmedPayload = null) {
    if (this.isTraining || this.trainingStarting || this.showConfirmModal || this.regularizationActive || this.datasetRepeatApplying) return;

    const route = this.currentRoute, routeSeq = this._routeTransitionSeq;
    const onStartPage = () => this.currentRoute === route && this._routeTransitionSeq === routeSeq;
    this.trainingStarting = true;
    try {
      if (confirmedPayload) {
        await this._submitTraining(confirmedPayload);
        return;
      }
      if (this.form.model_train_type === 'krea2-lora' && !await this.ensureKreaDitFormat()) return;
      if (!onStartPage()) return;
      this._enforceCheckpointingUiConstraints();
      this._enforceMossTextEncoderFreeze();
      if (!this.validateForm()) {
        this.toast(this.t('common.formErrors'), 'error');
        return;
      }
      if (typeof this.confirmPendingDatasetRepeatBeforeStart === 'function'
          && !await this.confirmPendingDatasetRepeatBeforeStart()) return;
      if (!onStartPage()) return;
      this._cancelTrainingPreflight(true);
      let signature = JSON.stringify(this.form);
      const form = JSON.parse(signature);
      const unchanged = () => {
        if (!onStartPage()) return false;
        if (JSON.stringify(this.form) === signature) return true;
        this.toast(this.t('training.preflightChanged'), 'warning');
        return false;
      };
      const outputPathInfo = await this.refreshOutputPathInfo(form);
      if (!unchanged()) return;
      if (!outputPathInfo || !outputPathInfo.available || !outputPathInfo.writable || outputPathInfo.path_is_directory === false) {
        this.toast(this.outputPathBlockingText(), 'error');
        return;
      }

      const estimate = await this.refreshStepEstimate(form, false);
      if (!unchanged()) return;
      if (!estimate) {
        this.toast(this.stepEstimateErrorText() || this.t('stepEstimate.failed'), 'error');
        return;
      }

      this.stepEstimate = estimate;
      this._reconcileSubsetTimestepOffsets(estimate);
      this._refreshSubsetTimestepEditor();
      const payload = JSON.parse(JSON.stringify(this._collectTrainingPayload()));
      signature = JSON.stringify(this.form);
      payload._form_state = JSON.parse(signature);

      const krea = payload.model_train_type === 'krea2-lora';
      const promptFile = !krea && payload.sample_prompts;
      const promptKey = promptFile ? 'sample_prompts' : krea ? 'krea_sample_prompts' : 'positive_prompts';
      if (this.confirmPreviewBeforeTraining && payload[krea ? 'enable_krea_samples' : 'enable_preview']) {
        await this.openConfirm({
          title: this.t('trainingPreview.title'),
          message: this.t('trainingPreview.message'),
          size: 'wide',
          fields: [
            { label: this.t('field.train_data_dir'), value: payload.train_data_dir },
            { label: this.t('field.output_name'), value: payload.output_name },
            promptFile ? { label: this.t('field.previewPromptFile'), value: promptFile }
              : { label: this.t('trainingPreview.positivePrompts'), items: this._previewPositivePromptItems(payload) },
          ],
          secondaryLabel: this.t('trainingPreview.editPrompts'),
          next: choice => choice === 'confirm' && unchanged() ? this._submitTraining(payload, true) : null,
          onAfterClose: choice => {
            if (choice === 'secondary') this.focusTrainingField(promptKey);
          },
        });
      } else {
        await this._submitTraining(payload);
      }
    } catch(e) {
      this.toast(this.t('common.requestFailed')+': '+e.message, 'error', { key: 'training-start-error' });
      this._applyTaskView('IDLE');
    } finally {
      this.trainingStarting = false;
      this.scheduleStepEstimate();
    }
  },

  async _submitTraining(payload, confirmInPlace = false) {
    this.isTraining = true; this.isIdle = false;
    this.statusText = this.t('common.training') + '...';
    const resp = await fetch(window.animaUrl('/api/run'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok || data.status !== 'success') {
      if (data.data?.errorCode === 'trainingCacheFound') {
        if (confirmInPlace) {
          return {
            ...this._cacheRebuildDialog(data.data),
            next: choice => this._submitTraining({
              ...payload, _cache_action: choice === 'confirm' ? data.data.scope : 'keep',
            }, true),
          };
        }
        this._showCacheRebuildDialog(data.data, payload, next => this.startTraining(next));
      } else {
        this._applyTaskView('IDLE');
        this._showTrainingError(data);
      }
      return;
    }
    this._acceptTrainingStart(data.data);
    this.toast(this.t('common.trainingStarted'));
    const warnings = data.data?.warnings;
    if (warnings?.length) {
      setTimeout(() => {
        const msg = warnings.join('\n');
        this.openNotice({ title: this.t('common.adapterWarnings'), message: msg });
      }, 500);
    }
  },

  _showCacheRebuildDialog(cache, payload, submit, preparingCache = false) {
    this.openConfirm({
      ...this._cacheRebuildDialog(cache, preparingCache),
      onConfirm: () => submit({ ...payload, _cache_action: cache.scope }),
      onSecondary: () => submit({ ...payload, _cache_action: 'keep' }),
    });
  },

  _cacheRebuildDialog(cache, preparingCache = false) {
    // A pending poll may still contain the preparation task that the server just released.
    this._statePollDiscard = true;
    this._applyTaskView('IDLE');
    const scope = this.t('trainingCache.scope')
      .replace('{latents}', String(cache.latents))
      .replace('{text}', String(cache.text))
      .replace('{directories}', () => cache.directories.join('\n'));
    const message = preparingCache ? scope : scope + '\n\n' + this.t('trainingCache.trainingNote');
    return {
      title: this.t('trainingCache.title'),
      message,
      tone: 'danger',
      actionLabel: this.t(preparingCache ? 'trainingCache.rebuild' : 'trainingCache.rebuildStart'),
      secondaryLabel: this.t(preparingCache ? 'trainingCache.continue' : 'trainingCache.keepStart'),
    };
  },

  _acceptTrainingStart(data, status) {
    const taskId = data && data.task_id || null;
    if (!taskId) {
      this._applyTaskView('IDLE');
      return false;
    }
    // 启动边界：清上一轮残留、认领任务并切换订阅；后续状态由轮询对账。
    this.beginLiveMonitorTask(taskId, status || 'CREATED');
    this.realtimeTaskStateUnknown = false;
    return true;
  },

  resetRealtimeTrainingState() {
    const wasRunning = !!(this.isTraining || this.taskId || this.activeTaskId || this.trainingBlocked);
    this._applyTaskView(wasRunning ? 'UNKNOWN' : 'IDLE');
    return wasRunning;
  }
};
