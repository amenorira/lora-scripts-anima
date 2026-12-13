/* Field rendering, picker adapters and form events. */
(function () {
  window.loraResizeFormMixin = {
    loraResizeRankTitle() {
      return this.loraResizeT(this.loraResizeSettings.dynamic_method === 'fixed' ? 'field_new_rank' : 'field_max_rank');
    },

    loraResizeRankHelp() {
      return this.loraResizeT(this.loraResizeSettings.dynamic_method === 'fixed' ? 'help_new_rank' : 'help_max_rank');
    },

    loraResizeParamHelp() {
      const m = this.loraResizeSettings.dynamic_method || 'sv_fro';
      return this.loraResizeT(m === 'fixed' ? 'help_param_fixed' : 'help_param_' + m);
    },

    loraResizePickerTarget(key, label) {
      const root = this;
      const version = this._loraResizeBuildVersion;
      return {
        label,
        isCurrent: () => root.currentRoute === 'lora-resize' && root._loraResizeBuildVersion === version && !root.loraResizeRunning,
        getValue: () => root.loraResizeSettings[key] || '',
        setValue: path => {
          const cleaned = root.loraResizeStripQuotes(path);
          if (key === 'model' && cleaned === root.loraResizeSettings.model) {
            // Re-selecting the same path refreshes inspection/analysis if file changed on disk.
            root._loraResizeResetModelState();
            void root.loraResizeInspectModel();
            return;
          }
          root.loraResizeSetField(key, cleaned);
          if (key === 'model') void root.loraResizeInspectModel();
        },
      };
    },

    loraResizeFormControls() {
      const root = this;
      return {
        form: root.loraResizeSettings,
        formDefaults: root.loraResizeSettingsDefaults,
        formErrors: {},
        setField(key, value) { root.loraResizeSetField(key, value); },
        findFieldDef(key) {
          if (key === 'dynamic_param') return { ...root._loraResizeFields.dynamic_param, ...root.loraResizeParamConstraints() };
          return root._loraResizeFields[key];
        },
        _numberConstraints(field) { return field || {}; },
        stepField(key, delta) {
          if (key === 'dynamic_param') {
            root.loraResizeStepDynamicParam(delta > 0 ? 1 : -1);
            return;
          }
          const lim = root._loraResizeNumericLimits(key);
          const cur = Number(root.loraResizeSettings[key]);
          const base = Number.isFinite(cur) ? cur : (root.loraResizeSettingsDefaults[key] ?? 0);
          const next = Math.max(lim?.min ?? -Infinity, Math.min(lim?.max ?? Infinity, Math.round(base + delta)));
          root.loraResizeSetField(key, next, { commit: true });
        },
        resetField(key) {
          if (key === 'dynamic_param') {
            root.loraResizeSetField(key, root.loraResizeParamConstraints().defaultVal, { commit: true });
            return;
          }
          root.loraResizeSetField(key, root.loraResizeSettingsDefaults[key], { commit: true });
        },
        undoField(key) { if (key in root._loraResizeUndo) root.loraResizeSetField(key, root._loraResizeUndo[key], { commit: true }); },
        localFilePicker(key, role) {
          return root.localFilePicker(key, role, root.loraResizePickerTarget(key, root.loraResizeT('field_' + key)));
        },
        builtinFilePicker(key, role) {
          return root.builtinFilePicker(key, role, root.loraResizePickerTarget(key, root.loraResizeT('field_' + key)));
        },
      };
    },

    loraResizeRenderControls(force = false) {
      const host = document.getElementById('loraResizeControls');
      const localeRevision = String(this.localeRevision || 0);
      if (!host || (!force && host.dataset.locale === this.locale && host.dataset.localeRevision === localeRevision)) return;
      const formCol = host.closest('.tool-form-column');
      const prevScrollTop = formCol ? formCol.scrollTop : 0;
      if (host.dataset.locale) Alpine.destroyTree(host);

      const scope = Object.create(this);
      Object.defineProperties(scope, {
        form: { value: { ...this.loraResizeSettings, model_train_type: 'anima-lora' } },
        formDefaults: { value: this.loraResizeSettingsDefaults },
        _getEnvHint: { value: () => '' },
        _getOutputPathHint: { value: () => '' },
      });

      const paramConstraints = this.loraResizeParamConstraints();
      const devices = this.loraResizeDefaults?.devices?.length
        ? this.loraResizeDefaults.devices
        : [{ id: 'cuda', label: '' }, { id: 'cpu', label: '' }];

      const field = (key, type = 'text', extra = {}) => ({
        key,
        type,
        descKey: 'loraResize.field_' + key,
        helpKey: extra.noHelp ? undefined : ('loraResize.help_' + key),
        default: this.loraResizeSettingsDefaults[key],
        nested: false,
        labelOnly: true,
        layout: type === 'toggle' ? undefined : 'stacked',
        ...(this._loraResizeNumericLimits(key) || {}),
        ...extra,
      });

      const gpuDevices = devices.filter(d => String(d.id || '').startsWith('cuda'));
      const defaultBackend = String(this.loraResizeDefaults?.backend || '').trim().toLowerCase();
      const deviceOptions = devices.map(d => {
        const id = String(d.id || '');
        if (id.startsWith('cuda')) {
          const match = String(d.label || '').match(/\((.+)\)/);
          const rawMatch = match ? match[1].trim() : '';
          const gpuName = d.name || (rawMatch && !['GPU', 'CUDA', 'ROCM'].includes(rawMatch.toUpperCase()) ? rawMatch : '');
          const idxSuffix = gpuDevices.length > 1 && id.includes(':') ? ' #' + id.split(':')[1] : '';
          const rawBackend = String(d.backend || defaultBackend || '').trim().toLowerCase();
          const backendName = rawBackend === 'rocm' ? 'ROCm' : rawBackend === 'cuda' ? 'CUDA' : '';
          const baseLabel = backendName
            ? this.loraResizeT('deviceGpuBackend').replace('{backend}', backendName)
            : this.loraResizeT('deviceCuda');
          return {
            v: id,
            l: baseLabel + idxSuffix,
            ...(gpuName && gpuName.toUpperCase() !== 'GPU' ? { d: gpuName } : {}),
          };
        }
        return { v: id, l: id === 'cpu' ? this.loraResizeT('deviceCpu') : (d.label || id) };
      });

      const ioFields = [
        field('model', 'text', { role: 'file-lora', required: true, placeholder: './output/example.safetensors' }),
        field('output_dir', 'text', { role: 'file-output-dir', placeholder: this.loraResizeT('placeholder_output_dir') }),
        field('output_filename', 'text', { placeholder: 'example_fro0p98_max32.safetensors' }),
      ];
      const compressionFields = [
        field('dynamic_method', 'select', { options: this.loraResizeMethodSelectConfig().options }),
        field('new_rank', 'number', { descKey: 'loraResize.field_max_rank', helpKey: 'loraResize.help_max_rank' }),
        field('dynamic_param', 'number', {
          descKey: 'loraResize.field_dynamic_param',
          helpKey: 'loraResize.help_param_sv_fro',
          ...paramConstraints,
        }),
        field('new_conv_rank', 'number'),
        field('save_precision', 'select', { options: this.loraResizePrecisionSelectConfig().options }),
      ];
      const advancedFields = [
        field('svd_method', 'select', {
          options: [
            { v: 'qr', l: this.loraResizeT('svdQr'), d: this.loraResizeT('svdQrDesc'), badges: [window.selectBadge('lowMemFast', 'ok')] },
            { v: 'merged', l: this.loraResizeT('svdMerged'), d: this.loraResizeT('svdMergedDesc') },
          ],
        }),
        field('device', 'select', { options: deviceOptions }),
        field('svd_lowrank_niter', 'number'),
        field('verbose', 'toggle'),
      ];

      this._loraResizeFields = Object.fromEntries(
        [...ioFields, ...compressionFields, ...advancedFields].map(f => [f.key, f]),
      );

      const renderCell = (def, showExpr = '') => {
        const tmp = document.createElement('div');
        tmp.innerHTML = this.renderField.call(scope, def);
        const fieldEl = tmp.firstElementChild;
        if (fieldEl) {
          if (showExpr) {
            fieldEl.setAttribute('x-show', showExpr);
            fieldEl.setAttribute('x-cloak', '');
          }
          const selectEl = fieldEl.querySelector('.anima-select');
          if (selectEl) selectEl.setAttribute('x-effect', `value = form.${def.key}`);
          if (def.key === 'output_filename') {
            const input = fieldEl.querySelector('input[type="text"]');
            if (input) {
              input.removeAttribute('placeholder');
              input.setAttribute(':placeholder', "loraResizeSuggestedFilename() || 'example_fro0p98_max32.safetensors'");
            }
          } else if (def.key === 'new_rank') {
            fieldEl.querySelector('.field-key span[data-training-i18n]')?.setAttribute('x-text', 'loraResizeRankTitle()');
            fieldEl.querySelector('.field-desc span[data-training-i18n]')?.setAttribute('x-text', 'loraResizeRankHelp()');
          } else if (def.key === 'dynamic_param') {
            fieldEl.querySelector('.field-desc span[data-training-i18n]')?.setAttribute('x-text', 'loraResizeParamHelp()');
            const input = fieldEl.querySelector('input[type="number"]');
            if (input) {
              input.setAttribute(':min', 'loraResizeParamConstraints().min');
              input.setAttribute(':max', 'loraResizeParamConstraints().max');
              input.setAttribute(':step', 'loraResizeParamConstraints().step');
            }
          }
        }
        return tmp.innerHTML;
      };

      const sourceMetaHtml = document.getElementById('lrzSourceMetaTpl')?.innerHTML || '';
      const presetsBarHtml = '<div class="lrz-presets-bar"><div class="lrz-presets-row" role="group" :aria-label="loraResizeT(\'presetsLabel\')" x-workspace-part="lrz-presets-row"></div></div>';

      host.innerHTML = `<div x-data="loraResizeFormControls()">
        <section class="tool-form-section">
          <header class="tool-section-title"><h2>${this.esc(this.loraResizeT('section_io'))}</h2></header>
          <div class="tool-section-body">
            ${renderCell(ioFields[0])}
            ${sourceMetaHtml}
            <div class="tool-field-grid">${renderCell(ioFields[1])}${renderCell(ioFields[2])}</div>
          </div>
        </section>
        <section class="tool-form-section">
          <header class="tool-section-title"><h2>${this.esc(this.loraResizeT('section_compression'))}</h2></header>
          <div class="tool-section-body">
            ${presetsBarHtml}
            <div class="tool-field-grid">${renderCell(compressionFields[0])}${renderCell(compressionFields[4])}</div>
            <div class="tool-field-grid">${renderCell(compressionFields[1])}${renderCell(compressionFields[2], "form.dynamic_method !== 'fixed'")}</div>
            <div class="tool-field-grid" x-show="loraResizeInspect && loraResizeInspect.conv2d_layers > 0" x-cloak>${renderCell(compressionFields[3])}</div>
          </div>
        </section>
        <section class="tool-form-section">
          <header class="tool-section-title"><h2>${this.esc(this.loraResizeT('section_advanced'))}</h2></header>
          <div class="tool-section-body">
            <div class="tool-field-grid">${renderCell(advancedFields[0])}${renderCell(advancedFields[1])}${renderCell(advancedFields[2], "form.svd_method === 'merged'")}</div>
            <div class="tool-field-grid">${renderCell(advancedFields[3])}</div>
          </div>
        </section>
      </div>`;
      host.dataset.locale = this.locale;
      host.dataset.localeRevision = localeRevision;
      Alpine.initTree(host);
      if (formCol) {
        formCol.scrollTop = prevScrollTop;
        requestAnimationFrame(() => { formCol.scrollTop = prevScrollTop; });
      }
    },

    loraResizeMethodSelectConfig() {
      return {
        options: ['fixed', 'sv_fro', 'sv_cumulative', 'sv_ratio'].map(v => ({
          v,
          l: this.loraResizeT('method_' + v),
          d: this.loraResizeT('methodDesc_' + v),
          badges: v === 'sv_fro' ? [window.selectBadge('recommended', 'ok')] : [],
        })),
      };
    },

    loraResizePrecisionSelectConfig() {
      return {
        options: [
          { v: '', l: this.loraResizeT('precisionKeep'), d: this.loraResizeT('precisionKeepDesc') },
          { v: 'fp16', l: 'FP16', d: this.loraResizeT('precisionFp16Desc') },
          { v: 'bf16', l: 'BF16', d: this.loraResizeT('precisionBf16Desc') },
          { v: 'float', l: 'FP32', d: this.loraResizeT('precisionFp32Desc'), badges: [window.selectBadge('doubleSize', 'warn')] },
        ],
      };
    },

    // ── Form Events ─────────────────────────────────────────────
    loraResizeHandleFormKeydown(event) {
      if (event.key !== 'Enter') return;
      if (!event.target?.closest?.('[data-field-row="model"]')) return;
      event.preventDefault();
      void this.loraResizeInspectModel();
    },

    loraResizeHandleFormFocusout(event) {
      const target = event.target;
      if (!target || target.tagName !== 'INPUT') return;
      const key = target.closest?.('[data-field-row]')?.dataset?.fieldRow;
      if (!key) return;
      if (key === 'model') {
        const modelPath = this.loraResizeStripQuotes(this.loraResizeSettings.model);
        if (modelPath && this.loraResizeInspect?.model_path !== modelPath && !this.loraResizeInspecting) {
          void this.loraResizeInspectModel({ quiet: true });
        }
      } else {
        this.loraResizeCommitField(key);
      }
    },
  };
})();
