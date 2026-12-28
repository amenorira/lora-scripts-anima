/* 输出产物列表与徽标渲染；由 monitor/artifacts/render.js 装配。 */
window.monitorOutputsRenderMixin = {
  // ═══════════════════════════════════════════════════════════
  //  输出标签
  // ═══════════════════════════════════════════════════════════
  _renderOutputSectionHtml(t, { title, count, tableClass, headHtml, items, renderRow, emptyText }) {
    let html = '<div class="m-ckpt-section"><div class="m-section-title"><span>'
      + this.esc(title) + ' <span class="m-logs-count">' + count + '</span></span></div>';
    if (!items.length) {
      return html + '<div class="dashboard-empty" style="padding:24px"><p>' + this.esc(emptyText) + '</p></div></div>';
    }
    html += '<div class="output-list output-table' + (tableClass ? ' ' + tableClass : '') + '"><div class="output-table-head">' + headHtml + '</div>';
    items.forEach(f => {
      const isSelected = !!this.outputFilesSelected[f.path];
      html += renderRow(f, isSelected);
    });
    return html + '</div></div>';
  },

  _outputRowHtml(f, isSelected, t, middleHtml, { extraClass = '', nameExtra = '' } = {}) {
    return '<div class="output-item loop-marquee-host' + (isSelected ? ' selected' : '') + extraClass + '" data-path="' + this.esc(f.path) + '" @click="toggleOutputFile($el.dataset.path)">'
      + '<input type="checkbox" id="outputSelect-' + this.esc(encodeURIComponent(f.path)) + '" aria-label="' + this.esc(t('selectOutputFile').replace('{name}', f.name)) + '" ' + (isSelected ? 'checked' : '') + ' @click.stop="toggleOutputFile($el.closest(\'.output-item\').dataset.path)">'
      + this._fileIconSvg(f)
      + '<span class="output-name" title="' + this.esc(f.name) + '"><span class="output-name-text"><span>' + this.esc(f.name) + '</span></span>' + nameExtra + '</span>'
      + middleHtml
      + '<span class="output-size">' + this._formatFileSize(f.size) + '</span>'
      + '<span class="output-time">' + this._formatFileTime(f.mtime) + '</span>'
      + this._outputRowActionsHtml(f, t)
      + '</div>';
  },

  _renderOutputsTab(t) {
    const isHistory = !!this.selectedRunDir;
    const d = this.currentArtifactData();
    const runDir = this.currentOutputRunDir;
    const artifactUnavailable = !!runDir && (d.artifact_available === false || this.outputFilesError === 'artifactUnavailable');
    const canUseFiles = !!runDir && !artifactUnavailable && this.outputFiles.length > 0;
    const hasStates = this._hasOutputStates();
    const activeFilter = (this.outputFilter === 'states' && !hasStates) ? 'all' : (this.outputFilter || 'all');
    const visibleFiles = this._visibleOutputFiles();
    const visibleCount = visibleFiles.length;
    const selectedCount = this.selectedOutputFiles.length;
    const selectedBytes = selectedCount > 0 ? this.selectedOutputBytes : 0;
    const deletableSelectedCount = (this.deletableSelectedOutputFiles ?? this.selectedOutputFiles).length;
    const runActive = this._isOutputRunActive();
    const hiddenSelected = selectedCount - visibleFiles.filter(f => this.outputFilesSelected[f.path]).length;
    let html = '<div class="m-section m-outputs-section">';
    if (this.outputFilesLoading && !this.outputFiles.length && !this._outputFilesLoaded) {
      return html + '<div class="dashboard-empty m-output-loading" role="status" style="padding:48px"><p>' + this.esc(t('loading')) + '</p></div></div>';
    }
    html += '<div class="m-view-header"><div class="m-output-toolbar-top"><div class="m-view-heading"><span class="m-view-title">' + this.esc(t('outputs')) + '</span>' + (this.outputFiles.length ? '<span class="m-logs-count">' + this.outputFiles.length + '</span>' : '') + '</div>';
    html += this._monitorRefreshButtonHtml(t, 'output');
    html += '<div class="m-output-selection-tools">';
    html += this._renderOutputSelectionToolsHtml(t, {
      selectedCount,
      totalCount: this.outputFiles.length,
      selectedBytes,
      hiddenSelected,
      runActive,
      deletableSelectedCount,
      canUseFiles,
    });
    html += '</div></div>';
    html += '<div class="m-view-actions m-output-toolbar-filters">';
    html += this._monitorSearchHtml(t('searchOutputs'), this.outputSearch, 'setOutputSearch($event.target.value)');
    html += '<div class="m-segmented" role="group" aria-label="' + this.esc(t('outputFilter')) + '">';
    const filterItems = [['all', t('filterAll')], ['models', t('filterModels')]];
    if (hasStates) filterItems.push(['states', t('filterStates')]);
    filterItems.push(['others', t('filterOthers')]);
    filterItems.forEach(item => {
      html += '<button type="button" id="outputFilter-' + item[0] + '" aria-pressed="' + (activeFilter === item[0]) + '" class="m-segmented-btn' + (activeFilter === item[0] ? ' active' : '') + '" @click="setOutputFilter(\'' + item[0] + '\')">' + this.esc(item[1]) + '</button>';
    });
    html += '</div>';
    html += '<button type="button" id="outputSelectVisible" class="btn btn-sm btn-secondary"' + (this.outputFilesLoading || !canUseFiles || !visibleCount ? ' disabled' : '') + ' @click="selectAllOutputFiles()" :disabled="outputFilesLoading || ' + (!canUseFiles || !visibleCount) + '">' + this.esc(t('selectVisible')) + '</button>';
    if (d.artifact_dir) html += '<button type="button" class="btn btn-sm btn-secondary" @click="copyWithToast(currentArtifactData().artifact_dir)">' + this.esc(t('copyOutputPath')) + '</button>';
    html += '</div></div>';
    html += this._artifactLocationHtml(t, d);

    if (!this.outputFiles.length) {
      let emptyKey = 'noOutputsHint';
      let emptyFallback = 'Training outputs will appear here after saving';
      if (!runDir) {
        emptyKey = 'noOutputsNoRunHint';
        emptyFallback = 'Start or select a training run to view its output files.';
      } else if (artifactUnavailable) {
        const hasLocationNotice = d.artifact_available === false && !!d.artifact_dir;
        emptyKey = hasLocationNotice ? 'noOutputsArtifactUnavailableHint' : 'artifactUnavailableStandalone';
        emptyFallback = hasLocationNotice ? 'Output files are unavailable.' : 'The output folder is unavailable. Check the path and refresh.';
      } else if (this.outputFilesError === 'loadFailed') {
        emptyKey = 'outputFilesLoadFailed';
        emptyFallback = 'Unable to load output files. Check the folder and try Refresh.';
      }
      html += '<div class="dashboard-empty' + (artifactUnavailable ? ' dashboard-empty-danger' : '') + '" style="padding:48px"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg><p>' + this.esc(t(emptyKey, emptyFallback)) + '</p></div>';
      html += '</div>';
      return html;
    }

    // Scrollable content
    html += '<div class="m-outputs-scroll' + (this.outputCanReveal ? ' can-reveal' : '') + '">';

    const { models, states, others } = this._sortedOutputs();

    if (!models.length && !states.length && !others.length) {
      html += '<div class="dashboard-empty dashboard-empty-compact"><p>' + this.esc(t('noMatchingOutputs')) + '</p><button class="btn btn-sm btn-secondary" @click="clearOutputFilters()">' + this.esc(t('clearHistoryFilters')) + '</button></div>';
      return html + '</div></div>';
    }

    // ── 模型存档区（带 loss + 排序）──
    if (activeFilter === 'all' || activeFilter === 'models') {
      const bestPath = models.length ? this._bestCheckpointPath(this.outputFiles.filter(file => file.category === 'model')) : null;
      html += this._renderOutputSectionHtml(t, {
        title: t('modelCheckpoints'), count: models.length, tableClass: '', emptyText: t('noModelFiles'),
        headHtml: '<span></span><span></span>' + this._outputSortHeadHtml('models', 'name', t('fileName')) + '<span>' + this.esc(t('checkpoint')) + '</span>' + this._outputSortHeadHtml('models', 'loss', t('loss')) + this._outputSortHeadHtml('models', 'size', t('sortSize')) + this._outputSortHeadHtml('models', 'time', t('modifiedTime')) + '<span>' + this.esc(t('actions')) + '</span>',
        items: models,
        renderRow: (f, isSelected) => {
          const isBest = f.path === bestPath;
          const badge = this._ckptBadgeHtml(f, t) || (f.is_lora ? '<span class="badge output-lora-badge">LoRA</span>' : '<span class="m-ckpt-badge m-muted">—</span>');
          const numericLoss = Number(f.ckpt_loss);
          const hasLoss = f.ckpt_loss != null && Number.isFinite(numericLoss);
          const lossTxt = hasLoss ? (f.loss_approximate ? '≈ ' : '') + numericLoss.toFixed(4) : '--';
          const lossTitle = f.loss_source ? (f.loss_step != null ? f.loss_source + ' (step ' + f.loss_step + ')' : f.loss_source) : (f.loss_step != null ? 'step ' + f.loss_step : '');
          return this._outputRowHtml(f, isSelected, t,
            badge + '<span title="' + this.esc(lossTitle) + '" class="m-ckpt-loss' + (hasLoss ? '' : ' m-muted') + '"><b>' + this.esc(lossTxt) + '</b></span>',
            { extraClass: isBest ? ' m-ckpt-best' : '', nameExtra: isBest ? '<small class="m-best-label">' + this.esc(t('lowestLoss')) + '</small>' : '' });
        },
      });
    }

    // ── 续训状态区（文件夹目录）──
    if ((activeFilter === 'all' || activeFilter === 'states') && states.length) {
      html += this._renderOutputSectionHtml(t, {
        title: t('stateCheckpoints'), count: states.length, tableClass: 'output-table-state' + (isHistory ? ' is-history' : ''),
        headHtml: '<span></span><span></span>' + this._outputSortHeadHtml('states', 'name', t('folderName')) + this._outputSortHeadHtml('states', 'step', t('checkpoint')) + this._outputSortHeadHtml('states', 'size', t('sortSize')) + this._outputSortHeadHtml('states', 'time', t('modifiedTime')) + '<span>' + this.esc(t('actions')) + '</span>',
        items: states,
        renderRow: (f, isSelected) => this._outputRowHtml(f, isSelected, t,
          this._ckptBadgeHtml(f, t) || '<span class="m-ckpt-badge m-muted">—</span>'),
      });
    }

    // ── 其他文件区 ──
    if ((activeFilter === 'all' || activeFilter === 'others') && others.length) {
      html += this._renderOutputSectionHtml(t, {
        title: t('otherFiles'), count: others.length, tableClass: 'output-table-other',
        headHtml: '<span></span><span></span>' + this._outputSortHeadHtml('others', 'name', t('fileName')) + this._outputSortHeadHtml('others', 'type', t('fileType')) + this._outputSortHeadHtml('others', 'size', t('sortSize')) + this._outputSortHeadHtml('others', 'time', t('modifiedTime')) + '<span>' + this.esc(t('actions')) + '</span>',
        items: others,
        renderRow: (f, isSelected) => this._outputRowHtml(f, isSelected, t,
          '<span class="output-kind">' + this.esc(this._outputFileTypeLabel(f, t)) + '</span>'),
      });
    }
    html += '</div>'; // m-outputs-scroll
    html += '</div>'; // m-section
    return html;
  },

  _outputRowActionsHtml(file, t) {
    const state = file.category === 'state';
    const stepArg = Number.isInteger(file.ckpt_step) ? file.ckpt_step : 'null';
    let html = '<span class="output-row-actions">';
    if (state && this.selectedRunDir && file.resumable) {
      html += '<button type="button" class="btn btn-sm btn-secondary output-resume-btn" :disabled="!!historyReuseBusy" @click.stop="resumeFromOutputState($el.closest(\'.output-item\').dataset.path,' + stepArg + ')">' + this.esc(this.t('control.resumeFromShort')) + '</button>';
    }
    if (this.outputCanReveal) {
      const label = t('openOutputLocation');
      html += '<button type="button" class="btn btn-sm btn-secondary output-reveal-btn" data-path="' + this.esc(file.path) + '" @click.stop="revealOutputFile($el.dataset.path)" aria-label="' + this.esc(label + ': ' + file.name) + '" title="' + this.esc(label) + '"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M3 18V6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v1M3 19l3-8h16l-3 9H5a2 2 0 0 1-2-1z"/></svg></button>';
    }
    const download = t(state ? 'downloadZip' : 'common.download');
    html += '<button type="button" class="btn btn-sm btn-secondary output-dl-btn" @click.stop="downloadSingleOutput($el.closest(\'.output-item\').dataset.path)" aria-label="' + this.esc(download + ': ' + file.name) + '" title="' + this.esc(download) + '"><svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg></button>';
    return html + '</span>';
  },

  _outputFileTypeLabel(f, t) {
    if (f.is_lora) return 'LoRA';
    const map = {
      state: 'fileTypeState',
      sample: 'fileTypeSample',
      config: 'fileTypeConfig',
      log: 'fileTypeLog',
      tensorboard: 'fileTypeTensorboard',
      other: 'fileTypeOther',
    };
    const key = map[f.category];
    if (key) return t(key);
    const ext = (f.name || '').includes('.') ? (f.name || '').split('.').pop().toUpperCase() : '';
    return ext || t('fileTypeOther');
  },

  _outputSortHeadHtml(group, key, label) {
    const activeKey = group === 'models' ? this.outputModelSortKey : (group === 'states' ? this.outputStateSortKey : this.outputOtherSortKey);
    const activeDir = group === 'models' ? this.outputModelSortDir : (group === 'states' ? this.outputStateSortDir : this.outputOtherSortDir);
    const active = activeKey === key;
    let html = '<button type="button" id="outputSort-' + group + '-' + key + '" aria-label="' + this.esc(label + (active ? ' ' + this.t('monitor.' + (activeDir === 'asc' ? 'sortAscending' : 'sortDescending')) : '')) + '" class="output-table-sort' + (active ? ' active' : '') + '" @click="setOutputSort(\'' + group + '\',\'' + key + '\')">' + this.esc(label);
    if (active) html += '<span aria-hidden="true">' + (activeDir === 'asc' ? '↑' : '↓') + '</span>';
    return html + '</button>';
  },

  _bestCheckpointPath(models) {
    const sources = new Set((models || []).filter(f => f.ckpt_loss != null).map(f => f.loss_source || 'unknown'));
    if (sources.size > 1) return null;
    let bestPath = null;
    let bestLoss = Infinity;
    let bestTime = -Infinity;
    (models || []).forEach(file => {
      const loss = Number(file.ckpt_loss);
      if (file.ckpt_loss == null || !Number.isFinite(loss)) return;
      const time = Number(file.mtime) || 0;
      if (loss < bestLoss || (loss === bestLoss && time > bestTime)) {
        bestLoss = loss;
        bestTime = time;
        bestPath = file.path;
      }
    });
    return bestPath;
  },

  _fileIconSvg(f) {
    const cat = f.category || '';
    const ext = (f.name || '').split('.').pop().toLowerCase();
    // Weight icon for model files
    if (cat === 'model') {
      return '<svg class="output-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>';
    }
    // Folder/archive icon for training state directories
    if (cat === 'state') {
      return '<svg class="output-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>';
    }
    // Image icon for samples
    if (cat === 'sample' || ['png','jpg','jpeg','webp','gif'].includes(ext)) {
      return '<svg class="output-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>';
    }
    // Chart icon for tensorboard
    if (cat === 'tensorboard' || ext === 'tfevents') {
      return '<svg class="output-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>';
    }
    // Document icon for logs and text files
    if (cat === 'log' || ['txt','log','md'].includes(ext)) {
      return '<svg class="output-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>';
    }
    // Gear icon for config files
    if (['toml','json','yaml','yml'].includes(ext)) {
      return '<svg class="output-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="3"/><path d="M12 1v2m0 18v2M4.22 4.22l1.42 1.42m12.72 12.72 1.42 1.42M1 12h2m18 0h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/></svg>';
    }
    // Default folder icon
    return '<svg class="output-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>';
  },

  // checkpoint 类型 → 小标签（Epoch N / Step N / 最终）
  _ckptBadgeHtml(f, t) {
    if (f.ckpt_type === 'epoch' && f.ckpt_epoch != null) {
      return '<span class="m-ckpt-badge m-ckpt-epoch">' + this.esc(t('ckptEpoch').replace('{n}', f.ckpt_epoch)) + '</span>';
    }
    if (f.ckpt_type === 'step' && f.ckpt_step != null) {
      return '<span class="m-ckpt-badge m-ckpt-step">' + this.esc(t('ckptStep').replace('{n}', f.ckpt_step)) + '</span>';
    }
    if (f.ckpt_type === 'final') {
      return '<span class="m-ckpt-badge m-ckpt-final">' + this.esc(t('ckptFinal')) + '</span>';
    }
    return '';
  },

  _formatFileTime(mtime) {
    if (!mtime) return '';
    const d = new Date(mtime * 1000);
    const pad = n => String(n).padStart(2, '0');
    return d.getFullYear() + '-' + pad(d.getMonth()+1) + '-' + pad(d.getDate()) + ' ' + pad(d.getHours()) + ':' + pad(d.getMinutes());
  },
};
