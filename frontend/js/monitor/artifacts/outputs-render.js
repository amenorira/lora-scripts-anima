/* 输出产物列表、目录体积条与分组表渲染；由 monitor/artifacts/render.js 装配。 */
window.monitorOutputsRenderMixin = {
  _renderOutputGroupHtml(t, { group, title, items, headHtml, renderRow, groupActionHtml = '', collapsedNote = '' }) {
    const collapsed = this._outputGroupCollapsed?.(group) ?? false;
    const groupBytes = items.reduce((sum, f) => sum + (Number(f.size) || 0), 0);
    const allSelected = items.length > 0 && items.every(f => this.outputFilesSelected[f.path]);
    let html = '<div class="m-output-group' + (collapsed ? ' is-collapsed' : '') + '" data-group="' + group + '">';
    html += '<div class="m-output-group-bar"><div class="m-output-group-left">';
    html += '<span class="m-output-cb-cell"><input type="checkbox" class="m-output-group-cb" data-group="' + group + '"'
      + ' aria-label="' + this.esc(t('selectOutputGroup').replace('{group}', title)) + '"'
      + (allSelected ? ' checked' : '')
      + ' @change="toggleOutputGroupSelection(\'' + group + '\', $event.target.checked)"></span>';
    html += '<button type="button" class="m-output-group-toggle" aria-expanded="' + (!collapsed) + '" @click="toggleOutputGroupCollapsed(\'' + group + '\')">'
      + '<svg class="m-output-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>'
      + '<span>' + this.esc(title) + '</span>'
      + '<span class="m-output-group-count">' + items.length + '</span>'
      + '<span class="m-output-group-size">' + this.esc(this._formatFileSize(groupBytes)) + '</span>'
      + '</button>';
    if (collapsed && collapsedNote) {
      html += '<span class="m-output-group-note">' + this.esc(collapsedNote) + '</span>';
    }
    html += '</div>';
    if (groupActionHtml) html += '<div class="m-output-group-actions">' + groupActionHtml + '</div>';
    html += '</div>';
    if (!collapsed) {
      html += '<div class="m-output-grid m-output-head">' + headHtml + '</div>';
      items.forEach(f => {
        html += renderRow(f, !!this.outputFilesSelected[f.path]);
      });
    }
    return html + '</div>';
  },

  _outputRowHtml(f, isSelected, t, middleHtml, { extraClass = '', nameExtra = '' } = {}) {
    return '<div class="m-output-grid output-item loop-marquee-host' + (isSelected ? ' selected' : '') + extraClass + '" data-path="' + this.esc(f.path) + '">'
      + '<span class="m-output-cb-cell"><input type="checkbox" id="outputSelect-' + this.esc(encodeURIComponent(f.path)) + '" aria-label="' + this.esc(t('selectOutputFile').replace('{name}', f.name)) + '" ' + (isSelected ? 'checked' : '') + ' @click.stop="toggleOutputFile($el.closest(\'.output-item\').dataset.path, $event)"></span>'
      + '<span class="m-output-name-cell">' + this._fileIconSvg(f) + '<span class="output-name" title="' + this.esc(f.path || f.name) + '"><span class="output-name-text"><span>' + this.esc(f.name) + '</span></span>' + nameExtra + '</span></span>'
      + middleHtml
      + '<span class="output-size">' + this._formatFileSize(f.size) + '</span>'
      + '<span class="output-time">' + this._formatFileTime(f.mtime) + '</span>'
      + this._outputRowActionsHtml(f, t)
      + '</div>';
  },

  _renderOutputStripHtml(t, d, artifactUnavailable, allFiles) {
    if (artifactUnavailable && d.artifact_dir) {
      return '<div class="m-output-strip is-offline">'
        + '<div class="m-output-path-group">'
        + '<span class="m-badge m-badge-danger"><i aria-hidden="true"></i>' + this.esc(t('artifactOffline')) + '</span>'
        + '<code class="m-output-path-code" title="' + this.esc(d.artifact_dir) + '">' + this.esc(d.artifact_dir) + '</code>'
        + '<button type="button" class="m-output-mini-btn" @click="copyWithToast(currentArtifactData().artifact_dir)">' + this.esc(t('copyOutputPath')) + '</button>'
        + '</div>'
        + '<span class="m-output-strip-error">' + this.esc(t('artifactOfflineHint')) + '</span>'
        + '</div>';
    }
    if (!d.artifact_dir && !allFiles.length) return '';
    const totalBytes = allFiles.reduce((sum, f) => sum + (Number(f.size) || 0), 0);
    const groupDefs = [
      ['models', t('filterModels')],
      ['states', t('filterStates')],
      ['samples', t('filterSamples')],
      ['others', t('filterOthers')],
    ];
    const storageParts = groupDefs.map(([id, label]) => {
      const bytes = allFiles.filter(f => this._outputGroupOf(f) === id).reduce((s, f) => s + (Number(f.size) || 0), 0);
      return bytes > 0 ? { id, label, bytes } : null;
    }).filter(Boolean);

    let html = '<div class="m-output-strip">';
    if (d.artifact_dir) {
      html += '<div class="m-output-path-group">'
        + '<span class="m-output-path-label">' + this.esc(t('outputDir')) + '</span>'
        + '<code class="m-output-path-code" title="' + this.esc(d.artifact_dir) + '">' + this.esc(d.artifact_dir) + '</code>'
        + '<span class="m-output-path-actions">'
        + '<button type="button" class="m-output-mini-btn" @click="copyWithToast(currentArtifactData().artifact_dir)" title="' + this.esc(t('copyOutputPath')) + '">'
        + '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>'
        + '<span>' + this.esc(this.t('common.copy')) + '</span></button>';
      if (this.outputCanReveal) {
        html += '<button type="button" id="outputOpenDir" class="m-output-mini-btn" @click="openOutputDir()" title="' + this.esc(t('openOutputDir')) + '">'
          + '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true"><path d="M3 18V6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v1M3 19l3-8h16l-3 9H5a2 2 0 0 1-2-1z"/></svg>'
          + '<span>' + this.esc(t('openOutputDir')) + '</span></button>';
      }
      html += '</span></div>';
    }
    if (allFiles.length) {
      html += '<div class="m-output-storage">'
        + '<span class="m-output-storage-total">' + this.esc(t('outputTotalSize')) + '<strong>' + this.esc(this._formatFileSize(totalBytes)) + '</strong></span>';
      storageParts.forEach(part => {
        html += '<button type="button" class="m-output-storage-item" @click="setOutputFilter(\'' + part.id + '\')">'
          + '<span>' + this.esc(part.label) + '</span><b>' + this.esc(this._formatFileSize(part.bytes)) + '</b></button>';
      });
      html += '</div>';
    }
    return html + '</div>';
  },

  _renderOutputsTab(t) {
    const d = this.currentArtifactData();
    const runDir = this.currentOutputRunDir;
    const artifactUnavailable = !!runDir && (d.artifact_available === false || this.outputFilesError === 'artifactUnavailable');
    const allFiles = this.outputFiles || [];
    const canUseFiles = !!runDir && !artifactUnavailable && allFiles.length > 0;
    const activeFilter = this._activeOutputFilter ? this._activeOutputFilter() : (this.outputFilter || 'all');
    const visibleFiles = this._visibleOutputFiles();
    const selectedPaths = this.selectedOutputFiles;
    const selectedCount = selectedPaths.length;
    const selectedBytes = selectedCount > 0 ? this.selectedOutputBytes : 0;
    const deletableList = this.deletableSelectedOutputFiles ?? selectedPaths;
    const deletableSelectedCount = deletableList.length;
    const deletableSelectedBytes = deletableSelectedCount > 0 ? this.deletableSelectedOutputBytes : 0;
    const protectedSelectedCount = Math.max(0, selectedCount - deletableSelectedCount);
    const runActive = this._isOutputRunActive();
    const hiddenSelected = selectedCount - visibleFiles.filter(f => this.outputFilesSelected[f.path]).length;
    const singleFile = selectedCount === 1 ? allFiles.find(f => f.path === selectedPaths[0]) : null;
    const singleNonDir = !!(singleFile && !singleFile.is_dir);

    let html = '<div class="m-section m-outputs-section">';
    if (this.outputFilesLoading && !allFiles.length && !this._outputFilesLoaded) {
      return html + '<div class="dashboard-empty m-output-loading" role="status" style="padding:48px"><p>' + this.esc(t('loading')) + '</p></div></div>';
    }

    // ── ① 单行原生工具栏（与日志页同源）──
    const counts = { all: allFiles.length, models: 0, states: 0, samples: 0, others: 0 };
    allFiles.forEach(f => { counts[this._outputGroupOf(f)]++; });
    const filterItems = [['all', t('filterAll')], ['models', t('filterModels')]];
    if (counts.states > 0) filterItems.push(['states', t('filterStates')]);
    if (counts.samples > 0) filterItems.push(['samples', t('filterSamples')]);
    filterItems.push(['others', t('filterOthers')]);

    html += '<div class="m-view-header m-outputs-header">';
    html += '<div class="m-segmented" role="group" aria-label="' + this.esc(t('outputFilter')) + '">';
    filterItems.forEach(([id, label]) => {
      const cnt = counts[id] || 0;
      html += '<button type="button" id="outputFilter-' + id + '" aria-pressed="' + (activeFilter === id) + '" class="m-segmented-btn' + (activeFilter === id ? ' active' : '') + '" @click="setOutputFilter(\'' + id + '\')">'
        + '<span>' + this.esc(label) + '</span>'
        + (cnt > 0 ? '<span class="m-log-seg-cnt">' + cnt + '</span>' : '')
        + '</button>';
    });
    html += '</div>';
    html += this._monitorSearchHtml(t('searchOutputs'), this.outputSearch, 'setOutputSearch($event.target.value)');
    html += '<div class="m-output-right-tools">';
    html += this._monitorRefreshButtonHtml(t, 'output');
    html += '<button type="button" id="outputDownload" class="btn btn-sm btn-primary"'
      + (this.outputFilesLoading || !canUseFiles ? ' disabled' : '')
      + ' @click="downloadAllOutputs()" :disabled="outputFilesLoading || ' + (!canUseFiles) + '">'
      + this.esc(t('downloadAll')) + '</button>';
    html += '</div></div>';

    // ── ② 统一主面板（顶部目录体积条 + 滚动分组表 + 贴底批量条）──
    html += '<div class="m-output-panel">';
    html += this._renderOutputStripHtml(t, d, artifactUnavailable, allFiles);

    if (!allFiles.length) {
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
      html += '<div class="m-outputs-scroll"><div class="dashboard-empty' + (artifactUnavailable ? ' dashboard-empty-danger' : '') + '" style="padding:48px"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg><p>' + this.esc(t(emptyKey, emptyFallback)) + '</p></div></div>';
      html += '</div></div>';
      return html;
    }

    html += '<div class="m-outputs-scroll">';
    const { models, states, samples, others } = this._sortedOutputs();

    if (!models.length && !states.length && !samples.length && !others.length) {
      html += '<div class="dashboard-empty dashboard-empty-compact"><p>' + this.esc(t('noMatchingOutputs')) + '</p><button type="button" class="btn btn-sm btn-secondary" @click="clearOutputFilters()">' + this.esc(t('clearHistoryFilters')) + '</button></div>';
    } else {
      const allModels = allFiles.filter(f => f.category === 'model');
      const bestPath = models.length ? this._bestCheckpointPath(allModels) : null;
      const bestFile = bestPath ? allModels.find(f => f.path === bestPath) : null;
      const bestLoss = bestFile && Number.isFinite(Number(bestFile.ckpt_loss)) ? Number(bestFile.ckpt_loss) : null;

      // 模型存档组
      if ((activeFilter === 'all' || activeFilter === 'models') && models.length) {
        const hasNonBest = !!bestPath && allModels.some(f => f.ckpt_type !== 'final' && f.path !== bestPath);
        html += this._renderOutputGroupHtml(t, {
          group: 'models',
          title: t('modelCheckpoints'),
          items: models,
          groupActionHtml: hasNonBest && !runActive
            ? '<button type="button" class="m-output-group-action" @click="selectOutputPreset(\'nonBestModels\')">' + this.esc(t('selectNonBestModels')) + '</button>'
            : '',
          headHtml: '<span></span>'
            + this._outputSortHeadHtml('models', 'name', t('fileName'))
            + this._outputSortHeadHtml('models', 'step', t('checkpoint'))
            + this._outputSortHeadHtml('models', 'loss', t('loss'), true)
            + this._outputSortHeadHtml('models', 'size', t('sortSize'), true)
            + this._outputSortHeadHtml('models', 'time', t('modifiedTime'), true)
            + '<span class="m-output-head-right">' + this.esc(t('actions')) + '</span>',
          renderRow: (f, isSelected) => {
            const isBest = f.path === bestPath;
            const badge = this._ckptBadgeHtml(f, t) || (f.is_lora ? '<span class="m-ckpt-badge">LoRA</span>' : '<span class="m-ckpt-badge m-muted">—</span>');
            const numLoss = Number(f.ckpt_loss);
            const hasLoss = f.ckpt_loss != null && Number.isFinite(numLoss);
            const lossTxt = hasLoss ? (f.loss_approximate ? '≈ ' : '') + numLoss.toFixed(4) : '--';
            const lossTitle = f.loss_source ? (f.loss_step != null ? f.loss_source + ' (step ' + f.loss_step + ')' : f.loss_source) : (f.loss_step != null ? 'step ' + f.loss_step : '');
            let deltaHtml = '';
            if (hasLoss && bestLoss != null) {
              deltaHtml = '<span class="m-output-loss-delta' + (isBest ? ' is-best' : '') + '">'
                + this.esc(isBest ? t('outputLossLowest') : '+' + Math.max(0, numLoss - bestLoss).toFixed(4)) + '</span>';
            }
            const lossHtml = '<span title="' + this.esc(lossTitle) + '" class="m-ckpt-loss' + (hasLoss ? '' : ' m-muted') + '"><b>' + this.esc(lossTxt) + '</b>' + deltaHtml + '</span>';
            return this._outputRowHtml(f, isSelected, t, badge + lossHtml, {
              extraClass: isBest ? ' m-ckpt-best' : '',
              nameExtra: isBest ? '<small class="m-best-label">' + this.esc(t('lowestLoss')) + '</small>' : '',
            });
          },
        });
      }

      // 续训状态组
      if ((activeFilter === 'all' || activeFilter === 'states') && states.length) {
        const statesBytes = states.reduce((s, f) => s + (Number(f.size) || 0), 0);
        html += this._renderOutputGroupHtml(t, {
          group: 'states',
          title: t('stateCheckpoints'),
          items: states,
          groupActionHtml: !runActive
            ? '<button type="button" class="m-output-group-action" @click="selectOutputPreset(\'allStates\')">' + this.esc(t('selectAllStates').replace('{size}', this._formatFileSize(statesBytes))) + '</button>'
            : '',
          headHtml: '<span></span>'
            + this._outputSortHeadHtml('states', 'name', t('folderName'))
            + this._outputSortHeadHtml('states', 'step', t('checkpoint'))
            + '<span>' + this.esc(t('outputStatusColumn')) + '</span>'
            + this._outputSortHeadHtml('states', 'size', t('sortSize'), true)
            + this._outputSortHeadHtml('states', 'time', t('modifiedTime'), true)
            + '<span class="m-output-head-right">' + this.esc(t('actions')) + '</span>',
          renderRow: (f, isSelected) => {
            const badge = this._ckptBadgeHtml(f, t) || '<span class="m-ckpt-badge m-muted">—</span>';
            const statusHtml = f.resumable
              ? '<span class="m-output-meta is-ok">' + this.esc(t('stateResumable')) + '</span>'
              : '<span class="m-output-meta is-muted">' + this.esc(t('stateIncomplete')) + '</span>';
            return this._outputRowHtml(f, isSelected, t, badge + statusHtml);
          },
        });
      }

      // 配置与日志组
      if ((activeFilter === 'all' || activeFilter === 'others') && others.length) {
        html += this._renderOutputGroupHtml(t, {
          group: 'others',
          title: t('otherFiles'),
          items: others,
          headHtml: '<span></span>'
            + this._outputSortHeadHtml('others', 'name', t('fileName'))
            + this._outputSortHeadHtml('others', 'type', t('fileType'))
            + '<span>' + this.esc(t('outputNoteColumn')) + '</span>'
            + this._outputSortHeadHtml('others', 'size', t('sortSize'), true)
            + this._outputSortHeadHtml('others', 'time', t('modifiedTime'), true)
            + '<span class="m-output-head-right">' + this.esc(t('actions')) + '</span>',
          renderRow: (f, isSelected) => {
            const locked = this._isOutputItemDeletable ? !this._isOutputItemDeletable(f) : f.deletable === false;
            const kindHtml = '<span class="output-kind">' + this.esc(this._outputFileTypeLabel(f, t)) + '</span>';
            const noteHtml = locked
              ? '<span class="m-output-meta is-muted" title="' + this.esc(t('outputProtectedHint')) + '">' + this.esc(t('outputProtected')) + '</span>'
              : '<span class="m-output-meta is-muted">—</span>';
            return this._outputRowHtml(f, isSelected, t, kindHtml + noteHtml);
          },
        });
      }

      // 样本图组（默认收起，避免刷屏）
      if ((activeFilter === 'all' || activeFilter === 'samples') && samples.length) {
        html += this._renderOutputGroupHtml(t, {
          group: 'samples',
          title: t('sampleFiles'),
          items: samples,
          collapsedNote: t('samplesCollapsedHint'),
          groupActionHtml: '<button type="button" class="m-output-group-action is-link" @click="setMonitorTab(\'samples\')">' + this.esc(t('goToSamplesTab')) + '</button>',
          headHtml: '<span></span>'
            + this._outputSortHeadHtml('samples', 'name', t('fileName'))
            + '<span>' + this.esc(t('fileType')) + '</span>'
            + '<span>' + this.esc(t('outputNoteColumn')) + '</span>'
            + this._outputSortHeadHtml('samples', 'size', t('sortSize'), true)
            + this._outputSortHeadHtml('samples', 'time', t('modifiedTime'), true)
            + '<span class="m-output-head-right">' + this.esc(t('actions')) + '</span>',
          renderRow: (f, isSelected) => this._outputRowHtml(f, isSelected, t,
            '<span class="output-kind">' + this.esc(this._outputFileTypeLabel(f, t)) + '</span><span class="m-output-meta is-muted">—</span>'),
        });
      }
    }
    html += '</div>'; // m-outputs-scroll

    // ── ③ 贴底批量操作条（对齐日志页 dock-notice）──
    const dockHtml = this._renderOutputDockHtml(t, {
      selectedCount,
      totalCount: allFiles.length,
      selectedBytes,
      hiddenSelected,
      runActive,
      deletableSelectedCount,
      deletableSelectedBytes,
      protectedSelectedCount,
      singleNonDir,
    });
    html += '<div class="m-output-dock"' + (selectedCount === 0 ? ' hidden' : '') + '>' + dockHtml + '</div>';
    html += '</div></div>';
    return html;
  },

  _outputRowActionsHtml(file, t) {
    const state = file.category === 'state';
    const runActive = this._isOutputRunActive ? this._isOutputRunActive() : false;
    const deletable = this._isOutputItemDeletable ? this._isOutputItemDeletable(file) : file.deletable !== false;
    const stepArg = Number.isInteger(file.ckpt_step) ? file.ckpt_step : 'null';
    let html = '<span class="output-row-actions">';
    if (state && file.resumable && !runActive) {
      html += '<button type="button" class="btn btn-sm btn-secondary output-resume-btn" :disabled="!!historyReuseBusy" @click.stop="resumeFromOutputState($el.closest(\'.output-item\').dataset.path,' + stepArg + ')">' + this.esc(this.t('control.resumeFromShort')) + '</button>';
    }
    if (this.outputCanReveal) {
      const label = t('openOutputLocation');
      html += '<button type="button" class="btn btn-sm btn-secondary output-reveal-btn" data-path="' + this.esc(file.path) + '" @click.stop="revealOutputFile($el.dataset.path)" aria-label="' + this.esc(label + ': ' + file.name) + '" title="' + this.esc(label) + '"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M3 18V6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v1M3 19l3-8h16l-3 9H5a2 2 0 0 1-2-1z"/></svg></button>';
    }
    const download = t(state ? 'downloadZip' : 'common.download');
    html += '<button type="button" class="btn btn-sm btn-secondary output-dl-btn" @click.stop="downloadSingleOutput($el.closest(\'.output-item\').dataset.path)" aria-label="' + this.esc(download + ': ' + file.name) + '" title="' + this.esc(download) + '"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg></button>';
    if (!runActive) {
      if (deletable) {
        const delLabel = t('outputDeleteSingle');
        html += '<button type="button" class="btn btn-sm btn-secondary output-del-btn" :disabled="outputFilesLoading || outputFilesDeleting" @click.stop="deleteSingleOutput($el.closest(\'.output-item\').dataset.path)" aria-label="' + this.esc(delLabel + ': ' + file.name) + '" title="' + this.esc(delLabel) + '"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" aria-hidden="true"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg></button>';
      } else {
        html += '<span class="output-action-spacer" aria-hidden="true"></span>';
      }
    }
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

  _outputSortHeadHtml(group, key, label, alignRight = false) {
    const [keyField, dirField] = this._outputSortFields ? this._outputSortFields(group) : ['outputOtherSortKey', 'outputOtherSortDir'];
    const activeKey = this[keyField];
    const activeDir = this[dirField];
    const active = activeKey === key;
    let html = '<button type="button" id="outputSort-' + group + '-' + key + '" aria-label="' + this.esc(label + (active ? ' ' + this.t('monitor.' + (activeDir === 'asc' ? 'sortAscending' : 'sortDescending')) : '')) + '" class="output-table-sort' + (active ? ' active' : '') + (alignRight ? ' is-right' : '') + '" @click="setOutputSort(\'' + group + '\',\'' + key + '\')">' + this.esc(label);
    if (active) html += '<span aria-hidden="true">' + (activeDir === 'asc' ? '↑' : '↓') + '</span>';
    return html + '</button>';
  },

  _bestCheckpointPath(models) {
    const normSource = src => (src === 'loss/epoch_average' || src === 'loss/average') ? 'tb/average' : (src || 'unknown');
    const sources = new Set(
      (models || [])
        .filter(f => f.ckpt_loss != null && Number.isFinite(Number(f.ckpt_loss)))
        .map(f => normSource(f.loss_source))
    );
    if (sources.size !== 1) return null;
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
    if (cat === 'model') {
      return '<svg class="output-icon is-model" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/></svg>';
    }
    if (cat === 'state') {
      return '<svg class="output-icon is-state" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>';
    }
    if (cat === 'sample' || ['png', 'jpg', 'jpeg', 'webp', 'gif'].includes(ext)) {
      return '<svg class="output-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>';
    }
    if (cat === 'tensorboard' || ext === 'tfevents') {
      return '<svg class="output-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>';
    }
    if (cat === 'log' || ['txt', 'log', 'md'].includes(ext)) {
      return '<svg class="output-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>';
    }
    if (['toml', 'json', 'yaml', 'yml'].includes(ext)) {
      return '<svg class="output-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><circle cx="12" cy="12" r="3"/><path d="M12 1v2m0 18v2M4.22 4.22l1.42 1.42m12.72 12.72 1.42 1.42M1 12h2m18 0h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/></svg>';
    }
    return '<svg class="output-icon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>';
  },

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
    return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate()) + ' ' + pad(d.getHours()) + ':' + pad(d.getMinutes());
  },
};
