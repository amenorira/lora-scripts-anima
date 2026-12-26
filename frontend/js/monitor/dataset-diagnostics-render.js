/* 训练集诊断渲染聚合入口；由 monitor/render.js 装配。 */
(() => {
  window.datasetDiagnosticsRenderMixin = window.composeAppMixins(
    {
      _renderDatasetTabPanel(panel, t, isHistory, panelEmpty, tabChanged) {
        const source = this._datasetDiagSource();
        if (this._datasetDiagSourceKey !== source.key
          || (!this._datasetDiagRequest && (this._datasetDiagNeedsRefresh || !this._datasetDiagLoaded))) {
          void this.loadDatasetDiagnostics({ renderStart: false, silent: this._datasetDiagLoaded });
        }
        if (!isHistory) this._syncDatasetDiagPolling?.();
        const data = this.datasetDiagData;
        const dataSig = this._datasetDiagSnapshotVersion;
        if (!source.key || !data || !data.available) {
          panel._ddWaitingSource = !isHistory && source.key && (!data || ['waiting', 'empty'].includes(data.reason)) ? source.key : '';
          const emptySig = [
            'ddEmpty', this._shellLocale, JSON.stringify(data?.available_runs || []), this.datasetDiagRunId,
            !data && this.datasetDiagLoading ? 1 : 0, this.datasetDiagError || '',
            data?.reason || '', source.key,
            (!this.selectedRunDir && this.liveTaskId) ? 1 : 0,
          ].join(':');
          if (panelEmpty || panel.dataset.ddEmptySig !== emptySig) {
            panel._ddHeroRO?.disconnect();
            panel._ddHeroRO = null;
            this._clearDatasetDiagImagesMarquee?.(panel.querySelector?.('[data-dd-images-body]'));
            if (!tabChanged && !panelEmpty) panel.classList.add('no-enter-anim');
            else panel.classList.remove('no-enter-anim');
            panel.innerHTML = this._renderDatasetDiagTab(t);
            panel.dataset.ddEmptySig = emptySig;
            panel._ddHeadingSig = '';
            panel._ddAnalysisSig = '';
            panel._ddImagesSig = '';
            panel._ddSavedImagesScroll = null;
          }
          return;
        }

        const gfKey = this.datasetDiagGroupFilter ? (this.datasetDiagGroupFilter.dim + ':' + this.datasetDiagGroupFilter.key) : '';
        let savedScroll = null;
        let didRebuildDom = false;
        const captureScroll = () => {
          didRebuildDom = true;
          if (savedScroll !== null) return;
          const curShell = panel.querySelector?.('[data-dd-shell="1"]');
          const curAnalysis = curShell?.querySelector?.('[data-dd-slot="analysis"]');
          const curImagesBody = curShell?.querySelector?.('[data-dd-slot="images"]')?.querySelector?.('[data-dd-images-body]');
          savedScroll = {
            panelTop: panel.scrollTop || 0,
            analysisTop: curAnalysis?.scrollTop || 0,
            imagesTop: curImagesBody?.scrollTop || 0,
            imagesLeft: curImagesBody?.scrollLeft || 0,
          };
        };
        let shell = panel.querySelector('[data-dd-shell="1"]');
        if (!shell) {
          if (!tabChanged && !panelEmpty) panel.classList.add('no-enter-anim');
          else panel.classList.remove('no-enter-anim');
          panel.innerHTML = this._datasetDiagShellHtml(t);
          shell = panel.querySelector('[data-dd-shell="1"]');
          Object.assign(panel, {
            _ddHeadingSig: '', _ddHeadingStructSig: '', _ddAnalysisSig: '', _ddAnalysisStructSig: '',
            _ddScatterFilterSig: '', _ddImagesSig: '', _ddImagesNoLimitSig: '', _ddImagesToolbarStructSig: '',
            _ddImagesScrollKey: '', _ddSavedImagesScroll: null, _ddRenderedSearch: '', _ddLastView: '', _ddLastDataSig: '',
          });
          panel.dataset.ddEmptySig = '';
        } else {
          panel.classList.add('no-enter-anim');
        }

        const headingSlot = shell.querySelector('[data-dd-slot="heading"]');
        const analysisSlot = shell.querySelector('[data-dd-slot="analysis"]');
        const imagesSlot = shell.querySelector('[data-dd-slot="images"]');
        const view = this._ddActiveSubTab
          ? this._ddActiveSubTab(data)
          : (this.datasetDiagSubTab === 'images' ? 'images' : 'overview');
        const prevView = panel._ddLastView || '';
        const switchedView = !!prevView && prevView !== view && !tabChanged;
        const enterView = switchedView || (!tabChanged && panel._ddWaitingSource === source.key);
        panel._ddWaitingSource = '';
        panel._ddLastView = view;
        const filteredLen = this._datasetDiagFilteredImages ? this._datasetDiagFilteredImages().length : 0;
        const hasFilter = this._datasetDiagHasActiveFilter?.() || false;
        const hasRegImages = this._datasetDiagHasRegImages ? this._datasetDiagHasRegImages(data) : Boolean(data.summary?.has_reg_images);
        const effectiveRegMode = this._datasetDiagEffectiveRegMode ? this._datasetDiagEffectiveRegMode(data) : (this.datasetDiagRegMode || 'exclude');
        const liveState = this._ddLiveStatusState ? this._ddLiveStatusState(t) : { visible: false, paused: false };
        if (panel._ddLastHasSlope !== undefined && panel._ddLastHasSlope !== !!data.summary?.has_slope) {
          this.datasetDiagScatterZoom = null;
        }
        panel._ddLastHasSlope = !!data.summary?.has_slope;

        const headingStructSig = JSON.stringify([
          this._shellLocale, this.datasetDiagError, this.datasetDiagMinCount,
          this.datasetDiagRunId || data.run_id || '', data.available_runs || [], source.key, hasRegImages,
        ]);
        const headingSig = JSON.stringify([
          headingStructSig, dataSig, view, gfKey, filteredLen, hasFilter,
          liveState.visible, liveState.phase, !!data.summary?.multi_gpu_partial, effectiveRegMode,
        ]);
        if (headingSlot && panel._ddHeadingSig !== headingSig) {
          const canPatchHeading = !!headingSlot.querySelector?.('.m-dd-topbar')
            && panel._ddHeadingStructSig === headingStructSig
            && typeof this._patchDatasetDiagHeading === 'function';
          panel._ddHeadingSig = headingSig;
          panel._ddHeadingStructSig = headingStructSig;
          if (canPatchHeading) {
            this._patchDatasetDiagHeading(headingSlot, t, data);
          } else {
            captureScroll();
            const activeId = (document.activeElement && headingSlot.contains(document.activeElement)) ? document.activeElement.id : '';
            headingSlot.innerHTML = this._renderDatasetDiagHeading(t, data);
            if (activeId) document.getElementById(activeId)?.focus({ preventScroll: true });
          }
        }

        // 先于 hidden = true 读取 scrollTop/scrollLeft，避免 display:none 后浏览器读出 0。
        if (view !== 'images') this._releaseDatasetDiagImagesSlot?.(panel);
        for (const [slot, name] of [[imagesSlot, 'images'], [analysisSlot, 'overview']]) {
          if (!slot) continue;
          slot.hidden = view !== name;
          if (slot.hidden || tabChanged || enterView) slot.classList?.toggle('m-dd-view-enter', enterView && !slot.hidden);
        }

        let analysisAnimated = false;
        let analysisTouched = false;
        let resetImagesScroll = false;
        let currentImagesScrollKey = '';
        if (view === 'images') {
          if (analysisSlot) {
            this._pauseDatasetDiagCharts(panel);
            if (analysisSlot.innerHTML) analysisSlot.innerHTML = '';
            panel._ddAnalysisSig = '';
            panel._ddAnalysisStructSig = '';
            panel._ddScatterFilterSig = '';
          }
          const collapsedFoldersKey = Object.keys(this.datasetDiagCollapsedFolders || {})
            .filter(k => this.datasetDiagCollapsedFolders[k]).sort().join('\u0000');
          const canGroup = !!this._datasetDiagHasMultipleFolders?.(data);
          const imagesToolbarStructSig = JSON.stringify([this._shellLocale, source.key, hasRegImages, canGroup]);
          currentImagesScrollKey = JSON.stringify([
            source.key, data.run_id || this.datasetDiagRunId, this.datasetDiagMinCount,
            this.datasetDiagPreset, gfKey, this.datasetDiagSearch, effectiveRegMode,
            this.datasetDiagSort, this.datasetDiagViewMode, !!this.datasetDiagGroupByFolder,
          ]);
          const imagesNoLimitSig = JSON.stringify([
            this._shellLocale, dataSig, this.datasetDiagPreset, gfKey,
            this.datasetDiagSearch, effectiveRegMode, this.datasetDiagSort,
            this.datasetDiagViewMode, !!this.datasetDiagGroupByFolder, collapsedFoldersKey, source.key,
          ]);
          const imagesSig = this._ddComputeImagesSig
            ? this._ddComputeImagesSig(dataSig, source.key, gfKey)
            : JSON.stringify([
              this._shellLocale, dataSig, this.datasetDiagPreset, gfKey,
              this.datasetDiagSearch, effectiveRegMode, this.datasetDiagSort,
              this.datasetDiagViewMode, !!this.datasetDiagGroupByFolder, collapsedFoldersKey,
              this.datasetDiagDisplayLimit, source.key,
            ]);
          if (imagesSlot && panel._ddImagesSig !== imagesSig) {
            const hadPrevImages = !!panel._ddImagesSig;
            const prevLimit = panel._ddLastImagesLimit;
            const nextLimit = this.datasetDiagDisplayLimit || 120;
            const isPaginationOnly = panel._ddLastImagesDataSig === dataSig
              && panel._ddImagesNoLimitSig === imagesNoLimitSig
              && prevLimit !== undefined && nextLimit > prevLimit;
            const isDataPoll = panel._ddLastImagesDataSig !== undefined && panel._ddLastImagesDataSig !== dataSig;
            const searchChanged = panel._ddRenderedSearch !== this.datasetDiagSearch;
            const toolbarEl = imagesSlot.querySelector?.('[data-dd-images-toolbar]');
            const bodyEl = imagesSlot.querySelector?.('[data-dd-images-body]');
            const canPatchSplit = Boolean(
              toolbarEl && bodyEl && panel._ddImagesToolbarStructSig === imagesToolbarStructSig
              && typeof this._patchDatasetDiagImagesToolbar === 'function'
              && typeof this._renderDatasetDiagImagesBodyHtml === 'function',
            );
            resetImagesScroll = Boolean(panel._ddImagesScrollKey && panel._ddImagesScrollKey !== currentImagesScrollKey);
            Object.assign(panel, {
              _ddImagesSig: imagesSig, _ddImagesNoLimitSig: imagesNoLimitSig,
              _ddImagesToolbarStructSig: imagesToolbarStructSig, _ddImagesScrollKey: currentImagesScrollKey,
              _ddLastImagesLimit: nextLimit, _ddLastImagesDataSig: dataSig,
              _ddRenderedSearch: this.datasetDiagSearch,
            });
            const shouldEnter = hadPrevImages && !switchedView && !isPaginationOnly && !isDataPoll;
            if (canPatchSplit) {
              const handledPagination = isPaginationOnly && typeof this._appendDatasetDiagImagesPage === 'function'
                && this._appendDatasetDiagImagesPage(bodyEl, t, data, prevLimit) !== false;
              if (!handledPagination) {
                this._patchDatasetDiagImagesToolbar(toolbarEl, t, data);
                const input = toolbarEl.querySelector?.('.ui-search input');
                if (input && searchChanged && document.activeElement !== input && input.value !== this.datasetDiagSearch) {
                  input.value = this.datasetDiagSearch;
                }
                const patchedInPlace = isDataPoll && typeof this._patchDatasetDiagImagesInPlace === 'function'
                  && this._patchDatasetDiagImagesInPlace(bodyEl, t, data) === true;
                if (!patchedInPlace) {
                  captureScroll();
                  this._clearDatasetDiagImagesMarquee?.(bodyEl);
                  const activeBodyId = (document.activeElement && bodyEl.contains(document.activeElement)) ? document.activeElement.id : '';
                  bodyEl.innerHTML = this._renderDatasetDiagImagesBodyHtml(t, data);
                  if (shouldEnter) bodyEl.classList?.add?.('m-dd-content-enter');
                  const target = activeBodyId ? document.getElementById(activeBodyId) : null;
                  if (target && !target.disabled) target.focus({ preventScroll: true });
                }
              }
            } else {
              captureScroll();
              this._replaceHtmlPreservingSearch(imagesSlot, this._renderDatasetDiagImagesCard(t, data), this.datasetDiagSearch, {
                syncValue: searchChanged,
                onBeforeReplace: () => this._clearDatasetDiagImagesMarquee?.(imagesSlot.querySelector?.('[data-dd-images-body]')),
              });
              if (shouldEnter) imagesSlot.querySelector?.('[data-dd-images-body]')?.classList?.add?.('m-dd-content-enter');
            }
          }
        } else {
          const analysisStructSig = JSON.stringify([this._shellLocale, source.key, data.run_id || '', this.datasetDiagError]);
          const analysisSig = JSON.stringify([
            analysisStructSig, dataSig, this.datasetDiagPreset || 'all', gfKey, hasFilter, filteredLen, effectiveRegMode,
          ]);
          if (analysisSlot && panel._ddAnalysisSig !== analysisSig) {
            const canPatchAnalysis = !!analysisSlot.querySelector?.('[data-dd-analysis]')
              && panel._ddAnalysisStructSig === analysisStructSig
              && typeof this._patchDatasetDiagDashboard === 'function';
            analysisAnimated = !!(panel._ddLastDataSig && panel._ddLastDataSig !== dataSig)
              && (!this.selectedRunDir || (this._datasetDiagUpdatedIds?.size > 0));
            analysisTouched = true;
            panel._ddAnalysisSig = analysisSig;
            panel._ddAnalysisStructSig = analysisStructSig;
            if (canPatchAnalysis) {
              this._patchDatasetDiagDashboard(analysisSlot, t, data, analysisAnimated);
            } else {
              captureScroll();
              const activeAnalysisId = (document.activeElement && analysisSlot.contains(document.activeElement)) ? document.activeElement.id : '';
              this._pauseDatasetDiagCharts(panel);
              analysisSlot.innerHTML = this._renderDatasetDiagAnalysisCard(t, data);
              const target = activeAnalysisId ? document.getElementById(activeAnalysisId) : null;
              if (target && !target.disabled) target.focus({ preventScroll: true });
            }
          }
        }

        panel._ddLastDataSig = dataSig;
        const restoredImagesScroll = (view === 'images' && panel._ddSavedImagesScroll
          && panel._ddSavedImagesScroll.scrollKey === currentImagesScrollKey && !resetImagesScroll)
          ? panel._ddSavedImagesScroll : null;
        if (view === 'images') panel._ddSavedImagesScroll = null;
        const nextImagesBody = imagesSlot?.querySelector?.('[data-dd-images-body]');
        if (didRebuildDom && savedScroll !== null) {
          panel.scrollTop = savedScroll.panelTop;
          if (analysisSlot && (savedScroll.analysisTop || 'scrollTop' in analysisSlot)) analysisSlot.scrollTop = savedScroll.analysisTop;
          if (nextImagesBody && (resetImagesScroll || restoredImagesScroll || savedScroll.imagesTop || savedScroll.imagesLeft || 'scrollTop' in nextImagesBody)) {
            nextImagesBody.scrollTop = resetImagesScroll ? 0 : (restoredImagesScroll ? restoredImagesScroll.top : savedScroll.imagesTop);
            nextImagesBody.scrollLeft = resetImagesScroll ? 0 : (restoredImagesScroll ? restoredImagesScroll.left : savedScroll.imagesLeft);
          }
        } else if (nextImagesBody && (resetImagesScroll || restoredImagesScroll)) {
          nextImagesBody.scrollTop = resetImagesScroll ? 0 : restoredImagesScroll.top;
          nextImagesBody.scrollLeft = resetImagesScroll ? 0 : restoredImagesScroll.left;
        }
        if (view === 'images' && nextImagesBody) {
          const syncImagesScrolled = () => {
            const imagesRoot = nextImagesBody.closest?.('.m-dd-images') || imagesSlot?.querySelector?.('.m-dd-images');
            imagesRoot?.classList?.toggle?.('is-scrolled', (nextImagesBody.scrollTop || 0) > 1);
          };
          if (!nextImagesBody._ddScrollBound && typeof nextImagesBody.addEventListener === 'function') {
            nextImagesBody._ddScrollBound = true;
            nextImagesBody.addEventListener('scroll', syncImagesScrolled, { passive: true });
          }
          this._bindDatasetDiagImagesBodyEvents?.(nextImagesBody);
          syncImagesScrolled();
        }
        if (view === 'overview') {
          this._bindDatasetDiagCharts(panel);
          const hover = this._datasetDiagHoverPreview;
          const hoverSig = hover ? [hover.kind, hover.preset || '', hover.dim || '', hover.key || '', hover.imageId || ''].join(':') : '';
          const scatterFilterSig = JSON.stringify([dataSig, this.datasetDiagPreset || 'all', gfKey, hasFilter, hoverSig, effectiveRegMode]);
          const scatterWrap = analysisSlot?.querySelector?.('[data-dd-hero-wrap][data-mode="quadrant"]')
            || analysisSlot?.querySelector?.('[data-dd-hero-wrap]');
          const scatterAnimating = Boolean(scatterWrap?._ddZoomAnimRaf || scatterWrap?._ddDotChoreoRaf);
          if (!scatterAnimating && (analysisTouched || switchedView || tabChanged || panel._ddScatterFilterSig !== scatterFilterSig)) {
            panel._ddScatterFilterSig = scatterFilterSig;
            this._syncDatasetDiagScatterFilter?.(panel, { skipReorder: !!analysisAnimated });
          }
        }
      },

      _releaseDatasetDiagImagesSlot(panel) {
        if (!panel) return;
        const imagesSlot = panel.querySelector?.('[data-dd-shell="1"]')?.querySelector?.('[data-dd-slot="images"]');
        const imagesBody = imagesSlot?.querySelector?.('[data-dd-images-body]');
        if (imagesBody) this._clearDatasetDiagImagesMarquee?.(imagesBody);
        if (imagesSlot && imagesSlot.innerHTML) {
          if (imagesBody) {
            panel._ddSavedImagesScroll = {
              top: imagesBody.scrollTop || 0,
              left: imagesBody.scrollLeft || 0,
              scrollKey: panel._ddImagesScrollKey || '',
            };
          }
          imagesSlot.innerHTML = '';
        }
        Object.assign(panel, {
          _ddImagesSig: '', _ddImagesNoLimitSig: '', _ddImagesToolbarStructSig: '',
          _ddLastImagesLimit: undefined, _ddLastImagesDataSig: undefined, _ddRenderedSearch: '',
        });
      },

      _disconnectDatasetDiagUI() {
        const panel = document.querySelector?.('.m-tab-panel[data-tab="dataset"]');
        this._pauseDatasetDiagCharts?.(panel);
        this._clearDatasetDiagImagesMarquee?.(panel?.querySelector?.('[data-dd-images-body]'));
        this._releaseDatasetDiagImagesSlot?.(panel);
        const modal = document.getElementById('datasetDiagModalRight');
        if (modal) {
          (modal._ddModalROs || []).forEach(observer => observer.disconnect());
          modal._ddModalROs = [];
          modal._ddBindCtrl?.abort?.();
          modal._ddBindCtrl = null;
          delete modal._ddChartInput;
        }
      },
    },
    {
      datasetDiagnosticsFormatMixin: window.datasetDiagnosticsFormatMixin,
      datasetDiagnosticsScatterMixin: window.datasetDiagnosticsScatterMixin,
      datasetDiagnosticsTimestepMixin: window.datasetDiagnosticsTimestepMixin,
      datasetDiagnosticsModalMixin: window.datasetDiagnosticsModalMixin,
    },
  );
})();
