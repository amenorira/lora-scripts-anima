/* 训练集诊断散点图交互绑定、缩放平移计算与 SVG 引用管理；由 dataset-diagnostics/scatter.js 聚合。 */
(() => {
  window.datasetDiagnosticsScatterBindMixin = {
    _ddSyncActiveDotState(wrap) {
      this._datasetDiagActiveDotId = wrap?._ddActiveDot?.image_id || '';
      this._datasetDiagPinnedDotId = wrap?._ddPinnedDot?.image_id || '';
    },

    _ddComputePannedScatterZoom(startZoom, autoBounds, dxPx, dyPx, plotW, plotH, isEarly = false) {
      if (!startZoom || !Number.isFinite(startZoom.xMin) || !Number.isFinite(startZoom.xMax) || !(plotW > 0)) {
        return null;
      }
      const shiftAxis = (sMin, sMax, bMin, bMax, delta) => {
        const span = sMax - sMin;
        if (!(span > 0)) return null;
        let min = sMin + delta;
        if (Number.isFinite(bMin) && Number.isFinite(bMax)) {
          const lo = Math.min(bMin, sMin);
          const hi = Math.max(bMax, sMax);
          min = (hi - lo <= span + 1e-12) ? sMin : Math.max(lo, Math.min(hi - span, min));
        }
        return [min, min + span];
      };
      const nextX = shiftAxis(
        startZoom.xMin, startZoom.xMax,
        autoBounds?.xMin, autoBounds?.xMax,
        -(dxPx / plotW) * (startZoom.xMax - startZoom.xMin)
      );
      if (!nextX) return null;
      const next = { xMin: nextX[0], xMax: nextX[1] };
      if (!isEarly && Number.isFinite(startZoom.yMin) && Number.isFinite(startZoom.yMax) && plotH > 0) {
        const nextY = shiftAxis(
          startZoom.yMin, startZoom.yMax,
          autoBounds?.yMin, autoBounds?.yMax,
          (dyPx / plotH) * (startZoom.yMax - startZoom.yMin)
        );
        if (nextY) {
          next.yMin = nextY[0];
          next.yMax = nextY[1];
        }
      }
      return next;
    },

    _ddComputeWheeledScatterZoom(st, currentZoom, autoBounds, camera, px, py, deltaY, deltaMode = 0, isEarly = false) {
      if (!st || st.kind !== 'scatter' || typeof st.fromX !== 'function'
        || !autoBounds || !Number.isFinite(autoBounds.xMin) || !Number.isFinite(autoBounds.xMax)
        || !deltaY) {
        return undefined;
      }
      const rawDelta = deltaMode === 1 ? deltaY * 32 : (deltaMode === 2 ? deltaY * 300 : deltaY);
      const clamped = Math.max(-240, Math.min(240, rawDelta));
      const scaleFactor = Math.exp(clamped * 0.0024);
      if (!currentZoom && scaleFactor >= 1) return undefined;

      const cx = Math.max(st.padL, Math.min(st.padL + st.plotW, px));
      const cy = Math.max(st.padT, Math.min(st.padT + st.plotH, py));
      const fx = st.plotW > 0 ? (cx - st.padL) / st.plotW : 0.5;
      const fy = st.plotH > 0 ? (st.padT + st.plotH - cy) / st.plotH : 0.5;

      const zoomAxis = (curMin, curMax, autoMin, autoMax, anchor, frac, minSpan, compressed, pxCoord, pxStart, pxSpan, fromFn) => {
        const autoSpan = autoMax - autoMin;
        if (!(autoSpan > 0)) return { min: autoMin, max: autoMax, atFull: true };
        let baseSpan;
        if (!currentZoom && compressed && typeof fromFn === 'function') {
          const d = Math.max(4, Math.min(20, pxSpan * 0.04));
          const pLo = Math.max(pxStart, pxCoord - d);
          const pHi = Math.min(pxStart + pxSpan, pxCoord + d);
          const localSpan = Math.abs(fromFn(pHi) - fromFn(pLo)) * (pxSpan / Math.max(1, pHi - pLo));
          baseSpan = Math.min(autoSpan, Math.max(minSpan, localSpan));
        } else {
          baseSpan = curMax - curMin;
        }
        const effMinSpan = Math.min(minSpan, autoSpan);
        const nextSpan = Math.max(effMinSpan, Math.min(autoSpan, baseSpan * scaleFactor));
        const rawMin = anchor - frac * nextSpan;
        const min = Math.max(autoMin, Math.min(autoMax - nextSpan, rawMin));
        return { min, max: min + nextSpan, atFull: scaleFactor > 1 && nextSpan >= autoSpan * 0.995 };
      };

      const curXMin = currentZoom ? currentZoom.xMin : autoBounds.xMin;
      const curXMax = currentZoom ? currentZoom.xMax : autoBounds.xMax;
      const xRes = zoomAxis(
        curXMin, curXMax, autoBounds.xMin, autoBounds.xMax,
        st.fromX(cx), fx, 0.001, !!(!currentZoom && camera?.symW_X > 0),
        cx, st.padL, st.plotW, st.fromX
      );
      if (isEarly || typeof st.fromY !== 'function' || !Number.isFinite(autoBounds.yMin) || !Number.isFinite(autoBounds.yMax)) {
        return xRes.atFull ? null : { xMin: xRes.min, xMax: xRes.max };
      }

      const curYMin = (currentZoom && Number.isFinite(currentZoom.yMin)) ? currentZoom.yMin : autoBounds.yMin;
      const curYMax = (currentZoom && Number.isFinite(currentZoom.yMax)) ? currentZoom.yMax : autoBounds.yMax;
      const yRes = zoomAxis(
        curYMin, curYMax, autoBounds.yMin, autoBounds.yMax,
        st.fromY(cy), fy, 0.0005, !!(!currentZoom && camera?.symW_Y > 0),
        cy, st.padT, st.plotH, st.fromY
      );
      if (xRes.atFull && yRes.atFull) return null;
      return { xMin: xRes.min, xMax: xRes.max, yMin: yRes.min, yMax: yRes.max };
    },

    _ddShouldKeepOverviewSelection(target) {
      const el = target?.nodeType === 1 ? target : target?.parentElement;
      if (!el) return false;
      if ('isConnected' in el && !el.isConnected) return true;
      return Boolean(el.closest?.(
        '.m-dd-status-row, .m-dd-status-seg, .m-dd-head-meta, .m-dd-flat-group-row.is-clickable, .m-dd-notable-btn, '
        + '.m-dd-group-dim-toggle, .m-dd-group-sort-btn, .m-dd-group-fold-btn, '
        + '.m-dd-scatter-filter-pill, .m-dd-zoom-reset-btn, .m-dd-zone-toggle, .m-dd-row-jump, '
        + '.m-dd-jump-btn, .m-dd-topbar, .m-dd-preview-pop, .preview-select-menu, '
        + '.anima-select-menu, [role="listbox"], [data-mode="quadrant"] [data-dd-hero-stage], dialog'
      ));
    },

    _bindDatasetDiagCharts(panel) {
      if (!panel || panel.hidden || panel._ddHeroRO) return;
      const wraps = Array.from(panel?.querySelectorAll?.('[data-dd-hero-wrap]') || []);
      if (!wraps.length) return;
      const cleanups = [];

      const unpinScopePop = () => {
        const host = panel.querySelector?.('[data-dd-head-scope].is-pinned');
        if (!host) return false;
        host.classList?.remove?.('is-pinned');
        host.querySelector?.('[data-dd-scope-pill]')?.setAttribute?.('aria-expanded', 'false');
        return true;
      };

      if (typeof panel.addEventListener === 'function') {
        const onPanelClick = event => {
          const pill = event.target?.closest?.('[data-dd-scope-pill]');
          if (!pill) return;
          const host = pill.closest?.('[data-dd-head-scope]');
          if (!host) return;
          const pinned = !(host.classList?.contains?.('is-pinned'));
          host.classList?.toggle?.('is-pinned', pinned);
          pill.setAttribute?.('aria-expanded', String(pinned));
        };
        panel.addEventListener('click', onPanelClick);
        cleanups.push(() => panel.removeEventListener?.('click', onPanelClick));
      }

      const sideScroll = panel.querySelector?.('[data-dd-side-scroll]');
      if (sideScroll) {
        const onSideScroll = () => {
          this._datasetDiagSideScrollingUntil = Date.now() + 180;
          if (this._datasetDiagHoverPreview) this.clearDatasetDiagPreview?.();
        };
        sideScroll.addEventListener('scroll', onSideScroll, { passive: true });
        cleanups.push(() => sideScroll.removeEventListener('scroll', onSideScroll));
      }

      wraps.forEach(wrap => {
        const stage = wrap.querySelector('[data-dd-hero-stage]');
        const svg = wrap.querySelector('[data-dd-hero-svg]');
        if (!stage || !svg) return;

        const clearHover = () => {
          const hadZone = !!wrap._ddHoverZone;
          wrap._ddHoverZone = null;
          wrap._ddHoverState = null;
          if (wrap._ddHoverFrame) cancelAnimationFrame(wrap._ddHoverFrame);
          wrap._ddHoverFrame = 0;
          stage.classList.remove('has-zone-hover');
          this._clearDatasetDiagHeroHover(wrap);
          if (hadZone) this._syncDatasetDiagStatusHighlight?.(panel);
        };

        const locate = (event, clampToPlot = false) => {
          const st = wrap._ddChartState;
          if (!st) return;
          const matrix = svg.getScreenCTM?.();
          const rect = matrix ? null : stage.getBoundingClientRect();
          if (!matrix && !rect.width) return;
          let { x, y } = matrix
            ? new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse())
            : { x: event.clientX - rect.left, y: event.clientY - rect.top };
          if (clampToPlot) {
            x = Math.max(st.padL, Math.min(st.padL + st.plotW, x));
            y = Math.max(st.padT, Math.min(st.padT + st.plotH, y));
            return { x, y };
          }
          if (x < st.padL - 10 || x > st.padL + st.plotW + 10 || y < st.padT - 10 || y > st.padT + st.plotH + 10) return;
          return { x, y };
        };

        if (!wrap._ddBound) {
          wrap._ddBound = true;
          const applyPanEvent = (pan, event) => {
            if (!pan || !event) return;
            const dxPx = (event.clientX ?? pan.clientX0) - pan.clientX0;
            const dyPx = (event.clientY ?? pan.clientY0) - pan.clientY0;
            const next = this._ddComputePannedScatterZoom?.(
              pan.startZoom, wrap._ddAutoBounds, dxPx, dyPx, pan.plotW, pan.plotH, pan.isEarly
            );
            if (next) this.setDatasetDiagScatterZoom?.(next, { animate: false });
          };

          const finishPan = (event, commit) => {
            const pan = wrap._ddPan;
            if (!pan) return;
            if (pan.rafId && typeof globalThis.cancelAnimationFrame === 'function') {
              globalThis.cancelAnimationFrame(pan.rafId);
            }
            pan.rafId = 0;
            if (pan.active && commit && (event || pan.lastEvent)) {
              applyPanEvent(pan, event || pan.lastEvent);
            }
            const wasEarlyPan = Boolean(pan.active && commit && pan.isEarly);
            const pendingRefresh = Boolean(pan.active && wrap._ddPendingDataRefresh);
            pan.lastEvent = null;
            wrap._ddPan = null;
            wrap._ddAnimGeom = null;
            stage.classList?.remove?.('is-panning');
            try {
              if (event?.pointerId != null && stage.hasPointerCapture?.(event.pointerId)) {
                stage.releasePointerCapture(event.pointerId);
              }
            } catch (_) {}
            if (!pan.active) return;
            if (pendingRefresh) {
              wrap._ddPendingDataRefresh = false;
              this._renderDatasetDiagHeroSvg(wrap, stage, svg, { animate: true });
              this._syncDatasetDiagScatterFilter?.(wrap, { skipReorder: true, skipPopReposition: true });
            } else if (wasEarlyPan) {
              this._ddReflowEarlyBeeswarm?.(wrap, svg);
            }
            if (wrap._ddPinnedDot) {
              this._ddSettlePinnedPopAfterViewportChange?.(wrap);
            }
            const until = Date.now() + 80;
            wrap._ddSuppressClickUntil = until;
            this._datasetDiagSuppressDeselectUntil = until;
          };

          stage.addEventListener('pointerdown', event => {
            if (event.button !== 0 || event.isPrimary === false) return;
            if (event.target?.closest?.('[data-dd-zoom-reset]')) return;
            const st = wrap._ddChartState;
            const pos = st?.kind === 'scatter' ? locate(event, false) : null;
            if (pos && wrap.dataset.mode === 'quadrant') {
              const hit = this._ddHitTestScatterDot(st, pos.x, pos.y, wrap._ddLiveDotCoords);
              wrap._ddPressDotId = hit?.image_id || '';
              wrap._ddPressXY = { x: event.clientX, y: event.clientY };
            } else {
              wrap._ddPressDotId = '';
              wrap._ddPressXY = null;
            }
            if (!this.datasetDiagScatterZoom) return;
            if (!st || st.kind !== 'scatter' || !pos) return;
            wrap._ddPan = {
              pointerId: event.pointerId,
              clientX0: event.clientX,
              clientY0: event.clientY,
              startZoom: { ...this.datasetDiagScatterZoom },
              plotW: st.plotW,
              plotH: st.plotH,
              isEarly: svg.getAttribute?.('data-dd-svg-kind') === 'early',
              active: false,
              rafId: 0,
              lastEvent: null,
            };
          });

          stage.addEventListener('pointermove', event => {
            const pan = wrap._ddPan;
            if (pan && event.pointerId === pan.pointerId) {
              if (typeof event.buttons === 'number' && (event.buttons & 1) === 0) {
                finishPan(event, true);
                return;
              }
              const cx = event.clientX ?? pan.clientX0;
              const cy = event.clientY ?? pan.clientY0;
              if (!pan.active && Math.hypot(cx - pan.clientX0, cy - pan.clientY0) >= 4) {
                pan.active = true;
                if (wrap._ddWheelRaf && typeof globalThis.cancelAnimationFrame === 'function') {
                  globalThis.cancelAnimationFrame(wrap._ddWheelRaf);
                }
                wrap._ddWheelRaf = 0;
                wrap._ddWheelQueue = null;
                if (!wrap._ddPinnedDot) clearHover();
                this._ddStopScatterDotChoreo?.(wrap, svg);
                const wasAnim = Boolean(wrap._ddZoomAnimRaf || typeof wrap._ddCurrentCamEval === 'function');
                const stoppedCam = this._ddStopScatterCameraAnim?.(wrap, svg);
                if (wasAnim && stoppedCam && this.datasetDiagScatterZoom
                  && Number.isFinite(stoppedCam.xMin) && Number.isFinite(stoppedCam.xMax)) {
                  if (pan.isEarly) {
                    const liveZoom = { xMin: stoppedCam.xMin, xMax: stoppedCam.xMax };
                    pan.startZoom = liveZoom;
                    this.datasetDiagScatterZoom = { ...liveZoom };
                  } else if (Number.isFinite(stoppedCam.yMin) && Number.isFinite(stoppedCam.yMax)) {
                    const liveZoom = {
                      xMin: stoppedCam.xMin,
                      xMax: stoppedCam.xMax,
                      yMin: stoppedCam.yMin,
                      yMax: stoppedCam.yMax,
                    };
                    pan.startZoom = liveZoom;
                    this.datasetDiagScatterZoom = { ...liveZoom };
                  }
                }
                if (wrap._ddPinnedDot) {
                  const pop = wrap.querySelector?.('[data-dd-preview-pop]');
                  wrap._ddAnimGeom = this._ddCaptureAnimGeom(svg, pop);
                } else {
                  wrap._ddAnimGeom = null;
                }
                stage.classList?.add?.('is-panning');
                try { stage.setPointerCapture?.(event.pointerId); } catch (_) {}
              }
              if (pan.active) {
                pan.lastEvent = event;
                if (typeof globalThis.requestAnimationFrame === 'function') {
                  if (!pan.rafId) {
                    pan.rafId = globalThis.requestAnimationFrame(() => {
                      pan.rafId = 0;
                      if (wrap._ddPan === pan && pan.lastEvent) {
                        const ev = pan.lastEvent;
                        pan.lastEvent = null;
                        applyPanEvent(pan, ev);
                      }
                    });
                  }
                } else {
                  pan.lastEvent = null;
                  applyPanEvent(pan, event);
                }
              }
              return;
            }
            wrap._ddHoverState = event;
            if (wrap._ddHoverFrame) return;
            wrap._ddHoverFrame = requestAnimationFrame(() => {
              wrap._ddHoverFrame = 0;
              if (wrap._ddPan?.active) return;
              const position = wrap._ddHoverState && locate(wrap._ddHoverState);
              if (position) this._updateDatasetDiagHeroHover(wrap, position.x, position.y);
              else clearHover();
            });
          });

          const onLeave = event => {
            if (wrap._ddPan?.active) return;
            wrap._ddPan = null;
            if (wrap._ddPinnedDot) return;
            const related = event.relatedTarget;
            if (related && wrap.querySelector('[data-dd-preview-pop]')?.contains(related)) return;
            clearHover();
          };
          stage.addEventListener('pointerup', event => {
            if (wrap._ddPan && event?.pointerId === wrap._ddPan.pointerId) {
              finishPan(event, true);
            }
          });
          stage.addEventListener('pointerleave', onLeave);
          stage.addEventListener('pointercancel', event => {
            wrap._ddPressDotId = '';
            wrap._ddPressXY = null;
            finishPan(event, false);
            if (!wrap._ddPinnedDot) clearHover();
          });

          stage.addEventListener('wheel', event => {
            if (wrap.dataset.mode !== 'quadrant') return;
            const st = wrap._ddChartState;
            if (!st || st.kind !== 'scatter') return;
            if (!event.deltaY || Math.abs(event.deltaX || 0) > Math.abs(event.deltaY)) return;
            const pos = locate(event, false);
            if (!pos) return;
            if (!this.datasetDiagScatterZoom && !wrap._ddWheelQueue?.length && event.deltaY > 0) return;
            event.preventDefault?.();
            const isEarly = svg.getAttribute?.('data-dd-svg-kind') === 'early';
            if (!wrap._ddWheelQueue) wrap._ddWheelQueue = [];
            wrap._ddWheelQueue.push({
              px: pos.x,
              py: pos.y,
              deltaY: event.deltaY,
              deltaMode: event.deltaMode || 0,
              isEarly,
            });
            const flushWheel = () => {
              const queue = wrap._ddWheelQueue;
              wrap._ddWheelQueue = null;
              if (!queue || !queue.length) return;
              const curSt = wrap._ddChartState;
              if (!curSt || curSt.kind !== 'scatter') return;
              let nextZoom = this.datasetDiagScatterZoom;
              let camForWheel = wrap._ddTargetCamera || wrap._ddCamera;
              let changed = false;
              for (const ev of queue) {
                const stepSt = nextZoom
                  ? {
                      ...curSt,
                      fromX: px => nextZoom.xMin + (Math.max(0, Math.min(curSt.plotW, px - curSt.padL)) / Math.max(1, curSt.plotW)) * (nextZoom.xMax - nextZoom.xMin),
                      fromY: (!ev.isEarly && Number.isFinite(nextZoom.yMin) && Number.isFinite(nextZoom.yMax))
                        ? py => nextZoom.yMin + (Math.max(0, Math.min(curSt.plotH, curSt.padT + curSt.plotH - py)) / Math.max(1, curSt.plotH)) * (nextZoom.yMax - nextZoom.yMin)
                        : curSt.fromY,
                    }
                  : curSt;
                const candidate = this._ddComputeWheeledScatterZoom?.(
                  stepSt, nextZoom, wrap._ddAutoBounds, camForWheel,
                  ev.px, ev.py, ev.deltaY, ev.deltaMode, ev.isEarly
                );
                if (candidate !== undefined) {
                  changed = true;
                  nextZoom = candidate;
                  if (candidate) {
                    camForWheel = {
                      kind: camForWheel?.kind || (ev.isEarly ? 'early' : 'quadrant'),
                      xMin: candidate.xMin,
                      xMax: candidate.xMax,
                      symW_X: 0,
                      yMin: Number.isFinite(candidate.yMin) ? candidate.yMin : -1,
                      yMax: Number.isFinite(candidate.yMax) ? candidate.yMax : 1,
                      symW_Y: 0,
                    };
                  } else if (wrap._ddAutoBounds) {
                    const b = wrap._ddAutoBounds;
                    const dataBounds = wrap._ddDataBounds;
                    const xCfg = this._ddScatterAxisConfig('x');
                    const yCfg = this._ddScatterAxisConfig('y');
                    camForWheel = {
                      kind: camForWheel?.kind || (ev.isEarly ? 'early' : 'quadrant'),
                      xMin: b.xMin,
                      xMax: b.xMax,
                      symW_X: (dataBounds.xMax > xCfg.trigger || dataBounds.xMin < -xCfg.trigger) ? 1 : 0,
                      yMin: Number.isFinite(b.yMin) ? b.yMin : -1,
                      yMax: Number.isFinite(b.yMax) ? b.yMax : 1,
                      symW_Y: (!ev.isEarly && (dataBounds.yMax > yCfg.trigger || dataBounds.yMin < -yCfg.trigger)) ? 1 : 0,
                    };
                  }
                }
              }
              if (!changed) return;
              if (wrap._ddPan) finishPan(null, false);
              this._ddStopScatterDotChoreo?.(wrap, svg);
              if (!wrap._ddPinnedDot) clearHover();
              this.setDatasetDiagScatterZoom?.(nextZoom, { animate: true, durationMs: 150, cameraMode: 'wheel' });
            };
            if (typeof globalThis.requestAnimationFrame === 'function') {
              if (!wrap._ddWheelRaf) {
                wrap._ddWheelRaf = globalThis.requestAnimationFrame(() => {
                  wrap._ddWheelRaf = 0;
                  flushWheel();
                });
              }
            } else {
              flushWheel();
            }
          }, { passive: false });

          stage.addEventListener('click', event => {
            if (wrap._ddSuppressClickUntil && Date.now() < wrap._ddSuppressClickUntil) return;
            if (event.target?.closest?.('[data-dd-zoom-reset]')) return;
            if (wrap.dataset.mode !== 'quadrant') return;
            const st = wrap._ddChartState;
            const position = st?.kind === 'scatter' ? locate(event) : null;
            const pressId = wrap._ddPressDotId || '';
            const pressXY = wrap._ddPressXY;
            wrap._ddPressDotId = '';
            wrap._ddPressXY = null;
            if (position) {
              let dot = this._ddHitTestScatterDot(st, position.x, position.y, wrap._ddLiveDotCoords);
              if (!dot && pressId && (!pressXY || Math.hypot((event.clientX ?? pressXY.x) - pressXY.x, (event.clientY ?? pressXY.y) - pressXY.y) < 12)) {
                dot = st.coords?.find(pt => pt.image_id === pressId) || null;
              }
              if (dot?.image_id) {
                if (wrap._ddPinnedDot?.image_id === dot.image_id) {
                  this._unpinDatasetDiagScatterCard?.(wrap);
                } else {
                  this._pinDatasetDiagScatterCard?.(wrap, dot);
                }
                return;
              }
              const zone = this._ddHitTestScatterZone(st, position.x, position.y);
              if (zone?.preset) {
                this._unpinDatasetDiagScatterCard?.(wrap);
                clearHover();
                this.toggleDatasetDiagZonePreset(zone.preset);
                return;
              }
            }
            if (wrap._ddPinnedDot) {
              this._unpinDatasetDiagScatterCard?.(wrap);
              return;
            }
            if (this._datasetDiagHasActiveFilter?.()) {
              clearHover();
              this.resetDatasetDiagFilters();
            }
          });

          stage.addEventListener('dblclick', event => {
            if (wrap._ddSuppressClickUntil && Date.now() < wrap._ddSuppressClickUntil) return;
            if (!this.datasetDiagScatterZoom) return;
            if (event.target?.closest?.('[data-dd-zoom-reset]')) return;
            const st = wrap._ddChartState;
            if (!st || st.kind !== 'scatter' || !locate(event)) return;
            if (!wrap._ddPinnedDot) clearHover();
            this.resetDatasetDiagScatterZoom?.();
          });

          const pop = wrap.querySelector('[data-dd-preview-pop]');
          if (pop) {
            const img = pop.querySelector('img');
            img.addEventListener('load', () => {
              if (!wrap._ddPinnedDot) return;
              const ok = Boolean(img.getAttribute('src') && img.naturalWidth);
              img.parentElement.hidden = !ok;
              img.classList?.toggle?.('is-loaded', ok);
              pop.classList?.toggle?.('is-no-media', !ok);
              pop.hidden = false;
              if (wrap._ddPopAnchor) this._ddPositionDatasetDiagPopover(pop, wrap._ddPopAnchor, { wasHidden: false, keepPlacement: true });
            });
            img.addEventListener('error', () => {
              img.classList?.remove?.('is-loaded');
              img.parentElement.hidden = true;
              if (wrap._ddPinnedDot) {
                pop.classList?.add?.('is-no-media');
                pop.hidden = false;
                if (wrap._ddPopAnchor) this._ddPositionDatasetDiagPopover(pop, wrap._ddPopAnchor, { wasHidden: false, keepPlacement: true });
              }
            });
            pop.addEventListener?.('pointerenter', () => {
              wrap._ddPopHovered = true;
            });
            pop.addEventListener?.('pointerleave', () => {
              wrap._ddPopHovered = false;
              if (wrap._ddPinnedDot && wrap._ddPopRepositionPending) {
                wrap._ddPopRepositionPending = false;
                wrap._ddPopDetached = false;
                this._ddUpdatePinnedPopPosition?.(wrap);
                this._updateDatasetDiagPinTether?.(wrap);
              }
            });
            pop.addEventListener?.('click', event => {
              if (!wrap._ddPinnedDot?.image_id) return;
              const mediaHit = event.target?.closest?.('.m-dd-pop-media');
              if (mediaHit || !wrap._ddPinnedDot.thumb_url || pop.classList?.contains?.('is-no-media')) {
                event.stopPropagation?.();
                const id = wrap._ddPinnedDot.image_id;
                this._unpinDatasetDiagScatterCard?.(wrap);
                this.openDatasetDiagModal(id);
              }
            });
          }

          if (wrap.dataset.mode === 'timestep') {
            wrap.querySelectorAll('[data-dd-zone-col]').forEach(col => {
              const zKey = col.dataset.ddZoneCol;
              if (!zKey) return;
              col.addEventListener('pointerenter', () => {
                wrap.querySelectorAll('[data-dd-zone-col]').forEach(el => {
                  el.classList.toggle('is-zone-hover', el.dataset.ddZoneCol === zKey);
                });
              });
              col.addEventListener('pointerleave', () => {
                if (wrap._ddActiveBar) return;
                col.classList.remove('is-zone-hover');
              });
            });
          }
        }

        let frame = 0;
        const render = () => {
          frame = 0;
          const nextWidth = Math.round(stage.clientWidth || 0);
          const nextHeight = Math.round(stage.clientHeight || 0);
          const dw = Math.abs(nextWidth - (wrap._ddMeasuredWidth || 0));
          const dh = Math.abs(nextHeight - (wrap._ddMeasuredHeight || 0));
          if (nextWidth > 120 && (dw >= 1 || (nextHeight > 80 && dh >= 1))) {
            wrap._ddMeasuredWidth = nextWidth;
            wrap._ddMeasuredHeight = nextHeight;
            if (!wrap._ddPinnedDot) clearHover();
            this._renderDatasetDiagHeroSvg(wrap, stage, svg);
          }
        };
        const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(() => {
          if (!frame) frame = requestAnimationFrame(render);
        });
        observer?.observe(stage);
        cleanups.push(() => {
          observer?.disconnect();
          if (frame) cancelAnimationFrame(frame);
          if (wrap._ddPan?.rafId && typeof globalThis.cancelAnimationFrame === 'function') {
            globalThis.cancelAnimationFrame(wrap._ddPan.rafId);
          }
          if (wrap._ddWheelRaf && typeof globalThis.cancelAnimationFrame === 'function') {
            globalThis.cancelAnimationFrame(wrap._ddWheelRaf);
          }
          wrap._ddWheelRaf = 0;
          wrap._ddWheelQueue = null;
          wrap._ddPan = null;
          wrap._ddAnimGeom = null;
          stage.classList?.remove?.('is-panning');
          this._ddStopTimestepMorphAnim?.(svg);
          this._ddStopScatterDotChoreo?.(wrap, svg, { skipResync: true });
          this._ddStopScatterCameraAnim?.(wrap, svg);
          this._unpinDatasetDiagScatterCard?.(wrap);
          clearHover();
        });
        render();
      });

      if (typeof document !== 'undefined') {
        const onDocClick = event => {
          if (event.defaultPrevented || (event.button != null && event.button !== 0)) return;
          if (this._datasetDiagSuppressDeselectUntil && Date.now() < this._datasetDiagSuppressDeselectUntil) return;
          if ((this.currentRoute && this.currentRoute !== 'monitor-dashboard') || this.monitorTab !== 'dataset') return;
          if (this._ddActiveSubTab?.(this.datasetDiagData) !== 'overview') return;
          if (!event.target?.closest?.('[data-dd-head-scope]')) unpinScopePop();
          const quadWrap = document.querySelector?.('.m-tab-panel[data-tab="dataset"] [data-dd-hero-wrap][data-mode="quadrant"]');
          if (quadWrap?._ddPinnedDot && !event.target?.closest?.('.m-dd-preview-pop, [data-mode="quadrant"] [data-dd-hero-stage]')) {
            this._unpinDatasetDiagScatterCard?.(quadWrap);
          }
          if (!this._datasetDiagHasActiveFilter?.()) return;
          if (this.datasetDiagModalOpen || document.querySelector?.('dialog[open]')) return;
          if (this._ddShouldKeepOverviewSelection(event.target)) return;
          this.resetDatasetDiagFilters();
        };
        const onDocKeydown = event => {
          if (event.defaultPrevented || event.isComposing || event.key !== 'Escape') return;
          if ((this.currentRoute && this.currentRoute !== 'monitor-dashboard') || this.monitorTab !== 'dataset') return;
          if (this._ddActiveSubTab?.(this.datasetDiagData) !== 'overview') return;
          if (this.datasetDiagModalOpen || document.querySelector?.('dialog[open]')) return;
          if (document.querySelector?.('.preview-select-menu:not([inert]), .anima-select-menu:not([inert])')) return;
          if (event.target?.closest?.('input, textarea, select, [contenteditable]')) return;
          if (unpinScopePop()) {
            event.preventDefault();
            return;
          }
          const quadWrap = document.querySelector?.('.m-tab-panel[data-tab="dataset"] [data-dd-hero-wrap][data-mode="quadrant"]');
          if (quadWrap?._ddPinnedDot) {
            this._unpinDatasetDiagScatterCard?.(quadWrap);
            event.preventDefault();
            return;
          }
          if (!this._datasetDiagHasActiveFilter?.()) return;
          event.preventDefault();
          this.resetDatasetDiagFilters();
        };
        document.addEventListener('click', onDocClick);
        document.addEventListener('keydown', onDocKeydown);
        cleanups.push(() => {
          document.removeEventListener('click', onDocClick);
          document.removeEventListener('keydown', onDocKeydown);
        });
      }

      panel._ddHeroRO = {
        disconnect() {
          cleanups.forEach(fn => fn());
        },
      };
    },

    _ddResolveScatterHeight(stageHeight) {
      return stageHeight > 100 ? stageHeight - 4 : 440;
    },

    _ddSyncZoomUi(wrap, stageEl, hasZoom) {
      if (wrap && wrap._ddLastHasZoom === hasZoom) return;
      if (wrap) wrap._ddLastHasZoom = hasZoom;
      stageEl?.classList?.toggle?.('is-zoomed', hasZoom);
      const resetBtn = this._ddFindScatterResetBtn(wrap);
      if (resetBtn) {
        resetBtn.hidden = !hasZoom;
        this._ddSyncDashActionsVisibility(resetBtn.closest?.('[data-dd-dash-actions]'));
      }
    },

    _ddGetSvgRefs(svg, wrap) {
      if (wrap?._ddSvgRefs && wrap._ddSvgRefs.svg === svg) return wrap._ddSvgRefs;
      const zonesGroup = svg?.querySelector?.('[data-dd-zones]') || null;
      const axisOrigin = svg?.querySelector?.('[data-dd-axis-origin]') || null;
      const ch = svg?.querySelector?.('[data-dd-crosshair]') || null;
      const refs = {
        svg,
        dotsGroup: svg?.querySelector?.('.m-dd-dots') || null,
        gridGroup: svg?.querySelector?.('[data-dd-grid-lines]') || null,
        bandsGroup: svg?.querySelector?.('[data-dd-compressed-bands]') || null,
        zonesGroup,
        zoneAttEl: zonesGroup?.querySelector?.('[data-dd-zone-preset="attention"]') || null,
        zoneLrnEl: zonesGroup?.querySelector?.('[data-dd-zone-preset="learning"]') || null,
        axisXGroup: svg?.querySelector?.('[data-dd-axis-x-group]') || null,
        axisYGroup: svg?.querySelector?.('[data-dd-axis-y-group]') || null,
        axisXTicks: svg?.querySelector?.('[data-dd-axis-x-ticks]') || null,
        axisYTicks: svg?.querySelector?.('[data-dd-axis-y-ticks]') || null,
        axesGroup: svg?.querySelector?.('.m-chart-axes') || null,
        axisOrigin,
        originTextEl: axisOrigin?.querySelector?.('text') || null,
        labelsGroup: svg?.querySelector?.('.m-dd-quad-labels') || null,
        focusRing: svg?.querySelector?.('[data-dd-dot-focus]') || null,
        ch,
        chVx: ch?.querySelector?.('[data-dd-ch-x]') || null,
        chHy: ch?.querySelector?.('[data-dd-ch-y]') || null,
        tether: svg?.querySelector?.('[data-dd-pin-tether]') || null,
      };
      if (wrap) wrap._ddSvgRefs = refs;
      return refs;
    },

    _ddScanDotMaps(dotsGroup) {
      const dotMap = new Map();
      const ringMap = new Map();
      for (const child of Array.from(dotsGroup.children || [])) {
        const id = child.dataset?.ddImageId;
        if (!id) continue;
        if (child.classList?.contains?.('m-dd-dot')) dotMap.set(id, child);
        else if (child.classList?.contains?.('m-dd-dot-nan-ring')) ringMap.set(id, child);
      }
      return { dotMap, ringMap };
    },

    _ddBuildDotEntries(coords, dotMap, ringMap) {
      const entries = [];
      for (const d of coords) {
        const dotEl = dotMap.get(d.image_id) || null;
        const ringEl = ringMap.get(d.image_id) || null;
        if (dotEl || ringEl) {
          entries.push({
            id: d.image_id, x: d.mean_residual, y: d.slope,
            cy: d.cy, prevCy: d.prevCy ?? d.cy, nextCy: d.cy, dotEl, ringEl,
          });
        }
      }
      return entries;
    },

    _ddEnsureDotBindings(svg, wrap, dotsGroup, coords, isEarly = false, data = null) {
      if (!dotsGroup) return [];
      const cached = wrap?._ddDotBindings;
      const targetData = data !== null ? data : (wrap?._ddRenderedData || null);
      if (cached && cached.group === dotsGroup && cached.entries && cached.entries.length === coords.length
          && (!targetData || cached.data === targetData)) {
        if (isEarly) {
          for (let i = 0; i < coords.length; i++) {
            const e = cached.entries[i];
            const c = coords[i];
            if (e && c && e.id === c.image_id) {
              e.prevCy = c.prevCy ?? e.cy;
              e.nextCy = c.cy;
              e.cy = c.cy;
            }
          }
        }
        return cached.entries;
      }
      const { dotMap, ringMap } = (cached?.group === dotsGroup && cached.dotMap && cached.ringMap)
        ? cached
        : this._ddScanDotMaps(dotsGroup);
      const entries = this._ddBuildDotEntries(coords, dotMap, ringMap);
      if (wrap) wrap._ddDotBindings = { group: dotsGroup, dotMap, ringMap, entries, data: targetData };
      return entries;
    },

    _ddGetDotMaps(svg, wrap, dotsGroup) {
      if (!dotsGroup) return null;
      const cached = wrap?._ddDotBindings;
      if (cached && cached.group === dotsGroup && cached.dotMap && cached.ringMap) return cached;
      if (!dotsGroup.children?.length) return null;
      const { dotMap, ringMap } = this._ddScanDotMaps(dotsGroup);
      if (!dotMap.size && !ringMap.size) return null;
      const coords = wrap?._ddChartState?.coords;
      if (wrap && Array.isArray(coords)) {
        const entries = this._ddBuildDotEntries(coords, dotMap, ringMap);
        wrap._ddDotBindings = { group: dotsGroup, dotMap, ringMap, entries, data: wrap._ddRenderedData || null };
        return wrap._ddDotBindings;
      }
      return { group: dotsGroup, dotMap, ringMap };
    },

    _rerenderDatasetDiagScatter(opts = {}) {
      const panel = globalThis.document?.querySelector?.('.m-tab-panel[data-tab="dataset"]');
      const wrap = panel?.querySelector?.('[data-dd-hero-wrap][data-mode="quadrant"]')
        || panel?.querySelector?.('[data-dd-hero-wrap]');
      const stage = wrap?.querySelector?.('[data-dd-hero-stage]');
      const svg = wrap?.querySelector?.('[data-dd-hero-svg]');
      if (!wrap || !stage || !svg) return;
      if (!wrap._ddPinnedDot) this._clearDatasetDiagHeroHover?.(wrap);
      const renderOpts = { animate: !!opts.animate };
      if (opts.durationMs != null) renderOpts.durationMs = opts.durationMs;
      if (opts.cameraMode) renderOpts.cameraMode = opts.cameraMode;

      const data = this.datasetDiagData;
      if (wrap.dataset?.mode !== 'timestep' && data?.available) {
        const dataChanged = wrap._ddRenderedData !== data;
        if (dataChanged && wrap._ddPan?.active) {
          wrap._ddPendingDataRefresh = true;
          const panData = wrap._ddRenderedData;
          if (panData?.available) {
            const panKind = panData.summary?.has_slope ? 'quadrant' : 'early';
            const width = Math.max(260, Math.round(stage.clientWidth || 700));
            const stageHeight = Math.round(stage.clientHeight || 0);
            const height = this._ddResolveScatterHeight(stageHeight);
            if (this._ddCanReconcileSvg(svg, panKind, width, height, '.m-dd-dots') && wrap._ddAutoBounds) {
              const minCount = Number(panData.thresholds?.min_count || 3);
              const ptCache = panKind === 'quadrant' ? wrap._ddQuadPointCache : wrap._ddEarlyPointCache;
              const cacheOk = ptCache && ptCache.data === panData
                && (panKind !== 'quadrant' || ptCache.minCount === minCount)
                && ptCache.points?.length > 0;
              if (cacheOk) {
                this._ddUpdateScatterCamera(wrap, stage, svg, {
                  ...renderOpts,
                  kind: panKind,
                  width,
                  height,
                  stageHeight,
                  data: panData,
                  ptSet: ptCache,
                });
                return;
              }
            }
          }
          return;
        }
        const expectedKind = data.summary?.has_slope ? 'quadrant' : 'early';
        const width = Math.max(260, Math.round(stage.clientWidth || 700));
        const stageHeight = Math.round(stage.clientHeight || 0);
        const height = this._ddResolveScatterHeight(stageHeight);
        if (!dataChanged && this._ddCanReconcileSvg(svg, expectedKind, width, height, '.m-dd-dots') && wrap._ddAutoBounds) {
          const minCount = Number(data.thresholds?.min_count || 3);
          const ptCache = expectedKind === 'quadrant' ? wrap._ddQuadPointCache : wrap._ddEarlyPointCache;
          const cacheOk = ptCache && ptCache.data === data
            && (expectedKind !== 'quadrant' || ptCache.minCount === minCount)
            && ptCache.points?.length > 0;
          if (cacheOk) {
            this._ddUpdateScatterCamera(wrap, stage, svg, {
              ...renderOpts,
              kind: expectedKind,
              width,
              height,
              stageHeight,
              data,
              ptSet: ptCache,
            });
            return;
          }
        }
      }

      this._renderDatasetDiagHeroSvg(wrap, stage, svg, renderOpts);
    },

    _pauseDatasetDiagCharts(panel) {
      if (!panel?._ddHeroRO) return;
      panel._ddHeroRO.disconnect();
      panel._ddHeroRO = null;
    },

    _renderDatasetDiagHeroSvg(wrap, stage, svg, options = {}) {
      const data = this.datasetDiagData;
      if (!data || !data.available) return;
      const mode = wrap?.dataset?.mode === 'timestep' ? 'timestep' : 'quadrant';
      if (mode !== 'timestep' && wrap?._ddPan?.active && wrap._ddRenderedData && wrap._ddRenderedData !== data) {
        wrap._ddPendingDataRefresh = true;
        return;
      }
      if (wrap) wrap._ddPendingDataRefresh = false;
      if (wrap?._ddWheelRaf && typeof globalThis.cancelAnimationFrame === 'function') {
        globalThis.cancelAnimationFrame(wrap._ddWheelRaf);
      }
      if (wrap) {
        wrap._ddWheelRaf = 0;
        wrap._ddWheelQueue = null;
      }
      const t = k => this.tMonitor(k);
      const width = Math.max(260, Math.round(stage.clientWidth || 700));
      this._ddStopScatterDotChoreo?.(wrap, svg, { skipResync: true });
      const cameraWasMoving = !!wrap?._ddZoomAnimRaf;
      const interruptedCam = this._ddStopScatterCameraAnim?.(wrap, svg) || wrap?._ddCurrentCamera || wrap?._ddCamera || null;
      const wantMotion = !!(options.animate && (!this._monitorMotionAllowed || this._monitorMotionAllowed()));
      const renderOpts = {
        ...options,
        stageHeight: Math.round(stage.clientHeight || 0),
        prevCamera: interruptedCam ? { ...interruptedCam } : null,
        cameraWasMoving,
        wantMotion,
      };

      const nextKind = mode === 'quadrant' && !data.summary?.has_slope ? 'early' : mode;
      const modeChanged = wrap?._ddLastMode && wrap._ddLastMode !== nextKind;
      if (wrap) wrap._ddLastMode = nextKind;
      svg.classList.toggle('is-mode-enter', !!modeChanged);

      if (mode === 'timestep') {
        if (wantMotion && svg.classList && typeof svg.classList.add === 'function' && !svg.classList.contains?.('is-live-motion')) {
          svg.classList.add('is-live-motion');
          void svg.getBoundingClientRect?.();
        } else {
          svg.classList?.toggle?.('is-live-motion', wantMotion);
        }
        this._renderDatasetDiagTimestepSvg(wrap, svg, data, width, t, renderOpts);
        return;
      }
      if (options.cameraMode === 'wheel' || wrap?._ddPan?.active) {
        svg.classList?.toggle?.('is-live-motion', false);
      }
      if (data.summary?.has_slope) {
        this._renderDatasetDiagQuadrantSvg(wrap, svg, data, width, t, renderOpts);
      } else {
        this._renderDatasetDiagEarlySvg(wrap, svg, data, width, t, renderOpts);
      }
    },

    _ddCanReconcileSvg(svg, kind, width, height, expectedSelector) {
      return typeof svg?.querySelector === 'function'
        && typeof globalThis.document?.createElementNS === 'function'
        && svg.getAttribute?.('data-dd-svg-kind') === kind
        && Number(svg.getAttribute?.('data-dd-svg-width') || 0) === width
        && Number(svg.getAttribute?.('data-dd-svg-height') || 0) === height
        && !!svg.querySelector(expectedSelector);
    },

    _ddCaptureAnimGeom(svg, pop) {
      const svgRect = svg?.getBoundingClientRect?.() || null;
      const popSize = pop
        ? { width: pop.offsetWidth || 244, height: pop.offsetHeight || 256 }
        : null;
      return { svgRect, popSize };
    },

    _ddScatterUpdatePending() {
      if (typeof document === 'undefined' || this.datasetDiagSubTab !== 'overview') return null;
      const wrap = document.getElementById?.('monitorTabContent')
        ?.querySelector?.('[data-dd-hero-wrap][data-mode="quadrant"]');
      if (!wrap) return null;
      const svg = wrap.querySelector?.('[data-dd-hero-svg]');
      let capturePending = true;
      let dotToken;
      let cameraToken;
      let animations = [];
      return () => {
        if (wrap.isConnected === false) return false;
        // Panning defers this snapshot until pointer release. Capture its motion
        // after that render, rather than the camera animation from the drag.
        if (wrap._ddPendingDataRefresh) return true;
        if (capturePending) {
          capturePending = false;
          dotToken = wrap._ddDotChoreoToken;
          cameraToken = wrap._ddZoomAnimToken;
          // Ignore persistent status animations and later user-triggered zooms.
          animations = (svg?.getAnimations?.({ subtree: true }) || [])
            .filter(animation => Number.isFinite(animation.effect?.getComputedTiming?.().endTime));
        }
        return (wrap._ddDotChoreoToken === dotToken && Boolean(wrap._ddDotChoreoCommit || wrap._ddDotChoreoRaf || wrap._ddDotChoreoTimer))
          || (wrap._ddZoomAnimToken === cameraToken && Boolean(wrap._ddZoomAnimRaf))
          || animations.some(animation => animation.playState === 'running' || animation.pending);
      };
    },
  };
})();
