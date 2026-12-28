/* 训练集诊断散点编排动画、点位协调、筛选同步与命中测试；由 dataset-diagnostics/scatter.js 聚合。 */
(() => {
  const MAX_SCATTER_EFFECTS = 72;

  function _dotEffectPriority(status) {
    if (status === 'non_finite') return 2;
    if (status === 'attention') return 1;
    return 0;
  }

  window.datasetDiagnosticsScatterDotsMixin = {
    _ddStopScatterDotChoreo(wrap, svg, opts = null) {
      if (!wrap) return;
      wrap._ddDotChoreoToken = (wrap._ddDotChoreoToken || 0) + 1;
      if (wrap._ddDotChoreoRaf && typeof globalThis.cancelAnimationFrame === 'function') {
        globalThis.cancelAnimationFrame(wrap._ddDotChoreoRaf);
      }
      wrap._ddDotChoreoRaf = 0;
      if (wrap._ddDotChoreoTimer && typeof globalThis.clearTimeout === 'function') {
        globalThis.clearTimeout(wrap._ddDotChoreoTimer);
      }
      wrap._ddDotChoreoTimer = 0;
      wrap._ddLiveDotCoords = null;
      if (!wrap._ddZoomAnimRaf && !wrap._ddPan?.active) wrap._ddAnimGeom = null;
      svg?.classList?.remove?.('is-dot-choreo');
      const commit = wrap._ddDotChoreoCommit;
      wrap._ddDotChoreoCommit = null;
      if (typeof commit === 'function') {
        try { commit(); } catch (_) {}
        if (!opts?.skipResync) {
          this._syncDatasetDiagScatterFilter?.(wrap, { skipReorder: true, skipPopReposition: true });
        }
      } else {
        const trailsGroup = svg?.querySelector?.('.m-dd-trails');
        if (trailsGroup) trailsGroup.innerHTML = '';
      }
    },

    _ddBuildArrowGeometry(x1, y1, x2, y2, p = 1) {
      const dx = x2 - x1;
      const dy = y2 - y1;
      const dist = Math.hypot(dx, dy) || 1;
      const ux = dx / dist;
      const uy = dy / dist;
      const tipX = x1 + dx * p;
      const tipY = y1 + dy * p;
      const wingScale = p >= 0.18 ? 1 : (0.3 + 0.7 * (p / 0.18));
      const wingLen = 5.5 * wingScale;
      const cosA = 0.8829;
      const sinA = 0.4695;
      const bx = tipX - ux * wingLen * cosA;
      const by = tipY - uy * wingLen * cosA;
      const px = -uy * wingLen * sinA;
      const py = ux * wingLen * sinA;
      const headPath = `M ${(bx + px).toFixed(1)} ${(by + py).toFixed(1)} L ${tipX.toFixed(1)} ${tipY.toFixed(1)} L ${(bx - px).toFixed(1)} ${(by - py).toFixed(1)}`;
      return { x1, y1, tipX, tipY, headPath };
    },

    _ddCreateScatterArrowNode(trailsGroup, x1, y1, x2, y2, color, imageId) {
      const ns = 'http://www.w3.org/2000/svg';
      const g = globalThis.document.createElementNS(ns, 'g');
      g.setAttribute('class', 'm-dd-move-arrow');
      if (imageId) g.setAttribute('data-dd-image-id', imageId);
      const shaft = globalThis.document.createElementNS(ns, 'line');
      shaft.setAttribute('class', 'm-dd-dot-arrow-shaft');
      shaft.setAttribute('x1', x1.toFixed(1));
      shaft.setAttribute('y1', y1.toFixed(1));
      shaft.setAttribute('x2', x1.toFixed(1));
      shaft.setAttribute('y2', y1.toFixed(1));
      shaft.style.stroke = color;
      const head = globalThis.document.createElementNS(ns, 'path');
      head.setAttribute('class', 'm-dd-dot-arrow-head');
      head.style.stroke = color;
      g.appendChild?.(shaft);
      g.appendChild?.(head);
      trailsGroup.appendChild(g);
      return {
        g, shaft, head, x1, y1, x2, y2,
        update: (p, opacity) => {
          const geom = this._ddBuildArrowGeometry(x1, y1, x2, y2, p);
          shaft.setAttribute('x2', geom.tipX.toFixed(1));
          shaft.setAttribute('y2', geom.tipY.toFixed(1));
          head.setAttribute('d', geom.headPath);
          if (g.style) g.style.opacity = opacity.toFixed(3);
        },
        remove: () => g.remove?.(),
      };
    },

    _ddSpawnScatterTrails(trailsGroup, wrap, coords, options) {
      if (options?.scaleChanged) return;
      if (!trailsGroup || !options?.animate || !options?.pulseSeq || options.pulseSeq === wrap?._ddLastTrailSeq) return;
      if (!options.updatedIds?.size || (this._monitorMotionAllowed && !this._monitorMotionAllowed())) return;
      const prevMap = wrap?._ddPrevDotCoords;
      if (!prevMap || !prevMap.size) return;
      wrap._ddLastTrailSeq = options.pulseSeq;
      const candidates = [];
      for (const d of coords) {
        if (!options.updatedIds.has(d.image_id)) continue;
        const prev = prevMap.get(d.image_id);
        if (!prev) continue;
        const dist = Math.hypot(d.cx - prev.cx, d.cy - prev.cy);
        if (dist <= 8) continue;
        candidates.push({ d, prev, dist, prio: _dotEffectPriority(d.status) });
      }
      if (candidates.length > MAX_SCATTER_EFFECTS) {
        candidates.sort((a, b) => (b.prio - a.prio) || (b.dist - a.dist));
        candidates.length = MAX_SCATTER_EFFECTS;
      }
      for (const item of candidates) {
        const { d, prev } = item;
        const arrow = this._ddCreateScatterArrowNode(trailsGroup, prev.cx, prev.cy, d.cx, d.cy, d.fill, d.image_id);
        arrow.update(1, 0.78);
        setTimeout(() => arrow.remove(), 1100);
      }
    },

    _ddSpawnScatterPulses(pulsesGroup, wrap, coords, options) {
      if (!pulsesGroup || !options?.pulseSeq || options.pulseSeq === wrap?._ddLastPulseSeq) return;
      if (this._monitorMotionAllowed && !this._monitorMotionAllowed()) return;
      const newIds = options.newIds instanceof Set ? options.newIds : null;
      const targetIds = newIds || options.updatedIds;
      if (!targetIds?.size) return;
      wrap._ddLastPulseSeq = options.pulseSeq;
      const prevMap = wrap?._ddPrevDotCoords;
      const candidates = [];
      for (const d of coords) {
        if (!targetIds.has(d.image_id)) continue;
        const prev = prevMap?.get?.(d.image_id);
        const dist = prev ? Math.hypot(d.cx - prev.cx, d.cy - prev.cy) : Math.abs(Number(d.mean_residual) || 0);
        candidates.push({ d, prio: _dotEffectPriority(d.status), dist });
      }
      if (candidates.length > MAX_SCATTER_EFFECTS) {
        candidates.sort((a, b) => (b.prio - a.prio) || (b.dist - a.dist));
        candidates.length = MAX_SCATTER_EFFECTS;
      }
      const ns = 'http://www.w3.org/2000/svg';
      for (const { d } of candidates) {
        const ring = globalThis.document.createElementNS(ns, 'circle');
        ring.setAttribute('class', 'm-dd-dot-pulse');
        ring.setAttribute('data-dd-image-id', d.image_id);
        ring.setAttribute('cx', d.cx.toFixed(1));
        ring.setAttribute('cy', d.cy.toFixed(1));
        ring.setAttribute('r', (d.r + 1.5).toFixed(1));
        ring.style.stroke = d.fill;
        let removed = false;
        const cleanup = () => {
          if (removed) return;
          removed = true;
          ring.remove();
        };
        ring.addEventListener?.('animationend', cleanup, { once: true });
        setTimeout(cleanup, 1350);
        pulsesGroup.appendChild(ring);
      }
    },

    _ddStartScatterDotChoreo(svg, wrap, movingEntries, existingRings, dotsGroup, newIds, liveCoordsMap) {
      const ns = 'http://www.w3.org/2000/svg';
      const trailsGroup = svg.querySelector('.m-dd-trails');
      const token = (wrap._ddDotChoreoToken = (wrap._ddDotChoreoToken || 0) + 1);
      wrap._ddLiveDotCoords = liveCoordsMap;
      const entryById = new Map(movingEntries.map(e => [e.d.image_id, e]));

      const syncBindingRing = (id, nextRing) => {
        const entries = wrap._ddDotBindings?.entries;
        if (!Array.isArray(entries)) return;
        for (let i = 0; i < entries.length; i++) {
          if (entries[i].id === id) {
            entries[i].ringEl = nextRing;
            break;
          }
        }
      };

      const applyEntryAppearance = entry => {
        const { d, dot } = entry;
        dot.setAttribute('class', d.cls || 'm-dd-dot');
        dot.setAttribute('data-dd-status', d.status || '');
        dot.setAttribute('r', d.r.toFixed(1));
        dot.style.fill = d.fill;
        wrap._ddFilterMatchedIds?.delete?.(d.image_id);
        let ring = entry.ring ?? existingRings.get(d.image_id);
        if (ring) {
          ring.classList?.remove?.('is-matched', 'is-traj-active');
        }
        if (Array.isArray(wrap._ddTrajActiveEls)
            && (wrap._ddTrajActiveEls.includes(dot) || (ring && wrap._ddTrajActiveEls.includes(ring)))) {
          wrap._ddTrajActiveEls = null;
        }
        if (d.status === 'non_finite') {
          if (!ring) {
            ring = globalThis.document.createElementNS(ns, 'circle');
            ring.setAttribute('class', 'm-dd-dot-nan-ring');
            ring.setAttribute('data-dd-image-id', d.image_id);
            ring.setAttribute('data-dd-status', 'non_finite');
            dotsGroup.appendChild(ring);
          }
          const live = liveCoordsMap.get(d.image_id) || { cx: d.cx, cy: d.cy };
          ring.setAttribute('cx', live.cx.toFixed(1));
          ring.setAttribute('cy', live.cy.toFixed(1));
          ring.setAttribute('r', (d.r + 3.2).toFixed(1));
          entry.ring = ring;
          existingRings.set(d.image_id, ring);
          wrap._ddDotBindings?.ringMap?.set?.(d.image_id, ring);
          syncBindingRing(d.image_id, ring);
        } else if (ring) {
          ring.remove();
          entry.ring = null;
          existingRings.delete(d.image_id);
          wrap._ddDotBindings?.ringMap?.delete?.(d.image_id);
          syncBindingRing(d.image_id, null);
        }
      };

      wrap._ddDotChoreoCommit = () => {
        if (trailsGroup) trailsGroup.innerHTML = '';
        svg.classList?.remove?.('is-dot-choreo');
        wrap._ddLiveDotCoords = null;
        wrap._ddAnimGeom = null;
        for (const entry of movingEntries) {
          const { d, dot } = entry;
          applyEntryAppearance(entry);
          dot.setAttribute('cx', d.cx.toFixed(1));
          dot.setAttribute('cy', d.cy.toFixed(1));
          if (entry.ring) {
            entry.ring.setAttribute('cx', d.cx.toFixed(1));
            entry.ring.setAttribute('cy', d.cy.toFixed(1));
          }
        }
      };

      const nowFn = () => (typeof globalThis.performance?.now === 'function' ? globalThis.performance.now() : Date.now());
      const ENTER_MS = newIds.size > 0 ? 520 : 0;
      const ARROW_GROW_MS = 1250;
      const ARROW_HOLD_MS = 220;
      const MOVE_MS = 950;
      const EXPO_DENOM = 1 - Math.pow(2, -9);

      const startStage3 = arrowBindings => {
        if (wrap._ddDotChoreoToken !== token) return;
        svg.classList?.add?.('is-dot-choreo');
        for (const entry of movingEntries) applyEntryAppearance(entry);
        this._syncDatasetDiagScatterFilter?.(wrap, { skipReorder: true, skipPopReposition: true });
        const pop = wrap.querySelector?.('[data-dd-preview-pop]');
        wrap._ddAnimGeom = this._ddCaptureAnimGeom(svg, pop);
        const startTs = nowFn();
        const tickMove = () => {
          if (wrap._ddDotChoreoToken !== token) return;
          const raw = Math.min(1, Math.max(0, (nowFn() - startTs) / MOVE_MS));
          const eased = raw <= 0 ? 0 : (raw >= 1 ? 1 : (1 - Math.pow(2, -9 * raw)) / EXPO_DENOM);
          const arrowOp = raw <= 0.25 ? 0.78 : 0.78 * Math.max(0, 1 - (raw - 0.25) / 0.75);

          for (const entry of movingEntries) {
            const cx = entry.prevCx + (entry.d.cx - entry.prevCx) * eased;
            const cy = entry.prevCy + (entry.d.cy - entry.prevCy) * eased;
            entry.dot.setAttribute('cx', cx.toFixed(1));
            entry.dot.setAttribute('cy', cy.toFixed(1));
            if (entry.ring) {
              entry.ring.setAttribute('cx', cx.toFixed(1));
              entry.ring.setAttribute('cy', cy.toFixed(1));
            }
            liveCoordsMap.set(entry.d.image_id, { cx, cy });
          }
          for (const ab of arrowBindings) ab.update(1, arrowOp);

          const focusId = wrap._ddPinnedDot?.image_id || wrap._ddHoverDot?.image_id;
          const focusEntry = focusId ? entryById.get(focusId) : null;
          if (focusEntry && liveCoordsMap.has(focusId)) {
            const livePos = liveCoordsMap.get(focusId);
            const focusPt = focusEntry.d;
            this._ddSyncScatterFocusVisuals?.(wrap, svg, focusPt, livePos.cx, livePos.cy);
            if (wrap._ddPinnedDot?.image_id === focusId) {
              if (wrap._ddPopHovered) {
                wrap._ddPopRepositionPending = true;
              } else {
                wrap._ddPopRepositionPending = false;
                this._ddUpdatePinnedPopPosition?.(wrap, { wasHidden: false, immediate: true, cx: livePos.cx, cy: livePos.cy });
              }
              this._updateDatasetDiagPinTether?.(wrap, livePos.cx, livePos.cy);
            }
          }

          if (raw < 1) {
            wrap._ddDotChoreoRaf = globalThis.requestAnimationFrame(tickMove);
          } else {
            wrap._ddDotChoreoRaf = 0;
            wrap._ddDotChoreoCommit = null;
            wrap._ddLiveDotCoords = null;
            wrap._ddAnimGeom = null;
            if (trailsGroup) trailsGroup.innerHTML = '';
            svg.classList?.remove?.('is-dot-choreo');
            this._refreshDatasetDiagActiveHover?.(wrap);
            this._syncDatasetDiagScatterTrajectory?.(wrap);
          }
        };
        wrap._ddDotChoreoRaf = globalThis.requestAnimationFrame(tickMove);
      };

      const startStage2 = () => {
        if (wrap._ddDotChoreoToken !== token) return;
        const arrowBindings = [];
        if (trailsGroup) {
          trailsGroup.innerHTML = '';
          for (const entry of movingEntries) {
            if (!entry.showArrow) continue;
            arrowBindings.push(this._ddCreateScatterArrowNode(
              trailsGroup, entry.prevCx, entry.prevCy, entry.d.cx, entry.d.cy, entry.d.fill, entry.d.image_id
            ));
          }
        }
        if (!arrowBindings.length) {
          startStage3(arrowBindings);
          return;
        }
        const startTs = nowFn();
        const tickGrow = () => {
          if (wrap._ddDotChoreoToken !== token) return;
          const raw = Math.min(1, Math.max(0, (nowFn() - startTs) / ARROW_GROW_MS));
          for (const ab of arrowBindings) ab.update(raw, 0.78);
          if (raw < 1) {
            wrap._ddDotChoreoRaf = globalThis.requestAnimationFrame(tickGrow);
          } else {
            wrap._ddDotChoreoRaf = 0;
            wrap._ddDotChoreoTimer = globalThis.setTimeout(() => {
              wrap._ddDotChoreoTimer = 0;
              startStage3(arrowBindings);
            }, ARROW_HOLD_MS);
          }
        };
        wrap._ddDotChoreoRaf = globalThis.requestAnimationFrame(tickGrow);
      };

      if (ENTER_MS > 0) {
        wrap._ddDotChoreoTimer = globalThis.setTimeout(() => {
          wrap._ddDotChoreoTimer = 0;
          startStage2();
        }, ENTER_MS);
      } else {
        startStage2();
      }
    },

    _ddReconcileScatterDots(svg, wrap, coords, options) {
      this._ddStopScatterDotChoreo?.(wrap, svg, { skipResync: true });
      const dotsGroup = svg.querySelector('.m-dd-dots');
      if (!dotsGroup) return;
      const ns = 'http://www.w3.org/2000/svg';
      const prevMap = wrap?._ddPrevDotCoords || null;

      const existingDots = new Map();
      const existingRings = new Map();
      for (const child of Array.from(dotsGroup.children)) {
        const id = child.dataset?.ddImageId;
        if (!id) continue;
        if (child.classList.contains('m-dd-dot')) existingDots.set(id, child);
        else if (child.classList.contains('m-dd-dot-nan-ring')) existingRings.set(id, child);
      }
      const nextIds = new Set(coords.map(c => c.image_id));
      for (const [id, el] of existingDots) {
        if (!nextIds.has(id)) el.remove();
      }
      for (const [id, el] of existingRings) {
        if (!nextIds.has(id)) el.remove();
      }

      const newIds = new Set();
      const movingEntries = [];
      for (const d of coords) {
        const dot = existingDots.get(d.image_id);
        if (!dot) {
          newIds.add(d.image_id);
          continue;
        }
        let prev = prevMap?.get?.(d.image_id) || null;
        if (!prev) {
          const ax = Number(dot.getAttribute?.('cx'));
          const ay = Number(dot.getAttribute?.('cy'));
          if (Number.isFinite(ax) && Number.isFinite(ay)) prev = { cx: ax, cy: ay };
        }
        if (prev && Number.isFinite(prev.cx) && Number.isFinite(prev.cy)) {
          const dist = Math.hypot(d.cx - prev.cx, d.cy - prev.cy);
          if (dist > 0.1) {
            const wantArrow = !options?.scaleChanged && dist > 8
              && (!options?.updatedIds || options.updatedIds.has(d.image_id));
            movingEntries.push({
              d, dot, ring: existingRings.get(d.image_id) || null,
              prevCx: prev.cx, prevCy: prev.cy, dist, showArrow: wantArrow,
              prio: _dotEffectPriority(d.status),
            });
          }
        }
      }

      // Cap concurrent displacement arrows while letting every moving dot glide smoothly.
      const arrowCandidates = movingEntries.filter(e => e.showArrow);
      if (arrowCandidates.length > MAX_SCATTER_EFFECTS) {
        arrowCandidates.sort((a, b) => (b.prio - a.prio) || (b.dist - a.dist));
        for (let i = MAX_SCATTER_EFFECTS; i < arrowCandidates.length; i++) {
          arrowCandidates[i].showArrow = false;
        }
      }

      const useChoreo = Boolean(
        options?.animate
        && !options?.scaleChanged
        && movingEntries.length > 0
        && (!this._monitorMotionAllowed || this._monitorMotionAllowed())
        && typeof globalThis.requestAnimationFrame === 'function'
        && typeof globalThis.setTimeout === 'function'
      );
      const movingMap = useChoreo ? new Map(movingEntries.map(e => [e.d.image_id, e])) : null;
      const liveCoordsMap = useChoreo ? new Map() : null;
      const animateEnter = !!(options?.animate && (!this._monitorMotionAllowed || this._monitorMotionAllowed()));

      for (const d of coords) {
        let dot = existingDots.get(d.image_id);
        const isNewDot = !dot;
        if (!dot) {
          dot = globalThis.document.createElementNS(ns, 'circle');
          dot.setAttribute('data-dd-image-id', d.image_id);
          dotsGroup.appendChild(dot);
        }
        const movingEntry = movingMap?.get(d.image_id);
        if (movingEntry) {
          dot.setAttribute('cx', movingEntry.prevCx.toFixed(1));
          dot.setAttribute('cy', movingEntry.prevCy.toFixed(1));
          liveCoordsMap.set(d.image_id, { cx: movingEntry.prevCx, cy: movingEntry.prevCy });
          continue;
        }

        dot.setAttribute('class', (d.cls || 'm-dd-dot') + (isNewDot && animateEnter ? ' is-dot-enter' : ''));
        dot.setAttribute('data-dd-status', d.status || '');
        dot.setAttribute('cx', d.cx.toFixed(1));
        dot.setAttribute('cy', d.cy.toFixed(1));
        dot.setAttribute('r', d.r.toFixed(1));
        dot.style.fill = d.fill;
        if (isNewDot && animateEnter) {
          const endEnter = () => dot.classList?.remove('is-dot-enter');
          dot.addEventListener?.('animationend', endEnter, { once: true });
          setTimeout(endEnter, 520);
        }

        const existingRing = existingRings.get(d.image_id);
        if (d.status === 'non_finite') {
          const ring = existingRing || globalThis.document.createElementNS(ns, 'circle');
          if (!existingRing) {
            ring.setAttribute('class', 'm-dd-dot-nan-ring');
            ring.setAttribute('data-dd-image-id', d.image_id);
            ring.setAttribute('data-dd-status', 'non_finite');
            dotsGroup.appendChild(ring);
          }
          ring.setAttribute('cx', d.cx.toFixed(1));
          ring.setAttribute('cy', d.cy.toFixed(1));
          ring.setAttribute('r', (d.r + 3.2).toFixed(1));
        } else if (existingRing) {
          existingRing.remove();
        }
      }

      if (!useChoreo) {
        this._ddSpawnScatterTrails(svg.querySelector('.m-dd-trails'), wrap, coords, options);
      }
      if (wrap) {
        if (wrap._ddFilterMatchedIds?.size) {
          for (const id of wrap._ddFilterMatchedIds) {
            existingDots.get(id)?.classList?.remove?.('is-matched');
            existingRings.get(id)?.classList?.remove?.('is-matched');
          }
        }
        wrap._ddFilterMatchedIds = null;
        wrap._ddFilterGroup = null;
        if (Array.isArray(wrap._ddTrajActiveEls)) {
          for (let i = 0; i < wrap._ddTrajActiveEls.length; i++) {
            wrap._ddTrajActiveEls[i]?.classList?.remove?.('is-traj-active');
          }
        }
        wrap._ddTrajActiveEls = null;
        wrap._ddPrevDotCoords = new Map(coords.map(d => [d.image_id, { cx: d.cx, cy: d.cy }]));
        const { dotMap, ringMap } = this._ddScanDotMaps(dotsGroup);
        const entries = this._ddBuildDotEntries(coords, dotMap, ringMap);
        wrap._ddDotBindings = { group: dotsGroup, dotMap, ringMap, entries, data: options?.data || wrap._ddRenderedData || null };
      }
      this._ddSpawnScatterPulses(svg.querySelector('.m-dd-pulses'), wrap, coords, { ...options, newIds });
      if (useChoreo) {
        this._ddStartScatterDotChoreo(svg, wrap, movingEntries, existingRings, dotsGroup, newIds, liveCoordsMap);
      }
    },

    _ddRepresentativePoints(points, limit, extrema) {
      if (points.length <= limit) return points;
      const selected = new Set(extrema);
      const spread = (items, count) => {
        const size = Math.min(items.length, count);
        for (let index = 0; index < size; index++) {
          const position = size === 1 ? 0 : Math.round(index * (items.length - 1) / (size - 1));
          selected.add(items[position]);
        }
      };
      spread(points.filter(point => point.status === 'non_finite'), Math.floor(limit / 4));
      spread(points.filter(point => point.status === 'attention'), Math.floor(limit / 4));
      spread(points.filter(point => !selected.has(point)), limit - selected.size);
      return Array.from(selected);
    },

    _ddFindScatterResetBtn(wrap) {
      return wrap?.querySelector?.('[data-dd-zoom-reset]')
        || wrap?.closest?.('[data-dd-analysis]')?.querySelector?.('[data-dd-zoom-reset]')
        || wrap?.closest?.('[data-dd-slot="analysis"]')?.querySelector?.('[data-dd-zoom-reset]')
        || null;
    },

    _ddSetChartCoverage(wrap, t, shown, eligible, total) {
      const element = wrap?.querySelector?.('[data-dd-chart-coverage]')
        || wrap?.closest?.('[data-dd-analysis]')?.querySelector?.('[data-dd-chart-coverage]')
        || wrap?.closest?.('[data-dd-slot="analysis"]')?.querySelector?.('[data-dd-chart-coverage]')
        || wrap?.closest?.('[data-dd-slot="hero"]')?.querySelector?.('[data-dd-chart-coverage]');
      if (!element) return;
      if (shown < eligible) {
        element.textContent = t('ddChartCoverage')
          .replace('{shown}', shown).replace('{eligible}', eligible);
      } else if (eligible < total) {
        element.textContent = t('ddChartShown')
          .replace('{n}', eligible).replace('{total}', total);
      } else {
        element.textContent = '';
      }
      this._ddSyncDashActionsVisibility(element.closest?.('[data-dd-dash-actions]'));
    },

    _syncDatasetDiagScatterFilter(root, opts = {}) {
      const container = root || globalThis.document?.querySelector?.('.m-tab-panel[data-tab="dataset"]');
      const wrap = container?.matches?.('[data-dd-hero-wrap]')
        ? container
        : (container?.querySelector?.('[data-dd-hero-wrap][data-mode="quadrant"]') || container?.querySelector?.('[data-dd-hero-wrap]'));
      const svg = wrap?.querySelector?.('[data-dd-hero-svg]');
      const st = wrap?._ddChartState;
      if (!svg || !st || st.kind !== 'scatter') return;

      const preview = this._datasetDiagHoverPreview;
      let active = false;
      let matchedIds = null;
      if (preview?.kind === 'image' && preview.imageId) {
        active = true;
        matchedIds = new Set([preview.imageId]);
      } else if (preview?.kind === 'preset' && preview.preset) {
        active = true;
        const rows = this.datasetDiagData?.by_image || [];
        matchedIds = new Set(
          rows.filter(img => (this._datasetDiagImageMatchesPreset
            ? this._datasetDiagImageMatchesPreset(img, preview.preset)
            : img.status === preview.preset)).map(img => img.image_id)
        );
      } else if (preview?.kind === 'group' && preview.dim && preview.dim !== 'batch_size') {
        active = true;
        const rows = this.datasetDiagData?.by_image || [];
        matchedIds = new Set(
          rows.filter(img => this._ddImageMatchesGroup(img, preview.dim, preview.key)).map(img => img.image_id)
        );
      } else {
        active = this._datasetDiagHasActiveFilter?.() || false;
        matchedIds = active ? this._datasetDiagFilteredIdSet?.() : null;
      }

      const dotsGroup = (wrap._ddSvgRefs?.svg === svg ? wrap._ddSvgRefs.dotsGroup : null) || svg.querySelector?.('.m-dd-dots');
      dotsGroup?.classList?.toggle?.('is-filtered', !!active);
      const bindings = this._ddGetDotMaps(svg, wrap, dotsGroup);
      let matchedNodes = [];
      if (bindings) {
        const prevMatched = wrap._ddFilterGroup === dotsGroup ? wrap._ddFilterMatchedIds : null;
        const nextMatched = new Set();
        const collectNodes = !opts.skipReorder && !!dotsGroup && typeof dotsGroup.appendChild === 'function';
        if (active && matchedIds && matchedIds.size > 0) {
          for (const id of matchedIds) {
            const dotEl = bindings.dotMap.get(id);
            const ringEl = bindings.ringMap.get(id);
            if (!dotEl && !ringEl) continue;
            nextMatched.add(id);
            if (!prevMatched || !prevMatched.has(id)) {
              dotEl?.classList?.add?.('is-matched');
              ringEl?.classList?.add?.('is-matched');
            }
          }
        }
        if (prevMatched && prevMatched.size > 0) {
          for (const id of prevMatched) {
            if (!nextMatched.has(id)) {
              bindings.dotMap.get(id)?.classList?.remove?.('is-matched');
              bindings.ringMap.get(id)?.classList?.remove?.('is-matched');
            }
          }
        }
        wrap._ddFilterMatchedIds = nextMatched;
        wrap._ddFilterGroup = dotsGroup;
        if (collectNodes && nextMatched.size > 0) {
          const matchedDots = [];
          const matchedRings = [];
          if (nextMatched.size === 1) {
            const onlyId = nextMatched.values().next().value;
            const dotEl = bindings.dotMap.get(onlyId);
            const ringEl = bindings.ringMap.get(onlyId);
            if (dotEl) matchedDots.push(dotEl);
            if (ringEl) matchedRings.push(ringEl);
          } else if (Array.isArray(bindings.entries) && bindings.entries.length) {
            for (let i = 0; i < bindings.entries.length; i++) {
              const entry = bindings.entries[i];
              if (!nextMatched.has(entry.id)) continue;
              if (entry.dotEl) matchedDots.push(entry.dotEl);
              const ringEl = bindings.ringMap.get(entry.id);
              if (ringEl) matchedRings.push(ringEl);
            }
          } else {
            for (const id of nextMatched) {
              const dotEl = bindings.dotMap.get(id);
              const ringEl = bindings.ringMap.get(id);
              if (dotEl) matchedDots.push(dotEl);
              if (ringEl) matchedRings.push(ringEl);
            }
          }
          matchedNodes = matchedDots.concat(matchedRings);
        }
      } else {
        const matchedDots = [];
        const matchedRings = [];
        svg.querySelectorAll?.('.m-dd-dot')?.forEach?.(dot => {
          const id = dot.dataset?.ddImageId || '';
          const isMatched = !active || !!matchedIds?.has(id);
          dot.classList?.toggle?.('is-matched', active && isMatched);
          if (!dotsGroup) dot.classList?.toggle?.('is-dimmed', active && !isMatched);
          if (active && isMatched) matchedDots.push(dot);
        });
        svg.querySelectorAll?.('.m-dd-dot-nan-ring')?.forEach?.(ring => {
          const id = ring.dataset?.ddImageId || '';
          const isMatched = !active || !!matchedIds?.has(id);
          ring.classList?.toggle?.('is-matched', active && isMatched);
          if (!dotsGroup) ring.classList?.toggle?.('is-dimmed', active && !isMatched);
          if (active && isMatched) matchedRings.push(ring);
        });
        matchedNodes = matchedDots.concat(matchedRings);
        wrap._ddFilterMatchedIds = null;
        wrap._ddFilterGroup = null;
      }
      if (dotsGroup && matchedNodes.length && !opts.skipReorder && typeof dotsGroup.appendChild === 'function') {
        const kids = Array.from(dotsGroup.children || []);
        const tailStart = kids.length - matchedNodes.length;
        const alreadyAtEnd = tailStart >= 0 && matchedNodes.every((node, idx) => kids[tailStart + idx] === node);
        if (!alreadyAtEnd) {
          const doc = globalThis.document;
          if (typeof doc?.createDocumentFragment === 'function') {
            const frag = doc.createDocumentFragment();
            for (let i = 0; i < matchedNodes.length; i++) frag.appendChild(matchedNodes[i]);
            dotsGroup.appendChild(frag);
          } else {
            for (let i = 0; i < matchedNodes.length; i++) dotsGroup.appendChild(matchedNodes[i]);
          }
        }
      }

      if (!wrap._ddActiveDot) {
        const ch = svg.querySelector?.('[data-dd-crosshair]');
        const focusRing = svg.querySelector?.('[data-dd-dot-focus]');
        if (preview?.kind === 'image' && preview.imageId) {
          const target = st.coords?.find(pt => pt.image_id === preview.imageId);
          const pos = target ? this._ddResolveDotScreenPos(wrap, target) : null;
          const inBounds = target && pos
            && pos.cx >= st.padL - 2 && pos.cx <= st.padL + st.plotW + 2
            && pos.cy >= st.padT - 2 && pos.cy <= st.padT + st.plotH + 2;
          if (inBounds) {
            wrap._ddPreviewFocusId = target.image_id;
            if (ch) {
              const vx = ch.querySelector?.('[data-dd-ch-x]');
              const hy = ch.querySelector?.('[data-dd-ch-y]');
              if (vx) { vx.setAttribute('x1', pos.cx.toFixed(1)); vx.setAttribute('x2', pos.cx.toFixed(1)); }
              if (hy) {
                if (Number.isFinite(target.slope)) {
                  hy.setAttribute('y1', pos.cy.toFixed(1));
                  hy.setAttribute('y2', pos.cy.toFixed(1));
                  hy.removeAttribute?.('display');
                } else {
                  hy.setAttribute('display', 'none');
                }
              }
              ch.removeAttribute('display');
            }
            if (focusRing) {
              focusRing.setAttribute('cx', pos.cx.toFixed(1));
              focusRing.setAttribute('cy', pos.cy.toFixed(1));
              focusRing.setAttribute('r', (target.r + 3.5).toFixed(1));
              focusRing.style.stroke = target.fill;
              focusRing.removeAttribute('display');
            }
          } else {
            wrap._ddPreviewFocusId = '';
            ch?.setAttribute('display', 'none');
            focusRing?.setAttribute('display', 'none');
          }
        } else if (wrap._ddPreviewFocusId) {
          wrap._ddPreviewFocusId = '';
          ch?.setAttribute('display', 'none');
          focusRing?.setAttribute('display', 'none');
        }
      }

      const preset = preview?.kind === 'preset' ? preview.preset : (this.datasetDiagPreset || 'all');
      svg.querySelectorAll?.('[data-dd-zone-preset]').forEach?.(zone => {
        const zp = zone.dataset?.ddZonePreset;
        zone.classList?.toggle('is-active', !!zp && preset === zp);
      });
      st.matchedIds = matchedIds;
      st.filterActive = active;
      this._syncDatasetDiagScatterTrajectory?.(wrap, opts.skipPopReposition ? { skipPopReposition: true } : null);
    },

    _syncDatasetDiagZonesVisibility(root) {
      const panel = root || globalThis.document?.querySelector?.('.m-tab-panel[data-tab="dataset"]');
      const show = !!this.datasetDiagShowZones;
      const toggleEl = panel?.querySelector?.('#ddZoneShadingToggle');
      if (toggleEl) toggleEl.checked = show;
      const wrap = panel?.querySelector?.('[data-dd-hero-wrap][data-mode="quadrant"]');
      const svg = wrap?.querySelector?.('[data-dd-hero-svg]');
      const stage = wrap?.querySelector?.('[data-dd-hero-stage]');
      svg?.classList?.toggle?.('is-zones-on', show);
      if (!show && wrap?._ddHoverZone) {
        wrap._ddHoverZone = null;
        stage?.classList?.remove?.('has-zone-hover');
        this._syncDatasetDiagStatusHighlight?.(panel);
      }
    },

    _ddResolveDotScreenPos(wrap, dot) {
      if (!dot) return null;
      const live = wrap?._ddLiveDotCoords?.get?.(dot.image_id);
      if (live) return live;
      const liveScale = wrap?._ddChartState?.liveScale;
      if (liveScale?.toX) {
        const cx = liveScale.toX(dot.mean_residual);
        const cy = (liveScale.toY && Number.isFinite(dot.slope))
          ? liveScale.toY(dot.slope)
          : (liveScale.cyProgress != null && Number.isFinite(dot.prevCy)
              ? (dot.prevCy + (dot.cy - dot.prevCy) * liveScale.cyProgress)
              : dot.cy);
        return { cx, cy };
      }
      return dot;
    },

    _ddHitTestScatterDot(st, x, y, liveCoords = null) {
      if (!st || !Array.isArray(st.coords)) return null;
      const liveScale = st.liveScale;
      const scaleX = liveScale?.toX || null;
      const scaleY = liveScale?.toY || null;
      const cyProgress = (!scaleY && liveScale?.cyProgress != null) ? liveScale.cyProgress : null;
      const minX = st.padL - 2;
      const maxX = st.padL + st.plotW + 2;
      const minY = st.padT - 2;
      const maxY = st.padT + st.plotH + 2;
      const matchedIds = st.filterActive && st.matchedIds;
      let best = null, bestD2 = 22 * 22;
      let dimBest = null, dimD2 = 14 * 14;
      for (let i = 0; i < st.coords.length; i++) {
        const pt = st.coords[i];
        const live = liveCoords?.get?.(pt.image_id);
        let cx, cy;
        if (live) {
          cx = live.cx;
          cy = live.cy;
        } else if (scaleX) {
          cx = scaleX(pt.mean_residual);
          cy = (scaleY && Number.isFinite(pt.slope))
            ? scaleY(pt.slope)
            : (cyProgress !== null && Number.isFinite(pt.prevCy)
                ? (pt.prevCy + (pt.cy - pt.prevCy) * cyProgress)
                : pt.cy);
        } else {
          cx = pt.cx;
          cy = pt.cy;
        }
        if (cx < minX || cx > maxX || cy < minY || cy > maxY) continue;
        const dx = cx - x, dy = cy - y;
        const d2 = dx * dx + dy * dy;
        if (d2 <= bestD2) {
          if (!matchedIds || matchedIds.has(pt.image_id)) {
            bestD2 = d2; best = pt;
          } else if (d2 <= dimD2) {
            dimD2 = d2; dimBest = pt;
          }
        }
      }
      return best || dimBest;
    },

    _ddHitTestScatterZone(st, x, y) {
      const zones = st?.liveZones || st?.zones;
      if (!this.datasetDiagShowZones || !Array.isArray(zones)) return null;
      return zones.find(z => x >= z.x1 && x <= z.x2 && y >= z.y1 && (z.exclusiveBottom ? y < z.y2 : y <= z.y2)) || null;
    },

    _ddReconcileZoneRect(group, preset, x, y, w, h, show) {
      const el = group?.querySelector?.(`[data-dd-zone-preset="${preset}"]`);
      if (!el) return;
      el.removeAttribute('display');
      el.setAttribute('x', x.toFixed(1));
      el.setAttribute('y', y.toFixed(1));
      el.setAttribute('width', (show ? Math.max(0, w) : 0).toFixed(1));
      el.setAttribute('height', (show ? Math.max(0, h) : 0).toFixed(1));
    },
  };
})();
