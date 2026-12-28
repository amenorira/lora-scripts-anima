/* 训练集诊断散点浮层定位、钉住卡片、历史轨迹与悬停交互；由 dataset-diagnostics/scatter.js 聚合。 */
(() => {
  window.datasetDiagnosticsScatterHoverMixin = {
    _ddPositionDatasetDiagPopover(pop, anchor, opts = {}) {
      if (!pop || !anchor) return;
      const win = (typeof window !== 'undefined' ? window : globalThis);
      const vw = win.innerWidth || 1440;
      const vh = win.innerHeight || 900;
      const popW = opts.popSize?.width || pop.offsetWidth || 244;
      const popH = opts.popSize?.height || pop.offsetHeight || 256;
      const pad = 8;
      const trajPoints = Array.isArray(anchor.trajPoints) && anchor.trajPoints.length >= 2 ? anchor.trajPoints : null;
      const gap = trajPoints ? 28 : 16;
      const vGapTop = trajPoints ? 26 : 14;
      const vGapBot = trajPoints ? 16 : 14;

      const minLeft = Number.isFinite(anchor.svgLeft) ? Math.max(12, anchor.svgLeft + pad) : 12;
      const maxRight = Number.isFinite(anchor.svgRight) ? Math.min(vw - 12, anchor.svgRight - pad) : (vw - 12);
      const minTop = Number.isFinite(anchor.svgTop) ? Math.max(12, anchor.svgTop + pad) : 12;
      const maxBottom = Number.isFinite(anchor.svgBottom) ? Math.min(vh - 12, anchor.svgBottom - pad) : (vh - 12);
      const maxLeft = Math.max(minLeft, maxRight - popW);
      const maxTop = Math.max(minTop, maxBottom - popH);

      const relY = Math.max(0, Math.min(1, (anchor.y - minTop) / Math.max(1, maxBottom - minTop)));
      const horizTop = Math.max(minTop, Math.min(maxTop, anchor.y - popH * (0.14 + relY * 0.72)));

      const coords = Array.isArray(anchor.coords) ? anchor.coords : null;
      const ox = Number.isFinite(anchor.svgLeft) ? anchor.svgLeft : 0;
      const oy = Number.isFinite(anchor.svgTop) ? anchor.svgTop : 0;
      const countOccluded = (rx, ry, rw, rh) => {
        if (!coords || !coords.length) return 0;
        const x1 = rx - 4, x2 = rx + rw + 4, y1 = ry - 4, y2 = ry + rh + 4;
        let n = 0;
        for (const pt of coords) {
          if (!pt || pt.image_id === anchor.activeId) continue;
          const px = ox + pt.cx;
          const py = oy + pt.cy;
          if (px >= x1 && px <= x2 && py >= y1 && py <= y2) n += 1;
        }
        return n;
      };

      const scoreTrajectoryOcclusion = trajPoints
        ? (rx, ry, rw, rh) => {
            const x1 = rx - 12;
            const x2 = rx + rw + 12;
            const y1 = ry - 12;
            const y2 = ry + rh + 12;
            const segHitsRect = (ax, ay, bx, by) => {
              let t0 = 0;
              let t1 = 1;
              const dx = bx - ax;
              const dy = by - ay;
              const clip = (p, q) => {
                if (Math.abs(p) < 1e-9) return q >= 0;
                const r = q / p;
                if (p < 0) {
                  if (r > t1) return false;
                  if (r > t0) t0 = r;
                } else {
                  if (r < t0) return false;
                  if (r < t1) t1 = r;
                }
                return true;
              };
              return clip(-dx, ax - x1) && clip(dx, x2 - ax) && clip(-dy, ay - y1) && clip(dy, y2 - ay);
            };
            let score = 0;
            for (const pt of trajPoints) {
              const px = ox + pt.cx;
              const py = oy + pt.cy;
              if (px >= x1 && px <= x2 && py >= y1 && py <= y2) score += 10;
            }
            const fracs = [0.16, 0.33, 0.50, 0.67, 0.84];
            for (let i = 0; i < trajPoints.length - 1; i++) {
              const ax = ox + trajPoints[i].cx;
              const ay = oy + trajPoints[i].cy;
              const bx = ox + trajPoints[i + 1].cx;
              const by = oy + trajPoints[i + 1].cy;
              if (segHitsRect(ax, ay, bx, by)) score += 6;
              for (const f of fracs) {
                const sx = ax + (bx - ax) * f;
                const sy = ay + (by - ay) * f;
                if (sx >= x1 && sx <= x2 && sy >= y1 && sy <= y2) score += 1;
              }
            }
            return score;
          }
        : null;

      const rightX = anchor.x + gap;
      const leftX = anchor.x - popW - gap;
      const rightFits = rightX >= minLeft && (rightX + popW) <= maxRight;
      const leftFits = leftX >= minLeft && (leftX + popW) <= maxRight;
      const centerX = Math.max(minLeft, Math.min(maxLeft, anchor.x - popW / 2));
      const topY = anchor.y - popH - vGapTop;
      const botY = anchor.y + vGapBot;
      const topFits = topY >= minTop && (topY + popH) <= maxBottom;
      const botFits = botY >= minTop && (botY + popH) <= maxBottom;

      const resolveVertical = vAlign => (vAlign === 'top' ? minTop : (vAlign === 'bottom' ? maxTop : horizTop));
      const geomFor = (side, vAlign = 'auto') => {
        if (side === 'right') return { placement: 'right', vAlign, left: rightX, top: resolveVertical(vAlign), fits: rightFits };
        if (side === 'left') return { placement: 'left', vAlign, left: leftX, top: resolveVertical(vAlign), fits: leftFits };
        if (side === 'top') return { placement: 'top', vAlign: 'auto', left: centerX, top: topY, fits: topFits };
        return { placement: 'bottom', vAlign: 'auto', left: centerX, top: botY, fits: botFits };
      };

      const prevSide = opts.wasHidden ? null : (pop._ddPopPlacement || null);
      const prevVAlign = opts.wasHidden ? 'auto' : (pop._ddPopVAlign || 'auto');
      let placement = 'right';
      let vAlign = 'auto';
      let left = rightX;
      let top = horizTop;
      let resolved = false;

      if (!opts.wasHidden && prevSide && (opts.immediate || opts.keepPlacement)) {
        const cur = geomFor(prevSide, prevVAlign);
        if (cur.fits || opts.keepPlacement) {
          placement = cur.placement;
          vAlign = cur.vAlign;
          left = cur.left;
          top = cur.top;
          resolved = true;
        } else {
          const oppSide = prevSide === 'right' ? 'left' : (prevSide === 'left' ? 'right' : (prevSide === 'top' ? 'bottom' : 'top'));
          const opp = geomFor(oppSide, 'auto');
          if (opp.fits) {
            placement = opp.placement;
            vAlign = opp.vAlign;
            left = opp.left;
            top = opp.top;
            resolved = true;
          } else {
            const others = ['right', 'left', 'top', 'bottom']
              .filter(s => s !== prevSide && s !== oppSide)
              .map(s => geomFor(s, 'auto'))
              .filter(g => g.fits);
            if (others.length) {
              let best = others[0];
              if (others.length > 1) {
                const metric = g => (scoreTrajectoryOcclusion
                  ? [scoreTrajectoryOcclusion(g.left, g.top, popW, popH), (g.placement === 'top' || g.placement === 'bottom') ? 1 : 0]
                  : [(g.placement === 'top' || g.placement === 'bottom') ? 1 : 0, -Math.min(g.left - minLeft, maxRight - (g.left + popW), g.top - minTop, maxBottom - (g.top + popH))]);
                let bestM = metric(best);
                for (let i = 1; i < others.length; i++) {
                  const m = metric(others[i]);
                  if (m[0] < bestM[0] || (m[0] === bestM[0] && m[1] < bestM[1])) {
                    best = others[i];
                    bestM = m;
                  }
                }
              }
              placement = best.placement;
              vAlign = best.vAlign;
              left = best.left;
              top = best.top;
              resolved = true;
            } else {
              placement = cur.placement;
              vAlign = cur.vAlign;
              left = cur.left;
              top = cur.top;
              resolved = true;
            }
          }
        }
      }

      if (!resolved && trajPoints && scoreTrajectoryOcclusion) {
        const candidates = [];
        if (rightFits) {
          candidates.push({ placement: 'right', vAlign: 'auto', left: rightX, top: horizTop, pref: 0 });
          if (maxTop > minTop + 8) {
            candidates.push({ placement: 'right', vAlign: 'top', left: rightX, top: minTop, pref: 1 });
            candidates.push({ placement: 'right', vAlign: 'bottom', left: rightX, top: maxTop, pref: 1 });
          }
        }
        if (leftFits) {
          candidates.push({ placement: 'left', vAlign: 'auto', left: leftX, top: horizTop, pref: 0 });
          if (maxTop > minTop + 8) {
            candidates.push({ placement: 'left', vAlign: 'top', left: leftX, top: minTop, pref: 1 });
            candidates.push({ placement: 'left', vAlign: 'bottom', left: leftX, top: maxTop, pref: 1 });
          }
        }
        if (topFits) candidates.push({ placement: 'top', vAlign: 'auto', left: centerX, top: topY, pref: 0.5 });
        if (botFits) candidates.push({ placement: 'bottom', vAlign: 'auto', left: centerX, top: botY, pref: 0.5 });

        if (candidates.length) {
          const cur = prevSide ? geomFor(prevSide, prevVAlign) : null;
          const curScore = cur?.fits ? scoreTrajectoryOcclusion(cur.left, cur.top, popW, popH) : Infinity;
          let bestCand = null;
          let bestKey = null;
          for (const c of candidates) {
            const key = [
              scoreTrajectoryOcclusion(c.left, c.top, popW, popH),
              (prevSide === c.placement && prevVAlign === c.vAlign) ? 0 : (prevSide === c.placement ? 0.5 : 1),
              c.pref,
              countOccluded(c.left, c.top, popW, popH),
              Math.hypot((c.left + popW * 0.5) - anchor.x, (c.top + popH * 0.5) - anchor.y),
            ];
            let isBetter = !bestKey;
            if (!isBetter) {
              for (let idx = 0; idx < key.length; idx++) {
                if (key[idx] < bestKey[idx]) { isBetter = true; break; }
                if (key[idx] > bestKey[idx]) break;
              }
            }
            if (isBetter) {
              bestCand = c;
              bestKey = key;
            }
          }
          if (cur?.fits && (curScore === 0 || (bestKey && bestKey[0] + 6 > curScore))) {
            placement = cur.placement;
            vAlign = cur.vAlign;
            left = cur.left;
            top = cur.top;
            resolved = true;
          } else if (bestCand) {
            placement = bestCand.placement;
            vAlign = bestCand.vAlign;
            left = bestCand.left;
            top = bestCand.top;
            resolved = true;
          }
        } else if (prevSide) {
          const cur = geomFor(prevSide, prevVAlign);
          placement = cur.placement;
          vAlign = cur.vAlign;
          left = cur.left;
          top = cur.top;
          resolved = true;
        }
      }

      const pickSide = (a, b, occA, occB, roomA, roomB) => (
        occA !== occB ? (occA < occB ? a : b) : (roomA > roomB ? a : b)
      );
      if (!resolved) {
        if (rightFits && !leftFits) {
          placement = 'right';
          left = rightX;
        } else if (leftFits && !rightFits) {
          placement = 'left';
          left = leftX;
        } else if (rightFits && leftFits) {
          placement = (prevSide === 'left' || prevSide === 'right') ? prevSide : pickSide(
            'left', 'right',
            countOccluded(leftX, horizTop, popW, popH), countOccluded(rightX, horizTop, popW, popH),
            leftX - minLeft, maxRight - (rightX + popW),
          );
          left = placement === 'left' ? leftX : rightX;
        } else {
          if (topFits && !botFits) placement = 'top';
          else if (botFits && !topFits) placement = 'bottom';
          else if (topFits && botFits) {
            placement = (prevSide === 'top' || prevSide === 'bottom') ? prevSide : pickSide(
              'top', 'bottom',
              countOccluded(centerX, topY, popW, popH), countOccluded(centerX, botY, popW, popH),
              topY - minTop, maxBottom - (botY + popH),
            );
          } else if (prevSide) {
            placement = prevSide;
            vAlign = prevVAlign;
          } else {
            placement = (anchor.y - minTop) > (maxBottom - anchor.y) ? 'top' : 'bottom';
          }
          left = (placement === 'left') ? leftX : (placement === 'right' ? rightX : centerX);
          const rawTop = placement === 'top' ? topY : (placement === 'bottom' ? botY : resolveVertical(vAlign));
          top = Math.max(minTop, Math.min(maxTop, rawTop));
        }
      }

      left = Math.max(minLeft, Math.min(maxLeft, left));
      top = Math.max(minTop, Math.min(maxTop, top));
      const shouldGlide = !opts.immediate && !opts.wasHidden && prevSide !== null && prevSide === placement && prevVAlign === vAlign;
      pop.classList?.toggle?.('is-moving', shouldGlide);
      pop._ddPopPlacement = placement;
      pop._ddPopVAlign = vAlign;
      pop.style.left = Math.round(left) + 'px';
      pop.style.top = Math.round(top) + 'px';
    },

    _ddSyncScatterFocusVisuals(wrap, svg, dot, cxOverride = null, cyOverride = null, refs = null) {
      if (!svg || !dot) return;
      const pos = (cxOverride == null || cyOverride == null) ? this._ddResolveDotScreenPos(wrap, dot) : null;
      const cx = cxOverride != null ? cxOverride : pos.cx;
      const cy = cyOverride != null ? cyOverride : pos.cy;
      const focusRing = refs?.focusRing ?? svg.querySelector?.('[data-dd-dot-focus]');
      const ch = refs?.ch ?? svg.querySelector?.('[data-dd-crosshair]');
      const st = wrap?._ddChartState;
      const inBounds = !st || (
        cx >= st.padL - 2 && cx <= st.padL + st.plotW + 2
        && cy >= st.padT - 2 && cy <= st.padT + st.plotH + 2
      );
      if (!inBounds) {
        ch?.setAttribute?.('display', 'none');
        focusRing?.setAttribute?.('display', 'none');
        return;
      }
      if (ch) {
        const vx = refs?.chVx ?? ch.querySelector?.('[data-dd-ch-x]');
        const hy = refs?.chHy ?? ch.querySelector?.('[data-dd-ch-y]');
        if (vx) { vx.setAttribute('x1', cx.toFixed(1)); vx.setAttribute('x2', cx.toFixed(1)); }
        if (hy) {
          if (Number.isFinite(dot.slope)) {
            hy.setAttribute('y1', cy.toFixed(1));
            hy.setAttribute('y2', cy.toFixed(1));
            hy.removeAttribute('display');
          } else {
            hy.setAttribute('display', 'none');
          }
        }
        ch.removeAttribute('display');
      }
      if (focusRing) {
        focusRing.setAttribute('cx', cx.toFixed(1));
        focusRing.setAttribute('cy', cy.toFixed(1));
        focusRing.setAttribute('r', (dot.r + 3.5).toFixed(1));
        if (focusRing.style) focusRing.style.stroke = dot.fill;
        focusRing.removeAttribute('display');
      }
    },

    _ddPopulatePreviewPop(pop, dot, t) {
      if (!pop || !dot) return;
      const img = pop.querySelector?.('img');
      const titleEl = pop.querySelector?.('[data-dd-pop-title]');
      const resEl = pop.querySelector?.('[data-dd-pop-res]');
      const slopeEl = pop.querySelector?.('[data-dd-pop-slope]');
      const resoEl = pop.querySelector?.('[data-dd-pop-reso]');
      const statusEl = pop.querySelector?.('[data-dd-pop-status]');
      const regEl = pop.querySelector?.('[data-dd-pop-reg]');
      if (titleEl) {
        titleEl.textContent = dot.name || dot.image || '';
        titleEl.setAttribute('title', dot.image || dot.name || '');
      }
      if (resEl) {
        const resStr = this._ddFormatResidual(dot.mean_residual);
        const resColor = this._ddResidualColor(dot.mean_residual);
        resEl.innerHTML = '<small class="m-dd-card-kv">' + this.esc(t('ddCardResidual')) + '</small>'
          + '<b style="color:' + resColor + '">' + this.esc(resStr) + '</b>';
      }
      if (slopeEl) {
        const slopeText = dot.slope != null ? (this._ddFormatSlope(dot.slope) + t('ddSlopeUnit')) : '—';
        const slopeColor = this._ddSlopeColor(dot.slope, dot.converging_slope);
        slopeEl.innerHTML = '<small class="m-dd-card-kv">' + this.esc(t('ddCardSlope')) + '</small>'
          + '<b style="color:' + slopeColor + '">' + this.esc(slopeText) + '</b>';
      }
      if (resoEl) {
        const resoText = this._ddFormatResolution(dot.resolution);
        const countReso = t('ddCardCountReso').replace('{n}', dot.count).replace('{reso}', resoText);
        resoEl.textContent = countReso;
        resoEl.setAttribute('title', countReso);
      }
      if (statusEl) {
        const sm = this._ddStatusMeta(t, dot.status, dot.slope);
        statusEl.className = 'm-dd-card-flag is-' + sm.tone;
        statusEl.textContent = sm.label;
      }
      if (regEl) {
        regEl.hidden = !dot.is_reg;
        regEl.textContent = dot.is_reg ? t('ddRegTag') : '';
      }
      if (img) {
        if (dot.thumb_url) {
          const srcChanged = img.getAttribute('src') !== dot.thumb_url;
          if (srcChanged) {
            img.classList?.remove?.('is-loaded');
            img.setAttribute('src', dot.thumb_url);
          }
          if (img.parentElement) img.parentElement.hidden = false;
          img.classList?.toggle?.('is-loaded', Boolean(img.complete && img.naturalWidth));
          pop.classList?.remove?.('is-no-media');
        } else {
          img.classList?.remove?.('is-loaded');
          img.removeAttribute('src');
          if (img.parentElement) img.parentElement.hidden = true;
          pop.classList?.add?.('is-no-media');
        }
      }
    },

    _ddUpdatePinnedPopPosition(wrap, opts = {}) {
      const svg = wrap?.querySelector?.('[data-dd-hero-svg]');
      const pop = wrap?.querySelector?.('[data-dd-preview-pop]');
      const st = wrap?._ddChartState;
      const dot = wrap?._ddPinnedDot;
      if (!svg || !pop || !st || !dot) return;
      const pos = (opts.cx == null || opts.cy == null) ? this._ddResolveDotScreenPos(wrap, dot) : null;
      const rawCx = opts.cx != null ? opts.cx : pos.cx;
      const rawCy = opts.cy != null ? opts.cy : pos.cy;
      const cx = Math.max(st.padL, Math.min(st.padL + st.plotW, rawCx));
      const cy = Math.max(st.padT, Math.min(st.padT + st.plotH, rawCy));
      const cachedSvg = wrap._ddAnimGeom?.svgRect;
      const svgRect = cachedSvg || svg.getBoundingClientRect?.() || { left: 0, right: st.width || 700, top: 0, bottom: st.height || 440 };
      wrap._ddPopAnchor = {
        x: svgRect.left + cx,
        y: svgRect.top + cy,
        svgLeft: svgRect.left,
        svgRight: svgRect.right,
        svgTop: svgRect.top,
        svgBottom: svgRect.bottom,
        coords: st.coords || null,
        trajPoints: Array.isArray(wrap._ddActiveTrajPixels) ? wrap._ddActiveTrajPixels : null,
        activeId: dot.image_id,
      };
      this._ddPositionDatasetDiagPopover(pop, wrap._ddPopAnchor, {
        ...opts,
        popSize: opts.popSize || wrap._ddAnimGeom?.popSize || null,
      });
    },

    _ddPinnedPopRectLocal(wrap, svg, pop) {
      const animGeom = wrap?._ddAnimGeom;
      if (animGeom?.svgRect) {
        const styleLeft = parseFloat(pop?.style?.left);
        const styleTop = parseFloat(pop?.style?.top);
        if (Number.isFinite(styleLeft) && Number.isFinite(styleTop)) {
          const w = animGeom.popSize?.width || 244;
          const h = animGeom.popSize?.height || 256;
          const localLeft = styleLeft - (animGeom.svgRect.left || 0);
          const localTop = styleTop - (animGeom.svgRect.top || 0);
          return { left: localLeft, top: localTop, right: localLeft + w, bottom: localTop + h };
        }
      }
      const svgRect = svg?.getBoundingClientRect?.() || { left: 0, top: 0 };
      const popRect = pop?.getBoundingClientRect?.();
      if (popRect && popRect.width > 0 && popRect.height > 0) {
        return {
          left: popRect.left - svgRect.left,
          top: popRect.top - svgRect.top,
          right: popRect.right - svgRect.left,
          bottom: popRect.bottom - svgRect.top,
        };
      }
      const styleLeft = parseFloat(pop?.style?.left);
      const styleTop = parseFloat(pop?.style?.top);
      if (!Number.isFinite(styleLeft) || !Number.isFinite(styleTop)) return null;
      const w = pop.offsetWidth || 244;
      const h = pop.offsetHeight || 256;
      const localLeft = styleLeft - (svgRect.left || 0);
      const localTop = styleTop - (svgRect.top || 0);
      return { left: localLeft, top: localTop, right: localLeft + w, bottom: localTop + h };
    },

    _ddPinnedPopCoversDot(wrap, dot, cxOverride = null, cyOverride = null) {
      if (!wrap || !dot) return false;
      const svg = wrap.querySelector?.('[data-dd-hero-svg]');
      const pop = wrap.querySelector?.('[data-dd-preview-pop]');
      const st = wrap._ddChartState;
      if (!svg || !pop || pop.hidden || !st) return false;
      const pos = (cxOverride == null || cyOverride == null) ? this._ddResolveDotScreenPos(wrap, dot) : null;
      const dx = cxOverride != null ? cxOverride : pos.cx;
      const dy = cyOverride != null ? cyOverride : pos.cy;
      const inBounds = dx >= st.padL - 2 && dx <= st.padL + st.plotW + 2
        && dy >= st.padT - 2 && dy <= st.padT + st.plotH + 2;
      if (!inBounds) return false;
      const rect = this._ddPinnedPopRectLocal(wrap, svg, pop);
      if (!rect) return false;
      const margin = 18;
      return dx >= rect.left - margin && dx <= rect.right + margin
        && dy >= rect.top - margin && dy <= rect.bottom + margin;
    },

    _ddSettlePinnedPopAfterViewportChange(wrap) {
      const dot = wrap?._ddPinnedDot;
      if (!dot) return;
      if (wrap._ddPopHovered) {
        if (this._ddPinnedPopCoversDot(wrap, dot)) {
          wrap._ddPopRepositionPending = true;
        }
        this._updateDatasetDiagPinTether(wrap);
        return;
      }
      if (this._ddPinnedPopCoversDot(wrap, dot)) {
        wrap._ddPopDetached = false;
        wrap._ddPopRepositionPending = false;
        this._ddUpdatePinnedPopPosition(wrap, { wasHidden: false });
      }
      this._updateDatasetDiagPinTether(wrap);
    },

    _updateDatasetDiagPinTether(wrap, cxOverride = null, cyOverride = null, tetherRef = null) {
      const svg = wrap?.querySelector?.('[data-dd-hero-svg]');
      const tether = tetherRef || svg?.querySelector?.('[data-dd-pin-tether]');
      if (!tether) return;
      if (!wrap?._ddPinnedDot || (!wrap?._ddPopDetached && !(wrap?._ddPopHovered && wrap?._ddPopRepositionPending))) {
        tether.setAttribute('display', 'none');
        return;
      }
      const st = wrap._ddChartState;
      const pop = wrap.querySelector?.('[data-dd-preview-pop]');
      const pos = (cxOverride == null || cyOverride == null) ? this._ddResolveDotScreenPos(wrap, wrap._ddPinnedDot) : null;
      const dx = cxOverride != null ? cxOverride : pos.cx;
      const dy = cyOverride != null ? cyOverride : pos.cy;
      const inBounds = !st || (
        dx >= st.padL - 2 && dx <= st.padL + st.plotW + 2
        && dy >= st.padT - 2 && dy <= st.padT + st.plotH + 2
      );
      if (!inBounds) {
        tether.setAttribute('display', 'none');
        return;
      }
      const rect = this._ddPinnedPopRectLocal(wrap, svg, pop);
      if (!rect) {
        tether.setAttribute('display', 'none');
        return;
      }
      const anchorX = Math.max(rect.left, Math.min(rect.right, dx));
      const anchorY = Math.max(rect.top, Math.min(rect.bottom, dy));
      if (Math.hypot(dx - anchorX, dy - anchorY) <= 4) {
        tether.setAttribute('display', 'none');
        return;
      }
      tether.setAttribute('x1', anchorX.toFixed(1));
      tether.setAttribute('y1', anchorY.toFixed(1));
      tether.setAttribute('x2', dx.toFixed(1));
      tether.setAttribute('y2', dy.toFixed(1));
      tether.removeAttribute('display');
    },

    _ddUpdateScatterTrajectoryInPlace(wrap, mapX, mapY) {
      const cache = wrap?._ddTrajRenderCache;
      const targetId = wrap?._ddPinnedDot?.image_id
        || wrap?._ddHoverDot?.image_id
        || (this._datasetDiagHoverPreview?.kind === 'image' ? this._datasetDiagHoverPreview.imageId : '');
      if (!cache || !targetId || cache.targetId !== targetId || typeof mapX !== 'function' || typeof mapY !== 'function') {
        return false;
      }
      const { pts, segEls, nodeEls, labelInfos, padL, plotW, padT } = cache;
      if (!pts?.length || segEls.length !== pts.length - 1 || nodeEls.length !== pts.length - 1) return false;
      const pxArr = new Array(pts.length);
      const pyArr = new Array(pts.length);
      for (let i = 0; i < pts.length; i++) {
        pxArr[i] = mapX(pts[i].mean_residual);
        pyArr[i] = mapY(pts[i].slope);
      }
      for (let i = 0; i < pts.length - 1; i++) {
        const sEl = segEls[i];
        sEl.setAttribute('x1', pxArr[i].toFixed(1));
        sEl.setAttribute('y1', pyArr[i].toFixed(1));
        sEl.setAttribute('x2', pxArr[i + 1].toFixed(1));
        sEl.setAttribute('y2', pyArr[i + 1].toFixed(1));
        const nEl = nodeEls[i];
        nEl.setAttribute('cx', pxArr[i].toFixed(1));
        nEl.setAttribute('cy', pyArr[i].toFixed(1));
      }
      const minX = padL + 24;
      const maxX = Math.max(minX, padL + plotW - 24);
      for (let i = 0; i < labelInfos.length; i++) {
        const info = labelInfos[i];
        const idx = info.idx;
        const lx = Math.max(minX, Math.min(maxX, pxArr[idx]));
        const ly = Math.max(padT + 10, pyArr[idx] - (pts[idx].r + 4.5));
        info.el.setAttribute('x', lx.toFixed(1));
        info.el.setAttribute('y', ly.toFixed(1));
      }
      if (!Array.isArray(wrap._ddActiveTrajPixels) || wrap._ddActiveTrajPixels.length !== pts.length) {
        wrap._ddActiveTrajPixels = pts.map((_, idx) => ({ cx: pxArr[idx], cy: pyArr[idx] }));
      } else {
        for (let i = 0; i < pts.length; i++) {
          wrap._ddActiveTrajPixels[i].cx = pxArr[i];
          wrap._ddActiveTrajPixels[i].cy = pyArr[i];
        }
      }
      return true;
    },

    _syncDatasetDiagScatterTrajectory(wrapArg, opts = null) {
      const wrap = wrapArg
        || globalThis.document?.querySelector?.('.m-tab-panel[data-tab="dataset"] [data-dd-hero-wrap][data-mode="quadrant"]');
      const svg = wrap?.querySelector?.('[data-dd-hero-svg]');
      const st = wrap?._ddChartState;
      const historyGroup = svg?.querySelector?.('[data-dd-history]');
      if (!svg || !st || st.kind !== 'scatter' || !historyGroup) return;

      const isQuadrant = svg.getAttribute?.('data-dd-svg-kind') === 'quadrant';
      const targetId = isQuadrant
        ? (wrap._ddPinnedDot?.image_id
          || wrap._ddHoverDot?.image_id
          || (this._datasetDiagHoverPreview?.kind === 'image' ? this._datasetDiagHoverPreview.imageId : ''))
        : '';

      if (!targetId) {
        wrap._ddActiveTrajPixels = null;
        wrap._ddTrajRenderCache = null;
        historyGroup.innerHTML = '';
        const hadFocus = svg.classList?.contains?.('has-traj-focus');
        svg.classList?.remove?.('has-traj-focus');
        const prevActive = wrap._ddTrajActiveEls;
        if (Array.isArray(prevActive)) {
          for (let i = 0; i < prevActive.length; i++) {
            prevActive[i]?.classList?.remove?.('is-traj-active');
          }
          wrap._ddTrajActiveEls = null;
        } else if (hadFocus || !svg.classList?.contains) {
          svg.querySelectorAll?.('.is-traj-active')?.forEach?.(el => el.classList?.remove?.('is-traj-active'));
        }
        return;
      }

      if (!opts?.skipDomScan) {
        const hadFocus = !!svg.classList?.contains?.('has-traj-focus');
        svg.classList?.add?.('has-traj-focus');
        const dotsGroup = (wrap._ddSvgRefs?.svg === svg ? wrap._ddSvgRefs.dotsGroup : null) || svg.querySelector?.('.m-dd-dots');
        const bindings = this._ddGetDotMaps(svg, wrap, dotsGroup);
        if (bindings) {
          const nextActive = [];
          const dotEl = bindings.dotMap.get(targetId);
          const ringEl = bindings.ringMap.get(targetId);
          if (dotEl) nextActive.push(dotEl);
          if (ringEl) nextActive.push(ringEl);
          const prevActive = wrap._ddTrajActiveEls;
          if (Array.isArray(prevActive)) {
            for (let i = 0; i < prevActive.length; i++) {
              const el = prevActive[i];
              if (el && el !== dotEl && el !== ringEl) el.classList?.remove?.('is-traj-active');
            }
          } else if (hadFocus || !svg.classList?.contains) {
            svg.querySelectorAll?.('.is-traj-active')?.forEach?.(el => {
              if (el !== dotEl && el !== ringEl) el.classList?.remove?.('is-traj-active');
            });
          }
          for (let i = 0; i < nextActive.length; i++) {
            nextActive[i].classList?.add?.('is-traj-active');
          }
          wrap._ddTrajActiveEls = nextActive;
        } else {
          const nextActive = [];
          svg.querySelectorAll?.('.m-dd-dot, .m-dd-dot-nan-ring')?.forEach?.(el => {
            const on = el.dataset?.ddImageId === targetId;
            el.classList?.toggle?.('is-traj-active', on);
            if (on) nextActive.push(el);
          });
          wrap._ddTrajActiveEls = nextActive;
        }
      }

      const mapX = opts?.toX || st.liveScale?.toX || st.toX;
      const mapY = opts?.toY || st.liveScale?.toY || st.toY;
      if (typeof mapX !== 'function' || typeof mapY !== 'function') {
        wrap._ddActiveTrajPixels = null;
        wrap._ddTrajRenderCache = null;
        historyGroup.innerHTML = '';
        return;
      }

      const source = this._datasetDiagSource?.();
      const cacheKey = source ? this._datasetDiagDetailCacheKey?.(source, targetId) : '';
      const freshDetail = cacheKey ? this._datasetDiagDetailCache?.get?.(cacheKey) : null;
      if (!freshDetail && !opts?.toX) this._prefetchDatasetDiagPreviewDetail?.(targetId);
      const detail = freshDetail || (source ? this._datasetDiagFallbackDetail?.(source, targetId) : null);
      const traj = Array.isArray(detail?.trajectory) ? detail.trajectory : [];
      const pts = traj
        .filter(p => Number.isFinite(p?.mean_residual) && Number.isFinite(p?.slope))
        .map(p => {
          const spec = this._ddScatterDotSpec ? this._ddScatterDotSpec(p.status) : { r: 4.0 };
          return {
            ...p,
            px: mapX(p.mean_residual),
            py: mapY(p.slope),
            r: spec.r,
            color: this._ddStatusDotColor(p.status),
          };
        });
      const n = pts.length;
      if (n < 2) {
        wrap._ddActiveTrajPixels = null;
        wrap._ddTrajRenderCache = null;
        historyGroup.innerHTML = '';
        return;
      }

      wrap._ddActiveTrajPixels = pts.map(p => ({ cx: p.px, cy: p.py }));

      const parts = [];
      for (let i = 0; i < n - 1; i++) {
        const a = pts[i];
        const b = pts[i + 1];
        const op = (0.26 + 0.44 * ((i + 1) / (n - 1))).toFixed(2);
        parts.push(
          `<line class="m-dd-hist-seg" x1="${a.px.toFixed(1)}" y1="${a.py.toFixed(1)}" x2="${b.px.toFixed(1)}" y2="${b.py.toFixed(1)}" style="stroke:${b.color};opacity:${op}"/>`
        );
      }
      for (let i = 0; i < n - 1; i++) {
        const p = pts[i];
        const op = (0.24 + 0.26 * (i / Math.max(1, n - 2))).toFixed(2);
        parts.push(
          `<circle class="m-dd-hist-node" cx="${p.px.toFixed(1)}" cy="${p.py.toFixed(1)}" r="${p.r.toFixed(1)}" style="fill:${p.color};opacity:${op}"/>`
        );
      }

      const epWord = this.tMonitor('ddEpochLabel');
      const placed = [];
      const chosenLabelIndices = [];
      const tryLabel = (idx, minDx, minDy = 14) => {
        const p = pts[idx];
        const minX = st.padL + 24;
        const maxX = Math.max(minX, st.padL + st.plotW - 24);
        const lx = Math.max(minX, Math.min(maxX, p.px));
        const ly = Math.max(st.padT + 10, p.py - (p.r + 4.5));
        if (placed.some(q => Math.abs(q.x - lx) < minDx && Math.abs(q.y - ly) < minDy)) return;
        placed.push({ x: lx, y: ly });
        chosenLabelIndices.push(idx);
        const op = (0.58 + 0.32 * (idx / (n - 1))).toFixed(2);
        parts.push(
          `<text class="m-dd-hist-label m-dd-text-halo" x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" style="opacity:${op}">${this.esc(epWord)} ${p.epoch}</text>`
        );
      };

      tryLabel(0, 0, 0);
      tryLabel(n - 1, 44, 14);
      for (let i = 1; i < n - 1; i++) {
        if (pts[i].status !== pts[i - 1].status) tryLabel(i, 52, 15);
      }
      for (let i = 1; i < n - 1; i++) {
        tryLabel(i, 52, 15);
      }

      historyGroup.innerHTML = parts.join('');
      if (typeof historyGroup.querySelectorAll === 'function') {
        const segEls = Array.from(historyGroup.querySelectorAll('.m-dd-hist-seg'));
        const nodeEls = Array.from(historyGroup.querySelectorAll('.m-dd-hist-node'));
        const textEls = Array.from(historyGroup.querySelectorAll('.m-dd-hist-label'));
        const labelInfos = chosenLabelIndices.map((idx, i) => (textEls[i] ? { idx, el: textEls[i] } : null)).filter(Boolean);
        wrap._ddTrajRenderCache = {
          targetId,
          pts,
          segEls,
          nodeEls,
          labelInfos,
          padL: st.padL,
          plotW: st.plotW,
          padT: st.padT,
        };
      }
      if (!opts?.toX && !opts?.skipPopReposition && wrap._ddPinnedDot && !wrap._ddPopHovered && !wrap._ddPan?.active && !wrap._ddPopDetached && !wrap._ddZoomAnimRaf) {
        this._ddUpdatePinnedPopPosition?.(wrap, { wasHidden: false });
      }
    },

    _pinDatasetDiagScatterCard(wrap, dot) {
      if (!wrap || !dot) return;
      const svg = wrap.querySelector?.('[data-dd-hero-svg]');
      if (!svg) return;
      const t = k => this.tMonitor(k);
      const stage = wrap.querySelector?.('[data-dd-hero-stage]');
      const pop = wrap.querySelector?.('[data-dd-preview-pop]');
      const prevId = wrap._ddPinnedDot?.image_id || '';
      const dotChanged = prevId !== dot.image_id;

      wrap._ddHoverZone = null;
      wrap._ddPinnedDot = dot;
      wrap._ddHoverDot = dot;
      wrap._ddActiveDot = dot;
      this._ddSyncActiveDotState(wrap);
      wrap._ddPopDetached = false;
      wrap._ddPopRepositionPending = false;
      wrap.classList?.add?.('is-hovering');
      stage?.classList?.add?.('has-preview-snap');
      this._ddSyncScatterFocusVisuals(wrap, svg, dot);

      if (dotChanged) {
        this._prefetchDatasetDiagPreviewDetail?.(dot.image_id);
        this._syncDatasetDiagNoiseOverlay?.();
      }
      this._syncDatasetDiagScatterTrajectory(wrap, { skipPopReposition: true });
      if (pop) {
        const wasPopHidden = !!pop.hidden;
        this._ddPopulatePreviewPop(pop, dot, t);
        pop.classList?.add?.('is-pinned');
        pop.hidden = false;
        this._ddUpdatePinnedPopPosition(wrap, { wasHidden: wasPopHidden });
      }
      this._updateDatasetDiagPinTether(wrap);
      this._syncDatasetDiagStatusHighlight?.(wrap.closest?.('.m-tab-panel[data-tab="dataset"]'));
    },

    _unpinDatasetDiagScatterCard(wrapArg) {
      const wrap = wrapArg
        || globalThis.document?.querySelector?.('.m-tab-panel[data-tab="dataset"] [data-dd-hero-wrap][data-mode="quadrant"]');
      if (!wrap) return;
      wrap._ddPinnedDot = null;
      wrap._ddPopHovered = false;
      wrap._ddPopDetached = false;
      wrap._ddPopRepositionPending = false;
      wrap._ddActiveTrajPixels = null;
      wrap._ddTrajRenderCache = null;
      this._ddSyncActiveDotState(wrap);
      const pop = wrap.querySelector?.('[data-dd-preview-pop]');
      if (pop) {
        pop.classList?.remove?.('is-pinned', 'is-no-media', 'is-moving');
        pop._ddPopPlacement = null;
        pop._ddPopVAlign = null;
        pop.hidden = true;
      }
      const tether = wrap.querySelector?.('[data-dd-pin-tether]');
      tether?.setAttribute?.('display', 'none');
      this._clearDatasetDiagHeroHover(wrap);
    },

    _applyDatasetDiagScatterHover(wrap, best, forceRefresh = false) {
      if (!best) return;
      if (wrap._ddPinnedDot && !forceRefresh) {
        wrap._ddHoverDot = best;
        wrap._ddActiveDot = wrap._ddPinnedDot;
        this._ddSyncActiveDotState(wrap);
        return;
      }
      if (!forceRefresh && wrap._ddHoverDot === best && !wrap._ddPinnedDot && !wrap._ddChartState?.liveScale) return;
      const prevId = wrap._ddActiveDot?.image_id || '';
      const dotChanged = prevId !== best.image_id;
      const svg = wrap.querySelector('[data-dd-hero-svg]');
      if (!svg) return;
      const stage = wrap.querySelector('[data-dd-hero-stage]');
      const pop = wrap.querySelector('[data-dd-preview-pop]');
      wrap._ddHoverZone = null;
      wrap.classList.add('is-hovering');
      wrap._ddHoverDot = best;
      wrap._ddActiveDot = wrap._ddPinnedDot || best;
      this._ddSyncActiveDotState(wrap);
      stage?.classList.add('has-preview-snap');
      this._ddSyncScatterFocusVisuals(wrap, svg, wrap._ddActiveDot);
      if (pop && !wrap._ddPinnedDot) {
        pop.classList?.remove?.('is-pinned', 'is-moving');
        pop.hidden = true;
      }
      if (dotChanged) {
        this._prefetchDatasetDiagPreviewDetail?.(best.image_id);
        this._syncDatasetDiagNoiseOverlay?.();
      }
      this._syncDatasetDiagScatterTrajectory(wrap);
      if (dotChanged || forceRefresh) {
        this._syncDatasetDiagStatusHighlight?.(wrap.closest?.('.m-tab-panel[data-tab="dataset"]'));
      }
    },

    _refreshDatasetDiagActiveHover(wrap, opts = {}) {
      const st = wrap?._ddChartState;
      if (!st) return;
      if (st.kind === 'timestep' && wrap._ddActiveBar?.bin != null) {
        const nextBar = st.coords.find(c => c.bin === wrap._ddActiveBar.bin || (c.tFrom <= wrap._ddActiveBar.tFrom + 1e-6 && c.tTo >= wrap._ddActiveBar.tTo - 1e-6));
        if (!nextBar) this._clearDatasetDiagHeroHover(wrap);
        else this._ddApplyTimestepBinHover(wrap, nextBar, {
          excludedHover: Boolean(nextBar.excluded),
          focusX: nextBar.excluded ? (wrap._ddHoverMeta?.focusX ?? nextBar.xCenter) : nextBar.xCenter,
        });
        return;
      }
      if (st.kind === 'scatter' && wrap._ddPinnedDot?.image_id) {
        const nextDot = st.coords.find(pt => pt.image_id === wrap._ddPinnedDot.image_id);
        if (!nextDot) {
          this._unpinDatasetDiagScatterCard(wrap);
          return;
        }
        wrap._ddPinnedDot = nextDot;
        wrap._ddHoverDot = nextDot;
        wrap._ddActiveDot = nextDot;
        this._ddSyncActiveDotState(wrap);
        const svg = wrap.querySelector?.('[data-dd-hero-svg]');
        const pop = wrap.querySelector?.('[data-dd-preview-pop]');
        this._ddSyncScatterFocusVisuals(wrap, svg, nextDot);
        this._syncDatasetDiagScatterTrajectory(wrap, { skipPopReposition: true });
        if (pop) {
          this._ddPopulatePreviewPop(pop, nextDot, k => this.tMonitor(k));
          if (wrap._ddPan?.active) {
            wrap._ddPopDetached = true;
            pop.classList?.remove?.('is-moving');
          } else if (opts.settleAfterViewport) {
            wrap._ddPopDetached = true;
            this._ddSettlePinnedPopAfterViewportChange(wrap);
          } else if (wrap._ddPopHovered) {
            wrap._ddPopRepositionPending = true;
          } else if (wrap._ddPopDetached) {
            if (this._ddPinnedPopCoversDot(wrap, nextDot)) {
              wrap._ddPopDetached = false;
              wrap._ddPopRepositionPending = false;
              this._ddUpdatePinnedPopPosition(wrap, { wasHidden: !!pop.hidden, immediate: Boolean(opts.immediate) });
            }
          } else {
            wrap._ddPopRepositionPending = false;
            this._ddUpdatePinnedPopPosition(wrap, {
              wasHidden: !!pop.hidden,
              immediate: Boolean(opts.immediate),
            });
          }
        }
        this._updateDatasetDiagPinTether(wrap);
        this._syncDatasetDiagStatusHighlight?.(wrap.closest?.('.m-tab-panel[data-tab="dataset"]'));
        return;
      }
      if (st.kind === 'scatter' && (wrap._ddHoverDot?.image_id || wrap._ddActiveDot?.image_id)) {
        const hoverId = wrap._ddHoverDot?.image_id || wrap._ddActiveDot?.image_id;
        const nextDot = st.coords.find(pt => pt.image_id === hoverId);
        if (!nextDot) this._clearDatasetDiagHeroHover(wrap);
        else this._applyDatasetDiagScatterHover(wrap, nextDot, true);
      }
    },

    _updateDatasetDiagHeroHover(wrap, x, y) {
      const st = wrap._ddChartState;
      if (!st) return;

      if (st.kind === 'timestep') {
        if (!st.coords.length || x < st.padL - 4 || x > st.padL + st.plotW + 4) {
          this._clearDatasetDiagHeroHover(wrap);
          return;
        }
        const clampedX = Math.max(st.padL, Math.min(st.padL + st.plotW, x));
        const ratio = Math.max(0, Math.min(0.999999, (clampedX - st.padL) / Math.max(1, st.plotW)));
        const idx = Math.max(0, Math.min(st.coords.length - 1, Math.floor(ratio * st.coords.length)));
        const exact = st.coords[idx];
        if (!exact) {
          this._clearDatasetDiagHeroHover(wrap);
          return;
        }
        const targetBar = exact;
        const excludedHover = Boolean(exact.excluded);
        const focusX = excludedHover ? clampedX : exact.xCenter;
        if (wrap._ddActiveBar === targetBar && !excludedHover && wrap._ddHoverMeta?.excludedHover === false) return;
        this._ddApplyTimestepBinHover(wrap, targetBar, { excludedHover, focusX });
        return;
      }

      const stage = wrap.querySelector('[data-dd-hero-stage]');
      const best = this._ddHitTestScatterDot(st, x, y, wrap._ddLiveDotCoords);
      if (!best) {
        const zone = this._ddHitTestScatterZone(st, x, y);
        const nextZone = zone?.preset || null;
        const prevZone = wrap._ddHoverZone || null;
        wrap._ddHoverZone = nextZone;
        stage?.classList.toggle('has-zone-hover', !!nextZone);
        if (!wrap._ddPinnedDot) this._clearDatasetDiagHeroHover(wrap);
        if (prevZone !== nextZone) {
          this._syncDatasetDiagStatusHighlight?.(wrap.closest?.('.m-tab-panel[data-tab="dataset"]'));
        }
        return;
      }
      wrap._ddHoverZone = null;
      stage?.classList.remove('has-zone-hover');
      this._applyDatasetDiagScatterHover(wrap, best, false);
    },

    _clearDatasetDiagHeroHover(wrap) {
      if (!wrap._ddActiveDot && !wrap._ddHoverDot && !wrap._ddPinnedDot && !wrap._ddActiveBar) return;
      const hadDot = !!(wrap._ddActiveDot || wrap._ddHoverDot || wrap._ddPinnedDot);
      const stKind = wrap._ddChartState?.kind;
      wrap.classList.remove('is-hovering');
      wrap._ddActiveDot = null;
      wrap._ddHoverDot = null;
      wrap._ddPinnedDot = null;
      if (stKind === 'scatter') this._ddSyncActiveDotState(wrap);
      wrap._ddPopHovered = false;
      wrap._ddPopDetached = false;
      wrap._ddPopRepositionPending = false;
      wrap._ddActiveTrajPixels = null;
      wrap._ddTrajRenderCache = null;
      wrap._ddActiveBar = null;
      wrap._ddHoverMeta = null;
      wrap._ddPopAnchor = null;
      wrap.querySelector('[data-dd-hero-stage]')?.classList.remove('has-preview-snap');
      const svg = wrap.querySelector('[data-dd-hero-svg]');
      svg?.querySelector('[data-dd-crosshair]')?.setAttribute('display', 'none');
      svg?.querySelector('[data-dd-dot-focus]')?.setAttribute('display', 'none');
      svg?.querySelector('[data-dd-pin-tether]')?.setAttribute('display', 'none');
      const tsCh = svg?.querySelector('[data-dd-ts-crosshair]');
      if (tsCh) {
        tsCh.setAttribute('display', 'none');
        tsCh.classList?.remove?.('is-moving');
      }
      svg?.querySelector('[data-dd-ts-focus-base]')?.setAttribute('display', 'none');
      svg?.querySelector('[data-dd-ts-focus-comp]')?.setAttribute('display', 'none');
      svg?.querySelectorAll('.m-dd-ts-density-bar.is-hovered').forEach(el => el.classList.remove('is-hovered'));
      if (stKind === 'timestep') {
        wrap.querySelectorAll('[data-dd-zone-col]').forEach(el => el.classList.remove('is-zone-hover'));
      }
      const tipEl = wrap.querySelector('[data-dd-ts-tooltip]');
      if (tipEl) {
        tipEl.classList?.remove?.('is-moving');
        tipEl.hidden = true;
      }
      const pop = wrap.querySelector('[data-dd-preview-pop]');
      if (pop) {
        pop.classList?.remove?.('is-pinned', 'is-no-media', 'is-moving');
        pop._ddPopPlacement = null;
        pop._ddPopVAlign = null;
        pop.hidden = true;
      }
      if (hadDot && stKind === 'scatter') {
        const preview = this._datasetDiagHoverPreview;
        if (preview?.kind === 'image') this._prefetchDatasetDiagPreviewDetail?.(preview.imageId);
        else this._cancelDatasetDiagPreviewFetch?.();
        this._syncDatasetDiagScatterTrajectory?.(wrap);
        this._syncDatasetDiagNoiseOverlay?.();
        this._syncDatasetDiagStatusHighlight?.(wrap.closest?.('.m-tab-panel[data-tab="dataset"]'));
      }
    },
  };
})();
