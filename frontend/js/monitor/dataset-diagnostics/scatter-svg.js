/* 训练集诊断早期蜂群排布、相机更新与象限/早期 SVG 渲染；由 dataset-diagnostics/scatter.js 聚合。 */
(() => {
  window.datasetDiagnosticsScatterSvgMixin = {
    _ddDotOrderWeight(status) {
      if (status === 'non_finite') return 4;
      if (status === 'attention') return 3;
      if (status === 'learning') return 2;
      if (status === 'easy') return 1;
      return 0;
    },

    _ddPlaceEarlyBeeswarm(points, toX, midY, maxDy) {
      const placed = [];
      const sorted = points.slice().sort((a, b) =>
        (a.mean_residual - b.mean_residual) || String(a.image_id).localeCompare(String(b.image_id))
      );
      const yMin = midY - maxDy;
      const yMax = midY + maxDy;
      const pad = 1.6;
      const maxR = 5.2;
      let winStart = 0;
      const collidesNear = (near, cx, cy, r) => {
        for (let j = 0; j < near.length; j++) {
          const p = near[j];
          const minD = r + p.r + pad;
          const dx = cx - p.cx;
          const dy = cy - p.cy;
          if (dx * dx + dy * dy < minD * minD) return true;
        }
        return false;
      };
      for (let i = 0; i < sorted.length; i++) {
        const img = sorted[i];
        const cx = toX(img.mean_residual);
        const r = this._ddScatterDotSpec ? this._ddScatterDotSpec(img.status).r : 4.0;
        while (winStart < placed.length && (cx - placed[winStart].cx) >= r + maxR + pad) {
          winStart++;
        }
        const near = [];
        for (let j = winStart; j < placed.length; j++) {
          const p = placed[j];
          if ((cx - p.cx) < r + p.r + pad) near.push(p);
        }
        let cy = midY;
        if (collidesNear(near, cx, cy, r)) {
          const seed = parseInt(String(img.image_id || '0').slice(-4), 16) || i;
          const preferUp = (seed % 2) === 0;
          const cands = [];
          for (let j = 0; j < near.length; j++) {
            const p = near[j];
            const minD = r + p.r + pad + 0.25;
            const dx = cx - p.cx;
            const dy = Math.sqrt(Math.max(0, minD * minD - dx * dx));
            const top = p.cy - dy;
            const bot = p.cy + dy;
            if (top >= yMin && top <= yMax) cands.push(top);
            if (bot >= yMin && bot <= yMax) cands.push(bot);
          }
          cands.sort((a, b) => {
            const da = Math.abs(a - midY);
            const db = Math.abs(b - midY);
            if (Math.abs(da - db) > 1e-4) return da - db;
            return ((a < midY) === preferUp ? -1 : 1);
          });
          let bestCy = null;
          for (let k = 0; k < cands.length; k++) {
            if (!collidesNear(near, cx, cands[k], r)) {
              bestCy = cands[k];
              break;
            }
          }
          if (bestCy != null) {
            cy = bestCy;
          } else {
            const frac = ((seed % 97) / 96) * 2 - 1;
            cy = midY + frac * maxDy;
          }
        }
        placed.push({ ...img, cx, cy, r });
      }
      return placed;
    },

    _ddGetQuadrantPointSet(wrap, data, minCount) {
      const cache = wrap?._ddQuadPointCache;
      if (cache && cache.data === data && cache.minCount === minCount) return cache;
      const images = data.by_image || [];
      const points = images.filter(i => i.comparable_count >= minCount
        && Number.isFinite(i.mean_residual) && Number.isFinite(i.slope));
      if (!points.length) {
        const empty = { data, minCount, imagesCount: images.length, points, displayed: [], ordered: [], attCount: 0, lrnCount: 0 };
        if (wrap) wrap._ddQuadPointCache = empty;
        return empty;
      }
      let leftmost = points[0], rightmost = points[0], lowest = points[0], highest = points[0];
      let attCount = 0;
      let lrnCount = 0;
      const reference = data.thresholds?.converging_slope ?? -0.02;
      let attentionSlope = -Infinity, learningSlope = Infinity;
      for (const point of points) {
        if (point.mean_residual < leftmost.mean_residual) leftmost = point;
        if (point.mean_residual > rightmost.mean_residual) rightmost = point;
        if (point.slope < lowest.slope) lowest = point;
        if (point.slope > highest.slope) highest = point;
        if (point.status === 'attention') attCount++;
        else if (point.status === 'learning') lrnCount++;
        else continue;
        const threshold = point.converging_slope ?? reference;
        attentionSlope = Math.max(attentionSlope, threshold);
        learningSlope = Math.min(learningSlope, threshold);
      }
      const displayed = this._ddRepresentativePoints(points, 1000, [leftmost, rightmost, lowest, highest]);
      const ordered = displayed.slice().sort((a, b) => this._ddDotOrderWeight(a.status) - this._ddDotOrderWeight(b.status));
      const next = { data, minCount, imagesCount: images.length, points, displayed, ordered, leftmost, rightmost, lowest, highest, attCount, lrnCount,
        attentionSlope: Number.isFinite(attentionSlope) ? attentionSlope : reference,
        learningSlope: Number.isFinite(learningSlope) ? learningSlope : reference };
      if (wrap) wrap._ddQuadPointCache = next;
      return next;
    },

    _ddGetEarlyPointSet(wrap, data) {
      const cache = wrap?._ddEarlyPointCache;
      if (cache && cache.data === data) return cache;
      const images = data.by_image || [];
      const points = images.filter(i => Number.isFinite(i.mean_residual));
      if (!points.length) {
        const empty = { data, imagesCount: images.length, points, displayed: [], ordered: [], attCount: 0 };
        if (wrap) wrap._ddEarlyPointCache = empty;
        return empty;
      }
      let leftmost = points[0], rightmost = points[0];
      let attCount = 0;
      for (const point of points) {
        if (point.mean_residual < leftmost.mean_residual) leftmost = point;
        if (point.mean_residual > rightmost.mean_residual) rightmost = point;
        if (point.status === 'attention') attCount++;
      }
      const displayed = this._ddRepresentativePoints(points, 400, [leftmost, rightmost]);
      const ordered = displayed.slice().sort((a, b) => this._ddDotOrderWeight(a.status) - this._ddDotOrderWeight(b.status));
      const next = { data, imagesCount: images.length, points, displayed, ordered, leftmost, rightmost, attCount };
      if (wrap) wrap._ddEarlyPointCache = next;
      return next;
    },

    _ddResolveScatterHighLabel(padL, padT, plotW, plotH, xHigh, highText, attVisible, attText, convLabelY = null, topObstacles = [], obstacleOffsetX = 0) {
      const highW = this._estimateChartLabelWidth(highText, 10);
      const attW = attVisible ? this._estimateChartLabelWidth(attText, 10.5) : 0;
      const attLeft = padL + plotW - 6 - attW;
      const hitsObstacle = (left, right) => {
        if (attVisible && right + 8 > attLeft) return true;
        for (const obs of topObstacles) {
          if (obs && right + 6 > obstacleOffsetX + obs.left && left - 6 < obstacleOffsetX + obs.right) return true;
        }
        return false;
      };
      const rightStart = xHigh + 4;
      const rightCollidesConv = convLabelY != null && Math.abs((padT + 11) - convLabelY) < 12;
      const rightOverflows = xHigh > padL + plotW - 44 || (rightStart + highW > padL + plotW - 4);
      const rightBlocked = rightOverflows || rightCollidesConv || hitsObstacle(rightStart, rightStart + highW);

      const leftEnd = xHigh - 4;
      const leftStart = leftEnd - highW;
      const leftFitsBounds = leftStart >= padL + 4;
      const leftClearsTop = !hitsObstacle(leftStart, leftEnd);

      let x = rightStart;
      let y = padT + 11;
      let anchor = 'start';
      if (rightBlocked) {
        if (leftFitsBounds && leftClearsTop) {
          x = leftEnd;
          anchor = 'end';
        } else {
          y = padT + 25;
          if (convLabelY != null && Math.abs(y - convLabelY) < 12) {
            y = Math.min(padT + plotH - 6, convLabelY + 12);
          }
          if (!rightOverflows && rightStart + highW <= padL + plotW - 4 && (!attVisible || rightStart + highW + 8 <= attLeft || y >= padT + 25)) {
            x = rightStart;
            anchor = 'start';
          } else if (leftFitsBounds) {
            x = leftEnd;
            anchor = 'end';
          } else {
            x = Math.max(padL + 4 + highW, leftEnd);
            anchor = 'end';
          }
        }
      }
      return { x: x.toFixed(1), y: String(Math.round(y * 10) / 10), anchor };
    },

    _ddBuildScatterMetaSpec(kind, t, ptSet, data, padL, padT, plotW, plotH, hasZoom, layout, xHigh, toY, axisY, earlyTickY) {
      const highResVal = data.thresholds?.high_residual ?? 0.20;
      const attX = Math.max(padL, Math.min(padL + plotW, xHigh));
      const attW = Math.max(0, padL + plotW - attX);
      const showHighTick = xHigh >= padL + 8 && xHigh <= padL + plotW - 16;
      const highText = `+${Math.round(highResVal * 100)}%`;
      const attCount = ptSet.attCount || 0;

      if (kind === 'early') {
        const xDirItems = (!hasZoom && plotW > 220)
          ? [
              { text: t('ddQuadAxisResEasy'), x: padL + 2, y: padT + 11, anchor: 'start' },
              { text: t('ddQuadAxisResHard'), x: padL + plotW - 2, y: padT + plotH - 6, anchor: 'end' },
            ]
          : [];
        const topObstacles = xDirItems.length
          ? [{ left: padL + 2, right: padL + 2 + this._estimateChartLabelWidth(xDirItems[0].text, 10.5) }]
          : [];
        const attVisible = attW > 54;
        const attText = `${t('ddEarlyRight')}${attCount ? ' (' + attCount + ')' : ''}`;
        const highPos = this._ddResolveScatterHighLabel(padL, padT, plotW, plotH, xHigh, highText, attVisible, attText, null, topObstacles);
        const labelSpec = {
          high: {
            visible: showHighTick,
            x: highPos.x,
            y: highPos.y,
            anchor: highPos.anchor,
            text: highText,
          },
          att: {
            visible: attVisible,
            x: (padL + plotW - 6).toFixed(1),
            y: String(padT + 13),
            anchor: 'end',
            text: attText,
          },
        };
        labelSpec.html =
          (labelSpec.high.visible ? `<text class="m-dd-thresh-label m-dd-text-halo" data-dd-thresh-label="high" x="${labelSpec.high.x}" y="${labelSpec.high.y}" text-anchor="${labelSpec.high.anchor}">${this.esc(labelSpec.high.text)}</text>` : '')
          + (labelSpec.att.visible ? `<text class="is-alert m-dd-text-halo" data-dd-zone-label="attention" x="${labelSpec.att.x}" y="${labelSpec.att.y}" text-anchor="end">${this.esc(labelSpec.att.text)}</text>` : '');
        return { highResVal, convSlopeVal: 0, attX, attW, xDirItems, yDirItems: [], topObstacles, labelSpec };
      }

      const lrnCount = ptSet.lrnCount || 0;
      // The span between these cutoffs can contain both statuses at the same raw slope.
      const convSlopeVal = ptSet.attentionSlope;
      const learningSlopeVal = ptSet.learningSlope;
      const yConv = toY(convSlopeVal);
      const attH = Math.max(0, Math.min(padT + plotH, yConv) - padT);
      const lrnY = Math.max(padT, Math.min(padT + plotH, toY(learningSlopeVal)));
      const lrnH = Math.max(0, padT + plotH - lrnY);
      const showConvTick = attW > 28 && yConv >= padT + 14 && yConv <= padT + plotH - 8;
      const convLabelY = Math.abs(yConv - axisY) < 12 ? yConv + 11 : yConv - 4;
      const xDirItems = (!hasZoom && plotW > 220)
        ? [
            { text: t('ddQuadAxisResEasy'), x: padL + 2, y: layout.xDirY, anchor: 'start' },
            { text: t('ddQuadAxisResHard'), x: padL + plotW - 2, y: layout.xDirY, anchor: 'end' },
          ]
        : [];
      const attVisible = attW > 54 && attH > 20;
      const attText = `${t('ddQuadTopRight')}${attCount ? ' (' + attCount + ')' : ''}`;
      const lrnVisible = attW > 54 && lrnH > 20;
      const lrnText = `${t('ddQuadBottomRight')}${lrnCount ? ' (' + lrnCount + ')' : ''}`;
      let yDirItems = [];
      const topObstacles = [];
      if (!hasZoom && plotH > 140) {
        const slopeUpText = t('ddQuadAxisSlopeUp');
        const slopeDownText = t('ddQuadAxisSlopeDown');
        const slopeUpW = this._estimateChartLabelWidth(slopeUpText, 10.5);
        const slopeDownW = this._estimateChartLabelWidth(slopeDownText, 10.5);
        const maxYDirW = Math.max(slopeUpW, slopeDownW);
        const attW = attVisible ? this._estimateChartLabelWidth(attText, 10.5) : 0;
        const lrnW = lrnVisible ? this._estimateChartLabelWidth(lrnText, 10.5) : 0;
        const axisX = layout?.axisX ?? padL;
        const rightTopLimit = attVisible ? (padL + plotW - 6 - attW - 8) : (padL + plotW - 4);
        const rightBotLimit = lrnVisible ? (padL + plotW - 6 - lrnW - 8) : (padL + plotW - 4);
        const rightFits = (axisX + 7 + slopeUpW <= rightTopLimit) && (axisX + 7 + slopeDownW <= rightBotLimit);
        const leftFits = !layout?.yTicksRight && (axisX - 7 - maxYDirW >= padL + 4);
        const useLeft = (layout?.yDirOnLeft && leftFits) || (!rightFits && leftFits);
        const useRight = !useLeft && rightFits;
        if (useLeft || useRight) {
          const yDirX = useLeft ? -7 : 7;
          const yDirAnchor = useLeft ? 'end' : 'start';
          yDirItems = [
            { text: slopeUpText, x: yDirX, y: padT + 11, anchor: yDirAnchor },
            { text: slopeDownText, x: yDirX, y: padT + plotH - 4, anchor: yDirAnchor },
          ];
          // These labels translate with the Y axis throughout camera animations.
          topObstacles.push(useLeft
            ? { left: yDirX - slopeUpW, right: yDirX }
            : { left: yDirX, right: yDirX + slopeUpW });
        }
      }
      const highPos = this._ddResolveScatterHighLabel(
        padL, padT, plotW, plotH, xHigh, highText, attVisible, attText, showConvTick ? convLabelY : null, topObstacles, layout.axisX
      );
      const labelSpec = {
        high: {
          visible: showHighTick,
          x: highPos.x,
          y: highPos.y,
          anchor: highPos.anchor,
          text: highText,
        },
        conv: {
          visible: showConvTick,
          x: (attX + 4).toFixed(1),
          y: convLabelY.toFixed(1),
          anchor: 'start',
          text: convSlopeVal === learningSlopeVal ? this._ddFormatTickPct(convSlopeVal, 1)
            : this._ddFormatTickPct(learningSlopeVal, 1) + ' … ' + this._ddFormatTickPct(convSlopeVal, 1),
        },
        att: {
          visible: attVisible,
          x: (padL + plotW - 6).toFixed(1),
          y: String(padT + 13),
          anchor: 'end',
          text: attText,
        },
        lrn: {
          visible: lrnVisible,
          x: (padL + plotW - 6).toFixed(1),
          y: String(padT + plotH - 6),
          anchor: 'end',
          text: lrnText,
        },
      };
      labelSpec.html =
        (labelSpec.high.visible ? `<text class="m-dd-thresh-label m-dd-text-halo" data-dd-thresh-label="high" x="${labelSpec.high.x}" y="${labelSpec.high.y}" text-anchor="${labelSpec.high.anchor}">${this.esc(labelSpec.high.text)}</text>` : '')
        + (labelSpec.conv.visible ? `<text class="m-dd-thresh-label m-dd-text-halo" data-dd-thresh-label="conv" x="${labelSpec.conv.x}" y="${labelSpec.conv.y}" text-anchor="start">${this.esc(labelSpec.conv.text)}</text>` : '')
        + (labelSpec.att.visible ? `<text class="is-alert m-dd-text-halo" data-dd-zone-label="attention" x="${labelSpec.att.x}" y="${labelSpec.att.y}" text-anchor="end">${this.esc(labelSpec.att.text)}</text>` : '')
        + (labelSpec.lrn.visible ? `<text class="is-learning m-dd-text-halo" data-dd-zone-label="learning" x="${labelSpec.lrn.x}" y="${labelSpec.lrn.y}" text-anchor="end">${this.esc(labelSpec.lrn.text)}</text>` : '');
      return { highResVal, convSlopeVal, learningSlopeVal, attX, attW, attH, lrnY, lrnH, xDirItems, yDirItems, topObstacles, labelSpec };
    },

    _ddReflowEarlyBeeswarm(wrap, svg) {
      const st = wrap?._ddChartState;
      const ptSet = wrap?._ddEarlyPointCache;
      if (!st || st.kind !== 'scatter' || !ptSet || !ptSet.displayed?.length || typeof st.toX !== 'function') return;
      const midY = st.padT + st.plotH / 2;
      const maxDy = Math.max(24, st.plotH / 2 - 14);
      const placed = this._ddPlaceEarlyBeeswarm(ptSet.displayed, st.toX, midY, maxDy);
      const byId = new Map(placed.map(p => [p.image_id, p]));
      const refs = this._ddGetSvgRefs(svg, wrap);
      const bindings = this._ddEnsureDotBindings(svg, wrap, refs.dotsGroup, st.coords || [], true);
      const prevMap = wrap._ddPrevDotCoords || new Map();

      if (Array.isArray(st.coords)) {
        for (let i = 0; i < st.coords.length; i++) {
          const pt = st.coords[i];
          const next = byId.get(pt.image_id);
          if (!next) continue;
          pt.prevCy = pt.cy;
          pt.cx = next.cx;
          pt.cy = next.cy;
          const prevEntry = prevMap.get(pt.image_id);
          if (prevEntry) {
            prevEntry.cx = next.cx;
            prevEntry.cy = next.cy;
          } else {
            prevMap.set(pt.image_id, { cx: next.cx, cy: next.cy });
          }
        }
      }
      wrap._ddPrevDotCoords = prevMap;

      for (let i = 0; i < bindings.length; i++) {
        const b = bindings[i];
        const next = byId.get(b.id);
        if (!next) continue;
        b.prevCy = b.cy;
        b.nextCy = next.cy;
        b.cy = next.cy;
        const cxStr = next.cx.toFixed(1);
        const cyStr = next.cy.toFixed(1);
        if (b.dotEl) {
          b.dotEl.setAttribute('cx', cxStr);
          b.dotEl.setAttribute('cy', cyStr);
        }
        if (b.ringEl) {
          b.ringEl.setAttribute('cx', cxStr);
          b.ringEl.setAttribute('cy', cyStr);
        }
      }

      if (wrap._ddEarlyLayoutCache) {
        wrap._ddEarlyLayoutCache.coords = st.coords;
        if (wrap._ddCamera) {
          wrap._ddEarlyLayoutCache.xMin = wrap._ddCamera.xMin;
          wrap._ddEarlyLayoutCache.xMax = wrap._ddCamera.xMax;
        }
      }

      if (wrap._ddPinnedDot?.image_id) {
        const nextDot = st.coords?.find(pt => pt.image_id === wrap._ddPinnedDot.image_id);
        if (nextDot) {
          wrap._ddPinnedDot = nextDot;
          wrap._ddHoverDot = nextDot;
          wrap._ddActiveDot = nextDot;
          this._ddSyncScatterFocusVisuals?.(wrap, svg, nextDot);
          this._updateDatasetDiagPinTether?.(wrap, nextDot.cx, nextDot.cy, refs.tether);
        }
      }
    },

    _ddUpdateScatterCamera(wrap, stage, svg, options = {}) {
      const { kind, width, height, data, ptSet } = options;
      const t = k => this.tMonitor(k);
      const padL = 12, padR = 12;
      const padT = 8, padB = kind === 'quadrant' ? 10 : 20;
      const plotW = Math.max(120, width - padL - padR);
      const plotH = Math.max(kind === 'quadrant' ? 72 : 70, height - padT - padB);
      const isPanFrame = Boolean(wrap?._ddPan?.active);
      const stageEl = stage || wrap?.querySelector?.('[data-dd-hero-stage]');
      const isQuadrant = kind === 'quadrant';
      const dataChanged = wrap?._ddRenderedData !== data;
      if (dataChanged && isPanFrame) {
        if (wrap) wrap._ddPendingDataRefresh = true;
      } else if (dataChanged && !isPanFrame) {
        const renderOpts = {
          ...options,
          stageHeight: Math.round(options.stageHeight || stageEl?.clientHeight || 0),
          prevCamera: wrap?._ddCurrentCamera || wrap?._ddCamera || null,
          wantMotion: !!(options.animate && (!this._monitorMotionAllowed || this._monitorMotionAllowed())),
        };
        if (isQuadrant) {
          this._renderDatasetDiagQuadrantSvg(wrap, svg, data, width, t, renderOpts);
        } else {
          this._renderDatasetDiagEarlySvg(wrap, svg, data, width, t, renderOpts);
        }
        return;
      }
      const autoBounds = wrap._ddAutoBounds;
      const z = this.datasetDiagScatterZoom;
      const hasZoom = isQuadrant
        ? !!(z && Number.isFinite(z.xMin) && Number.isFinite(z.xMax)
            && Number.isFinite(z.yMin) && Number.isFinite(z.yMax)
            && z.xMax > z.xMin && z.yMax > z.yMin)
        : !!(z && Number.isFinite(z.xMin) && Number.isFinite(z.xMax) && (z.xMax - z.xMin) >= 0.0005);

      this._ddSyncZoomUi(wrap, stageEl, hasZoom);

      const xMin = hasZoom ? z.xMin : autoBounds.xMin;
      const xMax = hasZoom ? z.xMax : autoBounds.xMax;
      const yMin = isQuadrant ? (hasZoom ? z.yMin : autoBounds.yMin) : -1;
      const yMax = isQuadrant ? (hasZoom ? z.yMax : autoBounds.yMax) : 1;
      const xCfg = this._ddScatterAxisConfig('x');
      const yCfg = isQuadrant ? this._ddScatterAxisConfig('y') : null;
      const raw = wrap._ddDataBounds;
      const xCompressed = !hasZoom && (raw.xMax > xCfg.trigger || raw.xMin < -xCfg.trigger);
      const yCompressed = isQuadrant && !hasZoom && (raw.yMax > yCfg.trigger || raw.yMin < -yCfg.trigger);
      const symWX = xCompressed ? 1 : 0;
      const symWY = yCompressed ? 1 : 0;
      const zoomSig = hasZoom
        ? (isQuadrant
            ? [xMin.toFixed(5), xMax.toFixed(5), yMin.toFixed(5), yMax.toFixed(5)].join(':')
            : [xMin.toFixed(5), xMax.toFixed(5)].join(':'))
        : '';
      const boundsSig = isQuadrant
        ? `q|${hasZoom ? 'z' : 'a'}|${symWX}${symWY}|${xMin.toFixed(5)}|${xMax.toFixed(5)}|${yMin.toFixed(5)}|${yMax.toFixed(5)}`
        : `e|${hasZoom ? 'z' : 'a'}|${symWX}|${xMin.toFixed(5)}|${xMax.toFixed(5)}`;
      const scaleChanged = !!(wrap?._ddLastBoundsSig && wrap._ddLastBoundsSig !== boundsSig);
      wrap._ddLastBoundsSig = boundsSig;
      svg.setAttribute('data-dd-svg-zoom', zoomSig);
      svg.classList?.toggle?.('is-live-motion', false);

      const { toPx: toX, fromPx: fromX } = this._ddBuildAxisScale(xMin, xMax, xCfg.linThresh, xCfg.k, symWX, padL, plotW, false);
      const yScale = isQuadrant ? this._ddBuildAxisScale(yMin, yMax, yCfg.linThresh, yCfg.k, symWY, padT, plotH, true) : null;
      const toY = yScale ? yScale.toPx : null;
      const fromY = yScale ? yScale.fromPx : null;

      const midY = padT + plotH / 2;
      const earlyTickY = height - 6;
      const xZero = toX(0);
      const yZero = toY ? toY(0) : midY;
      const axisX = Math.max(padL, Math.min(padL + plotW, xZero));
      const axisY = toY ? Math.max(padT, Math.min(padT + plotH, yZero)) : midY;
      const showXZero = xZero >= padL + 12 && xZero <= padL + plotW - 12;
      const layout = this._ddComputeScatterAxisLayout(axisX, axisY, xZero, yZero, padL, padT, plotW, plotH, hasZoom);

      const xTicks = this._ddPickScatterTicks(
        xMin, xMax, xCompressed, xCfg.linThresh, 'x', toX,
        isQuadrant ? layout.xTickMinPx : (padL + 18),
        isQuadrant ? layout.xTickMaxPx : (padL + plotW - 18),
        (isQuadrant ? layout.showOriginZero : showXZero) ? axisX : null,
        42, plotW, []
      );
      const yTicks = isQuadrant
        ? this._ddPickScatterTicks(
            yMin, yMax, yCompressed, yCfg.linThresh, 'y', toY,
            layout.yTickMinPx, layout.yTickMaxPx, layout.showOriginZero ? axisY : null, 24, plotH, []
          )
        : [];

      const highResVal = data.thresholds?.high_residual ?? 0.20;
      const xHigh = toX(highResVal);
      const meta = this._ddBuildScatterMetaSpec(kind, t, ptSet, data, padL, padT, plotW, plotH, hasZoom, layout, xHigh, toY, axisY, earlyTickY);
      const targetCamera = { kind, xMin, xMax, symW_X: symWX, yMin, yMax, symW_Y: symWY };

      const zones = this._ddBuildChartZones(kind, padL, padT, plotW, plotH, meta);

      const refs = this._ddGetSvgRefs(svg, wrap);

      const commitCameraFrame = (reflowEarly = false, refreshOpts = null) => {
        const prevChart = wrap._ddChartState;
        const activeData = (dataChanged && isPanFrame && wrap?._ddRenderedData) ? wrap._ddRenderedData : data;
        const ordered = (dataChanged && isPanFrame && prevChart?.coords) ? prevChart.coords : ptSet.ordered;
        let coords = prevChart?.coords;
        const bindings = this._ddEnsureDotBindings(svg, wrap, refs.dotsGroup, coords && coords.length === ordered.length ? coords : ordered, !isQuadrant, activeData);

        if (!isQuadrant && reflowEarly) {
          const maxDy = Math.max(24, plotH / 2 - 14);
          const placed = this._ddPlaceEarlyBeeswarm(ptSet.displayed, toX, midY, maxDy);
          const byId = new Map(placed.map(p => [p.image_id, p]));
          if (!Array.isArray(coords) || coords.length !== ordered.length) {
            coords = ordered.map(img => {
              const p = byId.get(img.image_id);
              const spec = this._ddScatterDotSpec(img.status);
              const fill = this._ddStatusDotColor(img.status);
              const cx = p ? p.cx : toX(img.mean_residual);
              const cy = p ? p.cy : midY;
              return { ...img, cx, cy, prevCy: cy, r: spec.r, fill, cls: spec.cls };
            });
          } else {
            for (let i = 0; i < coords.length; i++) {
              const pt = coords[i];
              const p = byId.get(pt.image_id);
              pt.prevCy = pt.cy;
              pt.cx = p ? p.cx : toX(pt.mean_residual);
              pt.cy = p ? p.cy : midY;
            }
          }
          if (wrap._ddEarlyLayoutCache) {
            wrap._ddEarlyLayoutCache = { data, plotW, xMin, xMax, coords };
          }
        } else if (!Array.isArray(coords) || coords.length !== ordered.length) {
          coords = ordered.map((img, i) => {
            const spec = this._ddScatterDotSpec(img.status);
            const fill = this._ddStatusDotColor(img.status);
            const cx = toX(img.mean_residual);
            const cy = toY ? toY(img.slope) : (bindings[i]?.cy ?? midY);
            return { ...img, cx, cy, prevCy: cy, r: spec.r, fill, cls: spec.cls };
          });
        } else {
          for (let i = 0; i < coords.length; i++) {
            const pt = coords[i];
            pt.cx = toX(pt.mean_residual);
            if (toY) pt.cy = toY(pt.slope);
          }
        }

        const prevMap = wrap._ddPrevDotCoords || new Map();
        for (let i = 0; i < coords.length; i++) {
          const d = coords[i];
          const b = bindings[i];
          const cxStr = d.cx.toFixed(1);
          const cyStr = d.cy.toFixed(1);
          if (b) {
            b.cy = d.cy;
            b.prevCy = d.cy;
            b.nextCy = d.cy;
            if (b.dotEl) {
              b.dotEl.setAttribute('cx', cxStr);
              if (isQuadrant || reflowEarly) b.dotEl.setAttribute('cy', cyStr);
            }
            if (b.ringEl) {
              b.ringEl.setAttribute('cx', cxStr);
              if (isQuadrant || reflowEarly) b.ringEl.setAttribute('cy', cyStr);
            }
          }
          const prevEntry = prevMap.get(d.image_id);
          if (prevEntry) {
            prevEntry.cx = d.cx;
            prevEntry.cy = d.cy;
          } else {
            prevMap.set(d.image_id, { cx: d.cx, cy: d.cy });
          }
        }
        wrap._ddPrevDotCoords = prevMap;

        this._ddSyncGridPool(refs.gridGroup, xTicks, yTicks, padL, padT, plotW, plotH, toX, toY, '1');
        if (refs.bandsGroup) {
          if (symWX > 0.01 || symWY > 0.01) {
            const bandSlots = this._ddEnsureBandSlots(refs.bandsGroup, t);
            this._ddPatchBandSlots(
              bandSlots, padL, padT, plotW, plotH,
              xMin, xMax, yMin, yMax, symWX, symWY, toX, toY, layout,
              xCfg.linThresh, yCfg ? yCfg.linThresh : 1, isQuadrant, meta.attW > 54
            );
          } else {
            const bandSlots = refs.bandsGroup._ddCachedEmpty ? null : this._ddEnsureBandSlots(refs.bandsGroup, t);
            if (bandSlots) {
              for (const name of ['xPos', 'xNeg', 'yPos', 'yNeg']) bandSlots[name]?.g?.setAttribute?.('display', 'none');
            }
          }
        }

        this._ddSyncZoneElements(refs.zonesGroup, refs.zoneAttEl, refs.zoneLrnEl, kind, padT, plotH, meta);

        if (isQuadrant && refs.axisXGroup) refs.axisXGroup.style.transform = `translateY(${axisY.toFixed(1)}px)`;
        if (refs.axisYGroup) refs.axisYGroup.style.transform = `translateX(${axisX.toFixed(1)}px)`;
        this._ddSyncAxisTicksPool(
          isQuadrant ? refs.axisXTicks : refs.axesGroup,
          kind, 'x', xTicks, meta.xDirItems,
          { toPx: toX, minPx: isQuadrant ? layout.xTickMinPx : (padL + 18), maxPx: isQuadrant ? layout.xTickMaxPx : (padL + plotW - 18), tickY: layout.xTickY, earlyTickY },
          '1'
        );
        if (isQuadrant && refs.axisYTicks) {
          this._ddSyncAxisTicksPool(
            refs.axisYTicks, 'quadrant', 'y', yTicks, meta.yDirItems,
            { toPx: toY, minPx: layout.yTickMinPx, maxPx: layout.yTickMaxPx, tickX: layout.yTickX, tickAnchor: layout.yTickAnchor },
            '1'
          );
        }
        if (refs.axisOrigin) {
          refs.axisOrigin.style.transform = `translate(${axisX.toFixed(1)}px,${(isQuadrant ? axisY : earlyTickY).toFixed(1)}px)`;
          refs.axisOrigin.style.opacity = (isQuadrant ? layout.showOriginZero : showXZero) ? '1' : '0';
          if (isQuadrant && refs.originTextEl) {
            refs.originTextEl.setAttribute('x', String(layout.originX));
            refs.originTextEl.setAttribute('y', String(layout.originY));
            refs.originTextEl.setAttribute('text-anchor', layout.originAnchor);
          }
        }
        this._ddSyncLabelsPool(refs.labelsGroup, kind, meta.labelSpec);

        this._ddCommitScatterState(wrap, targetCamera,
          { kind: 'scatter', width, height, padL, padR, padT, plotW, plotH, axisX, axisY, coords, zones, toX, toY, fromX, fromY });

        if (wrap._ddPinnedDot?.image_id) {
          if (isPanFrame) {
            const nextDot = coords.find(pt => pt.image_id === wrap._ddPinnedDot.image_id);
            if (nextDot) {
              wrap._ddPinnedDot = nextDot;
              wrap._ddHoverDot = nextDot;
              wrap._ddActiveDot = nextDot;
              this._ddSyncActiveDotState(wrap);
              wrap._ddPopDetached = true;
              this._ddSyncScatterFocusVisuals(wrap, svg, nextDot, null, null, refs);
              if (isQuadrant && !this._ddUpdateScatterTrajectoryInPlace(wrap, toX, toY)) {
                this._syncDatasetDiagScatterTrajectory(wrap, { toX, toY, skipDomScan: true });
              }
              this._updateDatasetDiagPinTether(wrap, nextDot.cx, nextDot.cy, refs.tether);
            }
          } else {
            this._refreshDatasetDiagActiveHover?.(wrap, refreshOpts || (scaleChanged ? { settleAfterViewport: true } : undefined));
          }
        }
      };

      const isWheelActive = Boolean(options.cameraMode === 'wheel' && wrap._ddWheelCamState && wrap._ddZoomAnimRaf && wrap._ddWheelCamState.kind === kind);
      if (isWheelActive) {
        const curCoords = wrap._ddChartState?.coords || ptSet.ordered;
        const pinnedId = wrap._ddPinnedDot?.image_id || '';
        const pinnedSpec = pinnedId ? (curCoords.find(c => c.image_id === pinnedId) || null) : null;
        this._ddRetargetWheelCameraAnim(wrap, svg, {
          kind, width, height, padL, padT, plotW, plotH, hasZoom, t,
          highResVal: meta.highResVal, convSlopeVal: meta.convSlopeVal, learningSlopeVal: meta.learningSlopeVal,
          linX: xCfg.linThresh, linY: yCfg ? yCfg.linThresh : 1,
          earlyTickY, xCfg, yCfg, targetCamera,
          xTicks, yTicks, xDirItems: meta.xDirItems, yDirItems: meta.yDirItems,
          topObstacles: meta.topObstacles || [],
          labelSpec: meta.labelSpec, pinnedSpec,
          commitFinal: () => commitCameraFrame(!isQuadrant, { settleAfterViewport: true }),
        });
        return;
      }

      if (isPanFrame) {
        commitCameraFrame(false, null);
        return;
      }

      const prevCam = this._ddStopScatterCameraAnim?.(wrap, svg) || wrap?._ddCurrentCamera || wrap?._ddCamera || null;
      const canCameraRaf = scaleChanged
        && options.animate
        && prevCam
        && prevCam.kind === kind
        && (!this._monitorMotionAllowed || this._monitorMotionAllowed())
        && typeof globalThis.requestAnimationFrame === 'function';

      if (canCameraRaf) {
        wrap._ddTargetCamera = targetCamera;
        const curCoords = wrap._ddChartState?.coords || ptSet.ordered;
        const dotBindings = this._ddEnsureDotBindings(svg, wrap, refs.dotsGroup, curCoords, !isQuadrant);
        let animX;
        let animY = null;
        if (options.cameraMode !== 'wheel') {
          animX = this._ddMakeAxisAnimator(prevCam.xMin, prevCam.xMax, prevCam.symW_X, xMin, xMax, symWX, xCfg.linThresh, xCfg.k, padL, plotW, false);
          if (isQuadrant) {
            animY = this._ddMakeAxisAnimator(prevCam.yMin, prevCam.yMax, prevCam.symW_Y, yMin, yMax, symWY, yCfg.linThresh, yCfg.k, padT, plotH, true);
          } else {
            // One-shot non-wheel reset in early mode: compute target beeswarm once so dots glide smoothly in Y too.
            const maxDy = Math.max(24, plotH / 2 - 14);
            const placed = this._ddPlaceEarlyBeeswarm(ptSet.displayed, toX, midY, maxDy);
            const byId = new Map(placed.map(p => [p.image_id, p]));
            for (let i = 0; i < dotBindings.length; i++) {
              const b = dotBindings[i];
              const next = byId.get(b.id);
              if (next) {
                b.prevCy = b.cy;
                b.nextCy = next.cy;
              }
            }
            for (let i = 0; i < curCoords.length; i++) {
              const pt = curCoords[i];
              const next = byId.get(pt.image_id);
              if (next) {
                pt.prevCy = pt.cy;
                pt.cy = next.cy;
              }
            }
          }
        }
        const pinnedId = wrap._ddPinnedDot?.image_id || '';
        const pinnedSpec = pinnedId ? (curCoords.find(c => c.image_id === pinnedId) || null) : null;
        this._ddStartScatterCameraAnim(svg, wrap, {
          kind, width, height, padL, padT, plotW, plotH, hasZoom, t,
          highResVal: meta.highResVal, convSlopeVal: meta.convSlopeVal, learningSlopeVal: meta.learningSlopeVal,
          linX: xCfg.linThresh, linY: yCfg ? yCfg.linThresh : 1,
          earlyTickY, xCfg, yCfg, fromCam: prevCam, targetCamera,
          animX, animY, dotBindings, coords: curCoords, pinnedSpec,
          xTicks, yTicks, xDirItems: meta.xDirItems, yDirItems: meta.yDirItems,
          topObstacles: meta.topObstacles || [],
          labelSpec: meta.labelSpec,
          durationMs: options.durationMs,
          cameraMode: options.cameraMode || '',
          commitFinal: () => commitCameraFrame(!isQuadrant, { settleAfterViewport: true }),
        });
        return;
      }

      commitCameraFrame(!isQuadrant, null);
    },

    _ddSyncZoneElements(zonesGroup, zoneAttEl, zoneLrnEl, kind, padT, plotH, meta) {
      if (kind === 'quadrant') {
        const attOk = meta.attW > 4 && meta.attH > 4;
        const lrnOk = meta.attW > 4 && meta.lrnH > 4;
        if (zoneAttEl) this._ddSetZoneRectGeom(zoneAttEl, meta.attX, padT, meta.attW, meta.attH, attOk);
        else this._ddReconcileZoneRect(zonesGroup, 'attention', meta.attX, padT, meta.attW, meta.attH, attOk);
        if (zoneLrnEl) this._ddSetZoneRectGeom(zoneLrnEl, meta.attX, meta.lrnY, meta.attW, meta.lrnH, lrnOk);
        else this._ddReconcileZoneRect(zonesGroup, 'learning', meta.attX, meta.lrnY, meta.attW, meta.lrnH, lrnOk);
        return { attOk, lrnOk };
      }
      const attOk = meta.attW > 4;
      if (zoneAttEl) this._ddSetZoneRectGeom(zoneAttEl, meta.attX, padT, meta.attW, plotH, attOk);
      else this._ddReconcileZoneRect(zonesGroup, 'attention', meta.attX, padT, meta.attW, plotH, attOk);
      return { attOk, lrnOk: false };
    },

    _ddCommitScatterState(wrap, targetCamera, chartGeom, data = null) {
      if (wrap) {
        const prevChart = wrap._ddChartState;
        if (targetCamera) {
          wrap._ddCamera = targetCamera;
          wrap._ddCurrentCamera = targetCamera;
          wrap._ddTargetCamera = targetCamera;
        }
        if (data !== null) {
          wrap._ddRenderedData = data;
          if (this.datasetDiagData === data) wrap._ddPendingDataRefresh = false;
        }
        wrap._ddChartState = {
          ...chartGeom,
          liveScale: null,
          liveZones: null,
          matchedIds: prevChart?.matchedIds || null,
          filterActive: !!prevChart?.filterActive,
        };
      }
    },

    _ddBuildChartZones(kind, padL, padT, plotW, plotH, meta) {
      const zones = [];
      if (kind === 'quadrant') {
        if (meta.attW > 4 && meta.attH > 4) zones.push({ preset: 'attention', x1: meta.attX, x2: padL + plotW, y1: padT, y2: padT + meta.attH, exclusiveBottom: true });
        if (meta.attW > 4 && meta.lrnH > 4) zones.push({ preset: 'learning', x1: meta.attX, x2: padL + plotW, y1: meta.lrnY, y2: padT + plotH });
      } else if (meta.attW > 4) {
        zones.push({ preset: 'attention', x1: meta.attX, x2: padL + plotW, y1: padT, y2: padT + plotH });
      }
      return zones;
    },

    _ddResetEmptyScatterSvg(wrap, stageEl, svg, width, height, t, emptyKey, imagesCount) {
      this._ddSyncZoomUi(wrap, stageEl, false);
      this._ddSetChartCoverage(wrap, t, 0, 0, imagesCount);
      ['data-dd-svg-kind', 'data-dd-svg-width', 'data-dd-svg-height', 'data-dd-svg-zoom'].forEach(a => svg.removeAttribute?.(a));
      svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
      svg.setAttribute('width', '100%');
      svg.setAttribute('height', String(height));
      svg.innerHTML = `<text class="is-sans" x="${width / 2}" y="${height / 2}" text-anchor="middle" fill="var(--text-tertiary)" font-size="12">${this.esc(t(emptyKey))}</text>`;
      if (wrap) {
        Object.assign(wrap, {
          _ddSvgRefs: null, _ddDotBindings: null, _ddFilterMatchedIds: null, _ddFilterGroup: null,
          _ddTrajActiveEls: null, _ddRenderedData: null, _ddPendingDataRefresh: false,
          _ddPrevDotCoords: null, _ddLastBoundsSig: '', _ddCamera: null, _ddCurrentCamera: null,
          _ddTargetCamera: null, _ddChartState: null,
        });
      }
    },

    _ddToggleScatterMotion(svg, wantLiveMotion) {
      if (wantLiveMotion && svg.classList && typeof svg.classList.add === 'function' && !svg.classList.contains?.('is-live-motion')) {
        svg.classList.add('is-live-motion');
        void svg.getBoundingClientRect?.();
      } else {
        svg.classList?.toggle?.('is-live-motion', wantLiveMotion);
      }
    },

    _ddScatterDotsHtml(coords) {
      return coords.map(d =>
        `<circle class="${d.cls}" data-dd-image-id="${this.esc(d.image_id)}" data-dd-status="${this.esc(d.status)}" cx="${d.cx.toFixed(1)}" cy="${d.cy.toFixed(1)}" r="${d.r.toFixed(1)}" style="fill:${d.fill}"/>`
        + (d.status === 'non_finite'
          ? `<circle class="m-dd-dot-nan-ring" data-dd-image-id="${this.esc(d.image_id)}" data-dd-status="non_finite" cx="${d.cx.toFixed(1)}" cy="${d.cy.toFixed(1)}" r="${(d.r + 3.2).toFixed(1)}"/>`
          : '')
      ).join('');
    },

    _ddFinalizeNewScatterSvg(wrap, svg, data, coords, targetCamera, chartState, options, dotOpts) {
      const prevMap = wrap?._ddPrevDotCoords || null;
      if (wrap) {
        Object.assign(wrap, {
          _ddSvgRefs: null, _ddDotBindings: null, _ddFilterMatchedIds: null, _ddFilterGroup: null,
          _ddTrajActiveEls: null, _ddRenderedData: data,
          _ddCamera: targetCamera, _ddCurrentCamera: targetCamera, _ddTargetCamera: targetCamera,
          _ddPrevDotCoords: new Map(coords.map(d => [d.image_id, { cx: d.cx, cy: d.cy }])),
        });
        if (this.datasetDiagData === data) wrap._ddPendingDataRefresh = false;
      }
      if (typeof svg.querySelector === 'function' && typeof globalThis.document?.createElementNS === 'function') {
        const newIds = prevMap ? new Set(coords.filter(d => !prevMap.has(d.image_id)).map(d => d.image_id)) : null;
        this._ddSpawnScatterPulses(svg.querySelector('.m-dd-pulses'), wrap, coords, newIds ? { ...dotOpts, newIds } : dotOpts);
      }
      wrap._ddChartState = chartState;
      this._syncDatasetDiagScatterFilter?.(wrap, { skipReorder: !!options.animate, skipPopReposition: true });
      this._refreshDatasetDiagActiveHover?.(wrap);
    },

    _renderDatasetDiagQuadrantSvg(wrap, svg, data, width, t, options = {}) {
      const measuredH = Math.round(options.stageHeight || wrap?.querySelector?.('[data-dd-hero-stage]')?.clientHeight || 0);
      const height = this._ddResolveScatterHeight(measuredH);
      const padL = 12, padR = 12, padT = 8, padB = 10;
      const plotW = Math.max(120, width - padL - padR);
      const plotH = Math.max(72, height - padT - padB);
      const canReconcile = this._ddCanReconcileSvg(svg, 'quadrant', width, height, '.m-dd-dots');
      const isPanFrame = Boolean(wrap?._ddPan?.active) && canReconcile;
      const dataChanged = wrap?._ddRenderedData !== data;
      if (isPanFrame && dataChanged && wrap?._ddRenderedData) {
        wrap._ddPendingDataRefresh = true;
        return;
      }
      const minCount = Number(data.thresholds?.min_count || 3);
      const ptSet = this._ddGetQuadrantPointSet(wrap, data, minCount);
      const { points, displayed, ordered, leftmost, rightmost, lowest, highest } = ptSet;

      const stageEl = wrap?.querySelector?.('[data-dd-hero-stage]');
      if (!points.length) {
        this._ddResetEmptyScatterSvg(wrap, stageEl, svg, width, height, t, 'ddNoQuadrantPoints', ptSet.imagesCount);
        return;
      }

      if (!isPanFrame) {
        this._ddSetChartCoverage(wrap, t, displayed.length, points.length, ptSet.imagesCount);
      }
      const highResVal = data.thresholds?.high_residual ?? 0.20;
      const autoBounds = this._ddResolveScatterAutoBounds(
        wrap,
        `q|${data.run_id || ''}|${minCount}`,
        {
          xMin: leftmost.mean_residual,
          xMax: rightmost.mean_residual,
          yMin: lowest.slope,
          yMax: highest.slope,
        },
        true,
        ptSet.learningSlope, plotW, plotH
      );
      let z = this.datasetDiagScatterZoom;
      const hasZoom = !!(z && Number.isFinite(z.xMin) && Number.isFinite(z.xMax)
        && Number.isFinite(z.yMin) && Number.isFinite(z.yMax) && z.xMax > z.xMin && z.yMax > z.yMin);
      const previous = wrap._ddChartState;
      if (hasZoom && previous?.toY && (previous.plotW !== plotW || previous.plotH !== plotH)) {
        z = this._ddFitScatterBounds(z, plotW, plotH, previous.plotW, previous.plotH, false);
        this.datasetDiagScatterZoom = z;
      }
      if (!isPanFrame) this._ddSyncZoomUi(wrap, stageEl, hasZoom);
      const xMin = hasZoom ? z.xMin : autoBounds.xMin;
      const xMax = hasZoom ? z.xMax : autoBounds.xMax;
      const yMin = hasZoom ? z.yMin : autoBounds.yMin;
      const yMax = hasZoom ? z.yMax : autoBounds.yMax;
      const xCfg = this._ddScatterAxisConfig('x');
      const yCfg = this._ddScatterAxisConfig('y');
      const raw = wrap._ddDataBounds;
      const xCompressed = !hasZoom && (raw.xMax > xCfg.trigger || raw.xMin < -xCfg.trigger);
      const yCompressed = !hasZoom && (raw.yMax > yCfg.trigger || raw.yMin < -yCfg.trigger);
      const symWX = xCompressed ? 1 : 0;
      const symWY = yCompressed ? 1 : 0;
      const zoomSig = hasZoom
        ? [xMin.toFixed(5), xMax.toFixed(5), yMin.toFixed(5), yMax.toFixed(5)].join(':')
        : '';
      const boundsSig = `q|${hasZoom ? 'z' : 'a'}|${symWX}${symWY}|${xMin.toFixed(5)}|${xMax.toFixed(5)}|${yMin.toFixed(5)}|${yMax.toFixed(5)}`;
      const scaleChanged = !!(wrap?._ddLastBoundsSig && wrap._ddLastBoundsSig !== boundsSig);
      if (wrap) wrap._ddLastBoundsSig = boundsSig;

      const { toPx: toX, fromPx: fromX } = this._ddBuildAxisScale(xMin, xMax, xCfg.linThresh, xCfg.k, symWX, padL, plotW, false);
      const { toPx: toY, fromPx: fromY } = this._ddBuildAxisScale(yMin, yMax, yCfg.linThresh, yCfg.k, symWY, padT, plotH, true);

      const xZero = toX(0);
      const yZero = toY(0);
      const axisX = Math.max(padL, Math.min(padL + plotW, xZero));
      const axisY = Math.max(padT, Math.min(padT + plotH, yZero));
      const layout = this._ddComputeScatterAxisLayout(axisX, axisY, xZero, yZero, padL, padT, plotW, plotH, hasZoom);

      const xHigh = toX(highResVal);
      const meta = this._ddBuildScatterMetaSpec('quadrant', t, ptSet, data, padL, padT, plotW, plotH, hasZoom, layout, xHigh, toY, axisY, 0);

      const coords = ordered.map(img => {
        const cx = toX(img.mean_residual);
        const cy = toY(img.slope);
        const spec = this._ddScatterDotSpec(img.status);
        const fill = this._ddStatusDotColor(img.status);
        return { ...img, cx, cy, r: spec.r, fill, cls: spec.cls };
      });

      const { attX, attW, attH, lrnY, lrnH } = meta;
      const attY = padT;
      const attShow = attW > 4 && attH > 4;

      const lrnX = attX;
      const lrnW = attW;
      const lrnShow = lrnW > 4 && lrnH > 4;

      const zones = [];
      if (attShow) zones.push({ preset: 'attention', x1: attX, x2: padL + plotW, y1: attY, y2: attY + attH, exclusiveBottom: true });
      if (lrnShow) zones.push({ preset: 'learning', x1: lrnX, x2: padL + plotW, y1: lrnY, y2: padT + plotH });

      const xTicks = this._ddPickScatterTicks(
        xMin, xMax, xCompressed, xCfg.linThresh, 'x', toX,
        layout.xTickMinPx, layout.xTickMaxPx, layout.showOriginZero ? axisX : null, 42, plotW,
        []
      );
      const yTicks = this._ddPickScatterTicks(
        yMin, yMax, yCompressed, yCfg.linThresh, 'y', toY,
        layout.yTickMinPx, layout.yTickMaxPx, layout.showOriginZero ? axisY : null, 24, plotH,
        []
      );

      const xDirHtml = (!hasZoom && plotW > 220)
        ? `<text class="m-dd-axis-dir" x="${padL + 2}" y="${layout.xDirY}" text-anchor="start">${this.esc(t('ddQuadAxisResEasy'))}</text>`
          + `<text class="m-dd-axis-dir" x="${padL + plotW - 2}" y="${layout.xDirY}" text-anchor="end">${this.esc(t('ddQuadAxisResHard'))}</text>`
        : '';
      const yDirHtml = meta.yDirItems.map(d =>
        `<text class="m-dd-axis-dir" x="${d.x}" y="${d.y}" text-anchor="${d.anchor}">${this.esc(d.text)}</text>`
      ).join('');
      const targetCamera = { kind: 'quadrant', xMin, xMax, symW_X: symWX, yMin, yMax, symW_Y: symWY };

      // Fast camera-only pan path: reuse dot nodes & cached points, skip reconcile/pulses/trails/filter DOM walk.
      if (isPanFrame) {
        this._ddUpdateScatterCamera(wrap, stageEl, svg, {
          ...options,
          kind: 'quadrant',
          width,
          height,
          data,
          ptSet,
        });
        return;
      }

      const bandsHtml = this._ddCompressedBandsHtml(
        t, padL, padT, plotW, plotH, xMin, xMax, yMin, yMax, symWX, symWY, toX, toY, layout, xCfg.linThresh, yCfg.linThresh, true, attShow
      );
      const gridLinesHtml = [
        ...xTicks.filter(tk => !tk.boundary).map(tk => `<line${tk.compressed ? ' class="is-compressed"' : ''} x1="${tk.px.toFixed(1)}" x2="${tk.px.toFixed(1)}" y1="${padT}" y2="${padT + plotH}"/>`),
        ...yTicks.filter(tk => !tk.boundary).map(tk => `<line${tk.compressed ? ' class="is-compressed"' : ''} x1="${padL}" x2="${padL + plotW}" y1="${tk.px.toFixed(1)}" y2="${tk.px.toFixed(1)}"/>`),
      ].join('');

      const xAxisTicksHtml = xTicks.map(tk =>
        `<line class="m-dd-axis-tick" x1="${tk.px.toFixed(1)}" x2="${tk.px.toFixed(1)}" y1="-3" y2="3"/>`
        + `<text x="${tk.px.toFixed(1)}" y="${layout.xTickY}" text-anchor="middle">${this.esc(tk.label)}</text>`
      ).join('') + xDirHtml;
      const yAxisTicksHtml = yTicks.map(tk =>
        `<line class="m-dd-axis-tick" x1="-3" x2="3" y1="${tk.px.toFixed(1)}" y2="${tk.px.toFixed(1)}"/>`
        + `<text x="${layout.yTickX}" y="${(tk.px + 3.5).toFixed(1)}" text-anchor="${layout.yTickAnchor}">${this.esc(tk.label)}</text>`
      ).join('') + yDirHtml;

      const zonesHtml = `<rect class="m-dd-alert-zone m-dd-zone-hit" data-dd-zone-preset="attention" x="${attX.toFixed(1)}" y="${attY.toFixed(1)}" width="${(attShow ? attW : 0).toFixed(1)}" height="${(attShow ? attH : 0).toFixed(1)}"/>`
        + `<rect class="m-dd-learn-zone m-dd-zone-hit" data-dd-zone-preset="learning" x="${lrnX.toFixed(1)}" y="${lrnY.toFixed(1)}" width="${(lrnShow ? lrnW : 0).toFixed(1)}" height="${(lrnShow ? lrnH : 0).toFixed(1)}"/>`;

      const quadLabelsHtml = meta.labelSpec.html;

      svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
      svg.setAttribute('width', '100%');
      svg.setAttribute('height', String(height));

      const clipId = 'm-dd-clip-q-' + (this.selectedRunDir ? 'h' : 'l');
      const dotOpts = { ...options, scaleChanged: scaleChanged || options.cameraWasMoving };
      if (this._ddCanReconcileSvg(svg, 'quadrant', width, height, '.m-dd-dots')) {
        svg.setAttribute('data-dd-svg-zoom', zoomSig);
        svg.classList?.toggle?.('is-zones-on', !!this.datasetDiagShowZones);
        const gridGroup = svg.querySelector('[data-dd-grid-lines]');
        const bandsGroup = svg.querySelector('[data-dd-compressed-bands]');
        const zonesGroup = svg.querySelector('[data-dd-zones]');
        const axisXGroup = svg.querySelector('[data-dd-axis-x-group]');
        const axisYGroup = svg.querySelector('[data-dd-axis-y-group]');
        const axisXTicks = svg.querySelector('[data-dd-axis-x-ticks]');
        const axisYTicks = svg.querySelector('[data-dd-axis-y-ticks]');
        const axisOrigin = svg.querySelector('[data-dd-axis-origin]');
        const labelsGroup = svg.querySelector('.m-dd-quad-labels');

        const commitStatic = (skipDotAnim = false, refreshOpts = null) => {
          const wantLiveMotion = Boolean(
            options.wantMotion
            && !skipDotAnim
            && options.cameraMode !== 'wheel'
            && !wrap?._ddPan?.active
          );
          this._ddToggleScatterMotion(svg, wantLiveMotion);
          this._ddSyncGridPool(gridGroup, xTicks, yTicks, padL, padT, plotW, plotH, toX, toY);
          this._ddPatchBandSlots(this._ddEnsureBandSlots(bandsGroup, t), padL, padT, plotW, plotH,
            xMin, xMax, yMin, yMax, symWX, symWY, toX, toY, layout, xCfg.linThresh, yCfg.linThresh, true, attShow);
          this._ddReconcileZoneRect(zonesGroup, 'attention', attX, attY, attW, attH, attShow);
          this._ddReconcileZoneRect(zonesGroup, 'learning', lrnX, lrnY, lrnW, lrnH, lrnShow);
          if (axisXGroup) axisXGroup.style.transform = `translateY(${axisY.toFixed(1)}px)`;
          if (axisYGroup) axisYGroup.style.transform = `translateX(${axisX.toFixed(1)}px)`;
          this._ddSyncAxisTicksPool(axisXTicks, 'quadrant', 'x', xTicks, meta.xDirItems,
            { minPx: layout.xTickMinPx, maxPx: layout.xTickMaxPx, tickY: layout.xTickY });
          this._ddSyncAxisTicksPool(axisYTicks, 'quadrant', 'y', yTicks, meta.yDirItems,
            { minPx: layout.yTickMinPx, maxPx: layout.yTickMaxPx, tickX: layout.yTickX, tickAnchor: layout.yTickAnchor });
          if (axisOrigin) {
            axisOrigin.style.transform = `translate(${axisX.toFixed(1)}px,${axisY.toFixed(1)}px)`;
            axisOrigin.style.opacity = layout.showOriginZero ? '1' : '0';
            const ot = axisOrigin.querySelector?.('text');
            if (ot) {
              ot.setAttribute('x', String(layout.originX));
              ot.setAttribute('y', String(layout.originY));
              ot.setAttribute('text-anchor', layout.originAnchor);
            }
          }
          this._ddSyncLabelsPool(labelsGroup, 'quadrant', meta.labelSpec);
          this._ddReconcileScatterDots(svg, wrap, coords, skipDotAnim ? { ...dotOpts, animate: false, data } : { ...dotOpts, data });
          this._ddCommitScatterState(wrap, targetCamera,
            { kind: 'scatter', width, height, padL, padR, padT, plotW, plotH, axisX, axisY, coords, zones, toX, toY, fromX, fromY }, data);
          this._syncDatasetDiagScatterFilter?.(wrap, { skipReorder: !!options.animate, skipPopReposition: true });
          const effectiveRefreshOpts = refreshOpts || (scaleChanged && !wrap?._ddPan?.active && wrap?._ddPinnedDot ? { settleAfterViewport: true } : undefined);
          this._refreshDatasetDiagActiveHover?.(wrap, effectiveRefreshOpts);
        };

        const prevCam = options.prevCamera;
        const canCameraRaf = (scaleChanged || options.cameraWasMoving)
          && options.animate
          && prevCam
          && prevCam.kind === 'quadrant'
          && (!this._monitorMotionAllowed || this._monitorMotionAllowed())
          && typeof globalThis.requestAnimationFrame === 'function';

        if (canCameraRaf) {
          svg.classList?.toggle?.('is-live-motion', false);
          if (wrap) wrap._ddTargetCamera = targetCamera;
          const animX = this._ddMakeAxisAnimator(prevCam.xMin, prevCam.xMax, prevCam.symW_X, xMin, xMax, symWX, xCfg.linThresh, xCfg.k, padL, plotW, false);
          const animY = this._ddMakeAxisAnimator(prevCam.yMin, prevCam.yMax, prevCam.symW_Y, yMin, yMax, symWY, yCfg.linThresh, yCfg.k, padT, plotH, true);
          const fx0 = animX(0);
          const fy0 = animY(0);
          const startCoords = coords.map(d => ({ ...d, cx: fx0.toPx(d.mean_residual), cy: fy0.toPx(d.slope) }));
          this._ddReconcileScatterDots(svg, wrap, startCoords, { ...dotOpts, data });
          this._ddCommitScatterState(wrap, null,
            { kind: 'scatter', width, height, padL, padR, padT, plotW, plotH, axisX, axisY, coords, zones, toX, toY, fromX, fromY }, data);
          this._syncDatasetDiagScatterFilter?.(wrap, { skipReorder: true, skipPopReposition: true });
          this._ddStartScatterCameraAnim(svg, wrap, {
            kind: 'quadrant',
            width, height, padL, padT, plotW, plotH, hasZoom, t,
            highResVal, convSlopeVal: meta.convSlopeVal, learningSlopeVal: meta.learningSlopeVal, linX: xCfg.linThresh, linY: yCfg.linThresh,
            xCfg, yCfg, fromCam: prevCam, targetCamera,
            animX, animY, coords, xTicks, yTicks,
            xDirItems: meta.xDirItems, yDirItems: meta.yDirItems, topObstacles: meta.topObstacles, labelSpec: meta.labelSpec,
            durationMs: options.durationMs,
            cameraMode: options.cameraMode || '',
            commitFinal: () => commitStatic(true, { settleAfterViewport: true }),
          });
          return;
        }
        commitStatic(false);
        return;
      }

      const dotsHtml = this._ddScatterDotsHtml(coords);

      svg.setAttribute('data-dd-svg-kind', 'quadrant');
      svg.setAttribute('data-dd-svg-width', String(width));
      svg.setAttribute('data-dd-svg-height', String(height));
      svg.setAttribute('data-dd-svg-zoom', zoomSig);
      svg.classList?.toggle?.('is-zones-on', !!this.datasetDiagShowZones);
      svg.innerHTML = `
        <defs>
          <clipPath id="${clipId}"><rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}"/></clipPath>
        </defs>
        <g data-dd-compressed-bands clip-path="url(#${clipId})">${bandsHtml}</g>
        <g class="m-dd-grid-lines" data-dd-grid-lines clip-path="url(#${clipId})">${gridLinesHtml}</g>
        <g data-dd-zones clip-path="url(#${clipId})">${zonesHtml}</g>
        <g class="m-dd-axis-group" data-dd-axis-x-group style="transform:translateY(${axisY.toFixed(1)}px)">
          <line class="m-dd-axis-line" x1="${padL}" x2="${padL + plotW}" y1="0" y2="0"/>
          <g data-dd-axis-x-ticks>${xAxisTicksHtml}</g>
        </g>
        <g class="m-dd-axis-group" data-dd-axis-y-group style="transform:translateX(${axisX.toFixed(1)}px)">
          <line class="m-dd-axis-line" x1="0" x2="0" y1="${padT}" y2="${padT + plotH}"/>
          <g data-dd-axis-y-ticks>${yAxisTicksHtml}</g>
        </g>
        <g class="m-dd-axis-origin" data-dd-axis-origin style="transform:translate(${axisX.toFixed(1)}px,${axisY.toFixed(1)}px);opacity:${layout.showOriginZero ? 1 : 0}">
          <text x="${layout.originX}" y="${layout.originY}" text-anchor="${layout.originAnchor}">0%</text>
        </g>
        <g class="m-dd-quad-labels">${quadLabelsHtml}</g>
        <g class="m-dd-crosshair" data-dd-crosshair display="none">
          <line data-dd-ch-x y1="${padT}" y2="${padT + plotH}"/>
          <line data-dd-ch-y x1="${padL}" x2="${padL + plotW}"/>
        </g>
        <g class="m-dd-history" data-dd-history clip-path="url(#${clipId})"></g>
        <g class="m-dd-trails" clip-path="url(#${clipId})"></g>
        <g class="m-dd-dots" clip-path="url(#${clipId})">${dotsHtml}</g>
        <g class="m-dd-pulses" clip-path="url(#${clipId})"></g>
        <line class="m-dd-pin-tether" data-dd-pin-tether display="none"/>
        <circle class="m-dd-dot-focus" data-dd-dot-focus r="7" display="none"/>`;
      this._ddFinalizeNewScatterSvg(wrap, svg, data, coords, targetCamera,
        { kind: 'scatter', width, height, padL, padR, padT, plotW, plotH, axisX, axisY, coords, zones, toX, toY, fromX, fromY, liveScale: null },
        options, dotOpts);
    },

    _renderDatasetDiagEarlySvg(wrap, svg, data, width, t, options = {}) {
      const measuredH = Math.round(options.stageHeight || wrap?.querySelector?.('[data-dd-hero-stage]')?.clientHeight || 0);
      const height = this._ddResolveScatterHeight(measuredH);
      const padL = 12, padR = 12, padT = 8, padB = 20;
      const plotW = Math.max(120, width - padL - padR);
      const plotH = Math.max(70, height - padT - padB);
      const canReconcile = this._ddCanReconcileSvg(svg, 'early', width, height, '.m-dd-dots');
      const isPanFrame = Boolean(wrap?._ddPan?.active) && canReconcile;
      const dataChanged = wrap?._ddRenderedData !== data;
      if (isPanFrame && dataChanged && wrap?._ddRenderedData) {
        wrap._ddPendingDataRefresh = true;
        return;
      }
      const ptSet = this._ddGetEarlyPointSet(wrap, data);
      const { points, displayed, leftmost, rightmost } = ptSet;

      const stageEl = wrap?.querySelector?.('[data-dd-hero-stage]');
      if (!points.length) {
        this._ddResetEmptyScatterSvg(wrap, stageEl, svg, width, height, t, 'ddNoReferencePoints', ptSet.imagesCount);
        return;
      }

      if (!isPanFrame) {
        this._ddSetChartCoverage(wrap, t, displayed.length, points.length, ptSet.imagesCount);
      }
      const autoBounds = this._ddResolveScatterAutoBounds(
        wrap,
        `e|${data.run_id || ''}`,
        { xMin: leftmost.mean_residual, xMax: rightmost.mean_residual },
        false
      );
      const z = this.datasetDiagScatterZoom;
      const hasZoom = !!(z && Number.isFinite(z.xMin) && Number.isFinite(z.xMax) && (z.xMax - z.xMin) >= 0.0005);
      if (!isPanFrame) this._ddSyncZoomUi(wrap, stageEl, hasZoom);
      const xMin = hasZoom ? z.xMin : autoBounds.xMin;
      const xMax = hasZoom ? z.xMax : autoBounds.xMax;
      const xCfg = this._ddScatterAxisConfig('x');
      const xCompressed = !hasZoom && (xMax > xCfg.trigger || xMin < -xCfg.trigger);
      const symWX = xCompressed ? 1 : 0;
      const zoomSig = hasZoom ? [xMin.toFixed(5), xMax.toFixed(5)].join(':') : '';
      const boundsSig = `e|${hasZoom ? 'z' : 'a'}|${symWX}|${xMin.toFixed(5)}|${xMax.toFixed(5)}`;
      const scaleChanged = !!(wrap?._ddLastBoundsSig && wrap._ddLastBoundsSig !== boundsSig);
      if (wrap) wrap._ddLastBoundsSig = boundsSig;

      const { toPx: toX, fromPx: fromX } = this._ddBuildAxisScale(xMin, xMax, xCfg.linThresh, xCfg.k, symWX, padL, plotW, false);

      const midY = padT + plotH / 2;
      const maxDy = Math.max(24, plotH / 2 - 14);
      const isWheelGesture = options.cameraMode === 'wheel';
      let coords;
      if ((isPanFrame || isWheelGesture) && wrap._ddChartState?.coords?.length === ptSet.ordered.length) {
        coords = wrap._ddChartState.coords;
        for (let i = 0; i < coords.length; i++) {
          coords[i].prevCy = coords[i].cy;
          coords[i].cx = toX(coords[i].mean_residual);
        }
      } else if (isPanFrame && wrap._ddEarlyLayoutCache?.data === data && wrap._ddEarlyLayoutCache.plotW === plotW && wrap._ddEarlyLayoutCache.coords?.length) {
        coords = wrap._ddEarlyLayoutCache.coords;
        for (let i = 0; i < coords.length; i++) {
          coords[i].prevCy = coords[i].cy;
          coords[i].cx = toX(coords[i].mean_residual);
        }
      } else {
        const placed = this._ddPlaceEarlyBeeswarm(displayed, toX, midY, maxDy);
        const ordered = placed.slice().sort((a, b) => this._ddDotOrderWeight(a.status) - this._ddDotOrderWeight(b.status));
        const prevMap = wrap?._ddPrevDotCoords;
        coords = ordered.map(img => {
          const spec = this._ddScatterDotSpec(img.status);
          const fill = this._ddStatusDotColor(img.status);
          const prevCy = prevMap?.get?.(img.image_id)?.cy ?? img.cy;
          return { ...img, prevCy, fill, cls: spec.cls };
        });
        if (wrap) wrap._ddEarlyLayoutCache = { data, plotW, xMin, xMax, coords };
      }

      if (isPanFrame) {
        this._ddUpdateScatterCamera(wrap, stageEl, svg, {
          ...options,
          kind: 'early',
          width,
          height,
          data,
          ptSet,
        });
        return;
      }

      const xZero = toX(0);
      const axisX = Math.max(padL, Math.min(padL + plotW, xZero));
      const showXZero = xZero >= padL + 12 && xZero <= padL + plotW - 12;
      const highResVal = data.thresholds?.high_residual ?? 0.20;
      const xHigh = toX(highResVal);
      const attX = Math.max(padL, Math.min(padL + plotW, xHigh));
      const zoneW = Math.max(0, padL + plotW - attX);
      const zoneShow = zoneW > 4;
      const zones = [];
      if (zoneShow) {
        zones.push({ preset: 'attention', x1: attX, x2: padL + plotW, y1: padT, y2: padT + plotH });
      }

      const earlyTickY = height - 6;
      const xTicks = this._ddPickScatterTicks(
        xMin, xMax, xCompressed, xCfg.linThresh, 'x', toX,
        padL + 18, padL + plotW - 18, showXZero ? axisX : null, 42, plotW,
        []
      );
      const bandsHtml = this._ddCompressedBandsHtml(
        t, padL, padT, plotW, plotH, xMin, xMax, -1, 1, symWX, 0, toX, null, null, xCfg.linThresh, 1, false, zoneShow
      );
      const gridLinesHtml = xTicks.filter(tk => !tk.boundary).map(tk =>
        `<line${tk.compressed ? ' class="is-compressed"' : ''} x1="${tk.px.toFixed(1)}" x2="${tk.px.toFixed(1)}" y1="${padT}" y2="${padT + plotH}"/>`
      ).join('');
      const meta = this._ddBuildScatterMetaSpec('early', t, ptSet, data, padL, padT, plotW, plotH, hasZoom, null, xHigh, null, midY, earlyTickY);
      const xDirHtml = meta.xDirItems.map(d =>
        `<text class="m-dd-axis-dir" x="${d.x}" y="${d.y}" text-anchor="${d.anchor}">${this.esc(d.text)}</text>`
      ).join('');
      const xTicksHtml = xTicks.map(tk =>
        `<text x="${tk.px.toFixed(1)}" y="${earlyTickY}" text-anchor="middle">${this.esc(tk.label)}</text>`
      ).join('') + xDirHtml;

      const zoneHtml = `<rect class="m-dd-alert-zone m-dd-zone-hit" data-dd-zone-preset="attention" x="${attX.toFixed(1)}" y="${padT}" width="${(zoneShow ? zoneW : 0).toFixed(1)}" height="${plotH.toFixed(1)}"/>`;
      const labelsHtml = meta.labelSpec.html;

      const targetCamera = { kind: 'early', xMin, xMax, symW_X: symWX, yMin: -1, yMax: 1, symW_Y: 0 };
      svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
      svg.setAttribute('width', '100%');
      svg.setAttribute('height', String(height));

      const clipId = 'm-dd-clip-e-' + (this.selectedRunDir ? 'h' : 'l');
      const dotOpts = { ...options, scaleChanged: scaleChanged || options.cameraWasMoving };
      if (this._ddCanReconcileSvg(svg, 'early', width, height, '.m-dd-dots')) {
        svg.setAttribute('data-dd-svg-zoom', zoomSig);
        svg.classList?.toggle?.('is-zones-on', !!this.datasetDiagShowZones);
        const gridGroup = svg.querySelector('[data-dd-grid-lines]');
        const bandsGroup = svg.querySelector('[data-dd-compressed-bands]');
        const zonesGroup = svg.querySelector('[data-dd-zones]');
        const axisYGroup = svg.querySelector('[data-dd-axis-y-group]');
        const axisOrigin = svg.querySelector('[data-dd-axis-origin]');
        const labelsGroup = svg.querySelector('.m-dd-quad-labels');
        const axesGroup = svg.querySelector('.m-chart-axes');

        const commitStatic = (skipDotAnim = false, refreshOpts = null) => {
          const wantLiveMotion = Boolean(
            options.wantMotion
            && !skipDotAnim
            && options.cameraMode !== 'wheel'
            && !wrap?._ddPan?.active
          );
          this._ddToggleScatterMotion(svg, wantLiveMotion);
          this._ddSyncGridPool(gridGroup, xTicks, [], padL, padT, plotW, plotH, toX, null);
          this._ddPatchBandSlots(this._ddEnsureBandSlots(bandsGroup, t), padL, padT, plotW, plotH,
            xMin, xMax, -1, 1, symWX, 0, toX, null, null, xCfg.linThresh, 1, false, zoneShow);
          this._ddReconcileZoneRect(zonesGroup, 'attention', attX, padT, zoneW, plotH, zoneShow);
          if (axisYGroup) axisYGroup.style.transform = `translateX(${axisX.toFixed(1)}px)`;
          if (axisOrigin) {
            axisOrigin.style.transform = `translate(${axisX.toFixed(1)}px,${earlyTickY.toFixed(1)}px)`;
            axisOrigin.style.opacity = showXZero ? '1' : '0';
          }
          this._ddSyncLabelsPool(labelsGroup, 'early', meta.labelSpec);
          this._ddSyncAxisTicksPool(axesGroup, 'early', 'x', xTicks, meta.xDirItems,
            { minPx: padL + 18, maxPx: padL + plotW - 18, earlyTickY });
          this._ddReconcileScatterDots(svg, wrap, coords, skipDotAnim ? { ...dotOpts, animate: false, data } : { ...dotOpts, data });
          this._ddCommitScatterState(wrap, targetCamera,
            { kind: 'scatter', width, height, padL, padR, padT, plotW, plotH, axisX, axisY: midY, coords, zones, toX, fromX }, data);
          this._syncDatasetDiagScatterFilter?.(wrap, { skipReorder: !!options.animate, skipPopReposition: true });
          const effectiveRefreshOpts = refreshOpts || (scaleChanged && !wrap?._ddPan?.active && wrap?._ddPinnedDot ? { settleAfterViewport: true } : undefined);
          this._refreshDatasetDiagActiveHover?.(wrap, effectiveRefreshOpts);
        };

        const prevCam = options.prevCamera;
        const canCameraRaf = (scaleChanged || options.cameraWasMoving)
          && options.animate
          && prevCam
          && prevCam.kind === 'early'
          && (!this._monitorMotionAllowed || this._monitorMotionAllowed())
          && typeof globalThis.requestAnimationFrame === 'function';

        if (canCameraRaf) {
          svg.classList?.toggle?.('is-live-motion', false);
          if (wrap) wrap._ddTargetCamera = targetCamera;
          const animX = this._ddMakeAxisAnimator(prevCam.xMin, prevCam.xMax, prevCam.symW_X, xMin, xMax, symWX, xCfg.linThresh, xCfg.k, padL, plotW, false);
          const fx0 = animX(0);
          const startCoords = coords.map(d => ({ ...d, cx: fx0.toPx(d.mean_residual), cy: d.prevCy }));
          this._ddReconcileScatterDots(svg, wrap, startCoords, { ...dotOpts, data });
          this._ddCommitScatterState(wrap, null,
            { kind: 'scatter', width, height, padL, padR, padT, plotW, plotH, axisX, axisY: midY, coords, zones, toX, fromX }, data);
          this._syncDatasetDiagScatterFilter?.(wrap, { skipReorder: true, skipPopReposition: true });
          this._ddStartScatterCameraAnim(svg, wrap, {
            kind: 'early',
            width, height, padL, padT, plotW, plotH, hasZoom, t,
            highResVal, convSlopeVal: 0, linX: xCfg.linThresh, linY: 1,
            earlyTickY, xCfg, yCfg: null, fromCam: prevCam, targetCamera,
            animX, animY: null, coords, xTicks, yTicks: [],
            xDirItems: meta.xDirItems, yDirItems: [], topObstacles: meta.topObstacles || [], labelSpec: meta.labelSpec,
            durationMs: options.durationMs,
            cameraMode: options.cameraMode || '',
            commitFinal: () => {
              commitStatic(true, { settleAfterViewport: true });
              if (options.cameraMode === 'wheel') this._ddReflowEarlyBeeswarm?.(wrap, svg);
            },
          });
          return;
        }
        commitStatic(false);
        return;
      }

      const dotsHtml = this._ddScatterDotsHtml(coords);

      svg.setAttribute('data-dd-svg-kind', 'early');
      svg.setAttribute('data-dd-svg-width', String(width));
      svg.setAttribute('data-dd-svg-height', String(height));
      svg.setAttribute('data-dd-svg-zoom', zoomSig);
      svg.classList?.toggle?.('is-zones-on', !!this.datasetDiagShowZones);
      svg.innerHTML = `
        <defs>
          <clipPath id="${clipId}"><rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}"/></clipPath>
        </defs>
        <g data-dd-compressed-bands clip-path="url(#${clipId})">${bandsHtml}</g>
        <g class="m-dd-grid-lines" data-dd-grid-lines clip-path="url(#${clipId})">${gridLinesHtml}</g>
        <line class="m-dd-axis-line m-dd-early-midline" x1="${padL}" x2="${padL + plotW}" y1="${midY.toFixed(1)}" y2="${midY.toFixed(1)}"/>
        <g data-dd-zones clip-path="url(#${clipId})">${zoneHtml}</g>
        <g class="m-dd-axis-group" data-dd-axis-y-group style="transform:translateX(${axisX.toFixed(1)}px)">
          <line class="m-dd-axis-line" x1="0" x2="0" y1="${padT}" y2="${padT + plotH}"/>
        </g>
        <g class="m-dd-axis-origin" data-dd-axis-origin style="transform:translate(${axisX.toFixed(1)}px,${earlyTickY.toFixed(1)}px);opacity:${showXZero ? 1 : 0}">
          <text x="0" y="0" text-anchor="middle">0%</text>
        </g>
        <g class="m-dd-quad-labels">${labelsHtml}</g>
        <g class="m-dd-crosshair" data-dd-crosshair display="none">
          <line data-dd-ch-x y1="${padT}" y2="${padT + plotH}"/>
          <line data-dd-ch-y x1="${padL}" x2="${padL + plotW}"/>
        </g>
        <g class="m-dd-trails" clip-path="url(#${clipId})"></g>
        <g class="m-dd-dots" clip-path="url(#${clipId})">${dotsHtml}</g>
        <g class="m-dd-pulses" clip-path="url(#${clipId})"></g>
        <line class="m-dd-pin-tether" data-dd-pin-tether display="none"/>
        <circle class="m-dd-dot-focus" data-dd-dot-focus r="7" display="none"/>
        <g class="m-chart-axes m-dd-axis-group">${xTicksHtml}</g>`;
      this._ddFinalizeNewScatterSvg(wrap, svg, data, coords, targetCamera,
        { kind: 'scatter', width, height, padL, padR, padT, plotW, plotH, axisX, axisY: midY, coords, zones, toX, fromX, liveScale: null, liveZones: null },
        options, dotOpts);
    },
  };
})();
