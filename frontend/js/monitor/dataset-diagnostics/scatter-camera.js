/* 训练集诊断散点坐标轴比例尺、压缩带、刻度池与相机动画；由 dataset-diagnostics/scatter.js 聚合。 */
(() => {
  const SCATTER_REFERENCE_ASPECT = 8 / 5;

  window.datasetDiagnosticsScatterCameraMixin = {
    _ddScatterAxisConfig(axis) {
      return axis === 'x'
        ? { linThresh: 1.0, trigger: 1.2, k: 0.50 }
        : { linThresh: 0.20, trigger: 0.24, k: 0.50 };
    },

    _ddAxisWarp(v, linThresh, k, weight = 1) {
      if (weight <= 0) return v;
      const abs = Math.abs(v);
      const comp = abs <= linThresh ? v : Math.sign(v) * linThresh * (1 + k * Math.log(abs / linThresh));
      return weight >= 1 ? comp : ((1 - weight) * v + weight * comp);
    },

    _ddAxisUnwarp(u, linThresh, k, weight = 1) {
      if (weight <= 0) return u;
      if (weight >= 1) {
        const abs = Math.abs(u);
        return abs <= linThresh ? u : Math.sign(u) * linThresh * Math.exp((abs / linThresh - 1) / k);
      }
      const abs = Math.abs(u);
      if (abs <= linThresh) return u;
      const sign = Math.sign(u);
      let lo = linThresh;
      let hi = Math.max(linThresh * 2, abs * 2);
      while (this._ddAxisWarp(hi, linThresh, k, weight) < abs && hi < 1e9) hi *= 2;
      for (let i = 0; i < 26; i++) {
        const mid = (lo + hi) * 0.5;
        if (this._ddAxisWarp(mid, linThresh, k, weight) < abs) lo = mid;
        else hi = mid;
      }
      return sign * ((lo + hi) * 0.5);
    },

    _ddBuildAxisScale(min, max, linThresh, k, symWeight, pxStart, pxSpan, invertY = false) {
      const wMin = this._ddAxisWarp(min, linThresh, k, symWeight);
      const wMax = this._ddAxisWarp(max, linThresh, k, symWeight);
      const wSpan = Math.max(wMax - wMin, 1e-6);
      const toPx = invertY
        ? v => pxStart + pxSpan - ((this._ddAxisWarp(v, linThresh, k, symWeight) - wMin) / wSpan) * pxSpan
        : v => pxStart + ((this._ddAxisWarp(v, linThresh, k, symWeight) - wMin) / wSpan) * pxSpan;
      const fromPx = invertY
        ? py => this._ddAxisUnwarp(wMin + (Math.max(0, Math.min(pxSpan, pxStart + pxSpan - py)) / pxSpan) * wSpan, linThresh, k, symWeight)
        : px => this._ddAxisUnwarp(wMin + (Math.max(0, Math.min(pxSpan, px - pxStart)) / pxSpan) * wSpan, linThresh, k, symWeight);
      return { toPx, fromPx };
    },

    _ddMakeAxisAnimator(fromMin, fromMax, fromSymW, toMin, toMax, toSymW, linThresh, k, pxStart, pxSpan, invertY = false) {
      const useToAnchor = (toMax - toMin) <= (fromMax - fromMin);
      const z0 = useToAnchor ? toMin : fromMin;
      const z1 = useToAnchor ? toMax : fromMax;
      const wFMin = this._ddAxisWarp(fromMin, linThresh, k, fromSymW);
      const wFSpan = Math.max(this._ddAxisWarp(fromMax, linThresh, k, fromSymW) - wFMin, 1e-6);
      const p0Start = (this._ddAxisWarp(z0, linThresh, k, fromSymW) - wFMin) / wFSpan;
      const p1Start = (this._ddAxisWarp(z1, linThresh, k, fromSymW) - wFMin) / wFSpan;
      const wTMin = this._ddAxisWarp(toMin, linThresh, k, toSymW);
      const wTSpan = Math.max(this._ddAxisWarp(toMax, linThresh, k, toSymW) - wTMin, 1e-6);
      const p0End = (this._ddAxisWarp(z0, linThresh, k, toSymW) - wTMin) / wTSpan;
      const p1End = (this._ddAxisWarp(z1, linThresh, k, toSymW) - wTMin) / wTSpan;
      const s0 = Math.max(1e-6, p1Start - p0Start);
      const s1 = Math.max(1e-6, p1End - p0End);
      const ratio = s1 / s0;
      return e => {
        const symW = fromSymW + (toSymW - fromSymW) * e;
        const u = Math.abs(s1 - s0) < 1e-4 ? e : (s0 * Math.pow(ratio, e) - s0) / (s1 - s0);
        const p0 = p0Start + (p0End - p0Start) * u;
        const p1 = p1Start + (p1End - p1Start) * u;
        const pSpan = Math.max(1e-9, p1 - p0);
        const w0 = this._ddAxisWarp(z0, linThresh, k, symW);
        const w1 = this._ddAxisWarp(z1, linThresh, k, symW);
        const wSpan = Math.max(1e-9, w1 - w0);
        const toPx = invertY
          ? v => pxStart + pxSpan - (p0 + ((this._ddAxisWarp(v, linThresh, k, symW) - w0) / wSpan) * pSpan) * pxSpan
          : v => pxStart + (p0 + ((this._ddAxisWarp(v, linThresh, k, symW) - w0) / wSpan) * pSpan) * pxSpan;
        const fromPx = invertY
          ? py => {
              const f = Math.max(0, Math.min(1, (pxStart + pxSpan - py) / pxSpan));
              return this._ddAxisUnwarp(w0 + ((f - p0) / pSpan) * wSpan, linThresh, k, symW);
            }
          : px => {
              const f = Math.max(0, Math.min(1, (px - pxStart) / pxSpan));
              return this._ddAxisUnwarp(w0 + ((f - p0) / pSpan) * wSpan, linThresh, k, symW);
            };
        const getCamera = () => ({
          min: this._ddAxisUnwarp(w0 + ((0 - p0) / pSpan) * wSpan, linThresh, k, symW),
          max: this._ddAxisUnwarp(w0 + ((1 - p0) / pSpan) * wSpan, linThresh, k, symW),
          symW,
        });
        return { symW, toPx, fromPx, getCamera };
      };
    },

    _ddSnapOutward(val, axis, dir) {
      const abs = Math.abs(val);
      let step;
      if (axis === 'x') {
        step = abs <= 1.0 ? 0.20 : (abs <= 3.0 ? 0.50 : (abs <= 10.0 ? 2.0 : Math.pow(10, Math.floor(Math.log10(abs)))));
      } else {
        step = abs <= 0.03 ? 0.01 : (abs <= 0.06 ? 0.02 : (abs <= 0.12 ? 0.04 : (abs <= 0.40 ? 0.08 : (abs <= 2.0 ? 0.20 : Math.pow(10, Math.floor(Math.log10(abs)))))));
      }
      const snapped = dir < 0 ? Math.floor(val / step) * step : Math.ceil(val / step) * step;
      return Math.round(snapped * 1e6) / 1e6;
    },

    _ddSoftCenterAxisBounds(min, max, axis) {
      const cfg = this._ddScatterAxisConfig(axis);
      const compressed = max > cfg.trigger || min < -cfg.trigger;
      const symW = compressed ? 1 : 0;
      const wPos = this._ddAxisWarp(max, cfg.linThresh, cfg.k, symW);
      const wNeg = -this._ddAxisWarp(min, cfg.linThresh, cfg.k, symW);
      if (!(wPos > 0) || !(wNeg > 0)) return [min, max];

      const big = Math.max(wPos, wNeg);
      const small = Math.min(wPos, wNeg);
      const targetW = (small / big) >= 0.60 ? big : (big * 0.52);
      if (targetW <= small + 1e-6) return [min, max];

      const rawVal = this._ddAxisUnwarp(targetW, cfg.linThresh, cfg.k, symW);
      if (wNeg < wPos) {
        const negCap = axis === 'x' ? 1.0 : (compressed ? cfg.linThresh : cfg.trigger);
        const snappedMag = this._ddSnapOutward(rawVal, axis, 1);
        min = Math.min(min, -Math.min(negCap, snappedMag));
      } else {
        const posCap = compressed ? cfg.linThresh : cfg.trigger;
        const snappedPos = this._ddSnapOutward(rawVal, axis, 1);
        max = Math.max(max, Math.min(posCap, snappedPos));
      }
      return [min, max];
    },

    // Fit the data in a reference plot. Extra space extends the visible domain in
    // warped coordinates, so the two axes always gain the same pixel magnification.
    _ddFitScatterBounds(bounds, plotW, plotH, refW = SCATTER_REFERENCE_ASPECT, refH = 1, compress = true) {
      const scale = Math.min(plotW / SCATTER_REFERENCE_ASPECT, plotH)
        / Math.min(refW / SCATTER_REFERENCE_ASPECT, refH);
      const extend = (axis, min, max, factor) => {
        if (Math.abs(factor - 1) < 1e-12) return [min, max];
        const { linThresh, k, trigger } = this._ddScatterAxisConfig(axis);
        const weight = compress && (max > trigger || min < -trigger) ? 1 : 0;
        const lo = this._ddAxisWarp(min, linThresh, k, weight);
        const hi = this._ddAxisWarp(max, linThresh, k, weight);
        const extra = (hi - lo) * (factor - 1) / 2;
        // Residuals from finite nonnegative losses have a physical floor at -100%.
        const shift = compress && axis === 'x' && min >= -1 ? Math.max(0, -1 - (lo - extra)) : 0;
        return [
          this._ddAxisUnwarp(lo - extra + shift, linThresh, k, weight),
          this._ddAxisUnwarp(hi + extra + shift, linThresh, k, weight),
        ];
      };
      const [xMin, xMax] = extend('x', bounds.xMin, bounds.xMax, plotW / refW / scale);
      const [yMin, yMax] = extend('y', bounds.yMin, bounds.yMax, plotH / refH / scale);
      return { xMin, xMax, yMin, yMax };
    },

    _ddResolveScatterAutoBounds(wrap, key, raw, hasY = true, convSlope = -0.02, plotW, plotH) {
      const snappedXMin = this._ddSnapOutward(Math.min(-0.35, raw.xMin - Math.max(0.05, Math.abs(raw.xMin) * 0.08)), 'x', -1);
      let xMin = raw.xMin >= -1.0 ? Math.max(-1.0, snappedXMin) : snappedXMin;
      let xMax = this._ddSnapOutward(Math.max(0.40, raw.xMax + Math.max(0.06, Math.abs(raw.xMax) * 0.08)), 'x', 1);
      [xMin, xMax] = this._ddSoftCenterAxisBounds(xMin, xMax, 'x');
      const minYMag = Math.max(0.016, Math.min(0.08, Math.abs(Number(convSlope) || 0.02) * 4));
      const minYPad = Math.max(0.0032, minYMag * 0.2);
      let yMin = hasY ? this._ddSnapOutward(Math.min(-minYMag, raw.yMin - Math.max(minYPad, Math.abs(raw.yMin) * 0.14)), 'y', -1) : -1;
      let yMax = hasY ? this._ddSnapOutward(Math.max(minYMag, raw.yMax + Math.max(minYPad, Math.abs(raw.yMax) * 0.14)), 'y', 1) : 1;
      if (hasY) [yMin, yMax] = this._ddSoftCenterAxisBounds(yMin, yMax, 'y');

      if (wrap && wrap._ddAutoBoundsKey === key && wrap._ddDataBounds) {
        const prev = wrap._ddDataBounds;
        if (raw.xMin >= prev.xMin + 0.02 && xMin > prev.xMin && Math.abs(xMin) >= Math.abs(prev.xMin) * 0.55) xMin = prev.xMin;
        if (raw.xMax <= prev.xMax - 0.02 && xMax < prev.xMax && Math.abs(xMax) >= Math.abs(prev.xMax) * 0.55) xMax = prev.xMax;
        if (hasY) {
          const yHoldTol = Math.max(0.0016, minYMag * 0.1);
          if (raw.yMin >= prev.yMin + yHoldTol && yMin > prev.yMin && Math.abs(yMin) >= Math.abs(prev.yMin) * 0.55) yMin = prev.yMin;
          if (raw.yMax <= prev.yMax - yHoldTol && yMax < prev.yMax && Math.abs(yMax) >= Math.abs(prev.yMax) * 0.55) yMax = prev.yMax;
        }
      }
      const dataBounds = hasY ? { xMin, xMax, yMin, yMax } : { xMin, xMax };
      const bounds = hasY && plotW && plotH
        ? this._ddFitScatterBounds(dataBounds, plotW, plotH)
        : dataBounds;
      if (wrap) {
        wrap._ddAutoBoundsKey = key;
        wrap._ddDataBounds = dataBounds;
        wrap._ddAutoBounds = bounds;
      }
      return bounds;
    },

    _ddFormatTickPct(v, decimals = 0) {
      const pct = v * 100;
      if (Math.abs(pct) < 1e-6) return '0%';
      if (decimals <= 0) {
        const rounded = Math.round(pct);
        return rounded === 0 ? '0%' : (rounded > 0 ? '+' : '') + rounded + '%';
      }
      const fixed = pct.toFixed(decimals).replace(/\.?0+$/, '');
      if (fixed === '0' || fixed === '-0') return '0%';
      return (pct > 0 ? '+' : '') + fixed + '%';
    },

    _ddPickScatterTicks(min, max, compressed, linThresh, axis, toPx, minPx, maxPx, avoidPx, minGap, plotSpanPx, skipValues = []) {
      const kept = [];
      const tryAdd = (v, label, isComp = false, isBoundary = false) => {
        if (skipValues.some(s => Math.abs(v - s) < 1e-3)) return;
        if (Math.abs(v) < 1e-9 && avoidPx != null) return;
        const px = toPx(v);
        if (!Number.isFinite(px) || px < minPx || px > maxPx) return;
        if (avoidPx != null && Math.abs(px - avoidPx) < minGap) return;
        if (kept.some(item => Math.abs(item.px - px) < minGap)) return;
        kept.push({ v, px, label, compressed: isComp, boundary: isBoundary });
      };

      if (!compressed) {
        const span = Math.max(1e-4, max - min);
        const maxCount = Math.max(4, Math.floor((plotSpanPx || 400) / (axis === 'x' ? 92 : 56)));
        const steps = [0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.25, 0.50, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0];
        const step = steps.find(s => span / s <= maxCount) || Math.pow(10, Math.ceil(Math.log10(span / Math.max(2, maxCount - 1))));
        const decimals = step < 0.001 ? 2 : (step < 0.01 ? 1 : 0);
        const start = Math.ceil((min + 1e-9) / step) * step;
        for (let raw = start; raw <= max - 1e-9; raw += step) {
          const v = Math.abs(raw) < 1e-9 ? 0 : Math.round(raw * 1e6) / 1e6;
          tryAdd(v, this._ddFormatTickPct(v, decimals), false, false);
        }
      } else {
        const coreMin = Math.max(min, -linThresh);
        const coreMax = Math.min(max, linThresh);
        if (coreMax > coreMin + 1e-6) {
          const corePxSpan = Math.abs(toPx(coreMax) - toPx(coreMin));
          const maxCore = Math.max(2, Math.floor(corePxSpan / (axis === 'x' ? 76 : 44)));
          const coreSteps = axis === 'x' ? [0.20, 0.25, 0.50, 1.0] : [0.04, 0.05, 0.10, 0.20];
          const step = coreSteps.find(s => (coreMax - coreMin) / s <= maxCore) || linThresh;
          if (max > linThresh + 1e-6) tryAdd(linThresh, this._ddFormatTickPct(linThresh, 0), false, true);
          if (min < -linThresh - 1e-6) tryAdd(-linThresh, this._ddFormatTickPct(-linThresh, 0), false, true);
          const start = Math.ceil((coreMin + 1e-9) / step) * step;
          for (let raw = start; raw <= coreMax - 1e-9; raw += step) {
            const v = Math.abs(raw) < 1e-9 ? 0 : Math.round(raw * 1e6) / 1e6;
            if (Math.abs(Math.abs(v) - linThresh) < 1e-6) continue;
            tryAdd(v, this._ddFormatTickPct(v, 0), false, false);
          }
        }
        const tailMags = axis === 'x' ? [2, 5, 10, 20, 50, 100] : [0.5, 1, 2, 5, 10];
        for (const m of tailMags) {
          if (m > linThresh + 1e-6 && m < max - 1e-6) tryAdd(m, this._ddFormatTickPct(m, 0), true, false);
          if (-m < -linThresh - 1e-6 && -m > min + 1e-6) tryAdd(-m, this._ddFormatTickPct(-m, 0), true, false);
        }
      }
      return kept.sort((a, b) => a.v - b.v);
    },

    _ddComputeScatterAxisLayout(axisX, axisY, xZero, yZero, padL, padT, plotW, plotH, hasZoom) {
      const xDockedLeft = xZero < padL + 12;
      const xDockedRight = xZero > padL + plotW - 12;
      const yDockedTop = yZero < padT + 12;
      const yDockedBottom = yZero > padT + plotH - 12;
      const showOriginZero = !xDockedLeft && !xDockedRight && !yDockedTop && !yDockedBottom;
      const yTicksRight = xDockedLeft || axisX < padL + 44;
      const yTickX = yTicksRight ? 7 : -7;
      const yTickAnchor = yTicksRight ? 'start' : 'end';
      const xTicksAbove = yDockedBottom || axisY > padT + plotH - 24;
      const xTickY = xTicksAbove ? -7 : 13;
      const xDirY = xTicksAbove ? -20 : (axisY >= padT + 18 ? -6 : 25);
      const yDirOnLeft = !yTicksRight && axisX > padL + plotW - 110;
      const yDirX = yDirOnLeft ? -7 : 7;
      const yDirAnchor = yDirOnLeft ? 'end' : 'start';
      const originX = axisX < padL + 30 ? 6 : -6;
      const originAnchor = axisX < padL + 30 ? 'start' : 'end';
      const originY = xTicksAbove ? -6 : 13;
      const xTickMinPx = yTicksRight ? padL + 46 : padL + 18;
      const xTickMaxPx = (!yTicksRight && xDockedRight) ? padL + plotW - 46 : padL + plotW - 18;
      const yTickMinPx = ((!hasZoom && plotH > 140) || (!xTicksAbove && yDockedTop)) ? padT + 22 : padT + 18;
      const yTickMaxPx = ((!hasZoom && plotH > 140) || xTicksAbove) ? padT + plotH - 22 : padT + plotH - 16;
      return {
        axisX, xDockedLeft, xDockedRight, yDockedTop, yDockedBottom, showOriginZero,
        yTicksRight, yTickX, yTickAnchor, xTicksAbove, xTickY, xDirY,
        yDirOnLeft, yDirX, yDirAnchor, originX, originAnchor, originY,
        xTickMinPx, xTickMaxPx, yTickMinPx, yTickMaxPx,
      };
    },

    _ddComputeCompressedBandSpecs(padL, padT, plotW, plotH, xMin, xMax, yMin, yMax, symWX, symWY, toX, toY, layout, linX, linY, hasY = true, attShow = false) {
      const specs = { xPos: null, xNeg: null, yPos: null, yNeg: null };
      if (symWX > 0.01) {
        const op = symWX < 0.99 ? symWX.toFixed(2) : '';
        if (xMax > linX + 1e-6) {
          const bx = Math.max(padL, Math.min(padL + plotW, toX(linX)));
          const bw = Math.max(0, padL + plotW - bx);
          if (bw > 2) {
            const fitsBesideAlert = bw > 148 || !attShow;
            specs.xPos = {
              rx: bx, ry: padT, rw: bw, rh: plotH,
              lx1: bx, lx2: bx, ly1: padT, ly2: padT + plotH,
              showLabel: bw > 48 && fitsBesideAlert,
              tx: bx + 4, ty: padT + 11, anchor: 'start', op,
            };
          }
        }
        if (xMin < -linX - 1e-6) {
          const bx = Math.max(padL, Math.min(padL + plotW, toX(-linX)));
          const bw = Math.max(0, bx - padL);
          if (bw > 2) {
            specs.xNeg = {
              rx: padL, ry: padT, rw: bw, rh: plotH,
              lx1: bx, lx2: bx, ly1: padT, ly2: padT + plotH,
              showLabel: bw > 54,
              tx: bx - 4, ty: hasY ? padT + 11 : padT + plotH - 6, anchor: 'end', op,
            };
          }
        }
      }
      if (hasY && symWY > 0.01 && typeof toY === 'function') {
        const op = symWY < 0.99 ? symWY.toFixed(2) : '';
        const yLabelX = layout?.yTicksRight ? padL + 52 : padL + 4;
        if (yMax > linY + 1e-6) {
          const by = Math.max(padT, Math.min(padT + plotH, toY(linY)));
          const bh = Math.max(0, by - padT);
          if (bh > 2) {
            specs.yPos = {
              rx: padL, ry: padT, rw: plotW, rh: bh,
              lx1: padL, lx2: padL + plotW, ly1: by, ly2: by,
              showLabel: bh > 18,
              tx: yLabelX, ty: padT + 11, anchor: 'start', op,
            };
          }
        }
        if (yMin < -linY - 1e-6) {
          const by = Math.max(padT, Math.min(padT + plotH, toY(-linY)));
          const bh = Math.max(0, padT + plotH - by);
          if (bh > 2) {
            specs.yNeg = {
              rx: padL, ry: by, rw: plotW, rh: bh,
              lx1: padL, lx2: padL + plotW, ly1: by, ly2: by,
              showLabel: bh > 18,
              tx: yLabelX, ty: by + 11, anchor: 'start', op,
            };
          }
        }
      }
      return specs;
    },

    _ddCompressedBandsHtml(t, padL, padT, plotW, plotH, xMin, xMax, yMin, yMax, symWX, symWY, toX, toY, layout, linX, linY, hasY = true, attShow = false) {
      const specs = this._ddComputeCompressedBandSpecs(
        padL, padT, plotW, plotH, xMin, xMax, yMin, yMax, symWX, symWY, toX, toY, layout, linX, linY, hasY, attShow
      );
      const logLabel = this.esc(t('ddAxisLogZone'));
      const parts = [];
      for (const slot of ['xPos', 'xNeg', 'yPos', 'yNeg']) {
        const s = specs[slot];
        if (!s) continue;
        const opAttr = s.op ? ` opacity="${s.op}"` : '';
        parts.push(`<rect class="m-dd-compressed-band" x="${s.rx.toFixed(1)}" y="${s.ry}" width="${s.rw.toFixed(1)}" height="${s.rh.toFixed(1)}"${opAttr}/>`
          + `<line class="m-dd-compressed-sep" x1="${s.lx1.toFixed(1)}" x2="${s.lx2.toFixed(1)}" y1="${s.ly1.toFixed(1)}" y2="${s.ly2.toFixed(1)}"${opAttr}/>`);
        if (s.showLabel) {
          parts.push(`<text class="m-dd-compressed-label m-dd-text-halo" x="${s.tx.toFixed(1)}" y="${s.ty.toFixed(1)}" text-anchor="${s.anchor}"${opAttr}>${logLabel}</text>`);
        }
      }
      return parts.join('');
    },

    _ddEnsureBandSlots(bandsGroup, t) {
      if (!bandsGroup || typeof globalThis.document?.createElementNS !== 'function') return null;
      const ns = 'http://www.w3.org/2000/svg';
      const slots = {};
      const names = ['xPos', 'xNeg', 'yPos', 'yNeg'];
      let ready = true;
      for (const name of names) {
        const g = bandsGroup.querySelector?.(`[data-dd-band-slot="${name}"]`);
        if (!g) { ready = false; break; }
        slots[name] = {
          g,
          rect: g.querySelector('rect'),
          line: g.querySelector('line'),
          text: g.querySelector('text'),
        };
      }
      if (!ready) {
        bandsGroup.innerHTML = '';
        const logLabel = t('ddAxisLogZone');
        for (const name of names) {
          const g = globalThis.document.createElementNS(ns, 'g');
          g.setAttribute('data-dd-band-slot', name);
          g.setAttribute('display', 'none');
          const rect = globalThis.document.createElementNS(ns, 'rect');
          rect.setAttribute('class', 'm-dd-compressed-band');
          const line = globalThis.document.createElementNS(ns, 'line');
          line.setAttribute('class', 'm-dd-compressed-sep');
          const text = globalThis.document.createElementNS(ns, 'text');
          text.setAttribute('class', 'm-dd-compressed-label m-dd-text-halo');
          text.textContent = logLabel;
          g.appendChild(rect);
          g.appendChild(line);
          g.appendChild(text);
          bandsGroup.appendChild(g);
          slots[name] = { g, rect, line, text };
        }
      }
      return slots;
    },

    _ddPatchBandSlots(bandSlots, padL, padT, plotW, plotH, xMin, xMax, yMin, yMax, symWX, symWY, toX, toY, layout, linX, linY, hasY, attShow) {
      if (!bandSlots) return;
      const specs = this._ddComputeCompressedBandSpecs(
        padL, padT, plotW, plotH, xMin, xMax, yMin, yMax, symWX, symWY, toX, toY, layout, linX, linY, hasY, attShow
      );
      for (const name of ['xPos', 'xNeg', 'yPos', 'yNeg']) {
        const node = bandSlots[name];
        const s = specs[name];
        if (!node) continue;
        if (!s) {
          node.g.setAttribute('display', 'none');
          continue;
        }
        node.g.removeAttribute('display');
        if (s.op) node.g.setAttribute('opacity', s.op);
        else node.g.removeAttribute('opacity');
        node.rect.setAttribute('x', s.rx.toFixed(1));
        node.rect.setAttribute('y', s.ry.toFixed(1));
        node.rect.setAttribute('width', s.rw.toFixed(1));
        node.rect.setAttribute('height', s.rh.toFixed(1));
        node.line.setAttribute('x1', s.lx1.toFixed(1));
        node.line.setAttribute('x2', s.lx2.toFixed(1));
        node.line.setAttribute('y1', s.ly1.toFixed(1));
        node.line.setAttribute('y2', s.ly2.toFixed(1));
        if (s.showLabel) {
          node.text.removeAttribute('display');
          node.text.setAttribute('x', s.tx.toFixed(1));
          node.text.setAttribute('y', s.ty.toFixed(1));
          node.text.setAttribute('text-anchor', s.anchor);
        } else {
          node.text.setAttribute('display', 'none');
        }
      }
    },

    _ddSetZoneRectGeom(el, x, y, w, h, show) {
      if (!el) return;
      el.removeAttribute('display');
      el.setAttribute('x', x.toFixed(1));
      el.setAttribute('y', y.toFixed(1));
      el.setAttribute('width', (show ? Math.max(0, w) : 0).toFixed(1));
      el.setAttribute('height', (show ? Math.max(0, h) : 0).toFixed(1));
    },

    _ddSyncGridPool(gridGroup, xTicks, yTicks, padL, padT, plotW, plotH, toX, toY, opacityStr = '1') {
      const xGridSrc = [];
      for (const tk of xTicks) {
        if (!tk.boundary) xGridSrc.push(tk);
      }
      const yGridSrc = [];
      if (typeof toY === 'function') {
        for (const tk of yTicks) {
          if (!tk.boundary) yGridSrc.push(tk);
        }
      }
      const xGridNodes = [];
      const yGridNodes = [];
      if (!gridGroup) return { xGridNodes, yGridNodes };

      if (typeof globalThis.document?.createElementNS !== 'function') {
        gridGroup.innerHTML = [
          ...xGridSrc.map((tk, i) =>
            `<line data-dd-ag="x" data-dd-ai="${i}"${tk.compressed ? ' class="is-compressed"' : ''} x1="${toX(tk.v).toFixed(1)}" x2="${toX(tk.v).toFixed(1)}" y1="${padT}" y2="${padT + plotH}" style="opacity:${opacityStr}"/>`),
          ...yGridSrc.map((tk, i) =>
            `<line data-dd-ag="y" data-dd-ai="${i}"${tk.compressed ? ' class="is-compressed"' : ''} x1="${padL}" x2="${padL + plotW}" y1="${toY(tk.v).toFixed(1)}" y2="${toY(tk.v).toFixed(1)}" style="opacity:${opacityStr}"/>`),
        ].join('');
        for (const el of Array.from(gridGroup.children || [])) {
          const gType = el.getAttribute?.('data-dd-ag');
          const idx = Number(el.getAttribute?.('data-dd-ai'));
          if (gType === 'x' && xGridSrc[idx]) xGridNodes.push({ el, v: xGridSrc[idx].v });
          else if (gType === 'y' && yGridSrc[idx]) yGridNodes.push({ el, v: yGridSrc[idx].v });
        }
        return { xGridNodes, yGridNodes };
      }

      const ns = 'http://www.w3.org/2000/svg';
      let pool = gridGroup._ddGridPool;
      if (!pool) {
        pool = Array.from(gridGroup.children || []);
        gridGroup._ddGridPool = pool;
      }
      const total = xGridSrc.length + yGridSrc.length;
      while (pool.length < total) {
        const line = globalThis.document.createElementNS(ns, 'line');
        gridGroup.appendChild(line);
        pool.push(line);
      }
      let idx = 0;
      const syncAxis = (src, out, fn, minPx, maxPx, fixedA1, fixedV1, fixedA2, fixedV2, varA1, varA2) => {
        for (let i = 0; i < src.length; i++) {
          const tk = src[i];
          const el = pool[idx++];
          el.classList?.toggle?.('is-compressed', Boolean(tk.compressed));
          const px = fn(tk.v);
          const vis = px >= minPx && px <= maxPx;
          el.style.display = vis ? '' : 'none';
          if (vis) {
            const pxStr = px.toFixed(1);
            el.setAttribute(varA1, pxStr);
            el.setAttribute(varA2, pxStr);
            el.setAttribute(fixedA1, fixedV1);
            el.setAttribute(fixedA2, fixedV2);
            el.style.opacity = opacityStr;
          }
          out.push({ el, v: tk.v });
        }
      };
      syncAxis(xGridSrc, xGridNodes, toX, padL + 1, padL + plotW - 1, 'y1', String(padT), 'y2', String(padT + plotH), 'x1', 'x2');
      syncAxis(yGridSrc, yGridNodes, toY, padT + 1, padT + plotH - 1, 'x1', String(padL), 'x2', String(padL + plotW), 'y1', 'y2');
      for (let k = idx; k < pool.length; k++) {
        pool[k].style.display = 'none';
      }
      return { xGridNodes, yGridNodes };
    },

    _ddSyncAxisTicksPool(host, kind, axis, ticks, dirItems, posCfg, opacityStr = '1') {
      const tickNodes = ticks.map(() => ({ line: null, text: null }));
      if (!host) return tickNodes;

      if (typeof globalThis.document?.createElementNS !== 'function') {
        const dirHtml = (dirItems || []).map(d =>
          `<text class="m-dd-axis-dir" x="${d.x}" y="${d.y}" text-anchor="${d.anchor}">${this.esc(d.text)}</text>`
        ).join('');
        if (kind === 'early') {
          host.innerHTML = ticks.map((tk, i) =>
            `<text data-dd-at="xt" data-dd-ai="${i}" x="${tk.px.toFixed(1)}" y="${posCfg.earlyTickY}" text-anchor="middle">${this.esc(tk.label)}</text>`
          ).join('') + dirHtml;
        } else if (axis === 'x') {
          host.innerHTML = ticks.map((tk, i) =>
            `<line class="m-dd-axis-tick" data-dd-at="xl" data-dd-ai="${i}" x1="${tk.px.toFixed(1)}" x2="${tk.px.toFixed(1)}" y1="-3" y2="3"/>`
            + `<text data-dd-at="xt" data-dd-ai="${i}" x="${tk.px.toFixed(1)}" y="${posCfg.tickY}" text-anchor="middle">${this.esc(tk.label)}</text>`
          ).join('') + dirHtml;
        } else {
          host.innerHTML = ticks.map((tk, i) =>
            `<line class="m-dd-axis-tick" data-dd-at="yl" data-dd-ai="${i}" x1="-3" x2="3" y1="${tk.px.toFixed(1)}" y2="${tk.px.toFixed(1)}"/>`
            + `<text data-dd-at="yt" data-dd-ai="${i}" x="${posCfg.tickX}" y="${(tk.px + 3.5).toFixed(1)}" text-anchor="${posCfg.tickAnchor}">${this.esc(tk.label)}</text>`
          ).join('') + dirHtml;
        }
        const lTag = axis === 'x' ? 'xl' : 'yl';
        const tTag = axis === 'x' ? 'xt' : 'yt';
        for (const el of Array.from(host.children || [])) {
          const at = el.getAttribute?.('data-dd-at');
          const idx = Number(el.getAttribute?.('data-dd-ai'));
          if (!Number.isInteger(idx) || !tickNodes[idx]) continue;
          if (at === lTag) tickNodes[idx].line = el;
          else if (at === tTag) tickNodes[idx].text = el;
        }
        return tickNodes;
      }

      const ns = 'http://www.w3.org/2000/svg';
      let pool = host._ddTickPool;
      if (!pool) {
        host.innerHTML = '';
        pool = { pairs: [], dirs: [] };
        host._ddTickPool = pool;
      }
      const withLines = kind === 'quadrant';
      while (pool.pairs.length < ticks.length) {
        let line = null;
        if (withLines) {
          line = globalThis.document.createElementNS(ns, 'line');
          line.setAttribute('class', 'm-dd-axis-tick');
          host.appendChild(line);
        }
        const text = globalThis.document.createElementNS(ns, 'text');
        host.appendChild(text);
        pool.pairs.push({ line, text, lastLabel: null });
      }

      const toPx = posCfg.toPx;
      for (let i = 0; i < ticks.length; i++) {
        const tk = ticks[i];
        const pair = pool.pairs[i];
        if (pair.lastLabel !== tk.label) {
          pair.text.textContent = tk.label;
          pair.lastLabel = tk.label;
        }
        const px = typeof toPx === 'function' ? toPx(tk.v) : tk.px;
        const vis = px >= posCfg.minPx && px <= posCfg.maxPx;
        if (pair.line) {
          pair.line.style.display = vis ? '' : 'none';
          if (vis) {
            const pxStr = px.toFixed(1);
            if (axis === 'x') {
              pair.line.setAttribute('x1', pxStr);
              pair.line.setAttribute('x2', pxStr);
              pair.line.setAttribute('y1', '-3');
              pair.line.setAttribute('y2', '3');
            } else {
              pair.line.setAttribute('x1', '-3');
              pair.line.setAttribute('x2', '3');
              pair.line.setAttribute('y1', pxStr);
              pair.line.setAttribute('y2', pxStr);
            }
            pair.line.style.opacity = opacityStr;
          }
        }
        pair.text.style.display = vis ? '' : 'none';
        if (vis) {
          if (axis === 'x') {
            pair.text.setAttribute('x', px.toFixed(1));
            pair.text.setAttribute('y', String(kind === 'early' ? posCfg.earlyTickY : posCfg.tickY));
            pair.text.setAttribute('text-anchor', 'middle');
          } else {
            pair.text.setAttribute('x', String(posCfg.tickX));
            pair.text.setAttribute('y', (px + 3.5).toFixed(1));
            pair.text.setAttribute('text-anchor', posCfg.tickAnchor);
          }
          pair.text.style.opacity = opacityStr;
        }
        tickNodes[i] = { line: pair.line, text: pair.text };
      }
      for (let i = ticks.length; i < pool.pairs.length; i++) {
        const pair = pool.pairs[i];
        if (pair.line) pair.line.style.display = 'none';
        pair.text.style.display = 'none';
      }

      const dirs = dirItems || [];
      while (pool.dirs.length < dirs.length) {
        const el = globalThis.document.createElementNS(ns, 'text');
        el.setAttribute('class', 'm-dd-axis-dir');
        host.appendChild(el);
        pool.dirs.push({ el, lastText: null });
      }
      for (let i = 0; i < dirs.length; i++) {
        const d = dirs[i];
        const entry = pool.dirs[i];
        entry.el.style.display = '';
        entry.el.setAttribute('x', String(d.x));
        entry.el.setAttribute('y', String(d.y));
        entry.el.setAttribute('text-anchor', d.anchor);
        if (entry.lastText !== d.text) {
          entry.el.textContent = d.text;
          entry.lastText = d.text;
        }
        entry.el.style.opacity = opacityStr;
      }
      for (let i = dirs.length; i < pool.dirs.length; i++) {
        pool.dirs[i].el.style.display = 'none';
      }
      return tickNodes;
    },

    _ddSyncLabelsPool(labelsGroup, kind, labelSpec) {
      if (!labelsGroup) {
        return { threshHighEl: null, threshConvEl: null, zoneAttEl: null, zoneLrnEl: null };
      }
      if (typeof globalThis.document?.createElementNS !== 'function') {
        if (labelSpec?.html != null) labelsGroup.innerHTML = labelSpec.html;
        return {
          threshHighEl: labelsGroup.querySelector?.('[data-dd-thresh-label="high"]') || null,
          threshConvEl: labelsGroup.querySelector?.('[data-dd-thresh-label="conv"]') || null,
          zoneAttEl: labelsGroup.querySelector?.('[data-dd-zone-label="attention"]') || null,
          zoneLrnEl: labelsGroup.querySelector?.('[data-dd-zone-label="learning"]') || null,
        };
      }
      const ns = 'http://www.w3.org/2000/svg';
      let pool = labelsGroup._ddLabelPool;
      if (!pool) {
        labelsGroup.innerHTML = '';
        const mk = (cls, attr, val) => {
          const el = globalThis.document.createElementNS(ns, 'text');
          el.setAttribute('class', cls);
          el.setAttribute(attr, val);
          el.style.opacity = '0';
          labelsGroup.appendChild(el);
          return el;
        };
        pool = {
          highEl: mk('m-dd-thresh-label m-dd-text-halo', 'data-dd-thresh-label', 'high'),
          convEl: kind === 'quadrant' ? mk('m-dd-thresh-label m-dd-text-halo', 'data-dd-thresh-label', 'conv') : null,
          attEl: mk('is-alert m-dd-text-halo', 'data-dd-zone-label', 'attention'),
          lrnEl: kind === 'quadrant' ? mk('is-learning m-dd-text-halo', 'data-dd-zone-label', 'learning') : null,
          texts: {},
        };
        labelsGroup._ddLabelPool = pool;
      }
      const syncOne = (key, el, item) => {
        if (!el || !item) return;
        el.setAttribute('x', item.x);
        el.setAttribute('y', item.y);
        el.setAttribute('text-anchor', item.anchor);
        if (pool.texts[key] !== item.text) {
          el.textContent = item.text;
          pool.texts[key] = item.text;
        }
        el.style.opacity = item.visible ? '1' : '0';
      };
      syncOne('high', pool.highEl, labelSpec.high);
      if (pool.convEl && labelSpec.conv) syncOne('conv', pool.convEl, labelSpec.conv);
      syncOne('att', pool.attEl, labelSpec.att);
      if (pool.lrnEl && labelSpec.lrn) syncOne('lrn', pool.lrnEl, labelSpec.lrn);
      return {
        threshHighEl: pool.highEl,
        threshConvEl: pool.convEl,
        zoneAttEl: pool.attEl,
        zoneLrnEl: pool.lrnEl,
      };
    },

    _ddStopScatterCameraAnim(wrap, svg) {
      const rafId = wrap?._ddZoomAnimRaf;
      if (rafId && typeof globalThis.cancelAnimationFrame === 'function') {
        globalThis.cancelAnimationFrame(rafId);
      }
      if (wrap) {
        wrap._ddZoomAnimRaf = 0;
        if (!wrap._ddDotChoreoRaf && !wrap._ddPan?.active) wrap._ddAnimGeom = null;
        if (wrap._ddChartState) {
          wrap._ddChartState.liveScale = null;
          wrap._ddChartState.liveZones = null;
        }
      }
      svg?.classList?.remove?.('is-camera-anim');
      let cam = null;
      if (typeof wrap?._ddCurrentCamEval === 'function') {
        try { cam = wrap._ddCurrentCamEval(); } catch (_) {}
        wrap._ddCurrentCamEval = null;
      }
      if (wrap) wrap._ddWheelCamState = null;
      if (cam && wrap) wrap._ddCurrentCamera = cam;
      return cam || wrap?._ddCurrentCamera || wrap?._ddCamera || null;
    },

    _ddRetargetWheelCameraAnim(wrap, svg, spec) {
      const state = wrap?._ddWheelCamState;
      if (!state || !wrap?._ddZoomAnimRaf) return false;
      const { xCfg, yCfg, targetCamera } = spec;
      const curCam = typeof wrap._ddCurrentCamEval === 'function' ? wrap._ddCurrentCamEval() : null;
      if (curCam) wrap._ddCurrentCamera = curCam;
      wrap._ddTargetCamera = targetCamera;

      state.target = {
        xMin: targetCamera.xMin,
        xMax: targetCamera.xMax,
        symW_X: targetCamera.symW_X,
        yMin: targetCamera.yMin,
        yMax: targetCamera.yMax,
        symW_Y: targetCamera.symW_Y,
        wXMin: this._ddAxisWarp(targetCamera.xMin, xCfg.linThresh, xCfg.k, targetCamera.symW_X),
        wXMax: this._ddAxisWarp(targetCamera.xMax, xCfg.linThresh, xCfg.k, targetCamera.symW_X),
        wYMin: yCfg ? this._ddAxisWarp(targetCamera.yMin, yCfg.linThresh, yCfg.k, targetCamera.symW_Y) : -1,
        wYMax: yCfg ? this._ddAxisWarp(targetCamera.yMax, yCfg.linThresh, yCfg.k, targetCamera.symW_Y) : 1,
      };
      state.spec = spec;

      const refs = this._ddGetSvgRefs(svg, wrap);
      const curToX = state.curToX;
      const curToY = state.curToY;
      const layout = state.curLayout;
      const gridRes = this._ddSyncGridPool(
        refs.gridGroup, spec.xTicks, spec.yTicks,
        spec.padL, spec.padT, spec.plotW, spec.plotH,
        curToX, curToY, '1'
      );
      state.xGridNodes = gridRes.xGridNodes;
      state.yGridNodes = gridRes.yGridNodes;

      const xHost = spec.kind === 'early' ? refs.axesGroup : refs.axisXTicks;
      state.xTickNodes = this._ddSyncAxisTicksPool(
        xHost, spec.kind, 'x', spec.xTicks, spec.xDirItems,
        {
          toPx: curToX,
          minPx: layout.xTickMinPx,
          maxPx: layout.xTickMaxPx,
          tickY: layout.xTickY,
          earlyTickY: spec.earlyTickY,
        },
        '1'
      );
      if (spec.kind === 'quadrant' && refs.axisYTicks) {
        state.yTickNodes = this._ddSyncAxisTicksPool(
          refs.axisYTicks, 'quadrant', 'y', spec.yTicks, spec.yDirItems,
          {
            toPx: curToY,
            minPx: layout.yTickMinPx,
            maxPx: layout.yTickMaxPx,
            tickX: layout.yTickX,
            tickAnchor: layout.yTickAnchor,
          },
          '1'
        );
      }
      state.labelEls = this._ddSyncLabelsPool(refs.labelsGroup, spec.kind, spec.labelSpec);
      return true;
    },

    _ddStartScatterCameraAnim(svg, wrap, spec) {
      const cameraMode = spec.cameraMode || '';
      if (cameraMode === 'wheel' && wrap?._ddWheelCamState && wrap?._ddZoomAnimRaf) {
        if (this._ddRetargetWheelCameraAnim(wrap, svg, spec)) return true;
      }

      const {
        kind, padL, padT, plotW, plotH, hasZoom, t,
        highResVal, convSlopeVal, linX, linY, animX, animY,
      } = spec;
      const durationMs = Number(spec.durationMs) > 0 ? Number(spec.durationMs) : 240;
      const nowFn = () => (typeof globalThis.performance?.now === 'function' ? globalThis.performance.now() : Date.now());
      const token = (wrap._ddZoomAnimToken = (wrap._ddZoomAnimToken || 0) + 1);
      svg.classList?.remove?.('is-live-motion');
      svg.classList?.add?.('is-camera-anim');

      const refs = this._ddGetSvgRefs(svg, wrap);
      const {
        dotsGroup, gridGroup, bandsGroup, zonesGroup, zoneAttEl, zoneLrnEl,
        axisXGroup, axisYGroup, axisXTicks, axisYTicks, axesGroup, axisOrigin,
        originTextEl, labelsGroup, focusRing, ch, chVx, chHy, tether,
      } = refs;

      // Capture popover geometry only when a dot is actually pinned.
      if (wrap._ddPinnedDot) {
        const pop = wrap.querySelector?.('[data-dd-preview-pop]');
        wrap._ddAnimGeom = this._ddCaptureAnimGeom(svg, pop);
      } else {
        wrap._ddAnimGeom = null;
      }
      const bandSlots = this._ddEnsureBandSlots(bandsGroup, t);
      const dotBindings = spec.dotBindings || this._ddEnsureDotBindings(svg, wrap, dotsGroup, spec.coords || [], kind === 'early');

      const isWheel = cameraMode === 'wheel';
      const initOpacity = isWheel ? '1' : '0.55';
      const xCfg = spec.xCfg || this._ddScatterAxisConfig('x');
      const yCfg = kind === 'quadrant' ? (spec.yCfg || this._ddScatterAxisConfig('y')) : null;
      const fromCam = spec.fromCam || wrap._ddCurrentCamera || wrap._ddCamera || spec.targetCamera;
      const targetCam = spec.targetCamera || wrap._ddTargetCamera || fromCam;

      const buildScaleFromState = (minW, maxW, symW, cfg, pxStart, pxSpan, invertY) => {
        const wSpan = Math.max(maxW - minW, 1e-9);
        const toPx = invertY
          ? v => pxStart + pxSpan - ((this._ddAxisWarp(v, cfg.linThresh, cfg.k, symW) - minW) / wSpan) * pxSpan
          : v => pxStart + ((this._ddAxisWarp(v, cfg.linThresh, cfg.k, symW) - minW) / wSpan) * pxSpan;
        return toPx;
      };

      let wheelState = null;
      let initToX;
      let initToY = null;
      if (isWheel && fromCam && targetCam) {
        const curWXMin = this._ddAxisWarp(fromCam.xMin, xCfg.linThresh, xCfg.k, fromCam.symW_X);
        const curWXMax = this._ddAxisWarp(fromCam.xMax, xCfg.linThresh, xCfg.k, fromCam.symW_X);
        const tgtWXMin = this._ddAxisWarp(targetCam.xMin, xCfg.linThresh, xCfg.k, targetCam.symW_X);
        const tgtWXMax = this._ddAxisWarp(targetCam.xMax, xCfg.linThresh, xCfg.k, targetCam.symW_X);
        const curWYMin = yCfg ? this._ddAxisWarp(fromCam.yMin, yCfg.linThresh, yCfg.k, fromCam.symW_Y) : -1;
        const curWYMax = yCfg ? this._ddAxisWarp(fromCam.yMax, yCfg.linThresh, yCfg.k, fromCam.symW_Y) : 1;
        const tgtWYMin = yCfg ? this._ddAxisWarp(targetCam.yMin, yCfg.linThresh, yCfg.k, targetCam.symW_Y) : -1;
        const tgtWYMax = yCfg ? this._ddAxisWarp(targetCam.yMax, yCfg.linThresh, yCfg.k, targetCam.symW_Y) : 1;
        initToX = buildScaleFromState(curWXMin, curWXMax, fromCam.symW_X, xCfg, padL, plotW, false);
        initToY = yCfg ? buildScaleFromState(curWYMin, curWYMax, fromCam.symW_Y, yCfg, padT, plotH, true) : null;
        const x0 = initToX(0);
        const y0 = initToY ? initToY(0) : (padT + plotH * 0.5);
        const ax0 = Math.max(padL, Math.min(padL + plotW, x0));
        const ay0 = initToY ? Math.max(padT, Math.min(padT + plotH, y0)) : (padT + plotH * 0.5);
        wheelState = {
          kind,
          cur: {
            symW_X: fromCam.symW_X,
            symW_Y: fromCam.symW_Y || 0,
            wXMin: curWXMin,
            wXMax: curWXMax,
            wYMin: curWYMin,
            wYMax: curWYMax,
          },
          target: {
            xMin: targetCam.xMin,
            xMax: targetCam.xMax,
            symW_X: targetCam.symW_X,
            yMin: targetCam.yMin,
            yMax: targetCam.yMax,
            symW_Y: targetCam.symW_Y || 0,
            wXMin: tgtWXMin,
            wXMax: tgtWXMax,
            wYMin: tgtWYMin,
            wYMax: tgtWYMax,
          },
          spec,
          curToX: initToX,
          curToY: initToY,
          curLayout: this._ddComputeScatterAxisLayout(ax0, ay0, x0, y0, padL, padT, plotW, plotH, hasZoom),
          xGridNodes: [],
          yGridNodes: [],
          xTickNodes: [],
          yTickNodes: [],
          labelEls: null,
          lastTs: nowFn(),
        };
        wrap._ddWheelCamState = wheelState;
      } else {
        wrap._ddWheelCamState = null;
        initToX = animX(0).toPx;
        initToY = animY ? animY(0).toPx : null;
      }
      if (wrap._ddChartState) {
        const initCyProg = (wheelState && kind === 'early') ? 1 : 0;
        if (!wrap._ddChartState.liveScale) {
          wrap._ddChartState.liveScale = { toX: initToX, toY: initToY, cyProgress: initCyProg };
        } else {
          wrap._ddChartState.liveScale.toX = initToX;
          wrap._ddChartState.liveScale.toY = initToY;
          wrap._ddChartState.liveScale.cyProgress = initCyProg;
        }
      }

      const initXZero = initToX(0);
      const initYZero = initToY ? initToY(0) : (padT + plotH * 0.5);
      const initAxisX = Math.max(padL, Math.min(padL + plotW, initXZero));
      const initAxisY = initToY ? Math.max(padT, Math.min(padT + plotH, initYZero)) : (padT + plotH * 0.5);
      const initLayout = this._ddComputeScatterAxisLayout(initAxisX, initAxisY, initXZero, initYZero, padL, padT, plotW, plotH, hasZoom);

      const gridInit = this._ddSyncGridPool(
        gridGroup, spec.xTicks, spec.yTicks, padL, padT, plotW, plotH, initToX, initToY, initOpacity
      );
      const xTickNodesInit = this._ddSyncAxisTicksPool(
        kind === 'early' ? axesGroup : axisXTicks,
        kind, 'x', spec.xTicks, spec.xDirItems,
        { toPx: initToX, minPx: initLayout.xTickMinPx, maxPx: initLayout.xTickMaxPx, tickY: initLayout.xTickY, earlyTickY: spec.earlyTickY },
        initOpacity
      );
      const yTickNodesInit = (kind === 'quadrant' && axisYTicks)
        ? this._ddSyncAxisTicksPool(
            axisYTicks, 'quadrant', 'y', spec.yTicks, spec.yDirItems,
            { toPx: initToY, minPx: initLayout.yTickMinPx, maxPx: initLayout.yTickMaxPx, tickX: initLayout.yTickX, tickAnchor: initLayout.yTickAnchor },
            initOpacity
          )
        : [];
      const labelElsInit = this._ddSyncLabelsPool(
        labelsGroup, kind, spec.labelSpec || { html: spec.targetLabelsHtml }
      );
      if (wheelState) {
        wheelState.xGridNodes = gridInit.xGridNodes;
        wheelState.yGridNodes = gridInit.yGridNodes;
        wheelState.xTickNodes = xTickNodesInit;
        wheelState.yTickNodes = yTickNodesInit;
        wheelState.labelEls = labelElsInit;
      }

      const pinnedId = wrap?._ddPinnedDot?.image_id || '';
      const pinnedSpec = pinnedId
        ? (spec.pinnedSpec || spec.coords?.find(c => c.image_id === pinnedId) || null)
        : null;
      let lastOriginKey = '';
      let bandsWereVisible = true;

      const evalWheelCamera = () => {
        const c = wheelState.cur;
        return {
          kind,
          xMin: this._ddAxisUnwarp(c.wXMin, xCfg.linThresh, xCfg.k, c.symW_X),
          xMax: this._ddAxisUnwarp(c.wXMax, xCfg.linThresh, xCfg.k, c.symW_X),
          symW_X: c.symW_X,
          yMin: yCfg ? this._ddAxisUnwarp(c.wYMin, yCfg.linThresh, yCfg.k, c.symW_Y) : -1,
          yMax: yCfg ? this._ddAxisUnwarp(c.wYMax, yCfg.linThresh, yCfg.k, c.symW_Y) : 1,
          symW_Y: c.symW_Y || 0,
        };
      };

      if (wheelState) {
        wrap._ddCurrentCamEval = evalWheelCamera;
      } else {
        const fxInit = animX(0);
        const fyInit = animY ? animY(0) : null;
        wrap._ddCurrentCamEval = () => {
          const xc = fxInit.getCamera();
          const yc = fyInit ? fyInit.getCamera() : { min: -1, max: 1, symW: 0 };
          return {
            kind,
            xMin: xc.min, xMax: xc.max, symW_X: xc.symW,
            yMin: yc.min, yMax: yc.max, symW_Y: yc.symW,
          };
        };
      }

      const renderFrame = (curToX, curToY, symWX, symWY, fadeAlpha, cyProgress, getCamFn) => {
        const curSpec = wheelState ? wheelState.spec : spec;
        const curHasZoom = curSpec.hasZoom;
        const freezeY = Boolean(wheelState && kind === 'early');
        if (wrap._ddChartState) {
          const curCyProg = freezeY ? 1 : cyProgress;
          if (!wrap._ddChartState.liveScale) {
            wrap._ddChartState.liveScale = { toX: curToX, toY: curToY, cyProgress: curCyProg };
          } else {
            wrap._ddChartState.liveScale.toX = curToX;
            wrap._ddChartState.liveScale.toY = curToY;
            wrap._ddChartState.liveScale.cyProgress = curCyProg;
          }
        }

        for (let i = 0; i < dotBindings.length; i++) {
          const b = dotBindings[i];
          const cxStr = curToX(b.x).toFixed(1);
          if (freezeY) {
            if (b.dotEl) b.dotEl.setAttribute('cx', cxStr);
            if (b.ringEl) b.ringEl.setAttribute('cx', cxStr);
          } else {
            const cyVal = curToY ? curToY(b.y) : (b.prevCy + (b.nextCy - b.prevCy) * cyProgress);
            const cyStr = cyVal.toFixed(1);
            if (b.dotEl) {
              b.dotEl.setAttribute('cx', cxStr);
              b.dotEl.setAttribute('cy', cyStr);
            }
            if (b.ringEl) {
              b.ringEl.setAttribute('cx', cxStr);
              b.ringEl.setAttribute('cy', cyStr);
            }
          }
        }

        const curPinned = wrap?._ddPinnedDot || null;
        const activePinned = curPinned
          ? (pinnedSpec && pinnedSpec.image_id === curPinned.image_id ? pinnedSpec : curPinned)
          : null;
        const focusDot = activePinned || wrap?._ddHoverDot || null;
        if (focusDot) {
          const fCx = curToX(focusDot.mean_residual);
          const fCy = curToY
            ? curToY(focusDot.slope)
            : (freezeY ? (focusDot.cy ?? focusDot.prevCy) : ((focusDot.prevCy ?? focusDot.cy) + (focusDot.cy - (focusDot.prevCy ?? focusDot.cy)) * cyProgress));
          this._ddSyncScatterFocusVisuals?.(wrap, svg, focusDot, fCx, fCy, { focusRing, ch, chVx, chHy });
          if (kind === 'quadrant' && !this._ddUpdateScatterTrajectoryInPlace(wrap, curToX, curToY)) {
            this._syncDatasetDiagScatterTrajectory?.(wrap, { toX: curToX, toY: curToY, skipDomScan: true });
          }
          if (activePinned) {
            wrap._ddPopDetached = true;
            if (wrap._ddPopHovered) wrap._ddPopRepositionPending = true;
            this._updateDatasetDiagPinTether?.(wrap, fCx, fCy, tether);
          }
        }

        const curXZero = curToX(0);
        const curYZero = curToY ? curToY(0) : (padT + plotH * 0.5);
        const curAxisX = Math.max(padL, Math.min(padL + plotW, curXZero));
        const curAxisY = curToY ? Math.max(padT, Math.min(padT + plotH, curYZero)) : (padT + plotH * 0.5);
        const layout = this._ddComputeScatterAxisLayout(curAxisX, curAxisY, curXZero, curYZero, padL, padT, plotW, plotH, curHasZoom);
        if (wheelState) wheelState.curLayout = layout;

        if (kind === 'quadrant' && axisXGroup) {
          axisXGroup.style.transform = `translateY(${curAxisY.toFixed(1)}px)`;
        }
        if (axisYGroup) {
          axisYGroup.style.transform = `translateX(${curAxisX.toFixed(1)}px)`;
        }
        if (axisOrigin) {
          const origY = kind === 'early' ? curSpec.earlyTickY : curAxisY;
          axisOrigin.style.transform = `translate(${curAxisX.toFixed(1)}px,${origY.toFixed(1)}px)`;
          const ax = Math.max(0, Math.min(1, (Math.min(curXZero - padL, padL + plotW - curXZero) - 2) / 14));
          const ay = kind === 'early' ? 1 : Math.max(0, Math.min(1, (Math.min(curYZero - padT, padT + plotH - curYZero) - 2) / 14));
          axisOrigin.style.opacity = (ax * ay).toFixed(2);
          if (originTextEl && kind === 'quadrant') {
            const originKey = `${layout.originX}|${layout.originY}|${layout.originAnchor}`;
            if (originKey !== lastOriginKey) {
              lastOriginKey = originKey;
              originTextEl.setAttribute('x', String(layout.originX));
              originTextEl.setAttribute('y', String(layout.originY));
              originTextEl.setAttribute('text-anchor', layout.originAnchor);
            }
          }
        }

        const curLabels = wheelState ? wheelState.labelEls : labelElsInit;
        const threshHighEl = curLabels?.threshHighEl || null;
        const threshConvEl = curLabels?.threshConvEl || null;
        const zoneAttLabelEl = curLabels?.zoneAttEl || null;
        const zoneLrnLabelEl = curLabels?.zoneLrnEl || null;

        const curXHigh = curToX(highResVal);
        const curAttX = Math.max(padL, Math.min(padL + plotW, curXHigh));
        const curAttW = Math.max(0, padL + plotW - curAttX);
        const liveZones = wrap._ddChartState ? (wrap._ddChartState.liveZones || (wrap._ddChartState.liveZones = [])) : null;
        if (liveZones) liveZones.length = 0;
        if (kind === 'quadrant') {
          const curYConv = curToY(convSlopeVal);
          const curAttH = Math.max(0, Math.min(padT + plotH, curYConv) - padT);
          const curLearningY = Math.max(padT, Math.min(padT + plotH, curToY(spec.learningSlopeVal)));
          const curLrnH = Math.max(0, padT + plotH - curLearningY);
          const attOk = curAttW > 4 && curAttH > 4;
          const lrnOk = curAttW > 4 && curLrnH > 4;
          if (liveZones) {
            if (attOk) liveZones.push({ preset: 'attention', x1: curAttX, x2: padL + plotW, y1: padT, y2: padT + curAttH, exclusiveBottom: true });
            if (lrnOk) liveZones.push({ preset: 'learning', x1: curAttX, x2: padL + plotW, y1: curLearningY, y2: padT + plotH });
          }
          if (zoneAttEl) this._ddSetZoneRectGeom(zoneAttEl, curAttX, padT, curAttW, curAttH, attOk);
          else this._ddReconcileZoneRect(zonesGroup, 'attention', curAttX, padT, curAttW, curAttH, attOk);
          if (zoneLrnEl) this._ddSetZoneRectGeom(zoneLrnEl, curAttX, curLearningY, curAttW, curLrnH, lrnOk);
          else this._ddReconcileZoneRect(zonesGroup, 'learning', curAttX, curLearningY, curAttW, curLrnH, lrnOk);
          const curAttLabelVis = curAttW > 54 && curAttH > 20;
          if (threshHighEl) {
            const vis = curXHigh >= padL + 8 && curXHigh <= padL + plotW - 16;
            const highText = threshHighEl.textContent || `+${Math.round(highResVal * 100)}%`;
            const attText = zoneAttLabelEl?.textContent || curSpec.labelSpec?.att?.text || '';
            const cly = (curAttW > 28 && curYConv >= padT + 14 && curYConv <= padT + plotH - 8)
              ? (Math.abs(curYConv - curAxisY) < 12 ? curYConv + 11 : curYConv - 4)
              : null;
            const topObs = curHasZoom ? [] : (curSpec.topObstacles || []);
            const highPos = this._ddResolveScatterHighLabel(padL, padT, plotW, plotH, curXHigh, highText, curAttLabelVis, attText, cly, topObs, curAxisX);
            threshHighEl.setAttribute('x', highPos.x);
            threshHighEl.setAttribute('y', highPos.y);
            threshHighEl.setAttribute('text-anchor', highPos.anchor);
            threshHighEl.style.opacity = vis ? '1' : '0';
          }
          if (threshConvEl) {
            const vis = curAttW > 28 && curYConv >= padT + 14 && curYConv <= padT + plotH - 8;
            const cly = Math.abs(curYConv - curAxisY) < 12 ? curYConv + 11 : curYConv - 4;
            threshConvEl.setAttribute('x', (curAttX + 4).toFixed(1));
            threshConvEl.setAttribute('y', cly.toFixed(1));
            threshConvEl.style.opacity = vis ? '1' : '0';
          }
          if (zoneAttLabelEl) zoneAttLabelEl.style.opacity = curAttLabelVis ? '1' : '0';
          if (zoneLrnLabelEl) zoneLrnLabelEl.style.opacity = (curAttW > 54 && curLrnH > 20) ? '1' : '0';
        } else {
          if (liveZones && curAttW > 4) {
            liveZones.push({ preset: 'attention', x1: curAttX, x2: padL + plotW, y1: padT, y2: padT + plotH });
          }
          if (zoneAttEl) this._ddSetZoneRectGeom(zoneAttEl, curAttX, padT, curAttW, plotH, curAttW > 4);
          else this._ddReconcileZoneRect(zonesGroup, 'attention', curAttX, padT, curAttW, plotH, curAttW > 4);
          const curAttLabelVis = curAttW > 54;
          if (threshHighEl) {
            const vis = curXHigh >= padL + 8 && curXHigh <= padL + plotW - 16;
            const highText = threshHighEl.textContent || `+${Math.round(highResVal * 100)}%`;
            const attText = zoneAttLabelEl?.textContent || curSpec.labelSpec?.att?.text || '';
            const topObs = curHasZoom ? [] : (curSpec.topObstacles || []);
            const highPos = this._ddResolveScatterHighLabel(padL, padT, plotW, plotH, curXHigh, highText, curAttLabelVis, attText, null, topObs);
            threshHighEl.setAttribute('x', highPos.x);
            threshHighEl.setAttribute('y', highPos.y);
            threshHighEl.setAttribute('text-anchor', highPos.anchor);
            threshHighEl.style.opacity = vis ? '1' : '0';
          }
          if (zoneAttLabelEl) zoneAttLabelEl.style.opacity = curAttLabelVis ? '1' : '0';
        }

        if (bandsGroup && bandSlots) {
          if (symWX > 0.01 || symWY > 0.01) {
            bandsWereVisible = true;
            const curCamNow = getCamFn();
            this._ddPatchBandSlots(
              bandSlots, padL, padT, plotW, plotH,
              curCamNow.xMin, curCamNow.xMax, curCamNow.yMin, curCamNow.yMax,
              symWX, symWY, curToX, curToY, layout, linX, linY,
              kind === 'quadrant', curAttW > 54
            );
          } else if (bandsWereVisible) {
            bandsWereVisible = false;
            for (const name of ['xPos', 'xNeg', 'yPos', 'yNeg']) {
              bandSlots[name]?.g?.setAttribute?.('display', 'none');
            }
          }
        }

        const xGNodes = wheelState ? wheelState.xGridNodes : gridInit.xGridNodes;
        const yGNodes = wheelState ? wheelState.yGridNodes : gridInit.yGridNodes;
        const xTNodes = wheelState ? wheelState.xTickNodes : xTickNodesInit;
        const yTNodes = wheelState ? wheelState.yTickNodes : yTickNodesInit;
        const syncGridNodes = (nodes, fn, minPx, maxPx, a1, a2) => {
          for (let i = 0; i < nodes.length; i++) {
            const { el, v } = nodes[i];
            const px = fn(v);
            const vis = px >= minPx && px <= maxPx;
            el.style.display = vis ? '' : 'none';
            if (vis) {
              const pxStr = px.toFixed(1);
              el.setAttribute(a1, pxStr);
              el.setAttribute(a2, pxStr);
              el.style.opacity = fadeAlpha;
            }
          }
        };
        const syncTickNodes = (ticks, nodes, fn, minPx, maxPx, isY) => {
          for (let i = 0; i < ticks.length; i++) {
            const node = nodes[i];
            if (!node) continue;
            const px = fn(ticks[i].v);
            const vis = px >= minPx && px <= maxPx;
            const pxStr = vis ? px.toFixed(1) : '';
            if (node.line) {
              node.line.style.display = vis ? '' : 'none';
              if (vis) {
                node.line.setAttribute(isY ? 'y1' : 'x1', pxStr);
                node.line.setAttribute(isY ? 'y2' : 'x2', pxStr);
                node.line.style.opacity = fadeAlpha;
              }
            }
            if (node.text) {
              node.text.style.display = vis ? '' : 'none';
              if (vis) {
                if (isY) {
                  node.text.setAttribute('x', String(layout.yTickX));
                  node.text.setAttribute('y', (px + 3.5).toFixed(1));
                  node.text.setAttribute('text-anchor', layout.yTickAnchor);
                } else {
                  node.text.setAttribute('x', pxStr);
                  if (kind === 'quadrant') node.text.setAttribute('y', String(layout.xTickY));
                }
                node.text.style.opacity = fadeAlpha;
              }
            }
          }
        };
        syncGridNodes(xGNodes, curToX, padL + 1, padL + plotW - 1, 'x1', 'x2');
        syncGridNodes(yGNodes, curToY, padT + 1, padT + plotH - 1, 'y1', 'y2');
        syncTickNodes(curSpec.xTicks, xTNodes, curToX, layout.xTickMinPx, layout.xTickMaxPx, false);
        syncTickNodes(curSpec.yTicks, yTNodes, curToY, layout.yTickMinPx, layout.yTickMaxPx, true);
      };

      const stepAxisDamp = (curMin, curMax, curSym, tgtMin, tgtMax, tgtSym, alpha, pxSpan) => {
        const curSpan = Math.max(1e-9, curMax - curMin);
        const tgtSpan = Math.max(1e-9, tgtMax - tgtMin);
        let nextSpan;
        let u;
        if (Math.abs(tgtSpan - curSpan) > 1e-7 * Math.max(curSpan, tgtSpan)) {
          nextSpan = Math.exp(Math.log(curSpan) + (Math.log(tgtSpan) - Math.log(curSpan)) * alpha);
          u = (nextSpan - curSpan) / (tgtSpan - curSpan);
        } else {
          nextSpan = curSpan + (tgtSpan - curSpan) * alpha;
          u = alpha;
        }
        const nextMin = curMin + (tgtMin - curMin) * u;
        const nextMax = nextMin + nextSpan;
        const nextSym = curSym + (tgtSym - curSym) * alpha;
        const errPx = Math.max(Math.abs(nextMin - tgtMin), Math.abs(nextMax - tgtMax)) / tgtSpan * pxSpan;
        const errSym = Math.abs(nextSym - tgtSym);
        return { min: nextMin, max: nextMax, sym: nextSym, settled: errPx <= 0.35 && errSym <= 1e-3 };
      };

      const startTs = nowFn();
      const finishAnim = finalCommit => {
        wrap._ddZoomAnimRaf = 0;
        wrap._ddWheelCamState = null;
        wrap._ddCurrentCamEval = null;
        wrap._ddAnimGeom = null;
        if (wrap._ddChartState) {
          wrap._ddChartState.liveScale = null;
          wrap._ddChartState.liveZones = null;
        }
        finalCommit();
        svg.classList?.remove?.('is-camera-anim');
      };

      const tick = () => {
        if (wrap._ddZoomAnimToken !== token) return;
        if (wheelState) {
          const now = nowFn();
          const dt = Math.max(0, now - wheelState.lastTs);
          wheelState.lastTs = now;
          const alpha = dt <= 0 ? 0 : (1 - Math.exp(-dt / 55));
          const c = wheelState.cur;
          const tgt = wheelState.target;
          const sx = stepAxisDamp(c.wXMin, c.wXMax, c.symW_X, tgt.wXMin, tgt.wXMax, tgt.symW_X, alpha, plotW);
          c.wXMin = sx.min;
          c.wXMax = sx.max;
          c.symW_X = sx.sym;
          let ySettled = true;
          if (yCfg) {
            const sy = stepAxisDamp(c.wYMin, c.wYMax, c.symW_Y, tgt.wYMin, tgt.wYMax, tgt.symW_Y, alpha, plotH);
            c.wYMin = sy.min;
            c.wYMax = sy.max;
            c.symW_Y = sy.sym;
            ySettled = sy.settled;
          }
          if (sx.settled && ySettled) {
            finishAnim(wheelState.spec.commitFinal);
            return;
          }
          const curToX = buildScaleFromState(c.wXMin, c.wXMax, c.symW_X, xCfg, padL, plotW, false);
          const curToY = yCfg ? buildScaleFromState(c.wYMin, c.wYMax, c.symW_Y, yCfg, padT, plotH, true) : null;
          wheelState.curToX = curToX;
          wheelState.curToY = curToY;
          renderFrame(curToX, curToY, c.symW_X, c.symW_Y || 0, '1', 1, evalWheelCamera);
          wrap._ddZoomAnimRaf = globalThis.requestAnimationFrame(tick);
          return;
        }

        const elapsed = Math.max(0, nowFn() - startTs);
        const rawP = Math.min(1, elapsed / durationMs);
        const eased = 1 - Math.pow(1 - rawP, 3);
        if (rawP >= 1) {
          finishAnim(spec.commitFinal);
          return;
        }
        const fx = animX(eased);
        const fy = animY ? animY(eased) : null;
        const evalEaseCam = () => {
          const xc = fx.getCamera();
          const yc = fy ? fy.getCamera() : { min: -1, max: 1, symW: 0 };
          return {
            kind,
            xMin: xc.min, xMax: xc.max, symW_X: xc.symW,
            yMin: yc.min, yMax: yc.max, symW_Y: yc.symW,
          };
        };
        wrap._ddCurrentCamEval = evalEaseCam;
        const fadeAlpha = Math.min(1, Math.max(0.55, rawP * 2.2)).toFixed(2);
        renderFrame(fx.toPx, fy ? fy.toPx : null, fx.symW, fy ? fy.symW : 0, fadeAlpha, eased, evalEaseCam);
        wrap._ddZoomAnimRaf = globalThis.requestAnimationFrame(tick);
      };

      const firstRaf = globalThis.requestAnimationFrame(tick);
      if (!firstRaf) {
        finishAnim(wheelState ? wheelState.spec.commitFinal : spec.commitFinal);
        return false;
      }
      wrap._ddZoomAnimRaf = firstRaf;
      return true;
    },
  };
})();
