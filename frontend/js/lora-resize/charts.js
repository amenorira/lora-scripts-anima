/* Interactive SVG chart renderers for the LoRA Resize workspace. */
(function () {
  const esc = s => window.escHtml(s);
  const formatBytes = bytes => window.formatBytes(bytes);

  function formatFro(ratio, digits = 1) {
    if (ratio === null || ratio === undefined || !Number.isFinite(Number(ratio))) return '—';
    return (Number(ratio) * 100).toFixed(digits) + '%';
  }

  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }

  function formatParamValue(method, value) {
    if (!Number.isFinite(value)) return '—';
    if (method === 'fixed') return 'r' + Math.round(value);
    if (method === 'sv_ratio') return value.toFixed(1) + 'x';
    return value.toFixed(2);
  }

  function formatParamDetailed(method, value) {
    if (!Number.isFinite(value)) return '—';
    if (method === 'fixed') return 'r' + Math.round(value);
    if (method === 'sv_ratio') return value.toFixed(1) + 'x';
    return value.toFixed(4).replace(/(\.\d{2,}?)0+$/, '$1');
  }

  function sweepBounds(sweep) {
    if (!sweep) return { minX: 0, maxX: 1 };
    if (sweep.method === 'sv_fro') return { minX: Math.min(0.85, sweep.minX), maxX: 1.0 };
    if (sweep.method === 'sv_cumulative') return { minX: Math.min(0.5, sweep.minX), maxX: 1.0 };
    return { minX: sweep.minX, maxX: sweep.maxX };
  }

  function xToProgress(sweep, x) {
    if (!sweep || !sweep.points.length) return 0;
    const { minX, maxX } = sweepBounds(sweep);
    if (maxX <= minX) return 0;
    if (sweep.method === 'sv_ratio') {
      const safeX = clamp(x, minX, maxX);
      return Math.log(safeX / minX) / Math.log(maxX / minX);
    }
    return clamp((x - minX) / (maxX - minX), 0, 1);
  }

  function progressToX(sweep, progress) {
    if (!sweep || !sweep.points.length) return 0;
    const p = clamp(progress, 0, 1);
    const { minX, maxX } = sweepBounds(sweep);
    if (sweep.method === 'fixed') return Math.round(minX + p * (maxX - minX));
    if (sweep.method === 'sv_ratio') return Number((minX * Math.pow(maxX / minX, p)).toFixed(1));
    return Number(clamp(minX + p * (maxX - minX), 0.5, 0.9999).toFixed(4));
  }

  function sampleSweepAtProgress(sweep, progress) {
    if (!sweep || !sweep.points.length) return null;
    const targetX = progressToX(sweep, progress);
    const pts = sweep.points;
    let best = pts[0];
    let bestDist = Math.abs(pts[0].x - targetX);
    for (let i = 1; i < pts.length; i++) {
      const d = Math.abs(pts[i].x - targetX);
      if (d < bestDist) {
        best = pts[i];
        bestDist = d;
      }
    }
    return best;
  }

  function getTradeoffMarker(sweep, currentX, currentSim = null) {
    if (!sweep || !sweep.points.length) {
      return { pct: 0, flipped: false, label: '—', values: ['—', '—', '—', '—'] };
    }
    const safeX = Number.isFinite(Number(currentX)) ? Number(currentX) : sweep.minX;
    const prog = xToProgress(sweep, safeX);
    const pct = Number((prog * 100).toFixed(2));
    const label = formatParamDetailed(sweep.method, safeX);
    if (currentSim) {
      const sizePercent = Number.isFinite(currentSim.sizeRatio) ? currentSim.sizeRatio * 100 : 100;
      return {
        pct,
        flipped: pct > 75,
        label,
        values: [
          label,
          formatFro(currentSim.avgFroRetained, 1),
          formatFro(currentSim.minFroRetained, 1),
          `${sizePercent.toFixed(1)}% (${formatBytes(currentSim.estimatedSizeBytes)})`,
        ],
      };
    }
    const pt = sampleSweepAtProgress(sweep, prog);
    const values = pt
      ? [
          label,
          formatFro(pt.avgFro, 1),
          formatFro(pt.minFro, 1),
          `${(Number.isFinite(pt.sizePercent) ? pt.sizePercent : 100).toFixed(1)}% (${formatBytes(pt.estimatedBytes)})`,
        ]
      : ['—', '—', '—', '—'];
    return { pct, flipped: pct > 75, label, values };
  }

  /* Chart A: Threshold / Rank Trade-off Curve (marker decoupled from SVG x-html) */
  function renderTradeoffChart(sweep, t) {
    if (!sweep || !sweep.points.length) return '';
    const pts = sweep.points;
    const finiteSizes = pts.map(p => (Number.isFinite(p.sizePercent) ? p.sizePercent : 100));
    const maxSizePct = Math.max(100, ...finiteSizes);
    const yMax = Math.max(100, Math.ceil(maxSizePct / 10) * 10);

    const singlePoint = pts.length === 1;
    const xs = singlePoint ? [0, 100] : pts.map(p => xToProgress(sweep, p.x) * 100);
    const yPts = singlePoint ? [pts[0], pts[0]] : pts;

    const avgFroY = yPts.map(p => 100 - clamp(((p.avgFro ?? 0) * 100) / yMax, 0, 1) * 100);
    const minFroY = yPts.map(p => 100 - clamp(((p.minFro ?? p.avgFro ?? 0) * 100) / yMax, 0, 1) * 100);
    const sizeY = yPts.map(p => 100 - clamp((Number.isFinite(p.sizePercent) ? p.sizePercent : 100) / yMax, 0, 1) * 100);

    const froCoords = yPts.map((_, i) => `${xs[i].toFixed(2)},${avgFroY[i].toFixed(2)}`);
    const minFroCoords = yPts.map((_, i) => `${xs[i].toFixed(2)},${minFroY[i].toFixed(2)}`);
    const sizeCoords = yPts.map((_, i) => `${xs[i].toFixed(2)},${sizeY[i].toFixed(2)}`);

    const froLine = `M ${froCoords.join(' L ')}`;
    const minFroLine = `M ${minFroCoords.join(' L ')}`;
    const bandPath = `M ${froCoords.join(' L ')} L ${minFroCoords.slice().reverse().join(' L ')} Z`;
    const sizeLine = `M ${sizeCoords.join(' L ')}`;

    let capZoneHtml = '';
    if (sweep.method !== 'fixed') {
      const firstCapIdx = pts.findIndex(p => p.cappedCount > 0);
      if (firstCapIdx >= 0) {
        const capX = xToProgress(sweep, pts[firstCapIdx].x) * 100;
        capZoneHtml = `<rect class="lrz-cap-zone" x="${capX.toFixed(2)}" y="0" width="${Math.max(0, 100 - capX).toFixed(2)}" height="100" />`;
      }
    }

    let kneeHtml = '';
    if (sweep.recommended) {
      const rec = sweep.recommended;
      const rx = (xToProgress(sweep, rec.x) * 100).toFixed(2);
      const ry = (100 - clamp(((rec.avgFro ?? 0) * 100) / yMax, 0, 1) * 100).toFixed(2);
      kneeHtml = `<div class="lrz-knee-pin" style="left:${rx}%;top:${ry}%" title="${esc(t('loraResize.presetRecommended'))}: ${esc(formatParamDetailed(sweep.method, rec.x))}"></div>`;
    }

    const yTicks = [1, 0.75, 0.5, 0.25, 0].map(frac => ({
      label: Math.round(frac * yMax) + '%',
      y: ((1 - frac) * 100).toFixed(1),
    }));

    const { minX, maxX } = sweepBounds(sweep);
    const xTickFractions = maxX <= minX ? [0] : [0, 0.25, 0.5, 0.75, 1];
    const seenTicks = new Set();
    const xTickHtml = xTickFractions.map((f, idx) => {
      const txt = (sweep.method === 'sv_fro' || sweep.method === 'sv_cumulative')
        ? (minX + f * (maxX - minX)).toFixed(2)
        : formatParamValue(sweep.method, progressToX(sweep, f));
      const isEdge = idx === 0 || idx === xTickFractions.length - 1;
      if (!isEdge && seenTicks.has(txt)) return '';
      seenTicks.add(txt);
      const align = idx === 0 ? 'is-start' : (idx === xTickFractions.length - 1 ? 'is-end' : '');
      return `<span class="lrz-xtick ${align}" style="left:${(f * 100).toFixed(0)}%">${esc(txt)}</span>`;
    }).join('');

    const gridH = yTicks.map(tick =>
      `<line x1="0" y1="${tick.y}" x2="100" y2="${tick.y}" class="lr-grid-h" />`
    ).join('');
    const yTickHtml = yTicks.map(tick =>
      `<span class="lr-ytick-label" style="bottom:${(100 - parseFloat(tick.y)).toFixed(1)}%">${esc(tick.label)}</span>`
    ).join('');

    const paramHeading = sweep.method === 'fixed' ? t('loraResize.targetRank') : t('loraResize.dynamicParam');

    return `
      <div class="lrz-inspect-bar">
        <div class="lrz-inspect-grid" data-chart-readout>
          <span><small>${esc(paramHeading)}</small><b data-chart-value data-default-value="—">—</b></span>
          <span><small>${esc(t('loraResize.avgFro'))}</small><b data-chart-value data-default-value="—">—</b></span>
          <span><small>${esc(t('loraResize.minFro'))}</small><b data-chart-value data-default-value="—">—</b></span>
          <span><small>${esc(t('loraResize.estSizeRatio'))}</small><b data-chart-value data-default-value="—">—</b></span>
        </div>
      </div>
      <div class="lrz-chart-box">
        <div class="lr-chart-yaxis"><div class="lr-yaxis-ticks">${yTickHtml}</div></div>
        <div class="lrz-plot lrz-tradeoff-plot" data-chart-plot role="img" aria-label="${esc(t('loraResize.tradeoffTitle'))}">
          <svg class="lr-grid-svg" viewBox="0 0 100 100" preserveAspectRatio="none">
            ${capZoneHtml}
            ${gridH}
            <line x1="25" y1="0" x2="25" y2="100" class="lr-grid-v" />
            <line x1="50" y1="0" x2="50" y2="100" class="lr-grid-v" />
            <line x1="75" y1="0" x2="75" y2="100" class="lr-grid-v" />
          </svg>
          <svg class="lr-preview-svg" viewBox="0 0 100 100" preserveAspectRatio="none">
            <path class="lrz-curve-band" d="${bandPath}"></path>
            <path class="lrz-curve-minfro" d="${minFroLine}"></path>
            <path class="lr-curve-current" d="${froLine}"></path>
            <path class="lrz-curve-size" d="${sizeLine}"></path>
          </svg>
          ${kneeHtml}
          <div class="lrz-marker-line" data-lrz-marker style="left:0%">
            <span class="lrz-marker-tag" data-lrz-marker-tag>—</span>
          </div>
          <div class="lr-hover-indicator" data-chart-indicator style="display:none"></div>
        </div>
      </div>
      <div class="lrz-axis-row lrz-axis-positioned">${xTickHtml}</div>
      <div class="lrz-legend">
        <span><i class="lrz-swatch-accent"></i><span>${esc(t('loraResize.avgFro'))}</span></span>
        <span><i class="lrz-swatch-band"></i><span>${esc(t('loraResize.minFroEnvelope'))}</span></span>
        <span><i class="lrz-swatch-size"></i><span>${esc(t('loraResize.estSizeRatio'))}</span></span>
        <span><i class="lrz-swatch-marker"></i><span>${esc(t('loraResize.currentSetting'))}</span></span>
        ${sweep.method !== 'fixed' ? `<span><i class="lrz-swatch-cap"></i><span>${esc(t('loraResize.capZoneLegend'))}</span></span>` : ''}
      </div>`;
  }

  function sampleTradeoff(sweep, progress) {
    const pt = sampleSweepAtProgress(sweep, progress);
    if (!pt) return null;
    const sizePct = Number.isFinite(pt.sizePercent) ? pt.sizePercent : 100;
    return [
      formatParamDetailed(sweep.method, pt.x),
      formatFro(pt.avgFro, 1),
      formatFro(pt.minFro, 1),
      `${sizePct.toFixed(1)}% (${formatBytes(pt.estimatedBytes)})`,
    ];
  }

  /* Chart B: Per-Layer Distribution Bar Chart (Rank mode or Fro Retention mode) */
  function renderDistributionChart(layers, selectedName, viewMode, sortMode, t, groupLabelFn) {
    if (!layers || !layers.length) return '';
    const count = layers.length;
    const isFroMode = viewMode === 'fro';
    const maxRank = Math.max(1, ...layers.map(l => Math.max(l.oldRank, l.newRank)));
    const yTicks = [1, 0.75, 0.5, 0.25, 0].map(frac => ({
      label: isFroMode ? (Math.round(frac * 100) + '%') : String(Math.round(frac * maxRank)),
      y: ((1 - frac) * 100).toFixed(1),
    }));

    const slotW = 100 / count;
    const rawPad = count > 80 ? slotW * 0.08 : slotW * 0.16;
    const barW = Math.min(slotW, Math.max(0.15, slotW - rawPad * 2));
    const pad = Math.max(0, (slotW - barW) / 2);

    const bars = layers.map((layer, idx) => {
      const x = (idx * slotW + pad).toFixed(3);
      const w = barW.toFixed(3);
      const sel = layer.name === selectedName ? ' is-selected' : '';
      const hit = `<rect class="lrz-bar-hit" x="${(idx * slotW).toFixed(3)}" y="0" width="${slotW.toFixed(3)}" height="100" />`;

      if (isFroMode) {
        const fro = layer.froRetained;
        const h = fro === null ? 6 : clamp(fro * 100, 0, 100);
        const y = (100 - h).toFixed(2);
        const cls = layer.zeroFallback || fro === null
          ? 'lrz-bar-new is-zero'
          : fro >= 0.95
            ? 'lrz-bar-new is-ok'
            : fro >= 0.85
              ? 'lrz-bar-new is-capped'
              : 'lrz-bar-new is-zero';
        return `<g class="lrz-bar-group${sel}" data-layer-name="${esc(layer.name)}">${hit}`
          + `<rect class="${cls}" x="${x}" y="${y}" width="${w}" height="${h.toFixed(2)}" /></g>`;
      }

      const oldH = clamp((layer.oldRank / maxRank) * 100, 0, 100);
      const newH = clamp((layer.newRank / maxRank) * 100, 0, 100);
      const oldY = (100 - oldH).toFixed(2);
      const newY = (100 - newH).toFixed(2);
      const cls = layer.zeroFallback
        ? 'lrz-bar-new is-zero'
        : layer.capped
          ? 'lrz-bar-new is-capped'
          : 'lrz-bar-new';
      return `<g class="lrz-bar-group${sel}" data-layer-name="${esc(layer.name)}">${hit}`
        + `<rect class="lrz-bar-old" x="${x}" y="${oldY}" width="${w}" height="${oldH.toFixed(2)}" />`
        + `<rect class="${cls}" x="${x}" y="${newY}" width="${w}" height="${newH.toFixed(2)}" /></g>`;
    }).join('');

    let groupDividers = '';
    let groupAxisHtml = '';
    if (sortMode === 'group') {
      const spans = [];
      let cur = null;
      for (let i = 0; i < count; i++) {
        const g = layers[i].moduleGroup;
        if (!cur || cur.group !== g) {
          cur = { group: g, start: i, count: 1 };
          spans.push(cur);
        } else {
          cur.count++;
        }
      }
      groupDividers = spans.slice(1).map(sp => {
        const gx = (sp.start * slotW).toFixed(2);
        return `<line x1="${gx}" y1="0" x2="${gx}" y2="100" class="lrz-group-divider" />`;
      }).join('');
      groupAxisHtml = `<div class="lrz-group-axis">${spans.map(sp => {
        const pct = ((sp.count / count) * 100).toFixed(2);
        const label = typeof groupLabelFn === 'function' ? groupLabelFn(sp.group, true) : sp.group;
        return `<span style="width:${pct}%" title="${esc(label)} (${sp.count})">${esc(label)}</span>`;
      }).join('')}</div>`;
    }

    const gridH = yTicks.map(tick =>
      `<line x1="0" y1="${tick.y}" x2="100" y2="${tick.y}" class="lr-grid-h" />`
    ).join('');
    const yTickHtml = yTicks.map(tick =>
      `<span class="lr-ytick-label" style="bottom:${(100 - parseFloat(tick.y)).toFixed(1)}%">${esc(tick.label)}</span>`
    ).join('');

    const legendHtml = isFroMode
      ? `<span><i class="lrz-swatch-ok"></i><span>&ge; 95%</span></span>
         <span><i class="lrz-swatch-warn"></i><span>85%–95%</span></span>
         <span><i class="lrz-swatch-danger"></i><span>&lt; 85% / ${esc(t('loraResize.statusZero'))}</span></span>`
      : `<span><i class="lrz-swatch-old"></i><span>${esc(t('loraResize.oldRank'))}</span></span>
         <span><i class="lrz-swatch-accent"></i><span>${esc(t('loraResize.newRank'))}</span></span>
         <span><i class="lrz-swatch-warn"></i><span>${esc(t('loraResize.statusCapped'))}</span></span>
         <span><i class="lrz-swatch-danger"></i><span>${esc(t('loraResize.statusZero'))}</span></span>`;

    return `
      <div class="lrz-chart-box">
        <div class="lr-chart-yaxis"><div class="lr-yaxis-ticks">${yTickHtml}</div></div>
        <div class="lrz-plot lrz-dist-plot" role="img" aria-label="${esc(t('loraResize.distributionTitle'))}">
          <svg class="lr-grid-svg" viewBox="0 0 100 100" preserveAspectRatio="none">${gridH}${groupDividers}</svg>
          <svg class="lrz-dist-svg" viewBox="0 0 100 100" preserveAspectRatio="none">${bars}</svg>
        </div>
      </div>
      ${groupAxisHtml}
      <div class="lrz-legend">${legendHtml}</div>`;
  }

  /* Chart C: Selected Layer Singular Value Spectrum (Dual Y-Axis + Clickable Bars) */
  function buildSpectrumData(layerSim, logScale) {
    if (!layerSim || !Array.isArray(layerSim.singularValues) || !layerSim.singularValues.length) return null;
    const S = layerSim.singularValues;
    const n = S.length;
    let rawMaxS = 0;
    for (let i = 0; i < n; i++) {
      const v = Math.abs(Number(S[i]) || 0);
      if (v > rawMaxS) rawMaxS = v;
    }
    const hasSignal = rawMaxS > 0;
    const cumFro = new Array(n);

    if (!hasSignal) {
      cumFro.fill(null);
    } else if (layerSim.normCumSq && layerSim.normCumSq.length === n) {
      for (let i = 0; i < n; i++) {
        cumFro[i] = Math.min(1, Math.sqrt(Math.max(0, layerSim.normCumSq[i])));
      }
    } else {
      let totalSq = 0;
      for (let i = 0; i < n; i++) {
        const rel = Math.abs(Number(S[i]) || 0) / rawMaxS;
        totalSq += rel * rel;
      }
      let acc = 0;
      for (let i = 0; i < n; i++) {
        const rel = Math.abs(Number(S[i]) || 0) / rawMaxS;
        acc += rel * rel;
        cumFro[i] = totalSq > 0 ? Math.min(1, Math.sqrt(acc / totalSq)) : null;
      }
    }

    const logDecades = 4;
    const minRel = Math.pow(10, -logDecades);
    const normS = S.map(v => {
      const absV = Math.abs(Number(v) || 0);
      if (!hasSignal || !(absV > 0)) return 0;
      const rel = absV / rawMaxS;
      if (!logScale) return clamp(rel, 0, 1);
      if (rel <= minRel) return 0;
      return clamp((Math.log10(rel) + logDecades) / logDecades, 0, 1);
    });

    return {
      S,
      n,
      maxS: rawMaxS,
      hasSignal,
      cumFro,
      normS,
      newRank: layerSim.newRank,
      logScale: !!logScale,
    };
  }

  function formatSvNumber(sv) {
    const n = Number(sv) || 0;
    if (n === 0) return '0';
    return Math.abs(n) < 0.001 || Math.abs(n) >= 1000 ? n.toExponential(2) : n.toFixed(4);
  }

  function renderSpectrumChart(spec, t) {
    if (!spec || !spec.n) return '';
    const { n, normS, cumFro, newRank, logScale, hasSignal } = spec;
    const slotW = 100 / n;
    const rawPad = slotW * 0.14;
    const barW = Math.min(slotW, Math.max(0.2, slotW - rawPad * 2));
    const pad = Math.max(0, (slotW - barW) / 2);

    const bars = normS.map((hNorm, i) => {
      const x = (i * slotW + pad).toFixed(3);
      const h = (hNorm * 100).toFixed(2);
      const y = (100 - hNorm * 100).toFixed(2);
      const retained = i < newRank;
      return `<g class="lrz-spec-group" data-sv-index="${i + 1}">`
        + `<rect class="lrz-bar-hit" x="${(i * slotW).toFixed(3)}" y="0" width="${slotW.toFixed(3)}" height="100" />`
        + `<rect class="${retained ? 'lrz-spec-bar-kept' : 'lrz-spec-bar-drop'}" x="${x}" y="${y}" width="${barW.toFixed(3)}" height="${h}" />`
        + `</g>`;
    }).join('');

    let cumLineHtml = '';
    if (hasSignal && cumFro.every(c => c !== null && Number.isFinite(c))) {
      if (n === 1) {
        const cy = (100 - clamp(cumFro[0], 0, 1) * 100).toFixed(2);
        cumLineHtml = `<path class="lrz-curve-cumfro" d="M 0,${cy} L 100,${cy}"></path>`;
      } else {
        const cumCoords = cumFro.map((c, i) => {
          const cx = ((i + 0.5) * slotW).toFixed(2);
          const cy = (100 - clamp(c, 0, 1) * 100).toFixed(2);
          return `${cx},${cy}`;
        });
        cumLineHtml = `<path class="lrz-curve-cumfro" d="M ${cumCoords.join(' L ')}"></path>`;
      }
    }

    const cutoffPctNum = clamp((newRank / n) * 100, 0, 100);
    const cutoffPct = cutoffPctNum.toFixed(2);
    const flipCutoff = cutoffPctNum > 72;

    const yFrac = [1, 0.75, 0.5, 0.25, 0];
    const leftLabels = logScale
      ? ['10⁰', '10⁻¹', '10⁻²', '10⁻³', '10⁻⁴']
      : ['100%', '75%', '50%', '25%', '0%'];
    const rightLabels = ['100%', '75%', '50%', '25%', '0%'];

    const gridH = yFrac.map(frac => {
      const y = ((1 - frac) * 100).toFixed(1);
      return `<line x1="0" y1="${y}" x2="100" y2="${y}" class="lr-grid-h" />`;
    }).join('');
    const leftTicksHtml = yFrac.map((frac, idx) =>
      `<span class="lr-ytick-label" style="bottom:${(frac * 100).toFixed(1)}%">${esc(leftLabels[idx])}</span>`
    ).join('');
    const rightTicksHtml = yFrac.map((frac, idx) =>
      `<span class="lr-ytick-label lrz-ytick-right" style="bottom:${(frac * 100).toFixed(1)}%">${esc(rightLabels[idx])}</span>`
    ).join('');

    const midIdx = Math.max(1, Math.round(n / 2));
    const cutIdx = clamp(newRank - 1, 0, n - 1);
    const defSpec = [
      `#${cutIdx + 1} / ${n}`,
      formatSvNumber(spec.S[cutIdx]),
      formatFro(cumFro[cutIdx], 2),
      t('loraResize.cutoff'),
    ];

    const axisLabels = n === 1
      ? '<span>#1</span>'
      : `<span>#1</span><span>#${midIdx}</span><span>#${n}</span>`;

    return `
      <div class="lrz-inspect-bar">
        <div class="lrz-inspect-grid" data-chart-readout>
          <span><small>${esc(t('loraResize.svIndex'))}</small><b data-chart-value data-default-value="${esc(defSpec[0])}">${esc(defSpec[0])}</b></span>
          <span><small>${esc(t('loraResize.svValue'))}</small><b data-chart-value data-default-value="${esc(defSpec[1])}">${esc(defSpec[1])}</b></span>
          <span><small>${esc(t('loraResize.cumFro'))}</small><b data-chart-value data-default-value="${esc(defSpec[2])}">${esc(defSpec[2])}</b></span>
          <span><small>${esc(t('loraResize.svStatus'))}</small><b data-chart-value data-default-value="${esc(defSpec[3])}">${esc(defSpec[3])}</b></span>
        </div>
      </div>
      <div class="lrz-chart-box lrz-dual-axis">
        <div class="lr-chart-yaxis lrz-yaxis-left" title="${esc(t('loraResize.svAxisTitle'))}"><div class="lr-yaxis-ticks">${leftTicksHtml}</div></div>
        <div class="lrz-plot lrz-spectrum-plot" data-chart-plot role="img" aria-label="${esc(t('loraResize.spectrumTitle'))}">
          <svg class="lr-grid-svg" viewBox="0 0 100 100" preserveAspectRatio="none">${gridH}</svg>
          <div class="lrz-retained-shade" style="width:${cutoffPct}%"></div>
          <svg class="lrz-dist-svg" viewBox="0 0 100 100" preserveAspectRatio="none">
            ${bars}
            ${cumLineHtml}
          </svg>
          <div class="lrz-marker-line${flipCutoff ? ' is-flipped' : ''}" style="left:${cutoffPct}%">
            <span class="lrz-marker-tag">r${newRank}</span>
          </div>
          <div class="lr-hover-indicator" data-chart-indicator style="display:none"></div>
        </div>
        <div class="lr-chart-yaxis lrz-yaxis-right" title="${esc(t('loraResize.cumFro'))}"><div class="lr-yaxis-ticks">${rightTicksHtml}</div></div>
      </div>
      <div class="lrz-axis-row lrz-axis-dual">${axisLabels}</div>
      <div class="lrz-legend lrz-legend-flush">
        <span><i class="lrz-swatch-accent"></i><span>${esc(t('loraResize.retained'))}</span></span>
        <span><i class="lrz-swatch-old"></i><span>${esc(t('loraResize.discarded'))}</span></span>
        <span><i class="lrz-swatch-ok"></i><span>${esc(t('loraResize.cumFro'))}</span></span>
        <span><i class="lrz-swatch-marker"></i><span>${esc(t('loraResize.cutoff'))}</span></span>
      </div>`;
  }

  function sampleSpectrum(spec, progress, t) {
    if (!spec || !spec.n) return null;
    const idx = clamp(Math.floor(progress * spec.n), 0, spec.n - 1);
    const sv = spec.S[idx];
    const status = idx < spec.newRank ? t('loraResize.retained') : t('loraResize.discarded');
    return [
      `#${idx + 1} / ${spec.n}`,
      formatSvNumber(sv),
      formatFro(spec.cumFro[idx], 2),
      status,
    ];
  }

  window.loraResizeCharts = {
    xToProgress,
    progressToX,
    sampleSweepAtProgress,
    getTradeoffMarker,
    renderTradeoffChart,
    sampleTradeoff,
    renderDistributionChart,
    buildSpectrumData,
    renderSpectrumChart,
    sampleSpectrum,
  };
})();
