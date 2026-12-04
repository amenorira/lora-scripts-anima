/* Pure client-side LoRA SVD rank simulation matching backend/lora_resize/svd.py. */
(function () {
  const MIN_SV = 1e-6;
  const SUPPORTED_EXTS = new Set(['.safetensors', '.pt', '.pth', '.ckpt']);
  const DTYPE_BYTES = { fp8: 1, fp8_e4m3: 1, fp8_e5m2: 1, fp16: 2, bf16: 2, float: 4, fp32: 4, fp64: 8 };
  const MODULE_GROUP_ORDER = ['self_attn', 'cross_attn', 'mlp', 'conv', 'te', 'other'];
  const _preparedCache = new WeakMap();

  function searchSortedLeft(arr, target) {
    let lo = 0;
    let hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (arr[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  function prepareLayer(layer, index) {
    const S = Array.isArray(layer.singular_values) ? layer.singular_values : [];
    const n = S.length;
    let maxSv = 0;
    for (let i = 0; i < n; i++) {
      const v = Math.abs(Number(S[i]) || 0);
      if (v > maxSv) maxSv = v;
    }

    const normCumSum = new Float64Array(n);
    const normCumSq = new Float64Array(n);
    let totalScaledSum = 0;
    let totalScaledSq = 0;
    if (maxSv > 0) {
      for (let i = 0; i < n; i++) {
        const scaled = Math.abs(Number(S[i]) || 0) / maxSv;
        totalScaledSum += scaled;
        totalScaledSq += scaled * scaled;
        normCumSum[i] = totalScaledSum;
        normCumSq[i] = totalScaledSq;
      }
      if (totalScaledSum > 0) {
        for (let i = 0; i < n; i++) normCumSum[i] /= totalScaledSum;
      }
      if (totalScaledSq > 0) {
        for (let i = 0; i < n; i++) normCumSq[i] /= totalScaledSq;
      }
    }

    const oldRank = Number(layer.old_rank) || n || 1;
    const isConv = layer.kind === 'conv2d';
    const inDim = Number(layer.in_dim) || 0;
    const outDim = Number(layer.out_dim) || 0;
    const kSize = isConv && Number(layer.kernel_size) > 0 ? Number(layer.kernel_size) : 1;
    const effInDim = isConv ? inDim * kSize * kSize : inDim;
    const dimCap = effInDim > 0 && outDim > 0 ? Math.min(effInDim, outDim) : 0;
    const scale = Number.isFinite(Number(layer.scale)) ? Number(layer.scale) : 1;

    return {
      index,
      layer,
      S,
      n,
      maxSv,
      hasSignal: maxSv > 0 && totalScaledSq > 0,
      normCumSum,
      normCumSq,
      oldRank,
      isConv,
      inDim,
      outDim,
      dimCap,
      scale,
      oldAlpha: layer.alpha != null && Number.isFinite(Number(layer.alpha))
        ? Number(layer.alpha)
        : scale * oldRank,
      paramsPerRank: Number(layer.param_count_per_rank) || 0,
      shortName: shortLayerName(layer.name),
      kind: layer.kind || 'linear',
      moduleGroup: layer.module_group || 'other',
    };
  }

  function prepareAnalysis(analysis) {
    if (!analysis || !Array.isArray(analysis.layers)) return null;
    if (_preparedCache.has(analysis)) return _preparedCache.get(analysis);
    const prepared = analysis.layers.map((layer, idx) => prepareLayer(layer, idx));
    _preparedCache.set(analysis, prepared);
    return prepared;
  }

  function fastIndexSvRatio(S, maxSv, target) {
    const n = S.length;
    if (!n) return 0;
    const safeTarget = Number.isFinite(target) && target > 0 ? target : 1;
    const minSv = maxSv / safeTarget;
    let lo = 0;
    let hi = n;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (S[mid] > minSv) lo = mid + 1;
      else hi = mid;
    }
    return Math.max(0, Math.min(lo - 1, n - 1));
  }

  function shortLayerName(name) {
    return String(name || '')
      .replace(/^lora_(?:unet|te\d*|transformer)_/, '')
      .replace(/^transformer_/, '')
      .replace(/^diffusion_model_/, '');
  }

  function estimateNonLoraBytes(analysis) {
    if (analysis && Number.isFinite(Number(analysis.other_fixed_bytes))) {
      return Number(analysis.other_fixed_bytes);
    }
    return Number(analysis?.base_overhead_bytes) || 0;
  }

  function simulatePreparedLayer(prep, settings, dtypeBytes, sourceDtypeBytes) {
    const rawTargetRank = prep.isConv && Number(settings.new_conv_rank) > 0
      ? Math.round(Number(settings.new_conv_rank))
      : Math.max(1, Math.round(Number(settings.new_rank) || 1));
    const method = settings.dynamic_method || 'fixed';
    const param = Number(settings.dynamic_param);
    const dimCap = prep.dimCap > 0 ? prep.dimCap : rawTargetRank;
    const maxRank = method === 'fixed'
      ? Math.min(rawTargetRank, dimCap)
      : Math.min(rawTargetRank, prep.n || rawTargetRank);

    let newRank = rawTargetRank;
    if (prep.n > 0) {
      if (method === 'sv_ratio') {
        newRank = fastIndexSvRatio(prep.S, prep.maxSv, param) + 1;
      } else if (method === 'sv_cumulative') {
        const idx = prep.hasSignal ? Math.min(searchSortedLeft(prep.normCumSum, param), prep.n - 1) : 0;
        newRank = Math.max(0, idx) + 1;
      } else if (method === 'sv_fro') {
        const idx = prep.hasSignal ? Math.min(searchSortedLeft(prep.normCumSq, param * param), prep.n - 1) : 0;
        newRank = Math.max(0, idx) + 1;
      }
    }

    let zeroFallback = false;
    let capped = false;
    if (!prep.n || prep.maxSv <= MIN_SV) {
      newRank = 1;
      zeroFallback = true;
    } else if (newRank > maxRank) {
      newRank = maxRank;
      capped = method !== 'fixed';
    }
    newRank = Math.max(1, newRank);

    // Match svd.py: only all-zero layers (no positive singular value) yield null.
    const effKeep = Math.min(newRank, prep.n);
    const sumRetained = !prep.hasSignal
      ? null
      : (effKeep > 0 ? Math.min(1, prep.normCumSum[effKeep - 1]) : 0);
    const froRetained = !prep.hasSignal
      ? null
      : (effKeep > 0 ? Math.min(1, Math.sqrt(prep.normCumSq[effKeep - 1])) : 0);

    const newBytes = prep.paramsPerRank * newRank * dtypeBytes;
    const oldBytes = prep.paramsPerRank * prep.oldRank * sourceDtypeBytes;
    const oldAtTargetBytes = prep.paramsPerRank * prep.oldRank * dtypeBytes;

    return {
      index: prep.index,
      name: prep.layer.name,
      shortName: prep.shortName,
      kind: prep.kind,
      moduleGroup: prep.moduleGroup,
      oldRank: prep.oldRank,
      newRank,
      oldAlpha: prep.oldAlpha,
      newAlpha: prep.scale * newRank,
      inDim: prep.inDim,
      outDim: prep.outDim,
      kernelSize: prep.layer.kernel_size || null,
      froRetained,
      sumRetained,
      capped,
      zeroFallback,
      oldBytes,
      oldAtTargetBytes,
      newBytes,
      singularValues: prep.S,
      normCumSq: prep.normCumSq,
      hasSignal: prep.hasSignal,
    };
  }

  function simulateModel(analysis, settings, options = {}) {
    const prepared = prepareAnalysis(analysis);
    if (!prepared || !prepared.length) return null;

    const sourcePrecision = analysis.source_dtype || analysis.primary_dtype || 'float';
    const sourceDtypeBytes = Number(analysis.source_dtype_bytes) || DTYPE_BYTES[sourcePrecision] || 4;
    const preservePrecision = analysis.resolved_preserve_precision || analysis.primary_dtype || 'float';
    const precision = settings.save_precision || preservePrecision;
    const dtypeBytes = DTYPE_BYTES[precision] || 4;
    const light = !!options.light;

    const perLayer = light ? null : new Array(prepared.length);
    const layerByName = light ? null : new Map();
    const groupAcc = light ? null : Object.create(null);

    let newMinRank = Infinity;
    let newMaxRank = 0;
    let newRankSum = 0;
    let froSum = 0;
    let froCount = 0;
    let minFroRetained = Infinity;
    let cappedCount = 0;
    let zeroFallbackCount = 0;
    let totalNewTensorBytes = 0;
    let totalOldTensorBytes = 0;
    let totalOldAtTargetBytes = 0;

    for (let i = 0; i < prepared.length; i++) {
      const sim = simulatePreparedLayer(prepared[i], settings, dtypeBytes, sourceDtypeBytes);
      if (!light) {
        perLayer[i] = sim;
        layerByName.set(sim.name, sim);
        let g = groupAcc[sim.moduleGroup];
        if (!g) {
          g = {
            group: sim.moduleGroup,
            count: 0,
            oldRankSum: 0,
            newRankSum: 0,
            froSum: 0,
            froCount: 0,
            minFro: Infinity,
            oldBytes: 0,
            newBytes: 0,
          };
          groupAcc[sim.moduleGroup] = g;
        }
        g.count++;
        g.oldRankSum += sim.oldRank;
        g.newRankSum += sim.newRank;
        g.oldBytes += sim.oldBytes;
        g.newBytes += sim.newBytes;
        if (sim.froRetained !== null && Number.isFinite(sim.froRetained)) {
          g.froSum += sim.froRetained;
          g.froCount++;
          if (sim.froRetained < g.minFro) g.minFro = sim.froRetained;
        }
      }

      if (sim.newRank < newMinRank) newMinRank = sim.newRank;
      if (sim.newRank > newMaxRank) newMaxRank = sim.newRank;
      newRankSum += sim.newRank;

      if (sim.froRetained !== null && Number.isFinite(sim.froRetained)) {
        froSum += sim.froRetained;
        froCount++;
        if (sim.froRetained < minFroRetained) minFroRetained = sim.froRetained;
      }
      if (sim.capped) cappedCount++;
      if (sim.zeroFallback) zeroFallbackCount++;
      totalNewTensorBytes += sim.newBytes;
      totalOldTensorBytes += sim.oldBytes;
      totalOldAtTargetBytes += sim.oldAtTargetBytes;
    }

    const totalLayers = prepared.length;
    const sourceSizeBytes = Number(analysis.file_size_bytes) || 0;
    const nonLoraBytes = estimateNonLoraBytes(analysis);
    const estimatedSizeBytes = nonLoraBytes + totalNewTensorBytes;
    const sizeRatio = sourceSizeBytes > 0 ? estimatedSizeBytes / sourceSizeBytes : 1;
    const sizeReductionPercent = sourceSizeBytes > 0 ? (1 - sizeRatio) * 100 : 0;

    // Net savings breakdown: never claim savings when file size does not shrink.
    const netSavedBytes = Math.max(0, sourceSizeBytes > 0 ? (sourceSizeBytes - estimatedSizeBytes) : (totalOldTensorBytes - totalNewTensorBytes));
    const rawPrecisionDelta = totalOldTensorBytes - totalOldAtTargetBytes;
    const rawRankDelta = totalOldAtTargetBytes - totalNewTensorBytes;
    let precisionSavedBytes = 0;
    let rankSavedBytes = 0;
    if (netSavedBytes > 0) {
      if (rawPrecisionDelta > 0 && rawRankDelta > 0) {
        const sumPos = rawPrecisionDelta + rawRankDelta;
        const scaleDown = sumPos > netSavedBytes ? netSavedBytes / sumPos : 1;
        precisionSavedBytes = rawPrecisionDelta * scaleDown;
        rankSavedBytes = rawRankDelta * scaleDown;
      } else if (rawPrecisionDelta > 0) {
        precisionSavedBytes = Math.min(rawPrecisionDelta, netSavedBytes);
      } else if (rawRankDelta > 0) {
        rankSavedBytes = Math.min(rawRankDelta, netSavedBytes);
      }
    }

    let moduleGroups = null;
    if (!light) {
      moduleGroups = MODULE_GROUP_ORDER
        .filter(key => groupAcc[key])
        .map(key => {
          const g = groupAcc[key];
          return {
            group: g.group,
            count: g.count,
            avgOldRank: g.oldRankSum / g.count,
            avgNewRank: g.newRankSum / g.count,
            avgFro: g.froCount > 0 ? g.froSum / g.froCount : null,
            minFro: g.froCount > 0 ? g.minFro : null,
            oldBytes: g.oldBytes,
            newBytes: g.newBytes,
          };
        });
    }

    return {
      totalLayers,
      newMinRank,
      newMaxRank,
      newAvgRank: newRankSum / totalLayers,
      avgFroRetained: froCount > 0 ? froSum / froCount : null,
      minFroRetained: froCount > 0 ? minFroRetained : null,
      cappedCount,
      zeroFallbackCount,
      sourceSizeBytes,
      estimatedSizeBytes,
      sizeRatio,
      sizeReductionPercent,
      precisionSavedBytes,
      rankSavedBytes,
      sourcePrecision,
      precision,
      perLayer,
      layerByName,
      moduleGroups,
    };
  }

  function findRecommendedPoint(points, method) {
    if (!Array.isArray(points) || points.length < 3) return null;
    let candidates = points.filter(p => p.avgFro !== null && p.avgFro >= 0.94 && (p.minFro === null || p.minFro >= 0.85));
    if (!candidates.length) candidates = points.filter(p => p.avgFro !== null && p.avgFro >= 0.90);
    if (!candidates.length) candidates = points.filter(p => p.avgFro !== null);
    if (!candidates.length) return null;

    let minSize = Infinity;
    let maxSize = -Infinity;
    let minFro = Infinity;
    let maxFro = -Infinity;
    for (const p of candidates) {
      if (p.sizePercent < minSize) minSize = p.sizePercent;
      if (p.sizePercent > maxSize) maxSize = p.sizePercent;
      if (p.avgFro < minFro) minFro = p.avgFro;
      if (p.avgFro > maxFro) maxFro = p.avgFro;
    }
    const sizeSpan = Math.max(1e-6, maxSize - minSize);
    const froSpan = Math.max(1e-6, maxFro - minFro);

    let best = candidates[0];
    let bestScore = Infinity;
    for (const p of candidates) {
      const normSize = (p.sizePercent - minSize) / sizeSpan;
      const normLoss = (maxFro - p.avgFro) / froSpan;
      const capPenalty = method !== 'fixed' && p.cappedRatio > 0.35 ? 0.15 * p.cappedRatio : 0;
      const score = Math.hypot(normSize, normLoss * 1.4) + capPenalty;
      if (score < bestScore) {
        bestScore = score;
        best = p;
      }
    }
    return best;
  }

  function computeTradeoffSweep(analysis, settings) {
    const prepared = prepareAnalysis(analysis);
    if (!prepared || !prepared.length) return null;
    const method = settings.dynamic_method || 'fixed';
    const maxOldRank = Math.max(1, Number(analysis.max_old_rank) || 1);
    const curParam = Number(settings.dynamic_param);
    const xs = [];

    if (method === 'fixed') {
      const cap = Math.min(Math.max(maxOldRank, Number(settings.new_rank) || 1), 256);
      const step = cap > 96 ? Math.ceil(cap / 96) : 1;
      for (let r = 1; r <= cap; r += step) xs.push(r);
      if (xs[xs.length - 1] !== cap) xs.push(cap);
    } else if (method === 'sv_ratio') {
      // Fixed lower bound 1.1 matches param constraints so sweep domain never drifts on [1.1, 1.2).
      const minX = 1.1;
      const maxX = Number.isFinite(curParam) && curParam > 30 ? Math.min(50, Math.ceil(curParam / 5) * 5) : 30;
      const steps = 48;
      for (let i = 0; i <= steps; i++) {
        const val = minX * Math.pow(maxX / minX, i / steps);
        xs.push(Number(val.toFixed(2)));
      }
    } else if (method === 'sv_fro') {
      const startX = Number.isFinite(curParam) && curParam >= 0.5 && curParam < 0.85
        ? Math.max(0.5, Math.floor(curParam * 20) / 20)
        : 0.85;
      for (let v = startX; v < 0.95 - 1e-6; v += 0.01) xs.push(Number(v.toFixed(4)));
      for (let v = 0.95; v < 0.99 - 1e-6; v += 0.0025) xs.push(Number(v.toFixed(4)));
      for (let v = 0.99; v <= 0.99901; v += 0.001) xs.push(Number(v.toFixed(4)));
      xs.push(0.9995, 0.9999);
    } else {
      const coarse = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.78, 0.80, 0.82, 0.84, 0.86, 0.88];
      for (const v of coarse) xs.push(v);
      for (let v = 0.89; v <= 0.9901; v += 0.005) xs.push(Number(v.toFixed(4)));
      xs.push(0.995, 0.999, 0.9999);
    }

    const totalLayers = prepared.length;
    const points = xs.map(x => {
      const simSettings = method === 'fixed'
        ? { ...settings, new_rank: x }
        : { ...settings, dynamic_param: x };
      const sim = simulateModel(analysis, simSettings, { light: true });
      return {
        x,
        avgFro: sim ? sim.avgFroRetained : null,
        minFro: sim ? sim.minFroRetained : null,
        sizePercent: sim ? sim.sizeRatio * 100 : 100,
        estimatedBytes: sim ? sim.estimatedSizeBytes : 0,
        avgRank: sim ? sim.newAvgRank : 1,
        cappedCount: sim ? sim.cappedCount : 0,
        cappedRatio: sim && totalLayers > 0 ? sim.cappedCount / totalLayers : 0,
      };
    });

    return {
      method,
      minX: xs[0],
      maxX: xs[xs.length - 1],
      points,
      recommended: findRecommendedPoint(points, method),
    };
  }

  function findParamForTargetSize(analysis, settings, targetBytes) {
    const prepared = prepareAnalysis(analysis);
    if (!prepared || !prepared.length || !(targetBytes > 0)) return null;
    const method = settings.dynamic_method || 'fixed';

    if (method === 'fixed') {
      const maxOldRank = Math.max(1, Number(analysis.max_old_rank) || 1);
      let lo = 1;
      let hi = Math.min(Math.max(maxOldRank, Number(settings.new_rank) || 1), 256);
      let best = 1;
      let bestSim = simulateModel(analysis, { ...settings, new_rank: 1 }, { light: true });
      while (lo <= hi) {
        const mid = (lo + hi) >>> 1;
        const sim = simulateModel(analysis, { ...settings, new_rank: mid }, { light: true });
        if (sim && sim.estimatedSizeBytes <= targetBytes) {
          best = mid;
          bestSim = sim;
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
      return {
        field: 'new_rank',
        value: best,
        estimatedBytes: bestSim?.estimatedSizeBytes ?? 0,
        avgFro: bestSim?.avgFroRetained ?? null,
        reached: bestSim ? bestSim.estimatedSizeBytes <= targetBytes : false,
      };
    }

    let lo = method === 'sv_ratio' ? 1.1 : 0.5;
    let hi = method === 'sv_ratio' ? 50 : 0.9999;
    let best = lo;
    let bestSim = simulateModel(analysis, { ...settings, dynamic_param: lo }, { light: true });
    for (let iter = 0; iter < 24; iter++) {
      const mid = (lo + hi) / 2;
      const sim = simulateModel(analysis, { ...settings, dynamic_param: mid }, { light: true });
      if (sim && sim.estimatedSizeBytes <= targetBytes) {
        best = mid;
        bestSim = sim;
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const rounded = method === 'sv_ratio'
      ? Math.max(1.1, Math.min(50, Math.floor(best * 100) / 100))
      : Math.max(0.5, Math.min(0.9999, Math.floor(best * 10000) / 10000));
    const finalSim = simulateModel(analysis, { ...settings, dynamic_param: rounded }, { light: true });
    return {
      field: 'dynamic_param',
      value: rounded,
      estimatedBytes: finalSim?.estimatedSizeBytes ?? bestSim?.estimatedSizeBytes ?? 0,
      avgFro: finalSim?.avgFroRetained ?? bestSim?.avgFroRetained ?? null,
      reached: finalSim ? finalSim.estimatedSizeBytes <= targetBytes : false,
    };
  }

  function formatPercent(ratio, digits = 1) {
    if (ratio === null || ratio === undefined) return '—';
    const n = Number(ratio);
    if (!Number.isFinite(n)) return '—';
    return (n * 100).toFixed(digits) + '%';
  }

  function buildSuggestedFilename(sourceFilename, settings) {
    const raw = String(sourceFilename || '').trim();
    if (!raw) return '';
    const dot = raw.lastIndexOf('.');
    const rawExt = dot > 0 ? raw.slice(dot).toLowerCase() : '';
    const hasSupportedExt = SUPPORTED_EXTS.has(rawExt);
    const stem = dot > 0 ? raw.slice(0, dot) : raw;
    const ext = hasSupportedExt ? rawExt : '.safetensors';
    const method = settings.dynamic_method || 'fixed';
    const rank = Math.max(1, Math.round(Number(settings.new_rank) || 16));
    let suffix = '';
    if (method === 'fixed') {
      suffix = `_r${rank}`;
    } else {
      const p = Number(settings.dynamic_param);
      const pStr = Number.isFinite(p)
        ? p.toFixed(6).replace(/0+$/, '').replace(/\.$/, '').replace('.', 'p')
        : '0p95';
      const shortMethod = method === 'sv_fro' ? 'fro' : method === 'sv_cumulative' ? 'cum' : 'ratio';
      suffix = `_${shortMethod}${pStr}_max${rank}`;
    }
    if (settings.save_precision) {
      suffix += `_${settings.save_precision}`;
    }
    return `${stem}${suffix}${ext}`;
  }

  window.loraResizeMath = {
    MIN_SV,
    DTYPE_BYTES,
    MODULE_GROUP_ORDER,
    shortLayerName,
    simulateModel,
    computeTradeoffSweep,
    findRecommendedPoint,
    findParamForTargetSize,
    formatPercent,
    buildSuggestedFilename,
  };
})();
