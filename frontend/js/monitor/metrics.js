/* 实时曲线合并、性能采样及单调计时；由 monitor-core.js 装配，沿用同一份监控状态。 */
window.selectMonitorLearningRateSeries = function(series) {
  for (const prefix of ['lr/d*eff_lr/', 'lr/d*lr/', 'lr/']) {
    const matches = series.filter(item => item.tag.startsWith(prefix)
      && /^(?:unet(?:$|[ _])|group\d+(?:$|[ _]))/.test(item.tag.slice(prefix.length)));
    if (matches.length) return matches.find(item => item.tag === prefix + 'unet') || matches[0];
  }
  return null;
};

window.cleanMonitorLossPoints = function(rawPoints) {
  const byStep = new Map();
  for (const point of rawPoints || []) {
    if (point?.step == null || point.step === '' || point.value == null || point.value === '') continue;
    const step = Number(point.step), value = Number(point.value);
    if (Number.isFinite(step) && Number.isFinite(value)) {
      const sample = {step, value};
      if (Number.isFinite(point.wall_time)) sample.wall_time = point.wall_time;
      byStep.set(step, sample);
    }
  }
  return Array.from(byStep.values()).sort((left, right) => left.step - right.step);
};

window.monitorMetricsMixin = {
  _downsampleMonitorPoints(points, maxPoints) {
    if (points.length <= maxPoints) return points;
    const first = points[0], last = points.at(-1);
    const buckets = Math.floor((maxPoints - 2) / 2);
    const span = Math.max(1, last.step - first.step);
    const result = [first];
    // Bucket by training step so repeated compaction still represents early epochs.
    let i = 1;
    while (i < points.length - 1) {
      const bucket = Math.floor((points[i].step - first.step) * buckets / span);
      let min = points[i], max = points[i];
      do {
        const point = points[i++];
        if (point.value < min.value) min = point;
        if (point.value > max.value) max = point;
      } while (i < points.length - 1 && Math.floor((points[i].step - first.step) * buckets / span) === bucket);
      if (min === max) result.push(min);
      else if (min.step < max.step) result.push(min, max);
      else result.push(max, min);
    }
    result.push(last);
    return result;
  },

  _mergeMonitorMetricSnapshot(incoming, pendingLoss) {
    // HTTP 提供完整历史，WS 提供更晚的尾部；合并后曲线不会倒退，也不会丢掉回填数据。
    const merged = new Map(incoming.map(series => [series.tag, series]));
    for (const live of this.lossSeries || []) {
      const snapshot = merged.get(live.tag);
      if (!snapshot) { merged.set(live.tag, live); continue; }
      const end = Number(snapshot.points.at(-1)?.step ?? -Infinity);
      const newer = points => points.filter(point => Number(point.step) > end);
      this._appendMonitorMetricPoints(snapshot, newer(live.points), newer(live.diagnostic_points || live.points));
      if (live.tag === 'loss/current' && live.points.at(-1)?.step > end) snapshot.latest_wall_time = live.latest_wall_time;
      const updates = pendingLoss?.get(live.tag);
      if (updates) this._appendMonitorMetricPoints(snapshot, Array.from(updates.values()));
    }
    return [...merged.values()];
  },

  _appendMonitorMetricPoints(series, points, rawPoints = points) {
    const lastStep = Number(series.points.at(-1)?.step ?? -Infinity);
    const stepLoss = series.tag === 'loss/average' || series.tag === 'loss/current';
    const fresh = stepLoss ? window.cleanMonitorLossPoints(points) : points.filter(point => Number(point.step) > lastStep);
    if (!fresh.length) return false;
    const limit = series.tag.startsWith('loss/') ? 160 : 40;
    const tail = series.diagnostic_points || series.points;
    series.diagnostic_points = stepLoss
      ? window.cleanMonitorLossPoints(tail.concat(rawPoints)).slice(-limit)
      : tail.concat(rawPoints.filter(point => Number(point.step) > lastStep)).slice(-limit);
    for (const point of fresh) {
      if (point.value < (series.min ?? Infinity)) { series.min = point.value; series.min_step = point.step; }
      series.max = Math.max(series.max ?? -Infinity, point.value);
    }
    let combined = series.points.concat(fresh);
    if (stepLoss && fresh[0].step <= lastStep) combined = window.cleanMonitorLossPoints(combined);
    // Epoch values are also looked up by historical sample captions, so retain
    // them just as the full TensorBoard snapshot does.
    const epochLoss = series.tag === 'loss/epoch' || series.tag === 'loss/epoch_average'
      || series.tag.startsWith('loss/timestep/epoch/');
    series.points = !epochLoss && combined.length > 5000
      ? this._downsampleMonitorPoints(combined, 2500) : combined;
    series.latest = combined.at(-1).value;
    if (series.tag === 'loss/current' && fresh.at(-1).step >= lastStep) series.latest_wall_time = fresh.at(-1).wall_time;
    return true;
  },

  _recordMonitorPerfSample(progress) {
    const step = Number(progress && progress.step);
    if (!Number.isFinite(step) || step <= 0) return;
    const sample = { step, speedSec: this._monitorSpeedSeconds(progress.speed),
      elapsedSec: this._monitorDurationSeconds(progress.elapsed), remainingSec: this._monitorDurationSeconds(progress.eta) };
    if (sample.speedSec === null && sample.elapsedSec === null) return;
    this._ingestMonitorPerfSamples([sample]);
  },

  _ingestMonitorPerfSamples(incoming) {
    const previous = this.monitorPerfSamples || [];
    const merged = this._mergeMonitorPerfSamples(previous, incoming);
    if (merged === previous) return;
    this.monitorPerfSamples = merged;
    this._monitorPerfVersion++;
  },

  _mergeMonitorPerfSamples(previous, incoming) {
    if (!incoming.length) return previous;
    const sigOf = sample => JSON.stringify([sample.step, sample.elapsedSec, sample.speedSec, sample.remainingSec]);
    const byStep = new Map(previous.map(sample => [sample.step, sample]));
    const previousSigs = new Map(previous.map(sample => [sample.step, sigOf(sample)]));
    for (const sample of incoming) {
      const existing = byStep.get(sample.step);
      byStep.set(sample.step, existing ? {
        step: sample.step,
        speedSec: sample.speedSec ?? existing.speedSec,
        elapsedSec: sample.elapsedSec ?? existing.elapsedSec,
        remainingSec: sample.remainingSec ?? existing.remainingSec,
      } : sample);
    }
    const samples = [...byStep.values()].sort((a, b) => a.step - b.step);
    const visible = samples.slice(-80);
    return visible.length !== previous.length || visible.some(sample => previousSigs.get(sample.step) !== sigOf(sample))
      ? visible : previous;
  },

  _parseMonitorPerfLogs(lines = [], totalSteps = 0) {
    const samples = [];
    const expectedTotal = Number(totalSteps) || 0;
    for (const line of lines || []) {
      const match = /steps:\s*\d{1,3}%\|[^\n]*?\|\s*(\d+)\s*\/\s*(\d+)\s*\[([^<,\]]+)(?:<([^,\]]+))?/i.exec(line);
      if (!match || Number(match[1]) <= 0) continue;
      const logTotal = Number(match[2]) || 0;
      const stepOffset = expectedTotal > logTotal && logTotal > 0 ? expectedTotal - logTotal : 0;
      const speed = /(\d+(?:\.\d+)?)\s*(s\/it|it\/s)(?!\w)/i.exec(line.slice(match.index));
      const sample = { step: Number(match[1]) + stepOffset, elapsedSec: this._monitorDurationSeconds(match[3]),
        remainingSec: this._monitorDurationSeconds(match[4]), speedSec: this._monitorSpeedSeconds(speed?.[0]) };
      if (sample.elapsedSec !== null || sample.speedSec !== null) samples.push(sample);
    }
    return samples;
  },

  handleRealtimeTaskMetrics(data) {
    if (!data || !data.points) return;

    if (data.truncated) {
      // Rebuild the curve from the HTTP snapshot when a TensorBoard
      // catch-up exceeds the incremental update limit.
      if (!this.selectedRunDir && this.currentRoute === 'monitor-dashboard') void this.refreshMonitorRealtimeDetail(true);
    }

    const points = data.points;
    let changed = false;

    for (const [tag, newPoints] of Object.entries(points)) {
      if (!newPoints || !newPoints.length) continue;

      let series = this.lossSeries.find(s => s.tag === tag);
      if (!series) {
        series = {
          tag: tag,
          name: tag.replace(/\//g, ' ').replace(/_/g, ' '),
          points: [],
          latest: null,
          min: Infinity,
          max: -Infinity,
        };
        this.lossSeries.push(series);
      }

      // HTTP 合并与 WS 增量共用去重和降采样规则。
      if (!this._appendMonitorMetricPoints(series, newPoints)) continue;
      const pending = this._monitorRealtimeDetailRequest?.pendingLoss;
      if (pending && (tag === 'loss/average' || tag === 'loss/current')) {
        // HTTP 读取期间收到的同 Step 修正，要在快照之后重放。
        if (!pending.has(tag)) pending.set(tag, new Map());
        for (const point of window.cleanMonitorLossPoints(newPoints)) pending.get(tag).set(point.step, point);
      }
      changed = true;
    }

    if (this.monitorData) {
      const lr = window.selectMonitorLearningRateSeries(this.lossSeries);
      if (lr && Number.isFinite(lr.latest)) this.monitorData.lr = lr.latest.toExponential(4);
      const loss = this.lossSeries.find(s => s.tag === 'loss/average') || this.lossSeries.find(s => s.tag === 'loss/current');
      if (loss && Number.isFinite(loss.latest)) this.monitorData.loss = loss.latest.toFixed(6);
    }

    if (changed) this.lossDataVersion++;
    if (!this.selectedRunDir && this.currentRoute === 'monitor-dashboard') this.scheduleRender();
  },

  // ── Dashboard bootstrap + realtime subscriptions ───────
  _monitorSpeedSeconds(value) {
    const match = /^\s*(\d+(?:\.\d+)?)\s*(s\/it|it\/s)\s*$/i.exec(String(value || ''));
    if (!match) return null;
    const amount = Number(match[1]);
    return amount > 0 ? (match[2].toLowerCase() === 'it/s' ? 1 / amount : amount) : null;
  },

  _monitorDurationSeconds(value) {
    const raw = String(value == null ? '' : value).trim();
    let seconds = null;
    if (/^\d+(?::\d+){1,2}$/.test(raw)) {
      const parts = raw.split(':').map(Number);
      seconds = parts.length === 3 ? parts[0] * 3600 + parts[1] * 60 + parts[2] : parts[0] * 60 + parts[1];
    }
    if (seconds === null) {
      const compact = raw.toLowerCase().replace(/\s+/g, '');
      const units = [...compact.matchAll(/(\d+)([hms])/g)];
      if (units.length && units.map(match => match[0]).join('') === compact) {
        seconds = units.reduce((total, match) => total + Number(match[1]) * ({ h: 3600, m: 60, s: 1 })[match[2]], 0);
      }
    }
    return seconds;
  },

  _observeMonitorClock(progress) {
    if (progress.state !== 'RUNNING') return null;
    const elapsed = this._monitorDurationSeconds(progress.elapsed);
    if (elapsed === null) return null;
    const now = performance.now();
    const sample = this._monitorClockSample;
    const projected = sample && sample.taskId === this.liveTaskId
      ? sample.elapsedSeconds + (now - sample.observedAt) / 1000 : null;
    // 日志时间只有整秒且可能延迟到达；不要重置小数秒或让本地时钟倒退。
    // 单调时钟避免系统时间校准影响计时，仅在日志确实领先时向前校准。
    if (projected === null || elapsed > projected) {
      this._monitorClockSample = { taskId: this.liveTaskId, elapsedSeconds: elapsed, observedAt: now };
      return elapsed;
    }
    return projected;
  },

  _startMonitorClock() {
    if (this._monitorClockTimer) clearInterval(this._monitorClockTimer);
    // 已运行时间独立以 1 Hz 前进；预计剩余只跟随日志，不做本地倒计时。
    this._monitorClockTimer = setInterval(() => {
      if (document.hidden || this.selectedRunDir || this.currentRoute !== 'monitor-dashboard' || this.monitorTab !== 'overview') return;
      const root = document.querySelector('#monitorTabContent .m-tab-panel[data-tab="overview"]');
      if (root && this.monitorData?.state === 'RUNNING') {
        this._patchSummaryTime(root, this.monitorData, (key, fallback) => this.tMonitor(key, fallback), false, true);
      }
    }, 1000);
  },
};
