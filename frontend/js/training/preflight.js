/* Training step estimates, output path inspection and Krea model format checks.
 * Composed into trainingCoreMixin with property descriptors intact.
 */
(() => {
function trainingPreflightFields(form, keys) {
  const payload = {};
  for (const key of keys) {
    const value = form[key];
    if (value !== undefined && value !== null && value !== '') payload[key] = value;
  }
  return payload;
}

window.trainingPreflight = {
  stepEstimate: null,
  stepEstimateLoading: false,
  stepEstimateError: null,
  _stepEstimateTimer: null,
  _stepEstimateRequestSeq: 0,
  _stepEstimateSignature: '',

  outputPathInfo: null,
  outputPathInfoLoading: false,
  outputPathInfoError: '',
  _outputPathInfoTimer: null,
  _outputPathInfoRequestSeq: 0,
  _outputPathInfoSignature: '',
  _kreaDitFormatTimer: null,
  _kreaDitFormatRequestSeq: 0,
  _kreaDitFormatCheck: null,
  _kreaDitFormatWatcher: null,
  _cancelTrainingPreflight(preserveCompletedEstimate = false) {
    clearTimeout(this._stepEstimateTimer);
    this._stepEstimateTimer = null;
    this._stepEstimateRequestSeq += 1;
    if (!preserveCompletedEstimate || this.stepEstimateLoading || this.stepEstimateError || !this.stepEstimate) this._stepEstimateSignature = '';
    this.stepEstimateLoading = false;
    clearTimeout(this._outputPathInfoTimer);
    this._outputPathInfoTimer = null;
    this._outputPathInfoRequestSeq += 1;
    if (!preserveCompletedEstimate || this.outputPathInfoLoading || this.outputPathInfoError || !this.outputPathInfo) this._outputPathInfoSignature = '';
    this.outputPathInfoLoading = false;
  },

  _trainingDatasetPayload(form = this.form) {
    return trainingPreflightFields(form, [
      'model_train_type', 'train_data_dir', 'caption_extension', 'enable_reg_data', 'reg_data_dir', 'dataset_cache_dir', 'resolution', 'enable_bucket',
      'bucket_no_upscale', 'min_bucket_reso', 'max_bucket_reso', 'bucket_reso_steps',
      'krea_num_repeats',
    ]);
  },

  _stepEstimatePayload(form = this.form) {
    return {
      ...this._trainingDatasetPayload(form),
      ...trainingPreflightFields(form, [
        'train_batch_size', 'gradient_accumulation_steps', 'krea_training_duration_mode',
        'max_train_epochs', 'max_train_steps', 'gpu_ids',
      ]),
    };
  },

  scheduleStepEstimate() {
    if (this.trainingStarting || !this.currentRoute?.startsWith('train-')) return;
    this._prepareStepEstimate(this.form, 500);
  },

  async refreshStepEstimate(form = this.form, reconcile = true) {
    return this._prepareStepEstimate(form, 0, reconcile);
  },

  _prepareStepEstimate(form, delay, reconcile = true) {
    const payload = this._stepEstimatePayload(form);
    const signature = JSON.stringify(payload);
    if (delay && signature === this._stepEstimateSignature) return null;

    this._stepEstimateSignature = signature;
    clearTimeout(this._stepEstimateTimer);
    this._stepEstimateTimer = null;
    const requestSeq = ++this._stepEstimateRequestSeq;
    if (this._datasetRepeatMutationDir === String(payload.train_data_dir || '').trim()) {
      this.stepEstimateLoading = false;
      return null;
    }

    if (!String(payload.train_data_dir || '').trim()) {
      this.stepEstimate = null;
      this._stepEstimateTrainDataDir = '';
      this.stepEstimateLoading = false;
      this._setStepEstimateError('stepEstimate.selectDataset');
      if (this.lrPreviewOpen) this.refreshLrPreview();
      return null;
    }

    this.stepEstimateLoading = true;
    this.stepEstimateError = null;
    if (delay) {
      this._stepEstimateTimer = setTimeout(() => {
        this._stepEstimateTimer = null;
        this._requestStepEstimate(requestSeq, payload, reconcile);
      }, delay);
      return null;
    }
    return this._requestStepEstimate(requestSeq, payload, reconcile);
  },

  async _requestStepEstimate(requestSeq, payload, reconcile = true) {
    try {
      const response = await fetch(window.animaUrl('/api/training/estimate'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const result = await response.json();
      if (requestSeq !== this._stepEstimateRequestSeq) return null;
      if (!response.ok || result.status !== 'success' || !result.data) {
        this.stepEstimate = null;
        this._stepEstimateTrainDataDir = '';
        this._setStepEstimateErrorFromResult(result);
        return null;
      }
      this.stepEstimate = result.data;
      this._stepEstimateTrainDataDir = String(payload.train_data_dir || '').trim();
      this.stepEstimateError = null;
      if (reconcile) {
        this._reconcileSubsetTimestepOffsets();
        this._refreshSubsetTimestepEditor();
      }
      return result.data;
    } catch (error) {
      if (requestSeq !== this._stepEstimateRequestSeq) return null;
      this.stepEstimate = null;
      this._stepEstimateTrainDataDir = '';
      this._setStepEstimateError(
        'stepEstimate.errors.requestFailed',
        '',
        { message: error.message }
      );
      return null;
    } finally {
      if (requestSeq === this._stepEstimateRequestSeq) {
        this.stepEstimateLoading = false;
        if (this.lrPreviewOpen) this.refreshLrPreview();
      }
    }
  },

  _stepEstimateText(key, fallback, values) {
    void this.locale;
    let text = this.t(key, fallback);
    Object.entries(values || {}).forEach(([name, value]) => {
      text = text.replaceAll(`{${name}}`, () => String(value));
    });
    return text;
  },

  _setStepEstimateError(key, fallback, params, localizeLegacy) {
    this.stepEstimateError = {
      key: key || '',
      fallback: fallback || (key ? '' : this.t('stepEstimate.failed')),
      params: params && typeof params === 'object' ? params : {},
      localizeLegacy: !!localizeLegacy,
    };
  },

  _localizeLegacyStepEstimateMessage(message) {
    void this.locale;
    const text = String(message || '');
    const separator = ' / ';
    const separatorIndex = text.indexOf(separator);
    if (separatorIndex < 0) return text;
    return this.locale === 'zh-CN'
      ? text.slice(separatorIndex + separator.length)
      : text.slice(0, separatorIndex);
  },

  _setStepEstimateErrorFromResult(result) {
    const errorData = result && result.data && typeof result.data === 'object' ? result.data : {};
    const code = typeof errorData.errorCode === 'string' ? errorData.errorCode : '';
    const params = errorData.errorParams && typeof errorData.errorParams === 'object'
      ? { ...errorData.errorParams }
      : {};
    // Older Krea 2 servers sent a generic code without the detail parameter.
    if (code === 'krea2EstimateInvalid' && !params.detail) params.detail = result?.message || this.t('stepEstimate.failed');
    this._setStepEstimateError(
      code ? `stepEstimate.errors.${code}` : '',
      result && result.message
        ? result.message
        : this.t('stepEstimate.failed'),
      params,
      !code
    );
  },

  stepEstimateErrorText() {
    const error = this.stepEstimateError;
    if (!error) return '';
    if (typeof error === 'string') return error;
    if (!error.key) {
      const fallback = error.fallback || this.t('stepEstimate.failed');
      return error.localizeLegacy ? this._localizeLegacyStepEstimateMessage(fallback) : fallback;
    }
    return this._stepEstimateText(error.key, error.fallback, error.params);
  },

  _outputPathPayload(form = this.form) {
    return {
      path: String(form.output_dir || './output').trim() || './output',
    };
  },

  scheduleOutputPathInfo() {
    this._prepareOutputPathInfo(this.form, 350);
  },

  async refreshOutputPathInfo(form = this.form) {
    return this._prepareOutputPathInfo(form, 0);
  },

  _prepareOutputPathInfo(form, delay) {
    const payload = this._outputPathPayload(form);
    const signature = JSON.stringify(payload);
    if (delay && signature === this._outputPathInfoSignature) return null;
    this._outputPathInfoSignature = signature;
    clearTimeout(this._outputPathInfoTimer);
    this._outputPathInfoTimer = null;
    const requestSeq = ++this._outputPathInfoRequestSeq;
    this.outputPathInfoLoading = true;
    if (delay) {
      this._outputPathInfoTimer = setTimeout(() => {
        this._outputPathInfoTimer = null;
        this._requestOutputPathInfo(requestSeq, payload);
      }, delay);
      return null;
    }
    return this._requestOutputPathInfo(requestSeq, payload);
  },

  async _requestOutputPathInfo(requestSeq, payload) {
    const params = new URLSearchParams({
      path: payload.path,
    });
    try {
      const infoUrl = '/api/training/output-path-info?' + params.toString();
      const response = await fetch(window.animaUrl(infoUrl));
      const result = await response.json();
      if (requestSeq !== this._outputPathInfoRequestSeq) return null;
      if (!response.ok || result.status !== 'success' || !result.data) {
        this.outputPathInfo = null;
        this.outputPathInfoError = (result.data && result.data.errorCode) || 'invalidOutputPath';
        return null;
      }
      this.outputPathInfo = result.data;
      this.outputPathInfoError = '';
      return result.data;
    } catch (error) {
      if (requestSeq !== this._outputPathInfoRequestSeq) return null;
      this.outputPathInfo = null;
      this.outputPathInfoError = 'requestFailed';
      return null;
    } finally {
      if (requestSeq === this._outputPathInfoRequestSeq) this.outputPathInfoLoading = false;
    }
  },

  _formatDiskSpace(bytes) {
    const b = Number(bytes);
    if (!Number.isFinite(b) || b < 0) return '';
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let value = b, i = 0;
    while (value >= 1024 && i < units.length - 1) { value /= 1024; i++; }
    return (i === 0 ? Math.round(value) : value >= 100 ? value.toFixed(0) : value.toFixed(1)) + ' ' + units[i];
  },

  _outputPathHasFreeBytes(info = this.outputPathInfo) {
    return info != null && info.free_bytes != null && Number.isFinite(Number(info.free_bytes)) && Number(info.free_bytes) >= 0;
  },

  _outputPathIsLowSpace(info = this.outputPathInfo) {
    return this._outputPathHasFreeBytes(info) && Number(info.free_bytes) < 10 * 1024 * 1024 * 1024;
  },

  outputPathStatusClass() {
    const info = this.outputPathInfo;
    if (this.outputPathInfoError || (info && (!info.available || !info.writable || info.path_is_directory === false))) {
      return 'is-error';
    }
    if (this._outputPathIsLowSpace(info)) return 'is-low-space';
    if (info && !info.is_default) return 'is-custom';
    return 'is-ok';
  },

  outputPathHintVisible() {
    const info = this.outputPathInfo;
    if (this.outputPathInfoError) return true;
    if (!info) return true;
    if (!info.available || !info.writable || info.path_is_directory === false) return true;
    return !info.is_default || this._outputPathHasFreeBytes(info);
  },

  outputPathSummaryText() {
    const info = this.outputPathInfo;
    if (this.outputPathInfoError === 'invalidOutputPath') {
      return this.t('training.outputPathInvalid');
    }
    if (this.outputPathInfoError) {
      return this.t('training.outputPathCheckFailed');
    }
    if (!info) {
      return this.t('training.outputPathFreeSpace').replace('{free}', '--');
    }
    if (info.path_exists && info.path_is_directory === false) {
      return this.t('training.outputPathNotDirectory');
    }
    if (!info.available) {
      return this.t('training.outputPathUnavailable');
    }
    if (!info.writable) {
      return this.t('training.outputPathNotWritable');
    }
    const parts = [];
    if (!info.is_default) parts.push(this.t('training.outputPathCustomSummary'));
    if (this._outputPathHasFreeBytes(info)) {
      const freeText = this._formatDiskSpace(info.free_bytes);
      const key = this._outputPathIsLowSpace(info) ? 'training.outputPathFreeSpaceLow' : 'training.outputPathFreeSpace';
      parts.push(this.t(key).replace('{free}', freeText));
    }
    return parts.join(', ');
  },

  outputPathBlockingText() {
    const info = this.outputPathInfo;
    if (this.outputPathInfoError || (info && (!info.available || !info.writable || info.path_is_directory === false))) {
      return this.outputPathSummaryText() || this.t('training.outputPathCheckFailed');
    }
    return this.t('training.outputPathCheckFailed');
  },

  _formatStepEstimateNumber(value) {
    if (value === null || value === undefined || value === '') return '';
    const num = Number(value);
    if (!Number.isFinite(num)) return typeof value === 'number' ? '' : String(value);
    return num.toLocaleString('en-US');
  },

  stepEstimateHeadingLabel() {
    return this._stepEstimateText(this.stepEstimate ? 'stepEstimate.totalLabel' : 'stepEstimate.label');
  },

  stepEstimateTotalText() {
    if (!this.stepEstimate) return '';
    return this._stepEstimateText('stepEstimate.stepsValue', undefined, {
      steps: this._formatStepEstimateNumber(this.stepEstimate.total_steps),
    });
  },

  stepEstimateHasWarningError() {
    return !!(this.stepEstimateError && this.stepEstimateError.key !== 'stepEstimate.selectDataset');
  },

  stepEstimateHeaderVisible() {
    return !!(this.stepEstimate || this.stepEstimateLoading || this.stepEstimateHasWarningError());
  },

  stepEstimateHeaderStepsNum() {
    if (!this.stepEstimate) return '';
    return this._formatStepEstimateNumber(this.stepEstimate.total_steps);
  },

  stepEstimateHeaderEpochsNum() {
    if (!this.stepEstimate) return '';
    return this._formatStepEstimateNumber(this.stepEstimate.epochs);
  },

  stepEstimateHeaderStatusText() {
    if (this.stepEstimateLoading) return this._stepEstimateText('stepEstimate.headerCalculating');
    if (this.stepEstimateHasWarningError()) return this._stepEstimateText('stepEstimate.headerError');
    return '';
  },

  stepEstimateHeaderTooltip() {
    if (this.stepEstimate) {
      const summary = this._stepEstimateText(
        this.stepEstimate.duration_mode === 'steps'
          ? 'stepEstimate.headerTooltipStepsMode'
          : 'stepEstimate.headerTooltip',
        undefined,
        {
          totalSteps: this.stepEstimateTotalText(),
          stepsPerEpoch: this.stepEstimateStepsPerEpochText(),
          epochs: this.stepEstimateEpochsText(),
        }
      );
      return `${summary}\n${this._stepEstimateText('stepEstimate.headerJumpHint')}`;
    }
    if (this.stepEstimateLoading) {
      return `${this._stepEstimateText('stepEstimate.calculating')}\n${this._stepEstimateText('stepEstimate.headerJumpHint')}`;
    }
    if (this.stepEstimateHasWarningError()) {
      return `${this.stepEstimateErrorText()}\n${this._stepEstimateText('stepEstimate.headerJumpHint')}`;
    }
    return this._stepEstimateText('stepEstimate.headerJumpHint');
  },

  stepEstimateHeaderAriaLabel() {
    return this.stepEstimateHeaderTooltip().replace(/\n+/g, ' ');
  },

  stepEstimateStepsPerEpochText() {
    if (!this.stepEstimate) return '';
    return this._stepEstimateText('stepEstimate.stepsValue', undefined, {
      steps: this._formatStepEstimateNumber(this.stepEstimate.steps_per_epoch),
    });
  },

  stepEstimateEpochsLabel() {
    if (!this.stepEstimate) return '';
    return this._stepEstimateText(
      this.stepEstimate.duration_mode === 'steps' ? 'stepEstimate.metricApproxEpochs' : 'stepEstimate.metricEpochs'
    );
  },

  stepEstimateEpochsText() {
    if (!this.stepEstimate) return '';
    return this._stepEstimateText('stepEstimate.epochsValue', undefined, {
      epochs: this._formatStepEstimateNumber(this.stepEstimate.epochs),
    });
  },

  stepEstimateTotalBatchText() {
    const estimate = this.stepEstimate;
    if (!estimate) return '';
    const gpus = Number(estimate.gpu_processes) || 1;
    const totalBatch = Number(estimate.batch_size) * Number(estimate.gradient_accumulation_steps) * gpus;
    const formatted = this._formatStepEstimateNumber(totalBatch);
    if (gpus > 1) {
      return this._stepEstimateText('stepEstimate.totalBatchMultiGpu', undefined, {
        totalBatch: formatted,
        gpus: this._formatStepEstimateNumber(gpus),
      });
    }
    return formatted;
  },

  stepEstimateTotalBatchHint() {
    const estimate = this.stepEstimate;
    if (!estimate) return '';
    const gpus = Number(estimate.gpu_processes) || 1;
    const totalBatch = Number(estimate.batch_size) * Number(estimate.gradient_accumulation_steps) * gpus;
    return this._stepEstimateText(
      gpus > 1 ? 'stepEstimate.totalBatchHintMultiGpu' : 'stepEstimate.totalBatchHint',
      undefined,
      {
        batch: this._formatStepEstimateNumber(estimate.batch_size),
        accumulation: this._formatStepEstimateNumber(estimate.gradient_accumulation_steps),
        gpus: this._formatStepEstimateNumber(gpus),
        totalBatch: this._formatStepEstimateNumber(totalBatch),
      }
    );
  },

  _formatSubsetTerms(subset) {
    const dist = subset.repeat_dist && subset.repeat_dist.length ? subset.repeat_dist : [[subset.repeats, subset.image_count]];
    return dist.map(([repeats, count]) => this._stepEstimateText(
      'stepEstimate.imageTerm', undefined,
      {
        images: this._formatStepEstimateNumber(count),
        repeats: this._formatStepEstimateNumber(repeats),
      }
    )).join(' + ');
  },

  stepEstimateRows() {
    const estimate = this.stepEstimate;
    if (!estimate) return [];
    const fmt = value => this._formatStepEstimateNumber(value);
    const rows = [];

    const train = (estimate.subsets || []).filter(subset => !subset.is_reg);
    const trainImages = train.reduce((sum, subset) => sum + subset.image_count, 0);
    const trainSamples = train.reduce((sum, subset) => sum + subset.sample_count, 0);
    const singleUniform = train.length === 1 && (!train[0].repeat_dist || train[0].repeat_dist.length <= 1);
    const singleRepeats = singleUniform
      ? (train[0].repeat_dist && train[0].repeat_dist.length === 1 ? train[0].repeat_dist[0][0] : train[0].repeats)
      : null;
    const trainExpr = singleUniform
      ? this._stepEstimateText('stepEstimate.imageExprSingle', undefined, {
        trainImages: fmt(trainImages),
        repeats: fmt(singleRepeats),
      })
      : this._stepEstimateText('stepEstimate.imageExprMulti', undefined, {
        trainImages: fmt(trainImages),
        trainTerms: train.map(subset => this._formatSubsetTerms(subset)).join(' + '),
      });
    rows.push({
      key: 'train',
      label: this._stepEstimateText('stepEstimate.rowTrainSamples'),
      expr: trainExpr,
      op: '=',
      result: this._stepEstimateText('stepEstimate.samplesValue', undefined, { samples: fmt(trainSamples) }),
      isTotal: false,
    });

    const reg = (estimate.subsets || []).filter(subset => subset.is_reg);
    if (reg.length) {
      const regImages = reg.reduce((sum, subset) => sum + subset.image_count, 0);
      const regSamples = reg.reduce((sum, subset) => sum + subset.sample_count, 0);
      const unused = reg.reduce((sum, subset) => sum + (subset.unused_images || 0), 0);
      const regTerms = reg.map(subset => this._formatSubsetTerms(subset)).join(' + ');
      const unusedNote = unused > 0
        ? this._stepEstimateText('stepEstimate.regUnusedNote', undefined, { unused: fmt(unused) })
        : '';
      rows.push({
        key: 'reg',
        label: this._stepEstimateText('stepEstimate.rowRegSamples'),
        expr: this._stepEstimateText('stepEstimate.regExpr', undefined, {
          regImages: fmt(regImages),
          regTerms,
          unusedNote,
        }),
        op: '=',
        result: this._stepEstimateText('stepEstimate.samplesValue', undefined, { samples: fmt(regSamples) }),
        isTotal: false,
      });
    }

    const sampleSubject = this._stepEstimateText(
      reg.length ? 'stepEstimate.sampleSubjectCombined' : 'stepEstimate.sampleSubject',
      undefined,
      { samples: fmt(estimate.repeated_samples) }
    );
    const isMusubi = estimate.engine_id === 'musubi_tuner';
    const batchExpr = isMusubi
      ? this._stepEstimateText('stepEstimate.kreaBatchExpr', undefined, {
        sampleSubject,
        batch: fmt(estimate.batch_size),
      })
      : estimate.enable_bucket
        ? this._stepEstimateText('stepEstimate.bucketExpr', undefined, {
          sampleSubject,
          buckets: fmt(estimate.bucket_count),
          batch: fmt(estimate.batch_size),
        })
        : this._stepEstimateText('stepEstimate.batchExpr', undefined, {
          sampleSubject,
          batch: fmt(estimate.batch_size),
        });
    rows.push({
      key: 'batches',
      label: this._stepEstimateText('stepEstimate.rowBatchesPerEpoch'),
      expr: batchExpr,
      op: isMusubi ? '≈' : '=',
      result: this._stepEstimateText('stepEstimate.batchesValue', undefined, { batches: fmt(estimate.batches_per_epoch) }),
      isTotal: false,
    });

    const gpus = Number(estimate.gpu_processes) || 1;
    rows.push({
      key: 'epoch',
      label: this._stepEstimateText('stepEstimate.rowStepsPerEpoch'),
      expr: this._stepEstimateText(
        gpus > 1 ? 'stepEstimate.epochExprMultiGpu' : 'stepEstimate.epochExpr',
        undefined,
        {
          batches: fmt(estimate.batches_per_epoch),
          gpus: fmt(gpus),
          accumulation: fmt(estimate.gradient_accumulation_steps),
        }
      ),
      op: '=',
      result: this._stepEstimateText('stepEstimate.stepsValue', undefined, { steps: fmt(estimate.steps_per_epoch) }),
      isTotal: false,
    });

    rows.push({
      key: 'total',
      label: this._stepEstimateText('stepEstimate.rowTotalSteps'),
      expr: estimate.duration_mode === 'steps'
        ? this._stepEstimateText('stepEstimate.maxStepsExpr', undefined, { epochs: fmt(estimate.epochs) })
        : this._stepEstimateText('stepEstimate.totalExpr', undefined, {
          epochs: fmt(estimate.epochs),
          steps: fmt(estimate.steps_per_epoch),
        }),
      op: '=',
      result: this._stepEstimateText('stepEstimate.stepsValue', undefined, { steps: fmt(estimate.total_steps) }),
      isTotal: true,
    });

    return rows;
  },

  renderStepEstimatePanel() {
    return `<div class="step-estimate-panel">
      <div class="step-estimate-head">
        <div class="step-estimate-heading">
          <div class="step-estimate-primary">
            <span class="step-estimate-label"><span class="step-estimate-dot" aria-hidden="true"></span><span x-text="stepEstimateHeadingLabel()"></span></span>
            <strong class="step-estimate-total" x-show="stepEstimate" x-text="stepEstimateTotalText()"></strong>
            <span class="step-estimate-status" x-show="!stepEstimate && stepEstimateLoading" x-text="t('stepEstimate.calculating')"></span>
            <span class="step-estimate-status" :class="{ 'step-estimate-status-error': stepEstimateHasWarningError() }" x-show="!stepEstimate && !stepEstimateLoading" x-text="stepEstimateErrorText()"></span>
          </div>
          <div class="step-estimate-metrics" x-show="stepEstimate">
            <span class="step-estimate-metric">
              <span class="step-estimate-metric-label" x-text="t('stepEstimate.metricStepsPerEpoch')"></span>
              <span class="step-estimate-metric-value" x-text="stepEstimateStepsPerEpochText()"></span>
            </span>
            <span class="step-estimate-metric">
              <span class="step-estimate-metric-label" x-text="stepEstimateEpochsLabel()"></span>
              <span class="step-estimate-metric-value" x-text="stepEstimateEpochsText()"></span>
            </span>
            <span class="step-estimate-metric" :title="stepEstimateTotalBatchHint()">
              <span class="step-estimate-metric-label" x-text="t('stepEstimate.metricTotalBatch')"></span>
              <span class="step-estimate-metric-value" x-text="stepEstimateTotalBatchText()"></span>
            </span>
          </div>
        </div>
        <button type="button" class="step-estimate-refresh" @click="refreshStepEstimate()" :disabled="stepEstimateLoading" :title="t('stepEstimate.recalculate')" :aria-label="t('stepEstimate.recalculate')">
          <svg :class="{ spinning: stepEstimateLoading }" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20 11a8.1 8.1 0 0 0-15.5-2M4 4v5h5M4 13a8.1 8.1 0 0 0 15.5 2M20 20v-5h-5"/></svg>
        </button>
      </div>
      <div class="step-estimate-body" x-show="stepEstimate">
        <table class="step-estimate-table">
          <tbody>
            <template x-for="row in stepEstimateRows()" :key="row.key">
              <tr class="step-estimate-row" :class="{ 'is-total': row.isTotal }">
                <th scope="row" class="step-estimate-row-label" x-text="row.label"></th>
                <td class="step-estimate-row-expr" x-text="row.expr"></td>
                <td class="step-estimate-row-op" x-text="row.op" aria-hidden="true"></td>
                <td class="step-estimate-row-result" x-text="row.result"></td>
              </tr>
            </template>
          </tbody>
        </table>
        <div class="step-estimate-note" x-show="stepEstimate?.engine_id === 'musubi_tuner'" x-text="t('stepEstimate.kreaNote')"></div>
      </div>
    </div>`;
  },
  _disposeKreaDitFormatWatcher() {
    if (typeof this._kreaDitFormatWatcher === 'function') this._kreaDitFormatWatcher();
    this._kreaDitFormatWatcher = null;
    this._cancelKreaDitFormatCheck();
  },

  setupKreaDitFormatWatcher() {
    if (typeof this._kreaDitFormatWatcher === 'function') this._kreaDitFormatWatcher();
    this._kreaDitFormatWatcher = this.form.model_train_type === 'krea2-lora'
      ? this._watchTrainingState(() => this.form.dit, () => this.scheduleKreaDitFormatCheck()) : null;
    this.scheduleKreaDitFormatCheck();
  },

  _cancelKreaDitFormatCheck() {
    if (this._kreaDitFormatTimer !== null) clearTimeout(this._kreaDitFormatTimer);
    this._kreaDitFormatTimer = null;
    this._kreaDitFormatCheck = null;
    this._kreaDitFormatRequestSeq += 1;
  },

  scheduleKreaDitFormatCheck() {
    const path = String(this.form.dit || '').trim();
    if (this.form.model_train_type !== 'krea2-lora' || !path) {
      this._cancelKreaDitFormatCheck();
      return;
    }
    // setField and the path watcher may both schedule the same selection.
    if (this._kreaDitFormatCheck?.path === path) return;
    this._cancelKreaDitFormatCheck();
    const check = { path, sequence: this._kreaDitFormatRequestSeq, promise: null };
    this._kreaDitFormatCheck = check;
    this._kreaDitFormatTimer = setTimeout(() => this._runKreaDitFormatCheck(check), 250);
  },

  _runKreaDitFormatCheck(check) {
    if (check.sequence !== this._kreaDitFormatRequestSeq) return Promise.resolve();
    if (this._kreaDitFormatTimer !== null) clearTimeout(this._kreaDitFormatTimer);
    this._kreaDitFormatTimer = null;
    if (!check.promise) {
      check.promise = this._checkKreaDitFormat(check.path, check.sequence).finally(() => {
        if (check.sequence === this._kreaDitFormatRequestSeq) this._kreaDitFormatCheck = null;
      });
    }
    return check.promise;
  },

  async ensureKreaDitFormat() {
    if (this.form.model_train_type !== 'krea2-lora') return true;
    this.scheduleKreaDitFormatCheck();
    const check = this._kreaDitFormatCheck;
    if (!check) return true;
    // Flush typing debounce and share any in-flight inspection before taking a snapshot.
    await this._runKreaDitFormatCheck(check);
    return check.sequence === this._kreaDitFormatRequestSeq
      && this.form.model_train_type === 'krea2-lora'
      && String(this.form.dit || '').trim() === check.path;
  },

  async _checkKreaDitFormat(path, sequence) {
    try {
      const response = await fetch(window.animaUrl('/api/training/krea2/model-format'), {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path }),
      });
      if (!response.ok) return;
      const result = await response.json();
      if (sequence !== this._kreaDitFormatRequestSeq || this.form.model_train_type !== 'krea2-lora'
          || String(this.form.dit || '').trim() !== path
          || result.status !== 'success' || result.data?.format !== 'convrot_int8') return;
      if (this.form.convrot_int8 === true && !this.form.fp8_base) return;
      this.form.convrot_int8 = true;
      this._setFieldSource('convrot_int8', 'auto');
      this._reconcileTrainingForm?.({ mode: 'edit', changedKey: 'convrot_int8', deferReadonly: false });
      this._persistProfileFieldSources();
      this.pushHistory({ ...this.form });
      this.updateTomlDebounced();
      this.toast(this.t('krea2.int8ModelAutoConfigured'), 'info');
    } catch (error) {
      // Paths can be incomplete while typing; launch preflight remains authoritative.
    }
  },
};
})();
