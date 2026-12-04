/* Model identity, inspection and output paths. */
(function () {
  window.loraResizeModelMixin = {
    loraResizeFormatDtype(dtype) {
      const raw = String(dtype || '').trim().toLowerCase();
      if (!raw) return '';
      if (raw === 'float' || raw === 'fp32') return 'FP32';
      if (raw === 'fp8_e4m3') return 'FP8 (E4M3)';
      if (raw === 'fp8_e5m2') return 'FP8 (E5M2)';
      return raw.toUpperCase();
    },

    loraResizeStripQuotes(value) {
      let s = String(value ?? '').trim();
      while (s.length >= 2 && ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'")))) {
        s = s.slice(1, -1).trim();
      }
      return s;
    },

    _loraResizeNormPath(value) {
      const raw = this.loraResizeStripQuotes(value);
      const isWin = /^[a-zA-Z]:[\\/]/.test(raw) || raw.includes('\\');
      const cleaned = raw.replace(/\\/g, '/').replace(/^\.\//, '');
      return isWin ? cleaned.toLowerCase() : cleaned;
    },

    _loraResizeCurrentModelPaths() {
      const out = [];
      const add = v => {
        const n = this._loraResizeNormPath(v);
        if (n && !out.includes(n)) out.push(n);
      };
      add(this.loraResizeSettings.model);
      add(this.loraResizeInspect?.model_path);
      add(this.loraResizeInspect?.resolved_path);
      return out;
    },

    _loraResizeMatchesCurrentModel(obj) {
      if (!obj) return false;
      const current = this._loraResizeCurrentModelPaths();
      if (!current.length) return true;
      const candidates = [obj.model_path, obj.resolved_path]
        .map(v => this._loraResizeNormPath(v))
        .filter(Boolean);
      if (!candidates.length) return true;
      return candidates.some(c => current.includes(c));
    },

    _loraResizeResetModelState() {
      clearTimeout(this._loraResizeInspectTimer);
      this._loraResizeInspectTimer = null;
      ++this._loraResizeModelSeq;
      ++this._loraResizeInspectSeq;
      ++this._loraResizeAnalysisSeq;
      this.loraResizeInspecting = false;
      this.loraResizeInspect = null;
      this.loraResizeInspectError = '';
      this.loraResizeSetAnalysis(null);
      this.loraResizeSelectedLayerName = '';
      this.loraResizeClearStaleTask();
    },

    loraResizeScheduleInspect() {
      clearTimeout(this._loraResizeInspectTimer);
      this._loraResizeInspectTimer = null;
      if (!String(this.loraResizeSettings.model || '').trim()) return;
      this._loraResizeInspectTimer = setTimeout(() => {
        this._loraResizeInspectTimer = null;
        if (this.currentRoute === 'lora-resize') void this.loraResizeInspectModel({ quiet: true });
      }, 450);
    },

    async loraResizeInspectModel({ quiet = false } = {}) {
      clearTimeout(this._loraResizeInspectTimer);
      this._loraResizeInspectTimer = null;
      const modelPath = this.loraResizeStripQuotes(this.loraResizeSettings.model);
      if (!modelPath) return;
      if (this.loraResizeSettings.model !== modelPath) {
        this.loraResizeSettings.model = modelPath;
      }
      const modelSeq = this._loraResizeModelSeq;
      const seq = ++this._loraResizeInspectSeq;
      this.loraResizeInspecting = true;
      this.loraResizeInspectError = '';
      try {
        const data = await this.loraResizeRequest('/inspect', { model_path: modelPath });
        if (seq !== this._loraResizeInspectSeq || modelSeq !== this._loraResizeModelSeq || this.currentRoute !== 'lora-resize') return;
        this.loraResizeApplyInspect(data);
      } catch (error) {
        if (seq !== this._loraResizeInspectSeq || modelSeq !== this._loraResizeModelSeq || this.currentRoute !== 'lora-resize') return;
        this.loraResizeInspect = null;
        this.loraResizeInspectError = error.message;
        if (!quiet) this.toast(error.message, 'error');
      } finally {
        if (seq === this._loraResizeInspectSeq) this.loraResizeInspecting = false;
      }
    },

    loraResizeApplyInspect(data) {
      this.loraResizeInspect = data;
      this.loraResizeInspectError = '';
      if (data.model_path && data.model_path !== this.loraResizeSettings.model) {
        this.loraResizeSettings.model = data.model_path;
      }
    },

    loraResizeSourceMetaItems() {
      const info = this.loraResizeInspect;
      if (!info) return [];
      const items = [{ k: this.loraResizeT('sourceSize'), v: this.formatBytes(info.file_size_bytes) }];
      const rMin = info.ranks?.min ?? 0;
      const rMax = info.ranks?.max ?? 0;
      const rankTxt = rMin === rMax ? `r${rMax}` : `r${rMin}–${rMax}`;
      items.push({
        k: this.loraResizeT('sourceRank'),
        v: info.ranks?.is_dynamic ? `${rankTxt} (${this.loraResizeT('dynamicTag')})` : rankTxt,
      });
      const dtLabel = this.loraResizeFormatDtype(info.source_dtype || info.primary_dtype);
      if (dtLabel) items.push({ k: this.loraResizeT('sourceDtype'), v: dtLabel });
      items.push({ k: this.loraResizeT('totalLayers'), v: String(info.total_layers ?? 0) });
      const baseVer = info.metadata?.ss_base_model_version;
      if (baseVer) items.push({ k: this.loraResizeT('baseModel'), v: baseVer });
      const comment = String(info.metadata?.ss_training_comment || '');
      if (/dimension is resized|dynamic resize with/i.test(comment)) {
        items.push({ k: this.loraResizeT('resizedBefore'), v: this.loraResizeT('yesTag'), warn: true });
      }
      return items;
    },

    loraResizeNormalizeOutputFilename(rawName) {
      const file = String(rawName || '').trim().replace(/^[\\/]+/, '');
      if (!file) return '';
      if (/\.(safetensors|pt|pth|ckpt)$/i.test(file)) return file;
      const srcName = String(this.loraResizeInspect?.filename || this.loraResizeSettings.model || '').trim();
      const match = srcName.match(/\.(safetensors|pt|pth|ckpt)$/i);
      const ext = match ? match[0].toLowerCase() : '.safetensors';
      return file + ext;
    },

    loraResizeSourceDir() {
      if (this.loraResizeInspect?.default_output_dir) return this.loraResizeInspect.default_output_dir;
      const src = this.loraResizeStripQuotes(this.loraResizeSettings.model).replace(/\\/g, '/');
      const idx = src.lastIndexOf('/');
      if (idx === 0) return '/';
      return idx > 0 ? src.slice(0, idx) : '';
    },

    loraResizeTargetPath() {
      const rawDir = this.loraResizeStripQuotes(this.loraResizeSettings.output_dir) || this.loraResizeSourceDir();
      const dir = rawDir === '/' ? '/' : rawDir.replace(/[\\/]+$/, '');
      const file = this.loraResizeNormalizeOutputFilename(this.loraResizeSettings.output_filename)
        || this.loraResizeSuggestedFilename();
      if (!file) return '';
      if (!dir) return file;
      return dir === '/' ? `/${file}` : `${dir}/${file}`;
    },

    loraResizeIsSameAsSource() {
      const target = this._loraResizeNormPath(this.loraResizeTargetPath());
      const src = this._loraResizeNormPath(this.loraResizeInspect?.model_path || this.loraResizeSettings.model);
      return !!target && !!src && target === src;
    },

    loraResizeCanReveal() {
      if (this.loraResizeDefaults && typeof this.loraResizeDefaults.can_reveal === 'boolean') {
        return this.loraResizeDefaults.can_reveal && !window.isRemoteOrigin?.();
      }
      return !window.isRemoteOrigin?.();
    },

    async loraResizeCopyLogs() {
      await this.loraResizeCopyText((this.loraResizeLogs || []).join('\n'));
    },

    async loraResizeCopyOutputPath() {
      const path = this.loraResizeTask?.result?.save_to || this.loraResizeTargetPath();
      await this.loraResizeCopyText(path);
    },

    async loraResizeCopyText(text) {
      if (!text) return;
      return this.copyWithToast(String(text));
    },

    async loraResizeRevealOutput() {
      const taskId = this.loraResizeTask?.task_id;
      if (!taskId || !this.loraResizeCanReveal()) return;
      try {
        await this.loraResizeRequest('/reveal', { task_id: taskId });
      } catch (error) {
        this.toast(error.message, 'error');
      }
    },

    loraResizeDownloadOutput() {
      const taskId = this.loraResizeTask?.task_id;
      if (!taskId || this.loraResizeTask?.status !== 'done') return;
      const version = this._loraResizeBuildVersion;
      window.triggerSafeDownload('/api/lora-resize/download?task_id=' + encodeURIComponent(taskId), {
        frameId: 'anima-lora-resize-download-frame',
        isCurrent: () => this.currentRoute === 'lora-resize' && this._loraResizeBuildVersion === version,
        onError: result => {
          this.toast(this.localizeApiError(result, 'common.requestFailed'), 'error');
        },
      });
    },
  };
})();
