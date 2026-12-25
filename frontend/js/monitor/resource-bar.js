/* Shared resource bar. Selection and updates belong to the calling workspace. */
window.resourceBar = {
  esc: window.utilsMixin.esc,
  // ═══════════════════════════════════════════════════════════
  //  右上角常驻资源芯片（写入 #monitorResbar）
  // ═══════════════════════════════════════════════════════════
  _resbarHtml(gpu, sys, t) {
    if (!gpu && !sys) return '';
    let html = '';
    if (sys) html += this._sysChip(sys, t);
    if (gpu) html += this._gpuChip(gpu, t);
    return html;
  },

  // 资源数值颜色等级（统一阈值）
  //   百分比类：≥75% warn(橙)，≥90% danger(红)
  //   温度：    ≥70℃ warn(橙)，≥85℃ danger(红)
  // 返回 'ok'(绿) / 'warn'(橙) / 'danger'(红)
  _resGrade(pct) {
    const v = pct || 0;
    if (v >= 90) return 'danger';
    if (v >= 75) return 'warn';
    return 'ok';
  },

  _resGradeTemp(temp) {
    if (temp == null) return 'ok';
    if (temp >= 85) return 'danger';
    if (temp >= 70) return 'warn';
    return 'ok';
  },

  _formatRamText(sys) {
    const used = Number(sys?.ram_used_gb);
    const total = Number(sys?.ram_total_gb);
    return Number.isFinite(used) && Number.isFinite(total) ? used.toFixed(1) + '/' + total.toFixed(1) + 'G' : '—';
  },

  // 系统资源组：型号 + CPU/内存 文字数值
  _sysChip(sys, t) {
    const fullName = sys.cpu_name || t('cpu');
    let html = '<div class="m-res-chip" data-res="sys">';
    html += '<span class="m-res-chip-name" title="' + this.esc(fullName) + '">' + this.esc(fullName) + '</span>';
    html += '<div class="m-res-stats">';
    html += this._resMeterHtml('cpu', t('cpu'), sys.cpu_pct, 'cpu-pct');
    html += this._resMeterHtml('ram', t('ram'), sys.ram_pct, 'ram-pct', this._formatRamText(sys), 'ram-text');
    html += '</div>';
    html += '</div>';
    return html;
  },

  // GPU 资源组：型号 + 负载/显存/温度 文字数值
  _gpuChip(gpu, t) {
    const hasLoad = gpu.gpu_load_pct != null && Number.isFinite(Number(gpu.gpu_load_pct));
    const loadPct = hasLoad ? Number(gpu.gpu_load_pct) : 0;
    const vramTotal = Number(gpu.vram_total_mb);
    const hasVram = Number.isFinite(vramTotal) && vramTotal > 0;
    const vramUsed = Math.max(0, Number(gpu.vram_used_mb) || 0);
    const vramPct = hasVram ? (vramUsed / vramTotal * 100) : 0;
    const temp = gpu.temperature_c;
    const fullName = gpu.name || 'GPU';
    let html = '<div class="m-res-chip" data-res="gpu">';
    if (gpu.gpus && gpu.gpus.length > 1) {
      const options = gpu.gpus.map(device => ({
        v: String(device.index),
        l: (device.index < 0 ? '' : 'GPU ' + device.index + ': ') + (device.name || 'GPU'),
      }));
      if (typeof window !== 'undefined' && window.Alpine) {
        const configAttr = this.esc(JSON.stringify({ options }));
        const currentVal = this.esc(String(gpu.index));
        html += '<div class="anima-select anima-select--compact m-gpu-select" data-resource-gpu'
          + ' x-data="animaSelect(' + configAttr + ', \'' + currentVal + '\', { compact: true, minWidth: 268 })"'
          + ' @anima-select-change="$el._onGpuSelect?.(Number($event.detail.value))">'
          + '<button type="button" class="anima-select-trigger" :class="{ focused: open }" @click="toggle($event)" aria-label="GPU" aria-haspopup="listbox" :aria-expanded="open ? \'true\' : \'false\'">'
          + '<span class="anima-select-trigger-text" x-text="selectedLabel" :title="selectedLabel"></span>'
          + '<svg class="anima-select-chevron" :class="{ open: open }" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>'
          + '</button>'
          + '<template x-if="open" x-workspace-part="select-menu"></template>'
          + '</div>';
      } else {
        html += '<select class="m-gpu-select" data-resource-gpu aria-label="GPU">';
        for (const opt of options) {
          html += '<option value="' + this.esc(opt.v) + '"' + (opt.v === String(gpu.index) ? ' selected' : '') + '>' + this.esc(opt.l) + '</option>';
        }
        html += '</select>';
      }
    } else html += '<span class="m-res-chip-name" title="' + this.esc(fullName) + '">' + this.esc(fullName) + '</span>';
    html += '<div class="m-res-stats">';
    if (hasLoad) html += this._resMeterHtml('gpu', t('gpuLoad'), loadPct, 'load-pct');
    if (hasVram) html += this._resMeterHtml('vram', t('vramUsed'), vramPct, 'vram-pct', (vramUsed / 1024).toFixed(1) + '/' + (vramTotal / 1024).toFixed(1) + 'G', 'vram-text');
    if (temp != null) html += '<span class="m-res-stat"><span class="m-res-stat-label">' + this.esc(t('gpuTemp')) + '</span><span class="m-res-stat-val m-res-' + this._resGradeTemp(temp) + '" data-field="temp-val">' + temp + '°</span></span>';
    if (gpu.power_w != null) html += '<span class="m-res-stat"><span class="m-res-stat-label">' + this.esc(t('gpuPower')) + '</span><span class="m-res-stat-val" data-field="power-text">' + gpu.power_w + 'W</span></span>';
    html += '</div>';
    html += '</div>';
    return html;
  },

  _resMeterHtml(kind, label, pct, valueField, subText, subField) {
    const value = Math.max(0, Math.min(100, Number(pct) || 0));
    let html = '<span class="m-res-stat m-res-meter" data-meter="' + kind + '">';
    html += '<span class="m-res-stat-line"><span class="m-res-stat-label">' + this.esc(label) + '</span><span class="m-res-stat-val m-res-' + (kind === 'gpu' || kind === 'cpu' ? 'ok' : this._resGrade(value)) + '" data-field="' + valueField + '">' + Math.round(value) + '%</span>';
    if (subText) html += '<span class="m-res-stat-sub" data-field="' + subField + '">' + this.esc(subText) + '</span>';
    html += '</span><span class="m-res-mini"><i data-meter-fill="' + kind + '" style="width:' + value + '%"></i></span></span>';
    return html;
  },

  render(containerId, {gpu, sys, t, locale, localeRevision = 0, selectedGpuIndex = null, onSelect}) {
    const bar = document.getElementById(containerId);
    if (!bar) return;
    if (gpu && gpu.gpus && gpu.gpus.length) {
      // 仅监控可见的设备使用内部负值，避免占用 PyTorch 编号。
      const gpus = gpu.gpus.map((item, i) => item.index == null ? { ...item, index: -1 - i } : item);
      const device = gpus.find(item => item.index === selectedGpuIndex) || gpus[0];
      gpu = { ...device, gpus };
    }
    const hasLoad = !!(gpu && gpu.gpu_load_pct != null && Number.isFinite(Number(gpu.gpu_load_pct)));
    const hasVram = !!(gpu && Number.isFinite(Number(gpu.vram_total_mb)) && Number(gpu.vram_total_mb) > 0);
    const localeKey = String(locale || '') + ':' + localeRevision + ':' + String(sys && sys.cpu_name || '') + ':' + JSON.stringify(gpu ? [gpu.index, gpu.name, hasLoad, hasVram, gpu.temperature_c != null, gpu.power_w != null, (gpu.gpus || []).map(g => [g.index, g.name])] : null);
    if (!bar.firstElementChild || bar.dataset.locale !== localeKey) {
      bar.dataset.locale = localeKey;
      bar.innerHTML = this._resbarHtml(gpu, sys, t);
    }
    this._patchResbar(gpu, sys, t, containerId);
    const selector = bar.querySelector('[data-resource-gpu]');
    if (selector) {
      selector._onGpuSelect = onSelect;
      if (selector.tagName === 'SELECT') {
        selector.onchange = event => onSelect?.(Number(event.target.value));
      }
    }
  },

  _patchResbar(gpu, sys, t, containerId = 'monitorResbar') {
    const bar = document.getElementById(containerId);
    if (!bar) return;
    // 若结构未就绪或 GPU/槽位可用性切换，则重建
    const hasGpuChip = !!bar.querySelector('[data-res="gpu"]');
    const hasSysChip = !!bar.querySelector('[data-res="sys"]');
    const wantLoad = !!(gpu && gpu.gpu_load_pct != null && Number.isFinite(Number(gpu.gpu_load_pct)));
    const wantVram = !!(gpu && Number.isFinite(Number(gpu.vram_total_mb)) && Number(gpu.vram_total_mb) > 0);
    const hasLoadSlot = !!bar.querySelector('[data-meter="gpu"]');
    const hasVramSlot = !!bar.querySelector('[data-meter="vram"]');
    if ((!!gpu) !== hasGpuChip || (!!sys) !== hasSysChip || wantLoad !== hasLoadSlot || wantVram !== hasVramSlot) {
      bar.innerHTML = this._resbarHtml(gpu, sys, t);
    }
    // 更新数值文本 + 颜色等级 class
    const _set = (key, val, grade) => {
      const e = bar.querySelector('[data-field="' + key + '"]');
      if (!e) return;
      if (e.textContent !== val) e.textContent = val;
      if (grade && !e.classList.contains('m-res-' + grade)) e.className = 'm-res-stat-val m-res-' + grade;
    };
    const _meter = (key, val) => {
      const e = bar.querySelector('[data-meter-fill="' + key + '"]');
      if (e) e.style.width = Math.max(0, Math.min(100, Number(val) || 0)) + '%';
    };
    if (gpu) {
      if (wantLoad) {
        const loadPct = Number(gpu.gpu_load_pct);
        _set('load-pct', Math.round(loadPct) + '%', 'ok');
        _meter('gpu', loadPct);
      }
      if (wantVram) {
        const vramTotal = Number(gpu.vram_total_mb);
        const vramUsed = Math.max(0, Number(gpu.vram_used_mb) || 0);
        const vramPct = Math.max(0, Math.min(100, Math.round(vramUsed / vramTotal * 100)));
        _set('vram-pct', vramPct + '%', this._resGrade(vramPct));
        _meter('vram', vramPct);
        _set('vram-text', (vramUsed / 1024).toFixed(1) + '/' + (vramTotal / 1024).toFixed(1) + 'G');
      }
      if (gpu.temperature_c != null) _set('temp-val', gpu.temperature_c + '°', this._resGradeTemp(gpu.temperature_c));
      if (gpu.power_w != null) _set('power-text', gpu.power_w + 'W');
    }
    if (sys) {
      if (Number.isFinite(Number(sys.cpu_pct))) {
        _set('cpu-pct', Math.round(Number(sys.cpu_pct)) + '%', 'ok');
        _meter('cpu', Number(sys.cpu_pct));
      }
      if (Number.isFinite(Number(sys.ram_pct))) {
        _set('ram-pct', Math.round(Number(sys.ram_pct)) + '%', this._resGrade(Number(sys.ram_pct)));
        _meter('ram', Number(sys.ram_pct));
      }
      _set('ram-text', this._formatRamText(sys));
    }
  },
};
