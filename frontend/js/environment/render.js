/* ================================================================
   environment-render.js — renderEnvironment + event bindings
   Mixin merged into animaApp Alpine component

   架构：分槽增量渲染。renderEnvironment() 首次建立稳定骨架
   （加载状态 / Hero 总览 / 6 个组件行槽位 / 模型组槽位），
   之后每帧按槽位比对 HTML，只替换变化的槽位 → 进度 tick 不再
   摧毁整页 DOM，折叠动画、输入焦点、日志滚动位置全部存活。

   布局：限宽总览 → 运行环境（自适应双面板）/ 模型库（自适应双列）/ 数据下载。
   组件以"行 + 行内展开详情"取代旧 details 卡片墙；健康组件只占一行。
   ================================================================ */

window.environmentRenderMixin = {
  renderEnvironment() {
    const el = document.getElementById('environmentPage');
    if (!el) return;
    if (this._environmentRenderFrame != null) {
      cancelAnimationFrame(this._environmentRenderFrame);
      this._environmentRenderFrame = null;
    }
    const T = k => this.t('environment.' + k);
    this._ensureEnvSkeleton(el, T);
    this._updateEnvSectionTitles(el, T);
    this._syncEnvTabDom(el);
    this._observeEnvModelLayout(el.querySelector('.env-models-grid'));
    if (!this._envTabsBound && el.querySelector('[data-env-tabs]')) {
      this._envTabsBound = true;
      el.querySelectorAll('[data-env-tab]').forEach(btn => {
        btn.addEventListener('click', () => this.envSetTab(btn.dataset.envTab));
      });
    }

    const slots = {
      overview: this._renderOverview(T),
      xf: this._renderXfRow(T),
      fa: this._renderFaRow(T),
      triton: this._renderTritonRow(T),
      mossAccel: this._renderMossAccelRow(T),
      sd: this._renderSdRow(T),
      lycoris: this._renderLycorisRow(T),
      amecore: this._renderAmecoreRow(T),
      animaModel: this._renderModelGroup(T, 'Anima'),
      krea2: this._renderModelGroup(T, 'Krea 2'),
      moss: this._renderModelGroup(T, 'MOSS-Image'),
      trainUse: this._renderModelGroup(T, 'Train Use'),
      dictionary: this._renderDictionaryRow(T),
    };
    if (!this._envSlotHtml) this._envSlotHtml = {};
    for (const slot of Object.keys(slots)) {
      const host = el.querySelector('[data-env-slot="' + slot + '"]');
      if (!host) continue;
      const html = slots[slot];
      if (this._envSlotHtml[slot] === html) continue; // 无变化 → DOM 保留
      this._envSlotHtml[slot] = html;
      const focusedRefresh = host.contains(document.activeElement) ? document.activeElement?.dataset.envRefresh : '';
      const logPositions = Array.from(host.querySelectorAll('.env-log'), pre => ({
        top: pre.scrollTop, following: pre.scrollHeight - pre.clientHeight - pre.scrollTop <= 2,
      }));
      if (this._updateEnvSlot(host, html)) this._bindSlotEvents(host, slot, T);
      this._restoreEnvLogs(host, logPositions);
      if (focusedRefresh) {
        const button = Array.from(host.querySelectorAll('[data-env-refresh]')).find(node => node.dataset.envRefresh === focusedRefresh);
        if (button && !button.disabled) button.focus({ preventScroll: true });
      }
    }
    this._syncEnvRefreshButtons(el);
  },

  // 进度、计时和日志会一起到达。保留按钮、转圈图标、进度条及正在展开的行。
  _updateEnvSlot(host, html) {
    if (!html.includes('env-progress-') && !html.includes('class="env-log"')) {
      host._envLayout = null;
      host.innerHTML = html;
      return true;
    }
    const template = document.createElement('template');
    template.innerHTML = html;
    const selector = '.env-progress-bar > div, .env-progress-meta > span, .env-progress-spinner-wrap .env-progress-stage, .env-progress-spinner-wrap .env-progress-source, .env-log';
    const fields = Array.from(template.content.querySelectorAll(selector), node => {
      const slot = node.cloneNode(false);
      slot.removeAttribute('style');
      node.replaceWith(slot);
      return { node, slot };
    });
    // 用户可在下载中展开行、收起日志。展开状态单独比对，避免下一次推送打断动画。
    const foldSelector = '[data-env-row], [data-env-sub], [data-env-toggle], [data-env-detail], [data-env-sub-head], [data-env-body], .env-sub-body';
    const folds = Array.from(template.content.querySelectorAll(foldSelector), node => {
      const open = node.classList.contains('env-open');
      const expanded = node.getAttribute('aria-expanded');
      const inert = node.inert;
      node.classList.remove('env-open');
      node.removeAttribute('aria-expanded');
      node.inert = false;
      return {node, open, expanded, inert};
    });
    const layout = template.innerHTML;
    const applyFold = (node, state) => {
      node.classList.toggle('env-open', state.open);
      if (state.expanded != null) node.setAttribute('aria-expanded', state.expanded);
      node.inert = state.inert;
    };
    if (fields.length && host._envLayout === layout) {
      host.querySelectorAll(foldSelector).forEach((node, index) => applyFold(node, folds[index]));
      const live = host.querySelectorAll(selector);
      fields.forEach(({ node }, index) => {
        const target = live[index];
        if (target.parentElement.classList.contains('env-progress-bar')) {
          target.style.width = node.style.width;
        } else if (target.classList.contains('env-log')) {
          // 安装日志通常只在末尾追加，保留已有行及用户正在选中的文字。
          let existing = target.firstChild;
          let incoming = node.firstChild;
          while (existing && incoming && existing.isEqualNode(incoming)) {
            existing = existing.nextSibling;
            incoming = incoming.nextSibling;
          }
          while (existing) {
            const next = existing.nextSibling;
            existing.remove();
            existing = next;
          }
          while (incoming) {
            const next = incoming.nextSibling;
            target.appendChild(incoming);
            incoming = next;
          }
        } else if (target.textContent !== node.textContent) {
          target.textContent = node.textContent;
        }
      });
      return false;
    }
    host._envLayout = layout;
    for (const state of folds) applyFold(state.node, state);
    for (const { node, slot } of fields) slot.replaceWith(node);
    host.replaceChildren(template.content);
    return true;
  },

  // ── 稳定骨架（只建一次）──────────────────────────────
  _ensureEnvSkeleton(el, T) {
    if (el.dataset.envSkeleton === '1' && el.querySelector('[data-env-slot="overview"]')) return;
    el.dataset.envSkeleton = '1';
    el.innerHTML = ''
      + '<div data-env-slot="overview"></div>'
      + '<div class="env-tabs" role="tablist" data-env-tabs>'
      +   `<button type="button" role="tab" class="env-tab" data-env-tab="env">${this.esc(T('envTabEnv'))}</button>`
      +   `<button type="button" role="tab" class="env-tab" data-env-tab="models">${this.esc(T('envTabModels'))}</button>`
      +   `<button type="button" role="tab" class="env-tab" data-env-tab="data">${this.esc(T('envTabData'))}</button>`
      +   '<span class="env-tab-indicator" aria-hidden="true"></span>'
      + '</div>'
      + '<div class="env-tab-panel" data-env-tab-panel="env">'
      +   '<div class="env-env-grid">'
      +     '<div class="env-col" data-env-anchor-target="accel">'
      +       '<div class="env-section-title" data-env-title="accel"></div>'
      +       '<div class="env-column-head" data-env-columns></div>'
      +       '<div data-env-slot="xf"></div>'
      +       '<div data-env-slot="fa"></div>'
      +       '<div data-env-slot="triton"></div>'
      +       '<div data-env-slot="mossAccel"></div>'
      +     '</div>'
      +     '<div class="env-col" data-env-anchor-target="core">'
      +       '<div class="env-section-title" data-env-title="core"></div>'
      +       '<div class="env-column-head" data-env-columns></div>'
      +       '<div data-env-slot="sd"></div>'
      +       '<div data-env-slot="lycoris"></div>'
      +       '<div data-env-slot="amecore"></div>'
      +     '</div>'
      +   '</div>'
      + '</div>'
      + '<div class="env-tab-panel" data-env-tab-panel="data">'
      +   '<div class="env-models-wrap" data-env-anchor-target="data">'
      +     '<div class="env-section-title"><span data-env-title="data"></span><span class="env-section-note" data-env-note="data"></span></div>'
      +     '<div data-env-slot="dictionary"></div>'
      +   '</div>'
      + '</div>'
      + '<div class="env-tab-panel" data-env-tab-panel="models">'
      +   '<div class="env-models-wrap" data-env-anchor-target="models">'
      +     '<div class="env-section-title"><span data-env-title="models"></span><span class="env-section-note" data-env-note="models"></span></div>'
      +     '<div class="env-models-grid">'
      +       '<div data-env-slot="animaModel"></div>'
      +       '<div data-env-slot="krea2"></div>'
      +       '<div data-env-slot="moss"></div>'
      +       '<div data-env-slot="trainUse"></div>'
      +     '</div>'
      +   '</div>'
      + '</div>';
  },

  _observeEnvModelLayout(grid) {
    if (this._envModelLayoutGrid === grid) return;
    this._envModelLayoutRO?.disconnect();
    this._envModelLayoutGrid = grid;
    const slots = Array.from(grid.children);
    const columns = [document.createElement('div'), document.createElement('div')];
    columns.forEach(column => { column.className = 'env-model-column'; });
    let currentColumns = 1;
    this._envModelLayoutRO = new ResizeObserver(() => {
      if (!grid.getClientRects().length) return;
      const columnCount = Number(getComputedStyle(grid).getPropertyValue('--env-model-columns')) || 1;
      if (columnCount === currentColumns) return;
      currentColumns = columnCount;
      const focused = grid.contains(document.activeElement) ? document.activeElement : null;
      // 双列各自堆叠，展开只影响本列；窄窗口恢复原始顺序及键盘顺序。
      // 仅在跨越断点时移动原节点，不重建内容、事件或展开状态。
      if (columnCount === 2) {
        grid.append(...columns);
        slots.forEach((slot, index) => columns[index % 2].append(slot));
      } else {
        grid.append(...slots);
        columns.forEach(column => column.remove());
      }
      if (focused && document.activeElement !== focused) focused.focus({ preventScroll: true });
    });
    this._envModelLayoutRO.observe(grid);
  },

  // Tab 状态同步到 DOM（隐藏面板 + active 按钮 + 面板淡入动画）
  _syncEnvTabDom(el) {
    const tab = ['models', 'data'].includes(this.environmentTab) ? this.environmentTab : 'env';
    el.querySelectorAll('[data-env-tab]').forEach(btn => {
      btn.classList.toggle('active', btn.dataset.envTab === tab);
      btn.setAttribute('aria-selected', btn.dataset.envTab === tab ? 'true' : 'false');
    });
    el.querySelectorAll('[data-env-tab-panel]').forEach(p => {
      p.hidden = p.dataset.envTabPanel !== tab;
    });
    // 面板初次落位/切换回时播放淡入（避免进度 tick 重渲染反复触发）
    if (this._envVisiblePanel !== tab) {
      this._envVisiblePanel = tab;
      const panel = el.querySelector('[data-env-tab-panel="' + tab + '"]');
      if (panel) {
        panel.classList.remove('env-panel-in');
        void panel.offsetWidth;
        panel.classList.add('env-panel-in');
      }
    }
    if (this._envTabIndicatorScheduled) return;
    this._envTabIndicatorScheduled = true;
    requestAnimationFrame(() => {
      this._envTabIndicatorScheduled = false;
      this._syncEnvTabIndicator();
    });
  },

  // 滑动指示条：跟随激活 tab 的位置与宽度（参照监控台实现）
  _syncEnvTabIndicator() {
    const bar = document.getElementById('environmentPage')?.querySelector('.env-tabs');
    if (!bar) return;
    const indicator = bar.querySelector('.env-tab-indicator');
    const active = bar.querySelector('.env-tab.active');
    if (!indicator || !active || !active.offsetWidth) {
      this._envTabIndicatorGeom = null;
      return;
    }
    if (!this._envTabIndicatorRO) {
      this._envTabIndicatorRO = new ResizeObserver(() => {
        const a = bar.querySelector('.env-tab.active');
        const g = this._envTabIndicatorGeom;
        if (!a || !a.offsetWidth || !g) return;
        if (a.offsetLeft === g.l && a.offsetWidth === g.w) return;
        this._syncEnvTabIndicator();
      });
      bar.querySelectorAll('.env-tab').forEach(btn => this._envTabIndicatorRO.observe(btn));
    }
    const g = this._envTabIndicatorGeom;
    this._envTabIndicatorGeom = window.syncTabIndicator(bar, active, indicator, g, !g);
  },

  _updateEnvSectionTitles(el, T) {
    const set = (key, text) => {
      const n = el.querySelector('[data-env-title="' + key + '"]');
      if (n && n.textContent !== text) n.textContent = text;
    };
    set('accel', T('sectionAccel'));
    set('core', T('sectionCore'));
    set('models', T('sectionModels'));
    set('data', T('sectionData'));
    const tabLabels = { env: T('envTabEnv'), models: T('envTabModels'), data: T('envTabData') };
    el.querySelectorAll('[data-env-tab]').forEach(btn => {
      const label = tabLabels[btn.dataset.envTab];
      if (btn.textContent !== label) btn.textContent = label;
    });
    const columns = ['columnComponent', 'columnVersion', 'columnStatus', 'columnActions'];
    const columnHtml = columns.map(key => `<span>${this.esc(T(key))}</span>`).join('');
    el.querySelectorAll('[data-env-columns]').forEach(node => {
      if (node.innerHTML !== columnHtml) node.innerHTML = columnHtml;
    });
    const dataNote = el.querySelector('[data-env-note="data"]');
    const dataNoteText = T('sectionDataNote');
    if (dataNote && dataNote.textContent !== dataNoteText) dataNote.textContent = dataNoteText;
    // 「下载到哪」的极短说明只在区标题行出现一次（文件行已逐行显示目标路径）
    const note = el.querySelector('[data-env-note="models"]');
    const noteText = T('animaModel.destShort');
    if (note && note.textContent !== noteText) note.textContent = noteText;
  },

  // 页面级加载指示已并入 Hero 骨架（env-load-spinner + env-load-status，
  // 类名为 tests/test_realtime.py 契约），不再单独渲染顶部横条。

  // 只处理重建过的槽位：原来跟随末尾的日志继续跟随，向上阅读的保留位置。
  _restoreEnvLogs(host, positions) {
    host.querySelectorAll('.env-log').forEach((pre, index) => {
      const previous = positions[index];
      pre.scrollTop = !previous || previous.following ? pre.scrollHeight : previous.top;
    });
  },

  // ═══════════════════════════════════════════════════════
  //  Hero 总览面板
  // ═══════════════════════════════════════════════════════
  _renderOverview(T) {
    const accelItems = [
      ['xformers', this.xfStatus], ['flash_attn', this.faStatus],
      ['triton', this.tritonStatus], ['moss_accel', this.mossAccelStatus],
    ];
    const accelReady = accelItems.every(([, status]) => status);
    const applicableAccel = accelItems.filter(([kind, status]) => status && !this._envComponentUnsupported(kind, status)
      && (status.installed || status.available || status.enabled || status.can_install !== false));
    const accelDone = applicableAccel.filter(([kind, status]) => kind === 'moss_accel' ? status.enabled : status.installed).length;
    const accelTotal = applicableAccel.length;

    const sdEngine = this.trainingCores?.engines?.find(i => i.id === 'sd_scripts');
    const sdOk = sdEngine ? !!sdEngine.available : !!this.sdStatus?.local;
    const lyAdapter = this.trainingCores && (this.trainingCores.adapters || []).find(i => i.id === 'lycoris');
    const amecoreEngine = this.trainingCores && (this.trainingCores.engines || []).find(i => i.id === 'amecore');
    const lyOk = !!(lyAdapter && lyAdapter.available);
    const amecoreOk = !!(amecoreEngine && amecoreEngine.available);
    const coreReady = !!(this.sdStatus && this.trainingCores);
    const coreDone = [sdOk, lyOk, amecoreOk].filter(Boolean).length;

    const files = this.animaModelStatus || [];
    const modelsReady = !!this.animaModelStatus;
    const modelDone = new Set(files.filter(f => f.exists).map(f => f.dest_path || f.filename)).size;

    const dictionaryState = this.tagDictionaryDataState?.();
    const hasError = !!(this.faError || this.xfError || this.tritonError || this.mossAccelError || this.sdError || this.trainingCoresError || this.animaModelError
      || ['failed', 'error'].includes(dictionaryState) || this.tagDictionaryServer?.update?.state === 'error');
    const allLoaded = accelReady && coreReady && modelsReady && dictionaryState !== 'checking';
    const working = this.faBusy || this.xfBusy || this.tritonBusy || this.mossAccelBusy || this.animaModelBusy || dictionaryState === 'installing';

    // 环境概览显示当前查询和安装任务的状态。
    let heroState, heroTitle, heroSub;
    if (hasError) {
      heroState = 'err';
      heroTitle = T('overview.needsAttention');
      heroSub = T('overview.subError');
    } else if (!allLoaded || this.environmentLoading || working) {
      heroState = 'loading';
      heroTitle = working ? T('overview.working') : T('overview.checking');
      heroSub = '';
    } else {
      heroState = 'ok';
      heroTitle = T('overview.checked');
      heroSub = '';
    }

    // 模型只统计本地文件，不把可选变体总数表现成待完成目标。
    const summary = (label, value) => `<span>${this.esc(label)} <strong>${this.esc(value)}</strong></span>`;
    const accelSummaryText = !accelReady
      ? '–'
      : accelTotal === 0
        ? T('overview.accelNoneApplicable')
        : T('overview.accelCount').replace('{count}', accelDone).replace('{total}', accelTotal);
    const summaryHtml = `<div class="env-hero-summary">`
      + summary(T('overview.accel'), accelSummaryText)
      + summary(T('overview.core'), coreReady ? T('overview.availableCount').replace('{count}', coreDone) : '–')
      + summary(T('overview.models'), modelsReady ? T('animaModel.localFileCount').replace('{count}', modelDone) : '–')
      + this._renderOverviewDisk(T)
      + `</div>`;

    // 加载态：spinner + 文案并入 Hero 标题行（页面级仅此一个加载指示，
    // env-load-spinner / env-load-status 类名为测试契约，勿改）
    const heroStatusHtml = heroState === 'loading'
      ? `<div class="env-hero-status"><span class="env-load-spinner" aria-hidden="true"></span><span class="env-load-status" role="status" aria-live="polite">${heroTitle}</span></div>`
      : `<div class="env-hero-status">${heroTitle}</div>`;

    return `<section class="env-hero env-hero-${heroState}">`
      + `<div class="env-hero-main">`
      +   `<div class="env-hero-text">`
      +     heroStatusHtml
      +     (heroSub ? `<div class="env-hero-sub">${heroSub}</div>` : '')
      +     summaryHtml
      +   `</div>`
      + `</div>`
      + `<div class="env-hero-side">`
      +   `<button type="button" class="btn btn-sm btn-ghost env-toggle-all" data-env-toggle-all="open">${T('envExpandAll')}</button>`
      +   `<button type="button" class="btn btn-sm btn-ghost env-toggle-all" data-env-toggle-all="close">${T('envCollapseAll')}</button>`
      +   `<button type="button" class="btn btn-sm btn-secondary refresh-button" data-env-refresh="all">`
      +     this._refreshIconHtml()
      +     `<span>${this.esc(T('refreshAll'))}</span></button>`
      + `</div>`
      + `</section>`;
  },

  _renderOverviewDisk(T) {
    const vols = Array.isArray(this.storageSpace)
      ? this.storageSpace.filter(v => v && Number.isFinite(Number(v.free_bytes)) && Number(v.free_bytes) >= 0)
      : [];
    if (!vols.length) return '';
    const lowThreshold = 10 * 1024 * 1024 * 1024;
    const isLow = vols.some(v => Number(v.free_bytes) < lowThreshold);
    let sizes;
    let titleText = '';
    if (vols.length === 1) {
      const v = vols[0];
      const free = this._humanBytes(Number(v.free_bytes));
      const total = Number(v.total_bytes) > 0 ? this._humanBytes(Number(v.total_bytes)) : '';
      sizes = [total ? `${free} / ${total}` : free];
      titleText = v.path || '';
    } else {
      sizes = vols.map(v => `${v.key || ''} ${this._humanBytes(Number(v.free_bytes))}`.trim());
      titleText = vols.map(v => `${v.key || ''}: ${v.path || ''}`).join('\n');
    }
    return `<span class="env-hero-disk${isLow ? ' is-low' : ''}" title="${this.esc(titleText)}">${this.esc(T('overview.diskFree'))} `
      + sizes.map(size => `<strong>${this.esc(size)}</strong>`).join(' ') + '</span>';
  },

  // ═══════════════════════════════════════════════════════
  //  共享行头：组件用四列，模型/数据用紧凑摘要；操作和详情始终相邻。
  // ═══════════════════════════════════════════════════════
  _renderRowHead(slotId, open, parts) {
    const component = ['xf', 'fa', 'triton', 'mossAccel', 'sd', 'lycoris', 'amecore'].includes(slotId);
    return `<div class="env-row-head${component ? ' env-component-head' : ' env-summary-head'}" role="button" tabindex="0" aria-expanded="${open ? 'true' : 'false'}" data-env-toggle="${slotId}">`
      + `<div class="env-flow-main">`
      +   `<span class="env-row-name">${parts.name}</span>`
      +   (!component ? (parts.badge || '') : '')
      +   (parts.desc ? `<div class="env-row-desc">${parts.desc}</div>` : '')
      + `</div>`
      + `<div class="env-row-meta">${parts.version || (component ? '<span class="env-text-dim">—</span>' : '')}</div>`
      + (component ? `<div class="env-row-status">${parts.badge || ''}</div>` : '')
      + `<div class="env-row-ops">`
      +   (parts.action || '')
      +   (parts.detailKey
          ? `<button type="button" class="env-text-link env-detail-link" data-env-detail="${parts.detailKey}" aria-expanded="${open ? 'true' : 'false'}">${this.esc(parts.detailLabel || this.t('environment.details'))}<span class="env-caret" aria-hidden="true"></span></button>`
          : '')
      + `</div>`
      + `</div>`;
  },

  _renderRow(slotId, state, open, headHtml, bodyHtml) {
    const hasBody = !!bodyHtml;
    return `<div class="env-trow env-trow-${state}${open && hasBody ? ' env-open' : ''}" data-env-row="${slotId}">`
      + headHtml
      + (hasBody ? `<div class="env-row-body" data-env-body="${slotId}"${open ? '' : ' inert'}><div class="env-row-body-inner">${bodyHtml}</div></div>` : '')
      + `</div>`;
  },

  // 错误条：常驻显示失败原因 + 可选"复制日志"按钮
  _renderErrorBar(T, msg, logKey) {
    const copyBtn = logKey && this[logKey]
      ? `<button class="btn btn-ghost btn-sm env-copy-log" data-env-copy="${logKey}">${T('copyLog')}</button>`
      : '';
    return `<div class="env-msg env-msg-err env-errorbar"><pre>${this.esc(msg)}</pre>${copyBtn}</div>`;
  },

  // ═══════════════════════════════════════════════════════
  //  Shared render helpers
  // ═══════════════════════════════════════════════════════

  // 详情行：label(42px) + content。
  _renderDetailGroup(label, contentHtml) {
    return `<div class="env-detail-group"><span class="env-detail-label">${label||''}</span><div class="env-detail-content">${contentHtml}</div></div>`;
  },

  // 组件详情中的刷新入口共用图标和加载反馈。
  _renderRefreshBtn(kind, disabled, withLabel = false) {
    const label = this.esc(this.t('environment.refresh'));
    const cls = withLabel ? 'btn btn-sm btn-ghost' : 'btn-icon';
    return `<button type="button" class="${cls} refresh-button" data-env-refresh="${kind}"${disabled ? ' disabled' : ''} title="${label}" aria-label="${label}">`
      + this._refreshIconHtml() + (withLabel ? `<span>${label}</span>` : '') + '</button>';
  },

  // 统一进度面板。opts: {stage, pct, speedMB, downloadedBytes, totalBytes, elapsed, fileIndex, fileTotal, source, stageLabel}
  //   stage: 'downloading' → 进度条+百分比+源域名+速度+大小
  //          'connecting' / 'probing' / 'retrying' → 不定式条 + 阶段文案 + 源域名 + 计时
  //          'installing'/'working' → spinner + 阶段文案 + 源域名 + 计时
  _renderProgressPanel(opts) {
    const T = k => this.t('environment.' + k);
    const stage = opts.stage || 'working';
    const elapsed = this._formatElapsed(opts.elapsed || 0);
    const sourceHtml = opts.source ? `<span class="env-progress-source">${this.esc(opts.source)}</span>` : '';
    let bar = '', meta = '';

    if (stage === 'downloading' && opts.totalBytes != null && opts.totalBytes > 0) {
      const pct = opts.pct != null ? opts.pct : 0;
      bar = `<div class="env-progress-bar"><div style="width:${pct}%"></div></div>`;
      meta = `<span class="env-progress-pct">${pct}%</span>${sourceHtml}<span class="env-progress-meta-r">${(opts.speedMB||0).toFixed(1)} MB/s, ${this._humanBytes(opts.downloadedBytes||0)}/${this._humanBytes(opts.totalBytes||0)}</span>`;
    } else if (stage === 'downloading') {
      // 有速度但 total 未知（单连接兜底阶段）
      bar = `<div class="env-progress-bar env-progress-indeterminate"><div></div></div>`;
      meta = `<span class="env-progress-stage">${this.esc(opts.stageLabel || T('downloading'))}</span>${sourceHtml}<span class="env-progress-meta-r">${(opts.speedMB||0).toFixed(1)} MB/s, ${this._humanBytes(opts.downloadedBytes||0)}</span>`;
    } else if (stage === 'connecting' || stage === 'probing' || stage === 'retrying') {
      const fileCount = opts.fileTotal > 1 ? ` ${opts.fileIndex || 1}/${opts.fileTotal}` : '';
      const defaultLabel = stage === 'probing' ? T('stageProbing') : stage === 'retrying' ? T('stageRetrying') : `${T('connecting')}${fileCount}`;
      bar = `<div class="env-progress-bar env-progress-indeterminate"><div></div></div>`;
      meta = `<span class="env-progress-stage">${this.esc(opts.stageLabel || defaultLabel)}</span>${sourceHtml}<span class="env-progress-time">${elapsed}</span>`;
    } else {
      // installing / working
      const stageLabel = opts.stageLabel || (stage === 'installing' ? T('stageInstalling') : T('installingHint'));
      bar = `<div class="env-progress-spinner-wrap"><div class="env-install-spinner"></div><span class="env-progress-stage">${this.esc(stageLabel)}</span>${sourceHtml}</div>`;
      meta = `<span class="env-progress-time">${elapsed}</span>`;
    }
    return `<div class="env-progress-panel">${bar}<div class="env-progress-meta">${meta}</div></div>`;
  },


  // 日志渲染：按行套色（切源/RETRY/WARN 橙，ERROR/✗ 红，完成/Successfully/› source 绿），输出到 <pre class="env-log">。
  _renderLog(text) {
    if (!text) return '';
    const lines = String(text).split('\n');
    let html = '';
    for (const raw of lines) {
      if (!raw) { html += '\n'; continue; }
      let cls = '';
      if (/^(?:!\s|\[?RETRY\]?|\[?WARN\]?)/i.test(raw)) cls = 'env-log-warn';
      else if (/^(?:✗\s|X\s|\[?ERROR\]?)/i.test(raw)) cls = 'env-log-err';
      else if (/\[ERROR\]|ERROR:|Traceback|exit code|失败|\bfailed\b/i.test(raw)) cls = 'env-log-err';
      else if (/\b(?:WARN|WARNING|retry)\b|switching to|切换源|重试|警告/i.test(raw)) cls = 'env-log-warn';
      else if (/^(?:✓\s|›\s.*(?:MB\/s|KB\/s|official \(direct\)))|完成|Done|Successfully installed|安装成功|已下载|Downloaded|100%/i.test(raw)) cls = 'env-log-ok';
      html += `<span class="env-log-line${cls?' '+cls:''}">${this.esc(raw)}</span>\n`;
    }
    return `<pre class="env-log">${html}</pre>`;
  },

  // 子折叠面板（高级选项 / 下载日志共用）。open 为当前展开状态。
  _renderSubCollapse(key, label, open, innerHtml) {
    return `<div class="env-sub${open ? ' env-open' : ''}" data-env-sub="${key}">`
      + `<div class="env-sub-head" role="button" tabindex="0" aria-expanded="${open ? 'true' : 'false'}" data-env-sub-head="${key}">`
      + `<span class="env-sub-arrow" aria-hidden="true"><svg width="9" height="9" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="9 6 15 12 9 18"/></svg></span>`
      + `<span>${label}</span></div>`
      + `<div class="env-sub-body"${open ? '' : ' inert'}><div class="env-sub-body-inner">${innerHtml}</div></div>`
      + `</div>`;
  },




  // ═══════════════════════════════════════════════════════
  //  Event bindings（按槽位绑定，只有重建的槽位重绑）
  // ═══════════════════════════════════════════════════════
  _bindSlotEvents(host, slot, T) {
    this._bindRowToggle(host);
    this._bindDetailToggles(host);
    this._bindHeadActionEvents(host);
    this._bindSubToggles(host);
    host.querySelectorAll('[data-env-copy]').forEach(btn => {
      btn.addEventListener('click', () => {
        const a = window.__anima || this;
        a._envCopyLog(a[btn.dataset.envCopy] || '');
      });
    });
    const a = window.__anima || this;
    host.querySelectorAll('[data-env-refresh]').forEach(btn => {
      btn.addEventListener('click', () => { void a._envRefresh(btn.dataset.envRefresh); });
    });
    if (slot === 'overview') this._bindOverviewEvents(host);
    else if (slot === 'animaModel' || slot === 'krea2' || slot === 'moss' || slot === 'trainUse') this._bindModelGroupEvents(host);
  },

  _syncEnvRefreshButtons(host = document.getElementById('environmentPage')) {
    if (!host) return;
    host.querySelectorAll('[data-env-refresh]').forEach(btn => {
      const kind = btn.dataset.envRefresh;
      const busy = !!this._envRefreshInFlight?.[kind] || (kind === 'all' && this.environmentLoading);
      btn.classList.toggle('is-loading', busy || !!this['env' + kind + 'RefreshFeedback']);
      btn.setAttribute('aria-disabled', String(this._envRefreshBlocked(kind) || btn.disabled));
      btn.setAttribute('aria-busy', String(busy));
    });
  },

  _envRefreshBlocked(kind) {
    const pending = this._envRefreshInFlight || {};
    return !!this.environmentLoading || (kind === 'all' ? Object.values(pending).some(Boolean) : !!(pending.all || pending[kind]));
  },

  async _envRefresh(kind) {
    const method = { all: '_envRefreshAll', fa: 'faRefresh', xf: 'xfRefresh', triton: 'tritonRefresh', mossAccel: 'mossAccelRefresh' }[kind];
    if (!method || this._envRefreshBlocked(kind)) return;
    if (!this._envRefreshInFlight) this._envRefreshInFlight = {};
    this._envRefreshInFlight[kind] = true;
    this._showRefreshFeedback('env' + kind, () => this._syncEnvRefreshButtons());
    this._syncEnvRefreshButtons();
    try { await this[method](); }
    finally {
      delete this._envRefreshInFlight[kind];
      this._syncEnvRefreshButtons();
    }
  },

  // 所有展开入口共用状态同步，隐藏内容不能留在键盘焦点顺序里。
  _setEnvRowExpanded(row, open) {
    row.classList.toggle('env-open', open);
    row.querySelectorAll('[data-env-toggle], [data-env-detail]').forEach(control => {
      control.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
    this._envSetCardOpen(row.dataset.envRow, open);
    const body = row.querySelector('[data-env-body]');
    if (body) {
      body.inert = !open;
      this._animateCollapse(body, !open);
    }
  },

  // 行尾"详情"按钮：与点击行头保持一致。
  _bindDetailToggles(host) {
    const a = window.__anima || this;
    host.querySelectorAll('[data-env-detail]').forEach(btn => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.envDetail;
        const row = host.querySelector('[data-env-row="' + key + '"]');
        if (!row) return;
        const open = !row.classList.contains('env-open');
        a._setEnvRowExpanded(row, open);
      });
    });
  },

  // 行尾主按钮（安装/重装）：xf/triton 直接安装
  _bindHeadActionEvents(host) {
    const a = window.__anima || this;
    host.querySelectorAll('[data-env-action]').forEach(btn => {
      btn.addEventListener('click', () => {
        const act = btn.dataset.envAction;
        if (act === 'xf') a.xfInstall();
        else if (act === 'fa-install') a.faInstall();
        else if (act === 'triton') a.tritonInstall();
        else if (act === 'moss-accel-install') a.mossAccelInstall();
        else if (act === 'moss-accel-enable') a.mossAccelSetEnabled(true);
        else if (act === 'moss-accel-disable') a.mossAccelSetEnabled(false);
        else if (act === 'dictionary') a.tagDictionaryDataAction();
        else if (act === 'dictionary-check') a.tagDictionaryCheckUpdate(true);
        else if (act === 'dictionary-redownload') a.tagDictionaryInstall(true);
      });
    });
  },

  // 行头点击/键盘展开收起。行内 a/button/input 不触发展开（修 summary 链接误触 bug）。
  // 不重渲染：直接在现有 DOM 上做高度动画 + 类/aria 更新 + 覆盖持久化。
  _bindRowToggle(host) {
    const a = window.__anima || this;
    host.querySelectorAll('[data-env-toggle]').forEach(head => {
      const doToggle = () => {
        const row = head.parentElement;
        if (!row) return;
        const body = row.querySelector('[data-env-body]');
        if (!body) return;
        const open = !row.classList.contains('env-open');
        a._setEnvRowExpanded(row, open);
      };
      head.addEventListener('click', e => {
        if (e.target.closest('a, button, input, select, textarea')) return;
        doToggle();
      });
      head.addEventListener('keydown', e => {
        if (e.target !== head) return;
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); doToggle(); }
      });
    });
  },

  // 子折叠（高级选项 / 下载日志）
  _bindSubToggles(host) {
    const a = window.__anima || this;
    host.querySelectorAll('[data-env-sub-head]').forEach(head => {
      const key = head.dataset.envSubHead;
      const doToggle = () => {
        const wrap = head.parentElement;
        const body = wrap.querySelector('.env-sub-body');
        const open = !wrap.classList.contains('env-open');
        wrap.classList.toggle('env-open', open);
        head.setAttribute('aria-expanded', open ? 'true' : 'false');
        if (key === 'animaModelLog') a._envSetCardOpen('animaModelLog', open);
        if (body) {
          body.inert = !open;
          a._animateCollapse(body, !open);
        }
        if (open && key === 'animaModelLog') {
          const pre = wrap.querySelector('.env-log');
          if (pre) pre.scrollTop = pre.scrollHeight;
        }
      };
      head.addEventListener('click', e => {
        if (e.target.closest('a, button, input')) return;
        doToggle();
      });
      head.addEventListener('keydown', e => {
        if (e.target !== head) return;
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); doToggle(); }
      });
    });
  },

  _bindOverviewEvents(host) {
    const a = window.__anima || this;
    host.querySelectorAll('[data-env-anchor]').forEach(chip => {
      chip.addEventListener('click', () => a._envScrollTo(chip.dataset.envAnchor));
    });
    host.querySelectorAll('[data-env-toggle-all]').forEach(btn2 => {
      btn2.addEventListener('click', () => a._envToggleAll(btn2.dataset.envToggleAll === 'open'));
    });
  },

  // 全部展开/收起：作用于当前 Tab 的行（组件行 + 模型组），子折叠（高级选项/日志）不受影响。
  // 未渲染的槽位通过覆盖持久化（_envSetCardOpen），渲染时就带上目标状态。
  _envToggleAll(open) {
    const page = document.getElementById('environmentPage');
    if (!page) return;
    const tab = this.environmentTab || 'env';
    const panel = page.querySelector('[data-env-tab-panel="' + tab + '"]');
    if (!panel) return;
    panel.querySelectorAll('.env-trow[data-env-row], .env-mgroup[data-env-row]').forEach(row => {
      // 已处于目标状态的行跳过：不重播动画，也不重复写覆盖
      if (row.classList.contains('env-open') === open) return;
      this._setEnvRowExpanded(row, open);
    });
  },

  // Hero chip 点击：平滑滚动到对应区 + 短暂高亮
  _envScrollTo(anchor) {
    const el = document.getElementById('environmentPage');
    if (!el) return;
    const target = el.querySelector('[data-env-anchor-target="' + anchor + '"]');
    if (!target) return;
    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches || typeof target.animate !== 'function') return;
    target._envFlashAnim?.cancel();
    const anim = target.animate([
      { boxShadow: '0 0 0 2px color-mix(in srgb, var(--accent) 55%, transparent)' },
      { boxShadow: '0 0 0 2px transparent' },
    ], { duration: 1200, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' });
    target._envFlashAnim = anim;
    anim.onfinish = anim.oncancel = () => {
      if (target._envFlashAnim === anim) target._envFlashAnim = null;
    };
  },


};

window.composeAppMixins(window.environmentRenderMixin, {
  environmentModelsRenderMixin: window.environmentModelsRenderMixin,
  environmentComponentsRenderMixin: window.environmentComponentsRenderMixin,
  environmentDictionaryRenderMixin: window.environmentDictionaryRenderMixin,
});
