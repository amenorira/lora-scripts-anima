/* Training section collapse, navigation and scroll tracking.
 * Composed into trainingCoreMixin with property descriptors intact.
 */
(() => {
const sectionCollapseCleanups = new WeakMap();
const sectionScrollCleanups = new WeakMap();
const TRAIN_SCROLL_STORAGE_KEY = 'anima-train-scroll-v1';

window.trainingSections = {
  // 分组折叠状态，响应式驱动 UI
  _sectionCollapsed: {},
  // 分组导航指示器（#1）：当前可见分组列表 + 滚动高亮的当前分组
  sectionNavList: [],
  activeSection: '',
  sectionNavOpen: false,
  sectionRailTop: 16,
  _sectionScrollHandler: null,
  _scrollSaveTimer: null,

  focusTrainingField(key, { highlight = true } = {}) {
    const field = this._allSections().flatMap(section => section.fields || []).find(field => field.key === key);
    const inPanel = field?.lycorisGroup && this.form.network_module === 'lycoris.kohya';
    if (inPanel && !this.lycorisModalOpen) {
      this.openLycorisConfig();
      this.$nextTick(() => this.focusTrainingField(key, { highlight }));
      return;
    }
    if (!inPanel && this.lycorisModalOpen) {
      this.closeLycorisConfig(() => this.focusTrainingField(key, { highlight }));
      return;
    }
    const root = inPanel ? '#lycorisConfigContent' : '#trainFormContent';
    const row = key === 'model_train_type'
      ? document.querySelector('.train-type-select-wrap')
      : Array.from(document.querySelectorAll(root + ' [data-field-row]'))
        .find(item => item.dataset.fieldRow === key);
    if (!row) return;
    const card = row.closest('.card[data-section]');
    if (card && this._sectionCollapsed[card.dataset.section]) {
      // Open immediately so measuring and focusing a nested field is reliable;
      // the subsequent scroll provides the spatial transition.
      sectionCollapseCleanups.get(card.querySelector('.card-body'))?.();
      this._sectionCollapsed[card.dataset.section] = false;
      localStorage.setItem('anima-section-collapsed-' + card.dataset.section, '0');
      this.sectionNavList = this.sectionNavList.map(section => section.key === card.dataset.section
        ? { ...section, collapsed: false } : section);
    }
    this.$nextTick(() => {
      if (!row.isConnected || !row.getClientRects().length) return;
      const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
      row.scrollIntoView({ block: 'center', behavior: reduced ? 'instant' : 'smooth' });
      const input = row.querySelector('input:not([type="hidden"]):not(:disabled), textarea:not(:disabled), .anima-select-trigger:not(:disabled)');
      if (input) input.focus({ preventScroll: true });
      else { row.tabIndex = -1; row.focus({ preventScroll: true }); }
      document.querySelectorAll('.field-located').forEach(item => item.classList.remove('field-located'));
      if (highlight && !reduced) {
        row.classList.add('field-located');
        row.addEventListener('animationend', () => row.classList.remove('field-located'), { once: true });
      }
    });
  },

  focusStepEstimate({ highlight = true } = {}) {
    if (this.lycorisModalOpen) {
      this.closeLycorisConfig(() => this.focusStepEstimate({ highlight }));
      return;
    }
    const panel = document.querySelector('#trainFormContent .step-estimate-panel');
    if (!panel) return;
    const card = panel.closest('.card[data-section]');
    if (card && this._sectionCollapsed[card.dataset.section]) {
      sectionCollapseCleanups.get(card.querySelector('.card-body'))?.();
      this._sectionCollapsed[card.dataset.section] = false;
      localStorage.setItem('anima-section-collapsed-' + card.dataset.section, '0');
      this.sectionNavList = this.sectionNavList.map(section => section.key === card.dataset.section
        ? { ...section, collapsed: false } : section);
    }
    this.$nextTick(() => {
      if (!panel.isConnected || !panel.getClientRects().length) return;
      const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
      (card || panel).scrollIntoView({ block: 'start', behavior: reduced ? 'instant' : 'smooth' });
      panel.tabIndex = -1;
      panel.focus({ preventScroll: true });
      document.querySelectorAll('.step-estimate-located').forEach(item => item.classList.remove('step-estimate-located'));
      if (highlight && !reduced) {
        void panel.offsetWidth;
        panel.classList.add('step-estimate-located');
        panel.addEventListener('animationend', () => panel.classList.remove('step-estimate-located'), { once: true });
      }
    });
  },

  get activeSectionIndex() {
    const idx = this.sectionNavList.findIndex(s => s.key === this.activeSection);
    return idx < 0 ? 0 : idx;
  },

  // ── Section collapse state ──
  _initCollapseState(sections) {
    if (!this._sectionCollapsed) this._sectionCollapsed = {};
    sections.forEach(s => {
      if (this._sectionCollapsed[s.key] === undefined) {
        this._sectionCollapsed[s.key] = localStorage.getItem('anima-section-collapsed-' + s.key) === '1';
      }
    });
  },

  toggleSection(key) {
    const willCollapse = !this._sectionCollapsed[key];
    this._sectionCollapsed[key] = willCollapse;
    localStorage.setItem('anima-section-collapsed-' + key, willCollapse ? '1' : '0');
    // 同步导航指示器的折叠状态
    this.sectionNavList = this.sectionNavList.map(s => s.key === key ? { ...s, collapsed: willCollapse } : s);
    const card = document.querySelector(`#trainFormContent .card[data-section="${this.escapeAttr(key)}"]`);
    const body = card && card.querySelector('.card-body');
    if (body) this._animateCollapse(body, willCollapse, { fade: false });
  },

  _animateCollapse(body, collapsing, { fade = true } = {}) {
    const { style } = body;
    const previous = sectionCollapseCleanups.get(body);
    const rendered = previous ? getComputedStyle(body) : null;
    const height = `${body.scrollHeight}px`;
    const maxHeight = rendered?.maxHeight ?? (collapsing ? height : '0px');
    const opacity = rendered?.opacity ?? (collapsing ? '1' : '0');
    previous?.();
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;

    // Freeze the rendered values before retargeting an interrupted transition.
    style.transition = 'none';
    style.overflow = 'hidden';
    style.maxHeight = maxHeight === 'none' ? height : maxHeight;
    if (fade) style.opacity = opacity;
    void body.offsetHeight;
    style.transition = '';
    style.maxHeight = collapsing ? '0px' : height;
    if (fade) style.opacity = collapsing ? '0' : '1';

    const cleanup = () => {
      if (sectionCollapseCleanups.get(body) !== cleanup) return;
      sectionCollapseCleanups.delete(body);
      style.maxHeight = '';
      if (fade) style.opacity = '';
      style.overflow = '';
    };
    sectionCollapseCleanups.set(body, cleanup);
    const transitions = (body.getAnimations?.() || []).filter(animation =>
      animation.transitionProperty === 'max-height' || animation.transitionProperty === 'opacity');
    Promise.allSettled(transitions.map(transition => transition.finished)).then(cleanup);
  },

  // ── 分组导航指示器（#1）──
  // 构建可见分组列表（含颜色 + 标题），供右侧面板点击跳转与当前分组高亮。
  buildSectionNav() {
    const sections = this._allSections();
    const SECTION_COLORS = {
      model: 'var(--section-model)', network: 'var(--section-network)',
      training: 'var(--section-training)', optimizer: 'var(--section-optimizer)',
      regularization: 'var(--section-regularization)', performance: 'var(--section-performance)',
      save: 'var(--section-save)', caption: 'var(--section-caption)',
      preview: 'var(--section-preview)', misc: 'var(--section-caption)',
    };
    const nextNav = sections.map(s => ({
      key: s.key,
      title: this.t(s.titleKey) || s.titleKey,
      color: SECTION_COLORS[s.key] || 'var(--section-caption)',
      collapsed: !!this._sectionCollapsed[s.key],
    }));
    const unchanged = Array.isArray(this.sectionNavList)
      && this.sectionNavList.length === nextNav.length
      && nextNav.every((item, i) => {
        const prev = this.sectionNavList[i];
        return prev && prev.key === item.key && prev.title === item.title
          && prev.color === item.color && prev.collapsed === item.collapsed;
      });
    if (!unchanged) this.sectionNavList = nextNav;
    // Estimate exact vertical center synchronously (each segment is 32px + 12px padding)
    // so the rail never flashes at top:16px before jumping to the middle on $nextTick.
    if (typeof window !== 'undefined' && Number.isFinite(window.innerHeight) && nextNav.length) {
      const estimatedHeight = nextNav.length * 32 + 12;
      this.sectionRailTop = Math.max(16, Math.floor((window.innerHeight - estimatedHeight) / 2));
    }
    // 默认激活第一个分组；训练类型重建后若旧分组不存在，回退到第一个
    if (this.sectionNavList.length && !this.sectionNavList.some(s => s.key === this.activeSection)) {
      this.activeSection = this.sectionNavList[0].key;
    }
    this.sectionNavOpen = false;
    this._bindSectionScroll();
    this.$nextTick(() => this.positionSectionRail());
  },

  // Position without transforming the text layer; snap to whole CSS pixels.
  positionSectionRail() {
    const rail = document.querySelector('.train-rail');
    if (!rail || !rail.offsetHeight) return;
    this.sectionRailTop = Math.max(16, Math.floor((window.innerHeight - rail.offsetHeight) / 2));
  },

  // 绑定主内容区滚动监听，更新当前可见分组（节流）
  _bindSectionScroll() {
    if (this._sectionScrollHandler) return; // 已绑定
    const self = this;
    let ticking = false;
    const handler = () => {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(() => {
        ticking = false;
        if (self._sectionScrollHandler !== handler) return;
        self._updateActiveSection();
        self._scheduleSaveTrainingScrollPosition();
      });
    };
    this._sectionScrollHandler = handler;
    const scroller = document.querySelector('.main-content');
    if (scroller) scroller.addEventListener('scroll', this._sectionScrollHandler, { passive: true });
    // 初次定位
    this._updateActiveSection();
  },

  _clearScheduledScrollSave() {
    if (this._scrollSaveTimer !== null && this._scrollSaveTimer !== undefined) {
      if (typeof clearTimeout === 'function') clearTimeout(this._scrollSaveTimer);
      this._scrollSaveTimer = null;
    }
  },

  _scheduleSaveTrainingScrollPosition(routeOverride) {
    this._clearScheduledScrollSave();
    if (typeof setTimeout !== 'function') {
      this._saveTrainingScrollPosition(routeOverride);
      return;
    }
    this._scrollSaveTimer = setTimeout(() => {
      this._scrollSaveTimer = null;
      this._saveTrainingScrollPosition(routeOverride);
    }, 180);
  },

  // 离开训练页时解绑滚动监听，避免泄漏
  stopSectionScroll() {
    this.sectionNavOpen = false;
    this._clearScheduledScrollSave();
    this._cancelSectionScroll();
    if (this._sectionScrollHandler) {
      const scroller = document.querySelector('.main-content');
      if (scroller) scroller.removeEventListener('scroll', this._sectionScrollHandler);
      this._sectionScrollHandler = null;
    }
  },

  _captureTrainingScrollAnchor(scroller) {
    const root = document.getElementById('trainFormContent');
    if (!root || !scroller) return null;
    const scrollerTop = scroller.getBoundingClientRect().top;
    for (const node of root.querySelectorAll('[data-field-row], .step-estimate-panel, .card-header')) {
      if (node.closest('.field-hidden') || !node.getClientRects().length) continue;
      if (node.closest('.card-collapsed') && !node.matches('.card-header')) continue;
      const rect = node.getBoundingClientRect();
      if (rect.height <= 0 || rect.bottom <= scrollerTop + 8) continue;
      const offset = Math.round(rect.top - scrollerTop);
      if (node.dataset.fieldRow) return { type: 'field', key: node.dataset.fieldRow, offset };
      if (node.classList.contains('step-estimate-panel')) return { type: 'panel', key: 'step-estimate', offset };
      const section = node.closest('.card[data-section]')?.dataset.section;
      if (section) return { type: 'section', key: section, offset };
    }
    return null;
  },

  _resolveTrainingScrollAnchor(anchor) {
    if (!anchor || typeof anchor !== 'object') return null;
    const root = document.getElementById('trainFormContent');
    if (!root) return null;
    let node = null;
    if (anchor.type === 'field' && anchor.key) {
      node = Array.from(root.querySelectorAll('[data-field-row]')).find(item => item.dataset.fieldRow === anchor.key) || null;
    } else if (anchor.type === 'panel' && anchor.key === 'step-estimate') {
      node = root.querySelector('.step-estimate-panel');
    } else if (anchor.type === 'section' && anchor.key) {
      const card = Array.from(root.querySelectorAll('.card[data-section]')).find(item => item.dataset.section === anchor.key);
      node = card ? card.querySelector('.card-header') : null;
    }
    if (!node || !node.isConnected || node.closest('.field-hidden') || !node.getClientRects().length) return null;
    if (node.closest('.card-collapsed') && !node.matches('.card-header')) return null;
    return node;
  },

  _saveTrainingScrollPosition(routeOverride) {
    this._clearScheduledScrollSave();
    const route = routeOverride || this._trainFormMountedRoute || this.currentRoute;
    if (!route || !route.startsWith('train-')) return;
    const scroller = document.getElementById('mainContent') || document.querySelector('.main-content');
    if (!scroller) return;
    const trainType = this._activeTrainType || this.form?.model_train_type || '';
    const scrollTop = Math.max(0, Math.round(scroller.scrollTop));
    const anchor = scrollTop > 0 ? this._captureTrainingScrollAnchor(scroller) : null;
    try {
      sessionStorage.setItem(TRAIN_SCROLL_STORAGE_KEY, JSON.stringify({ route, trainType, scrollTop, anchor }));
    } catch (_) {}
  },

  _restoreTrainingScrollPosition(route, trainType) {
    if (this._routeScrollPositions && this._routeScrollPositions[route] !== undefined) return;
    let saved = null;
    try {
      saved = JSON.parse(sessionStorage.getItem(TRAIN_SCROLL_STORAGE_KEY) || 'null');
    } catch (_) {}
    if (!saved || saved.route !== route || saved.trainType !== trainType
        || !Number.isFinite(saved.scrollTop) || saved.scrollTop <= 0) return;
    const apply = () => {
      if (this.currentRoute !== route || this._trainFormMountedRoute !== route) return false;
      const scroller = document.getElementById('mainContent') || document.querySelector('.main-content');
      const formRoot = document.getElementById('trainFormContent');
      if (!scroller) return false;
      // Wait until the training route itself is unhidden and laid out; while still
      // hidden, scroller.scrollHeight reflects the outgoing page instead.
      if (formRoot && formRoot.offsetHeight === 0) return false;
      if (scroller.scrollHeight <= scroller.clientHeight && scroller.clientHeight > 0) return false;
      let targetTop = saved.scrollTop;
      const anchorEl = this._resolveTrainingScrollAnchor(saved.anchor);
      if (anchorEl && Number.isFinite(saved.anchor?.offset)) {
        targetTop = scroller.scrollTop + Math.round(anchorEl.getBoundingClientRect().top - scroller.getBoundingClientRect().top - saved.anchor.offset);
      }
      scroller.scrollTop = Math.min(Math.max(0, scroller.scrollHeight - scroller.clientHeight), Math.max(0, targetTop));
      if (this._routeScrollPositions) this._routeScrollPositions[route] = scroller.scrollTop;
      this._updateActiveSection();
      this.positionSectionRail();
      return true;
    };
    if (!apply()) {
      const retry = () => { if (!apply()) this.$nextTick?.(() => { apply(); }); };
      if (typeof queueMicrotask === 'function') queueMicrotask(retry);
      else this.$nextTick?.(() => { apply(); });
    }
  },

  _updateActiveSection() {
    const scroller = document.querySelector('.main-content');
    if (!scroller) return;
    const formRoot = typeof document.getElementById === 'function' ? document.getElementById('trainFormContent') : null;
    if (formRoot && formRoot.offsetHeight === 0) return;
    // 竖向导轨不占表单横向空间；分组标题越过顶部 24px 即视为当前。
    const offset = 24;
    const cards = document.querySelectorAll('#trainFormContent .card[data-section]');
    // A short final section cannot reach the top threshold once scrolling is
    // clamped at the end. Treat the scrollable form's bottom as that section.
    const scrollRange = scroller.scrollHeight - scroller.clientHeight;
    if (cards.length && scrollRange > 1 && scrollRange - scroller.scrollTop <= 2) {
      this.activeSection = cards[cards.length - 1].getAttribute('data-section');
      return;
    }
    const scrollerTop = scroller.getBoundingClientRect().top;
    let current = '';
    cards.forEach(card => {
      const rect = card.getBoundingClientRect();
      // 标题顶部越过偏移线 → 该分组为当前；取最后一个满足条件的
      if (rect.top - scrollerTop <= offset) {
        current = card.getAttribute('data-section');
      }
    });
    if (!current && cards.length) current = cards[0].getAttribute('data-section');
    if (current && current !== this.activeSection) this.activeSection = current;
  },

  // 竖向导轨：鼠标离开关闭；键盘焦点由 focusout 单独处理
  sectionRailLeave() {
    const rail = document.querySelector('.train-rail');
    const focused = document.activeElement;
    if (rail && focused && rail.contains(focused) && focused.matches(':focus-visible')) return;
    this.sectionNavOpen = false;
  },

  sectionRailFocusOut(event) {
    if (event && event.currentTarget && event.currentTarget.contains(event.relatedTarget)) return;
    this.sectionNavOpen = false;
  },

  // 竖向导轨分段之间的键盘移动
  focusAdjacentSectionSegment(event, delta) {
    const track = event && event.currentTarget ? event.currentTarget.closest('.train-rail-track') : null;
    if (!track) return;
    const buttons = Array.from(track.querySelectorAll('.train-rail-segment'));
    if (!buttons.length) return;
    const current = buttons.indexOf(event.currentTarget);
    const next = buttons[(current + delta + buttons.length) % buttons.length];
    if (next) next.focus();
  },

  focusSectionSegmentEdge(event, edge) {
    const track = event && event.currentTarget ? event.currentTarget.closest('.train-rail-track') : null;
    if (!track) return;
    const buttons = Array.from(track.querySelectorAll('.train-rail-segment'));
    if (!buttons.length) return;
    const next = edge === 'last' ? buttons[buttons.length - 1] : buttons[0];
    if (next) next.focus();
  },

  _cancelSectionScroll(scroller = document.querySelector('.main-content')) {
    sectionScrollCleanups.get(scroller)?.();
  },

  // 点击导航项 → 短时滚动到对应分组顶部，手动操作立即接管。
  scrollToSection(key) {
    const card = document.querySelector(`#trainFormContent .card[data-section="${this.escapeAttr(key)}"]`);
    const scroller = document.querySelector('.main-content');
    if (!card || !scroller) return;
    this._cancelSectionScroll(scroller);
    // 若分组已收起，先展开（否则跳过去看不到内容）
    if (this._sectionCollapsed[key]) this.toggleSection(key);
    const target = card.getBoundingClientRect().top - scroller.getBoundingClientRect().top + scroller.scrollTop - 16;
    const top = Math.min(Math.max(0, scroller.scrollHeight - scroller.clientHeight), Math.max(0, target));
    // A no-op scroll emits no event. Select directly only in that case;
    // otherwise the scroll observer owns highlighting throughout the motion.
    if (Math.abs(scroller.scrollTop - top) <= 1) {
      this.activeSection = key;
      return;
    }
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduceMotion) {
      scroller.scrollTop = top;
      this.activeSection = key;
      return;
    }

    // Bound long jumps and use a quadratic ease-out to avoid a lingering tail.
    const start = scroller.scrollTop;
    const distance = top - start;
    const duration = Math.min(260, 140 + Math.abs(distance) * 0.035);
    const startedAt = performance.now();
    const inputs = ['wheel', 'touchstart', 'pointerdown', 'keydown'];
    let frame;
    const cancel = () => {
      cancelAnimationFrame(frame);
      inputs.forEach(type => scroller.removeEventListener(type, cancel));
      sectionScrollCleanups.delete(scroller);
    };
    const tick = now => {
      const progress = Math.min(1, (now - startedAt) / duration);
      scroller.scrollTop = start + distance * progress * (2 - progress);
      if (progress < 1) frame = requestAnimationFrame(tick);
      else cancel();
    };
    sectionScrollCleanups.set(scroller, cancel);
    inputs.forEach(type => scroller.addEventListener(type, cancel, { passive: true }));
    frame = requestAnimationFrame(tick);
  },
};
})();
