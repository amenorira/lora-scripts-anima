document.addEventListener('alpine:init', () => {
  Alpine.directive('workspace-part', (element, { expression }) => {
    const fragment = document.getElementById(`tool-part-${expression}`).content.cloneNode(true);
    if (element instanceof HTMLTemplateElement) {
      element.content.append(fragment);
      return;
    }
    const children = Array.from(fragment.children);
    Alpine.mutateDom(() => {
      element.append(fragment);
      for (const child of children) Alpine.initTree(child);
    });
  }).before('bind');

  Alpine.data('toolWorkspaceTabs', (selection, items, disabled = () => false) => ({
    get toolTabs() { return items(); },
    get activeToolTab() { return selection(); },
    get toolTabsDisabled() { return disabled(); },
    init() {
      this.layoutObserver = new ResizeObserver(() => this.syncToolTabIndicator());
      this.layoutObserver.observe(this.$el);
    },
    destroy() { this.layoutObserver.disconnect(); },
    layoutObserver: null,
    syncToolTabIndicator(bar = this.$el) {
      const indicator = bar.querySelector('.ui-tab-indicator');
      const active = bar.querySelector('[aria-selected="true"]');
      if (!indicator || !active?.offsetWidth) return;
      window.syncTabIndicator(bar, active, indicator);
    },
    moveToolTab(event) {
      const buttons = Array.from(event.currentTarget.querySelectorAll('button[role="tab"]:enabled'));
      const current = buttons.indexOf(event.target);
      if (current < 0) return;
      const last = buttons.length - 1;
      const next = {
        ArrowRight: (current + 1) % buttons.length,
        ArrowLeft: (current + last) % buttons.length,
        Home: 0,
        End: last,
      }[event.key];
      if (!Number.isInteger(next)) return;
      event.preventDefault();
      buttons[next].focus();
      if (next !== current) buttons[next].click();
    },
  }));

  Alpine.data('toolTaskLog', (view, toggle, copy = null, clear = null) => {
    let lastTask;
    let follow = true;
    return {
      get taskLog() { return view(); },
      toggleTaskLog: () => toggle(),
      copyTaskLog: copy,
      clearTaskLog: clear,
      updateLogFollow(element) {
        follow = element.scrollHeight - element.scrollTop - element.clientHeight < 24;
      },
      syncLogPosition(element, taskKey) {
        if (lastTask !== taskKey) follow = true;
        lastTask = taskKey;
        this.$nextTick(() => {
          if (follow && element.clientHeight) element.scrollTop = element.scrollHeight;
        });
      },
    };
  });

  Alpine.data('toolSplitDivider', (getWidth, setWidth, options = {}) => {
    const min = Number.isFinite(options.min) ? options.min : 30;
    const max = Number.isFinite(options.max) ? options.max : 70;
    const step = Number.isFinite(options.step) ? options.step : 2;
    const precision = options.precision ?? 0;
    let pointer = null;
    const apply = pct => {
      const clamped = Math.max(min, Math.min(max, Number(pct.toFixed(precision))));
      setWidth(clamped);
    };
    return {
      dragging: false,
      get splitWidth() { return getWidth(); },
      startSplit(event) {
        if (event.button !== 0 || this.dragging) return;
        const layout = event.currentTarget.closest('.tool-single-layout');
        if (!layout) return;
        this.dragging = true;
        pointer = { id: event.pointerId, rect: layout.getBoundingClientRect() };
        document.body.classList.add('tool-divider-dragging');
        event.currentTarget.focus?.();
        try { event.currentTarget.setPointerCapture?.(event.pointerId); } catch (_) {}
      },
      moveSplit(event) {
        if (!this.dragging || !pointer || event.pointerId !== pointer.id) return;
        const { left, width } = pointer.rect;
        if (width > 0) apply(((event.clientX - left) / width) * 100);
      },
      stopSplit() {
        if (!this.dragging) return;
        this.dragging = false;
        pointer = null;
        document.body.classList.remove('tool-divider-dragging');
      },
      keySplit(event) {
        const cur = Number(getWidth()) || 50;
        if (event.key === 'ArrowLeft') { event.preventDefault(); apply(cur - step); }
        else if (event.key === 'ArrowRight') { event.preventDefault(); apply(cur + step); }
        else if (event.key === 'Home') { event.preventDefault(); apply(min); }
        else if (event.key === 'End') { event.preventDefault(); apply(max); }
      },
      destroy() { this.stopSplit(); },
    };
  });
});
