/* Conditional field visibility, layout motion and read-only state.
 * Composed into trainingCoreMixin with property descriptors intact.
 */
(() => {
let _showIfKeysCache = null;
let _lycorisShowIfKeysCache = null;

function parseNumericLiteral(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value !== 'string') return null;
  const text = value.trim();
  if (!text) return null;
  const numeric = Number(text);
  return Number.isFinite(numeric) ? numeric : null;
}

function showIfValuesEqual(actual, expected) {
  if (String(actual) === String(expected)) return true;
  const expectedNum = parseNumericLiteral(expected);
  if (expectedNum !== null) {
    const actualNum = parseNumericLiteral(actual);
    if (actualNum !== null && actualNum === expectedNum) return true;
  }
  return false;
}

window.trainingConditions = {
  _conditionalMotionQueue: null,
  _conditionalMotionTimer: null,
  _conditionalMotionEpoch: 0,
  _readonlyDomFrame: null,
  _allShowIfKeys() {
    const trainType = this.form?.model_train_type || 'anima-lora';
    const sectionsRef = window.TRAIN_SECTIONS;
    const cached = _showIfKeysCache;
    if (cached && cached.sectionsRef === sectionsRef && cached.trainType === trainType) {
      return cached.keys;
    }
    const keys = new Set();
    this._allSections().forEach(s => s.fields.forEach(f => {
      if (f.showIf) {
        if (Array.isArray(f.showIf)) {
          f.showIf.forEach(c => keys.add(c.key));
        } else {
          keys.add(f.showIf.key);
        }
      }
      if (f.showIfAny) {
        // OR-of-ANDs: list[list[dict]] — 收集每个内层 AND 组里的所有 key
        f.showIfAny.forEach(group => group.forEach(c => keys.add(c.key)));
      }
    }));
    const list = [...keys];
    if (sectionsRef) _showIfKeysCache = { sectionsRef, trainType, keys: list };
    return list;
  },

  // Evaluate a condition dict or AND-array (shared by showIf / defaultRules / locks)
  _evalShowIfCond(c, state = this.form) {
    if (!c) return true;
    if (Array.isArray(c)) {
      return c.every(item => this._evalShowIfCond(item, state));
    }
    const pv = state ? state[c.key] : undefined;
    if (c.eq !== undefined) {
      if (c.eq === '' && (pv === null || pv === undefined || (typeof pv === 'string' && pv.trim() === ''))) return true;
      if (showIfValuesEqual(pv, c.eq)) return true;
      if (c.or && Array.isArray(c.or)) return c.or.some(v => showIfValuesEqual(pv, v));
      return false;
    }
    if (c.neq !== undefined) {
      const isBlank = pv === null || pv === undefined || (typeof pv === 'string' && pv.trim() === '');
      const effective = isBlank && c.key === 'max_grad_norm' ? 1 : pv;
      if (effective === null || effective === undefined || (typeof effective === 'string' && effective.trim() === '')) return false;
      return !showIfValuesEqual(effective, c.neq);
    }
    if (c.gt !== undefined) {
      if (pv === null || pv === undefined || pv === '' || typeof pv === 'boolean') return false;
      const num = parseNumericLiteral(pv);
      const target = parseNumericLiteral(c.gt);
      return num !== null && target !== null && num > target;
    }
    return true;
  },

  _fieldShowIfMet(f, state = this.form) {
    if (!f) return true;
    const sf = f.showIf;
    if (sf) {
      return Array.isArray(sf)
        ? sf.every(c => this._evalShowIfCond(c, state))
        : this._evalShowIfCond(sf, state);
    }
    if (f.showIfAny) {
      return f.showIfAny.some(group => group.every(c => this._evalShowIfCond(c, state)));
    }
    return true;
  },
  // 条件由 renderField 静态生成。按面板索引依赖，显隐仍在每次访问时用当前表单求值。
  _indexConditionalRows(container) {
    const all = [], byKey = new Map();
    container.querySelectorAll('[data-show-if-all],[data-show-if-any],[data-show-if-key]').forEach(row => {
      const item = { row, groups: null };
      all.push(item);
      try {
        let groups;
        const allAttr = row.getAttribute('data-show-if-all');
        const anyAttr = row.getAttribute('data-show-if-any');
        if (allAttr !== null) {
          groups = [JSON.parse(allAttr)];
        } else if (anyAttr !== null) {
          groups = JSON.parse(anyAttr);
        } else {
          const condition = { key: row.getAttribute('data-show-if-key') };
          const eqVal = row.getAttribute('data-show-if-eq');
          const neqVal = row.getAttribute('data-show-if-neq');
          const gtVal = row.getAttribute('data-show-if-gt');
          if (eqVal !== null) {
            condition.eq = eqVal;
            condition.or = (row.getAttribute('data-show-if-or') || '').split(',').filter(Boolean);
          } else if (neqVal !== null) {
            condition.neq = neqVal;
          } else if (gtVal !== null) {
            condition.gt = gtVal;
          }
          groups = [[condition]];
        }
        // 同一个父字段可出现在多个 OR 分支，每行只触发一次，并保留原来的 DOM 顺序。
        const keys = new Set(groups.flatMap(group => group.map(c => c.key)));
        item.groups = groups;
        for (const key of keys) {
          if (!byKey.has(key)) byKey.set(key, []);
          byKey.get(key).push(item);
        }
      } catch {
        // 无效条件仅在全量同步时保留渲染阶段的状态。
      }
    });
    return { all, byKey };
  },

  _visitConditionalRows(parentKey, visit) {
    const form = this._trainTypePanel?.isConnected ? this._trainTypePanel : document.getElementById('trainFormContent');
    for (const container of [form, document.getElementById('lycorisConfigContent')]) {
      if (!container) continue;
      const index = container._conditionalRows ||= this._indexConditionalRows(container);
      const rows = parentKey === null ? index.all : index.byKey.get(parentKey) || [];
      for (const { row, groups } of rows) {
        let match;
        try {
          match = groups?.some(group => group.every(c => this._evalShowIfCond(c)));
        } catch {
          if (parentKey !== null) continue;
        }
        if (match === undefined) match = !row.classList.contains('field-hidden');
        visit(row, match);
      }
    }
  },

  // 初始化只同步状态；动画与 TOML 生成由调用方控制。
  _syncAllConditionalFields() {
    this._visitConditionalRows(null, (row, match) => {
      row._conditionalTargetVisible = match;
      this._setConditionalState(row, match);
    });
  },

  _hasUnmountedLycorisShowIfChild(parentKey) {
    if (!parentKey || this.form?.network_module !== 'lycoris.kohya') return false;
    const lycorisRoot = typeof document !== 'undefined' ? document.getElementById?.('lycorisConfigContent') : null;
    if (lycorisRoot?.firstElementChild) return false;
    if (typeof this._lycorisPanelFields !== 'function') return false;
    const trainType = this.form?.model_train_type || 'anima-lora';
    const sectionsRef = window.TRAIN_SECTIONS;
    let cached = _lycorisShowIfKeysCache;
    if (!cached || cached.sectionsRef !== sectionsRef || cached.trainType !== trainType) {
      const keys = new Set();
      this._lycorisPanelFields().forEach(f => {
        if (f.showIf) {
          if (Array.isArray(f.showIf)) f.showIf.forEach(c => keys.add(c.key));
          else keys.add(f.showIf.key);
        }
        if (f.showIfAny) {
          f.showIfAny.forEach(group => group.forEach(c => keys.add(c.key)));
        }
      });
      cached = { sectionsRef, trainType, keys };
      if (sectionsRef) _lycorisShowIfKeysCache = cached;
    }
    return cached.keys.has(parentKey);
  },

  showConditionalFields(parentKey, options) {
    const toAnimate = [];
    this._visitConditionalRows(parentKey, (row, match) => {
      this._toggleFieldRow(row, match, toAnimate);
    });
    if (toAnimate.length) {
      this._queueConditionalMotion(toAnimate);
    }
    if (!options?.skipToml && (toAnimate.length || this._hasUnmountedLycorisShowIfChild(parentKey))) {
      this.updateToml();
    }
  },

  // 只记录最终目标；同一轮 Alpine watcher 产生的多项变化会合并为一次布局切换。
  _toggleFieldRow(row, match, toAnimate) {
    const targetVisible = row._conditionalTargetVisible;
    const currentlyVisible = !row.classList.contains('field-hidden') && !row.classList.contains('field-motion-exit');
    if (targetVisible === match) return;
    if (targetVisible === undefined && currentlyVisible === match) return;
    row._conditionalTargetVisible = match;
    toAnimate.push({ row, match });
  },

  _queueConditionalMotion(items) {
    if (!(this._conditionalMotionQueue instanceof Map)) this._conditionalMotionQueue = new Map();
    items.forEach(item => this._conditionalMotionQueue.set(item.row, item.match));
    if (this._conditionalMotionTimer) return;

    const epoch = this._conditionalMotionEpoch;
    this._conditionalMotionTimer = setTimeout(() => {
      this._conditionalMotionTimer = null;
      if (epoch !== this._conditionalMotionEpoch) return;
      const queue = this._conditionalMotionQueue;
      this._conditionalMotionQueue = null;
      if (!queue) return;
      const changes = [];
      queue.forEach((match, row) => {
        if (row && row.isConnected) changes.push({ row, match });
      });
      this._runConditionalMotion(changes, epoch);
    }, 0);
  },

  _runConditionalMotion(changes, epoch) {
    if (!changes.length || epoch !== this._conditionalMotionEpoch) return;
    const container = document.getElementById('trainFormContent');
    if (!container) return;

    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const canAnimate = !reduceMotion && typeof Element !== 'undefined'
      && Element.prototype && typeof Element.prototype.animate === 'function';
    if (!canAnimate) {
      changes.forEach(item => this._setConditionalState(item.row, item.match));
      return;
    }

    const changedRows = new Set(changes.map(item => item.row));
    const primary = [];
    const deferredByPrimary = new Map();

    changes.forEach(item => {
      const row = item.row;
      const exitingAncestor = row.parentElement && row.parentElement.closest('.field-motion-exit');
      if (exitingAncestor && !changedRows.has(exitingAncestor)) {
        this._deferConditionalChange(exitingAncestor, row, item.match);
        return;
      }

      const hiddenAncestor = row.parentElement
        && row.parentElement.closest('.field-hidden, .card-collapsed');
      if (hiddenAncestor && !changedRows.has(hiddenAncestor)) {
        this._setConditionalState(row, item.match);
        return;
      }

      let owner = null;
      let parent = row.parentElement;
      while (parent && parent !== container) {
        if (changedRows.has(parent)) owner = parent;
        parent = parent.parentElement;
      }
      if (owner) {
        if (!deferredByPrimary.has(owner)) deferredByPrimary.set(owner, []);
        deferredByPrimary.get(owner).push(item);
      } else {
        primary.push(item);
      }
    });

    deferredByPrimary.forEach((items, owner) => {
      items.forEach(item => this._deferConditionalChange(owner, item.row, item.match));
    });
    if (!primary.length) return;

    const layoutParents = new Set();
    primary.forEach(item => {
      if (item.row.parentElement) layoutParents.add(item.row.parentElement);
      const card = item.row.closest('.card');
      if (card && card.parentElement) layoutParents.add(card.parentElement);
      this._cancelConditionalVisibilityAnimation(item.row);
    });

    const before = this._captureConditionalLayout(layoutParents, true);
    const entering = new Set();
    const exiting = new Set();

    primary.forEach(item => {
      const row = item.row;
      if (item.match) {
        this._restoreConditionalExit(row);
        row.classList.remove('field-hidden');
        row.setAttribute('aria-hidden', 'false');
        this._applyConditionalDeferredChanges(row);
        entering.add(row);
        return;
      }

      if (row.classList.contains('field-hidden')) {
        this._setConditionalState(row, false);
        this._applyConditionalDeferredChanges(row);
        return;
      }
      const rect = before.get(row) || row.getBoundingClientRect();
      this._prepareConditionalExit(row, rect);
      exiting.add(row);
    });

    const after = this._captureConditionalLayout(layoutParents, false);
    const easing = getComputedStyle(container).getPropertyValue('--ease-disclosure').trim();
    this._playConditionalFlip(before, after, entering, easing);
    this._animateConditionalEntries(entering, easing);
    this._animateConditionalExits(exiting, epoch, easing);
  },

  _captureConditionalLayout(parents, cancelExisting) {
    const layout = new Map();
    parents.forEach(parent => {
      if (!parent || !parent.isConnected) return;
      Array.from(parent.children).forEach(element => {
        if (cancelExisting && element._conditionalLayoutAnimation) {
          clearTimeout(element._conditionalLayoutTimer);
          element._conditionalLayoutTimer = null;
          element._conditionalLayoutAnimation.cancel();
          element._conditionalLayoutAnimation = null;
          element.classList.remove('field-motion-moving');
        }
        if (element.classList.contains('field-hidden') || element.classList.contains('field-motion-exit')) return;
        const style = getComputedStyle(element);
        if (style.display === 'none' || style.visibility === 'hidden' || style.position === 'fixed') return;
        const rect = element.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        layout.set(element, {
          top: rect.top,
          left: rect.left,
          right: rect.right,
          bottom: rect.bottom,
        });
      });
    });
    return layout;
  },

  _playConditionalFlip(before, after, entering, easing) {
    const scroller = document.getElementById('mainContent');
    const viewport = scroller ? scroller.getBoundingClientRect() : { top: 0, bottom: window.innerHeight };
    let animationCount = 0;
    after.forEach((nextRect, element) => {
      const prevRect = before.get(element);
      if (!prevRect || entering.has(element) || animationCount >= 36) return;
      const dx = prevRect.left - nextRect.left;
      const dy = prevRect.top - nextRect.top;
      if (Math.abs(dx) < 0.75 && Math.abs(dy) < 0.75) return;
      const inView = nextRect.bottom >= viewport.top - 140 && nextRect.top <= viewport.bottom + 140;
      const wasInView = prevRect.bottom >= viewport.top - 140 && prevRect.top <= viewport.bottom + 140;
      if (!inView && !wasInView) return;
      if (getComputedStyle(element).transform !== 'none') return;

      if (element._conditionalLayoutAnimation) element._conditionalLayoutAnimation.cancel();
      element.classList.add('field-motion-moving');
      const animation = element.animate([
        { transform: `translate3d(${dx}px, ${dy}px, 0)` },
        { transform: 'translate3d(0, 0, 0)' },
      ], {
        duration: 190,
        easing,
      });
      element._conditionalLayoutAnimation = animation;
      animationCount += 1;
      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        clearTimeout(element._conditionalLayoutTimer);
        element._conditionalLayoutTimer = null;
        if (element._conditionalLayoutAnimation === animation) {
          element._conditionalLayoutAnimation = null;
          animation.cancel();
          element.classList.remove('field-motion-moving');
        }
      };
      element._conditionalLayoutTimer = setTimeout(finish, 260);
      animation.finished.then(finish).catch(() => {});
    });
  },

  _animateConditionalEntries(rows, easing) {
    rows.forEach(row => {
      if (!row.isConnected || row._conditionalTargetVisible !== true) return;
      row.classList.add('field-motion-entering');
      const animation = row.animate([
        { opacity: 0, transform: 'translate3d(0, -6px, 0)' },
        { opacity: 1, transform: 'translate3d(0, 0, 0)' },
      ], {
        duration: 180,
        easing,
      });
      row._conditionalVisibilityAnimation = animation;
      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        clearTimeout(row._conditionalVisibilityTimer);
        row._conditionalVisibilityTimer = null;
        if (row._conditionalVisibilityAnimation === animation) {
          row._conditionalVisibilityAnimation = null;
          animation.cancel();
          row.classList.remove('field-motion-entering');
        }
      };
      row._conditionalVisibilityTimer = setTimeout(finish, 240);
      animation.finished.then(finish).catch(() => {});
    });
  },

  _animateConditionalExits(rows, epoch, easing) {
    rows.forEach(row => {
      if (!row.isConnected || row._conditionalTargetVisible !== false) return;
      const animation = row.animate([
        { opacity: 1, transform: 'translate3d(0, 0, 0)' },
        { opacity: 0, transform: 'translate3d(0, -4px, 0)' },
      ], {
        duration: 180,
        easing,
        fill: 'forwards',
      });
      row._conditionalVisibilityAnimation = animation;
      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        clearTimeout(row._conditionalVisibilityTimer);
        row._conditionalVisibilityTimer = null;
        if (row._conditionalVisibilityAnimation !== animation) return;
        row._conditionalVisibilityAnimation = null;
        if (epoch !== this._conditionalMotionEpoch || !row.isConnected) {
          animation.cancel();
          this._restoreConditionalExit(row);
          return;
        }
        if (row._conditionalTargetVisible === false) {
          row.classList.add('field-hidden');
          row.setAttribute('aria-hidden', 'true');
          animation.cancel();
          this._applyConditionalDeferredChanges(row);
          this._restoreConditionalExit(row);
        } else {
          animation.cancel();
          this._restoreConditionalExit(row);
          row.classList.remove('field-hidden');
          row.setAttribute('aria-hidden', 'false');
          this._applyConditionalDeferredChanges(row);
        }
      };
      row._conditionalVisibilityTimer = setTimeout(finish, 240);
      animation.finished.then(finish).catch(() => {});
    });
  },

  _prepareConditionalExit(row, rect) {
    this._restoreConditionalExit(row);
    const properties = [
      'position', 'top', 'left', 'width', 'height', 'minHeight', 'maxHeight',
      'margin', 'overflow', 'opacity', 'transform', 'transformOrigin', 'transition',
      'visibility', 'pointerEvents', 'zIndex', 'boxSizing', 'backgroundColor',
      'contain', 'willChange',
    ];
    const inline = {};
    properties.forEach(property => { inline[property] = row.style[property]; });
    row._conditionalExitInline = inline;
    row.classList.remove('field-hidden', 'field-motion-entering');
    row.classList.add('field-motion-exit');
    row.setAttribute('aria-hidden', 'true');
    row.style.position = 'fixed';
    row.style.top = `${rect.top}px`;
    row.style.left = `${rect.left}px`;
    row.style.width = `${Math.max(0, rect.right - rect.left)}px`;
    row.style.height = `${Math.max(0, rect.bottom - rect.top)}px`;
    row.style.minHeight = '0';
    row.style.maxHeight = `${Math.max(0, rect.bottom - rect.top)}px`;
    row.style.margin = '0';
    row.style.overflow = 'hidden';
    row.style.opacity = '1';
    row.style.transform = 'translate3d(0, 0, 0)';
    row.style.transformOrigin = 'top left';
    row.style.transition = 'none';
    row.style.visibility = 'visible';
    row.style.pointerEvents = 'none';
    row.style.zIndex = '60';
    row.style.boxSizing = 'border-box';
    row.style.backgroundColor = 'var(--bg-surface)';
    row.style.contain = 'paint';
    row.style.willChange = 'transform, opacity';
  },

  _restoreConditionalExit(row) {
    const inline = row._conditionalExitInline;
    if (inline) {
      Object.keys(inline).forEach(property => { row.style[property] = inline[property]; });
      delete row._conditionalExitInline;
    }
    row.classList.remove('field-motion-exit');
  },

  _cancelConditionalVisibilityAnimation(row) {
    clearTimeout(row._conditionalVisibilityTimer);
    row._conditionalVisibilityTimer = null;
    if (row._conditionalVisibilityAnimation) {
      row._conditionalVisibilityAnimation.cancel();
      row._conditionalVisibilityAnimation = null;
    }
    row.classList.remove('field-motion-entering');
  },

  _setConditionalState(row, visible) {
    if (!row || !row.isConnected) return;
    this._cancelConditionalVisibilityAnimation(row);
    if (visible) {
      this._restoreConditionalExit(row);
      row.classList.remove('field-hidden');
      row.setAttribute('aria-hidden', 'false');
    } else {
      row.classList.add('field-hidden');
      row.setAttribute('aria-hidden', 'true');
      this._restoreConditionalExit(row);
    }
    row.classList.remove('field-motion-entering');
  },

  _deferConditionalChange(owner, row, match) {
    if (!(owner._conditionalDeferredChanges instanceof Map)) owner._conditionalDeferredChanges = new Map();
    owner._conditionalDeferredChanges.set(row, match);
  },

  _applyConditionalDeferredChanges(owner) {
    const deferred = owner._conditionalDeferredChanges;
    if (!(deferred instanceof Map)) return;
    delete owner._conditionalDeferredChanges;
    deferred.forEach((match, row) => {
      const target = typeof row._conditionalTargetVisible === 'boolean'
        ? row._conditionalTargetVisible
        : match;
      this._setConditionalState(row, target);
    });
  },

  _condKeys(cond, keys) {
    if (!cond) return;
    if (Array.isArray(cond)) {
      cond.forEach(item => this._condKeys(item, keys));
    } else if (cond.key) {
      keys.add(cond.key);
    }
  },

  _activeFieldLock(field, state = this.form) {
    if (!field || !Array.isArray(field.locks)) return null;
    for (const lock of field.locks) {
      if (lock && lock.when !== undefined && this._evalShowIfCond(lock.when, state)) {
        return lock;
      }
    }
    return null;
  },

  _activeValuedLock(field, state = this.form) {
    if (!field || !Array.isArray(field.locks)) return null;
    for (const lock of field.locks) {
      if (!lock || !Object.prototype.hasOwnProperty.call(lock, 'value') || lock.value === undefined) continue;
      if (lock.when !== undefined && this._evalShowIfCond(lock.when, state)) {
        return lock;
      }
    }
    return null;
  },

  _fieldReadonlyState(field, state = this.form) {
    if (!field) return { locked: false, reasonKey: '', lock: null };
    const lock = this._activeFieldLock(field, state);
    if (lock) return { locked: true, reasonKey: lock.reasonKey || '', lock };
    const capReason = this._capabilityReadonlyReasonKey?.(field.key, state) || '';
    if (capReason) return { locked: true, reasonKey: capReason, lock: null };
    return { locked: false, reasonKey: '', lock: null };
  },

  _readonlyReason(field, state = this.form) {
    return this._fieldReadonlyState(field, state).reasonKey;
  },

  // ── Show If Watchers: listen for parent field changes to show/hide children ──
  setupShowIfWatchers() {
    const self = this;
    // Clean up previous watchers（防御：过滤非函数元素，避免 w is not a function 崩溃）
    if (this._showIfWatchers) { this._showIfWatchers.forEach(function(w) { if (typeof w === 'function') w(); }); }
    this._showIfWatchers = [];
    this._allShowIfKeys().forEach(k => {
      self._showIfWatchers.push(self._watchTrainingState(() => self.form[k], () => self.showConditionalFields(k)));
    });
  },

  // ── Readonly Locks: pure DOM projection driven by field.locks + capability ──
  _allReadonlyIfKeys() {
    const keys = new Set();
    this._allSections().forEach(s => (s.fields || []).forEach(f => {
      if (Array.isArray(f.locks)) {
        f.locks.forEach(lock => this._condKeys(lock?.when, keys));
      }
    }));
    return [...keys];
  },

  setupReadonlyWatchers() {
    const self = this;
    // Clean up previous watchers（防御：过滤非函数元素，避免 w is not a function 崩溃）
    if (this._readonlyWatchers) { this._readonlyWatchers.forEach(function(w) { if (typeof w === 'function') w(); }); }
    this._readonlyWatchers = [];
    // Include training type and capability-locked toggles so imported ON values lock as soon as turned OFF.
    new Set([...this._allReadonlyIfKeys(), 'model_train_type', 'xformers', 'compile', 'torch_compile', 'automagic_use_triton']).forEach(k => {
      self._readonlyWatchers.push(self._watchTrainingState(() => self.form[k], () => self.updateReadonlyStates(true)));
    });
    // Initial apply
    self.updateReadonlyStates();
  },

  updateReadonlyStates(deferDom = false) {
    // Pure DOM projection — form mutations live in _reconcileTrainingForm.
    if (!deferDom || typeof requestAnimationFrame !== 'function') {
      this._cancelReadonlyDomUpdate();
      this._syncReadonlyDom();
    } else if (this._readonlyDomFrame === null) {
      this._readonlyDomFrame = requestAnimationFrame(() => {
        this._readonlyDomFrame = null;
        this._syncReadonlyDom();
      });
    }
  },

  _cancelReadonlyDomUpdate() {
    if (this._readonlyDomFrame !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(this._readonlyDomFrame);
    }
    this._readonlyDomFrame = null;
  },

  _syncReadonlyDom() {
    if (typeof document === 'undefined' || typeof document.querySelectorAll !== 'function') return;
    const self = this;
    const readonlyControlSel = 'input, textarea, select, .btn-menu, .anima-select-trigger, .stepper button';
    const apply = (row, met, reasonKey) => {
      if (met) {
        row.setAttribute('data-readonly-if-active', '1');
        if (reasonKey) row.setAttribute('data-readonly-if-reason', reasonKey);
        else row.removeAttribute('data-readonly-if-reason');
        row.classList.add('field-readonly');
        row.querySelectorAll(readonlyControlSel).forEach(el => { el.disabled = true; });
        row.querySelectorAll('.field-actions .btn-icon').forEach(el => { el.disabled = true; el.style.pointerEvents = 'none'; });
        row.querySelectorAll('.anima-select').forEach(sel => { sel.style.pointerEvents = 'none'; sel.style.opacity = '0.55'; });
        const text = reasonKey ? self.t(reasonKey) : '';
        const warns = row.querySelectorAll('.field-readonly-warn');
        if (text) {
          for (let i = 1; i < warns.length; i++) warns[i].remove();
          let warnEl = warns[0];
          if (warnEl) {
            if (warnEl.textContent !== text) warnEl.textContent = text;
          } else {
            warnEl = document.createElement('div');
            warnEl.className = 'field-readonly-warn';
            warnEl.textContent = text;
            const anchor = row.querySelector('.field-row') || row;
            if (anchor === row || !anchor.parentNode) row.appendChild(warnEl);
            else anchor.parentNode.insertBefore(warnEl, anchor.nextSibling);
          }
        } else {
          warns.forEach(el => el.remove());
        }
      } else {
        row.removeAttribute('data-readonly-if-active');
        row.removeAttribute('data-readonly-if-reason');
        row.classList.remove('field-readonly');
        row.querySelectorAll(readonlyControlSel).forEach(el => { el.disabled = false; });
        row.querySelectorAll('.field-actions .btn-icon').forEach(el => { el.disabled = false; el.style.pointerEvents = ''; });
        row.querySelectorAll('.anima-select').forEach(sel => { sel.style.pointerEvents = ''; sel.style.opacity = ''; });
        row.querySelectorAll('.field-readonly-warn').forEach(el => el.remove());
      }
    };

    const capabilityKeys = new Set(['xformers', 'automagic_use_triton']);
    document.querySelectorAll('[data-field-row]').forEach(row => {
      const fieldKey = row.getAttribute('data-field-row');
      const field = fieldKey ? (self._fieldDefinition?.(fieldKey) ?? self.findFieldDef?.(fieldKey)) : null;
      if (!field || field.readonly === true) return;
      const hasDynamicLock = (Array.isArray(field.locks) && field.locks.length > 0) || capabilityKeys.has(fieldKey);
      if (!hasDynamicLock && !row.hasAttribute('data-readonly-if-active')) return;
      const { locked, reasonKey } = self._fieldReadonlyState(field);
      apply(row, locked, reasonKey);
    });
  },
};
})();
