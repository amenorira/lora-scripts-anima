/* ================================================================
   docs.js - Markdown parameter documentation browser
   ================================================================ */

window.docsMixin = {
  docsDocuments: [],
  docsSelectedSlug: '',
  docsPendingSlug: '',
  docsHtml: '',
  docsIndexLoading: false,
  docsContentLoading: false,
  docsError: '',
  docsActiveAnchor: '',
  docsTocItems: [],
  docsSearchQuery: '',
  docsSearchResults: [],
  docsSearchActiveIndex: 0,
  docsSearchIndexLoading: false,
  docsNarrowMenu: '',
  parameterDocOpen: false,
  parameterDocSlug: '',
  parameterDocAnchor: '',
  parameterDocHtml: '',
  parameterDocLoading: false,
  parameterDocError: '',
  parameterDocHistory: [],
  _parameterDocRequestId: 0,
  _parameterDocAbortController: null,
  _docsLocale: '',
  _docsContentLocale: '',
  _docsListRequestId: 0,
  _docsContentRequestId: 0,
  _docsPendingLocale: '',
  _docsPendingAnchor: '',
  _docsRequestedSlug: '',
  _docsRequestedAnchor: '',
  _docsContentCache: Object.create(null),
  _docsContentAbortController: null,
  _docsContentPromise: null,
  _docsSearchIndex: [],
  _docsSearchIndexLocale: '',
  _docsSearchIndexPendingLocale: '',
  _docsSearchIndexPromise: null,
  _docsSearchIndexAbortController: null,
  _docsTocHeadings: [],
  _docsTocScroller: null,
  _docsTocScrollHandler: null,
  _docsTocUserScrollHandler: null,
  _docsTocRaf: 0,
  _docsTocRevealRaf: 0,
  _docsScrollTarget: null,
  _docsPinnedAnchor: null,
  _docsGlobalKeyHandler: null,
  _docsOutsideClickHandler: null,

  docsDocumentTitle(slug) {
    return slug ? this.t('docs.documents.' + slug + '.title', slug) : this.t('docs.title');
  },

  docsDocumentSummary(slug) {
    return slug ? this.t('docs.documents.' + slug + '.summary', '') : '';
  },

  docsCategoryLabel(category) {
    return this.t('docs.categories.' + category, category);
  },

  docsActiveSectionTitle() {
    if (this.docsActiveAnchor && this.docsTocItems.length) {
      const hit = this.docsTocItems.find(item => item.anchor === this.docsActiveAnchor);
      if (hit && hit.title) return hit.title;
    }
    if (this.docsTocItems.length) return this.docsTocItems[0].title;
    return this.t('docs.onThisPage');
  },

  docsDocumentGroups() {
    const groups = [];
    const byCategory = new Map();
    this.docsDocuments.forEach(doc => {
      const category = doc.category || 'other';
      let group = byCategory.get(category);
      if (!group) {
        group = { category, documents: [] };
        byCategory.set(category, group);
        groups.push(group);
      }
      group.documents.push(doc);
    });
    return groups;
  },

  _parseDocsHash() {
    if (typeof window === 'undefined' || !window.location) return { doc: '', anchor: '' };
    const hash = window.location.hash || '';
    const [rawRoute, rawQuery] = hash.replace(/^#/, '').split('?');
    if (rawRoute !== 'docs' || !rawQuery) return { doc: '', anchor: '' };
    const params = new URLSearchParams(rawQuery);
    return {
      doc: (params.get('doc') || '').trim(),
      anchor: (params.get('anchor') || '').trim(),
    };
  },

  _syncDocsHash(slug, anchor, mode = 'push') {
    if (typeof window === 'undefined' || !window.history || this.currentRoute !== 'docs' || !slug) return;
    const params = new URLSearchParams();
    params.set('doc', slug);
    if (anchor) params.set('anchor', anchor);
    const nextHash = '#docs?' + params.toString();
    if (window.location.hash === nextHash) return;
    const prevState = window.history.state || {};
    if (mode === 'replace') {
      window.history.replaceState({ ...prevState, animaRoute: 'docs' }, '', nextHash);
      return;
    }
    if (mode === 'push') {
      const nextIndex = Number.isInteger(this._historyIndex) ? this._historyIndex + 1 : 1;
      window.history.pushState({ ...prevState, animaRoute: 'docs', animaIndex: nextIndex }, '', nextHash);
      if (Number.isInteger(this._historyIndex)) this._historyIndex = nextIndex;
    }
  },

  syncDocsFromHash() {
    if (this.currentRoute !== 'docs') return;
    const { doc, anchor } = this._parseDocsHash();
    const fallbackSlug = this.docsDocuments.length ? this.docsDocuments[0].slug : '';
    const targetSlug = (doc && this.docsDocuments.some(d => d.slug === doc)) ? doc : (this.docsSelectedSlug || fallbackSlug);
    if (!targetSlug) return;
    this.closeDocsNarrowMenu();
    void this.selectParameterDoc(targetSlug, anchor, { historyMode: 'none' });
  },

  _installDocsGlobalListeners() {
    if (typeof document === 'undefined') return;
    if (!this._docsGlobalKeyHandler) {
      this._docsGlobalKeyHandler = (event) => {
        if (event.isComposing || event.keyCode === 229) return;
        if (this.currentRoute !== 'docs') return;
        if (this.parameterDocOpen || this.homeLightboxOpen) return;
        if (event.key === 'Escape' && this.docsNarrowMenu) {
          event.preventDefault();
          this.closeDocsNarrowMenu();
          return;
        }
        if (event.key !== '/' || event.ctrlKey || event.metaKey || event.altKey) return;
        const target = event.target;
        if (target && typeof target.closest === 'function'
            && target.closest('input, textarea, select, [contenteditable="true"]')) {
          return;
        }
        event.preventDefault();
        this.focusDocsSearch();
      };
      document.addEventListener('keydown', this._docsGlobalKeyHandler);
    }
    if (!this._docsOutsideClickHandler) {
      this._docsOutsideClickHandler = (event) => {
        if (!this.docsNarrowMenu) return;
        const target = event.target;
        if (target && typeof target.closest === 'function' && target.closest('.docs-narrow-bar')) return;
        this.closeDocsNarrowMenu();
      };
      document.addEventListener('pointerdown', this._docsOutsideClickHandler);
    }
  },

  _removeDocsGlobalListeners() {
    if (typeof document === 'undefined') return;
    if (this._docsGlobalKeyHandler) {
      document.removeEventListener('keydown', this._docsGlobalKeyHandler);
      this._docsGlobalKeyHandler = null;
    }
    if (this._docsOutsideClickHandler) {
      document.removeEventListener('pointerdown', this._docsOutsideClickHandler);
      this._docsOutsideClickHandler = null;
    }
  },

  focusDocsSearch() {
    if (typeof document === 'undefined' || !this.docsDocuments.length) return;
    const desktopInput = document.getElementById('docsSearchInput');
    if (desktopInput && desktopInput.offsetParent !== null) {
      desktopInput.focus();
      if (typeof desktopInput.select === 'function') desktopInput.select();
      void this.ensureDocsSearchIndex();
      return;
    }
    this.docsNarrowMenu = 'catalog';
    void this.ensureDocsSearchIndex();
    this.$nextTick(() => {
      const narrowInput = document.getElementById('docsNarrowSearchInput');
      if (narrowInput) {
        narrowInput.focus();
        if (typeof narrowInput.select === 'function') narrowInput.select();
      }
    });
  },

  toggleDocsNarrowMenu(menu) {
    const next = this.docsNarrowMenu === menu ? '' : menu;
    this.docsNarrowMenu = next;
    if (next === 'catalog') {
      void this.ensureDocsSearchIndex();
      this.$nextTick(() => {
        const input = document.getElementById('docsNarrowSearchInput');
        if (input) input.focus();
      });
    } else if (next === 'outline') {
      this.$nextTick(() => {
        const popover = document.getElementById('docsNarrowOutlineMenu');
        const active = popover && popover.querySelector('a.active');
        if (active && typeof active.scrollIntoView === 'function') {
          active.scrollIntoView({ block: 'nearest' });
        }
      });
    }
  },

  closeDocsNarrowMenu() {
    this.docsNarrowMenu = '';
  },

  async ensureDocsSearchIndex(force = false) {
    const locale = this.locale || 'zh-CN';
    if (!force && this._docsSearchIndexLocale === locale && this._docsSearchIndex.length > 0) {
      return this._docsSearchIndex;
    }
    if (!force && this._docsSearchIndexPromise && this._docsSearchIndexPendingLocale === locale) {
      return this._docsSearchIndexPromise;
    }
    this._docsSearchIndexAbortController?.abort();
    const controller = new AbortController();
    this._docsSearchIndexAbortController = controller;
    if (this._docsSearchIndexLocale !== locale) {
      this._docsSearchIndex = [];
      this._docsSearchIndexLocale = '';
      this.docsSearchResults = [];
    }
    this._docsSearchIndexPendingLocale = locale;
    this.docsSearchIndexLoading = true;
    const requestedLocale = locale;

    const promise = (async () => {
      try {
        const url = '/api/docs/search-index?locale=' + encodeURIComponent(requestedLocale);
        const response = await fetch(window.animaUrl(url), { signal: controller.signal });
        if (!response.ok) throw new Error('HTTP ' + response.status);
        const result = await response.json();
        if (this._docsSearchIndexAbortController !== controller) return [];
        if (result.status !== 'success' || !result.data) return [];
        const rawSections = Array.isArray(result.data.sections) ? result.data.sections : [];
        this._docsSearchIndex = rawSections.map(sec => ({
          slug: sec.slug || '',
          anchor: sec.anchor || '',
          level: Number(sec.level || 2),
          heading: String(sec.heading || ''),
          codes: Array.isArray(sec.codes) ? sec.codes.map(String) : [],
          text: String(sec.text || ''),
        }));
        this._docsSearchIndexLocale = result.data.locale || requestedLocale;
        if (this.docsSearchQuery.trim()) this._computeDocsSearchResults();
        return this._docsSearchIndex;
      } catch (error) {
        if (error && error.name === 'AbortError') return [];
        return [];
      } finally {
        if (this._docsSearchIndexAbortController === controller) {
          this.docsSearchIndexLoading = false;
          this._docsSearchIndexPendingLocale = '';
          this._docsSearchIndexAbortController = null;
          this._docsSearchIndexPromise = null;
        }
      }
    })();

    this._docsSearchIndexPromise = promise;
    return promise;
  },

  onDocsSearchInput(value) {
    this.docsSearchQuery = typeof value === 'string' ? value : '';
    this.docsSearchActiveIndex = 0;
    const trimmed = this.docsSearchQuery.trim();
    if (!trimmed) {
      this.docsSearchResults = [];
      return;
    }
    const locale = this.locale || 'zh-CN';
    if (this._docsSearchIndexLocale !== locale || this._docsSearchIndex.length === 0) {
      void this.ensureDocsSearchIndex();
    }
    this._computeDocsSearchResults();
  },

  clearDocsSearch() {
    this.docsSearchQuery = '';
    this.docsSearchResults = [];
    this.docsSearchActiveIndex = 0;
  },

  _buildDocsSnippet(text, terms) {
    if (!text) return '';
    const lower = text.toLowerCase();
    let bestPos = -1;
    for (const term of terms) {
      const idx = lower.indexOf(term);
      if (idx !== -1 && (bestPos === -1 || idx < bestPos)) bestPos = idx;
    }
    if (bestPos === -1) return text.length > 72 ? text.slice(0, 72) + '…' : text;
    const start = Math.max(0, bestPos - 22);
    const end = Math.min(text.length, start + 76);
    let snippet = text.slice(start, end).trim();
    if (start > 0) snippet = '…' + snippet;
    if (end < text.length) snippet += '…';
    return snippet;
  },

  _computeDocsSearchResults() {
    const raw = this.docsSearchQuery.trim().toLowerCase();
    if (!raw) {
      this.docsSearchResults = [];
      this.docsSearchActiveIndex = 0;
      return;
    }
    const terms = raw.split(/\s+/).filter(Boolean);
    const scored = [];
    const sections = this._docsSearchIndex;

    for (let i = 0; i < sections.length; i += 1) {
      const sec = sections[i];
      const docTitle = this.docsDocumentTitle(sec.slug);
      const docSummary = this.docsDocumentSummary(sec.slug);
      const headingLower = sec.heading.toLowerCase();
      const docTitleLower = docTitle.toLowerCase();
      const summaryLower = docSummary.toLowerCase();
      const textLower = sec.text.toLowerCase();
      const codesLower = sec.codes.map(c => c.toLowerCase());

      let score = 0;
      let matchedAll = true;

      for (const term of terms) {
        let termScore = 0;
        if (codesLower.includes(term)) {
          termScore = 120;
        } else if (codesLower.some(c => c.includes(term))) {
          termScore = 85;
        }
        if (headingLower.includes(term)) {
          termScore = Math.max(termScore, headingLower.startsWith(term) ? 95 : 75);
        }
        if (docTitleLower.includes(term)) {
          termScore = Math.max(termScore, sec.level === 1 ? 80 : 45);
        }
        if (sec.level === 1 && summaryLower.includes(term)) {
          termScore = Math.max(termScore, 50);
        }
        if (textLower.includes(term)) {
          termScore = Math.max(termScore, 25);
        }
        if (termScore === 0) {
          matchedAll = false;
          break;
        }
        score += termScore;
      }

      if (!matchedAll) continue;
      if (sec.anchor) score += 4;
      scored.push({
        key: sec.slug + '#' + (sec.anchor || i),
        slug: sec.slug,
        anchor: sec.anchor,
        docTitle,
        heading: sec.heading || docTitle,
        snippet: this._buildDocsSnippet(sec.text || docSummary, terms),
        score,
        order: i,
      });
    }

    scored.sort((a, b) => (b.score - a.score) || (a.order - b.order));
    this.docsSearchResults = scored.slice(0, 24);
    if (this.docsSearchActiveIndex >= this.docsSearchResults.length) {
      this.docsSearchActiveIndex = 0;
    }
  },

  handleDocsSearchKeydown(event) {
    if (event.isComposing || event.keyCode === 229) return;
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation?.();
      if (this.docsSearchQuery) {
        this.clearDocsSearch();
      } else if (this.docsNarrowMenu) {
        this.closeDocsNarrowMenu();
      } else if (event.target && typeof event.target.blur === 'function') {
        event.target.blur();
      }
      return;
    }
    const count = this.docsSearchResults.length;
    if (!count) return;
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      const delta = event.key === 'ArrowDown' ? 1 : -1;
      this.docsSearchActiveIndex = (this.docsSearchActiveIndex + delta + count) % count;
      const host = event.target?.closest?.('.docs-index, .docs-narrow-popover');
      this.$nextTick(() => {
        host?.querySelector('.docs-search-item.active')?.scrollIntoView?.({ block: 'nearest' });
      });
    } else if (event.key === 'Enter') {
      event.preventDefault();
      const hit = this.docsSearchResults[this.docsSearchActiveIndex] || this.docsSearchResults[0];
      if (hit) this.openDocsSearchResult(hit);
    }
  },

  openDocsSearchResult(item) {
    if (!item || !item.slug) return;
    this.closeDocsNarrowMenu();
    void this.selectParameterDoc(item.slug, item.anchor || '', { highlight: true });
  },

  async loadDocsPage(force) {
    const locale = this.locale || 'zh-CN';
    const reloadIndex = !!force || this._docsLocale !== locale || this.docsDocuments.length === 0;
    this._installDocsGlobalListeners();
    const fromHash = this._parseDocsHash();

    let preloadedDoc = null;
    const speculativeSlug = this._docsRequestedSlug || fromHash.doc || this.docsSelectedSlug || 'optimizers';

    if (reloadIndex) {
      const requestId = ++this._docsListRequestId;
      this.docsIndexLoading = true;
      this.docsError = '';

      const prefetchFirstDoc = !this.docsHtml
        && !!speculativeSlug
        && (!!force || !this._docsContentCache[locale + ':' + speculativeSlug]);
      const prefetchPromise = prefetchFirstDoc
        ? this._fetchDocsContent(speculativeSlug, locale).catch(() => null)
        : null;

      try {
        const docsUrl = '/api/docs?locale=' + encodeURIComponent(locale);
        const response = await fetch(window.animaUrl(docsUrl));
        if (!response.ok) throw new Error('HTTP ' + response.status);
        const result = await response.json();
        if (result.status !== 'success' || !result.data) {
          throw new Error(result.message || this.t('docs.loadError'));
        }
        if (prefetchPromise) {
          preloadedDoc = await prefetchPromise;
        }
        if (requestId !== this._docsListRequestId) return;
        if (preloadedDoc && preloadedDoc.slug) {
          this._docsContentCache[(preloadedDoc.locale || locale) + ':' + preloadedDoc.slug] = preloadedDoc;
        }
        this.docsDocuments = result.data.documents || [];
        this._docsLocale = result.data.locale || locale;
      } catch (error) {
        if (requestId !== this._docsListRequestId) return;
        this.docsError = this.t('docs.loadError') + ': ' + (error.message || String(error));
        return;
      } finally {
        if (requestId === this._docsListRequestId) this.docsIndexLoading = false;
      }
    }

    const requestedSlug = this._docsRequestedSlug || fromHash.doc || this.docsSelectedSlug;
    const requestedAnchor = this._docsRequestedSlug
      ? (this._docsRequestedAnchor || '')
      : (fromHash.doc ? fromHash.anchor : '');
    const fallbackSlug = this.docsDocuments.length ? this.docsDocuments[0].slug : '';
    const slug = this.docsDocuments.some(doc => doc.slug === requestedSlug) ? requestedSlug : fallbackSlug;

    if (!slug) {
      this._cancelDocsContentRequest();
      this._teardownDocsScrollSpy();
      this.docsSelectedSlug = '';
      this._docsRequestedSlug = '';
      this._docsRequestedAnchor = '';
      this.docsHtml = '';
      this.docsTocItems = [];
      this._docsContentLocale = '';
      return;
    }

    await this.selectParameterDoc(
      slug,
      slug === requestedSlug ? requestedAnchor : '',
      { force: !!force && !(preloadedDoc && preloadedDoc.slug === slug), historyMode: 'replace' },
    );

    if (this._docsSearchIndexLocale !== locale || this._docsSearchIndex.length === 0) {
      void this.ensureDocsSearchIndex(!!force);
    }
  },

  async _fetchDocsContent(slug, locale, signal) {
    const docUrl = '/api/docs/' + encodeURIComponent(slug) + '?locale=' + encodeURIComponent(locale);
    const response = await fetch(
      window.animaUrl(docUrl),
      { signal },
    );
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const result = await response.json();
    if (result.status !== 'success' || !result.data) {
      throw new Error(result.message || this.t('docs.loadError'));
    }
    return result.data;
  },

  async selectParameterDoc(slug, anchor = slug === this._docsRequestedSlug ? this._docsRequestedAnchor : '', options) {
    if (!slug) return;
    const locale = this.locale || 'zh-CN';
    const normalizedAnchor = anchor || '';
    const force = !!(options && options.force);
    const historyMode = (options && options.historyMode) || 'push';
    const highlight = !!(options && options.highlight);
    this.docsError = '';
    this.closeDocsNarrowMenu();
    this._docsRequestedSlug = slug;
    this._docsRequestedAnchor = normalizedAnchor;

    if (!force && this.docsPendingSlug === slug && this._docsPendingLocale === locale) {
      this._docsPendingAnchor = normalizedAnchor;
      return this._docsContentPromise;
    }

    if (!force && this.docsSelectedSlug === slug && this._docsContentLocale === locale && this.docsHtml) {
      this._docsRequestedSlug = '';
      this._docsRequestedAnchor = '';
      this._cancelDocsContentRequest();
      this._updateDocsDocumentTitle();
      if (historyMode !== 'none') this._syncDocsHash(slug, normalizedAnchor, historyMode);
      const fromTransition = this.routeTransitioning;
      const restoreScrollSpy = fromTransition || !this._docsTocScrollHandler;
      const shouldScrollTop = !normalizedAnchor && historyMode !== 'replace';
      if (normalizedAnchor || restoreScrollSpy || shouldScrollTop) {
        this.$nextTick(() => {
          const delay = fromTransition ? 32 : 0;
          setTimeout(() => {
            if (this.currentRoute !== 'docs' || this.docsSelectedSlug !== slug) return;
            if (restoreScrollSpy) this._setupDocsScrollSpy();
            if (normalizedAnchor) {
              this.scrollToDocAnchor(normalizedAnchor, !fromTransition, { highlight });
            } else if (shouldScrollTop) {
              const scroller = document.getElementById('mainContent');
              if (scroller) {
                scroller.scrollTo({ top: 0, behavior: 'auto' });
                this._queueDocsScrollSpyRefresh();
              }
            }
          }, delay);
        });
      }
      return;
    }

    const cacheKey = locale + ':' + slug;
    const cached = !force ? this._docsContentCache[cacheKey] : null;
    if (cached) {
      this._cancelDocsContentRequest();
      this._commitDocsContent(cached, normalizedAnchor, { historyMode, highlight });
      return;
    }

    this._cancelDocsContentRequest();
    const requestId = ++this._docsContentRequestId;
    const controller = new AbortController();
    this._docsContentAbortController = controller;
    this.docsPendingSlug = slug;
    this._docsPendingLocale = locale;
    this._docsPendingAnchor = normalizedAnchor;
    this.docsContentLoading = true;

    const requestPromise = (async () => {
      try {
        const data = await this._fetchDocsContent(slug, locale, controller.signal);
        if (requestId !== this._docsContentRequestId) return;

        this._docsContentCache[cacheKey] = data;
        this._commitDocsContent(data, this._docsPendingAnchor, { historyMode, highlight });
      } catch (error) {
        if (requestId !== this._docsContentRequestId || error.name === 'AbortError') return;
        this.docsError = this.t('docs.loadError') + ': ' + (error.message || String(error));
      } finally {
        if (requestId === this._docsContentRequestId) {
          this.docsContentLoading = false;
          this.docsPendingSlug = '';
          this._docsPendingLocale = '';
          this._docsPendingAnchor = '';
          this._docsContentAbortController = null;
          this._docsContentPromise = null;
        }
      }
    })();

    this._docsContentPromise = requestPromise;
    return requestPromise;
  },

  _commitDocsContent(documentData, anchor, options) {
    const slug = documentData.slug || '';
    const historyMode = (options && options.historyMode) || 'push';
    const highlight = !!(options && options.highlight);
    const fromTransition = this.routeTransitioning;
    if (this._routeScrollPositions) this._routeScrollPositions.docs = 0;
    this.docsSelectedSlug = slug;
    this._docsRequestedSlug = '';
    this._docsRequestedAnchor = '';
    this.docsHtml = documentData.html || '';
    this.docsError = '';
    this.docsActiveAnchor = '';
    this._docsContentLocale = documentData.locale || this.locale || 'zh-CN';

    this._updateDocsDocumentTitle();
    if (historyMode !== 'none') this._syncDocsHash(slug, anchor, historyMode);

    const applyScrollAndSpy = () => {
      if (this.currentRoute !== 'docs' || this.docsSelectedSlug !== slug) return;
      this._setupDocsScrollSpy();
      if (anchor) this.scrollToDocAnchor(anchor, false, { highlight });
      else {
        const scroller = document.getElementById('mainContent');
        if (scroller) {
          scroller.scrollTo({ top: 0, behavior: 'auto' });
          this._queueDocsScrollSpyRefresh();
        }
      }
    };
    this.$nextTick(() => {
      if (anchor || fromTransition) setTimeout(applyScrollAndSpy, 32);
      else applyScrollAndSpy();
    });
  },

  _cancelDocsContentRequest() {
    if (this._docsContentAbortController) {
      this._docsContentAbortController.abort();
      this._docsContentRequestId += 1;
    }
    this._docsContentAbortController = null;
    this._docsContentPromise = null;
    this.docsContentLoading = false;
    this.docsPendingSlug = '';
    this._docsPendingLocale = '';
    this._docsPendingAnchor = '';
  },

  _updateDocsDocumentTitle() {
    if (this.currentRoute !== 'docs') return;
    const documentTitle = this.docsDocumentTitle(this.docsSelectedSlug);
    document.title = documentTitle + ' | lora-scripts-anima';
  },

  cleanupDocsReader() {
    this._docsListRequestId += 1;
    this.docsIndexLoading = false;
    this.closeDocsNarrowMenu();
    this._cancelDocsContentRequest();
    this._teardownDocsScrollSpy();
    this._removeDocsGlobalListeners();
  },

  openFieldDoc(slug, anchor) {
    if (
      this.form?.model_train_type === 'krea2-lora'
      && slug === 'timesteps'
      && anchor === 'logit-normal'
      && this.form?.timestep_sampling === 'logsnr'
    ) {
      return this.openParameterDoc(slug, 'logsnr');
    }
    if (
      slug === 'optimizers'
      && anchor === 'prodigy-options'
      && String(this.form?.optimizer_type || '').includes('ProdigyPlusScheduleFree')
    ) {
      return this.openParameterDoc(slug, 'prodigyplus-options');
    }
    if (
      slug === 'optimizers'
      && anchor === 'automagic-lr'
      && String(this.form?.optimizer_type || '').includes('Automagic5')
    ) {
      return this.openParameterDoc(slug, 'automagic5-options');
    }
    return this.openParameterDoc(slug, anchor);
  },

  async openParameterDoc(slug, anchor, options) {
    const targetSlug = slug || 'lora-plus';
    const targetAnchor = anchor || '';
    if (this.currentRoute === 'docs') {
      return this.selectParameterDoc(targetSlug, targetAnchor);
    }

    const pushHistory = !!(options && options.pushHistory);
    const fromBack = !!(options && options.fromBack);
    if (pushHistory && this.parameterDocOpen && this.parameterDocSlug) {
      if (this.parameterDocSlug !== targetSlug || this.parameterDocAnchor !== targetAnchor) {
        this.parameterDocHistory = [
          ...this.parameterDocHistory,
          { slug: this.parameterDocSlug, anchor: this.parameterDocAnchor },
        ];
      }
    } else if (!fromBack && !(options && options.force)) {
      this.parameterDocHistory = [];
    }

    this._parameterDocAbortController?.abort();
    const requestId = ++this._parameterDocRequestId;
    const controller = new AbortController();
    this._parameterDocAbortController = controller;
    this.parameterDocSlug = targetSlug;
    this.parameterDocAnchor = targetAnchor;
    this.parameterDocHtml = '';
    this.parameterDocError = '';
    this.parameterDocLoading = true;
    this.parameterDocOpen = true;
    const locale = this.locale || 'zh-CN';
    const cacheKey = locale + ':' + targetSlug;

    try {
      let data = !(options && options.force) && this._docsContentCache[cacheKey];
      if (!data) {
        data = await this._fetchDocsContent(targetSlug, locale, controller.signal);
      }
      if (requestId !== this._parameterDocRequestId) return;
      this._docsContentCache[cacheKey] = data;
      this.parameterDocHtml = this._parameterDocSection(data.html || '', targetAnchor, targetSlug === 'memory-optimization');
      this.$nextTick(() => {
        if (requestId !== this._parameterDocRequestId || !this.parameterDocOpen) return;
        const body = document.getElementById('parameterDocBody');
        if (body) body.scrollTop = 0;
      });
    } catch (error) {
      if (requestId !== this._parameterDocRequestId || error.name === 'AbortError') return;
      this.parameterDocError = this.t('docs.loadError') + ': ' + (error.message || String(error));
    } finally {
      if (requestId === this._parameterDocRequestId) {
        this.parameterDocLoading = false;
        this._parameterDocAbortController = null;
      }
    }
  },

  backParameterDoc() {
    if (!this.parameterDocHistory.length) return;
    const nextHistory = this.parameterDocHistory.slice(0, -1);
    const prev = this.parameterDocHistory[this.parameterDocHistory.length - 1];
    this.parameterDocHistory = nextHistory;
    void this.openParameterDoc(prev.slug, prev.anchor, { fromBack: true });
  },

  openParameterDocInFullPage() {
    const slug = this.parameterDocSlug;
    const anchor = this.parameterDocAnchor;
    this.closeParameterDoc();
    if (!slug) return;
    this._docsRequestedSlug = slug;
    this._docsRequestedAnchor = anchor || '';
    if (this.currentRoute === 'docs') {
      void this.selectParameterDoc(slug, anchor, { highlight: !!anchor });
      return;
    }
    const params = { doc: slug };
    if (anchor) params.anchor = anchor;
    if (typeof this.navigate === 'function') {
      this.navigate('docs', params);
    }
  },

  _parameterDocSection(html, anchor, includeModelHeading = false) {
    // Keep unselected sections inert, including their images.
    const source = document.createElement('template');
    source.innerHTML = html;
    const content = source.content;
    const target = anchor && Array.from(content.querySelectorAll('[id]'))
      .find(node => node.id === anchor);
    if (target) {
      let start = target;
      while (start.parentNode !== content) start = start.parentNode;
      // Legacy empty anchors may be placed just before or after their heading.
      if (!start.textContent.trim() && /^H[1-6]$/.test(start.nextElementSibling?.tagName || '')) {
        start = start.nextElementSibling;
      }
      while (start.previousElementSibling && !/^H[1-6]$/.test(start.tagName)) {
        start = start.previousElementSibling;
      }
      const level = /^H[1-6]$/.test(start.tagName) ? Number(start.tagName.slice(1)) : 1;
      let modelHeading = null;
      if (includeModelHeading && level > 2) {
        for (let node = start.previousElementSibling; node; node = node.previousElementSibling) {
          if (node.tagName === 'H2') { modelHeading = node.cloneNode(true); break; }
        }
      }
      const section = document.createElement('div');
      if (modelHeading) section.appendChild(modelHeading);
      for (let node = start; node;) {
        if (node !== start && /^H[1-6]$/.test(node.tagName) && Number(node.tagName.slice(1)) <= level) break;
        const next = node.nextElementSibling;
        section.appendChild(node);
        node = next;
      }
      content.replaceChildren(...section.childNodes);
    }
    // The full reader remains mounted behind the dialog; avoid duplicate IDs.
    content.querySelectorAll('[id]').forEach(node => { node.id = 'parameter-doc-' + node.id; });
    return source.innerHTML;
  },

  closeParameterDoc() {
    this.parameterDocOpen = false;
    this._parameterDocRequestId += 1;
    this._parameterDocAbortController?.abort();
    this._parameterDocAbortController = null;
    this.parameterDocLoading = false;
  },

  clearParameterDocContent() {
    if (this.parameterDocOpen) return;
    this.parameterDocHtml = '';
    this.parameterDocError = '';
    this.parameterDocHistory = [];
  },

  handleNarrowOutlineClick(event) {
    const link = event.target.closest && event.target.closest('a');
    if (!link) return;
    this.closeDocsNarrowMenu();
    this.handleDocsContentClick(event);
  },

  _openDocImageLightbox(img) {
    if (!img) return;
    const src = img.getAttribute('src') || img.src || '';
    if (!src) return;
    this.homeLightboxSrc = src;
    this.homeLightboxAlt = img.getAttribute('alt') || '';
    this.homeLightboxOpen = true;
  },

  handleDocsContentKeydown(event) {
    if (event.key !== 'Enter' && event.key !== ' ') return;
    const img = event.target && typeof event.target.closest === 'function'
      ? event.target.closest('img.docs-zoomable-img')
      : null;
    if (!img) return;
    event.preventDefault();
    this._openDocImageLightbox(img);
  },

  handleDocsContentClick(event, inDialog = false) {
    const img = event.target.closest && event.target.closest('img.docs-zoomable-img');
    if (img) {
      event.preventDefault();
      this._openDocImageLightbox(img);
      return;
    }
    const link = event.target.closest && event.target.closest('a');
    if (!link) return;
    const href = link.getAttribute('href') || '';
    const docLink = href.match(/^(?:\.\/)?([a-z0-9-]+)\.(?:zh-CN|en-US|ja-JP)\.md(?:#([a-z0-9_-]+))?$/i);
    if (docLink || href.startsWith('#')) {
      event.preventDefault();
      const anchor = docLink ? docLink[2] || '' : decodeURIComponent(href.slice(1));
      if (inDialog) {
        return this.openParameterDoc(
          docLink ? docLink[1] : this.parameterDocSlug,
          anchor,
          { pushHistory: true },
        );
      }
      if (docLink) return this.selectParameterDoc(docLink[1], anchor);
      this.scrollToDocAnchor(anchor, true, { syncHash: true });
    }
  },

  scrollToDocAnchor(anchor, smooth, options) {
    const article = document.getElementById('docsArticle');
    if (!article || !anchor) return;
    const escaped = window.CSS && typeof window.CSS.escape === 'function'
      ? window.CSS.escape(anchor)
      : anchor.replace(/[^a-zA-Z0-9_-]/g, '\\$&');
    const target = article.querySelector('#' + escaped);
    const scroller = document.getElementById('mainContent');
    if (!target || !scroller) return;
    const narrowBar = document.querySelector('.docs-narrow-bar');
    const stickyOffset = narrowBar && narrowBar.offsetHeight > 0 ? narrowBar.offsetHeight + 14 : 18;
    const rawTop = target.getBoundingClientRect().top
      - scroller.getBoundingClientRect().top
      + scroller.scrollTop
      - stickyOffset;
    const maxTop = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
    const targetTop = Math.min(maxTop, Math.max(0, rawTop));
    const reduceMotion = window.matchMedia
      && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const useSmoothScroll = !!smooth && !reduceMotion;
    const pinOnArrival = rawTop - targetTop > 2;

    this._docsPinnedAnchor = null;
    this._docsScrollTarget = useSmoothScroll
      ? { anchor, top: targetTop, pinOnArrival }
      : null;
    if (!useSmoothScroll && pinOnArrival) {
      this._docsPinnedAnchor = { anchor, scrollTop: targetTop };
    }
    this._setDocsActiveAnchor(anchor);
    if (options && options.syncHash && this.docsSelectedSlug) {
      this._syncDocsHash(this.docsSelectedSlug, anchor, 'push');
    }
    scroller.scrollTo({ top: targetTop, behavior: useSmoothScroll ? 'smooth' : 'auto' });
    if (options && options.highlight && !reduceMotion && typeof target.animate === 'function') {
      target._docsFlashAnim?.cancel();
      const anim = target.animate([
        { backgroundColor: 'var(--accent-soft)', borderRadius: 'var(--radius-control)' },
        { backgroundColor: 'transparent', borderRadius: 'var(--radius-control)' },
      ], { duration: 1400, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' });
      target._docsFlashAnim = anim;
      anim.onfinish = anim.oncancel = () => {
        if (target._docsFlashAnim === anim) target._docsFlashAnim = null;
      };
    }
    this._queueDocsScrollSpyRefresh();
  },

  _setupDocsScrollSpy() {
    this._teardownDocsScrollSpy();
    const article = document.getElementById('docsArticle');
    const scroller = document.getElementById('mainContent');
    if (!article || !scroller) {
      this.docsTocItems = [];
      return;
    }
    const headings = Array.from(article.querySelectorAll('h2[id], h3[id], h4[id]'));
    this.docsTocItems = headings.map(heading => ({
      anchor: heading.id,
      level: Number(heading.tagName.slice(1)),
      title: (heading.textContent || '').trim(),
    }));
    if (!headings.length) {
      this.docsActiveAnchor = '';
      return;
    }

    this._docsTocHeadings = headings;
    this._docsTocScroller = scroller;
    this._docsTocScrollHandler = () => {
      if (
        this._docsPinnedAnchor
        && Math.abs(scroller.scrollTop - this._docsPinnedAnchor.scrollTop) > 2
      ) {
        this._docsPinnedAnchor = null;
      }
      this._queueDocsScrollSpyRefresh();
    };
    this._docsTocUserScrollHandler = () => {
      this._docsScrollTarget = null;
      this._docsPinnedAnchor = null;
      this._queueDocsScrollSpyRefresh();
    };
    scroller.addEventListener('scroll', this._docsTocScrollHandler, { passive: true });
    scroller.addEventListener('wheel', this._docsTocUserScrollHandler, { passive: true });
    scroller.addEventListener('touchstart', this._docsTocUserScrollHandler, { passive: true });
    scroller.addEventListener('pointerdown', this._docsTocUserScrollHandler, { passive: true });
    this._refreshDocsActiveAnchor();
  },

  _queueDocsScrollSpyRefresh() {
    if (this._docsTocRaf) return;
    const requestFrame = window.requestAnimationFrame
      || (callback => window.setTimeout(callback, 16));
    this._docsTocRaf = requestFrame(() => {
      this._docsTocRaf = 0;
      this._refreshDocsActiveAnchor();
    });
  },

  _refreshDocsActiveAnchor() {
    const headings = this._docsTocHeadings;
    const scroller = this._docsTocScroller;
    if (!headings.length || this.currentRoute !== 'docs') return;

    if (this._docsPinnedAnchor) {
      this._setDocsActiveAnchor(this._docsPinnedAnchor.anchor);
      return;
    }

    if (this._docsScrollTarget) {
      const target = this._docsScrollTarget;
      this._setDocsActiveAnchor(target.anchor);
      if (Math.abs(scroller.scrollTop - target.top) > 2) return;
      this._docsScrollTarget = null;
      if (target.pinOnArrival) {
        this._docsPinnedAnchor = { anchor: target.anchor, scrollTop: scroller.scrollTop };
        return;
      }
    }

    const scrollerRect = scroller.getBoundingClientRect();
    const narrowBar = document.querySelector('.docs-narrow-bar');
    const stickyOffset = narrowBar && narrowBar.offsetHeight > 0 ? narrowBar.offsetHeight + 14 : 18;
    const viewportTop = scrollerRect.top + stickyOffset;
    const headingRects = headings.map(heading => heading.getBoundingClientRect());
    const maxScrollTop = Math.max(0, scroller.scrollHeight - scroller.clientHeight);
    let activeIndex = 0;

    if (maxScrollTop - scroller.scrollTop <= 2) {
      activeIndex = headings.length - 1;
    }
    else {
      for (let index = 0; index < headings.length; index += 1) {
        if (headingRects[index].top > viewportTop + 2) break;
        activeIndex = index;
      }
    }
    this._setDocsActiveAnchor(headings[activeIndex].id);
  },

  _setDocsActiveAnchor(anchor) {
    const normalizedAnchor = anchor || '';
    if (this.docsActiveAnchor === normalizedAnchor) return;
    this.docsActiveAnchor = normalizedAnchor;
    this._queueDocsTocReveal(normalizedAnchor);
  },

  _queueDocsTocReveal(anchor) {
    if (!anchor) return;
    if (this._docsTocRevealRaf) {
      const cancelFrame = window.cancelAnimationFrame || window.clearTimeout;
      cancelFrame(this._docsTocRevealRaf);
    }
    const requestFrame = window.requestAnimationFrame
      || (callback => window.setTimeout(callback, 16));
    this._docsTocRevealRaf = requestFrame(() => {
      this._docsTocRevealRaf = 0;
      if (this.docsActiveAnchor === anchor) this._revealDocsTocAnchor(anchor);
    });
  },

  _revealDocsTocAnchor(anchor) {
    const outline = document.querySelector('.docs-outline');
    if (!outline || outline.clientHeight <= 0 || outline.scrollHeight <= outline.clientHeight) return;
    const link = outline.querySelector(`a[href="#${encodeURIComponent(anchor)}"]`);
    if (!link) return;

    const outlineRect = outline.getBoundingClientRect();
    const linkRect = link.getBoundingClientRect();
    const edgePadding = 36;
    const visibleTop = outlineRect.top + edgePadding;
    const visibleBottom = outlineRect.bottom - edgePadding;
    let targetTop = outline.scrollTop;

    if (linkRect.top < visibleTop) targetTop += linkRect.top - visibleTop;
    else if (linkRect.bottom > visibleBottom) targetTop += linkRect.bottom - visibleBottom;
    else return;

    const maxTop = Math.max(0, outline.scrollHeight - outline.clientHeight);
    targetTop = Math.min(maxTop, Math.max(0, targetTop));
    if (Math.abs(targetTop - outline.scrollTop) <= 1) return;
    const reduceMotion = window.matchMedia
      && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (typeof outline.scrollTo === 'function') {
      outline.scrollTo({ top: targetTop, behavior: reduceMotion ? 'auto' : 'smooth' });
    }
    else outline.scrollTop = targetTop;
  },

  _teardownDocsScrollSpy() {
    const scroller = this._docsTocScroller;
    if (scroller && this._docsTocScrollHandler) {
      scroller.removeEventListener('scroll', this._docsTocScrollHandler);
    }
    if (scroller && this._docsTocUserScrollHandler) {
      scroller.removeEventListener('wheel', this._docsTocUserScrollHandler);
      scroller.removeEventListener('touchstart', this._docsTocUserScrollHandler);
      scroller.removeEventListener('pointerdown', this._docsTocUserScrollHandler);
    }
    if (this._docsTocRaf) {
      const cancelFrame = window.cancelAnimationFrame || window.clearTimeout;
      cancelFrame(this._docsTocRaf);
    }
    if (this._docsTocRevealRaf) {
      const cancelFrame = window.cancelAnimationFrame || window.clearTimeout;
      cancelFrame(this._docsTocRevealRaf);
    }
    this._docsTocHeadings = [];
    this._docsTocScroller = null;
    this._docsTocScrollHandler = null;
    this._docsTocUserScrollHandler = null;
    this._docsTocRaf = 0;
    this._docsTocRevealRaf = 0;
    this._docsScrollTarget = null;
    this._docsPinnedAnchor = null;
  },
};
