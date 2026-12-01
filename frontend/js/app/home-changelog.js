/* ================================================================
   home-changelog.js — Embedded Home changelog reader & image viewer
   Lazy-loads paginated changelog entries from /api/changelog and
   observes scroll state via IntersectionObserver (zero scroll-jank).
   ================================================================ */

window.homeChangelogMixin = {
  homeChangelogEntries: [],
  homeChangelogTotal: 0,
  homeChangelogHasMore: false,
  homeChangelogLoading: false,
  homeChangelogLoadingMore: false,
  homeChangelogError: '',
  homeChangelogLocale: '',
  homeChangelogEffectiveLocale: '',
  homeScrolledPastHero: false,
  homeLightboxOpen: false,
  homeLightboxSrc: '',
  homeLightboxAlt: '',
  _homeChangelogRequestId: 0,
  _homeChangelogAbort: null,
  _homeHeroObserver: null,

  _setupHomeHeroObserver() {
    if (this._homeHeroObserver || typeof IntersectionObserver !== 'function') return;
    if (typeof document === 'undefined' || typeof document.querySelector !== 'function') return;
    const sentinel = document.querySelector('[data-home-hero-sentinel]');
    const scroller = document.getElementById('mainContent');
    if (!sentinel) return;
    this._homeHeroObserver = new IntersectionObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      this.homeScrolledPastHero = !entry.isIntersecting && entry.boundingClientRect.top < (entry.rootBounds ? entry.rootBounds.top : 0);
    }, { root: scroller || null, threshold: 0 });
    this._homeHeroObserver.observe(sentinel);
  },

  async loadHomeChangelog(force = false) {
    this._setupHomeHeroObserver();
    const locale = this.locale || 'zh-CN';
    if (!force && this.homeChangelogLocale === locale && this.homeChangelogEntries.length > 0) {
      return;
    }

    if (this._homeChangelogAbort) {
      try { this._homeChangelogAbort.abort(); } catch (_) {}
      this._homeChangelogAbort = null;
    }

    const requestId = ++this._homeChangelogRequestId;
    const controller = typeof AbortController === 'function' ? new AbortController() : null;
    this._homeChangelogAbort = controller;
    this.homeChangelogLoading = true;
    this.homeChangelogLoadingMore = false;
    this.homeChangelogError = '';

    try {
      const url = `/api/changelog?locale=${encodeURIComponent(locale)}&offset=0&limit=8`;
      const response = await fetch(
        window.animaUrl(url),
        controller ? { signal: controller.signal } : undefined,
      );
      if (!response.ok) throw new Error('HTTP ' + response.status);
      const body = await response.json();
      if (body.status !== 'success' || !body.data) {
        throw new Error(body.message || this.t('home.changelogError'));
      }
      if (requestId !== this._homeChangelogRequestId) return;
      this.homeChangelogEntries = Array.isArray(body.data.entries) ? body.data.entries : [];
      this.homeChangelogTotal = Number(body.data.total) || this.homeChangelogEntries.length;
      this.homeChangelogHasMore = !!body.data.has_more;
      this.homeChangelogLocale = locale;
      this.homeChangelogEffectiveLocale = body.data.effective_locale || locale;
    } catch (error) {
      if (error && error.name === 'AbortError') return;
      if (requestId !== this._homeChangelogRequestId) return;
      this.homeChangelogError = this.t('home.changelogError');
    } finally {
      if (requestId === this._homeChangelogRequestId) {
        this.homeChangelogLoading = false;
        if (this._homeChangelogAbort === controller) this._homeChangelogAbort = null;
      }
    }
  },

  async loadMoreHomeChangelog() {
    if (this.homeChangelogLoading || this.homeChangelogLoadingMore || !this.homeChangelogHasMore) {
      return;
    }
    const locale = this.homeChangelogLocale || this.locale || 'zh-CN';
    const offset = this.homeChangelogEntries.length;
    const requestId = this._homeChangelogRequestId;
    this.homeChangelogLoadingMore = true;

    try {
      const url = `/api/changelog?locale=${encodeURIComponent(locale)}&offset=${offset}&limit=8`;
      const response = await fetch(window.animaUrl(url));
      if (!response.ok) throw new Error('HTTP ' + response.status);
      const body = await response.json();
      if (body.status !== 'success' || !body.data) {
        throw new Error(body.message || this.t('home.changelogError'));
      }
      if (requestId !== this._homeChangelogRequestId) return;
      const nextEntries = Array.isArray(body.data.entries) ? body.data.entries : [];
      this.homeChangelogEntries = this.homeChangelogEntries.concat(nextEntries);
      this.homeChangelogTotal = Number(body.data.total) || this.homeChangelogEntries.length;
      this.homeChangelogHasMore = !!body.data.has_more;
    } catch (_) {
      // Keep already-loaded entries intact; user can retry with the same button.
    } finally {
      if (requestId === this._homeChangelogRequestId) {
        this.homeChangelogLoadingMore = false;
      }
    }
  },

  isCurrentChangelogEntry(entry, index) {
    if (!entry) return false;
    const current = typeof this.displayVersion === 'function' ? this.displayVersion() : '';
    if (current && current !== '...' && current !== 'dev') {
      return entry.version === current;
    }
    return index === 0;
  },

  scrollHomeToTop() {
    const scroller = document.getElementById('mainContent');
    if (!scroller) return;
    const reduced = typeof window.matchMedia === 'function'
      && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (typeof scroller.scrollTo === 'function') {
      scroller.scrollTo({ top: 0, behavior: reduced ? 'auto' : 'smooth' });
    } else {
      scroller.scrollTop = 0;
    }
  },

  onHomeChangelogClick(event) {
    const img = event && event.target && typeof event.target.closest === 'function'
      ? event.target.closest('img.home-changelog-img')
      : null;
    if (!img) return;
    const src = img.getAttribute('src') || img.src || '';
    if (!src) return;
    this.homeLightboxSrc = src;
    this.homeLightboxAlt = img.getAttribute('alt') || '';
    this.homeLightboxOpen = true;
  },

  closeHomeLightbox() {
    this.homeLightboxOpen = false;
  },

  clearHomeLightbox() {
    if (this.homeLightboxOpen) return;
    this.homeLightboxSrc = '';
    this.homeLightboxAlt = '';
  },
};
