const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const { readFrontend } = require('./helpers.cjs');

function createHomeChangelogEnv({ fetchImpl, currentVersion = 'v26.1229.2b052' }) {
  const windowObj = {
    animaUrl: (url) => url,
    matchMedia: () => ({ matches: true }),
  };
  const context = vm.createContext({
    window: windowObj,
    fetch: fetchImpl,
    URLSearchParams,
    AbortController,
  });
  vm.runInContext(readFrontend('app/home-changelog'), context, { filename: 'home-changelog.js' });

  const mixin = windowObj.homeChangelogMixin;
  const instance = Object.create(null);
  for (const key of Object.keys(mixin)) {
    const desc = Object.getOwnPropertyDescriptor(mixin, key);
    Object.defineProperty(instance, key, desc);
  }
  instance.locale = 'zh-CN';
  instance.updaterHasVisibleUpdate = false;
  instance.updaterPendingEntries = [];
  instance.updaterPendingCommits = [];
  instance.updaterJustUpdatedVersion = '';
  instance.updaterStatus = null;
  instance.displayVersion = () => currentVersion;
  instance.t = (k) => k;
  return instance;
}

test('loads full lightweight index with current release html and lazily fetches older releases once', async () => {
  const requestedUrls = [];
  const app = createHomeChangelogEnv({
    fetchImpl: async (url) => {
      requestedUrls.push(url);
      if (url.startsWith('/api/changelog/index')) {
        return {
          ok: true,
          json: async () => ({
            status: 'success',
            data: {
              locale: 'zh-CN',
              effective_locale: 'zh-CN',
              total: 2,
              entries: [
                {
                  id: 'rel-0-v26-1229-2b052',
                  version: 'v26.1229.2b052',
                  date: '2026-12-29',
                  summary: '训练监控升级',
                  html: '<p>Current body</p>',
                },
                {
                  id: 'rel-1-v25-1201-00001',
                  version: 'v25.1201.00001',
                  date: '2025-12-01',
                  summary: '更早版本摘要',
                },
              ],
            },
          }),
        };
      }
      if (url.startsWith('/api/changelog/entry/rel-1-v25-1201-00001')) {
        return {
          ok: true,
          json: async () => ({
            status: 'success',
            data: {
              entry: {
                id: 'rel-1-v25-1201-00001',
                version: 'v25.1201.00001',
                date: '2025-12-01',
                summary: '更早版本摘要',
                html: '<p>Older body</p>',
              },
            },
          }),
        };
      }
      throw new Error('Unexpected url: ' + url);
    },
  });

  await app.loadHomeChangelog();
  assert.equal(requestedUrls.length, 1);
  assert.match(requestedUrls[0], /^\/api\/changelog\/index\?.*version=v26\.1229\.2b052/);
  assert.equal(app.homeSelectedReleaseId, 'history:rel-0-v26-1229-2b052');
  assert.equal(app.homeCanJumpToCurrent, false);
  assert.equal(app.homeSelectedReleaseEntry.html, '<p>Current body</p>');

  // Same year keeps MM-DD; cross-year includes YY-MM-DD.
  assert.equal(app.formatHomeShortDate('2026-12-29'), '12-29');
  assert.equal(app.formatHomeShortDate('2025-12-01'), '25-12-01');

  // Selecting older entry fetches body on demand and enables jump-to-current.
  app.selectHomeRelease('history:rel-1-v25-1201-00001');
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(requestedUrls.length, 2);
  assert.equal(app.homeCanJumpToCurrent, true);
  assert.equal(app.homeSelectedReleaseEntry.html, '<p>Older body</p>');

  // Jump back to current and revisit older entry: cached html prevents duplicate fetch.
  app.jumpToCurrentHomeRelease();
  assert.equal(app.homeSelectedReleaseId, 'history:rel-0-v26-1229-2b052');
  assert.equal(app.homeCanJumpToCurrent, false);

  app.selectHomeRelease('history:rel-1-v25-1201-00001');
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(requestedUrls.length, 2);
});

test('aborts stale entry request when switching back to cached entry and recovers via retry', async () => {
  let rejectPending = null;
  let abortedSignal = null;
  let failOnce = true;

  const app = createHomeChangelogEnv({
    fetchImpl: (url, opts) => {
      if (url.startsWith('/api/changelog/index')) {
        return Promise.resolve({
          ok: true,
          json: async () => ({
            status: 'success',
            data: {
              locale: 'zh-CN',
              effective_locale: 'zh-CN',
              entries: [
                { id: 'rel-0', version: 'v26.1229.2b052', date: '2026-12-29', summary: '当前', html: '<p>Cur</p>' },
                { id: 'rel-1', version: 'v26.1227.0d880', date: '2026-12-27', summary: '旧版' },
              ],
            },
          }),
        });
      }
      if (url.startsWith('/api/changelog/entry/rel-1')) {
        if (rejectPending === null) {
          abortedSignal = opts && opts.signal;
          return new Promise((_, reject) => {
            rejectPending = reject;
          });
        }
        if (failOnce) {
          failOnce = false;
          return Promise.resolve({ ok: false, status: 500 });
        }
        return Promise.resolve({
          ok: true,
          json: async () => ({
            status: 'success',
            data: { entry: { id: 'rel-1', version: 'v26.1227.0d880', date: '2026-12-27', html: '<p>Recovered</p>' } },
          }),
        });
      }
      throw new Error('Unexpected url: ' + url);
    },
  });

  await app.loadHomeChangelog();
  app.selectHomeRelease('history:rel-1');
  assert.equal(app.homeChangelogEntryLoading, true);

  // Switching back to cached entry aborts the in-flight request and ignores its later rejection.
  app.selectHomeRelease('history:rel-0');
  assert.equal(abortedSignal && abortedSignal.aborted, true);
  assert.equal(app.homeChangelogEntryLoading, false);
  rejectPending(new Error('network glitch'));
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(app.homeChangelogEntryError, '');

  // Re-selecting hits transient 500, then retry recovers cleanly.
  app.selectHomeRelease('history:rel-1');
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(app.homeChangelogEntryError, 'home.changelogError');

  app.retrySelectedHomeEntry();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(app.homeChangelogEntryError, '');
  assert.equal(app.homeSelectedReleaseEntry.html, '<p>Recovered</p>');
});

test('preserves selected older release across locale switch and loads localized body', async () => {
  const seenLocales = [];
  const app = createHomeChangelogEnv({
    fetchImpl: async (url) => {
      const parsed = new URL('http://local' + url);
      const locale = parsed.searchParams.get('locale');
      seenLocales.push(`${parsed.pathname}:${locale}`);
      if (parsed.pathname === '/api/changelog/index') {
        return {
          ok: true,
          json: async () => ({
            status: 'success',
            data: {
              locale,
              effective_locale: locale,
              entries: [
                { id: 'rel-0', version: 'v26.1229.2b052', date: '2026-12-29', summary: locale, html: `<p>Cur ${locale}</p>` },
                { id: 'rel-1', version: 'v26.1227.0d880', date: '2026-12-27', summary: locale },
              ],
            },
          }),
        };
      }
      return {
        ok: true,
        json: async () => ({
          status: 'success',
          data: { entry: { id: 'rel-1', version: 'v26.1227.0d880', date: '2026-12-27', html: `<p>Old ${locale}</p>` } },
        }),
      };
    },
  });

  await app.loadHomeChangelog();
  app.selectHomeRelease('history:rel-1');
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(app.homeSelectedReleaseEntry.html, '<p>Old zh-CN</p>');

  app.locale = 'en-US';
  await app.loadHomeChangelog(true);
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(app.homeSelectedReleaseId, 'history:rel-1');
  assert.equal(app.homeSelectedReleaseEntry.html, '<p>Old en-US</p>');
  assert.deepEqual(seenLocales, [
    '/api/changelog/index:zh-CN',
    '/api/changelog/entry/rel-1:zh-CN',
    '/api/changelog/index:en-US',
    '/api/changelog/entry/rel-1:en-US',
  ]);
});
