const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins, response } = require('./helpers.cjs');

test('homeChangelogMixin loads paginated entries, reloads on locale switch, and opens image lightbox', async () => {
  const requests = [];
  const { window } = loadFrontend('app/home-changelog', {
    window: { location: { protocol: 'http:', host: '127.0.0.1:12333', hostname: '127.0.0.1', pathname: '/sub/' } },
    document: { baseURI: 'http://127.0.0.1:12333/sub/', querySelector: () => null, getElementById: () => null },
    URL,
    fetch: async (url) => {
      requests.push(url);
      if (url.includes('offset=0')) {
        const isJa = url.includes('locale=ja-JP');
        return response({
          locale: isJa ? 'ja-JP' : 'zh-CN',
          effective_locale: isJa ? 'en-US' : 'zh-CN',
          total: 3,
          offset: 0,
          limit: 8,
          has_more: true,
          entries: [
            { id: 'r1', version: 'v26.1129.13b58', date: '2026-11-29', html: '<p>Entry 1</p>' },
          ],
        });
      }
      return response({
        locale: 'zh-CN',
        effective_locale: 'zh-CN',
        total: 3,
        offset: 1,
        limit: 8,
        has_more: false,
        entries: [
          { id: 'r2', version: 'v26.1129.0fbe4', date: '2026-11-29', html: '<p>Entry 2</p>' },
        ],
      });
    },
  });

  const vm = composeMixins({
    locale: 'zh-CN',
    t: (k) => k,
    displayVersion: () => 'v26.1129.13b58',
  }, window.homeChangelogMixin);

  await vm.loadHomeChangelog();
  assert.equal(requests[0], '/sub/api/changelog?locale=zh-CN&offset=0&limit=8');
  assert.equal(vm.homeChangelogEntries.length, 1);
  assert.equal(vm.homeChangelogHasMore, true);
  assert.equal(vm.isCurrentChangelogEntry(vm.homeChangelogEntries[0], 0), true);

  await vm.loadMoreHomeChangelog();
  assert.equal(requests[1], '/sub/api/changelog?locale=zh-CN&offset=1&limit=8');
  assert.equal(vm.homeChangelogEntries.length, 2);
  assert.equal(vm.homeChangelogHasMore, false);

  // Switching to ja-JP reloads and exposes English fallback locale.
  vm.locale = 'ja-JP';
  await vm.loadHomeChangelog(true);
  assert.equal(requests[2], '/sub/api/changelog?locale=ja-JP&offset=0&limit=8');
  assert.equal(vm.homeChangelogEffectiveLocale, 'en-US');

  // Clicking a changelog image opens the lightbox and close resets it.
  const img = { getAttribute: (attr) => (attr === 'src' ? '/api/docs/assets/images/demo.jpg' : 'Demo caption') };
  vm.onHomeChangelogClick({ target: { closest: (sel) => (sel === 'img.home-changelog-img' ? img : null) } });
  assert.equal(vm.homeLightboxOpen, true);
  assert.equal(vm.homeLightboxSrc, '/api/docs/assets/images/demo.jpg');
  assert.equal(vm.homeLightboxAlt, 'Demo caption');

  vm.closeHomeLightbox();
  assert.equal(vm.homeLightboxOpen, false);
});
