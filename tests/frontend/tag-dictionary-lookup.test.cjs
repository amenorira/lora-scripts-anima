const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins, createMemoryStorage } = require('./helpers.cjs');

test('tagDictionaryLookupTags skips version bump on all-null miss batches while still refreshing trigger guesses', async () => {
  const posted = [];
  let activeWorker = null;
  class MockWorker {
    constructor(url) {
      this.url = url;
      this.onmessage = null;
      this.onerror = null;
      activeWorker = this;
    }
    postMessage(payload) {
      posted.push(payload);
    }
    terminate() {}
  }

  const { window } = loadFrontend('tag-dictionary/index', {
    window: { location: { protocol: 'http:', host: '127.0.0.1:7860', hostname: '127.0.0.1', pathname: '/' } },
    Worker: MockWorker,
    localStorage: createMemoryStorage(),
    setTimeout,
    clearTimeout,
  });

  let triggerRefreshes = 0;
  const app = composeMixins(window.tagDictionaryMixin, {
    locale: 'zh-CN',
    currentRoute: 'tagEditor',
    tagDictionarySyncChips() {},
    refreshPromptWorkbenchTriggerGuesses() { triggerRefreshes++; },
  });

  app._tdStartWorker();
  assert.ok(activeWorker);
  activeWorker.onmessage({ data: { type: 'READY_CORE' } });
  assert.equal(app.tagDictionaryReady, true);
  const initialVersion = app.tagDictionaryVersion;

  // All-null miss batch: must cache nulls and refresh trigger guesses, without bumping tagDictionaryVersion.
  app.tagDictionaryLookupTags(['custom_trigger_a', 'custom_trigger_b']);
  const missReq = posted.at(-1);
  assert.equal(missReq.type, 'LOOKUP_BATCH');
  assert.deepEqual(Array.from(missReq.tags), ['custom_trigger_a', 'custom_trigger_b']);
  activeWorker.onmessage({ data: { type: 'LOOKUP_RESULT', id: missReq.id, results: [null, null] } });
  await new Promise(resolve => setImmediate(resolve));

  assert.equal(app.tagDictionaryVersion, initialVersion, 'all-miss batch must not bump tagDictionaryVersion');
  assert.equal(triggerRefreshes, 1, 'trigger guess refresh must still run so null misses resolve');
  assert.equal(app.tagDictionaryLookupResultFor('custom_trigger_a'), null);
  assert.equal(app.tagDictionaryLookupResultFor('custom_trigger_b'), null);

  // Repeat lookup of cached misses does not issue another worker request.
  const postedCount = posted.length;
  app.tagDictionaryLookupTags(['custom_trigger_a', 'custom_trigger_b']);
  assert.equal(posted.length, postedCount);

  // Batch with at least one hit increments tagDictionaryVersion and refreshes trigger guesses.
  app.tagDictionaryLookupTags(['1girl', 'custom_trigger_c']);
  const hitReq = posted.at(-1);
  assert.equal(hitReq.type, 'LOOKUP_BATCH');
  activeWorker.onmessage({
    data: {
      type: 'LOOKUP_RESULT',
      id: hitReq.id,
      results: [{ canonical: '1girl', animaTag: '1girl', category: 0, translation: '1女孩' }, null],
    },
  });
  await new Promise(resolve => setImmediate(resolve));

  assert.equal(app.tagDictionaryVersion, initialVersion + 1);
  assert.equal(triggerRefreshes, 2);
  assert.equal(app.tagDictionaryMetaFor('1girl')?.translation, '1女孩');
  assert.equal(app.tagDictionaryLookupResultFor('custom_trigger_c'), null);
});

test('tag-dictionary lib builds index, searches exact/prefix/alias/contains and formats counts', () => {
  const { window } = loadFrontend(['tag-dictionary/lib']);
  const dict = window.TagDictionary;
  const records = [
    ['long_hair', '长发', 0, 3600000, 'longhair|flowing_hair'],
    ['long_sleeves', '长袖', 0, 580000, ''],
    ['silver_hair', '银发', 0, 187000, 'white-ish_hair'],
    ['foo_artist', '某画师', 1, 12000, ''],
  ];
  const index = dict.createIndex(records);

  const exact = dict.search(index, 'long hair', 5);
  assert.equal(exact[0].canonical, 'long_hair');
  assert.equal(exact[0].match, 'canonical');
  assert.equal(exact[0].animaTag, 'long hair');

  const prefix = dict.search(index, 'long_', 5);
  assert.deepEqual(Array.from(prefix.map(r => r.canonical)), ['long_hair', 'long_sleeves']);

  const alias = dict.search(index, 'flowing hair', 5);
  assert.equal(alias[0].canonical, 'long_hair');
  assert.equal(alias[0].match, 'alias');

  const contains = dict.search(index, 'lver', 5);
  assert.equal(contains[0].canonical, 'silver_hair');
  assert.equal(contains[0].match, 'contains');

  const artist = dict.search(index, '@foo_artist', 5);
  assert.equal(artist[0].animaTag, '@foo artist');

  assert.equal(dict.formatCount(3600000), '3.6M');
  assert.equal(dict.formatCount(580000), '580K');
  assert.equal(dict.formatCount(12500), '12.5K');
  assert.equal(dict.formatCount(187), '187');
  assert.equal(dict.formatCount(0), '');
});
