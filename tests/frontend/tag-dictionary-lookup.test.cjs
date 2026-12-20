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
