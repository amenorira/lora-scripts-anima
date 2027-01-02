const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, deferred, createMemoryStorage } = require('./helpers.cjs');

function runtime(saved = 'en-US') {
  const requests = [], events = [], scripts = [];
  const storage = new Map(saved ? [['anima-locale', saved]] : []);
  const context = loadFrontend(['shared/i18n'], {
    window: { dispatchEvent: event => events.push(event) },
    document: { documentElement: { lang: 'en' }, createElement: () => ({}), head: { appendChild: script => scripts.push(script) } },
    navigator: { language: 'en-US' },
    localStorage: { getItem: key => storage.get(key) || null, setItem: (key, value) => storage.set(key, value) },
    CustomEvent: class { constructor(type, options) { this.type = type; this.detail = options.detail; } },
    console: { warn() {} },
    fetch(url) {
      const pending = deferred();
      requests.push({ locale: url.match(/([^/]+)\.json$/)[1], pending, settled: false });
      return pending.promise;
    },
  });
  const take = locale => {
    const request = requests.find(request => request.locale === locale && !request.settled);
    assert.ok(request, 'expected pending request for ' + locale);
    request.settled = true;
    return request.pending;
  };
  return { context, i18n: context.window.I18N, requests, events, scripts, storage,
    respond(locale, label = locale) { take(locale).resolve({ ok: true, json: async () => ({ common: { label } }) }); },
    fail(locale) { take(locale).resolve({ ok: false, status: 503 }); },
  };
}


test('translation parameters are literal, repeatable and never written into the locale cache', async () => {
  const h = runtime();
  h.respond('en-US', '{tag} {n} {tag} {missing}'); await h.i18n.ready;
  assert.equal(h.context.window.t('common.label', null, {tag: '$&{n}', n: 0}), '$&{n} 0 $&{n} {missing}');
  assert.equal(h.i18n.t('common.label'), '{tag} {n} {tag} {missing}');
  assert.equal(h.i18n.t('missing', 'Count {n}', {n: 2}), 'Count 2');
});

test('out-of-order language responses cannot overwrite a later choice', async () => {
  const h = runtime(); h.respond('en-US'); await h.i18n.ready;
  const older = h.i18n.setLocale('zh-CN');
  await Promise.resolve();
  const newer = h.i18n.setLocale('ja-JP');
  await Promise.resolve();
  h.respond('ja-JP'); assert.equal(await newer, true);
  h.respond('zh-CN'); assert.equal(await older, false);
  assert.equal(h.i18n.getLocale(), 'ja-JP');
  assert.equal(h.context.document.documentElement.lang, 'ja-JP');
  assert.equal(h.i18n.t('common.label'), 'ja-JP');
  assert.equal(h.events.length, 1);
});


test('a failed selection preserves current messages and can retry without a poisoned pending request', async () => {
  const h = runtime(); h.respond('en-US'); await h.i18n.ready;
  const failure = h.i18n.setLocale('zh-CN'); await Promise.resolve();
  h.fail('zh-CN'); assert.equal(await failure, false);
  assert.equal(h.i18n.t('common.label'), 'en-US');
  assert.equal(h.context.document.documentElement.lang, 'en-US');
  assert.equal(h.events.length, 0);
  const retry = h.i18n.setLocale('zh-CN'); await Promise.resolve();
  assert.equal(h.requests.filter(request => request.locale === 'zh-CN').length, 2);
  h.respond('zh-CN'); assert.equal(await retry, true);
  assert.equal(h.context.document.documentElement.lang, 'zh-CN');
});

test('startup uses the loaded locale and falls back to English when it fails', async () => {
  const saved = runtime('ja-JP');
  saved.respond('ja-JP'); await saved.i18n.ready;
  assert.equal(saved.context.document.documentElement.lang, 'ja-JP');

  const fallback = runtime('zh-CN');
  fallback.fail('zh-CN');
  await new Promise(setImmediate);
  fallback.respond('en-US'); await fallback.i18n.ready;
  assert.equal(fallback.context.document.documentElement.lang, 'en-US');
});

test('i18n startup fetches only the active locale JSON without preloading unused locales', async () => {
  const fetched = [];
  const storage = createMemoryStorage();
  storage.setItem('anima-locale', 'zh-CN');
  const { window } = loadFrontend(['shared/i18n'], {
    window: { dispatchEvent() {} },
    document: { documentElement: { lang: 'zh-CN' } },
    navigator: { language: 'zh-CN' },
    localStorage: storage,
    CustomEvent: class { constructor(type, opts) { this.type = type; this.detail = opts?.detail; } },
    fetch: async url => {
      fetched.push(url);
      return { ok: true, json: async () => ({ common: { ok: 'OK' } }) };
    },
  });
  await window.I18N.ready;
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(fetched, ['/anima-ui/i18n/zh-CN.json']);
  await window.I18N.setLocale('en-US');
  assert.deepEqual(fetched, ['/anima-ui/i18n/zh-CN.json', '/anima-ui/i18n/en-US.json']);
});
