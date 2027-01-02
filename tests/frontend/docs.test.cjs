const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins } = require('./helpers.cjs');

test('docs dialog clears HTML only after close completes', () => {
  const { window } = loadFrontend(['docs/index']);
  const docsApp = composeMixins(window.docsMixin, {
    parameterDocOpen: true,
    parameterDocHtml: '<p>Guide</p>',
    parameterDocError: '',
    _parameterDocRequestId: 0,
    _parameterDocAbortController: null,
    parameterDocLoading: false,
  });
  docsApp.closeParameterDoc();
  assert.equal(docsApp.parameterDocHtml, '<p>Guide</p>');
  docsApp.parameterDocOpen = true;
  docsApp.clearParameterDocContent();
  assert.equal(docsApp.parameterDocHtml, '<p>Guide</p>');
  docsApp.parameterDocOpen = false;
  docsApp.clearParameterDocContent();
  assert.equal(docsApp.parameterDocHtml, '');
});

test('docsMixin supports section search ranking, hash sync, and modal history navigation', async () => {
  const pushed = [];
  const replaced = [];
  const navigated = [];
  const loc = { hash: '#docs?doc=timesteps&anchor=compatibility' };
  const { window } = loadFrontend(['docs/index'], {
    window: {
      location: loc,
      history: {
        state: {},
        pushState(state, _title, url) { pushed.push({ state, url }); loc.hash = url; },
        replaceState(state, _title, url) { replaced.push({ state, url }); loc.hash = url; },
      },
      animaUrl: p => p,
    },
    URLSearchParams,
    AbortController,
  });

  const app = composeMixins(window.docsMixin, {
    locale: 'zh-CN',
    currentRoute: 'docs',
    _historyIndex: 2,
    t: (key, fallback) => ({
      'docs.documents.optimizers.title': '优化器',
      'docs.documents.timesteps.title': '时间步',
      'docs.documents.lora-plus.title': 'LoRA+',
      'docs.documents.optimizers.summary': '优化器选择与默认值',
      'docs.documents.timesteps.summary': '时间步采样与权重',
    }[key] || fallback || key),
    navigate(route, params) { navigated.push({ route, params }); },
    $nextTick() {},
  });

  // 1. Parse and sync URL hash
  assert.deepEqual({ ...app._parseDocsHash() }, { doc: 'timesteps', anchor: 'compatibility' });
  app._syncDocsHash('optimizers', 'prodigy-options', 'push');
  assert.equal(loc.hash, '#docs?doc=optimizers&anchor=prodigy-options');
  assert.equal(pushed.length, 1);
  assert.equal(app._historyIndex, 3);

  // 2. Search ranks exact code token ahead of body text mentions
  app._docsSearchIndexLocale = 'zh-CN';
  app._docsSearchIndex = [
    { slug: 'timesteps', anchor: 'quick', level: 2, heading: '概览', codes: [], text: '正文顺带提到 d_coef 参数' },
    { slug: 'optimizers', anchor: 'prodigy-options', level: 3, heading: 'Prodigy 专用参数', codes: ['d_coef', 'safeguard_warmup'], text: '控制步长尺度增长幅度' },
  ];
  app.onDocsSearchInput('d_coef');
  assert.equal(app.docsSearchResults.length, 2);
  assert.equal(app.docsSearchResults[0].slug, 'optimizers');
  assert.equal(app.docsSearchResults[0].anchor, 'prodigy-options');

  // 3. Modal history stack & open in full page
  app.currentRoute = 'train-anima';
  app._docsContentCache['zh-CN:optimizers'] = { slug: 'optimizers', locale: 'zh-CN', html: '<h3 id="prodigy-options">Prodigy</h3><p>Body</p>' };
  app._docsContentCache['zh-CN:lora-plus'] = { slug: 'lora-plus', locale: 'zh-CN', html: '<h1 id="guide-title">LoRA+</h1><p>Body</p>' };
  app._parameterDocSection = html => html;
  await app.openParameterDoc('optimizers', 'prodigy-options');
  assert.equal(app.parameterDocHistory.length, 0);
  await app.openParameterDoc('lora-plus', 'guide-title', { pushHistory: true });
  assert.deepEqual(JSON.parse(JSON.stringify(app.parameterDocHistory)), [{ slug: 'optimizers', anchor: 'prodigy-options' }]);
  assert.equal(app.parameterDocSlug, 'lora-plus');
  app.backParameterDoc();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(app.parameterDocSlug, 'optimizers');
  assert.equal(app.parameterDocAnchor, 'prodigy-options');
  assert.equal(app.parameterDocHistory.length, 0);

  app.openParameterDocInFullPage();
  assert.equal(app.parameterDocOpen, false);
  assert.deepEqual(JSON.parse(JSON.stringify(navigated)), [{ route: 'docs', params: { doc: 'optimizers', anchor: 'prodigy-options' } }]);
});

test('docsMixin clears stale search index on locale change and retries after failure', async () => {
  let calls = 0;
  const { window } = loadFrontend(['docs/index'], {
    window: { animaUrl: p => p },
    fetch: async () => {
      calls += 1;
      if (calls === 1) throw new Error('offline');
      return {
        ok: true,
        json: async () => ({
          status: 'success',
          data: { locale: 'en-US', sections: [{ slug: 'optimizers', anchor: 'prodigy', level: 2, heading: 'Prodigy', codes: ['d_coef'], text: 'Auto step' }] },
        }),
      };
    },
    URLSearchParams,
    AbortController,
  });
  const app = composeMixins(window.docsMixin, {
    locale: 'en-US',
    t: (_k, fb) => fb || '',
  });
  app._docsSearchIndexLocale = 'zh-CN';
  app._docsSearchIndex = [{ slug: 'optimizers', anchor: 'old', level: 2, heading: '旧索引', codes: [], text: '旧语言' }];
  await app.ensureDocsSearchIndex();
  assert.equal(app._docsSearchIndexLocale, '');
  assert.equal(app._docsSearchIndex.length, 0);
  await app.ensureDocsSearchIndex();
  assert.equal(app._docsSearchIndexLocale, 'en-US');
  assert.equal(app._docsSearchIndex.length, 1);
});
