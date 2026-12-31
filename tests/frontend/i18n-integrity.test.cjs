const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { ROOT, readRepo } = require('./helpers.cjs');

const LOCALES = ['zh-CN', 'en-US', 'ja-JP'];

function flattenDictionary(node, prefix = '', out = new Map()) {
  for (const [key, value] of Object.entries(node || {})) {
    const full = prefix ? `${prefix}.${key}` : key;
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      flattenDictionary(value, full, out);
    } else {
      out.set(full, value);
    }
  }
  return out;
}

function collectFiles(dir, extensions) {
  const results = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name);
    const rel = path.relative(ROOT, fullPath).replace(/\\/g, '/');
    if (entry.isDirectory()) {
      if (rel === 'frontend/js/vendor' || rel === 'frontend/tensorboard') continue;
      results.push(...collectFiles(fullPath, extensions));
    } else if (extensions.some(ext => entry.name.endsWith(ext))) {
      results.push({ fullPath, rel });
    }
  }
  return results;
}

test('all three locale dictionaries have identical keys, nonempty strings, and matching placeholders', () => {
  const flat = Object.fromEntries(LOCALES.map(locale => [
    locale,
    flattenDictionary(JSON.parse(readRepo(`frontend/i18n/${locale}.json`))),
  ]));
  const baseKeys = Array.from(flat['zh-CN'].keys());

  for (const locale of LOCALES) {
    const keys = new Set(flat[locale].keys());
    const missing = baseKeys.filter(key => !keys.has(key));
    const extra = Array.from(keys).filter(key => !flat['zh-CN'].has(key));
    assert.deepEqual(missing, [], `${locale} is missing keys`);
    assert.deepEqual(extra, [], `${locale} has extra keys`);
    for (const [key, value] of flat[locale]) {
      assert.equal(typeof value, 'string', `${locale}:${key} must be a string`);
      assert.ok(value.length > 0, `${locale}:${key} must not be empty`);
    }
  }

  const placeholderRe = /\{([A-Za-z0-9_]+)\}/g;
  for (const key of baseKeys) {
    const signatures = LOCALES.map(locale =>
      Array.from(new Set(Array.from(flat[locale].get(key).matchAll(placeholderRe), m => m[1]))).sort().join(',')
    );
    assert.equal(signatures[1], signatures[0], `Placeholder mismatch between zh-CN and en-US for ${key}`);
    assert.equal(signatures[2], signatures[0], `Placeholder mismatch between zh-CN and ja-JP for ${key}`);
  }
});

test('frontend references resolve to existing locale keys and contain no literal fallbacks', () => {
  const dicts = LOCALES.map(locale => flattenDictionary(JSON.parse(readRepo(`frontend/i18n/${locale}.json`))));
  const files = [
    { fullPath: path.join(ROOT, 'frontend/index.html'), rel: 'frontend/index.html' },
    ...collectFiles(path.join(ROOT, 'frontend/templates'), ['.html']),
    ...collectFiles(path.join(ROOT, 'frontend/js'), ['.js']),
  ];
  const refRe = /(?<![A-Za-z0-9_$])(?:this\.)?(t|T|tMonitor|trainingText|_setStepEstimateError)\(\s*(['"])([A-Za-z0-9_.-]+)\2\s*[,)]/g;
  const fallbackRe = /(?<![A-Za-z0-9_$])(?:this\.)?(t|T|tMonitor|trainingText|_datasetRepeatText|_setStepEstimateError)\(\s*(['"])([A-Za-z0-9_.-]+)\2\s*,\s*(['"`])([^'"`]+)\4/g;
  const notifyRefRe = /(?<![A-Za-z0-9_$.])text\(\s*(['"])([A-Za-z0-9_.-]+)\1\s*[,)]/g;
  const notifyFallbackRe = /(?<![A-Za-z0-9_$.])text\(\s*(['"])([A-Za-z0-9_.-]+)\1\s*,\s*(['"`])([^'"`]+)\3/g;

  const missingRefs = [];
  const literalFallbacks = [];
  let checkedCount = 0;

  for (const { fullPath, rel } of files) {
    const text = fs.readFileSync(fullPath, 'utf8');
    for (const match of text.matchAll(refRe)) {
      const [, fn, , rawKey] = match;
      let fullKey = rawKey;
      if (fn === 'T' && rel.startsWith('frontend/js/environment/')) {
        fullKey = `environment.${rawKey}`;
      } else if (!rawKey.includes('.')) {
        if (fn === 'tMonitor' || rel.startsWith('frontend/js/monitor/')) fullKey = `monitor.${rawKey}`;
        else if (rel === 'frontend/js/training/shape-preview.js') fullKey = `shapePreview.${rawKey}`;
        else if (rel.startsWith('frontend/js/regularization/')) fullKey = `regularization.${rawKey}`;
      }
      checkedCount++;
      for (let i = 0; i < LOCALES.length; i++) {
        if (!dicts[i].has(fullKey)) missingRefs.push(`${rel}:${fullKey}:${LOCALES[i]}`);
      }
    }
    for (const match of text.matchAll(fallbackRe)) {
      literalFallbacks.push(`${rel}: ${match[0]}`);
    }
    if (rel === 'frontend/js/shared/notifications.js') {
      for (const match of text.matchAll(notifyRefRe)) {
        const fullKey = `notifications.${match[2]}`;
        checkedCount++;
        for (let i = 0; i < LOCALES.length; i++) {
          if (!dicts[i].has(fullKey)) missingRefs.push(`${rel}:${fullKey}:${LOCALES[i]}`);
        }
      }
      for (const match of text.matchAll(notifyFallbackRe)) {
        literalFallbacks.push(`${rel}: ${match[0]}`);
      }
    }
  }

  assert.ok(checkedCount > 0, 'No translation references were checked');
  assert.deepEqual(missingRefs, [], `Missing translation keys: ${missingRefs.slice(0, 10).join(', ')}`);
  assert.deepEqual(literalFallbacks, [], `Found duplicate literal fallbacks: ${literalFallbacks.slice(0, 10).join(', ')}`);
});

test('backend coded errors exist in all locale dictionaries', () => {
  const dicts = Object.fromEntries(LOCALES.map(locale => [locale, JSON.parse(readRepo(`frontend/i18n/${locale}.json`))]));
  const backendFiles = [
    'backend/training/shape_preview.py',
    'backend/training/datasets/crop_preview.py',
    'backend/training/datasets/prompt_tags.py',
    'backend/training/config/config_import.py',
    'backend/training/config/network_config.py',
    'backend/training/config/krea2.py',
    'backend/training/config/training_config.py',
    'backend/training/preview/config.py',
    'backend/tagger/workspace.py',
    'backend/tagger/workspace_sources.py',
    'backend/tagger/workspace_tasks.py',
    'backend/server/routes/training.py',
    'backend/server/routes/tagger.py',
    'backend/server/routes/environment.py',
    'backend/server/routes/moss_acceleration.py',
    'backend/server/routes/lora_resize.py',
    'backend/lora_resize/service.py',
    'backend/monitor/routes.py',
  ];
  const codes = new Set();
  const ctorRe = /(?:ShapePreviewError|CropPreviewError|TaggerUserError|TaggerRuntimeError|TaggerNotFoundError|TaggerIndexError|LoraResizeError)\(\s*['"]([A-Za-z0-9_]+)['"]/g;
  const configRe = /(?:TrainingConfigError|PreviewConfigError)\([^)]*?\bcode\s*=\s*['"]([A-Za-z0-9_]+)['"]/g;
  const stepRe = /StepEstimateError\([^)]*?\bcode\s*=\s*['"]([A-Za-z0-9_]+)['"]/g;
  const dictRe = /['"]error_?[Cc]ode['"]\s*:\s*['"]([A-Za-z0-9_]+)['"]/g;

  for (const rel of backendFiles) {
    const text = readRepo(rel);
    for (const re of [ctorRe, configRe, stepRe, dictRe]) {
      for (const match of text.matchAll(re)) codes.add(match[1]);
    }
  }

  assert.ok(codes.size > 0, 'No backend error codes were checked');
  for (const locale of LOCALES) {
    const d = dicts[locale];
    const known = new Set([
      ...Object.keys(d.errors || {}),
      ...Object.keys(d.stepEstimate?.errors || {}),
      ...Object.keys(d.datasetRepeat?.errors || {}),
      ...Object.keys(d.control?.errors || {}),
      ...Object.keys(d.training?.errors || {}),
    ]);
    for (const code of codes) {
      assert.ok(known.has(code), `${locale} is missing localization for backend error code: ${code}`);
    }
  }
});

test('krea_locon_dropoutHint omits obsolete bypass-mode wording across all locales', () => {
  for (const locale of LOCALES) {
    const dict = JSON.parse(readRepo(`frontend/i18n/${locale}.json`));
    const hint = dict.field?.krea_locon_dropoutHint || '';
    assert.ok(hint.includes('DoRA'), `${locale} krea_locon_dropoutHint should explain DoRA conflict`);
    assert.ok(
      hint.includes('rank_dropout') && hint.includes('module_dropout'),
      `${locale} krea_locon_dropoutHint should mention rank_dropout and module_dropout`
    );
    assert.doesNotMatch(
      hint,
      /旁路|bypass|バイパス/i,
      `${locale} krea_locon_dropoutHint must not contain obsolete bypass-mode wording`
    );
  }
});

test('Krea 2 timestep hints cover krea2_shift and logsnr across all locales and shape-preview has no dead fp8_base key', () => {
  for (const locale of LOCALES) {
    const field = JSON.parse(readRepo(`frontend/i18n/${locale}.json`)).field || {};
    const sigHint = field.sigmoid_scaleHint_krea2 || '';
    const meanHint = field.logit_meanHint_krea2 || '';
    const stdHint = field.logit_stdHint_krea2 || '';
    assert.ok(sigHint.includes('krea2_shift'), `${locale} sigmoid_scaleHint_krea2 must mention krea2_shift`);
    assert.ok(meanHint.includes('logsnr'), `${locale} logit_meanHint_krea2 must mention logsnr`);
    assert.ok(stdHint.includes('logsnr'), `${locale} logit_stdHint_krea2 must mention logsnr`);
    for (const [k, v] of [['sigmoid_scaleHint_krea2', sigHint], ['logit_meanHint_krea2', meanHint], ['logit_stdHint_krea2', stdHint]]) {
      assert.ok(!v.includes('·'), `${locale} ${k} must not use middle dot`);
    }
  }
  assert.ok(!readRepo('frontend/js/training/shape-preview.js').includes("'fp8_base'"));
});

test('removed ameCORE environment i18n keys are cleaned across all locales while active keys remain', () => {
  const deadKeys = ['coreBuiltin', 'coreProfiles', 'amecoreTypeLabel', 'amecoreTypeValue'];
  const activeKeys = ['amecoreDesc', 'amecoreFullNameLabel', 'repositoryLabel', 'coreReady', 'coreNotReady'];
  for (const locale of LOCALES) {
    const env = JSON.parse(readRepo(`frontend/i18n/${locale}.json`)).environment || {};
    for (const dead of deadKeys) {
      assert.equal(Object.hasOwn(env, dead), false, `${locale} environment.${dead} should have been removed`);
    }
    for (const active of activeKeys) {
      assert.equal(typeof env[active], 'string', `${locale} environment.${active} must exist`);
      assert.ok(env[active].length > 0, `${locale} environment.${active} must not be empty`);
    }
  }
});
