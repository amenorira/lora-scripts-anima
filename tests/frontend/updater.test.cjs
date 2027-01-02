const test = require('node:test');
const assert = require('node:assert/strict');
const { loadFrontend, composeMixins, deferred } = require('./helpers.cjs');

test('updaterMixin opens modal immediately while preflighting, blocks stale apply on failure, and guards close/reopen races', async () => {
  const pending = [];
  const fetchUrls = [];
  const { window } = loadFrontend(['app/updater'], {
    window: { animaUrl: p => p },
    fetch: (url) => {
      fetchUrls.push(url);
      const d = deferred();
      pending.push(d);
      return d.promise;
    },
    URLSearchParams,
    setTimeout,
    clearTimeout,
    setInterval,
    clearInterval,
  });
  const app = composeMixins(window.updaterMixin, {
    locale: 'zh-CN',
    updateCheckInterval: '6h',
    t: k => k,
    toast: () => {},
  });
  app.updaterStatus = { has_update: true, can_apply: true, is_git: true, current_version: 'v1', target_version: 'v2' };

  // 1) Opening modal immediately opens dialog and hides stale confirm via updaterPreflighting
  const p1 = app.openUpdaterModal();
  assert.equal(app.updaterModalOpen, true);
  assert.equal(app.updaterPreflighting, true);
  assert.equal(app.updaterPreflightError, '');
  // Background non-preflight status refresh is skipped while preflighting
  assert.equal(await app.refreshUpdaterStatus({ handleNotices: false, preflight: false }), 'stale');
  // Applying while preflighting is blocked
  await app.confirmApplyUpdate();
  assert.equal(fetchUrls.length, 1);
  assert.match(fetchUrls[0], /preflight=1/);

  // 2) Closing and immediately reopening invalidates the first preflight even if it later fails
  app.closeUpdaterModal();
  assert.equal(app.updaterModalOpen, false);
  assert.equal(app.updaterPreflighting, false);
  const p2 = app.openUpdaterModal();
  assert.equal(app.updaterModalOpen, true);
  assert.equal(app.updaterPreflighting, true);
  assert.equal(fetchUrls.length, 2);

  // First preflight rejects late: must NOT poison the second open session
  pending[0].reject(new Error('stale network failure'));
  await p1;
  assert.equal(app.updaterPreflighting, true);
  assert.equal(app.updaterPreflightError, '');

  // Second preflight returns dirty worktree
  pending[1].resolve({
    ok: true,
    json: async () => ({
      status: 'success',
      data: { has_update: true, can_apply: false, is_git: true, dirty_files: ['backend/gui.py'], apply_block_reason: 'dirty_worktree' },
    }),
  });
  await p2;
  assert.equal(app.updaterPreflighting, false);
  assert.equal(app.updaterPreflightError, '');
  assert.equal(app.updaterStatus.can_apply, false);

  // 3) Preflight failure sets updaterPreflightError and blocks confirmApplyUpdate even if prior status had can_apply=true
  app.updaterStatus = { has_update: true, can_apply: true, is_git: true };
  const p3 = app.openUpdaterModal();
  pending[2].resolve({ ok: false, status: 500, json: async () => ({}) });
  await p3;
  assert.equal(app.updaterModalOpen, true);
  assert.equal(app.updaterPreflighting, false);
  assert.equal(app.updaterPreflightError, 'updater.preflightFailed');
  await app.confirmApplyUpdate();
  assert.equal(fetchUrls.length, 3); // no /api/updater/apply fired
});
