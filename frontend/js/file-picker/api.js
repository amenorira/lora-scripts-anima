/* Built-in file/folder browser HTTP client layer.
 * Isolates /api/fs/* and legacy /api/get_files?pick_type=state-dir transport details.
 */
(() => {
  async function requestOk(url, options, fallbackMsg) {
    const res = await fetch(window.animaUrl(url), options);
    const body = await res.json().catch(() => ({}));
    if (!res.ok || body.status !== 'success') {
      throw new Error((body && body.message) || fallbackMsg || ('HTTP ' + res.status));
    }
    return body;
  }

  async function fetchRoots() {
    const body = await requestOk('/api/fs/roots').catch(() => null);
    return body && body.data ? body.data : null;
  }

  async function fetchSmartStates() {
    const body = await requestOk('/api/get_files?pick_type=state-dir');
    return body.data || {};
  }

  async function fetchDirectory({ path, mode, exts, showAll, recursive, includeRoots }) {
    const params = new URLSearchParams({
      path,
      mode,
      show_all: showAll ? 'true' : 'false',
      recursive: recursive ? 'true' : 'false',
    });
    if (includeRoots) params.set('include_roots', 'true');
    if (exts && exts.length) params.set('exts', exts.join(','));
    const body = await requestOk('/api/fs/list?' + params.toString());
    return body.data || {};
  }

  async function fetchDirStats(paths) {
    const res = await fetch(window.animaUrl('/api/fs/dir_stats'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ paths: (paths || []).slice(0, 40) }),
    });
    if (!res.ok) return null;
    const body = await res.json().catch(() => ({}));
    return body && body.data && typeof body.data.stats === 'object' ? body.data.stats : null;
  }

  async function createFolder(parent, name, fallbackMsg) {
    const body = await requestOk('/api/fs/mkdir', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ parent, name }),
    }, fallbackMsg);
    return body.data && typeof body.data === 'object' ? body.data : body;
  }

  window.filePickerApi = { fetchRoots, fetchSmartStates, fetchDirectory, fetchDirStats, createFolder };
})();
