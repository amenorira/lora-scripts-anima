/* Built-in file/folder browser pure model: mode table, path utilities,
 * filtering/sorting and selection calculation. Zero DOM / network side effects.
 */
(() => {
  const IMAGE_EXTS = new Set(['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif', '.tiff', '.tif']);
  const MODEL_EXTS = ['.safetensors', '.ckpt', '.pt', '.pth'];
  const TEXT_EXTS = ['.txt', '.md', '.json', '.toml', '.yaml', '.yml'];

  const MODES = {
    'model-file': {
      root: './models', apiMode: 'file', isDir: false, exts: MODEL_EXTS,
      sidebarRoots: ['models', 'output'], canMkdir: false, datasetStats: false, metaCol: 'size',
    },
    'model-saved-file': {
      root: './output', apiMode: 'file', isDir: false, exts: MODEL_EXTS,
      sidebarRoots: ['models', 'output'], canMkdir: false, datasetStats: false, metaCol: 'size',
    },
    'text-file': {
      root: './config', apiMode: 'file', isDir: false, exts: TEXT_EXTS,
      sidebarRoots: ['config', 'train'], canMkdir: false, datasetStats: false, metaCol: 'size',
    },
    'train-dir': {
      root: './train', apiMode: 'dir', isDir: true, exts: null,
      sidebarRoots: ['train'], canMkdir: true, datasetStats: true, metaCol: 'wide',
    },
    'reg-dir': {
      root: './train/regularization', apiMode: 'dir', isDir: true, exts: null,
      sidebarRoots: ['train'], canMkdir: true, datasetStats: true, metaCol: 'wide',
    },
    'output-dir': {
      root: './output', apiMode: 'dest-dir', isDir: true, exts: null,
      sidebarRoots: ['output'], canMkdir: true, datasetStats: false, metaCol: 'none',
    },
    'state-dir': {
      root: '__SMART_STATES__', apiMode: 'state', isDir: true, exts: null,
      sidebarRoots: ['__SMART_STATES__', 'output'], canMkdir: false, datasetStats: false, metaCol: 'none',
    },
  };

  const nameCollator = typeof Intl !== 'undefined' && Intl.Collator
    ? new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' })
    : null;

  function getMode(kind) {
    return MODES[kind] || MODES['model-file'];
  }

  function resolveKind(key, role) {
    if (role === 'file-output-dir' || key === 'output_dir') return 'output-dir';
    if (role === 'file-folder') {
      if (key === 'reg_data_dir') return 'reg-dir';
      if (key === 'resume') return 'state-dir';
      return 'train-dir';
    }
    if (role === 'state-dir' || role === 'file-state') return 'state-dir';
    if (role === 'text-file' || role === 'file-text') return 'text-file';
    if (role === 'file-model-saved' || role === 'file-lora') return 'model-saved-file';
    return 'model-file';
  }

  function normalizePath(p) {
    let s = String(p || '').trim().replace(/\\/g, '/').replace(/^\.\//, '');
    s = s.replace(/^[a-z](?=:\/|$)/, c => c.toUpperCase());
    if (s.length > 1 && s.endsWith('/') && !/^[A-Za-z]:\/$/.test(s)) return s.replace(/\/+$/, '');
    return s;
  }

  function parentDirOf(rawPath) {
    let p = String(rawPath || '').trim().replace(/\\/g, '/');
    if (!p || p === '/' || /^[A-Za-z]:\/?$/.test(p)) return '';
    p = p.replace(/\/+$/, '');
    const idx = p.lastIndexOf('/');
    if (idx < 0) return '';
    if (idx === 0) return '/';
    const parent = p.slice(0, idx);
    return /^[A-Za-z]:$/.test(parent) ? parent + '/' : parent;
  }

  function initialBrowsePath(kind, rawCur) {
    const mode = getMode(kind);
    if (kind === 'state-dir') return '__SMART_STATES__';
    if (!rawCur) return mode.root;
    let norm = String(rawCur).replace(/\\/g, '/');
    if (/^[A-Za-z]:$/.test(norm)) norm += '/';
    else if (norm.length > 1 && !/^[A-Za-z]:\/$/.test(norm)) norm = norm.replace(/\/+$/, '');

    if (kind === 'output-dir') return norm || mode.root;
    if (!mode.isDir) return parentDirOf(norm) || mode.root;
    if (normalizePath(norm) === normalizePath(mode.root)) return mode.root;
    if (norm === '/' || /^[A-Za-z]:\/$/.test(norm)) return norm;
    return parentDirOf(norm) || mode.root;
  }

  function defaultBreadcrumbs(path, smartLabel) {
    if (path === '__SMART_STATES__') {
      return [{ label: smartLabel || 'States', path: '__SMART_STATES__' }];
    }
    const clean = String(path || '').replace(/\\/g, '/');
    if (!clean) return [];
    if (clean.startsWith('/')) {
      const segs = clean.split('/').filter(Boolean);
      const crumbs = [{ label: '/', path: '/' }];
      let acc = '';
      for (const seg of segs) {
        acc += '/' + seg;
        crumbs.push({ label: seg, path: acc });
      }
      return crumbs;
    }
    const parts = clean.split('/').filter(Boolean);
    if (parts[0] === '.') parts.shift();
    if (!parts.length) return [{ label: clean, path: clean }];
    let acc = clean.startsWith('./') ? '.' : '';
    return parts.map((seg, i) => {
      if (i === 0 && /^[A-Za-z]:$/.test(seg)) {
        acc = seg + '/';
        return { label: seg, path: acc };
      }
      acc = acc ? (acc.endsWith('/') ? acc + seg : acc + '/' + seg) : seg;
      return { label: seg, path: acc };
    });
  }

  function splitPath(path) {
    const p = String(path || '').replace(/\\/g, '/');
    if (!p) return { parent: '', leaf: '' };
    const trimmed = (p.length > 1 && !/^[A-Za-z]:\/$/.test(p)) ? p.replace(/\/+$/, '') : p;
    if (trimmed === '/' || /^[A-Za-z]:\/$/.test(trimmed)) return { parent: '', leaf: trimmed };
    const idx = trimmed.lastIndexOf('/');
    if (idx < 0) return { parent: '', leaf: trimmed };
    return { parent: trimmed.slice(0, idx + 1), leaf: trimmed.slice(idx + 1) };
  }

  function matchExternalRoot(browsePath, externalRoots) {
    const cur = normalizePath(browsePath).toLowerCase();
    if (!cur) return '';
    let bestPath = '';
    let bestLen = -1;
    for (const r of (externalRoots || [])) {
      const ext = normalizePath(r.path).toLowerCase();
      if (!ext) continue;
      const prefix = ext.endsWith('/') ? ext : ext + '/';
      if ((cur === ext || cur.startsWith(prefix)) && ext.length > bestLen) {
        bestPath = ext;
        bestLen = ext.length;
      }
    }
    return bestPath;
  }

  function matchesFilter(item, filter, hasBrowsePath) {
    if (!filter) return true;
    if (String(item.name || '').toLowerCase().includes(filter)) return true;
    if (item.rel_dir && String(item.rel_dir).toLowerCase().includes(filter)) return true;
    if (item.run_name && String(item.run_name).toLowerCase().includes(filter)) return true;
    if (!hasBrowsePath) return String(item.path || '').toLowerCase().includes(filter);
    return false;
  }

  function filterAndSort(list, { filter, sortBy, sortAsc, isFlat, isDataset, hasBrowsePath }) {
    const matched = !filter ? list : list.filter(f => matchesFilter(f, filter, hasBrowsePath));
    const dirFactor = sortAsc ? 1 : -1;
    return [...matched].sort((a, b) => {
      if (!isFlat) {
        const aDir = a.type === 'dir' ? 0 : 1;
        const bDir = b.type === 'dir' ? 0 : 1;
        if (aDir !== bDir) return aDir - bDir;
      }
      if (sortBy === 'mtime') {
        const diff = Number(a.mtime || 0) - Number(b.mtime || 0);
        if (diff !== 0) return diff * dirFactor;
      } else if (sortBy === 'meta') {
        const metaVal = f => isDataset
          ? Number(f.images ?? -1)
          : (f.type === 'dir' ? Number(f.size_bytes || f.step || 0) : Number(f.size_bytes ?? f.size ?? 0));
        const diff = metaVal(a) - metaVal(b);
        if (diff !== 0) return diff * dirFactor;
      }
      const na = String(a.name || '');
      const nb = String(b.name || '');
      return (nameCollator ? nameCollator.compare(na, nb) : na.localeCompare(nb)) * dirFactor;
    });
  }

  function escapeHtml(s) {
    return String(s || '').replace(/[&<>"']/g, c => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[c]));
  }

  function highlightName(name, rawFilter) {
    const text = String(name || '');
    const q = String(rawFilter || '').trim();
    if (!q) return escapeHtml(text);
    const idx = text.toLowerCase().indexOf(q.toLowerCase());
    if (idx < 0) return escapeHtml(text);
    return escapeHtml(text.slice(0, idx))
      + '<mark class="picker-mark">' + escapeHtml(text.slice(idx, idx + q.length)) + '</mark>'
      + escapeHtml(text.slice(idx + q.length));
  }

  function isImageFile(f) {
    return IMAGE_EXTS.has(String((f && f.ext) || '').toLowerCase());
  }

  function captionPct(f) {
    if (!f || !f.images) return 0;
    return Math.min(100, Math.round(((f.captioned || 0) / f.images) * 100));
  }

  function stateProgressText(f) {
    const parts = [];
    if (f && f.epoch != null) parts.push('E' + f.epoch);
    if (f && f.step != null) parts.push('S' + f.step);
    return parts.join(' ');
  }

  function formatDate(ts) {
    const d = new Date(Number(ts) * 1000);
    if (isNaN(d.getTime())) return '';
    const pad = n => String(n).padStart(2, '0');
    return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate());
  }

  function formatTitle(tpl, label) {
    const spaced = /^[A-Za-z0-9]/.test(label) && /[\u4e00-\u9fff]\{field\}/.test(tpl)
      ? tpl.replace('{field}', ' {field}')
      : tpl;
    return spaced.replace('{field}', () => label);
  }

  function resolveEffectiveSelection({ kind, isTrainingOutputDir, browsePath, root, files, selectedPath, filter, showHistoryRuns, hasError }, t) {
    const mode = getMode(kind);
    if (hasError) {
      const btnLabel = kind === 'output-dir'
        ? t('common.pickerSaveToCurrent')
        : (!mode.isDir
          ? t('common.pickerChooseFile')
          : (kind === 'state-dir' ? t('common.pickerChooseState') : t('common.pickerChooseCurrentDir')));
      return { path: '', entry: null, kind: 'none', isHistoryRun: false, btnLabel };
    }

    const q = String(filter || '').trim().toLowerCase();
    const normSel = selectedPath ? normalizePath(selectedPath) : '';
    const selObj = normSel
      ? (files || []).find(f =>
          normalizePath(f.path) === normSel
          && matchesFilter(f, q, !!browsePath)
          && (!f.is_run_dir || !isTrainingOutputDir || showHistoryRuns || !!q)
        )
      : null;

    if (kind === 'output-dir') {
      if (selObj && selObj.type === 'dir') {
        return {
          path: selObj.path, entry: selObj, kind: 'dest-sub',
          isHistoryRun: isTrainingOutputDir && !!selObj.is_run_dir,
          btnLabel: t('common.pickerSaveToSelected'),
        };
      }
      return {
        path: browsePath || root, entry: null, kind: 'dest-dir',
        isHistoryRun: false, btnLabel: t('common.pickerSaveToCurrent'),
      };
    }

    if (!mode.isDir) {
      if (selObj && selObj.type !== 'dir') {
        return { path: selObj.path, entry: selObj, kind: 'file', isHistoryRun: false, btnLabel: t('common.pickerChooseFile') };
      }
      return { path: '', entry: null, kind: 'none', isHistoryRun: false, btnLabel: t('common.pickerChooseFile') };
    }

    if (kind === 'state-dir') {
      if (selObj && selObj.type === 'dir') {
        return { path: selObj.path, entry: selObj, kind: 'state', isHistoryRun: false, btnLabel: t('common.pickerChooseState') };
      }
      if (browsePath && browsePath !== '__SMART_STATES__') {
        return { path: browsePath, entry: null, kind: 'current-dir', isHistoryRun: false, btnLabel: t('common.pickerChooseCurrentDir') };
      }
      return { path: '', entry: null, kind: 'none', isHistoryRun: false, btnLabel: t('common.pickerChooseState') };
    }

    if (selObj && selObj.type === 'dir') {
      return { path: selObj.path, entry: selObj, kind: 'dir', isHistoryRun: false, btnLabel: t('common.pickerChooseSelectedDir') };
    }
    return {
      path: browsePath || root, entry: null, kind: 'current-dir',
      isHistoryRun: false, btnLabel: t('common.pickerChooseCurrentDir'),
    };
  }

  window.filePickerModel = {
    MODES,
    getMode,
    resolveKind,
    normalizePath,
    parentDirOf,
    initialBrowsePath,
    defaultBreadcrumbs,
    splitPath,
    matchExternalRoot,
    matchesFilter,
    filterAndSort,
    highlightName,
    isImageFile,
    captionPct,
    stateProgressText,
    formatDate,
    formatTitle,
    resolveEffectiveSelection,
  };
})();
