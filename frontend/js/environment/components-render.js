/* 训练核心及加速组件的状态与详情；由 environment-render.js 装配。 */
window.environmentComponentsRenderMixin = {
  _envComponentUnsupported(kind, status) {
    return status?.supported === false || status?.reason === 'rocm_unsupported' || status?.reason === 'unsupported_backend'
      || this._envComponentState?.(kind)?.supported === false;
  },

  _envBackendLabel(status, env) {
    const e = env || status?.env || {};
    if (e.backend_label) return String(e.backend_label);
    if (status?.backend_label) return String(status.backend_label);
    if (e.hip) return `ROCm ${e.hip}`;
    if (e.cuda) return `CUDA ${e.cuda}`;
    return '';
  },

  _xfUnavailableReasonText(T, reason) {
    if (reason === 'rocm_unsupported') return T('xfReason_rocm_unsupported');
    if (reason === 'no_gpu') return T('xfReason_no_gpu');
    return T('backendNotApplicable');
  },

  _tritonUnavailableReasonText(T, reason) {
    if (reason === 'bundled_with_rocm') return T('envHintTritonMissingBundled');
    if (reason === 'rocm_windows_unsupported') return T('tritonReason_rocm_windows_unsupported');
    if (reason === 'rocm_unsupported') return T('tritonReason_rocm_unsupported');
    if (reason === 'no_gpu') return T('tritonReason_no_gpu');
    return T('backendNotApplicable');
  },

  _mossAccelReasonText(T, status) {
    const reason = status?.reason;
    switch (reason) {
      case 'python': return T('mossAccelReason_python');
      case 'platform': return T('mossAccelReason_platform');
      case 'baseline': return T('mossAccelReason_baseline').replace('{torch}', status.baseline_torch || '2.12.1+cu130');
      case 'triton': return T('mossAccelReason_triton');
      case 'changed': return T('mossAccelReason_changed');
      case 'rocm_unsupported': return T('mossAccelReason_rocm_unsupported');
      case 'unsupported_backend': return T('mossAccelReason_unsupported_backend');
      default: return T('backendNotApplicable');
    }
  },

  // ═══════════════════════════════════════════════════════
  //  FlashAttention
  _renderFaRow(T) {
    const status = this.faStatus;
    const open = this._envCardOpen('fa');
    const error = this.faError;
    const isRocmBuiltinSdpa = status?.reason === 'rocm_unsupported';
    const backendUnsupported = this._envComponentUnsupported('flash_attn', status);
    const state = this.faBusy ? 'loading' : error ? 'err' : !status ? 'loading' : (isRocmBuiltinSdpa || (status.installed && !backendUnsupported)) ? 'ok' : 'muted';
    const key = this.faBusy ? 'installing' : error ? 'operationFailed' : !status ? 'loadingShort'
      : isRocmBuiltinSdpa ? 'builtinSdpa' : backendUnsupported ? 'notApplicable' : status.installed ? 'installed' : 'optionalNotInstalled';
    const disabled = this.faBusy || !status?.can_install;
    const head = this._renderRowHead('fa', open, {
      name: 'FlashAttention 2', desc: T('fa.hint'),
      version: status?.version && !backendUnsupported ? `<span class="env-row-version" title="${this.escapeAttr(status.version)}">v${this.esc(status.version.split('+')[0])}</span>` : '',
      badge: `<span class="env-badge env-badge-${state}">${this.esc(T(key))}</span>`,
      action: status?.installed || backendUnsupported ? '' : `<button type="button" class="btn btn-sm btn-secondary env-head-btn" data-env-action="fa-install" ${disabled ? 'disabled' : ''}>${this.esc(T('install'))}</button>`,
      detailKey: 'fa', detailLabel: T('details'),
    });
    let body = `<div class="env-msg env-msg-info">${this.esc(T('fa.usage'))}</div>`;
    if (status) {
      const env = status.env || {};
      const backendText = this._envBackendLabel(status, env) || `CUDA ${env.cuda || '—'}`;
      body += this._renderDetailGroup(T('envLabel'), this.esc(`Python ${env.python || '—'}, PyTorch ${env.torch || '—'}, ${backendText}`));
      if (backendUnsupported && status.version) body += this._renderDetailGroup(T('verLabel'), this.esc(status.version));
      if (backendUnsupported || !status.can_install) {
        const reasonText = status.reason === 'rocm_unsupported'
          ? T('fa.rocmUnsupported')
          : status.reason === 'unsupported_backend'
            ? T('fa.unsupportedBackend')
            : T(backendUnsupported || status.has_wheel ? 'fa.unsupported' : 'fa.noWheel');
        body += `<div class="env-msg">${this.esc(reasonText)}</div>`;
      }
    }
    if (error) body += this._renderErrorBar(T, error, 'faInstallLog');
    if (this.faBusy) {
      const p = this.faProgress || {};
      body += this._renderProgressPanel({
        stage: p.stage === 'downloading' ? 'downloading' : 'working',
        stageLabel: T(p.stage === 'downloading' ? 'downloading' : 'fa.stage.' + (p.stage || 'resolving')),
        pct: p.total ? Math.min(100, Math.floor((p.downloaded || 0) * 100 / p.total)) : 0,
        downloadedBytes: p.downloaded, totalBytes: p.total, speedMB: (p.speed || 0) / 1048576,
        elapsed: this.faInstallElapsed,
      });
    }
    body += `<div class="env-actions">`
      + (status?.installed && !backendUnsupported ? `<button type="button" class="btn btn-sm btn-ghost" data-env-action="fa-install" ${disabled ? 'disabled' : ''}>${this.esc(T('reinstall'))}</button>` : '')
      + this._renderRefreshBtn('fa', this.faBusy, true) + '</div>';
    if (this.faInstallLog) body += this._renderLog(this.faInstallLog);
    return this._renderRow('fa', state, open, head, body);
  },

  _renderPipInstallPanel(T, progress, elapsed, defaultLabel) {
    const p = progress || {};
    const stage = p.stage || 'working';
    const source = p.source || '';
    if (stage === 'downloading' && p.total > 0) {
      const pct = p.pct != null ? p.pct : Math.min(100, Math.floor((p.downloaded || 0) * 100 / p.total));
      return this._renderProgressPanel({
        stage: 'downloading',
        source,
        pct,
        downloadedBytes: p.downloaded || 0,
        totalBytes: p.total,
        speedMB: (p.speed || 0) / 1048576,
        elapsed,
      });
    }
    if (stage === 'probing') {
      return this._renderProgressPanel({ stage: 'probing', stageLabel: T('stageProbing'), elapsed });
    }
    if (stage === 'retrying') {
      const suffix = p.attempt && p.total_attempts ? ` (${p.attempt}/${p.total_attempts})` : '';
      return this._renderProgressPanel({
        stage: 'retrying',
        source,
        stageLabel: `${T('stageRetrying')}${suffix}`,
        elapsed,
      });
    }
    if (stage === 'connecting') {
      return this._renderProgressPanel({ stage: 'connecting', source, stageLabel: T('connecting'), elapsed });
    }
    if (stage === 'installing') {
      return this._renderProgressPanel({ stage: 'installing', source, stageLabel: T('stageExtracting'), elapsed });
    }
    return this._renderProgressPanel({ stage: 'working', source, elapsed, stageLabel: defaultLabel });
  },

  //  xformers 行
  // ═══════════════════════════════════════════════════════
  _renderXfRow(T) {
    const xs = this.xfStatus; const xfEnv = xs?.env || {};
    const unsupported = this._envComponentUnsupported('xformers', xs);
    const xfInstalled = xs?.installed && !unsupported;
    const canInstall = !unsupported && xs?.can_install !== false;
    const open = this._envCardOpen('xf');

    if (this.xfBusy) {
      const head = this._renderRowHead('xf', open, {
        name: 'xformers',
        desc: T('xfHint'),
        version: '', badge: `<span class="env-badge env-badge-loading">${T('installing')}</span>`,
        detailKey: 'xf', detailLabel: T('details'),
      });
      const body = this._renderPipInstallPanel(T, this.xfProgress, this.xfInstallElapsed, T('xfInstallingHint'))
        + this._renderLog(this.xfInstallLog);
      return this._renderRow('xf', 'loading', open, head, body);
    }

    const isRocmNotNeeded = xs?.reason === 'rocm_unsupported';
    const state = this.xfError ? 'err' : !xs ? 'loading' : xfInstalled ? 'ok' : 'muted';
    const badge = this.xfError ? `<span class="env-badge env-badge-err">${T('operationFailed')}</span>`
      : !xs ? `<span class="env-badge env-badge-loading">${T('loadingShort')}</span>`
      : xfInstalled ? `<span class="env-badge env-badge-ok">${T('installed')}</span>`
      : isRocmNotNeeded ? `<span class="env-badge env-badge-muted">${this.esc(T('notNeeded'))}</span>`
      : !canInstall ? `<span class="env-badge env-badge-muted">${this.esc(T('notApplicable'))}</span>`
      : `<span class="env-badge env-badge-muted">${T('optionalNotInstalled')}</span>`;
    const version = xfInstalled && xs.version ? `<span class="env-row-version">v${this.esc(xs.version)}</span>` : '';
    const headBtn = xs && !xfInstalled && canInstall
      ? `<button type="button" class="btn btn-sm btn-secondary env-head-btn" data-env-action="xf">${this.esc(T('install'))}</button>`
      : '';
    const head = this._renderRowHead('xf', open, {
      name: 'xformers',
      desc: T('xfHint'),
      version, badge, action: headBtn,
      detailKey: 'xf', detailLabel: T('details'),
    });

    let body = '';
    if (this.xfError) body += this._renderErrorBar(T, this.xfError, 'xfInstallLog');

    if (xs) {
      const envItems = [];
      if (xs.installed) envItems.push(`<span class="env-env-item">xformers <em>v${this.esc(xs.version || '?')}</em></span>`);
      if (xfEnv.python_tag) envItems.push(`<span class="env-env-item"><em>${this.esc(xfEnv.python_tag)}</em></span>`);
      if (xfEnv.torch_ver) envItems.push(`<span class="env-env-item">PyTorch <em>${this.esc(xfEnv.torch_ver)}</em></span>`);
      const backendLabel = this._envBackendLabel(xs, xfEnv);
      if (backendLabel) {
        envItems.push(`<span class="env-env-item"><em>${this.esc(backendLabel)}</em></span>`);
      } else if (xfEnv.cuda_ver) {
        envItems.push(`<span class="env-env-item">CUDA <em>cu${this.esc(String(xfEnv.cuda_ver).replace('.', ''))}</em></span>`);
      }
      body += this._renderDetailGroup(T('envLabel'), envItems.join(' &middot; ') || `<span class="env-text-dim">${T('notDetected')}</span>`);

      if (!xfInstalled) {
        body += !canInstall
          ? `<div class="env-msg">${this.esc(this._xfUnavailableReasonText(T, xs.reason))}</div>`
          : `<div class="env-msg env-msg-info">${T('xfInstallInfo')}</div>`;
      }

    }
    body += `<div class="env-actions">`
      + (xfInstalled && canInstall ? `<button type="button" class="btn btn-sm btn-ghost" data-env-action="xf">${this.esc(T('reinstall'))}</button>` : '')
      + this._renderRefreshBtn('xf', this.xfBusy, true) + '</div>';
    if (this.xfError && this.xfInstallLog) body += this._renderLog(this.xfInstallLog);

    return this._renderRow('xf', state, open, head, body);
  },

  // ═══════════════════════════════════════════════════════
  //  训练核心行（sd-scripts / LyCORIS / ameCORE）
  // ═══════════════════════════════════════════════════════
  // 行头右侧：版本号（mono，链 GitHub）+ 状态徽标。
  _coreVersionInfo(meta) {
    if (!meta) return { label: '', url: '' };
    const commit = String(meta.local_commit || '');
    const release = meta.describe || meta.tag || meta.version;
    const branch = meta.local_branch && meta.local_branch !== 'HEAD' ? meta.local_branch : '';
    const label = release || (commit ? [branch, commit.slice(0, 7)].filter(Boolean).join(' ') : branch);
    const repoPath = String(meta.repo || '').split('/').map(encodeURIComponent).join('/');
    const repoUrl = `https://github.com/${repoPath}`;
    const url = commit ? `${repoUrl}/commit/${encodeURIComponent(commit)}`
      : meta.tag ? `${repoUrl}/releases/tag/${encodeURIComponent(meta.tag)}`
      : branch ? `${repoUrl}/tree/${encodeURIComponent(branch)}` : repoUrl;
    return { label, url };
  },

  _renderCoreHeadParts(T, meta, available = true, error = null, loaded = !!meta) {
    if (error) return { version: '', badge: `<span class="env-badge env-badge-err">${T('loadFailed')}</span>` };
    if (!loaded) return { version: '', badge: `<span class="env-badge env-badge-loading">${T('loadingShort')}</span>` };
    if (!available) return { version: '', badge: `<span class="env-badge env-badge-muted">${T('coreNotReady')}</span>` };
    const info = this._coreVersionInfo(meta);
    const version = info.label
      ? `<a href="${this.escapeAttr(info.url)}" target="_blank" rel="noopener" class="env-row-version env-link"><code>${this.esc(info.label)}</code></a>` : '';
    return { version, badge: `<span class="env-badge env-badge-ok">${T('coreReady')}</span>` };
  },

  _renderCoreRepositoryDetails(T, meta, fallbackRepo) {
    const repo = meta?.repo || fallbackRepo;
    const safeRepoUrl = `https://github.com/${String(repo || '').split('/').map(encodeURIComponent).join('/')}`;
    const info = this._coreVersionInfo({ ...meta, repo });
    const item = (key, html) => `<div><dt>${this.esc(T(key))}</dt><dd>${html}</dd></div>`;
    const verItems = [
      item('repositoryLabel', `<a href="${this.escapeAttr(safeRepoUrl)}" target="_blank" rel="noopener" class="env-link">${this.esc(repo)} &#8599;</a>`),
      meta?.local_branch ? item('branchLabel', this.esc(meta.local_branch)) : '',
      meta?.describe || meta?.tag || meta?.version ? item('columnVersion', `<a href="${this.escapeAttr(info.url)}" target="_blank" rel="noopener" class="env-link"><code>${this.esc(info.label)}</code></a>`) : '',
      meta?.local_commit ? item('commitLabel', `<a href="${this.escapeAttr(`${safeRepoUrl}/commit/${encodeURIComponent(meta.local_commit)}`)}" target="_blank" rel="noopener" class="env-link"><code>${this.esc(meta.local_commit.slice(0,7))}</code></a>`) : '',
      meta?.sync_date ? item('syncLabel', this.esc(meta.sync_date)) : '',
    ];
    return `<dl class="env-repo-details">${verItems.join('')}</dl>`;
  },

  _renderSdRow(T) {
    const sd = this.sdStatus; const sdLocal = sd?.local || null;
    const open = this._envCardOpen('sd');
    const error = this.sdError || this.trainingCoresError;
    const engine = this.trainingCores?.engines?.find(item => item.id === 'sd_scripts');
    const available = engine ? !!engine.available : !!sdLocal;
    const state = error ? 'err' : !sd ? 'loading' : available ? 'ok' : 'muted';
    const parts = this._renderCoreHeadParts(T, sdLocal, available, error, !!sd);
    const head = this._renderRowHead('sd', open, {
      name: T('sdScriptsTitle'),
      desc: T('sdScriptsDesc'),
      version: parts.version, badge: parts.badge,
      detailKey: 'sd', detailLabel: T('details'),
    });
    const body = (error ? this._renderErrorBar(T, error, null) : '') + (sd ? this._renderCoreRepositoryDetails(T, sdLocal, 'kohya-ss/sd-scripts') : '');
    return this._renderRow('sd', state, open, head, body);
  },

  _renderLycorisRow(T) {
    const registry = this.trainingCores;
    const error = this.trainingCoresError;
    const adapter = registry?.adapters?.find(item => item.id === 'lycoris');
    const available = !!adapter?.available;
    const state = error ? 'err' : !registry ? 'loading' : available ? 'ok' : 'muted';
    const open = this._envCardOpen('lycoris');
    const parts = this._renderCoreHeadParts(T, adapter?.version || null, available, error, !!registry);
    const head = this._renderRowHead('lycoris', open, {
      name: 'LyCORIS',
      desc: T('lycorisDesc'),
      version: parts.version, badge: parts.badge,
      detailKey: 'lycoris', detailLabel: T('details'),
    });
    let body = '';
    if (error) body += this._renderErrorBar(T, error, null);
    if (adapter) body += this._renderCoreRepositoryDetails(T, adapter.version, 'KohakuBlueleaf/LyCORIS');
    return this._renderRow('lycoris', state, open, head, body);
  },

  _renderAmecoreRow(T) {
    const registry = this.trainingCores;
    const error = this.trainingCoresError;
    const engine = registry?.engines?.find(item => item.id === 'amecore');
    const available = !!engine?.available;
    const state = error ? 'err' : !registry ? 'loading' : available ? 'ok' : 'muted';
    const open = this._envCardOpen('amecore');
    const badge = error ? `<span class="env-badge env-badge-err">${T('loadFailed')}</span>`
      : !registry ? `<span class="env-badge env-badge-loading">${T('loadingShort')}</span>`
      : available ? `<span class="env-badge env-badge-ok">${T('coreReady')}</span>`
      : `<span class="env-badge env-badge-muted">${T('coreNotReady')}</span>`;
    const meta = engine?.version && typeof engine.version === 'object' ? engine.version : null;
    const rawVer = String(meta?.version || (typeof engine?.version === 'string' ? engine.version : '') || '').trim();
    const ver = rawVer.replace(/^v/i, '');
    const version = available && ver
      ? `<span class="env-row-version"><code>v${this.esc(ver)}</code></span>` : '';
    const head = this._renderRowHead('amecore', open, {
      name: engine?.label || 'ameCORE',
      desc: T('amecoreDesc'),
      version, badge,
      detailKey: 'amecore', detailLabel: T('details'),
    });
    let body = '';
    if (error) body += this._renderErrorBar(T, error, null);
    if (engine) {
      const repo = meta?.repo || 'amenorira/lora-scripts-anima';
      const safeRepoUrl = `https://github.com/${String(repo).split('/').map(encodeURIComponent).join('/')}`;
      const item = (key, html) => `<div><dt>${this.esc(T(key))}</dt><dd>${html}</dd></div>`;
      body += `<dl class="env-repo-details">`
        + item('amecoreFullNameLabel', this.esc("ame's Composable Optimized Runtime Engine"))
        + item('repositoryLabel', `<a href="${this.escapeAttr(safeRepoUrl)}" target="_blank" rel="noopener" class="env-link">${this.esc(repo)} &#8599;</a>`)
        + `</dl>`;
    }
    return this._renderRow('amecore', state, open, head, body);
  },

  _renderMossAccelRow(T) {
    const status = this.mossAccelStatus;
    const busy = this.mossAccelBusy;
    const error = this.mossAccelError;
    const open = this._envCardOpen('mossAccel');
    const backendUnsupported = this._envComponentUnsupported('moss_accel', status);
    const state = error ? 'err' : busy || !status ? 'loading' : status.enabled && !backendUnsupported ? 'ok' : 'muted';
    const label = error ? T('operationFailed') : busy ? T('mossAccelWorking') : !status ? T('loadingShort')
      : backendUnsupported ? T('notApplicable') : status.enabled ? T('mossAccelEnabled')
        : status.reason ? T('mossAccelUnavailable')
          : status.available ? T('mossAccelDisabled') : T('optionalNotInstalled');
    let action = '';
    if (!busy && status && !backendUnsupported) {
      const command = status.enabled ? 'disable' : status.available ? 'enable' : status.can_install ? 'install' : null;
      if (command) action = `<button type="button" class="btn btn-sm btn-secondary env-head-btn" data-env-action="moss-accel-${command}">${T(command === 'install' ? 'mossAccelInstall' : command === 'enable' ? 'mossAccelEnable' : 'mossAccelDisable')}</button>`;
    }
    const flaVer = status?.versions?.['flash-linear-attention'] || '0.5.2';
    const convVer = status?.versions?.['causal-conv1d'] || '1.7.0';
    const versionText = `FLA ${flaVer}, Conv1D ${convVer}`;
    const head = this._renderRowHead('mossAccel', open, {
      name: T('mossAccelTitle'), desc: T('mossAccelDesc'), action,
      version: status?.installed && !backendUnsupported ? `<span class="env-row-version">${this.esc(versionText)}</span>` : '',
      badge: `<span class="env-badge env-badge-${state === 'loading' ? 'loading' : state === 'err' ? 'err' : state === 'ok' ? 'ok' : 'muted'}">${this.esc(label)}</span>`,
      detailKey: 'mossAccel', detailLabel: T('details'),
    });
    let body = (!status?.installed
      ? this._renderDetailGroup(this.esc(T('mossAccelTargetVersion')), `<span class="env-row-version">${this.esc(versionText)}</span>`)
      : '')
      + this._renderDetailGroup('FLA', this.esc(T('mossAccelFlaInfo')))
      + this._renderDetailGroup('Conv', this.esc(T('mossAccelConvInfo')));
    if (status) {
      const env = status.env || {};
      const backendText = this._envBackendLabel(status, env);
      const torchVer = env.torch || env.packages?.torch;
      const envParts = [];
      if (env.python) envParts.push(`Python ${env.python}`);
      if (torchVer) envParts.push(`PyTorch ${torchVer}`);
      if (backendText) envParts.push(backendText);
      if (envParts.length) body += this._renderDetailGroup(T('envLabel'), this.esc(envParts.join(', ')));
    }
    body += `<div class="env-msg env-msg-info">${this.esc(T('mossAccelInfo'))}</div>`;
    if (error) body += this._renderErrorBar(T, error, 'mossAccelInstallLog');
    if (busy) body += this._renderProgressPanel({ stage: 'working', elapsed: this.mossAccelInstallElapsed,
      stageLabel: T('mossAccelVerifying') }) + this._renderLog(this.mossAccelInstallLog);
    if (status?.reason) body += `<div class="env-msg env-msg-info">${this.esc(this._mossAccelReasonText(T, status))}</div>`;
    if (status?.verification?.gpu) body += this._renderDetailGroup('GPU', this.esc(status.verification.gpu));
    if (!busy) {
      body += '<div class="env-actions">';
      if (!backendUnsupported && status?.available && status.can_install) body += `<button type="button" class="btn btn-sm btn-ghost" data-env-action="moss-accel-install">${this.esc(T('mossAccelReinstall'))}</button>`;
      body += `${this._renderRefreshBtn('mossAccel', false, true)}</div>`;
    }
    return this._renderRow('mossAccel', state, open, head, body);
  },

  // ═══════════════════════════════════════════════════════
  //  Triton 行
  // ═══════════════════════════════════════════════════════
  _renderTritonRow(T) {
    const tr = this.tritonStatus;
    const unsupported = this._envComponentUnsupported('triton', tr);
    const canInstall = !unsupported && tr?.can_install !== false;
    const usable = tr?.installed && !unsupported;
    const isBundledRocm = usable && tr.reason === 'bundled_with_rocm';
    const open = this._envCardOpen('triton');

    // Busy: installing
    if (this.tritonBusy) {
      const head = this._renderRowHead('triton', open, {
        name: 'Triton',
        desc: T('tritonDesc'),
        version: '', badge: `<span class="env-badge env-badge-loading">${T('installing')}</span>`,
        detailKey: 'triton', detailLabel: T('details'),
      });
      const body = this._renderPipInstallPanel(T, this.tritonProgress, this.tritonInstallElapsed, T('tritonInstallingHint'))
        + this._renderLog(this.tritonInstallLog);
      return this._renderRow('triton', 'loading', open, head, body);
    }

    const state = this.tritonError ? 'err' : !tr ? 'loading' : usable ? 'ok' : 'muted';
    const badge = this.tritonError
      ? `<span class="env-badge env-badge-err">${T('operationFailed')}</span>`
      : !tr
        ? `<span class="env-badge env-badge-loading">${T('loadingShort')}</span>`
        : isBundledRocm
          ? `<span class="env-badge env-badge-ok">${this.esc(T('tritonBundledRocm'))}</span>`
          : usable
            ? `<span class="env-badge env-badge-ok">${T('tritonInstalled')}</span>`
            : unsupported
              ? `<span class="env-badge env-badge-muted">${this.esc(T('notApplicable'))}</span>`
              : `<span class="env-badge env-badge-muted">${T('notInstalled')}</span>`;
    const version = usable && tr.version
      ? `<span class="env-row-version">v${this.esc(tr.version)}${tr.package ? `<small>${this.esc(tr.package)}</small>` : ''}</span>` : '';
    const headBtn = tr && !tr.installed && canInstall
      ? `<button type="button" class="btn btn-sm btn-secondary env-head-btn" data-env-action="triton">${this.esc(T('install'))}</button>`
      : '';
    const head = this._renderRowHead('triton', open, {
      name: 'Triton',
      desc: T('tritonDesc'),
      version, badge, action: headBtn,
      detailKey: 'triton', detailLabel: T('details'),
    });

    let body = '';
    if (this.tritonError) body += this._renderErrorBar(T, this.tritonError, 'tritonInstallLog');

    if (tr) {
      const trEnv = tr.env || {};
      const trBackend = this._envBackendLabel(tr, trEnv);
      const envParts = [];
      if (trEnv.python) envParts.push(`Python ${trEnv.python}`);
      if (trEnv.torch) envParts.push(`PyTorch ${trEnv.torch}`);
      if (trBackend) envParts.push(trBackend);
      if (envParts.length) body += this._renderDetailGroup(T('envLabel'), this.esc(envParts.join(', ')));

      if (tr.installed) {
        body += this._renderDetailGroup(T('verLabel'), `<span class="env-env-item">${this.esc(tr.package || 'triton')} <em>v${this.esc(tr.version || '?')}</em></span>`);
        if (isBundledRocm) body += `<div class="env-msg env-msg-info">${this.esc(T('tritonReason_bundled_with_rocm'))}</div>`;
      }
      if (!usable && !canInstall) {
        body += `<div class="env-msg">${this.esc(this._tritonUnavailableReasonText(T, tr.reason))}</div>`;
      } else if (!usable) {
        body += `<div class="env-msg env-msg-info">${T('tritonInstallInfo')}</div>`;
      }
    }
    body += `<div class="env-actions">`
      + (tr?.installed && canInstall ? `<button type="button" class="btn btn-sm btn-ghost" data-env-action="triton">${this.esc(T('reinstall'))}</button>` : '')
      + this._renderRefreshBtn('triton', this.tritonBusy, true) + '</div>';
    if (this.tritonError && this.tritonInstallLog) body += this._renderLog(this.tritonInstallLog);
    return this._renderRow('triton', state, open, head, body);
  },

};
