/* 环境状态加载与页面初始化；由 environment-core.js 装配，共享该工作区的状态。 */
window.environmentLoadingMixin = {
  _environmentJsonLoader(url, apply, fail, transform) {
    return {
      load: async () => {
        const response = await fetch(window.animaUrl(url));
        if (!response.ok) throw new Error(this.t('environment.loadResourceFailed').replace('{url}', () => url));
        const payload = await response.json();
        return transform ? transform(payload) : payload;
      },
      apply,
      fail,
    };
  },

  // Request symbols prevent stale queue/refresh responses from overwriting newer state.
  _componentStatusLoader(slot) {
    const endpoint = { fa: 'flash-attn', xf: 'xformers', triton: 'triton', mossAccel: 'moss-acceleration' }[slot];
    const key = slot + 'StatusRequest';
    const request = this[key] = Symbol(slot);
    const commit = (data, error = null) => {
      if (request !== this[key]) return;
      this[slot + 'Status'] = data;
      this[slot + 'Error'] = error;
    };
    return this._environmentJsonLoader('/api/' + endpoint + '/status', commit, error => commit(null, String(error)));
  },

  _envResourceLoader(key) {
    const tokenKey = key + 'Request';
    const request = this[tokenKey] = Symbol(key);
    const guard = fn => value => { if (request === this[tokenKey]) fn(value); };
    if (key === 'sd') {
      return this._environmentJsonLoader(
        '/api/sd-scripts/status',
        guard(data => { this.sdStatus = data; this.sdError = null; }),
        guard(error => { this.sdStatus = null; this.sdError = String(error); }),
      );
    }
    if (key === 'cores') {
      return this._environmentJsonLoader(
        '/api/training/cores',
        guard(data => { this.trainingCores = data; this.trainingCoresError = null; }),
        guard(error => { this.trainingCoresError = String(error?.message || error); this.trainingCores = null; }),
        payload => {
          if (payload.status !== 'success') throw new Error(payload.message || this.t('environment.coresLoadFailed'));
          return payload.data || null;
        },
      );
    }
    if (key === 'storage') {
      return this._environmentJsonLoader(
        '/api/storage/space',
        guard(data => {
          const vols = Array.isArray(data?.volumes) ? data.volumes : (Array.isArray(data?.data?.volumes) ? data.data.volumes : null);
          if (vols) this.storageSpace = vols;
        }),
        guard(() => {}),
      );
    }
    return this._environmentJsonLoader(
      '/api/anima-model/status',
      guard(data => {
        this.animaModelStatus = data.files || null;
        this.animaModelDestDir = data.dest_dir || 'models/';
        this.animaModelError = null;
      }),
      guard(error => { this.animaModelError = String(error); this.animaModelStatus = null; }),
    );
  },

  async _runEnvironmentLoaders(loaders) {
    await Promise.allSettled(loaders.map(async loader => {
      try { loader.apply(await loader.load()); }
      catch (error) { loader.fail?.(error); }
      if (this.currentRoute === 'environment') this.scheduleEnvironmentRender();
    }));
  },

  async buildEnvironmentPage() {
    if (!document.getElementById('environmentPage')) { this.finishProgress(); return; }
    this._envInitCardState();
    try {
      const savedTab = localStorage.getItem('anima_env_tab');
      if (['models', 'env', 'data'].includes(savedTab)) this.environmentTab = savedTab;
    } catch (_) {}
    if (this._environmentLoadPromise) {
      this.renderEnvironment();
      await this._environmentLoadPromise;
      if (this.currentRoute === 'environment') { this.renderEnvironment(); this.finishProgress(); }
      return;
    }
    this.tagDictionaryInit();
    const loaders = [];
    for (const slot of ['fa', 'xf', 'triton', 'mossAccel']) {
      if (!this[slot + 'Status']) loaders.push(this._componentStatusLoader(slot));
    }
    if (!this.sdStatus) loaders.push(this._envResourceLoader('sd'));
    if (!this.animaModelStatus) { this.animaModelError = null; loaders.push(this._envResourceLoader('animaModel')); }
    if (!this.trainingCores) { this.trainingCoresError = null; loaders.push(this._envResourceLoader('cores')); }
    if (!this.storageSpace) loaders.push(this._envResourceLoader('storage'));
    if (loaders.length) {
      this.environmentLoading = true;
      this.renderEnvironment();
      this._environmentLoadPromise = this._runEnvironmentLoaders(loaders);
      try { await this._environmentLoadPromise; }
      finally { this._environmentLoadPromise = null; this.environmentLoading = false; }
    }
    if (this.currentRoute === 'environment') { this.renderEnvironment(); this.finishProgress(); }
  },

  // Hero「全部刷新」：并行静默刷新本地环境，词典远程更新检查在后台独立进行。
  async _envRefreshAll() {
    if (this.environmentLoading || this._environmentLoadPromise) return;
    this.environmentLoading = true;
    this.renderEnvironment();
    if (!this.animaModelBusy) { this.animaModelProgress = null; this.animaModelAggregate = null; this.animaModelError = null; }
    const tasks = [
      this.tagDictionaryRefreshStatus().then(status => {
        if (status && ['downloading', 'building'].includes(status.status)) this._tdPollInstall();
        else if (status?.installed) void this.tagDictionaryCheckUpdate(true);
      }),
      (async () => {
        const caps = await this.loadSystemCapabilities(true);
        await Promise.all([this.xfRefresh(true), this.faRefresh(true), this.tritonRefresh(true), this.mossAccelRefresh(true)]);
        if (caps) this._applyLateCapabilityDefaults?.();
        else this.toast(this.t('environment.capabilitiesRefreshFailed'), 'warning');
        this.updateReadonlyStates?.(true);
      })(),
      this._runEnvironmentLoaders(['animaModel', 'sd', 'cores', 'storage'].map(key => this._envResourceLoader(key))),
    ];
    this._environmentLoadPromise = Promise.allSettled(tasks);
    try { await this._environmentLoadPromise; }
    finally {
      this._environmentLoadPromise = null;
      this.environmentLoading = false;
      if (this.currentRoute === 'environment') this.renderEnvironment();
    }
  },
};
