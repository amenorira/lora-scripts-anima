<div align="center">

# lora-scripts-anima

_Local LoRA training workbench for Anima, SDXL, MOSS-Image, and Krea 2_

**Windows / Linux** | **NVIDIA CUDA & AMD ROCm** | **English / 中文 / 日本語**

<p>
  <a href="https://github.com/amenorira/lora-scripts-anima"><img alt="GitHub stars" src="https://img.shields.io/github/stars/amenorira/lora-scripts-anima"></a>
  <a href="https://raw.githubusercontent.com/amenorira/lora-scripts-anima/main/LICENSE"><img alt="License: MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-red.svg"></a>
</p>

<p>
  <a href="https://github.com/amenorira/lora-scripts-anima/blob/main/README.md">中文</a> |
  <a href="https://github.com/amenorira/lora-scripts-anima/blob/main/README-ja.md">日本語</a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> |
  <a href="#supported-models-and-reference-vram">Models & VRAM</a> |
  <a href="#features-and-interface-tour">Features & Tour</a> |
  <a href="#pre-training-previews">Previews</a> |
  <a href="#training-parameter-guides">Guides</a> |
  <a href="#launch-arguments-and-project-layout">Launch Args</a>
</p>

![Training monitor overview, hardware telemetry, and run controls](docs/images/monitor-overview.en-US.jpg)

| Training form, step calculation, and live TOML preview | Per-sample dataset diagnostics and outlier inspection |
| :---: | :---: |
| ![Training form and step calculation](docs/images/training-form.en-US.jpg) | ![Dataset diagnostics overview](docs/images/dataset-diagnostics.en-US.jpg) |

<sub>Local workspace for resumable model downloads, auto-tagging, AI captioning, tag editing, regularization images, LoRA rank resizing, pre-training previews, and live monitoring (demo samples and diagnostics shown).</sub>

</div>

---

## Quick Start

### Install and launch

| Platform | Setup Method | Launch Command |
|----------|--------------|----------------|
| Windows (beginner-friendly) | Click **Code → Download ZIP** on GitHub and extract completely | Double-click `start.bat` (or run `.\start.bat` in a terminal) |
| Windows / Linux | `git clone --depth 1 --no-tags https://github.com/amenorira/lora-scripts-anima.git` | Windows: `.\start.bat`<br>Linux: `bash start.sh` |

On first launch, the launcher detects your GPU hardware, displays the exact package plan, and prompts to create `venv` and install dependencies (pass `--quiet` / `-q` for unattended installation). Once the terminal prints `READY / 服务已就绪`, open **[http://127.0.0.1:12333](http://127.0.0.1:12333)** in your browser (if port 12333 is in use, an available port in `30000–30020` is selected automatically and printed in the terminal).

### Prerequisites

- **OS and Python**: 64-bit Windows or Linux. On first launch, Windows can install 64-bit Python 3.12 for the current user alongside existing Python versions without modifying `PATH`, and ZIP downloads can also install Git automatically. On Linux, install `git`, `python3.12`, and `python3.12-venv` beforehand.
- **GPU and driver**:
  - **NVIDIA (CUDA)**: Requires driver **R580 or newer**. The launcher installs **PyTorch 2.12.1 + CUDA 13.0** (RTX 30 / 40 / 50 series).
  - **AMD (ROCm)**: On Linux, the launcher installs **PyTorch 2.12.1 + ROCm 7.2** (recommended for RDNA3 RX 7000 / RDNA4 RX 9000 / CDNA). On Windows, experimental single-GPU support is available on **Windows 11 + Adrenalin 26.2.2 or newer** (RDNA3 RX 7900 series, RDNA4 RX 9070 series, Strix Halo), installing **ROCm 7.2.1 SDK + PyTorch 2.9.1 + ROCm 7.2.1** and `onnxruntime-directml`.
  - When both an NVIDIA discrete GPU and an integrated GPU are present, NVIDIA CUDA is prioritized automatically. Machines without a supported training GPU can still launch the GUI to prepare datasets and configurations.

<details>
<summary>ZIP repository setup, switching to dev, and rebuilding venv</summary>

- **Automatic Git setup for Windows ZIP downloads**: When `.git` is missing, `start.bat` offers to install Git for Windows and initialize the folder as an updateable repository tracking `main` only. Any differing source files are backed up to `bootstrap-backups/<timestamp>.zip` first, while `venv`, `models`, `output`, `config`, `cache`, and `logs` remain untouched. After syncing source files, the launcher restarts once and sets up `venv`. Failures before synchronization starts only show a warning and continue launching; interruptions during synchronization stop startup and retain the backup record for retry.
- **Switching to the `dev` branch**: After a shallow clone, run these commands the first time you switch to `dev`:
  ```sh
  git remote set-branches --add origin dev
  git fetch origin
  git switch --track origin/dev
  ```
  Use `git switch main` or `git switch dev` afterward. Run `git fetch --unshallow` for full commit history or `git fetch --tags` for tags.
- **Rebuilding `venv`**: If `venv` was created with an incompatible Python version, or if you copied the project folder to a machine with a different GPU vendor (for example NVIDIA → AMD), rename or delete `venv` and rerun the launcher to rebuild cleanly (the launcher warns and stops instead of mixing packages in place). `ameCORE` and `sd-scripts` share the main `venv` (common dependencies in [requirements.txt](requirements.txt), vendor-specific packages managed by `tools/runtime_profiles.py`).

</details>

## Supported Models and Reference VRAM

| Base Model | Training Engine | Native Algorithms | LyCORIS Algorithms | Reference VRAM at 1024px (Batch 1) |
|------------|-----------------|-------------------|--------------------|------------------------------------|
| SDXL | [sd-scripts](https://github.com/kohya-ss/sd-scripts) | LoRA / LoHa / LoKr | [LoCon / LoHa / LoKr](https://github.com/KohakuBlueleaf/LyCORIS) | ≥ 8 GB |
| Anima | [sd-scripts](https://github.com/kohya-ss/sd-scripts) | LoRA / LoHa / LoKr | LoCon / LoHa / LoKr | ~6.5 GB+ (bf16 + gradient checkpointing) |
| MOSS-Image | [sd-scripts](https://github.com/kohya-ss/sd-scripts) | LoRA / LoHa / LoKr | — | ~9–10 GB (ConvRot INT8; ~5.2 GB with block swap) / ~13.5 GB (bf16) |
| Krea 2 RAW DiT | ameCORE | LoRA | LoCon / LoHa / LoKr | Scaled FP8 / ConvRot INT8 & block swap |

- **One-click base model downloads**: Under **Environment → Models**, check required components and download base models, VAEs, text encoders, and preview LoRAs for Anima, Krea 2, and MOSS-Image into `models/` with resume support.
- **MOSS-Image**: Optionally trains DiT text projection and refiner layers while keeping the Qwen text encoder frozen.
- **Krea 2**: Powered by the built-in **ameCORE** training runtime, supporting online or disk latent and Qwen3-VL text caches, live run controls, preview sampling, and dataset diagnostics.
- See the [Memory and Speed Guide](docs/parameters/memory-optimization.en-US.md) for measured VRAM and step-time benchmarks across GPUs and block-swap settings.

## Features and Interface Tour

### 1. Training Configuration, Optimizers, and Four Pre-training Previews

- **Grouped form and config management**: Edit parameters alongside live step estimates and TOML output, and open the **Subset configuration** modal from the floating ring button on the training page to adjust per-subset repeats and timestep offsets in one place; export YAML presets, import YAML or legacy flat TOML files (with notices for ignored fields), and inspect past runs under **Training Records**.
- **LyCORIS adapter modal**: Configure LoCon / LoHa / LoKr with algorithm-specific fields, selectable kernel backends (`auto` / `Triton` / `TileLang` / `compile` / `Torch`), LoRA+, DoRA, and module-level target filtering (attention, MLP, AdaLN, etc.).
- **20+ built-in optimizers**: Includes AdamW (standard / 8-bit / Paged), StableAdamW, ADOPT, CAME, Adan, MARS, Lion (standard / 8-bit / Paged), Prodigy, ProdigyPlusScheduleFree, RAdamScheduleFree, AdamWScheduleFree, AdaFactor, Muon, SOAP, and LoRA-RITE, plus bundled Automagic3 / Automagic4 / Automagic5, experimental LoRA-Muon, and **EmoSens v3.9.3** (in `vendor/emo_optimizer/`, adapting step size from loss changes and logging stop hints; defaults to LR `1.0` on SDXL and `0.1` on Anima / MOSS-Image / Krea 2 with `constant` scheduler (warmup `0`); requires single GPU, gradient accumulation `1`, and no fp16, with LoRA+ and component LRs disabled), each with default starting values and constraint hints.
- **Preview prompt authoring**: Configure quality, positive, and negative sampling prompts or assemble them directly from dataset tags.

| Preview sampling and prompt settings | Assembling preview prompts from dataset tags |
| --- | --- |
| ![Preview sampling and prompt settings](docs/images/preview-settings.en-US.jpg) | ![Editing preview prompts from dataset tags](docs/images/preview-prompts.en-US.jpg) |

<a id="pre-training-previews"></a>

**Four visual pre-training previews** to verify settings before launching:
- **Bucket and crop preview**: Click **Preview image crops** under dataset settings to inspect original dimensions, bucket assignments, crop regions, and upscaling.
- **Timestep distribution preview**: Inspect probability density, loss weighting, high / mid / low noise shares, and median timestep shifts (see [Timestep Guide](docs/parameters/timesteps.en-US.md)).
- **Learning-rate curve preview**: Read warmup, decay, and restart values at any step and switch between DiT and text-encoder curves (see [Optimizer and Scheduler Guide](docs/parameters/optimizers.en-US.md)).
- **Matrix structure and file-size preview**: For Anima, MOSS-Image, or Krea 2, inspect per-module matrix shapes, effective rank / alpha, parameter counts, and **estimated weight file size** (see [Matrix Structure and File Size Guide](docs/parameters/matrix-preview.en-US.md)).

| Timestep distribution preview | Learning-rate curve preview |
| --- | --- |
| ![Timestep distribution preview: probability density, loss weighting, and noise-zone shares](docs/images/timestep-preview.en-US.png) | ![Learning-rate curve preview: warmup and cosine decay](docs/images/lr-preview.en-US.png) |

![Matrix structure preview: LoKr Kronecker decomposition and parameter count](docs/images/shape-preview.en-US.png)

### 2. Live Monitoring, Run Controls, and Sample / Dataset Diagnostics

- **Resource and loss monitoring**: Live NVIDIA / AMD GPU utilization, VRAM, temperature, power, and CPU / RAM metrics alongside loss trend analysis, live logs, and bundled TensorBoard.
- **Live run controls**: Pause/resume `sd-scripts` and `ameCORE` runs (SDXL / Anima / MOSS-Image / Krea 2), save weights or training state on demand, trigger manual preview sampling at any step, and resume from saved checkpoints across all four model types.
- **Sample comparison and dataset diagnostics**: Browse and pin preview samples side by side across epochs; use per-sample loss logs to compare residuals and per-epoch slopes within matching noise intervals, spotting hard-to-learn, mislabeled, or poorly cropped images with direct links to the Tag Editor.

| Sample browser and generation metadata | Side-by-side comparison across training stages |
| --- | --- |
| ![Training samples and preview sidebar](docs/images/sample-browser.en-US.jpg) | ![Comparing samples from different training stages](docs/images/sample-comparison.en-US.jpg) |

![Dataset diagnostics single-image inspection](docs/images/dataset-diagnostics-detail.en-US.jpg)

### 3. Tagging, AI Captioning, Regularization, and LoRA Resize (Sidebar: **Tools**)

- **Tagger**: Local auto-tagging with WD EVA02-Large, WD ViT-Large, CL Tagger, Camie Tagger, and [PixAI Tagger v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0) (local PyTorch inference with style tags; ~1.95 GB download on first use), featuring single-image inspection, category thresholds, and batch output.
- **AI Captioning**: Dedicated workspace connecting to any vision API compatible with OpenAI (Chat Completions / Responses) or Anthropic Messages protocols, with multi-length caption presets and resume support for unfinished images.
- **Tag Editor**: Chip and plain-text views, batch find-and-replace, deduplication, sorting, cleanup, edit-history restore, and offline **Danbooru Chinese dictionary** search with hover cards.
- **Regularization Images**: Batch-generate regularization images locally from prompts, with run resume, failed-item retry, and single-image regeneration.
- **LoRA Resize**: Resize and convert `.safetensors`, `.pt`, `.pth`, and `.ckpt` LoRAs with fixed rank (down-rank or zero-padded up-rank) or dynamic per-layer rank (Frobenius energy, cumulative singular value, or ratio), complete with cached SVD analysis, solving for target file size, and interactive charts.

### 4. Runtime, Acceleration, and Desktop Experience (Sidebar: **Environment**)

- **Runtime and models**: Check Python / PyTorch / GPU backend (CUDA / ROCm) versions and `sd-scripts`, `ameCORE`, and `LyCORIS` readiness; download base models and offline tag dictionaries with resume support.
- **Attention and training acceleration**:
  - **Anima / MOSS-Image / Krea 2**: Share `attn_mode` (`torch` / `flash` / `xformers`) and `split_attn`, defaulting to `torch` (PyTorch SDPA; AMD ROCm provides FlashAttention acceleration via built-in SDPA / AOTriton, with `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` enabled automatically during Windows ROCm training). On NVIDIA CUDA, you can optionally install standalone FlashAttention 2, xFormers, or **MOSS Text Acceleration (FLA + Conv1D)** from the Environment page (AMD ROCm automatically uses native PyTorch fallback).
  - **SDXL**: Supports `sdpa` (default on AMD ROCm) and `xformers` (NVIDIA CUDA) in the performance section.
- **Internationalization and desktop themes**: Chinese, English, and Japanese UI and built-in guides (auto-detects browser language and saves your choice), light / dark / ComfyUI themes, and a real-time backend connection indicator.
- **Release history and built-in updater**: Browse all releases and cross-version summaries in the two-column home view, run read-only update checks, and apply updates with automatic restart (see [Updating](#updating)).

## Training Parameter Guides

Built-in parameter documentation lives in `docs/parameters/` (also searchable by section, parameter name, and body text under **Parameter Guide** in the sidebar, or opened inline next to form fields with a link to the **Full guide** and zoomable screenshots):

- [Network Parameters Guide](docs/parameters/network-parameters.en-US.md): LoRA / LoHa / LoKr comparison, rank and alpha, DoRA, MOSS text layers, and Krea 2 target modules
- [LoRA+ Guide](docs/parameters/lora-plus.en-US.md): Asymmetric matrix learning rates, recommended ratios, optimizer compatibility, and evaluation
- [AdaLN Modulation Guide](docs/parameters/adaln.en-US.md): Role of modulation layers, default scope differences between native networks and LyCORIS, and when to enable them
- [Matrix Structure and File Size Guide](docs/parameters/matrix-preview.en-US.md): Per-module shapes, parameter-count alignment across algorithms, supported scope, and disk-size estimates
- [Optimizer and Scheduler Guide](docs/parameters/optimizers.en-US.md): Quick selection across five optimizer groups, starting learning rates per model, scheduler curves, and optimizer-specific options
- [Timestep Guide](docs/parameters/timesteps.en-US.md): Flow-matching timestep sampling, high / mid / low noise learning roles, loss weighting, and subset offsets
- [Memory and Speed Guide](docs/parameters/memory-optimization.en-US.md): Recommended settings by VRAM tier, partial gradient checkpointing, VRAM usage limits, ConvRot INT8, and block-swap benchmarks
- [Dataset Diagnostics Guide](docs/parameters/dataset-diagnostics.en-US.md): Six-state residual and slope rules, zone-shading filters, and single-image inspection workflow

## Updating and Remote Access

### Updating

- **Built-in updater (recommended)**: When the trainer is launched via `start.bat` or `start.sh` from an official Git clone, you can check for updates from the home header or **General Settings → Application updates**, preview trilingual cross-release changelogs on the home page, and trigger **Update and restart** from those entry points or the bottom-left status popover.
  - **Checks and restart flow**: Background checks run read-only inside the cache directory without touching repository files; applying an update hands off to the launcher to fast-forward the branch, sync Python dependencies if needed, and restart automatically, after which the browser reloads once ready.
  - **Safety guards**: Updates are blocked when tasks are active, tracked files have local edits, the branch has diverged, or the request comes from an unauthenticated remote client (use localhost or `--auth`).
  - **Automatic checks and ZIP downloads**: Automatic check frequency can be set to "On startup", "Every 6 hours" (default), "Daily", "Weekly", or "Off" under **General Settings → Application updates**; ZIP downloads also support lightweight version checks.
- **Manual update**: Close the trainer before updating. On Windows, double-click **`update.bat`**, then run `start.bat` once the update completes; on Linux (or manually), run `git pull --ff-only` in the project root. Updates fast-forward the current branch without touching `config/`, `models/`, `train/`, or `output/`, and stop safely if tracked source files have local edits, staged edits, or a diverged branch.

<details>
<summary>Legacy configuration preservation and cross-folder migration</summary>

Default templates live in `tools/defaults/`; startup creates only missing configuration files without overwriting existing ones. Legacy sample prompts and Accelerate configs that stopped being tracked by Git are backed up and preserved automatically during updates. To migrate an older folder that has no `update.bat`, run `& "new-ZIP-folder\update.bat" "--bootstrap-root=absolute-path-to-old-project"` in PowerShell without replacing its virtual environment.

</details>

### Remote access and slow connections

For SSH access, forward only the GUI port. Open the bundled TensorBoard by appending `/tensorboard/` to the GUI URL, such as `http://127.0.0.1:12333/tensorboard/` (substitute your local forwarded port if different; check `logs/tensorboard.log` if TensorBoard fails to start).

If loading preview images over a remote link delays real-time status updates, enable **Slow connection compatibility** under **General Settings** to load thumbnails one at a time. Before you choose a preference, this mode defaults on automatically when the browser reports a slow connection or data saver mode.

## Launch Arguments and Project Layout

Pass arguments to the launch script as needed, for example `.\start.bat --listen` or `bash start.sh --port 12345`.

To require a password on the LAN, start with `.\start.bat --listen --auth "username:password"` (or pass credentials via `--auth-file` / the `ANIMA_AUTH` environment variable to keep them out of shell history and process listings) and sign in at the browser prompt. With `--listen` alone, anyone who can reach the port can control the trainer. On untrusted networks, encrypt the connection with an HTTPS reverse proxy or SSH tunnel.

<details>
<summary>View all launch arguments</summary>

| Argument | Scope | Type | Default | Description |
|----------|-------|------|---------|-------------|
| `--host` | Backend server | str | `"127.0.0.1"` | Server listen hostname |
| `--port` | Backend server | int | `12333` | Server listen port (falls back to `30000–30020` when omitted; passing `--port` enables strict port mode) |
| `--strict-port` | Backend server | bool | `false` | Exit with an error instead of falling back if the requested port is occupied |
| `--listen` | Backend server | bool | `false` | Listen on `0.0.0.0` for LAN or external access |
| `--auth` | Backend server | str | Off | Require HTTP Basic authentication for the UI, API, WebSocket, and TensorBoard proxy on any bind address. Format: `username:password` |
| `--auth-file` | Backend server | str | Off | Read `username:password` from the first non-empty line of a file for HTTP Basic authentication |
| `--data-dir` | Backend server | str | Project root | External base directory for `models`, `train`, `output`, `config`, and `logs` (env: `ANIMA_DATA_DIR`) |
| `--root-path` | Backend server | str | Empty | Reverse proxy mount path prefix, such as `/proxy/12333` (env: `ANIMA_ROOT_PATH`) |
| `--forwarded-allow-ips` | Backend server | str | `"127.0.0.1"` | Trusted proxy IPs for `X-Forwarded-*` headers (env: `ANIMA_FORWARDED_ALLOW_IPS`) |
| `--skip-prepare-environment` | Backend server | bool | `false` | Skip dependency check and repair at startup |
| `--skip-prepare-onnxruntime` | Backend server | bool | `false` | Skip the ONNX Runtime (CUDA / DirectML / CPU) check only |
| `--disable-tensorboard` | Backend server | bool | `false` | Do not launch the bundled TensorBoard |
| `--tensorboard-port` | Backend server | int | `0` | Internal TensorBoard port; `0` picks a free port automatically (accessed via `/tensorboard/`) |
| `--dev` | Backend server | bool | `false` | Developer mode (enables CORS and auto-reload) |
| `--backend` | Launcher script | str | `auto` | Select GPU backend: `auto` / `cuda` / `rocm` (env: `ANIMA_GPU_BACKEND`) |
| `--quiet` / `-q` | Launcher script | bool | `false` | Create `venv` and install dependencies unattended; skips optional Git setup prompts |
| `--skip-runtime-sync` | Launcher script | bool | `false` | Keep a compatible preinstalled CUDA / ROCm PyTorch (`>=2.9.1`) instead of syncing (env: `ANIMA_SKIP_RUNTIME_SYNC=1`) |
| `--venv` | Linux launcher | str | `./venv` | Custom virtual environment directory path (env: `ANIMA_VENV_DIR`) |
| `--use-system-python` | Linux launcher | bool | `false` | Reuse the system Python 3.12 instead of creating/using `venv` (env: `ANIMA_USE_SYSTEM_PYTHON=1`) |
| `--setup-git` | Windows launcher | bool | `false` | Perform the recommended Git install and ZIP repository setup non-interactively |
| `--skip-git-setup` | Windows launcher | bool | `false` | Suppress Git installation and repository setup prompts for this launch |

</details>

### Key user directories

- `models/` — Default directory for base models, VAEs, text encoders, and preview acceleration LoRAs
- `train/` — Default directory for training datasets (images and matching caption files)
- `output/` — Saved LoRA weights, resume states, preview samples, and run records
- `config/` — Autosaved form drafts, presets, and local settings
- `logs/` — Application logs (`anima.log`) and `tensorboard.log`

<details>
<summary>View full project and source directory tree</summary>

```text
lora-scripts-anima/
├── models/ / train/ / output/  ← Models, datasets, and training outputs (protected user data)
├── config/ / logs/             ← Local settings, autosaves, and runtime logs
├── amecore/                    ← Built-in training runtime engine (Krea 2)
├── vendor/
│   ├── sd-scripts/             ← Anima / SDXL / MOSS-Image training engine (pinned upstream snapshot)
│   ├── lycoris/                ← LyCORIS adapter backend (pinned upstream snapshot)
│   ├── emo_optimizer/          ← EmoSens v3.9.3 adaptive optimizer
│   ├── automagic_optimizer/    ← Automagic3 / Automagic4 / Automagic5 adaptive optimizers
│   └── lora_muon/              ← LoRA-Muon experimental optimizer
├── backend/                    ← FastAPI backend
│   ├── server/                 ← App assembly, HTTP routes, static assets, and proxy
│   ├── core/                   ← Real-time task coordination, install-job lifecycle, and built-in updater
│   ├── training/               ← Field registry, config validation, step estimation, caches, and execution
│   ├── monitor/                ← Resource monitoring, sample comparison, history, and dataset diagnostics
│   ├── tensorboard/            ← Embedded TensorBoard service, plugins, and UI integration
│   ├── tageditor/              ← Tag Editor backend
│   ├── tagger/                 ← Local taggers (WD / CL / Camie / PixAI) and AI captioning endpoints
│   ├── regularization/         ← Regularization image generation, sampling, and recovery
│   ├── lora_resize/            ← LoRA rank resizing and per-layer SVD analysis
│   └── gui.py                  ← Internal GUI server entry (invoked by launch scripts)
├── frontend/                   ← Alpine.js SPA frontend
│   ├── js/                     ← Feature modules (app / training / monitor / environment / tagger / tag-editor / tag-dictionary / regularization / lora-resize / docs / shared)
│   ├── templates/              ← On-demand workspace HTML templates
│   ├── tensorboard/            ← TensorBoard bootstrap, themes, and timestep charts
│   └── css/ / i18n/ / assets/   ← Stylesheets, trilingual locale bundles, and static assets
├── docs/                       ← Built-in parameter guides (docs/parameters/) and UI screenshots
├── tools/                      ← Launcher bootstrap, runtime profiles, accelerator installers, and utilities (dev scripts in tools/dev/)
├── tests/                      ← Backend regression and frontend interaction tests
├── start.bat / start.sh        ← Windows / Linux launch scripts
├── update.bat                  ← Windows fast-forward update script
└── requirements.txt            ← Common dependency list shared by backend and both training engines (PyTorch and vendor packages managed by tools/runtime_profiles.py)
```

</details>

## Acknowledgements

- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) — Anima / SDXL / MOSS-Image training engine
- [KohakuBlueleaf/LyCORIS](https://github.com/KohakuBlueleaf/LyCORIS) — LoCon / LoHa / LoKr training algorithms and adapter support
- [Akegarasu/lora-scripts](https://github.com/Akegarasu/lora-scripts) — Early design reference

## License

This project is released under the [MITNC-1.0 (MIT + NO CLAUDE) License](LICENSE) (`LicenseRef-MITNC-1.0`). This license applies only to this project's original source code and documentation, and imposes no restrictions on model weights or datasets trained by users. Third-party components under `vendor/`, `frontend/js/vendor/`, and `frontend/assets/fonts/` retain their original licenses (Apache-2.0 / MIT / BSD-3-Clause / SIL OFL 1.1, etc.).
