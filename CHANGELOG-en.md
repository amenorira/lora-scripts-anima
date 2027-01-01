# Changelog

[中文](CHANGELOG.md) | [日本語](CHANGELOG-ja.md)

All notable changes to this project are documented in this file.

## v27.101.7dfff - 2027-01-01

> **Model Directory Change**
>
> Model download and detection directories now match the ComfyUI layout. Existing models do not need to be re-downloaded—create the corresponding subdirectories under `models/`, move your files into them, and update paths in your configs. Unmoved legacy paths in existing configs remain readable, but the Environment page only detects files in the new subdirectories.
>
> | Component | Target Directory |
> | :--- | :--- |
> | Diffusion models | `models/diffusion_models/` |
> | Text encoders | `models/text_encoders/` |
> | VAE | `models/vae/` |
> | Preview LoRA | `models/loras/` |

This update aligns model directories with ComfyUI, fixes version display after in-app updates, and improves terminal output for dependency installation and the launcher.

### Model Directories

- **Organized by component type:** Downloads, default paths, and local scans now use component subdirectories across Anima, Krea 2, regularization, and the Environment page.

### Application Updates

- **Fixed version mismatch after updates:** After an in-app update and restart, both the displayed version and the Home **Just updated** badge now accurately reflect the updated release.

### Installation & Launcher

- **Restored live `uv` download progress:** Interactive terminals now show native real-time progress bars and colored output when installing dependencies.
- **Upgraded `einops` to `0.8.2`:** Eliminates `SyntaxWarning` messages under Python 3.12.
- **Fixed startup timing and launcher messages:** First-time dependency installation is no longer counted toward server startup time, and duplicate bilingual text in the Windows launcher has been cleaned up.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v27.101.7a521...v27.101.7dfff)

## v27.101.7a521 - 2027-01-01

This update focuses on two everyday workflows: a ground-up rewrite of the built-in file browser alongside a fix for Windows native file dialogs, plus automatic download mirror benchmarking with isolated caches for dependency installs, along with a cleaner live-run shortcut on the training page.

### File & Folder Selection

- **Refreshed built-in file browser:** Browse nested folders like a desktop file explorer, type or paste paths directly in the address bar, navigate across local drives, create folders inline, and search across subfolders.
- **Tailored for training workflows:** Dataset directories display image counts and captioning progress; output directory selection collapses past training runs by default with a nesting warning, and fixes an issue where choosing an output folder mistakenly opened the training dataset directory.
- **Fixed Windows native file picker:** Switched to modern Windows system dialogs without depending on `tkinter`, fixing broken native pickers and repeated terminal warnings after the launcher installs standalone Python. Local picker buttons are also hidden automatically on remote connections.

### Dependency Installation & Launcher

- **Automatic speed-based mirror selection:** Removed throttled default mirrors in favor of concurrent download speed tests across PyPI and PyTorch candidates, picking the fastest working mirror while keeping official sources as fallback.
- **Isolated cache without filling the system drive:** Dependency installs now isolate host pip / uv settings and store temporary downloads and extractions under `cache/pip_tmp` inside the project directory, cleaning up automatically when finished.
- **Clearer install progress and error reporting:** Both the launcher and the Environment page now show live install phases, download speeds, and active mirrors, with clear reasons when an install fails. Windows Python downloads also gain multi-source fallback and Microsoft signature verification.

### UI Polish

- **One-click jump to Monitor while running:** During training or regularization generation, the bottom-right **Start Training** button turns directly into **Go to Monitor** or **View Generation Task**, replacing the old status banner and highlighting paused runs in amber.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v27.101.00001...v27.101.7a521)

## v27.101.00001 - 2027-01-01

As our New Year release entering 2027, this update introduces our built-in **ameCORE** training runtime (taking over Krea 2 training), an **in-app updater with a two-column Home view**, a rebuilt **Subset configuration** modal, and **full-text search in the Parameter Guide**, alongside extensive fixes for training stability, multi-GPU sync, and UI polish. Happy New Year!

### Built-in ameCORE Runtime & Krea 2 Upgrade

- **Krea 2 migrated to built-in ameCORE:** Replaces the third-party `musubi-tuner` backend with our composable `ameCORE` runtime, aligning Krea 2 form controls and workflows with Anima and MOSS-Image while displaying ameCORE version status on the Environment page.
- **Full live controls and diagnostics:** Krea 2 runs now support pause/resume, on-demand checkpoint and state saves, manual preview sampling, checkpoint resuming, and per-sample dataset diagnostics.
- **Lower VRAM and faster training:** Adds Scaled FP8 / ConvRot INT8 quantization, BlockSwap, trailing checkpoint skipping, and per-block `torch.compile`, paired with improved CUDA / ROCm attention dispatch, fused native LoRA ops, and dynamic-length text caching.
- **Richer network and timestep controls:** Supports native LoRA and LyCORIS, preset or regex target-layer filtering, timestep bounds with distribution shape preservation, and live `caption_dropout_rate` updates when reusing disk text caches.
- **Multi-GPU and stability fixes:** Fixed multi-GPU gradient sync and disk-cache consensus, CPU activation offload device mismatches, `module_dropout` with `torch.compile` crashes, and checkpoint resume edge cases.

### In-App Updater & Two-Column Home View

- **Check, preview, and update inside the app:** Runs read-only update checks inside the cache directory without modifying repository files. When launched via `start.bat` or `start.sh`, preview trilingual cross-release changelogs and click **Update and restart** to fast-forward, sync dependencies if needed, and reload automatically.
- **Safety guards and check frequency:** Blocks updates when tasks are active, tracked files have local edits, the branch has diverged, or a remote client is unauthenticated. Configure five check intervals (including Off) under **General Settings → Application updates**; ZIP installs also receive lightweight version notifications.
- **Compact header and two-column Home layout:** Consolidates the brand header and update actions at the top, pairing single-release reading on the left with a full release-history rail on the right, supporting cross-release summaries, arrow-key navigation, and a narrow-window dropdown.

### Subset Configuration Modal & Parameter Guide Search

- **Floating ring button and Subset configuration modal:** Moves dataset repeats and per-subset timestep offsets out of the main form into a draggable edge button (hover to preview shares and offsets). Click to open **Subset configuration** for centralized editing with bidirectional sliders and live distribution previews.
- **Full-text Parameter Guide search and inline modal upgrades:** Organizes guides into Training & Optimization and Network Architecture with per-locale search across headings, parameter names, and body text (shortcut focus and IME support). Inline field help modals now support internal jump history, opening the **Full guide**, and click-to-zoom screenshots.

### Form Validation, UI Polish & Documentation

- **Cleaner form controls and unified validation:** Removes deprecated WandB logging (legacy configs warn and fall back to TensorBoard), hides unused options on Krea 2, hides inline preview fields when an external prompt file is set, and aligns timestep range, quantized DoRA, and paired-optimizer validation.
- **UI layout and log parsing fixes:** Refines GPU and task layout in the status popover with shorter sidebar status labels, fixes clipped English descenders, and fixes Krea 2 log progress alignment and sampling status parsing.
- **Synchronized trilingual docs and hints:** Updated Chinese, English, and Japanese READMEs, five parameter guides, and matching field hints.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1229.2b052...v27.101.00001)

## v26.1229.2b052 - 2026-12-29

This release upgrades **Training Monitor and output file management**, smooths out **route transitions, sidebar navigation, and TensorBoard loading**, sets **ComfyUI** as the default theme for new sessions, and adds step-estimate summaries in the preview header, full Japanese changelogs, and a fix for concurrent environment-check errors.

### Training Monitor & Output Files Upgrade

- **Redesigned Outputs management:** Consolidated the toolbar into a single row with a categorized disk-usage bar, quick category filtering, and direct folder access. Unified table layouts across checkpoints, resume states, configs/logs, and sample images (collapsed by default), with group select-all, Shift-range selection, single-row delete, quick selection for non-best checkpoints or resume states, and clear protection badges for metadata files. Also fixed lowest-loss detection when epoch and final checkpoints coexist, non-sortable checkpoint headers, and resuming directly after a live run finishes.
- **Full-phase progress and error navigation in Overview:** The master progress bar now reports non-step phases including model loading, caching, FP8 quantization, compilation warmup, weight swaps, and saving, with a compact per-epoch progress bar and step readout underneath. Sampling warnings and training failures summarize common causes and jump directly to the corresponding log line.
- **Inline log progress pills and top navigation controls:** Collapsed training and sampling progress blocks now appear as inline pills with mini progress bars, duration, loss delta, and anomaly badges, and can be collapsed by clicking the left guide line when expanded. Moved the floating Top/Bottom jump buttons into the top toolbar so they no longer cover log text.

### Route Transitions, Sidebar & Default Theme

- **Flicker-free page switching and global progress bar:** Fixed blank frames, header flashes, delayed preview panes, rail jumps, and scroll jumps when switching routes or returning to training and tool workspaces, adding a subtle main-area crossfade. Unified the top progress bar across main pages and cached loaded workspace templates for faster reentry.
- **Smoother TensorBoard startup and handoff:** Displays theme- and locale-aware loading states while TensorBoard starts, then reveals and reuses the view smoothly once ready.
- **Refreshed sidebar selection and ComfyUI default theme:** Replaced the notched sidebar tab with a clean inset tonal pill using short same-group glide and in-place cross-group fade, fixing hover color stacking, hidden focus rings, and collapse jank. Unconfigured sessions now default to the ComfyUI theme without altering saved user preferences. Fixed active segmented buttons and log mini-toggles losing accent styling on hover.

### Training Form, Localization & Stability Fixes

- **Step summary and jump link in Preview header:** The right-hand parameter preview header displays estimated total steps and epochs, and clicking it expands and focuses the step-estimate panel on the left.
- **Improved Regularization and Loss guidance and bounds:** Added trilingual descriptions, practical ranges, and the `noise_offset` guide link, refined default step sizes with min/max bounds, and automatically hid unused `huber_scale` when SNR scheduling is selected on SDXL.
- **Complete Japanese changelog and trilingual prompts:** Added `CHANGELOG-ja.md` and aligned home changelog display, TensorBoard placeholders, and AI Captioning error messages across Chinese, English, and Japanese.
- **Fixed sporadic 500 errors during concurrent environment checks:** Resolved a race when refreshing Python's import cache across concurrent status checks (including intermittent 500 errors on Windows).

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1227.0d880...v26.1229.2b052)

## v26.1227.0d880 - 2026-12-27

This release focuses on syncing an **upstream Automagic optimizer learning-rate fix**, alongside **faster Environment page loading and refreshes**, removing the `pandas` dependency, and improving reliability across training form validation, AI Captioning, and the Training Monitor.

### Automagic Optimizer Learning-Rate Fix

- **Keep group and pool learning rates in sync:** Ported the upstream AI Toolkit fix to Automagic3, Automagic4, and Automagic5 so learning rates stay aligned across groups and pools when parameter states reset or activate lazily.
- **Apply updated learning-rate bounds immediately on resume:** Resuming from a checkpoint now immediately clamps restored group and pool learning rates to the current min/max bounds instead of carrying stale values forward.

### Environment Page & Stability Improvements

- **Faster Environment loading and refresh:** Loads Environment sections in parallel and keeps Refresh All from blocking on remote tag-dictionary checks; routine checks use lightweight local verification to avoid redundant background probes and state races when refreshing or switching tabs.
- **Component status sync and lighter dependencies:** Automatically refreshes MOSS acceleration status after installing Triton, fixes the model list staying stuck on loading after a failed request, and removes the `pandas` dependency from WD14 local tagging for leaner installs.
- **More complete live form validation:** Aligned validation rules across training engines so invalid resolution step multiples, missing LoRA+ ratios, mismatched base-weight multipliers, and H2D-only block swap without gradient checkpointing are caught directly in the form.
- **More reliable and safer AI Captioning:** Fixed Vision API single-image concurrency locks remaining held after cancellation or errors, added automatic cleanup for expired uploaded images with better retry and error handling, and hardened custom API endpoint validation.
- **Monitor, TensorBoard, and UI fixes:** Fixed training log fold ordering and restoring cleared numeric fields on the Regularization page, and improved artifact list rendering and TensorBoard timestep view cleanup when tabs are hidden or left open.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1226.7ee51...v26.1227.0d880)

## v26.1226.7ee51 - 2026-12-26

This release shortens **routine startup wait time**, adds a **global sidebar status popover** for background tasks and GPU status, introduces a **Model Download Source** setting, and improves large-file download handling, alongside fixes for optimizer parameter resets, training log jumps, and leftover Windows background processes.

### Faster Startup & Background Preparation

- **Shorter routine startup wait:** Skips redundant dependency checks when the environment is unchanged and defers loading heavy components, shortening the wait before the UI opens; falls back automatically to full verification and repair on changes or errors.
- **Background preparation and priority TensorBoard loading:** GPU detection, TensorBoard, run history, and shape previews prepare in parallel in the background without blocking page load, and GPU detection does not retain VRAM after finishing. TensorBoard displays currently selected or latest curves first and updates automatically once remaining history loads.

### Global Sidebar Status Popover

- **Cross-page task and connection status:** Clicking the sidebar footer expands a popover showing live progress for training, model downloads (including file assembly), regularization, batch tagging, LoRA Resize, and environment installs without switching pages, while the collapsed sidebar displays a progress ring and active task count. The header shows local or remote connection type, signal quality, latency, and disconnect notices.
- **On-demand GPU status:** Displays current GPU temperature, power draw, VRAM usage, and load inside the popover; data is collected only while expanded to avoid background overhead when closed.

### Model Download Source & Download Improvements

- **Download source selection in General Settings:** Renamed **UI Settings** to **General Settings** and added a persistent **Model Download Source** option (Auto, Hugging Face, ModelScope, HF Mirror) that takes effect immediately, replacing the previous environment-variable configuration. Auto mode selects the fastest source by measured speed and latency, and mirror selection is unified across startup and UI installs.
- **Large-file assembly and cancellation handling:** Optimized large-file assembly with live **Assembling** and **Switching source** status indicators to avoid displaying 100% before completion. Slow connections cancel promptly, and full-disk or permission errors stop immediately with an error message rather than retrying across mirrors or deleting downloaded files.

### Form, Log & Stability Fixes

- **Preserve settings across optimizer switches:** Retains gradient accumulation, full BF16, LoRA+, warmup steps, and Krea 2 / MOSS settings across standard optimizer switches, restores prior values when switching back from restricted optimizers (such as EmoSens, ScheduleFree, Automagic, AdaFactor, and ProdigyPlus), and improves single-field undo and Krea 2 legacy config compatibility.
- **Training log position and alert detection:** Fixed blank views and scroll jumps when searching, leaving match-only mode, filtering log levels, or starting a new run; preserves reading position across tab, fold, and wrap toggles, avoids interrupting text selection during live output, clears stale highlights in expanded blocks, and improves warning and error detection.
- **Windows background process exit and GPU detection:** Exits TensorBoard and other background processes together with the main app to avoid leftover processes; Windows GPU detection lists only currently connected devices so removed or swapped GPUs are no longer shown.
- **Form input and page interaction fixes:** Numeric fields no longer overwrite values mid-input, and the file picker supports filtering by subfolder path; fixed Tag Editor badge overlap and leave-page refresh locks, light-theme button hover and narrow-window Docs overflow, AI Captioning errors over LAN access, and memory growth during long browser sessions.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1223.53bed...v26.1226.7ee51)

## v26.1223.53bed - 2026-12-23

This release introduces the **Automagic5 adaptive optimizer (experimental)** from [AI Toolkit](https://github.com/ostris/ai-toolkit) across all four training types, updates optimizer badges and trilingual guides, and adds **ModelScope model downloads with automatic multi-source routing**.

> **Experimental notice:** `Automagic5` is still experimental and under active development upstream in AI Toolkit. Its parameters, defaults, or internal update behavior may change in future releases; run small comparison tests before relying on it for long runs and watch future changelogs.

### Automagic5 Adaptive Optimizer

- **Added Automagic5 across all four training types:** Supported on Anima, SDXL, MOSS-Image, and Krea 2 with full parameter validation, adaptive LR logging, and checkpoint resume. Compared with Automagic3 / Automagic4, Automagic5 adds 8-bit first-moment momentum, adapts and naturally decays learning rates from gradient-to-update alignment, and isolates dominant gradient directions on 2D+ matrices to curb overshoot, mitigating both LR collapse and LR runaway seen in earlier versions.
- **Full UI controls with safe defaults:** Exposes all active parameters (`beta1`, `beta2`, `snr_decay`, `lr_rate`, `dir_decay`, `auto_pools`, `fused`, `use_triton`, plus `move_decay` when `beta1=0`). Defaults to a `1e-4` starting rate and `1e-3` ceiling for short LoRA runs, keeps fused updates and Triton kernels off by default, preserves FP32 trainable weights, and disables LoRA+.
- **Cross-platform Triton handling:** CUDA users can opt in to fused Triton kernels for faster optimizer steps; AMD ROCm, CPU, and CUDA environments without Triton automatically fall back to PyTorch across the UI, config import, preflight checks, and runtime with clear notices.

### Optimizer UI, Docs & Fixes

- **Updated optimizer badges and trilingual copy:** Added an **Experimental** badge for `Automagic5`, marked `Automagic4` (retired upstream in AI Toolkit) as **Deprecated** while preserving legacy config and checkpoint compatibility, and removed the redundant **Ignores scheduler** badge. Rewrote Automagic dropdown descriptions, field hints, and parameter guides in Chinese, English, and Japanese.
- **Fixed form and validation edge cases:** Aligned `beta1=0` / `0.0` matching for `move_decay` across the UI, backend validation, and YAML export while ignoring inactive `move_decay` values; fixed manual input clamping onto exclusive numeric bounds, empty `max_grad_norm` unlocking fused updates, and `gpu_ids` forwarding in Krea 2 validation.

### ModelScope & Multi-Source Downloads

- **Added ModelScope mirror support:** Enabled ModelScope downloads for official Anima, Krea 2, MOSS-Image, and PixAI Tagger repositories (with SHA-256 verification for PixAI) under a unified download pipeline shared by models, taggers, dictionaries, and prebuilt wheels.
- **Automatic route selection and active host display:** Benchmarks latency and throughput before downloading to choose between ModelScope, hf-mirror, and Hugging Face, with environment variable overrides for manual source selection, and displays the active download host beside progress bars on the Environment page.
- **Improved multi-source reliability:** Added ModelScope chunk size probing, per-host auth header isolation, cross-source resume consistency checks, and automatic concurrency backoff on HTTP 429 rate limits.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1220.13658...v26.1223.53bed)

## v26.1220.13658 - 2026-12-20

Changed the project license to MITNC-1.0 (MIT + NO CLAUDE).

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1220.0d160...v26.1220.13658)

## v26.1220.0d160 - 2026-12-20

This release introduces **unified multi-keyword list search**, refines **training type and history displays**, updates **optimizer descriptions, badges, and trilingual guides**, and delivers broad **startup, training form, monitor refresh, and large-dataset I/O performance optimizations**.

### Search & UI Improvements

- **Unified multi-keyword list search:** Training records, output files, dataset diagnostic images, parameter tables, and LoRA Resize layer lists now share a consistent search bar supporting space-separated multi-term filtering across columns, in any order, with either slash style.
- **Improved training type and history display:** Grouped the training type selector on the left with per-option base model descriptions; preserved timestamps and task suffixes for runs with the same output name on history banners, with pagination scrolling back to the top and updating focus; and highlighted distinguishing parent folders in history cards and directory inputs.
- **Aligned layouts and separators:** Aligned Environment overview summaries and component columns, and removed redundant middle dots and dashes across the UI and docs.

### Optimizer Guides & Fixes

- **Updated optimizer badges and descriptions:** Standardized `Automagic3`, `Automagic4`, and `EmoSens` badges to **Auto LR** and **External Sched Off** (removing the experimental label); added VRAM, step-size, and constraint details to dropdown descriptions, fixed the Prodigy locked-LR hint, and synced all three optimizer guides.
- **Fixed trilingual copy and docs:** Corrected factual inaccuracies, formula display, and missing translations across the UI, READMEs, and parameter guides, unified terminology and parameter names, and clarified validation errors and bilingual logs.
- **Fixed file picker and navigation races:** Prevented stale responses from overwriting active state when rapidly re-entering AI Captioning or reopening the file picker (including folder creation); added `.pth` support to the built-in model picker and skipped `sample`, `log`, and training state directories under outputs.

### Performance

- **Improved startup and page loading:** Switched step estimation to a lightweight implementation so the main process no longer loads heavy training dependencies at startup, reducing startup and shutdown time; loads training fields, workspace templates, and history configs in parallel, and reuses the scan plan when AI Captioning restores its last folder.
- **Reduced training form interaction overhead:** Scoped form updates to affected fields to avoid whole-form recalculations during edits, skipped LyCORIS preview updates while the modal is closed, and streamlined outside-click menu handling, panel resizing, long-path truncation, and scroll-position saves.
- **Localized monitor and large-list updates:** Live hardware updates refresh only the active resource bar and pause while the tab is hidden; toggling output file selections patches rows and toolbar controls in place to preserve scroll position; reduced hover and filter overhead on large Dataset Diagnostics scatter plots.
- **Reduced history and background read overhead:** Expanded config, metadata, and result caches to avoid repeated disk reads with large run histories, streamlined checkpoint loss matching and sample preview loading, separated GPU and system telemetry sampling, and kept network-drive and environment checks from stalling UI updates.
- **Optimized Tag Editor, tagging, and regularization I/O:** Parallelized cold directory loads in the Tag Editor, cached paginated queries while unsaved edits are active, skipped hidden chip rendering in plain-text mode, and avoided full chip refreshes on empty dictionary lookups; decoupled AI Captioning thumbnail reads from annotation scans, reduced memory retained during batch folder tagging, and reused image validation and preview caches in Regularization.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1213.0bdc0...v26.1220.0d160)

## v26.1213.0bdc0 - 2026-12-13

This release enhances **training log search and error navigation**, adds **live preview sampling progress** to the training monitor, and improves performance across **batch tagging, tag editing, and page reloads**, alongside form UX, dropdown, theme contrast, and ROCm compatibility improvements.

### Training Monitor & Logs

- **Enhanced log browsing and troubleshooting:**
  - Filter logs by Warning/Error level, show search matches only, jump to a line number via `Ctrl+G`, and toggle word wrap.
  - Displays an error summary banner at the top when training errors are detected, with one-click jump to the error line and error copy.
  - Automatically collapses consecutive training and sampling progress lines (preserving the live tail line), supports bidirectional scroll loading, pause-follow with unread line counts, and incremental log indexing with batched search for responsive large-log lookup.
- **Live preview sampling progress:**
  - Displays current sampling stage beside the overall progress bar, including prompt encoding, queued state, sample index with denoising steps, and decoding/saving.
  - Tracks sampling independently from training progress so sampling does not distort training step counts, speed, or ETA.

### Performance

- **Faster batch tagging:** Reuses resolved paths during preflight while distinguishing similarly named files and directories on Windows; folder batch tagging prunes low-score candidates early and trims category details while retaining full scores for single-image threshold tuning.
- **Faster tag editor loading and saving:** Reuses scan metadata and save sessions, loads images and tags in batches, and preserves concurrent edits made while saving.
- **Faster previews and page reloads:** Shares matching thumbnail preview caches between the Tag Editor and Crop Preview, reduces redundant path resolution during large-dataset prompt statistics, and caches frontend scripts and stylesheets by content version.

### UI & Form Interactions

- **Jump from TOML preview to form fields:** Clicking a parameter name in the TOML preview expands its section and focuses the corresponding control (routing composite keys to their primary control) while preserving text selection and copy.
- **Middle-ellipsis for long paths:** Training form and preview LoRA path inputs elide the middle portion when space is limited so filenames stay visible; focusing aligns to the clicked side while preserving the full raw path.
- **Unified dropdown menus and positioning:** Standardizes dropdown styling and localized status badges across workspaces and adjusts multi-GPU and tag filter menu widths; reopening preserves scroll position, keyboard search/navigation scrolls targets into view, and physical-pixel alignment fixes text shift under fractional display scaling.
- **Theme contrast and default dark theme:** Refines grayscale contrast across Light, Dark, and ComfyUI themes, aligns native controls, scrollbars, and TensorBoard header colors, and fixes hover red-highlight overrides on quick-remove tags; fresh installations now default to the Dark theme while preserving existing user and system-follow preferences.
- **Layout and motion fixes:** Eliminates layout shifts caused by sampling status pills and scrollbar toggles, improves long-title wrapping and row alignment on history cards, unifies resize handles across multi-line textareas and dataset diagnostics, and fixes LyCORIS modal animation interruptions and flicker.

### Compatibility & Reliability Fixes

- **Unified ROCm compatibility checks:** Aligns attention backend, compile mode, and optimizer compatibility rules across the training form, config import, and preflight checks, preventing parameter loss when reusing history configs across model types.
- **Fixed environment refresh and component state races:** Retains valid GPU capability snapshots when refresh fails, excludes unsupported leftover components from the Environment overview, prevents stale responses from overwriting install or MOSS acceleration toggle results, and clears module import caches after installs or refreshes.
- **Synced local tagger model load state:** Immediately refreshes installed status once a local tagger model finishes loading, and updates only the active model while ignoring stale snapshots when restoring running tasks.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1210.681a6...v26.1213.0bdc0)

## v26.1210.681a6 - 2026-12-10

This release introduces native **AMD ROCm training support** across Linux and Windows (experimental single-GPU), covering automatic environment deployment, live hardware telemetry, training guards, and backend-aware UI adaptation. It also adds **live file-size and parameter estimation for LyCORIS** and resolves **history detail loading stalls**.

### Native AMD ROCm Support

| Platform & GPU | Auto-Deployed Runtime | Requirements & Scope |
| --- | --- | --- |
| **Linux · AMD ROCm** | PyTorch 2.12.1 + ROCm 7.2 | Recommended for RDNA3 (RX 7000) / RDNA4 (RX 9000) / CDNA |
| **Windows · AMD ROCm** | ROCm 7.2.1 SDK + PyTorch 2.9.1 | Experimental single-GPU; Windows 11 + Adrenalin 26.2.2+ (RDNA3 / RDNA4 / Strix Halo) |
| **Windows / Linux · NVIDIA** | PyTorch 2.12.1 + CUDA 13.0 | R580+ driver (RTX 30 / 40 / 50 series) |

- **Automatic detection and deployment:** Prioritizes discrete GPUs over integrated graphics, displays detected hardware, target backend, and full package manifest before creating `venv` (overridable via `--backend`), detects cross-vendor `venv` mismatches to prevent mixed environments, and adds integrity verification and resumable caching for large ROCm wheels.
- **Backend-aware defaults and config compatibility:** Applies safe per-backend defaults (SDPA / AOTriton on ROCm, TF32 and cuDNN benchmark disabled, AdamW when 8-bit optimizers are unavailable, `eager` compile backend without Triton) without overriding presets or manual edits. Unsupported options are disabled in place, and importing configs or reusing history runs automatically adapts incompatible fields with clear notices.
- **Training guards and tool integration:** Isolates discrete GPUs, enables HIP runtimes, forces LyCORIS onto the PyTorch backend, and blocks unsupported configurations (such as Windows multi-GPU) during preflight. Taggers auto-select ONNX execution providers (CUDA / DirectML / MIGraphX / CPU), while Regularization and LoRA Resize label `GPU (ROCm)` and `GPU (CUDA)` distinctly.
- **Live AMD GPU telemetry:** Monitors AMD utilization, VRAM, temperature, and power on both Linux and Windows. Unavailable sensor slots hide automatically in the top bar, and the Environment page hides inapplicable accelerator packages and refreshes capabilities after changes.

### LyCORIS Configuration & Network Estimates

- **Compact nested entry:** Relocated the LyCORIS configuration trigger to a standard nested row under `network_module` with a modified indicator and one-click reset.
- **Direct-navigation summary:** Displays only active core and non-default options for the selected algorithm; selecting any item jumps directly to its control inside the modal.
- **Live size and parameter estimation:** Displays **estimated file size**, **total trainable parameters**, and **covered layers** beside the shape preview and in the LyCORIS modal footer, updating immediately as rank or target modules change.

### Reliability & Documentation

- **Resolved history detail loading stalls:** Added request cancellation and timeout handling for run details and output listings (aborting stale requests on switch or navigation with retry on timeout); split the TensorBoard event cache lock, prioritized valid history caches, and optimized large log pagination indexing to keep history and outputs responsive during active training.
- **Updated trilingual README and guides:** Reorganized the Chinese, English, and Japanese READMEs to present core UI screenshots and Quick Start upfront; documented AMD ROCm driver requirements, SDPA acceleration, `--backend` launch flags, and cross-machine `venv` rebuilds, and updated the memory optimization and optimizer guides.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1209.502aa...v26.1210.681a6)

## v26.1209.502aa - 2026-12-09

This release adds the **Train MLP Layers (`train_mlp`)** toggle, redesigns the **Training Step Calculation** panel, restores **Training page scroll position on refresh**, and improves **disk-cache conflict and regularization preflight checks**, **per-dataset timestep offset isolation**, and UI stability.

### Features & Training Scope

- **Added Train MLP Layers (`train_mlp`):** Enabled by default for Anima native networks, Anima LyCORIS built-in presets, and MOSS-Image native networks. Disabling it excludes only backbone block MLP/FFN layers (preserving AdaLN, LLM Adapter, and text encoders) to cut file size and reduce style overfitting—suited for composition, concept, or style-agnostic character runs—with live updates to structure preview, estimated size, and TOML output.
- **Remember Training page scroll position:** Saves scroll offset and visible section anchor per route and training type in browser `sessionStorage` (no local files written) and restores position automatically once the form finishes rendering after refresh.

### UI & Workflow

- **Redesigned Training Step Calculation panel:** Summarizes total steps, steps per epoch, epochs, and total batch size in the header, followed by an always-expanded aligned formula table (noting per-bucket ceiling division and concise single-subset wording) and neutral styling when no dataset is selected.
- **Stabilized output directory space hint:** Queries free disk space only when `output_dir` changes (not on `output_name` or `resume` edits), keeping a fixed placeholder updated in place to avoid layout shifts.

### Preflight & Fixes

- **Cache conflict and regularization preflight:** Detects per-subset disk-cache filename collisions (e.g., same stem with different extensions) before training when latent or text-encoder disk caching is enabled and reports both paths; validates regularization datasets against registered images (catching empty subfolders or duplicate dataset paths) and ignores stale paths when disabled; scans subset folders in a single pass.
- **Isolated subset timestep offsets per dataset:** Scopes and restores offsets and input drafts per dataset across dataset switches, config imports, training-type changes, and folder undo so stale async scans cannot overwrite the active dataset.
- **Tagging, CLI, and docs fixes:** Skips writing captions when the local tagger returns zero tags to preserve existing captions and raw scores; preserves the last folder when canceling file/directory dialogs; fixed manifest unpacking in `tools/download_anima_model.py`; and updated the trilingual READMEs with the LoRA Resize workspace, current optimizers, and launcher flags.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1204.79549...v26.1209.502aa)

## v26.1204.79549 - 2026-12-04

This release introduces the **LoRA Resize workspace** with interactive SVD analysis and target-size solving, upgrades the **Dataset Repeats and Subset Timestep Offset panels** with one-click sample balancing and unapplied-change prompts, and polishes **sidebar transitions, navigation marquee scrolling**, and task reliability.

### LoRA Resize Workspace

Added a dedicated workspace for resizing, converting precision, and inspecting LoRA weights (`.safetensors`, `.pt`, `.pth`, `.ckpt`):

- **Flexible strategies and presets:** Supports **Fixed Rank** (down-ranking or zero-padded up-ranking) alongside dynamic rank allocation via **Frobenius norm retention** (with Mild / Balanced / Compact presets), **Cumulative Singular Values**, and **Singular Value Ratio**, with independent `Conv2d` rank and export precision options (Keep / FP16 / BF16 / FP32).
- **Interactive analysis and target-size solving:** Computes and caches layer-wise SVD spectra on GPU or CPU for real-time tuning without re-running decomposition:
  - Enter a **target file size** to solve for the matching threshold automatically, with a breakdown of savings from precision conversion vs. rank reduction.
  - Explore the **Threshold vs. File Size Tradeoff Curve**, **Per-Layer Rank / Fro Distribution**, **Module Breakdown**, and **Single-Layer Spectrum**—clicking chart bars previews or applies cutoffs directly.
- **Safety and concurrency guards:** Blocks overwriting source files, adds one-click path copy, reveal-in-folder, and download actions, and prompts to switch to CPU when a training or GPU task is active.

### Dataset Repeats & Subset Timestep Offset

- **Smarter repeats management:**
  - Added **Balance Samples** to calculate draft repeats from the largest subset, `Shift + Click` adjustments in steps of `5`, and `Enter` / `Esc` shortcuts to apply or discard changes.
  - Shows per-subset image counts, sample counts, and estimated **step deltas** (including regularization repeat groups).
  - Isolates drafts per dataset directory and warns before starting training if edited repeats have not been applied to folder names yet, offering **Apply & Start** or **Start Without Applying**.
- **Consistent timestep offset controls:** Unified layout and keyboard interactions across both offset panels, added **Reset All** and `Shift + Click` (`0.1` step), and clarified direction hints and `±0.5` skew warnings.

### UI Polish & Reliability

- **Sidebar transitions and navigation scrolling:** Refined sidebar idle/hover/active contrast, seamless tab transitions, and sliding active-pill motion; added hover and keyboard-focus bounce-marquee scrolling for overflowing labels in the sidebar and training section navigation.
- **Multilingual layout and styling fixes:** Fixed action button wrapping and disabled hover highlights on monitor history cards across locales (such as English), and unified form menu buttons and workspace notice styling.
- **Consistent task and file handling:** Unified mutual exclusion and cancellation across training, tagging, environment installs, and LoRA resize tasks; cleared stale download progress when switching files; added output directory browsing to the file picker and fallback clipboard copy over non-HTTPS connections.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1202.53c98...v26.1204.79549)

## v26.1202.53c98 - 2026-12-02

This release syncs the bundled `sd-scripts` training core and adds the **VRAM limit** option, enhances the **built-in TensorBoard with theme sync and state persistence**, and refines **sidebar motion, page transitions**, and several UI and preview details.

### Training Core & VRAM Control

- **Added VRAM limit (`vram_limit_fraction`):** Synced bundled `sd-scripts` to upstream `dev` (`6e896669`) and added a process VRAM cap option under **Performance & Caching** (supports SDXL, Anima, MOSS-Image, and Replica multi-GPU training; leave empty for unlimited, with a `0.9` quick-set shortcut), along with trilingual hints and memory optimization documentation.
  - **Prevents shared-VRAM slowdowns:** During multi-resolution bucketing with gradient checkpointing disabled or high `gradient_checkpointing_skip_blocks`, PyTorch allocates new blocks for larger inputs while holding smaller cached blocks; on Windows, spilling into shared GPU memory slows training without throwing an error. Setting a limit (e.g., `0.95` or `0.9`) prompts PyTorch to release idle cache before hitting the cap, also making it easier to raise skip blocks or disable checkpointing for higher speed.
  - **Reserves VRAM for other apps:** When the GPU drives a display or shares memory with local LLMs, taggers, or other workloads, set `0.7`–`0.9` to reserve headroom on Windows or Linux.

### Built-in TensorBoard

- **Automatic theme sync:** Embedded TensorBoard automatically follows the trainer's light/dark mode and header colors, while standalone tabs keep independent theme controls.
- **Persistent settings and run selection:** Global preferences, pinned cards, and run checkbox states (including none selected) are saved to the UI settings file and restored across page refreshes, reverse-proxy subpaths, and Colab URL changes; new runs are auto-selected and deleted runs are pruned.

### UI Polish & Fixes

- **Sidebar motion and page transitions:** Refined sidebar active/hover transitions, eliminated collapse jitter and scrollbar clipping, and smoothed initial load and tab transitions to reduce flicker.
- **Simplified output quick-naming:** Changed quick-naming to **Clear & Quick Name**, regenerating the full output name directly from the current dataset folder and parameters while keeping one-step undo.
- **Unified controls and notifications:** Streamlined toast notifications with direct text selection, standardized disabled controls, spinners, and modal close buttons, and refined diagnostics card and tagger workspace layouts.
- **Fixed inverse-sqrt LR preview fallback:** When `inverse_sqrt` has no warmup and `lr_scheduler_timescale` is left blank, the LR preview now falls back to the trainer default of `10000`.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1201.3d594...v26.1202.53c98)

## v26.1201.3d594 - 2026-12-01

This release focuses on optimizing **optimizers and default training parameters for short-run LoRA training** (addressing upstream defaults tuned for 10k+ step pretraining that caused sluggish adaptation, overridden learning rates, or excess VRAM usage), adds an **in-app changelog and animated wordmark on the Home page**, and improves **running task cards**, **TensorBoard default sorting**, **parameter undo and crop preview latency**, as well as **output quick-naming and live file scanning**.

### Optimizers & Default Parameters

- **Refined optimizer lineup:** Added **`ADOPT`** (normalizes current gradients using the previous step's second moment with step-wise clipping to suppress gradient spikes in small batches and noisy timesteps), **`MARS`** (variance reduction from consecutive gradient differences, with `optimize_1d=True` by default so 1D parameters follow the group learning rate), and **`RAdamScheduleFree`** (variance-rectified, warmup-free, and schedule-free); removed **`AdEMAMix` / `AdEMAMix8bit`**, whose complex scheduling offered limited benefit in short LoRA runs.
- **Shortened smoothing and decay timescales for LoRA:** Upstream 10k-step defaults slowed early adaptation and barely decayed learning rates within ~1,000 steps. Updated default `beta2` from `0.999` / `0.9999` to **`0.99`** for `Automagic3 / 4`, `ADOPT`, `Prodigy`, `AdamWScheduleFree`, `RAdamScheduleFree`, and `LoRA-RITE` (still user-overridable for longer runs), and shortened the default no-warmup `lr_scheduler_timescale` for `inverse_sqrt` from `10000` to **`100`**.
- **Fixed default control modes, VRAM limits, and warmup safeguards:** Switched `AdaFactor` to **manual learning-rate mode** by default (`relative_step=False`, `scale_parameter=False`, `warmup_init=False`) so configured learning rates, schedulers, and LoRA+ take effect directly instead of being ignored (native config import preserves legacy behavior); lowered `SOAP`'s default `max_precondition_dim` from `10000` to **`256`** to reduce VRAM and eigendecomposition overhead; set `AdamWScheduleFree` default internal warmup from `0` to **`50`** steps to stabilize early steps; and automatically enabled `safeguard_warmup=True` when `Prodigy` uses non-zero external warmup.
- **Aligned weight decay and initial learning rates:** Explicitly standardized project weight decay (`0` for PyTorch `Muon` replacing `0.1`, and `0` for `StableAdamW` and `SOAP` replacing `0.01`; `0.01` for `Adan`) to avoid over-regularization and inconsistent cross-optimizer comparisons; raised `Automagic3 / 4` default start/max LR from `2e-5 / 2e-4` to **`1e-4 / 1e-3`**; and adjusted starting LRs for `Krea 2` (`Lion` `2e-5`, `CAME` `1e-4`, `ScheduleFree` `3e-4`, `Adan` `5e-5`) and `Anima` (`LoRA-Muon` `0.02`) to prevent early overshoot. Updated trilingual UI hints and the Optimizer / LoRA+ parameter guides accordingly.

### Training Monitor & Diagnostics

- **Redesigned running task cards:** Placed active runs in a dedicated section above the history search bar with a layered layout for identity, configuration summary, and progress bar (supporting narrow desktop windows and paused state styling), added **View Config** and **Clone as New Run** actions, and updated progress, elapsed time, and ETA in place.
- **Newest-first TensorBoard run order:** Built-in TensorBoard now sorts runs by training start time descending by default, with column-header click toggling; pinned TensorBoard to `2.21.0`.
- **Dataset Diagnostics refresh countdown:** Added a countdown indicator for the next refresh along with updating status synced to scatter transitions and pulse animations.

### UI & Performance Improvements

- **Home changelog and wordmark motion:** Displays release notes directly on the Home page with pagination, back-to-top navigation, and image lightbox previews, plus an on-demand interactive canvas wordmark adapted to themes and reduced-motion preferences.
- **Output quick-naming and live file browser:** Expanded `output_name` to full width and moved the quick-name button beside the heading, skipping generic folder names (`train`, `dataset`, `img`, etc.) while preserving custom user prefixes; removed the 60-second directory cache in the built-in file picker and added a manual refresh button for live model and dataset scanning.
- **Parameter undo, crop preview, and draft restore fixes:** Unified parameter and subset offset undo logic and synced open LR preview curves on undo; crop previews now read image dimensions first to display buckets immediately before async pixel validation, reducing initial wait time on large images; batched dictionary sync during bulk caption draft restoration to avoid redundant scans on large datasets.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1129.13b58...v26.1201.3d594)

## v26.1129.13b58 - 2026-11-29

- Fixed a mismatch between the training log and the monitor’s speed readout and trend chart. The monitor now shows the speed and unit logged for each step. Removed the compute percentage and ratio bar from the speed card.
- Fixed control polling overwriting elapsed time and estimated time remaining from the training log.

## v26.1129.0fbe4 - 2026-11-29

This release fixes several training monitor and console display issues from the previous version.

### Bug Fixes

- Fixed training monitor speed, ETA, and data wait ratio stalling or rendering sawtooth bars in certain runs, aligning speed and time metrics with the training log.
- Fixed overly long floating-point loss values crowding out the task name in the console progress bar.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1129.0bdbc...v26.1129.0fbe4)

## v26.1129.0bdbc - 2026-11-29

This update focuses on **cloud and remote deployment support**, **backend UI state persistence**, and **responsiveness over large datasets and slow connections**, while adding **`MOSS-Image-heal` model downloads**, **batch output deletion**, and **synchronized zoom and pan in sample comparison**.

### Cloud and Remote Deployment

- **External storage and network-mount tuning:** Supports mounting models, datasets, outputs, and config directories externally via `--data-dir` and related options while keeping caches local and reducing network-mount I/O and scanning overhead; displays container memory usage against cgroup limits and prevents hostname changes from invalidating acceleration environments.
- **Reverse-proxy subpaths and access security:** Works behind reverse-proxy path prefixes across the web UI, image previews, real-time updates, and the built-in TensorBoard; adds credential-file authentication and switches WebSocket connections to short-lived tokens with heartbeat keepalive and wake reconnects.
- **Startup and console logging:** The Linux launcher supports selecting a virtual environment or reusing system Python, and non-interactive terminal logs output throttled single-line training and download progress.

### Persistence and File Management

- **Backend UI state persistence:** Themes, layout widths, and training form drafts automatically sync to a backend config file (excluding sensitive keys) so settings survive host or URL changes.
- **Disk space and artifact management:** Shows free space per mount point next to environment and output paths with low-space warnings; streams dataset and output archives as ZIP downloads and adds batch deletion for historical artifacts with protection for active runs.
- **Enhanced built-in file browser:** Supports browsing additional directories, resume states, and text files, as well as creating folders inside writable roots.

### Models and Interaction Polish

- **`MOSS-Image-heal` base models:** Added both BF16 and ConvRot INT8 variants to the model downloader.
- **Sample comparison and form safeguards:** Synchronizes zoom and pan in sample comparison views with a `1` shortcut for 1:1 pixel inspection; adds a browser notification toggle on training completion, confirmation before resetting all training parameters, illegal-character validation for output names, and tag dictionary initialization for empty datasets.

### Performance Improvements

- **Faster Dataset Diagnostics and previews:** Trims diagnostic overview payloads, pauses polling when the page is in the background, and keeps trajectories stable on slow connections; decodes crop previews concurrently with adjacent preloading, skips preview rendering when clients disconnect, and cleans preview caches asynchronously.
- **Broad backend and frontend speedups:** Improves chunked log reading, concurrent monitor snapshots, local tagger preprocessing, tag editor filtering, and frontend dictionary lookup and rendering performance.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1128.7f68c...v26.1129.0bdbc)

## v26.1128.7f68c - 2026-11-28

This update refines **Dataset Diagnostics** status colors, classification wording, and trilingual guides, extends **bounce-marquee scrolling** for long filenames and paths across the interface, and polishes **crop preview bucket ratios, dialog motion performance, and UI details**.

### Dataset Diagnostics Copy, Colors, and Documentation

- **More neutral labels and early-run wording:** Renamed **High (review)** / **Below mean** to **High (not dropping)** / **Low residual** across Chinese, English, and Japanese; before 3 comparable epochs, labels dynamically display **High residual** with early-stage summary guidance and update in place once 3 epochs are reached. Also fixed terminology and literal translations across all three locales.
- **Consistent status colors and visual hierarchy:** Standardized **Low residual** to green across table pills, grid cards, detail modals, scatter tooltips, and timestep charts; consolidated **High (not dropping)** dots, status bars, scatter alert zones, and threshold lines to warning amber so they stay distinct from red `NaN / Inf` errors; added muted dashed styling for pending items to separate them visually from near-mean items.
- **Rewritten trilingual Dataset Diagnostics guide:** Restructured the built-in Chinese, English, and Japanese guides into clear tables, adding a 40-image relative residual example, high/low residual interpretation guidance, and practical tips aligned with current UI behavior.

### UI Polish and Motion Performance

- **Bounce-marquee scrolling for long filenames and paths:** Updated bounce-marquee with symmetric outer fade gutters and unified overflow detection to remove extra trailing whitespace and phantom gaps, and introduced on-demand delegated listeners to eliminate idle observer overhead on large lists. Added marquee support across Dataset Diagnostics (status cards, folder headers, modal group pills, and caption filenames), monitor outputs and history, file picker, tag editor, dataset subsets, and image tools.
- **Smoother dialog and image preview transitions:** Switched the crop preview focus modal to GPU-composited `transform / opacity` shared-element flyout, staged chrome reveal, and a softer secondary backdrop to avoid per-frame relayout; improved button-to-dialog container morphing, `prefers-reduced-motion` handling, and interruption cleanup while reducing unnecessary layout reads on non-morph dialogs.
- **Crop preview, shape preview, and form details:** Added simplified integer aspect ratios (such as `4:3` and `16:9`) to the top-right corner of crop preview bucket cards; streamlined the matrix shape preview header by removing redundant help and refresh buttons (reopening after an error still retries automatically); restored compact font sizes for form field descriptions and hints.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1127.0ef9e...v26.1128.7f68c)

## v26.1127.0ef9e - 2026-11-27

This update adds optional **password protection for the training UI**, fixes **sample ordering when resuming mid-epoch** and edge cases in **offline / automatic mirror pip installs**, and refines chart rendering and hover interactions in the training monitor and dataset diagnostics.

### New Features and Core Fixes

- **Optional training UI authentication (`--auth`):** Pass `--auth "username:password"` at startup to protect the web UI, API, WebSocket, and built-in TensorBoard proxy with HTTP Basic authentication across all listen addresses. `--listen` remains passwordless by default and prints an access notice when binding externally; updated Chinese, English, and Japanese startup docs.
- **Fixed mid-epoch resume sample order:** Unifies and persists the default sampling seed at startup, restores it before dataset construction on resume, and reconstructs per-epoch sampling and bucket order across persistent DataLoader workers and gradient-accumulation tail batches while preserving explicit validation split seeds.
- **Improved offline pip detection and auto-mirror fallback:** Follows `pip install` configuration precedence to detect offline mode (`no-index`) and index aliases (`pypi-url`), skipping mirror speed probes when offline or unreadable. Launchers and environment installs now track auto-selected mirrors and fall back to pip's configured or default index on the first retry after failure.

### Training Monitor and Dataset Diagnostics Chart Polish

- **Overview Loss and learning-rate sparklines:** Keeps early-step spacing consistent in the diagnostic window and Loss sparkline while keeping the full-run view toggle accessible for short runs; refines learning-rate sparkline step ranges and dense-point hover targets, and aligns the left fade mask on the learning-rate card with the current Loss card.
- **Dataset diagnostics charts and interactions:** Unified dataset filter entry points, fixed overlapping scatter-plot labels during zoom and hover feedback on empty timestep bins; standardized timestep chart markers to solid borderless dots, kept the overall curve and P25–P75 band stable while scaling with Y-axis changes during comparison overlays, removed inter-curve fill masks, and prevented excluded timestep bins from rendering baseline or comparison points.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1127.00938...v26.1127.0ef9e)

## v26.1127.00938 - 2026-11-27

This update focuses on **more reliable dependency, model, and acceleration downloads**: models, tag dictionaries, pip dependencies, and FlashAttention / MOSS acceleration packages now automatically select fast endpoints and fall back when connections stall. It also reorganizes the Chinese, English, and Japanese guides and fixes several issues in dataset diagnostics, tag draft recovery, and the environment workspace.

### Automatic Mirror Selection and Download Reliability

- **Automatic Hugging Face endpoint selection for models and dictionaries:** Probes and caches reachable endpoints while respecting an explicit `HF_ENDPOINT`. Falls back to an alternate mirror on connection failure or sustained low transfer speeds, resumes valid downloaded chunks, and verifies file size and integrity.
- **Automatic pip index fallback:** Windows and Linux launchers as well as environment install tasks preserve any active pip configuration, temporarily selecting a faster mirror only when no custom index is configured and the official PyPI index is slow or unreachable.
- **Streamlined acceleration wheel installs:** FlashAttention and MOSS text acceleration wheels download anonymously from hosted mirrors with automatic upstream fallback and unified file-size and SHA-256 verification, removing manual source selection.
- **Localized error reporting:** Environment installation, model download, and MOSS acceleration toggle failures now return structured error codes rendered in the active UI language.

### Reorganized Trilingual Docs and Parameter Guide Fixes

- **Updated trilingual README and eight parameter guides:** Refreshed VRAM and block-swap guidance across supported models and unified section anchors between GitHub and the built-in documentation viewer.
- **Fixed built-in parameter guide navigation:** Field help now resolves by model type, timestep strategy, and optimizer (preserving Krea 2 notes); fixed section jumps after retrying failed loads and table-of-contents scrolling in narrow windows.

### UI and Interaction Fixes

- **Dataset diagnostics layout and scatter plot fixes:** Switches between single- and two-column layouts based on container width to remove large gaps; preserves aspect-ratio scaling, visible-range ticks, and SVG hover hit-testing when resizing or zooming, and sizes timestep and detail charts to their containers.
- **Preserve unsaved tag editor drafts on dialog close:** Separates **Restore**, **Discard**, and **Cancel** in the draft recovery dialog so closing the dialog preserves unsaved changes unless explicitly discarded.
- **Environment page layout and localization polish:** Aligned the environment workspace to the shared left baseline, refined table column widths, consolidated xformers and Triton reinstall actions inside expanded details, cleaned up MOSS target version display, and unified trilingual UI copy, read-only learning-rate hints, and crop preview image/sample counts.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1126.0c2ab...v26.1127.00938)

## v26.1126.0c2ab - 2026-11-26

Fixed Loss updates and diagnostic window counts when training reports multiple readings for the same step.

## v26.1126.0bdc5 - 2026-11-26

Fixed interface issues in the training monitor and dataset diagnostics from the previous major release.

## v26.1126.0931d - 2026-11-26

This update brings **Dataset Diagnostics** from `sd-scripts` to the training monitor, adds **live pause, on-demand save, manual preview sampling, and checkpoint resuming**, and refreshes the monitor dashboard sparklines, Loss trend chart, and overall interface performance.

### Dataset Diagnostics: Spot Hard-to-Learn, Mislabeled, or Badly Cropped Images

For Anima, SDXL, and MOSS-Image training, the live monitor and training history now include a **Dataset Diagnostics** tab. Built on per-sample loss logging from `sd-scripts`, it compares each image against others at similar noise levels and highlights images whose **Loss stays persistently high (`High (review)`)** versus those that are **complex but actively converging (`High (dropping)`)**, helping you track down missing or wrong tags, watermarks, corrupted files, or awkward bucket crops.

- **Locate issues in Overview:** Click the shaded zone in the upper-right of the scatter plot to filter images that need attention. On the right, compare average difficulty across subsets, folders, or bucket sizes, and inspect Loss across timestep bands.
- **Inspect single images and edit tags:** Open any image to check its `Source → Bucket` dimensions and crop percentage, review its epoch-by-epoch residual trend and caption, or click **Open in Tag Editor** to fix its tags directly.

![Dataset diagnostics overview](docs/images/dataset-diagnostics.en-US.jpg)

![Dataset diagnostics single-image inspection](docs/images/dataset-diagnostics-detail.en-US.jpg)

The screenshots use simulated data.

### Live Run Controls, On-Demand Previews, and Resuming Training

Control active runs and manage resume states directly from the monitor **Overview** and **Outputs** tabs:

- **Pause, save, and stop:** **Pause / Resume** training at any time, **Save now** (weights or training state), or choose whether to save weights or state before stopping when clicking **Stop**.
- **Manual preview sampling:** Generate preview images on demand during training without waiting for the next scheduled epoch or step—pick or edit a prompt, adjust dimensions or seed, and sample immediately.
- **Grouped outputs and one-click resume:** **Outputs** groups model weights, resume-state archives, and configuration files. Click **Resume from here** in training history or outputs to continue from a saved state in a new output directory without overwriting previous results.

### Clearer Monitor Dashboard and Sample Sorting

- **Run summary and Loss trend:** The overview cards show the latest Loss change, projected learning-rate decay, speed cadence bars with compute vs. data-wait ratios, and per-epoch progress blocks. On the right, the Loss trend chart switches between diagnostic window, full run, and per-epoch views, summarizes recent Loss movement, and can overlay the learning-rate curve.
- **Sample sorting:** Sort samples ascending or descending by training progress or Loss in both the sample browser and image viewer while keeping the selected image in place.

![Training monitor overview and run controls](docs/images/monitor-overview.en-US.jpg)

### Other Improvements

- **Training core sync and dynamic Anima block-count inspection:** Synced the training core to `sd-scripts` v0.13.1 (including Anima AdaLN mixed-precision fixes). Anima automatically reads the DiT block count from the selected checkpoint (including 40-block variants) for block-swap validation, regularization planning, and matrix structure / file-size estimation, with in-modal refresh support when replacing a checkpoint at the same path.
- **Dataset scope, run segments, and adaptive slope thresholds:** When regularization images exist, diagnostics defaults to **Training only** (switchable to **Regularization only** or **All datasets** so regularization images do not skew the training baseline); supports viewing the **Latest** segment or **All runs combined** across resumed runs; automatically scales the drop slope threshold by each image's comparable epoch span so steady long-run learners are not flagged as stalled.
- **Timestep deweighting and same-epoch peer fitting:** On Anima and MOSS-Image with `sigma_sqrt` or `cosmap` weighting, diagnostics removes the timestep weight before computing residuals, and fits slopes against same-epoch, same-bin peers to isolate per-image trends from global loss decay. Added built-in Chinese, English, and Japanese *Dataset Diagnostics* guides.
- **Per-image list and scatter plot responsiveness:** The per-image view supports grid and table modes, collapsible folder grouping, scroll position restoration, and in-place polling updates; the scatter plot supports wheel zoom, drag pan, and multi-epoch trajectories.
- **Accurate mid-epoch checkpoint resuming:** Resuming from a mid-epoch state restores completed optimizer steps, skips already-trained batches in the current epoch according to gradient accumulation, and finishes at the original total step target.
- **On-demand prompt encoding and negative seeds for manual previews:** Runs with cached text-encoder outputs automatically encode custom prompts when manual previews are triggered; manual sampling accepts decimal negative seeds and preserves large integer seed precision.
- **Sample provenance tracking and prompt schedule retention:** Newly generated preview samples record their sampling source (manual vs. scheduled), prompt, full seed, and training step, while backfilling legacy sample metadata and associated Loss. Importing native configs restores `prompt_file` / `sample_prompts` paths and scheduled preview settings (supporting TXT, JSON, and TOML prompt files).
- **Full-run Loss history retention and non-finite value filtering:** Builds full-run curves from complete step-level TensorBoard history, preserves early peaks and out-of-window historical minimum Loss values during live updates, and filters non-finite (`NaN / Inf`) points so runs with abnormal Loss values still open in history details.
- **Unified image tool workspaces:** Standardized dashboard-style tabs, two-column layouts, and single/batch category threshold controls across the Tagger, AI Captioning, and Regularization Image workspaces, while fixing long filenames stretching regularization result cards.
- **Unified page headers, theme contrast, and keyboard accessibility:** Aligned page titles and spacing across all views with automatic wrapping for the resource monitor bar in narrow windows; standardized 2px field status lines; improved button and secondary text contrast across Light, Dark, and ComfyUI themes; improved keyboard navigation across dropdowns, splitters, and the tag editor; error notifications now auto-dismiss after 8 seconds (pausing on hover or focus).
- **Multilingual messages and parameter guides:** Added memory guidance for Anima and MOSS-Image data-loader worker counts; unified localized error messages and verified Chinese, English, and Japanese UI strings, chart labels, and parameter documentation.
- **Thumbnail memory and form interaction fixes:** Reduced peak memory and concurrency during cold thumbnail decoding; fixed draft overwriting before the training form mounts, duplicate stop requests, re-importing deleted external-drive runs, and manual block-swap limits in regularization generation.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1118.00423...v26.1126.0931d)

## v26.1118.00423 - 2026-11-18

This update improves Loss display and multi-image comparisons for training samples, making it easier to view, sort, and compare samples from different stages of training.

### View Loss in Sample Previews

In **Preview Samples**, select **Show loss** to see the overall Loss for the corresponding epoch on sampling batches, in the sidebar, and in the image viewer. When noise-range records are available, you can also view high-, mid-, and low-noise Loss.

A single-image preview shows the change from the previous epoch. In a multi-image comparison, values are compared with the baseline image. Sampling batches can also be sorted from low to high by overall Loss or by noise range.

High-, mid-, and low-noise Loss require the corresponding records. To collect them, enable **Log loss by noise range loss/timestep** in the training configuration. Step-sampled images and sampling points without a matching epoch record display `—`.

### More Flexible Image Comparisons

In the image viewer, drag images to change their order, or use the right-click menu to move an image to the leftmost or top position and set it as the comparison baseline. The horizontal layout can show four images at once; scroll to see additional images.

### Other Improvements

- The tag editor remembers whether its left sidebar is expanded or collapsed and retains that preference when the window is resized.
- When runs share an output directory, task information and historical logs are used where possible to match each sample with the Loss from its own training run. Fixed missing Step information for some historical samples.
- Improved thumbnail loading and interface refreshes for large sample collections, and fixed scrollbar and information overlay jumps during multi-image comparisons.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1116.08cc0...v26.1118.00423)

## v26.1116.08cc0 - 2026-11-16

This update focuses on training previews: build preview prompts from dataset tags, then browse and compare samples from different stages of training by sampling batch.

### Build Preview Prompts from Dataset Tags

In the training configuration, click **Choose dataset tags** beside the positive preview prompts. Browse tags and their frequencies across the whole dataset or a subset, search for tags, and click to add them to a prompt. The workspace lets you edit and organize tags, reorder prompts, right-click to designate trigger words, and hide unwanted candidates with an exclusion list.

![Editing preview prompts from dataset tags](docs/images/preview-prompts.en-US.jpg)

- Prepare multiple prompts, with one preview image generated for each. MOSS-Image uses a single prompt and preserves line breaks and JSON structure.
- The optional **quality prompt** is prepended to every positive prompt when enabled. It is off by default.
- When previews are enabled, a confirmation before training shows the dataset path, model save name, and final positive prompts. You can return to edit them. This confirmation is on by default and can be turned off in UI Settings.

### Browse and Compare Training Samples

Samples are grouped by sampling batch; expand and sort them, then preview, navigate, and zoom in the sidebar. In the image viewer, switch sampling points for a prompt, pin multiple reference images, compare them horizontally or vertically, and zoom and pan in sync.

New Anima, MOSS-Image, and Krea 2 samples record generation details such as prompts and seeds. When those details are complete, comparisons match samples with the same prompt, seed, and generation settings. For SDXL and historical samples, available details are recovered from filenames and logs where possible.

![Comparing samples from different training stages](docs/images/sample-comparison.en-US.jpg)

The screenshot uses simulated samples.

### Other Improvements

- Click a training record to view its configuration snapshot, copy the original, or apply it to the training form. The monitor organizes configuration more clearly and explains the formulas and criteria for Loss trends.
- The default maximum learning rate for Automagic3 and Automagic4 has changed from `1e-4` to `2e-4`. Explicitly configured maximums are retained; configurations without a maximum use the new default. Adaptive learning-rate labels and Schedule-Free warmup display have also been corrected.
- Crop preview filters show image counts. Refresh feedback is more stable across training history, logs, samples, and output files.
- Fixed a startup race during cache confirmation and an AI captioning detail dialog remaining open after leaving the page.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1111.14c5e...v26.1116.08cc0)

## v26.1111.14c5e - 2026-11-11

This release adds the **Automagic4 adaptive optimizer**, upgrades Alpine, and improves interface performance. It also refines crop previews and learning-rate monitoring.

### “Auto Magic”: Introducing Automagic4

Added **Automagic4** from AI Toolkit for Anima, SDXL, MOSS-Image, and Krea 2 training. It automatically adjusts the learning rate for each parameter group based on changes in update direction, and reduces updates to elements with high sensitivity.

Automagic4 is experimental. You can start with the default settings, run a short training session, and adjust them after reviewing the TensorBoard learning-rate curves and sample previews.

The default starting learning rate for Automagic3 and Automagic4 is now `2e-5`, and the default maximum is `1e-4`. Explicit learning rates and maximums in older configurations are retained; configurations without a specified maximum use the new default. Check component learning rates and LoRA+ ratios after importing a configuration.

### Alpine Upgrade and Interface Performance

The bundled Alpine version has been upgraded from **3.14.8 to 3.17.5**, alongside performance improvements to the training configuration interface.

In a local desktop Chromium comparison, **synchronous processing time when switching between the four training types fell by approximately 23%–27%**. Menus and other controls are now created when needed, reducing initialization and cleanup work. Parameter changes also trigger fewer unnecessary rule checks and refreshes.

Switching regularization-image samplers now preserves existing controls and focus where possible. Language packs are loaded asynchronously and preloaded to reduce interface blocking during loading.

The performance comparison used Alpine 3.17.5 in both cases and measured frontend changes such as deferred control creation.

### Crop Previews and Training Monitoring

- Expand, collapse, and scroll through bucket statistics more easily. The selected bucket stays visible when collapsing the list or resizing the window. Buckets are sorted by width and height to match the training log.
- Improved learning-rate logging for adaptive optimizers. The live and history dashboards select a backbone parameter-group learning rate and support block and LoRA+ parameter groups.
- Fixed display issues with pagination ellipses in the tag editor, preview dropdowns, and the TOML preview after importing a configuration.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1110.0a4d4...v26.1111.14c5e)

## v26.1110.0a4d4 - 2026-11-10

This release adds training image crop previews and bucket statistics, inline tag renaming and dataset-wide selection, and new animations for preview buttons on the training page.

### Training Configuration

- Click **View Crop Preview** under **Training Resolution** to see the original and training dimensions, crop area, and upscale factor. Open a thumbnail to compare the original image with the training input. With random cropping enabled, you can switch between sample crops.
- Bucket statistics show the number of original images and the number of samples per epoch, including repeats. Filter by bucket or show only cropped, upscaled, or unavailable images. When regularization images are configured, you can include them, exclude them, or view them on their own.
- The default bucket resolution step is now 16 pixels for Anima and MOSS-Image and 32 pixels for SDXL. Saved settings retain their values.
- Generate regularization images from the dedicated page, where you can import training settings.

### Tag Editing

- Rename tags directly in their chips. Renaming from the tag list on the left applies to the entire dataset. Renaming in the editor on the right applies to the current image or the selected images.
- Select all images in the dataset, including those outside the current filter. You can also select all filtered results or just the current page.
- Context menus distinguish between removing a tag from one image, preparing a batch removal, and removing a tag from all images.

### Interface and Animations

- Preview buttons on the training page share a consistent style and use new animations.
- Large image previews for training samples, tag editing, and caption review show a thumbnail first and replace it when the larger preview loads.

### Other Changes

- Crop previews and training step estimates use the same bucketing and regularization image counting rules. Images that cannot be decoded are listed separately and excluded from bucket statistics.
- Batch replacement updates every matching tag and preserves unrelated tags and the original caption formatting. Use commas to separate multiple replacement tags.
- Fixed a focus issue when jumping from a LyCORIS conflict message to the corresponding field in the main form.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1109.0bb27...v26.1110.0a4d4)

## v26.1109.0bb27 - 2026-11-09

This release makes the relationship between preview parameters and graphics clearer, reduces the steps needed to find conflicting settings, failed images, and training samples, and improves cache rebuilding and caption editing.

### Previews and Navigation

- **Connect parameters to their graphics.** Hover over or use the keyboard to focus the timestep main sampling range, learning-rate warmup, matrix Rank, or W1/W2 to show subtly animated straight dashed lines and highlight the corresponding graphics. Rank connects to every relevant dimension; decomposed W1/W2 factors connect to the whole matrix group. Range endpoints sit inside the chart, away from its center. Respects the system's reduced-motion preference.
- **Jump from a parameter conflict to the related setting.** Click a parameter in a conflict message to locate it, expand its section, and focus the field. Focus also transfers correctly between the LyCORIS dialog and the main form.
- **Open failed AI-captioning images from the failure count.** Clicking the count opens the current task's failed-image filter and clears the previous search and page position.
- **Compare training samples for the same prompt.** When samples contain multiple prompts across multiple stages, the preview can show only images for the current prompt. Refreshing preserves the selected image; closing the preview restores the full list.

### Caches and Caption Editing

- **Choose whether to rebuild caches before starting.** Existing image or text-encoder caches trigger a choice, with clearing limited to the relevant training type's caches. Legacy SDXL cache names are supported. Buttons state whether clearing is followed by cache rebuilding or training, and wrap in narrow windows.
- **Automatic incremental refresh in the caption editor.** While the page is visible, external caption changes refresh only affected images and statistics, preserving unsaved content and conflict checks. Restoring a session also synchronizes selected images outside the first page.
- Fixed state synchronization during draft recovery, batch confirmation, selection, restoration, and partial saves. Unreadable caption files are reported with their paths while other images continue to refresh.

### Interaction Fixes

- Fixed state synchronization when restoring environment tasks, stopping regularization-image generation, and switching pages. Existing tagging results are retained if a new task fails to start.
- Aligned file-picker grouping with keyboard navigation and fixed long paths overflowing confirmation dialogs. Related messages include Chinese, English, and Japanese translations.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1107.0d80b...v26.1109.0bb27)

## v26.1107.0d80b - 2026-11-07

Fixed an issue where the Start Generation button for regularization images stayed disabled even when the source images were ready and no caption selection was required.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1107.0a196...v26.1107.0d80b)

## v26.1107.0a196 - 2026-11-07

This release makes the timestep preview easier to read and improves training configuration imports and quick model naming.

- **See the main sampling range on the chart.** Hover over “Main sampling range” or use Tab to focus it. The chart marks the endpoints of the range that contains about 80% of samples. With a fixed timestep, the chart marks that single value. The probability density and resolution-based shift explanations are also shorter.
- **Get a clear error for unsupported values when importing a configuration.** If a dropdown value is unavailable for the target training type, the app names the field and value, cancels the import, and keeps the current form. If unsupported fields can be skipped, the app lists them and explains that a subsequent export will omit them. These messages are available in Chinese, English, and Japanese.
- **Use shorter names for LoRA models.** Quick naming drops `_lora`, so `dataset_adamw8bit_lora_dim16` becomes `dataset_adamw8bit_dim16`. LoHa and LoKr names keep their algorithm labels.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1106.10b6b...v26.1107.0a196)

## v26.1106.10b6b - 2026-11-06

This release adds **quick model naming** and **network dimension shortcuts**, and improves caption saving, task recovery, and training configuration validation.

### Training Configuration

- **Quick model naming:** Generate a save name from the training folder, optimizer, network type, and dimension. Supports LoRA, LoHa, LoKr, LoKr factor, and LyCORIS Full Matrix settings. Generated names can still be edited or undone.
- **Added −8 / +8 buttons for network dimension**, respecting the field's range and step.
- **Changed the default model save interval from every 2 epochs to every epoch**.
- Improved SDXL text encoder cache validation: enabling in-memory or disk text caching requires backbone-only training. Training text encoders prompts you to disable the corresponding caches.

### Caption Editing and Task Recovery

- When multiple images share a caption file, merge identical content and reject conflicting edits.
- Strengthened external-change checks for batch editing and improved rollback when restoring timeline events or legacy backups fails.
- Prevent duplicate failed-captioning retry requests and fix task state synchronization after navigating away, returning to a page, or restarting the backend.

### Configuration Compatibility and Environment Checks

- Preserve unknown YAML parameters when reading configurations again, and report unsupported fields ignored during interface import.
- Shared training dependency checks now read version constraints from the installation requirements file, with clearer messages for missing dependencies and version issues.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1106.0bb16...v26.1106.10b6b)

## v26.1106.0bb16 - 2026-11-06

This release adds **AdamW fused updates** and **plain single-caption export**, and improves Alpha parameter guidance and multilingual messages.

### Optimizers and Training Parameters

- **AdamW fused updates for Anima, MOSS-Image, and SDXL:** Choose automatic, enabled, or disabled; the existing Krea 2 option also has clearer guidance. Fused updates can reduce optimizer call overhead, with speed gains depending on the training configuration.
- Fused updates and foreach tensor updates cannot both be enabled. The interface prevents conflicting choices and reports conflicts in imported configurations or custom arguments.
- Set Alpha to **1** with a quick action. Expanded Chinese, English, and Japanese parameter guides explain scaling, low-precision saving, how to choose Alpha, and its relationship with learning rate.

### AI Captioning

- Added a **plain single-caption** format: choose one candidate and save it as a single line without a heading or separator, suitable for SDXL, Anima, and Krea 2. The generation record is retained.
- **MOSS multi-candidate captions** remain available, with multiple candidates, headings, separators, and paragraphs. New users default to a plain single long description; existing caption settings retain their previous multi-candidate format.
- Fixed an issue where regenerating captions after changing the output extension or separator could fail to preserve the original reference text. Single-image previews and batch captioning retain their own format and candidate selections.

### Interface and Stability

- Improved Chinese, English, and Japanese training and captioning error messages, including the paths and reasons for caption save failures.
- Clarified the scope of text-cache deletion, saving behavior when stopping training, and training-draft restoration.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1103.14934...v26.1106.0bb16)

## v26.1103.14934 - 2026-11-03

This release reduces the VRAM needed for **MOSS-Image text encoding** and gives **Anima and MOSS-Image** a way to use spare VRAM for faster training. It also improves regularization-image caption handling, configuration recovery, and parameter guidance.

### Memory and Training Speed

- **MOSS-Image text encoder layer swapping:** Stream up to 32 layers from CPU to GPU on demand to reduce VRAM usage when caching and encoding text, including during training previews. Supports ConvRot INT8; the text encoder must be frozen, and swapping adds transfer time. In upstream measurements with an approximately 2,000-token prompt, BF16, and 32 swapped layers, PyTorch GPU allocations peaked at about **3.5 GB** during caching.
- **Partial gradient checkpointing for Anima and MOSS-Image:** Skip recomputation for some of the final blocks, using more VRAM to reduce training time. Set 0–28 blocks for Anima or 0–42 for MOSS. In upstream Anima measurements on an RTX 4090, skipping 14 blocks increased training VRAM from **6.7 GB to 13.0 GB** and reduced step time from **0.73 to 0.63 seconds**. The test used approximately 1 MP images, batch 1, LoRA rank 16, BF16, Flash Attention, and cached image and text outputs.
- Both new options are disabled by default. When H2D block swapping is enabled, the interface checks the skipped-block, swapped-block, and buffer counts and prevents unsafe combinations.
- Added Chinese, English, and Japanese memory and speed guides with measurements for skipped checkpoint blocks, MOSS block swapping, and text encoder layer swapping.

### Regularization Images and Stability

- **Regularization images support multiple caption candidates:** When multiple candidates are detected, choose the content to use for generation; images with a missing or empty candidate are skipped. Old records that used a candidate heading as a description prompt you to preview the source again and make a selection.
- Fixed old drafts potentially being overwritten when automatic restoration at startup is disabled. Improved state recovery when reusing historical configurations and undoing the operation.
- Strengthened AI caption output suffix validation to prevent custom suffixes from overwriting images or JSON files. Fixed model download registration and Krea 2 preview state issues, and improved feedback when log downloads fail.

### Interface and Parameter Guidance

- Open parameter documentation in a dialog on the configuration page, with hints and value ranges tailored to the current model.
- Keep edited content and undo history when switching languages, while reducing interface rebuilding.
- Set Alpha to Dim or half of Dim with quick actions; set the compile cache limit to 32 with a quick action.
- Synced the training core to **sd-scripts dev `b8da8698`**.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1101.112af...v26.1103.14934)

## v26.1101.112af - 2026-11-01

This release improves **external adapter training previews for Anima and MOSS-Image**, reducing VRAM usage and improving recovery from errors, and expands the Automagic3 optimizer parameter documentation.

### Training Previews

- **Reduce external adapter VRAM usage:** Load and unload weights according to the preview stage, releasing external LoRA GPU weights before VAE decoding. Reduce persistent VRAM usage and repeated computation for adapters such as LoKr.
- **Improve prompt encoding efficiency:** Encode prompts in stages, promptly release temporary text encoders, and reuse available encoded results. Support multi-GPU sharding and CPU fallback when GPU memory is insufficient.
- **Fix training state recovery:** Improve adapter detection and state recovery when compilation and block swapping are combined. Fix restoration of parameters, buffers, training modes, and random states during previews, reducing the impact of preview errors on subsequent training.

### Automagic3 Parameter Documentation

- Expand the Chinese, English, and Japanese parameter guides with project defaults, history windows, internal clipping order, and conditions for updates during backpropagation.
- Improve parameter names and hints in the interface and add documentation links for dedicated parameters.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1030.1044c...v26.1101.112af)

## v26.1030.1044c - 2026-10-30

This release expands **training previews for Anima and MOSS-Image** with external adapter stacking, selectable samplers and noise schedules, and improvements to configuration imports, dataset operations, and parameter previews.

- **Stack multiple external adapters in training previews:** Use weights for the same architecture, including LoRA, LoHa, LoKr, DoRA, and OFT, applied in list order with an independent multiplier for each entry. External adapters are active only during previews; preview prompts are re-encoded when an adapter includes text encoder weights. Adapter lists are saved and restored with training configurations.
- **Choose preview samplers and noise schedules:** Anima and MOSS-Image offer five samplers—Euler, ER-SDE, Euler ancestral, DPM++ 2M, and Heun—and eight noise schedules: Native, simple, sgm_uniform, beta, beta57, normal, karras, and exponential.
- **Fix configuration imports and dataset state synchronization:** Prevent older configuration reads, parsing results, or training-profile switches from overwriting the current form, and improve consistency between step estimates and actual training. Improve state recovery, actual-path reporting, and estimate refreshes after failed repeat renames. Fix older snapshots overwriting forced sample refresh results.
- **Improve learning-rate, timestep, and matrix previews:** Learning-rate curves show values at the start, midpoint, and end of training, along with zero-warmup settings. Timestep charts integrate noise-range shares and add the 10th and 90th percentiles. Matrix previews have improved grouping, diagram sizing, and narrow desktop layouts.
- **Improve Chinese, English, and Japanese interfaces and documentation:** Complete localization for native file pickers, training monitoring, tagging status, and error messages. Add links between parameter guides, update multilingual descriptions and preview screenshots, and simplify repeated prompts and empty-state text.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1028.1348c...v26.1030.1044c)

## v26.1028.1348c - 2026-10-28

This release improves **Krea 2 quantized models and previews**, adds optimizer **foreach updates and per-optimizer parameter drafts**, upgrades shared training dependencies, and fixes issues with file saving, training configuration, and monitoring.

### Krea 2 Models and Previews

- The model library now offers downloads for the **RAW ConvRot INT8 base model** and **Turbo LoRA preview weights**. Selecting an INT8 base model detects its format, enables ConvRot INT8, and disables the conflicting FP8 setting.
- When training with ConvRot INT8 or block swapping, Turbo LoRA can be used for previews with fewer sampling steps. The interface displays the preview source and checks compatibility between Turbo DiT, Turbo LoRA, quantization, and block swapping.
- Corrected training step estimation requests and results, and clarified fixed-step and bucket estimates. Cache preparation reuses a dataset input snapshot to reduce repeated scans.

**Model selection:** Choose a RAW BF16 or ConvRot INT8 training base model and the Qwen3-VL BF16 text encoder. For Turbo previews with an INT8 base model or block swapping, use Turbo LoRA and leave the full Turbo DiT field empty.

### Optimizers and Training Configuration

- Supported optimizers now offer **foreach tensor updates** with automatic, enabled, and disabled settings. Enabling foreach can reduce GPU call overhead but may increase peak VRAM; try disabling it when memory is tight. AdamW cannot use `foreach=True` and `fused=True` together.
- Switching optimizers retains each optimizer's edited learning rate, dedicated parameters, and custom parameters during the current page session. Resetting all settings or importing a configuration clears the corresponding drafts.
- Fixed history snapshots taken before training-field updates completed, improving undo and redo for training scope, cache exclusions, and component learning rates. Fixed delayed file-picker results being written to an old form after switching forms.

### Stability and Dependencies

- Improved concurrent reads and replacement of files on Windows, including tags, training configurations, and cache manifests. Short-lived file contention is handled during replacement; if saving still fails, the original file is preserved and an error is reported.
- Fixed older sample refreshes or detail requests overwriting newer monitoring results. Corrected checkpoint recognition, parsing of loss values in scientific notation, and display of small learning rates.
- Fixed file-picker results overwriting tagging sources, asynchronously created tagging tasks being assigned to the wrong mode, and frequency counts after editing duplicate tags. Generated files from a failed training launch are cleaned up.
- Upgraded the shared training stack to **Transformers 5.21.0, Diffusers 0.42.1, Hugging Face Hub 2.3.0, Tokenizers 0.23.3**, and **pytorch_optimizer 4.1.0**, and pinned bitsandbytes to **0.50.2**. Backend dependencies, Krea 2 runtime checks, and the MOSS acceleration environment baseline were also updated. The CUDA and PyTorch combination remains unchanged.

### Internal Structure

- Split training form, configuration, dataset, cache, and launch responsibilities into focused modules, and reorganized Krea 2 and sd-scripts launch preparation.
- Split monitoring, tagging, tag editor, and environment management modules; reorganized shared components and frontend assembly, and aligned tests with the new module boundaries while retaining key regression coverage.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1027.13e93...v26.1028.1348c)

## v26.1027.13e93 - 2026-10-27

This update fixes how timestep distribution preview curves are drawn at the chart boundaries.

- Fix the ends of the sampling probability density curves, removing extra horizontal segments at the edges.
- Fix the boundaries of the loss weighting curves so they follow their respective weighting formulas near the chart edges.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1027.0bf78...v26.1027.13e93)

## v26.1027.0bf78 - 2026-10-27

This release upgrades the **sd-scripts training engine**, adds a timestep sampling method for Anima and MOSS-Image, and improves distribution previews and the AI captioning interface.

### Training Engine and Timestep Sampling

- **Upgrade sd-scripts to v0.12.3**, including upstream kernel, compilation, and INT8 performance improvements. Remove the outdated restriction on full-graph compilation with INT8.
- Add **truncated Logit-Normal sampling** for Anima and MOSS-Image, with controls for the cutoff and uniform sampling mixture ratio.
- Use truncated Logit-Normal sampling by default in new MOSS-Image configurations to reproduce the pretraining sampling settings. Existing configurations retain their parameters.
- Improve timestep distribution previews and statistics for discrete sampling and subset offsets. Fix preview boundaries under extreme truncation and include regularization data in the overall training distribution according to sample counts.
- Update timestep sampling descriptions and default-value guidance in Chinese, English, and Japanese.

### Interface Improvements

- Improve field alignment, multiline text boxes, and narrow desktop layouts in the AI captioning page. Fix thumbnail clipping at some window sizes.
- Improve dropdown positioning and scrolling: avoid covering the trigger button, preserve the list's scroll position, and close the menu when the button scrolls out of view.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1027.09879...v26.1027.0bf78)

## v26.1027.09879 - 2026-10-27

This update fixes compatibility with bitsandbytes 8-bit optimizers.

### Compatibility Fixes

- Fix a training startup error with bitsandbytes 0.50.2 caused by the removed `percentile_clipping` argument in `AdamW8bit`. The fix also applies to `PagedAdamW8bit`, `Lion8bit`, and `PagedLion8bit` ([#1](https://github.com/amenorira/lora-scripts-anima/issues/1)).
- Remove the 8-bit percentile clipping option from the training interface. Legacy settings are automatically removed when importing configurations or starting training. If a non-default value such as `99` was previously used, percentile clipping is disabled and a warning is issued. Global gradient clipping via `max_grad_norm` remains available.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1026.136b1...v26.1027.09879)

## v26.1026.136b1 - 2026-10-26

This release expands **Krea 2 optimizers, LoCon support, and training previews**, adds optional **MOSS text acceleration** and a **description text mode** in the caption editor, and fixes cache reuse, draft recovery, and reuse of historical training configurations.

### Krea 2 Training

- **Expand the optimizer selection to 21**, adding Muon, LoRA-Muon, LoRA-RITE, and more, with advanced controls, learning-rate logging, and compatibility checks. Align parameter grouping and ordering with Anima and MOSS.
- **Add LyCORIS LoCon** and complete controls for LoRA+, ConvRot INT8, dropout, timestep ranges, initial weights, checkpoint retention, and configuration import/export.
- **Add learning-rate curves and matrix structure previews** for native LoRA and LyCORIS. Inspect native scheduler curves, LoRA+ up/down matrix learning rates, target-layer shapes, parameter counts, and estimated weight file sizes.
- **Fix cache detection and add per-stage reuse**. Correctly recognize files produced by the training engine and reuse completed, validated stages after image or text caching fails. Add cache device, batch size, worker count, and VAE tiling controls.

**Model selection note**: Krea 2 downloads and default paths now use BF16 weights. Select a RAW BF16 training model and a Qwen3-VL BF16 text encoder. Enable dynamic quantization in the training settings to reduce base-model VRAM usage. Incompatible pre-quantized scaled FP8 files are detected before startup.

### MOSS Text Acceleration

- Add optional **MOSS text acceleration** in Environment Management, using Flash Linear Attention and causal-conv1d to accelerate the Qwen3.5 text encoder, primarily reducing text cache generation time.
- Provide prebuilt packages for Windows and Linux, installed separately and enabled only after GPU kernel verification. Enable/disable settings apply to the next MOSS run. Acceleration is suspended when the environment changes and can be restored by reinstalling and verifying.

### Tag and Description Text Editing

- **Add description text mode** for natural-language captions generated by MOSS and other models. Remember the mode per directory, provide full-text editing and history, and hide tag organization actions.
- Preserve original captions, whitespace, and line endings. Improve Chinese IME input, save shortcuts, and undo/redo. Fix edits or history being lost when typing during a save, recovering drafts across pages, or rebuilding a session.
- Apply search, filters, and pagination to current unsaved text. Improve cross-page selection, full-size image navigation, and keyboard operation in menus and dialogs. Fix stale requests overwriting the current page and batch tag prepending reversing the input order.

### Training History and Other Fixes

- Fix training history status, timestamps, and duplicate entries. Creating a new run from a historical configuration preserves network and optimizer parameters, clears the resume path, and supports undo.
- Improve history details, configuration viewing, search and filtering, and sample comparison. Keep records after partial cleanup failures so cleanup can be retried.
- Fix outdated frontend assets being reused after an upgrade, AI captioning connection tests overwriting changed settings, and SDXL defaulting to an Anima base-model path.
- Refine Chinese, English, and Japanese interface text and parameter guides, correcting defaults, supported features, and parameter limits for each training type.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1022.13b14...v26.1026.136b1)

## v26.1022.13b14 - 2026-10-22

This release reorganizes the **AI captioning workspaces**, adds **LyCORIS LoKr, LoHa, and training target selection for Krea 2**, reduces background overhead in the training interface and live monitoring, and fixes configuration import, tag saving, and task recovery issues.

### AI Captioning and Tag Editing

- Split AI captioning into Batch annotation, Single image, and Annotation overview workspaces. Single-image mode supports uploads, drag and drop, and pasted images. MOSS results are preview-only without writing captions or JSON, and can run alongside training or regularization image generation. Local Tagger batch and single-image entries are also available.
- Add a directory annotation overview with file-status filters, filename search, 60-image thumbnail pages, and read-only details, with links to open specific images in the tag editor.
- Improve existing-caption references and JSON reuse. A blank reference extension defaults to the matching `.txt` file, and the original reference text is preserved in the result JSON. Distinguish regeneration from JSON export and show affected file counts before overwriting.
- Make preflight follow the actual generation, reuse, and skip policy, detecting conflicting output names and damaged JSON before execution. Fix state recovery after retries, workspace switches, page reloads, and task cancellation.
- Reorganize configuration sections, overview cards, and detail layouts for narrow desktop windows and higher zoom levels. Fix controls shifting when status markers appear, and update Chinese, English, and Japanese copy.

### Krea 2 Training

- Add **LyCORIS LoKr and LoHa** with dedicated parameter panels, configuration saving and migration, FlashAttention installation detection, and LyCORIS kernel backend options.
- Native LoRA, LoKr, and LoHa can target all Linear layers, backbone Attention, backbone Attention + MLP, or custom layers selected with regular expressions.
- Improve compatibility checks for FP8, DoRA, bypass mode, and dropout, reporting unsupported combinations before training starts.
- Fix optimizer parameters being lost during import. Strengthen validation of AdaFactor boolean options and warmup combinations so training behavior matches the configuration.

### Performance and Reliability

- Mount training forms on demand and release old bindings when switching models, while retaining each model's independent parameter draft to reduce background reactive work.
- Read training scalars incrementally, share hardware samples, and streamline status polling. Bound historical event storage and reduce repeated scans and browser storage writes.
- Reuse file status in the annotation overview and dataset scans for Krea 2, reducing repeated reads during pagination, automatic refresh, and cache preflight checks.
- Fix concurrent overwrite risks when saving tags. Preserve undo history and recovery drafts if history archiving fails, and report rollback failures explicitly.
- Fix local tagging getting stuck after write failures or stop requests, saving failures with long filenames, incorrect cross-page editing links for images with the same name, and YAML configuration import depending on key order.

**Usage note**: Save or migrate Krea 2 LyCORIS configurations using `training.yaml`. FP8 base models force bypass mode, which currently cannot be combined with DoRA.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1021.0083e...v26.1022.13b14)

## v26.1021.0083e - 2026-10-21

This release improves the **MOSS-Image multiple-caption workflow**: a dedicated directory-based AI captioning page saves results for later export, and training can cache multiple caption candidates. It also adds block-swapping controls for Anima and MOSS, updates the training engines, and fixes configuration and parameter interactions.

### MOSS AI Captioning

- **Dedicated AI captioning page**: Generate long, medium, and short descriptions for images in a directory. Read matching tag files as references and combine global text or files with directory-level and per-image knowledge. The default prompt and candidate format are based on Kohya's `caption_images_moss` script.
- **Separate generation from export**: Save the complete result JSON alongside caption files containing the selected candidates. Later, change the candidate selection or output format and fill missing captions from JSON without calling the model again. Regeneration and overwriting are available when needed. Checks now cover reference/output path conflicts, empty selections, and existing captions.
- **Model connections and task controls**: Support Chat Completions, Responses, and Anthropic Messages, with image transfer format, concurrency, timeout, retry, and generation settings. Inspect inputs without calling the model, and track, stop, or diagnose batch tasks through progress and error logs.

### Training and Memory Management

- **MOSS multiple-candidate text caching**: Cache text encoder outputs for each caption candidate and select a candidate at random during training. The new disk cache checks caption and prefix/suffix changes. Rebuild legacy caches, or caches used with validity checks disabled, manually. The AI captioning page no longer incorrectly asks users to disable text caching.
- **Anima and MOSS block-swapping controls**: Choose GPU-bound weight transfers, set the number of GPU weight buffers, and optionally use pinned memory to balance VRAM, system memory, and transfer overhead. GPU-bound transfers require CUDA and gradient checkpointing and can increase buffer VRAM use.
- **Training engine updates**: Update sd-scripts to v0.12.2 and LyCORIS to v4.1.3, and adapt regularization image generation to the updated block-swapping interface.

### Configuration, Parameters, and Interface Fixes

- Align network parameters across the form, TOML import/export, matrix structure preview, and training launch. Fix MOSS text-projection module mapping when switching between LoRA, LoHa, and LoKr while accepting aliases from existing configurations.
- Fix interactions between text-layer training and caching, epoch-based caption dropout, SDXL attention options, and Anima offloading. Conflict messages now follow edits, imports, resets, and model changes without clearing unrelated server errors.
- Remove artificial caps on network rank, selected dropout settings, Muon steps, and preview CFG; restore integer input and validation for Alpha. Correct the recommended EmoSens learning-rate ratio for MOSS and refine Chinese, English, and Japanese parameter guidance.

**Upgrade note**: AI captioning now centers on the MOSS image-directory workflow. The generic single-image captioning and Booru output entries have been removed. Rebuild legacy MOSS text encoder disk caches manually.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1019.08dd0...v26.1021.0083e)

## v26.1019.08dd0 - 2026-10-19

This release adds **native LoHa, LoKr, and Muon optimizer support for MOSS-Image**, introduces matrix structure previews and weight file size estimates, and improves training parameter compatibility checks and temporary file management.

- **More MOSS-Image training algorithms**: Choose native LoRA, LoHa, or LoKr, with LoRA+, configuration import and export, and LoKr factor settings. All three algorithms can optionally train the text projection and refinement layers inside the DiT, while the Qwen text encoder remains frozen.
- **Muon optimizer support for MOSS-Image**: Use Muon with all three native algorithms, together with LoRA+ and standard learning rate schedulers. The defaults provide a starting point for training; compare and adjust them for each dataset.
- **MOSS matrix structure previews**: Inspect actual matrix shapes, rank, scaling, and parameter counts for attention, MLP, and optional text layers, including the matrix combinations used by LoHa and LoKr. Estimate weight file sizes from the algorithm, training scope, and save precision without loading base model weights or starting training. These estimates do not represent VRAM requirements.
- **Improved Muon parameter checks**: Require `0 ≤ momentum < 1` and reject LyCORIS combinations using `use_scalar` or `train_norm` that introduce non-2D parameters before training starts. Checks cover form fields, imported configurations, and custom arguments.
- **Temporary files and documentation**: Store generated LyCORIS presets, installation logs, and temporary download ZIPs under `cache/runtime/`, and test temporary files and default compilation caches under `cache/tests/`. Update Chinese, English, and Japanese interface hints, READMEs, and parameter guides.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1019.00e13...v26.1019.08dd0)

## v26.1019.00e13 - 2026-10-19

This release adds **MOSS-Image LoRA training**, compatible model downloads, and ConvRot INT8 support. It also improves Anima's default VRAM settings, introduces **on-demand FlashAttention 2 installation**, and refines environment management, interface interactions, and pre-training checks.

### MOSS-Image Training

- Add a dedicated training entry with model selection, configuration import and export, image and text caching, and preview generation during training. Support multiple caption candidates and multiline sampling prompts.
- Offer BF16 and ConvRot INT8 versions of the Base and SFT models and Qwen text encoder, plus standard and Small VAE options, so users can choose components for their VRAM capacity and intended use.
- Align default training settings with the upstream release guide. Currently support native LoRA, keep the Qwen text encoder frozen as officially recommended, and allow optional training of the text embedding layers inside the DiT.
- Check compatibility between quantization, compilation, block swapping, and LoRA pre-merging before startup. Preserve LoRA+ and other network arguments when importing native TOML configurations, and align the timestep distribution preview with actual sampling.

### Anima VRAM Improvements and Optional Acceleration

- Enable the image-specific **2D VAE** by default for Anima, reusing existing weights without an additional download. Use equivalent 2D computation for individual images to reduce the time and VRAM required for image cache preparation and preview generation, with an option to switch back to the original 3D VAE.
- Enable gradient checkpointing by default for Anima to trade additional computation for lower VRAM usage; users with sufficient VRAM can disable it. Set the default number of data-loading workers to 2 for Anima and MOSS.
- Add **FlashAttention 2** as an attention option for Anima and MOSS. Environment management matches prebuilt packages to the current runtime, supports direct or mirrored downloads, resumption, and integrity checks, and automatically verifies CUDA forward and backward computation after installation.

### Model Library and Environment Management

- Reorganize the environment page for wide and narrow desktop windows, with component versions, installation status, and actions presented together.
- Show missing components and readiness by required model, text encoder, and VAE categories, and clarify the purpose of different weights to help users choose a suitable combination.
- Show expected file sizes before downloading and actual local sizes for downloaded models to help plan downloads and disk space.
- Improve feedback for failed status queries, connections, download progress, and tag dictionary updates, making active, completed, and failed states clearer.

### Training Configuration, Preview, and Cache Fixes

- Replace preview interval settings with explicit choices for epochs, steps, or disabling periodic previews, while keeping the initial preview independently available. Export and launch with only the active interval, and fix stale settings triggering sampling after previews are disabled.
- Check prompts before starting MOSS training with previews enabled to prevent sampling failures caused by blank input. Add boundary checks for sampling steps, timestep shifts, and related settings.
- Link checkpoint offloading with gradient checkpointing automatically, and improve conflict messages for CPU offloading, Unsloth offloading, and block swapping. Align Anima's block-swapping limit with the upstream maximum of 26 while preserving valid combinations with ordinary block-level compilation.
- Strengthen Krea 2 cache checks to detect conflicting image names, missing or extra caches, and dataset changes. Include final validation in the task outcome so incomplete caches are not reported as successful.
- Fix the Huber loss schedule falling back to a default that is unsupported for flow-matching.

### Interface Interactions and Training Diagnostics

- Improve keyboard operation and positioning near window edges for parameter, theme, and language menus. Unify dialog focus management and let Escape close nested menus one level at a time to reduce unintended dialog dismissal and lost focus.
- Keep error notifications visible until dismissed and support copying details. Pause ordinary notification timeouts while hovered or focused to give users time to read them.
- Improve default-value readability, desktop split panels, loading feedback, and autosave status. Fix checkbox ticks showing through disabled switches and simplify repetitive Chinese, English, and Japanese descriptions.
- Add snapshots of cumulative timestep sampling distributions every 100 training steps in TensorBoard, as well as at epoch end, step-based checkpoint saves, and training completion, so distribution changes remain visible during long epochs.

### Training Engine Updates

- Upgrade **sd-scripts to the v0.12.1 release**, including MOSS-Image, ConvRot INT8, multiline captions, and related cache handling.
- Upgrade **LyCORIS to v4.1.2**, incorporating fused-kernel and tuning improvements and a fix for kernel tuning altering the random-number generator state.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1017.223010...v26.1019.00e13)

## v26.1017.223010 - 2026-10-17

This release redesigns the sidebar and training-section navigation, unifies interface fonts, adds optional **TensorBoard training diagnostics and interactive timestep sampling distributions**, and fixes Krea 2 subdirectory caching and temporary-file cleanup.

### Interface and Training Workbench

- Use connected tabs in the sidebar, with improved selection, hover, and press feedback across Light, Dark, and ComfyUI themes. Remove momentary icon and border tinting during clicks.
- Use the original ComfyUI theme's Inter font across all three themes. Refine parameter headings, descriptions, controls, and contrast, and add website icons in multiple sizes.
- Redesign training-section navigation for clearer text, keyboard movement, and reduced-motion support. Fix the final Preview Sampling section failing to stay selected and highlighting flicker during navigation.
- Improve wrapping of long paths and argument lists in the TOML preview while preserving copied and exported configuration contents.
- Improve the caption editor and parameter documentation in narrow desktop windows. Open the tag cloud as an overlay and close it with Escape.
- Preserve old training-page links and migrate saved form and profile state. Correct the main page's container structure.

### TensorBoard Training Diagnostics

- Add gradient-norm, timestep-loss, and timestep-distribution switches under Save & Logging for Anima, SDXL, and Krea 2 training. All are disabled by default.
- Optionally record pre-clipping gradient norms and clipping indicators, plus current-batch, moving-average, and epoch-average losses for low-, mid-, and high-noise ranges.
- Show cumulative counts of actual timestep samples in the built-in TensorBoard TIME SERIES view, using one-timestep bins with run filtering, distinct colors, hover values, zoom, and automatic refresh.
- Keep distribution collection independent from timestep-loss collection. Skip collection when diagnostics are disabled and reuse the existing TensorBoard logging workflow.

### Cache and Cleanup Fixes

- Fix inconsistent image caching, caption counts, and training-step estimates for nested Krea 2 dataset directories. Prevent cache collisions between images with identical names in different directories.
- Align image formats, caption extensions, and filename case matching with the training engine. Update cache fingerprints and completeness checks so that existing caches are revalidated.
- Keep TensorBoard startup handshake files in the log directory to avoid creating folders in the project root when the system temporary directory is unavailable. Clean up only files owned by the current instance after successful, failed, or canceled startup.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1013.230134...v26.1017.223010)

## v26.1013.230134 - 2026-10-13

This release adds **WSD curve options and piecewise constant learning-rate scheduling**, completes Japanese localization for the interface and documentation, improves Windows installation and updates, and fixes training-step estimates and terminal progress display.

### Learning-Rate Scheduling

- Choose `linear`, `cosine`, or `1-sqrt` curves for both the warmup and decay stages of WSD.
- Add the `piecewise_constant` scheduler to set learning-rate multipliers at cumulative step boundaries.
- Support configuration saving, importing, and TOML export, with matching curve previews and argument validation. Piecewise constant scheduling automatically disables separate warmup.

### Japanese Support and Parameter Documentation

- Add a complete Japanese interface, six built-in parameter guides, Japanese preview images, and a README, with automatic language detection, manual switching, and saved language preferences.
- Revise Chinese, English, and Japanese training hints and documentation to clarify optimizer, LoRA+, AdaLN, DoRA, timestep sampling, and training-state restoration behavior and activation conditions.
- Correct the Krea 2 sigma sampling distribution preview to match actual training behavior.
- Fix Alpine scope errors that could occur in cached training forms after switching pages.

### Windows Installation and Updates

- Add a double-click `update.bat` entry point to update the current main or dev branch. Stop and show instructions when source changes or diverged branches prevent an update.
- Fetch only the main branch when converting a ZIP installation into a Git repository, and recommend shallow clones to reduce the initial download size.
- Move default configurations into a separate directory and create only missing user files at startup. Back up and preserve existing sample prompts and Accelerate configuration during migration.
- Stop startup if source synchronization or configuration restoration fails, preserving backup records to avoid running incomplete source files.

### Training Experience Fixes

- Fix training-step estimates that still counted a retained regularization directory after regularization training was disabled.
- Adapt terminal progress bars to the window width, prioritize step and loss metrics in narrow windows, and fix wrapped-line artifacts during repeated resizing.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1009.225222...v26.1013.230134)

## v26.1009.225222 - 2026-10-09

This release adds **SDXL support** to regularization image generation, improves generation status and task conflict handling, refines the caption editor, and fixes LoRA-Muon optimizer state restoration when resuming training with low-precision parameters.

### SDXL Regularization Image Generation

- Generate regularization images with a full SDXL checkpoint and an optional external VAE. Leave the VAE field empty to use the checkpoint's built-in VAE.
- Import dataset, model, and bucket settings from the current SDXL training configuration and automatically select compatible sampling options.
- Reuse the existing generation plan, incremental generation, task resumption, and result inspection workflows. Apply reviewed results directly to the SDXL training configuration.
- Support automatic VRAM management and FP32 VAE decoding.

### Generation Status and Task Conflict Handling

- Show regularization generation activity in the sidebar across pages, with an entry point back to the generation task.
- Disable training, Krea 2 cache preparation, local tagging, and API batch caption-writing actions while generation is active to reduce task and data conflicts.
- Improve status synchronization during preparation, stopping, and task recovery after restart. Prevent delayed status updates or failed detail requests from incorrectly clearing the activity indicator.

### Caption Editor

- Show image counts for each subdirectory in the current filtered results, with consistent totals across pages.
- Center the bottom pagination controls and move the modified-image count and draft-save status to the right.
- Increase pagination button and text sizes, improve contrast, and refine hover and keyboard-focus styles.

### Fixes and Documentation

- Fix LoRA-Muon momentum state restoration when resuming training with FP16/BF16 parameters, avoiding precision loss and dtype mismatches.
- Improve Chinese and English optimizer documentation for learning-rate overrides, alpha/rank scaling, and the scope of inverse-square-root parameters.
- Simplify the observation-count and Step-range labels in training monitoring.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1007.174925...v26.1009.225222)

## v26.1007.174925 - 2026-10-07

This release improves training monitoring and diagnostic charts, refines caption editing and regularization image browsing, and aligns training configuration handling and Chinese and English parameter documentation.

### Training Monitoring and Diagnostic Charts

- Remove the fixed two-second cache wait when reading new TensorBoard samples to reduce Loss display latency.
- Compare live Loss percentages against the previously displayed value so that batched samples do not produce changes inconsistent with the visible readings. Historical views continue to compare adjacent samples, with explicit labels for each comparison.
- Preserve the remaining-time rate-of-change chart after completion, stopping, failure, and in historical views. Align run status, last iteration speed, and end-time displays.
- Add a centered zero reference line and symmetric scaling to the recent-change diagnostic chart. Diagnostic curves scale to recent data and show the number of observations and Step range, making direction and magnitude easier to interpret.
- Read monitoring parameters only from the corresponding run directory to avoid mixing in autosaved configurations from other runs.

### Caption Editing and Regularization Image Browsing

- Unify tag suggestions in single-image and multi-image editing, including candidate counts, translations, aliases, and loading more results to avoid omissions caused by fixed limits.
- Improve keyboard insertion, cursor positioning, and selection during loading, and prevent stale queries from replacing the current suggestion list.
- Use a shared card layout for regularization generation plans and image inspection, with square previews and consistent placement of filenames, captions, and dimensions.
- Switch both views to progressive loading on scroll. Improve retries, filter changes, and task refreshes to prevent duplicate images or stale results in the list.

### Training Configuration and Parameter Documentation

- Unify optimizer argument merging and precedence so that interface previews, configuration exports, and actual training use consistent handling.
- Interpret numeric values according to field semantics while preserving numeric-only prompts and filenames, and improve state handling when training preparation fails or is canceled.
- Revise Chinese and English documentation for LoRA+, timesteps, optimizers, network parameters, AdaLN, and structure previews. Correct descriptions of argument forwarding, range endpoints, and defaults, and repair documentation anchors.
- Update cache versions for training and monitoring scripts to fix inconsistent behavior caused by browsers retaining older scripts after an application update.

### Other Improvements

- Add random horizontal flip and random crop position options, with support for configuration saving, importing, and TOML export. Random cropping automatically disables and locks both in-memory and on-disk latent caches. Horizontal flipping does not automatically adjust left/right descriptions in captions.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1005.11852...v26.1007.174925)

## v26.1005.11852 - 2026-10-05

This release introduces **Anima regularization image generation** from training captions, with incremental generation, resumable tasks, and result selection. Once reviewed, the results can be applied directly to the training configuration. It also improves caption editing and fixes the direction of the training-speed chart.

### New Anima Regularization Image Workspace

- Load the dataset, models, and bucket settings from the current Anima training configuration and generate regularization images from training captions.
- Remove leading tags or exclude specific tags, and preview and edit captions for individual images to remove character trigger words and other unwanted content.
- Start with recommended prompts and choose from multiple samplers, schedulers, and size modes, with automatic or manual VRAM management.
- Save processed captions alongside generated images and embed generation parameters in PNG files for reference and reuse.
- Review results individually, exclude or restore images, or generate an alternative with a new seed. Apply the reviewed results to the training configuration with one click.

### Incremental Generation and Task Recovery

- When new training images are added with the same settings, reuse the existing output directory, skip completed images, and generate only the new additions.
- Changes to existing images, captions, or generation settings start a new round while preserving previous results. A new round can also be started manually.
- Resume stopped tasks, recover tasks after restarting the application, and retry failed images separately.
- Disable regularization generation operations while training is running to avoid conflicting GPU tasks.

### Caption Editor Improvements

- Group images by subdirectory for easier browsing and organization of datasets with multiple folders.
- Increase the visible area of the multi-select tag candidate list to reduce scrolling.

### Bug Fixes

- Fix the reversed direction of the training-speed chart: faster training now produces a higher curve, while the displayed values and units remain unchanged.

### Training Core Update

- Upgrade **musubi-tuner to v0.3.6**, with related dependency updates and compatibility adaptations.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.1002.171046...v26.1005.11852)

## v26.1002.171046 - 2026-10-02

This release adds three learning-rate scheduler options and a remaining-time rate-of-change chart, enables persistent data-loading workers by default, and improves training monitoring, log display, and runtime compatibility.

### New Learning-Rate Scheduler Options

- Added inverse-square-root decay (`inverse_sqrt`), cosine decay with a minimum learning rate (`cosine_with_min_lr`), and warmup–stable–decay (`warmup_stable_decay`) schedulers.
- Added decay timescale, minimum learning-rate ratio, final decay length, and cosine-cycle settings. Applicable parameters are shown for the selected scheduler, with Chinese and English descriptions.
- Learning-rate previews support the new schedulers and account for training process count. Before launch, warmup and final decay lengths are checked against the total training steps.
- The inverse-square-root decay timescale follows warmup settings automatically and supports manual overrides and clearing to restore the default. When total steps are unavailable, the preview uses a clearly labeled estimate.

### New Remaining-Time Rate-of-Change Chart

- The remaining-time sparkline shows how estimated remaining time changes relative to elapsed time, with a normal-countdown reference line to help identify whether the estimate is falling faster, slowing down, or increasing.
- Recent charts adjust their vertical range automatically to make small changes easier to see.

### Data-Loading Defaults

- Persistent DataLoader workers are enabled by default to reduce the wait for restarting workers between epochs.
- Persistence is disabled automatically when the worker count is zero, while explicit user choices to disable it are retained. When enabled, workers and their data remain in system memory.

### Training Monitoring and Log Fixes

- Fixed real-time curves being lost or mixed with historical data after switching pages or viewing past runs, and improved continuity when delayed logs are backfilled.
- Elapsed time updates continuously once per second, avoiding pauses or backward jumps caused by delayed logs. Improved metric and chart scrolling animations and added the total epoch count.
- Retained every progress refresh within the same training step and fixed log counts and display issues involving repeated lines, backfills, and rewritten files.
- Log downloads use a fixed snapshot to avoid inconsistent download lengths while training continues to write logs.
- Improved log search positioning, pausing follow mode, repeated-log indicators, light-theme display, and incremental rendering.

### Tagging Logs and Runtime

- Tagging logs follow the interface language. Fixed incorrect coloring caused by “0 failures” or keywords in filenames, and improved scrolling and expansion of historical logs.
- Fixed structure estimation potentially hanging on Linux, added background warmup at startup, and provided timeout messages and click-to-retry behavior.
- Triton installation is optional. Failed installations during initial setup or startup no longer block launch; check its status and retry from Environment Management.

### Validation

- All 194 tests in the full project suite passed, including the frontend test entrypoint. The field-configuration synchronization check passed. No actual GPU training was run.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.929.202123...v26.1002.171046)

## v26.929.202123 - 2026-09-29

The training core is upgraded to **sd-scripts v0.12.0**, with shared dependency updates and compatibility adaptations. PixAI inference precision settings are added, tagging layouts and tag-description interactions are revised, and Chinese dictionary update detection and dropdown positioning issues are fixed.

### Training Core and Runtime

- Synced the unmodified upstream sd-scripts v0.12.0 source and tests.
- Updated shared dependencies, including Accelerate, Diffusers, Transformers, and Hugging Face Hub, and aligned Krea 2 environment checks.
- Adapted to the updated Hugging Face authentication-token API and Accelerate TensorBoard log-directory behavior, and added the dependency required for LMS preview sampling.
- Retained the optimizer versions already supported by the project to avoid downgrades from the upstream dependency list.
- Added Triton to the default training dependencies on Windows and Linux. Startup installs missing packages or corrects incompatible versions, with explicit errors on installation failure.

Existing environments may need to download and install updated dependencies on their first startup after upgrading.

### PixAI Inference Precision

Single-image and batch tagging now provide **Auto, BF16 mixed precision, and FP32** inference options and save the selected setting.

Auto mode selects inference precision based on device capabilities. Devices without BF16 support fall back to FP32. Model weights remain in FP32, and logs record the actual inference precision.

### Tagging Interface and Tag Descriptions

- Unified the single-image and batch layouts for local-model and AI tagging. Repositioned settings, output options, and copy buttons, and standardized fonts, switches, and threshold controls.
- Single-image results support collapsing all categories or expanding categories that contain tags at the current thresholds.
- Category switches control inclusion in the output while retaining candidate-tag previews for disabled categories.
- The entire right panel in single-image tagging now scrolls together, including settings and results. Fixed sidebar overflow in narrow desktop windows.
- Tag-description popovers adapt their height to the content, support scrolling long descriptions, and track positioning during scrolling, panel resizing, and category folding.

### Chinese Dictionary Updates

Fixed incorrect update detection caused by lagging mirror metadata and cached results. Update checks and downloads now use official metadata, download all five source files at a fixed revision, and verify their fingerprints. Invalid data or failed updates preserve the installed dictionary.

Revised update-check, re-download, and progress controls. Downloads automatically expand the progress view, and interrupted status connections retry automatically. Added Chinese and English error messages, download logs, and verification diagnostics.

### Dropdown Fixes

Fixed positioning interference between dropdown instances and added scroll tracking for preview menus. Open menus retain their direction and height. Keyboard navigation scrolls only the menu contents without moving the page or parent panel.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v26.927.213042...v26.929.202123)

## v26.927.213042 - 2026-09-27

This release adds PixAI Tagger v1.0, unifies TensorBoard access with the trainer, and improves startup and console output.

### PixAI Tagger v1.0

[PixAI Tagger v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0) is developed by PixAI Labs, the team at anime AI creation platform PixAI.

Designed for tagging anime illustrations, the model uses a fine-tuned SAM3 vision backbone. Images are resized and padded while preserving their aspect ratio, and the model returns tags and confidence scores grouped by category. It recognizes clothing, poses, objects, composition, characters, source works, styles, metadata, and content ratings, supporting image organization, training dataset preparation, and caption writing.

In the author's shared-vocabulary benchmark, it ranked first across all reported general-tag metrics among the evaluated models and outperformed Camie v2 on both general and character tags.

- Supports single-image inspection, batch tagging, and caption-file writing.
- Provides independent confidence thresholds for six categories and official Macro/Micro threshold presets.
- Retains full tag confidence scores so thresholds can be adjusted and candidate tags inspected after single-image inference.
- Runs locally with PyTorch and supports GPU acceleration. Approximately 1.95 GB of model files are downloaded automatically on first use.

### TensorBoard Access

- TensorBoard shares the trainer's external port and is available at `/tensorboard/`, both embedded and in a separate window.
- Remote access over SSH requires forwarding only the trainer port, including when local and server ports differ.
- Improved readiness detection, error reporting, and shutdown cleanup. The trainer continues to start if TensorBoard fails to launch.

### Startup and Logging

- Combined duplicate configuration reads, reduced unnecessary module imports, and made GPU initialization and TensorBoard startup run concurrently.
- Moved historical record scanning, migration, and training-parameter warmup until after service readiness to reduce startup delays.
- Unified Windows and Linux startup messages, animations, timing, and console colors to make logs, access URLs, and errors easier to distinguish.

## v26.927.1418 - 2026-09-27

Starting with this release, versions use the fixed UTC+8 calendar format `YY.MDD.HMMSS`, without zero-padding. This version represents September 27, 2026 at 00:14:18 UTC+8. Historical versions and tags are preserved. This release reorganizes training monitoring, fixes races in task startup and stopping, and upgrades the training runtime.

### Training Monitor and Desktop Interaction

- Live and historical training details share a new summary layout covering status, progress, connection issues, errors, and stopping. Loss, learning-rate, iteration-speed, and time cards plot actual progress data, with improved diagnostic curves and key-point markers.
- Loss shows the latest value, change from the previous training step, and update time. Learning rates use compact scientific notation with peak, scheduler, and warmup details. Metric and training-step numbers animate while respecting reduced-motion preferences.
- Historical results record end times with compatibility for older results. Duration formatting uses base-60 time units, and live training emphasizes remaining time. Parameter summaries, dark-theme styling, narrow desktop layouts, and the favicon are updated.
- Fixed unsaved-caption confirmation during browser history and page navigation, and prevented live monitor details from replacing a selected historical run. Invalid parameters receive inline feedback and focus, file pickers show loading and retry states, and custom selects support improved keyboard interaction.

### Tasks and Runtime

- Reserve a task slot before training preparation to prevent concurrent duplicate starts, and release it after the worker settles results, callbacks, and logs. Improved process-exit confirmation and stop retries prevent terminal states from being published before cleanup finishes.
- Run directories and auto-saved configurations include task identifiers, so failed or cancelled preparation cleans up only files created for that task. Improved resource coordination between Tagger, training, and dataset access, cancellation settlement, and event-loop responsiveness during training preflight and file writes.
- Upgraded the PyTorch baseline to `2.12.1+cu130`, aligned torchvision, xformers, and Triton, and added startup migration for older environments.
- Fixed fake-tensor initialization errors in structure previews after the PyTorch upgrade. Shape estimation skips random weight assignment and restores the initialization function afterward.
- Removed external FlashAttention installation management and disabled the extension within project processes. Existing installations are retained; legacy Anima and Krea2 attention configurations migrate to native SDPA.
- Startup logs and the version API fall back to `VERSION` without reading an unrelated parent repository version. The frontend no longer uses a hard-coded old version placeholder and supports calendar-version display.

### Verification

- All 289 tests in the project suite passed, including the frontend test entry point. The generated field-config sync check also passed. Real GPU training was not run.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.20.5...v26.927.1418)

## v2.20.5 - 2026-09-24

This release fixes a mismatch between tag-completion entries and their hover details. A tag already used in the dataset now shows its category color, Chinese translation, and post count in both single-image and batch completion, even when it falls outside the dictionary search's first 20 results. Existing captions and the spelling inserted from a local tag remain unchanged.

### Tag Completion

- Local tags keep their priority and order while their dictionary metadata is resolved by exact name. For example, searching for `back` no longer leaves `gradient background` white merely because it is outside the capped search results.
- Single-image and batch completion use one Worker request for search and exact local-tag lookup. Batch tag filtering, Chinese search in the left tag list, and stale-response protection remain in place.
- Updated frontend asset versions so browsers load the new completion logic, and added regression coverage for single-image completion, batch completion, and tag-list search.

### Verification

- The project Python suite passed 246 tests and 1,825 subtests; the frontend suite passed 89 tests. A desktop browser check with the installed dictionary and a temporary dataset confirmed the category color, Chinese translation, and post count in single-image completion with no script errors. Batch completion was covered by regression tests. Real GPU training was not run.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.20.4...v2.20.5)

## v2.20.4 - 2026-09-23

This release fixes process cleanup and concurrency accounting when stopping training tasks. It also prevents stale tag-editor requests from overwriting the current dataset, filter, or page. The tag editor has clearer selection and filtering controls, adjustable panel widths, and a smoother original-image preview. The sidebar selection background now stays aligned with its navigation item after layout changes.

### Task Stopping and Tag Data

- Stopping a training task confirms that the entire process tree has exited before settling the task and freeing its concurrency slot. If cleanup times out or fails, the slot remains occupied, the error reaches the caller, and stopping can be retried. An early parent-process exit no longer marks a task complete while children remain.
- Switching datasets or filters cancels and discards obsolete page and bulk requests, so older results cannot mix into the current page, replace image counts, or enter a bulk selection. Bulk loading also checks the session and dataset generation.
- Fixed primary and secondary image sorting: the primary sort's path tie-breaker no longer overrides the secondary sort. Matching filtered-page results can be reused to avoid repeated work.
- Batch changes recheck the dataset and captions before confirmation. Shared implementations now handle form conditions, network-argument mapping, and TOML serialization while preserving the existing parameter meanings and output format.

### Tag Editor and Navigation

- Moved image-selection actions above the grid, alongside the selection count and undo/redo controls. Reorganized tag filters, added a clear-filters action and explanatory tag counts, and made tag renaming available from the context menu.
- The left tag panel can be resized by dragging or keyboard, reset by double-clicking its divider, and retains its width. Image detail shows a preview while the original decodes, then swaps in the original; navigating or closing cannot display a stale decoded image.
- Draws the sidebar selection background on the active navigation item to prevent the old sliding background from drifting after layout changes, and removes the associated positioning script.

### Tests and Verification

- Reduced test-code size by more than half, moving field-order and optimizer-state checks into direct frontend tests while retaining key regressions for task-stop races, tag sessions and batch edits, and configuration conversion. Some fixed-text, default-value snapshot, and secondary presentation cases are no longer covered; see `tests/README.md`.
- The project Python suite, frontend suite, and generated field-config sync check pass. Real GPU training was not run.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.20.3...v2.20.4)

## v2.20.3 - 2026-09-21

This release improves how training parameters are explained, how field hints are chosen, and how documentation is reached from the UI. The bilingual guides for timesteps, optimizers, LoRA+, AdaLN, and structure preview were reviewed and expanded, and a new network-parameters guide was added. Training defaults, parameter ranges, and training algorithms are unchanged.

### Documentation and Navigation

- Fixed a duplicate heading anchor at the top of the optimizer guide that prevented the right-side “On this page” outline from rendering.
- Reworked the bilingual timestep, optimizer, LoRA+, AdaLN, and structure-preview chapters with formulas, activation relationships, limitations, experiment guidance, and explicit boundaries on what a single parameter can—and cannot—tell you about image quality or generalization.
- Added a bilingual network-parameters guide covering network dimension, Alpha, LoRA/LoHa/LoKr representations, the LoKr factor, full matrices, unbalanced factorization, dropout, and how to verify actual shapes, parameter counts, and scales in the structure preview.
- Added a training-parameter index and linked network fields to the relevant sections and anchors, so each entry points to its actual scope and implementation limits.

### Conditional Hints and Preview

- The epoch hint now explains that one epoch includes the configured dataset repeats and warns that training too long can overfit.
- LoKr feature-dropout and rank-dropout hints follow the actual forward paths: the former applies to bypass outputs, while the latter masks output channels during weight reconstruction.
- The LoRA+ global-ratio hint uses `lora_down`/`lora_up` wording only for standard LoRA parameter groups, avoiding the incorrect standard-LoRA labels for LoHa and LoKr groups.
- When the structure preview confirms that both LoKr factors W1 and W2 are full matrices, the Alpha hint explains the effective scale. If the structure cannot be confirmed, the UI keeps the generic hint instead of inferring from form switches.
- The timestep-distribution preview now explains the relationship between higher or lower noise and broad structure or local detail, while making clear that the chart is not an image-quality ratio.

### Compatibility and Verification

- Regenerated the field-configuration fallback while preserving existing config serialization, defaults, ranges, and visibility behavior.
- Added regression coverage for conditional field hints and the learning-rate preview; the full Python suite, frontend suite, and configuration-sync check pass.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.20.2...v2.20.3)

## v2.20.2 - 2026-09-20

This release fixes two issues in the training monitor. Training log records are no longer hard-wrapped to a terminal width or interleaved when multiple training processes write at once. Selecting output files no longer inserts a new action bar that pushes the file list downward. The log viewer preserves indentation and long lines, with horizontal scrolling for paths, tracebacks, and source locations.

### Training Logs

- Rich log records from training processes are written as plain text without terminal-width wrapping. Long model paths and configuration values stay on their original lines; multiline messages, tracebacks, and continuation indentation are preserved.
- Rich records belonging to the same training run are written to the shared log under an interprocess lock, preventing parallel workers from interleaving fragments of individual records. Regular `print`, progress bars, and Rich logs sent to custom streams retain their existing behavior.
- The monitor's log viewer preserves long lines and allows horizontal scrolling. Log levels, search highlights, and source locations remain visible. Source locations are extracted only from lines that match log-record headers, so file names in configuration text or tracebacks are not mistaken for the source column.

### Output Files

- The selected-file count, Clear Selection, and download button now stay in the output-file toolbar. Selecting files no longer inserts a separate bar or moves the list down.
- With no selection, the button downloads all outputs. With files selected, it switches to Download Selected and shows the selected count alongside the total file count.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.20.1...v2.20.2)

## v2.20.1 - 2026-09-20

This release continues to refine the tag editor and Tagger. The Danbooru Chinese dictionary now shows tag counts by category, checks whether its source data has changed, and downloads its five source files concurrently. Tagger's single-image modes accept pasted clipboard images and make better use of dictionary translations. The single-image result remains selectable, comma-separated text, while the category panel shows confidence scores and translations. Note the change to the default for bracket escaping below.

### Dictionary Downloads and Updates

- Environment Management shows per-category tag counts and the total. Existing dictionaries can read these counts from their installed data without another download.
- Installation and updates download the five CSV source files concurrently and show each file's state alongside overall progress and speed; existing downloaded files can still be reused. You can check for updates manually after installation, and opening Environment Management also checks automatically. Automatic results are cached for one hour. A failed check does not prevent use of an installed dictionary.
- Newly built dictionaries record source-file fingerprints so the app can compare their contents with upstream and indicate when an update is available.

### Tagger and Tag Editing

- In Tagger's ONNX and API single-image modes, Ctrl+V can upload an image from the clipboard through the existing image-upload path. Pasting text into an input continues to work normally.
- Single-image results refresh promptly when tagging completes, even if a recent progress request was throttled. Responses from an earlier task or mode cannot overwrite the current result.
- The single-image result displays the full comma-separated text for direct selection and copying. ONNX output keeps all candidate tags when calculating the result, while each category panel displays at most the first 200. The global threshold and category visibility update the result text, and the duplicate per-category threshold controls have been removed.
- With the Chinese dictionary installed, ONNX category tags and API single-image tags can show translations and hover descriptions. Dictionary lookup and display recognize bracket-escaped tag names without changing the underlying caption text.
- The tag editor adds a confirmed, undoable batch action to remove bracket escaping from the selected images. It checks that the captions have not changed before applying the action.

### Behavior Change

- New Tagger settings now default to bracket escaping off, and the backend request default matches. Previously saved settings retain their saved value. If your training workflow needs escaped brackets, turn the option back on under Output Options; the page shows a notice when it is enabled.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.20.0...v2.20.1)

## v2.20.0 - 2026-09-19

v2.20.0 focuses on finding and organizing tags in the tag editor. You can install the Danbooru Chinese dictionary from the new Downloads tab in Environment Management. Once installed, the editor shows Chinese translations, tag categories, and completion suggestions, with descriptions available on hover. The dictionary is not bundled with the project and loads only when needed; existing captions stay as they are. This release also reorganizes multi-image batch actions, history, and timeline controls, and lets you resize the image preview and tag area. It includes smaller improvements to the training monitor and numeric settings. See Behavior Change below for the new scope of batch actions.

### Added

- Once the dictionary is installed, the tag editor shows Chinese translations beneath tags and uses colors to distinguish categories. Completion accepts English names, Chinese names, and aliases; hovering over a tag shows its description. Searching by Chinese name or alias in the sidebar returns only tags already used in the current dataset. The dictionary loads when needed and never rewrites existing captions automatically.
- A new Downloads tab in Environment Management shows the dictionary's installation state, download speed, and progress, with actions to download, update, or retry. A rebuild can reuse downloaded source data instead of fetching it again.
- Quick removal lets you mark several tags on selected images and remove them together. A context menu provides common actions such as copy, filter, and remove. You can drag the divider between the image preview and tag area; its position is saved.

### Improvements and Fixes

- Improved completion and search ranking, state changes when switching images, and undo, redo, and history navigation. Restoring or deleting a timeline snapshot now has confirmation and clearer error feedback.
- Fixed Enter in the batch add, remove, and replace inputs: it inserts the selected completion when one is active, or runs the current action otherwise. Enter does not trigger an action during input method composition.
- Moved dictionary files into the Hugging Face cache while retaining support for older cached files. Interrupted downloads can resume or switch to another source, and a failed update leaves the previous usable dictionary in place.
- The training monitor's full-log toolbar now shows Top, Copy Current Page, and Refresh directly instead of hiding them in More. Paging and action buttons follow their use order; Top can still scroll to the start of the current page when already on page one.
- Adjusted the increment buttons for numeric fields: timestep and Flow Shift fields now step by 0.05, weight decay by 0.01, sample CFG by 0.5, and Min SNR Gamma by 1. Values can still be typed directly as before.
- Corrected the full-matrix LoKr structure preview to show its effective scale as a constant 1, rather than suggesting that the scale can still be adjusted.

### Behavior Change

- Batch add, remove, and replace now affect selected images only. The former filtered/all-image scopes and the batch deduplicate, sort, and trigger-insertion controls have been removed. Select the target images before applying a batch action.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.19.0...v2.20.0)

## v2.19.0 - 2026-09-16

This release adds per-subset repeat editing with folder renaming, brings the Prodigy Plus Schedule-Free 2.0.1 parameters into the UI, and consolidates the dependency manifests into a single file.

### Added

- Datasets support editing the repeat count per subset and renaming the underlying folders to match. Edits are kept as a draft, applied in one go, and can be reverted; timestep offsets recorded by folder name are migrated automatically before renaming, and editing is locked while training is running. Step-estimation dependencies are warmed up in the background at startup, cutting the first estimate from seconds to milliseconds.
- Prodigy Plus Schedule-Free is updated to 2.0.1, with twelve new parameters in the UI: `d_limiter`, `schedulefree_c`, `prodigy_steps`, `use_bias_correction`, `use_speed`, `use_cautious`, `use_orthograd`, `factored`, `factored_fp32`, `split_groups`, `split_groups_mean`, and `weight_decay_by_lr`. `split_groups_mean` only shows when `split_groups` is on. Values equal to the library defaults are no longer written into optimizer_args, and the warning shown when `use_schedulefree` is off now mentions the upstream cosine-schedule suggestion. Note that the library default of `split_groups_mean` flipped from True to False in 2.0: after upgrading, multi-parameter-group training gives each group its own D (previously groups shared the mean); re-enable it in the UI to restore the old behavior.

### Improvements and Fixes

- requirements.txt is now the single dependency manifest for the whole project; the dev and musubi-krea2 side manifests are removed. The launcher installs in two steps (CUDA torch first, then the main manifest in one pass) and no longer reads requirements files from vendor, eliminating a duplicate transformers download. The test suite runs on the standard library alone.
- LoRA-RITE now uses the official implementation from pytorch_optimizer 3.10.1, which added LoRARite in that release; the vendored lora_rite package is removed. Parameters and defaults match item for item, and same-seed same-gradient comparisons agree bit for bit.
- Fixed the Lion optimizer parameter whitelist: removed `use_triton` and `decoupled_weight_decay`, which were written against the lion-pytorch API but never actually read, and replaced them with `weight_decouple` and `fixed_decay`, which pytorch_optimizer.Lion does use. Hand-typed legacy keys now fail with an explicit unsupported-argument error instead of being silently ignored.
- Removed the EmoSens weight_decay fallback warning: the fallback value matches the UI and upstream defaults and does not change training behavior.

### Documentation

- Rewrote the bilingual Prodigy Plus Schedule-Free chapter covering D estimation and weight averaging, how to read the `lr/d*lr` curve, and the experimental and advanced options (`use_grams`, `use_adopt`, `use_focus`, `beta3`, `stochastic_rounding`). Refined Prodigy parameter hints and added a dedicated hint for the ProdigyPlus eps field.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.18.4...v2.19.0)

## v2.18.4 - 2026-09-15

This release updates EmoSens from upstream, improves its settings, and refines interface animations and dialog interactions.

### Improvements and Fixes

- Copied EmoSens v3.9.3 unchanged from upstream, including its revised automatic learning-rate ceiling.
- Added switches to show convergence hints and enable shadow weights. The stop-signal threshold now accepts values above 1, or 0 to disable triggering.
- Fixed an explicitly entered EmoSens learning rate of `1e-4` being replaced with a recommended value.
- Unified interface animation styles and improved dialog accessibility.

### Documentation

- Expanded the bilingual EmoSens guide to explain settings, limitations, and how to resume training, with clearer form hints.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.18.3...v2.18.4)

## v2.18.3 - 2026-09-13

This release fixes disconnect errors caused by the server cache policy and standardizes the TensorBoard log directory layout.

### Improvements and Fixes

- Moved cache-policy handling directly onto ASGI response headers so normal client disconnects are no longer misreported as missing-response errors.
- Explicitly configured the TensorBoard log directory for managed training and added a startup hook that keeps event-file paths consistent, allowing the training monitor to discover logs reliably.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.18.2...v2.18.3)

## v2.18.2 - 2026-09-13

This release improves hardware and diagnostic information in the training monitor and expands the LoRA-Muon optimizer documentation.

### Improvements and Fixes

- The resource bar now shows complete CPU and GPU names and refreshes correctly when hardware information changes.
- Refined training-diagnostic wording and metric descriptions to present window statistics as trend references rather than conclusions about generated-image quality.

### Documentation

- Reworked the bilingual LoRA-Muon guide with its differences from Muon, update mechanics, parameter ranges, learning-rate calibration, network settings, and compatibility limits.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.18.1...v2.18.2)

## v2.18.1 - 2026-09-13

This release fixes training-monitor state and log synchronization issues and improves monitor interactions.

### Improvements and Fixes

- Added an incremental log index to improve pagination, search, and tail reads for large training logs, while fixing realtime log synchronization and progress-line normalization.
- Fixed monitor state updates after reconnects, training completion, and missing telemetry so stale or invalid values are not retained.
- Corrected checkpoint-loss matching and fallback behavior, with explicit loss-source and approximate-match metadata.
- Improved log, artifact, and interaction rendering in the monitor, split out the log module, and added frontend and backend regression coverage.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.18.0...v2.18.1)

## v2.18.0 - 2026-09-12

This release improves the timestep distribution preview and monitor lifecycle, and reorganizes the test and development-tool structure.

### Improvements and Fixes

- Fixed timestep distribution curves and sampling statistics, and clarified the learning-rate parameter-group ranges.
- Fixed compatibility validation for integer optimizer parameters and LoRA-RITE networks, and refined realtime monitoring logic.
- Added frontend regression coverage for monitor lifecycle behavior and improved the organization of frontend and backend test entry points.

### Tools and Project Structure

- Organized tests by application, environment, monitoring, tag editor, and training domains.
- Organized development tools and added usage notes for the test and tool directories.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.17.0...v2.18.0)

## v2.17.0 - 2026-09-10

This release adds the SOAP optimizer and shows optimizer parameters under their real names in the training form.

### Added

- Added the SOAP optimizer (`pytorch_optimizer.SOAP`): it estimates a set of rotated axes from gradient statistics, then runs Adam-style adaptive updates inside that basis. Available for both Anima and SDXL training, with six controls: max preconditioned dimension, preconditioner refresh interval, preconditioner moving average, update-magnitude normalization, bias correction, and 1-D preconditioning.
- SOAP defaults are tuned for Anima's matrix shapes: the max preconditioned dimension is `256` (the library default of `10000` would build huge statistics for the 8192 and 2048 axes; at the default, compact LoKr factors are preconditioned on both sides while plain LoRA keeps only its rank axis), and the Anima learning-rate start is `2e-5`, keeping the AdamW scale.

### Improvements and Fixes

- Optimizer parameters now display their real names in the form (such as `clip_threshold`, `kahan_sum`, and `momentum`), matching the documentation, training logs, and config files. Internal form keys, saved configs, and drafts are unaffected.
- Fixed Muon's `muon_*` parameters appearing as top-level keys in the TOML preview, with a regression test asserting that every merged registry field is skipped by the preview.

### Documentation

- Added a SOAP section to the optimizer guide: what the name means, how the update works, the learning-rate starting point, the memory cost of the max preconditioned dimension, and how external gradient clipping applies to SOAP.

### Validation

- Backend tests pass (482 passed, 1,860 subtests passed); SOAP passes a real sd-scripts optimizer-factory smoke run (instantiated with two update steps, the first only building preconditioner state); form rendering and TOML export checked in the browser.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.16.0...v2.17.0)

## v2.16.0 - 2026-09-09

This release makes the matrix preview reflect actual network construction, adds saved-weight size estimates, and improves interaction and documentation for all three pre-training previews.

### Added

- The Anima matrix preview now uses training network constructors with fake tensors to inspect saved matrices, per-module parameter counts, effective rank / alpha, and scaling. Switch between attention, MLP, and other modules, with repeated layers grouped together.
- Added whole-adapter parameter totals and weight-file estimates that update with the algorithm, training scope, and save precision. Estimates include saved tensors and the safetensors index without loading base-model weights or starting training.

### Improvements and Fixes

- Unified information groups and themed menus across matrix, timestep, and learning-rate previews, with clearer Chinese and English chart labels and descriptions.
- The learning-rate preview shows the selected component's effective rate, value source, and warmup steps, with DiT / text-encoder selection. Fixed arrow-key readouts failing to advance for short training runs.
- Fixed lost keyboard focus after switching matrix modules, ineffective disabling of `decompose_both`, and duplicate logging from preview worker processes.
- Removed unused preview state, fields, and duplicate styles.

### Documentation

- Recaptured Chinese and English screenshots of all three previews in the ComfyUI theme and updated both READMEs plus timestep and optimizer guides.
- Added a matrix structure and file-size guide covering module shapes, parameter counts, estimation methods, and limitations.
- Replaced the embedded timestep documentation widget with a static illustration, removing its renderer, event bindings, styles, and unused translations while retaining the interactive training-page preview.

### Validation

- Backend tests pass (475 passed, 1,764 subtests passed); illustrated guides in both languages pass browser checks.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.15.0...v2.16.0)

## v2.15.0 - 2026-09-08

This release adds learning-rate curve and matrix structure preview modals and unifies the shared modal shell, sizing, and typography of all three previews.

### Added

- Learning-rate curve preview: opens under the `lr_scheduler` field and draws warmup, decay, and restart curves from the sd-scripts scheduler formulas, with a hover readout for any step. It explains the case where the total step count is unknown and does not draw a misleading curve for optimizers that adjust their own learning rate.
- Matrix structure preview (Anima only): opens under the `network_module` field and at the bottom of the LyCORIS modal. It draws the LoRA / LoHa / LoKr weight decomposition for the current module and algorithm with parameter counts and scaling factors. Shapes and counts are transcribed from the vendor implementation; the factor decomposition was cross-checked against LyCORIS case by case, and the parameter counts match measured module instances.

### Improved

- Unified the modal shell for the LyCORIS, timestep, and learning-rate modals: open, close, and focus restore now share one implementation, sizing rules moved to viewport variables, and narrow-window fallbacks were added.
- All three preview modals are larger with bigger type (11px labels, 12–13px body) and no low-contrast opacity on parameter labels. Charts keep their design aspect ratio, and modal width is derived from viewport height so tall windows do not stretch charts and short windows do not scroll.
- The learning-rate hover readout is now a fixed-width single-line display that keeps the last value after the pointer leaves the chart.
- Fixed the timestep preview y-axis title overlapping the top tick and corrected polynomial decay, warmup, and restart boundary calculations.

### Documentation

- Added a “Pre-training Previews” section to the README covering the three modals with Chinese and English screenshots. The feature list, project structure, parameter guides, and program arguments table were refreshed, and redundant wording was trimmed.

### Tests

- The backend test suite passes (448 passed, 1,764 subtests passed).

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.14.0...v2.15.0)

## v2.14.0 - 2026-09-05

This release streamlines the LyCORIS algorithm selector and corrects normalization-layer copy and Anima modulation exclusions.

### Changed

- The LyCORIS algorithm selector now keeps only LoCon, LoHa, and LoKr; unsupported or unstable DyLoRA, GLoRA, Diag-OFT, Butterfly OFT, IA³, and Full fine-tuning options and their ineffective argument pass-throughs were removed.
- Corrected the LyCORIS `train_norm` copy to state that LayerNorm and GroupNorm are supported.
- Unified the Anima default-scope exclusion rule around `_modulation`, covering all modulation layers while preserving the AdaLN exemption switch behavior.

### Tests

- LyCORIS vendor-contract, training-contract, LoRA+, and realtime interaction regression tests pass (99 passed, 1,581 subtests passed).

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.13.0...v2.14.0)

## v2.13.0 - 2026-09-05

This release adds Anima training-scope switches to the LyCORIS panel and syncs the vendored LyCORIS subtree with upstream main.

### Added

- Added two nested switches, "Align with sd-scripts default" and "Train AdaLN modulation", shown only when the LyCORIS preset is attn-mlp; the second appears only after the first is enabled.
- The default scope matches the sd-scripts native behavior: only the attention and MLP of each Block are trained, while AdaLN modulation branches, embeddings, the output layer, and norm layers stay excluded. "Train AdaLN modulation" exempts the modulation branches back in, with the same semantics as the main-form AdaLN switch.
- Exclusions take effect through the upstream preset-file mechanism: the full built-in preset plus exclude_name is written to an anonymous preset file at launch, and network_args points preset at it. No vendor changes.

### Fixes

- Synced vendored LyCORIS with upstream main: preset-file exclude_name is now honored (upstream #288 fix) and both kohya/wrapper module walks match against full module paths; kernel dispatch is torch.compile-safe (#289); fixed DyLoRA gradient routing, the Full algorithm first-forward crash, and the LoKr conv bypass chain.
- Fixed duplicate exclude_name entries (user-written custom value plus the switch rule) silently overriding each other: they are now parsed and merged into a single entry.
- lycoris_kernel_backend is no longer written to exported TOML (it is a process-level environment variable forwarded at launch).
- Comment lines in the parameter preview no longer use italic.

### Tests

- LyCORIS vendor-contract, training-contract, train_adaln, and code-quality contract suites all pass (61 passed, 1,614 subtests); the scope switches were also verified end-to-end against a real Anima structure with the vendored create_network (280 modules by default, 448 with AdaLN exempted).

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.12.1...v2.13.0)


## v2.12.1 - 2026-09-04

This patch release corrects the LyCORIS LoKr parameter guidance and Full Matrix notes so factor, dim/rank, and Full Matrix are no longer conflated.

### Fixes

- Corrected the Chinese and English guidance for LoKr Full Matrix, factor, dim/rank, and alpha, clarifying that Full Matrix keeps the Kronecker structure and factor remains active.
- Removed misleading wording such as “the threshold is around 16” and “alpha equal to rank is suitable in every mode”; the guidance now explains that automatic switching depends on each layer's size and factor.
- Removed the frontend's static `network_dim >= 16` Full Matrix approximation to avoid incorrect warnings for Anima layers with different dimensions.

## v2.12.0 - 2026-09-04

This release expands LyCORIS training support with selectable kernel backends, LoRA+, and IA³ configuration, while improving the adaptive parameter panel, validation, and UI interactions.

### Added

- Added LyCORIS kernel backend selection (auto, Triton, TileLang, compile, and Torch), with preflight detection and fallback warnings when a requested backend is unavailable.
- Added LoRA+ support for LyCORIS, the IA³ algorithm with its dedicated preset, and a Full fine-tuning algorithm option.
- Added an adaptive LyCORIS configuration panel with algorithm-aware fields and validation for LoHa, LoKr, DyLoRA, GLoRA, OFT, IA³, and related modes.

### Improved

- Refined LoRA+ argument mapping, applicability, and auto-disable rules so unsupported LyCORIS algorithms do not silently receive ineffective settings.
- Improved LyCORIS parameter hierarchy, copy, icons, and alignment; added conditional guidance and constraints for conv, DoRA, OFT, and LoKr parameters.
- Synchronized the LyCORIS upstream kernel implementation and updated training adapters, configuration migration, and compatibility handling.

### Tests

- Added LyCORIS vendor-contract, LoRA+, and realtime training-state regression coverage; the project test suite passes (449 passed, 1,790 subtests passed).

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.11.1...v2.12.0)

## v2.11.1 - 2026-09-03

This release fixes training-state and dashboard lifecycle issues — training state now comes from a single serial polling source — and stops automatic recommendations from overwriting manual input. It also refines LoRA-Muon documentation and UI copy, and renders LyCORIS parameters without subgroup boxes.

### Fixes

- Fixed training task state and dashboard lifecycle: unified the completed, failed, and stopped state machines; finished tasks no longer pollute the live dashboard or emit duplicate terminal events; starting a new run clears stale monitoring data and switches the live-task subscription.
- Training state now comes from a single serial polling source: lifecycle state is supplied solely by a 1.5-second serial HTTP poll and drawn by a single writer, with the sidebar and dashboard updating in sync; WebSocket keeps only streaming data (progress, logs, metrics, artifacts, and hardware). A successful stop request reconciles immediately, and tasks waiting to start also show the stop button; detail refresh no longer depends on WebSocket liveness, so it works over weak tunnels.
- Fixed automatic values overwriting manual configuration: LoRA-Muon no longer rewrites `network_dim` and `network_alpha`; AdaFactor and split_attn recommendations apply only while the fields stay at their defaults.
- Fixed the TensorBoard proxy emitting unhandled exceptions when the browser refreshes, switches pages, or the link drops; client disconnects are now marked with HTTP 499.
- LyCORIS parameters no longer render inside a subgroup box; each parameter renders in order at its own level.

### LoRA-Muon copy and recommendations

- The learning-rate documentation is now layered into usage, reasoning, and theory, covering whitening, the matrix-sign mechanism, and the effect of raising or lowering values; parameter copy is de-jargoned, with a difference table against Muon and paper references.
- The learning-rate field carries a dedicated LoRA-Muon hint in two sentences: the update scale differs from AdamW so values cannot be copied directly, and the Anima engineering starting point is 0.02; stray parentheses removed from labels and descriptions.
- Removed the recommendation to automatically lower `inv_sqrt_steps` to 5 on Anima; it returns to the code and paper default of 7.

### Tests

- Removed 47 low-value test cases (one-off refactor checks, animation timing details, source-string pins); the remaining suite passes with regression coverage unchanged.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.11.0...v2.11.1)

## v2.11.0 - 2026-09-01

This release adds the LoRA-Muon optimizer together with its parameter controls, UI hints, defaults, and training documentation.

LoRA-Muon is currently an experimental test optimizer for Anima LoRA training. Numerical stability, convergence, and speed may vary across models, ranks, hardware, and training settings. Future releases may change the algorithm, parameter names, defaults, configuration format, or training behavior, including breaking changes. Pin the version and keep the training configuration for important runs.

### LoRA-Muon

- Added `vendor.lora_muon.LoRA_Muon`; its options are passed through `optimizer_args`.
- Handles paired LoRA `down/up` factors with Gram whitening, matrix-sign updates, and the Conv LoRA parameter shapes used by Anima.
- Added momentum, matrix-sign iteration, Gram inverse-root iteration, numerical guard, and gauge-rebalance controls.
- The Anima engineering starting point is learning rate `0.02`. LoRA-Muon uses a different LR scale from AdamW, so AdamW values such as `2e-5` or `1e-4` should not be copied directly.
- Test LoRA-Muon across multiple learning rates, for example from `2e-5`, `1e-4`, and `1e-3` up to `2e-2`. The paper's `0.1` is not a fixed Anima recommendation.
- `network_dim` and `network_alpha` do not need to be equal; the UI recommends starting from `16/16` when those fields have not been edited manually.
- Optimizer-specific hints are shown as additional orange text while the existing generic field hints remain visible; gauge controls appear when the gauge switch is enabled.
- Added parameter validation, legacy configuration-key migration, and dedicated LoRA-Muon tests.

### Measured resource and speed comparison

The following values come from the recorded Anima training run. Step time uses the full training-iteration ranges from the logs and excludes first-step initialization and steady-state-average timing.

| Optimizer | Full training iteration | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: |
| LoRA-Muon | about 1.0–1.1 s/step | 4715 MiB | 4872 MiB |
| AdamW | about 0.7–0.9 s/step | 4802 MiB | 4950 MiB |
| AdamW8bit | about 0.75–0.9 s/step | 4672 MiB | 4820 MiB |

Independent optimizer-state memory on the complete Anima LoRA shape set:

| rank | LoRA-Muon | AdamW | AdamW8bit |
| ---: | ---: | ---: | ---: |
| 16 | 87.5 MiB | 175 MiB | 45.5 MiB |
| 32 | 175 MiB | 350 MiB | 90.0 MiB |

Actual memory use and training speed vary with GPU, rank, batch size, resolution, caching, and preview generation. These values are reference measurements for the recorded test environment.

### LoRA-RITE metadata

- Unified the LoRA-RITE class name, registered selector, and metadata name as `LoRA_RITE`, and synchronized frontend mappings, config migration, and contract tests to avoid truncation in metadata viewers.

### Documentation and UI

- Added LoRA-Muon parameter descriptions, LR-scale guidance, and multi-LR testing guidance.
- Added Anima-specific notes on memory, compute cost, and `max_grad_norm`.
- Added a neutral LoRA-Muon feature description to the optimizer dropdown without expanding restrictive wording.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.10.0...v2.11.0)

## v2.10.0 - 2026-08-31

This release adds a ComfyUI theme (a recreation of its default dark interface) and refactors the theme system into one file per theme. It also fixes a config-serialization bug that blocked training from starting — paths containing a backslash-x sequence (e.g. D:\datasets\xyz) produced invalid TOML files — plus several theme-related UI issues.

### ComfyUI theme (new)

- New ComfyUI theme recreating its default dark interface: colors, sidebar, tabs, dialogs, and controls match ComfyUI v1.49.6, with the Inter font bundled.
- Page-switch and tab-panel animations follow ComfyUI's plain 150ms fade-in; the sidebar selection becomes a static flat fill, and the monitor/environment tab indicator slide speeds up to 200ms.
- The theme switcher shows the official ComfyUI "C" mark for the new theme.

### Fixes

- Fix invalid TOML config files when a path contains a backslash-x sequence (e.g. D:\datasets\xyz): the third-party TOML encoder collapsed every backslash in the path into one, so training failed at launch with a parse error. The backend now uses its own TOML writer across all five config write paths (training and dataset configs for Anima/SDXL/Krea 2); numeric-only directory names (e.g. "2024") are also no longer written as TOML integers.
- Fix native browser control popups (such as dropdown lists) not following the interface theme under the light/dark themes.
- Fix small dropdown arrow images tiling into a column of tiny triangles in places like the tag editor toolbar under the dark/ComfyUI themes.
- Fix numeric input fields rendering wider than the dropdowns in the same row; widths are now aligned.

### Refactoring

- The theme system is decoupled: each theme (light/dark/ComfyUI) lives in its own file, and presentational animations (route entry, dialog fade, etc.) move from the global stylesheet into the theme files, so adding or adjusting a theme no longer touches the global CSS.

## v2.9.5 - 2026-08-30

This release rounds out parameter visibility in the timestep distribution preview: the modal and the docs-page preview now show exactly the parameters that shape the current curve, filling in the previously hidden shaping inputs and dropping one card that duplicated the scope dropdown.

### Improvements

- The timestep distribution preview now conditionally shows the parameters that actually apply to the selected sampling mode: Sigmoid scale (sigmoid / shift / flux_shift), Flow Shift (shift / sigma), resolution-derived shift (flux_shift / krea2_shift), Logit mean & std (sigma + logit_normal), and Mode scale (sigma + mode). The preview inside the parameter docs mirrors the same set.
- Removed the parameter card that duplicated the "Preview range" dropdown above it (both in the modal and on the docs page).
- Parameter card values now wrap instead of being truncated with an ellipsis.

## v2.9.4 - 2026-08-30

This release unifies copy conventions across the project: console and API messages now follow one English-first bilingual format, and the frontend vocabulary gains missing keys while shedding historical dead keys. Also fixed: official base models being wrongly rejected, and a stale "terminated" state on the UI when a training run is restarted immediately after being stopped.

### Unified copy conventions

- Console and API messages now follow a single English-first bilingual format, closing historical gaps that were Chinese-only, English-only, or Chinese-first.
- The frontend vocabulary gains 2 missing keys (home tooltip, browse button), fixes 5 translations, and drops 89 zero-reference dead keys.
- Tag editor session expiry is now detected by error code instead of a fragile message-substring match.
- Per-image tagger progress lines now go to the log file only instead of flooding the console; task summary lines are kept.

### Fixes

- Fix official base models being wrongly rejected: the base-model type detection check is removed, so official weights pass validation again.
- Fix the UI falsely showing "terminated" when a training run is restarted immediately after being stopped, which required a manual page refresh to recover.

## v2.9.3 - 2026-08-29

This release adds a pre-flight consistency check for the text encoder (TE) disk cache: changes that never invalidate the cache on their own — edited captions, an adjusted caption dropout rate — are now detected before training starts, with a dialog offering a rebuild instead of silently training on stale caches. The same release runs a round of dead-code cleanup — 651 lines of dead CSS rules removed, an unreachable backend function dropped — unifies the dialog implementations, and polishes two parameter docs.

### TE cache staleness check (new)

- Before launching, the trainer compares the TE cache npz snapshot against the current configuration per engine (Anima/SDXL) and detects three problems: a caption dropout rate that differs from the snapshot, modified caption contents, and an everyN_epochs cache path that has gone silently invalid.
- When a problem is found, training does not start; a dialog lists the warnings one by one and offers one-click cache rebuild, with an explicit "continue with old cache" escape hatch for this launch.
- A new cache-cleanup endpoint backs both the in-dialog rebuild and manual cleanup.

### Unified dialogs

- The two confirm-dialog implementations are merged into one; the three remaining native alert/confirm calls (adapter conflict warning, run deletion, log clearing) are replaced, and Escape / overlay-click closing now behaves consistently.
- Dialog styles are restored to the original unified look.

### Dead code cleanup

- The stylesheets shed 651 lines: about 200 dead rules and 146 zero-reference class names, all leftovers from past redesigns of the old dashboard and the old tagger workspace, plus an orphaned `@keyframes`.
- The backend drops the unreachable get_total_images helper.
- The cleanup was verified several ways: a static retention check (zero used classes lost), an element-by-element style-equivalence comparison across nine page states (zero differences in 18 layout and color properties), and the full test suite (420 passing).

### Docs

- The AdaLN doc corrects the gating description and the diffusion-pipe comparison, and documents the modules trainable outside the blocks.
- The timestep doc now cites the official example parameters and carries polished bilingual copy and interface hints.

## v2.9.2 - 2026-08-27

This release unifies the timestep distribution preview in the parameter guide with the training-page dialog — the same two-column workspace — and realigns three contract tests that had gone stale as features evolved. The full test suite now passes.

### Preview alignment

- The docs-page timestep preview now uses the same two-column workspace as the training page: the left column holds the preview-range dropdown and six parameter readouts (sampling mode, sampling offset, median timestep, loss weighting, reference resolution, preview range), and the right column holds the analytical PDF chart with the shared hover inspector, median line, and zone-summary cards.
- When the current profile is Anima/Krea 2, the preview-range dropdown can switch between the overall training distribution and per-subset distributions, matching the training page; otherwise the Anima baseline example is shown.

### Contract test alignment

- The optimizer metadata contract is updated to the current 19-entry list and six mechanism groups (baseline/stable/fast/longrun/autolr/matrix); the Krea 2 menu grouping now asserts the current four groups.
- The Tagger editor divider contract now checks the current left/right panel drag implementation (`tagger-single-divider`, pointer plus left/right arrow keys).
- The full test suite passes with all 408 tests.

## v2.9.1 - 2026-08-26

This release fixes documentation and UI issues exposed by the timestep distribution preview rewrite. The parameter guide now reuses the trainer's actual analytical PDF chart, the chart renders correctly in the docs page and supports hover inspection, and the probability-density labels, inline math markup, localization, and layout stability are corrected.

### Timestep preview and documentation

- Reuse the same analytical PDF curve, loss-weight curve, and zone-summary renderer in the parameter documentation and the training preview.
- Fix the docs-page chart collapsing to zero width, and add the same hover inspection behavior used by the parameter preview.
- Replace the obsolete 32-bin/fixed-random-simulation description with the current deterministic 120-point analytical PDF implementation.
- Correct the probability-density terminology and replace unsupported `$f(t)$` inline math markup.
- Stabilize the density inspection bar so it does not jump while entering, moving across, or leaving the chart; add localized English and Chinese labels.

## v2.9.0 - 2026-08-26

The headline of this release is the new "Train AdaLN modulation layers" toggle on the parameter page. Anima's per-block modulation layers — which adjust feature scale, shift, and gating per noise level in real time — were previously excluded from LoRA by sd-scripts by default; they can now be included with one switch, and style datasets are worth an A/B comparison against the off version. The same release promotes the LoRA+ toggle to a peer control and bundles assorted improvements to AI tagging, the built-in file picker, and the backend core, with the project license changed to MIT.

### Training AdaLN modulation layers (new)

- Anima-only toggle covering networks.lora_anima / loha / lokr. sd-scripts applies a built-in exclusion regex `.*(_modulation|_norm|_embedder|final_layer).*` when creating the LoRA network, so the modulation layers do not train by default; enabling it injects include_patterns into network_args, adding the three per-block modulation branches (self-attention / cross-attention / MLP) back. A user-written include_patterns in the custom network arguments is merged into a single entry, visible in the TOML preview.
- The modulation layers steer the per-step global statistics of features (tone, contrast, channel energy): without them these stay as in the base model, and with them the LoRA can additionally reshape global properties. Analysis of the official turbo↔base weight delta shows this pathway changed significantly during distillation, yet no public side-by-side renders show that training style LoRAs with modulation helps — compare both variants with the same seed and keep whichever renders better.
- The modulation layers share the main network's rank and alpha, so both sides scale identically; a dedicated rank is deliberately not offered because upstream cannot set per-module alpha. The file grows by roughly half at the same rank.
- A bilingual "AdaLN Modulation Layers" documentation page is added and linked from the parameter page; the output loads in ComfyUI directly, with no conversion needed.

### LoRA+

- The LoRA+ toggle moves out of the network-module nesting and becomes a peer control, with the three ratio fields as its children.

### AI tagging

- New custom API mode with batch and single-image tabs: supports OpenAI Chat Completions, Responses, and Anthropic protocols, with provider presets and a model dropdown, configurable concurrency (1–8), and per-request error display. API keys are stored in browser local storage, never in backend configuration.

### File picker

- The built-in picker is rebuilt: larger dialog, subdirectory grouping, two-line rows (size and modified time), image and caption statistics for training directories, keyboard navigation, and name filtering with a live match count.
- Selections are written back as project-relative paths (./models/...); paths outside the directory stay absolute, and symlinks are not resolved.
- Per-Monitor V2 DPI awareness on Windows fixes blurry dialogs on high-DPI screens; on headless Linux (such as AutoDL) the local picker button is hidden and only the built-in browser remains.

### Other

- Backend and tagger stack refactored: model identification now matches safetensors header keys exactly, dependency checks use packaging version comparison, tagging image preprocessing is a pure-PIL implementation, and batch tagging skips unnecessary decoding; behavior is unchanged, with better performance and stability.
- The project license is changed to MIT.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.8.0...v2.9.0)

## v2.8.0 - 2026-08-22

This release reworks the environment management page: the whole page becomes a panel-style flow layout — large row titles with status and version on one line, the secondary description on its own line below — and the table-header look is gone. Environment and Models now switch via in-page tabs with a sliding indicator and fade-in animation; component rows and model groups are collapsed by default, with new "Expand all / Collapse all" actions at the top. Divider lines no longer cut through an expanded row unit. The Models tab gains an "Additional Models" download group, which already includes Any Anima (for LoRA training) v1.0.2.

### Environment page

- The top summary consolidates state and progress: a three-state banner (running normally / needs attention / checking) plus plain-text counters — acceleration x/3 · training core x/3 · models x/y — and a persistent "Refresh all" button.
- Environment and Models become in-page tabs: a sliding indicator follows the active tab (same technique as the monitor), panels fade in on switch, and the choice is remembered locally.
- Component rows (Flash Attention, xformers, Triton, sd-scripts, LyCORIS, musubi-tuner) use the flow layout: a first line with name + status + version, a second line with the secondary description, and a last line with the main action and a "Details" text link; table column headers are gone, and the expand state is shown by an inline caret.
- Everything is collapsed by default, except rows busy with an install or download, which auto-open to show progress. "Expand all / Collapse all" applies to the rows and model groups of the current tab, and clicking the same state again no longer replays the animation.
- Divider lines fixed: a row's header and expanded body are now one unit (no line between them), while individual rows keep a subtle divider between each other.

### Models

- A new "Additional Models" group downloads from the ame-la/train_use_models repository, shipping with Any Anima (for LoRA training) v1.0.2 (an Anima base model), with a link to the original page on each file row.
- Groups and files use the same two-line flow: filename + size + status + action on the first line, description + source + local path on the second; group headers show an x/y download count plus total size.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.7.0...v2.8.0)

## v2.7.0 - 2026-08-22

This release adds four optimizers for Anima LoRA training — Adan, AdEMAMix (with an 8-bit variant), and LoRA-RITE, which is purpose-built for the LoRA structure — with all their dedicated parameters wired into the training form and defaults tuned for LoRA work. The optimizer dropdown is regrouped and every option gains a one-line description.

### New optimizers

- Adan: tracks consecutive-gradient differences on top of Adam's moments for a lookahead update, with an optional decoupled weight-decay toggle; default LR 1e-5 (half the AdamW baseline), and the description explains how its effective step relates to AdamW at the same LR.
- AdEMAMix and AdEMAMix8bit: dual-timescale gradient memory — fast (β1=0.9) and slow (β3=0.9999); mixing strength alpha and both ramp-step fields are directly editable, auto-filled from the estimated total steps when left empty.
- LoRA-RITE: removes update differences between equivalent reparameterizations of the same LoRA; ships its own clipping measured on unmagnified gradients (the global clipping threshold locks to 0 in this case), and its eps uses root-epsilon semantics with a dedicated hint. Anima LoRA only, standard LoRA structure only, incompatible with LoRA+ — marked in both the UI and the docs.
- All four passed real-training smoke runs (4 images, 40 steps); LoRA-RITE's metadata name is written as LoRARITE so metadata viewers don't truncate it at the hyphen.

### Optimizer dropdown

- Options are regrouped into six characteristic-based groups: AdamW and storage variants, built-in stabilization, lookahead-difference and sign updates, dual-timescale gradient memory, internal LR estimation and scheduling, and matrix-structure updates; empty groups are hidden automatically.
- Every option gets a one-line description of its characteristics (update mechanism, memory footprint, LR semantics) — facts only, no recommendations.

### Docs

- The optimizer guide gains parameter sections for Adan, AdEMAMix, and LoRA-RITE plus a gradient-clipping section; the LR auto-start table now covers the three new optimizers, and the LoRA+ section notes LoRA-RITE's incompatibility.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.6.0...v2.7.0)

## v2.6.0 - 2026-08-16

This release upgrades the Tagger and the tag editor: the single-image mode gets a reworked layout plus a new "unload model after task" switch, and the tag editor fixes the full-folder fetch crash while gaining a complete keyboard workflow.

### Tagger single-image mode

- The right column now scrolls as a whole instead of each category scrolling inside; categories lose the card look and keep a fixed order, the total-tag block drops its fixed-height frame, and the left column layout no longer truncates.
- Collapse/expand for model settings, output options, and categories now animates.
- The CL model-tag switch in single-image mode is now a real toggle, fixing "add model tag" not taking effect in that mode.
- Both modes gain an "unload model after task" switch: the model is released from VRAM when inference finishes; leave it off to keep the model resident for faster consecutive runs.
- The category-threshold grid no longer overflows in narrow windows (the stepper was pushed out of its border), and the single-image WD threshold becomes a stepper, matching batch mode.

### Tag editor

- Fixed the TypeError from a missing URL parameter when fetching all images: select-all-of-filter, batch operations on filtered/all images, right-click global tag add/remove, and inline tag-cloud renaming all work again.
- Double-clicking a card now opens the full-size view; Enter focuses the add-tag box, ←/→ navigation scrolls the selected card into view, and Tab/Enter focus switching no longer hits hidden inputs.
- The route-leave guard now uses the same custom confirm dialog as the rest of the editor (Esc cancels / Enter confirms).
- Undo/redo/restore-backup get distinguishable icons; the tag cloud gains sort by frequency/name/length; a shortcut-help overlay joins the toolbar.
- Restoring a draft clears it so the prompt no longer repeats, and saving notes that the edit history was archived to the timeline.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.5.1...v2.6.0)

## v2.5.1 - 2026-08-15

This patch fixes the placement of weighting_scheme in the LoRA training form's timestep & weighting group: logit_mean/logit_std/mode_scale were rendered before it because of the frontend parent-key resolution rule (show_if arrays resolve to their last key), pushing weighting_scheme to the end of the group. The three fields now declare their layout parent explicitly, restoring the registry order; the Krea 2 profile gets the same fix. A regression test runs the real frontend ordering logic in node and pins the field order for both profiles.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.5.0...v2.5.1)

## v2.5.0 - 2026-08-15

This release redesigns the environment management page and fixes a batch of interface details: the page moves to a full-width three-section layout with incremental rendering so status is clear at a glance; sidebar interaction, the dashboard tab indicator, the outputs page, and other animation/layout issues are addressed.

### Environment page redesign

- Layout: the card wall becomes a full-width three-section layout (Hero overview + two-column runtimes + full-width models), replacing details cards with row-based components.
- Rendering: incremental per-section updates — progress refreshes only touch the affected section instead of rebuilding the DOM, so collapse animations, input focus, and log scrolling survive.
- Interaction: custom collapse reuses the height animation; busy/failed states auto-expand, and panel expand state is persisted.
- Semantics: statuses shrink to four states — green (ready) / red (real failure) / gray (not configured) / accent (in progress) — and all status lamps are removed; not-installed/not-downloaded items use neutral gray.
- Fixes: install/download failure reasons are no longer swallowed by silent refreshes, version links no longer trigger collapse by accident, and stale download progress no longer misreports failure; action buttons are consistently right-aligned and loading states merge into the Hero.
- Three new node unit tests cover default expand rules, failure-reason retention, and persistence migration.

### Fixes and polish

- Sidebar interaction: the active state drops the bold text and the left blue bar (the icon takes the accent color instead); hover/press backgrounds are gone, leaving the sliding pill as the only highlight; pressing now scales the whole item for a tactile feel, eliminating text flicker.
- Fixed animation/layout issues including Tagger dropdown misplacement/clipping (enter-animation fill changed from both to backwards), content-width jumps from scrollbars when switching dashboard tabs, and the gap bleeding through the sticky header in the outputs panel.
- Dashboard tab indicator: the run-detail response now includes output_count, so the badge is there on first paint and button widths stop changing late; the indicator now tracks button sizes via ResizeObserver and repositions smoothly when badges appear, digit counts change, or the language switches.
- The outputs page no longer flashes on first entry (the loading placeholder skips the enter animation, and the real file list fades in on first render), and leaving history now clears the badge counter.
- The quick-nav rail no longer flashes mid-page on the training page: it is teleported to body, fully out of the route animation ancestors.
- Fixed factual errors in training form help text (vae_disable_cache speed direction, Krea 2 gradient-checkpoint CPU offload being a no-op, conv_dim/conv_alpha empty behavior, Prodigy scheduler exceptions, etc.), added missing field descriptions such as prodigy_d_coef and debiased_estimation_loss, removed dead keys, and synced the Chinese/English copy.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.4.0...v2.5.0)

## v2.4.0 - 2026-08-15

This release focuses on interface motion and navigation: page switches, tab switches, and sidebar navigation all get smooth, layered animations; the training dashboard tabs become persistent panels, so switching no longer rebuilds content and scroll/expand state is preserved.

### Motion and navigation

- Route switching is now "old page fades out quickly → new page content cascades in top to bottom", scoped to the main content area only — the sidebar and top bar no longer move with it. The system "reduce motion" preference is respected throughout.
- The sidebar gains a sliding highlight indicator: the moment a nav item is clicked, the highlight glides over — click feedback no longer waits for the page to mount.
- The four training dashboard tabs (Overview / Logs / Samples / Outputs) are now persistent panels: switching only toggles visibility, so incremental log rendering, sample scroll position, and output-file expand state survive round trips. The tab bar gets a sliding indicator, panel content cascades in top to bottom, and leaving the Samples tab cancels the background media-loading queue.
- The Tagger batch/single mode switch gets a layered enter animation, and its mode tabs now share the dashboard tab styling with the same sliding indicator; the tag editor's sidebar tabs get a fade-in transition.
- The LoRA training page's quick section nav is now built ahead of the heavy form render (it only depends on the train type), so it appears immediately on page entry instead of waiting for the form to mount.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.3.8...v2.4.0)

## v2.3.8 - 2026-08-15

This patch release focuses on code hygiene and reliability: duplicated backend implementations are consolidated, confirmed dead code is removed, autosave no longer depends implicitly on the launch directory, and mutable default arguments are eliminated; three parameter docs also get factual corrections and polished bilingual wording.

### Refactoring and cleanup

- The Automagic field mapping table now lives in optimizer_contracts, giving adapter and validation a single source of truth; tageditor routes and core share extracted helpers, and monitor centralizes TensorBoard scalar labels and progress-bar kwargs.
- Removed confirmed dead code (zero-call frontend methods, the legacy config.js compatibility branch, and backend aliases such as python_bin and _MUSUBI_RUNTIME_PACKAGES); the training route's five JSON-parse snippets converge into a shared _read_json_object, and monitor progress fields and result.json reading are unified.
- autosave now resolves its output directory from constants.AUTOSAVE_DIR instead of implicitly depending on the launch directory; postprocess_tags replaces its mutable default argument with None plus in-function normalization; removed 13 placeholder-less f-strings.
- New frontend/js/utils.js centralizes cross-module helpers (esc / tMonitor / training-group mapping); test factories move to tests/helpers.py; the bare config rule in .gitignore becomes an allowlist.

### Documentation

- Corrected factual errors in the lora-plus, optimizers, and timesteps parameter docs (Krea 2 support, the LoRA+ compatibility list, Muon applicability, the percentile_clipping parameter name, musubi-tuner source paths, etc.), removed translationese, and polished the bilingual wording.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.3.7...v2.3.8)

## v2.3.7 - 2026-08-13

This patch release focuses on frontend performance and polish: static assets are now gzip-compressed with versioned caching, so startup and page-refresh transfer drop dramatically; the stale release badge on the home page and a corrupted README command path are fixed.

### Performance and transfer

- gzip compression for all static assets and API responses: first-load transfer drops from ~1.3 MB to ~280 KB (biggest win on LAN or slow links).
- Versioned assets (?v=) now use one-year immutable caching while unversioned files keep revalidation; a page refresh drops from 21 static requests to 1 (index.html only).
- /api/fields answers 304 with an ETag when unchanged, avoiding an ~88 KB re-download on every load.
- i18n now blocks on the active locale only (~96 KB); the other locale preloads in the background, and language switching behaves exactly as before.
- Weak-network mode (serialized thumbnail loading) now defaults adaptively: parallel loading on local/LAN connections, auto-enabled on 2g/3g/save-data, always switchable manually.
- Lazy-loaded pandas/numpy/cv2 cut GUI cold start by ~31%.

### Fixes and cleanup

- The home-page Release badge now shows the real backend version (previously the stale v1.3.3).
- `<html lang>` is synced with the startup language for correct screen-reader and translation behavior.
- Fixed corrupted venv command paths in the README (control-character pollution made the Windows commands un-copyable).
- Fixed a typo and added test-dependency and Linux command docs in the README.
- Removed confirmed dead code (unused functions, imports, constants, and Chart.js static files).

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.3.6...v2.3.7)

## v2.3.6 - 2026-08-12

This patch release replaces the legacy preset manager with portable training YAML files and refines the training-form hierarchy, parameter preview, and monitoring details so saved configurations restore the behavior users actually trained with.

### Training configuration YAML

- Added versioned training YAML download, import, and automatic per-run saving. Documents preserve all active form values, conditional parameters, and preview settings so older configurations do not silently adopt newer application defaults.
- Training history now prefers `training.yaml` when restoring the complete form while retaining compatibility with legacy flat TOML imports.
- Removed derivable `engine_id` and `adapter_id` metadata from user-facing YAML. Internal run records still retain core information for scheduling and diagnostics.
- Removed the legacy training-preset UI, API, and local state in favor of a single download-and-import file workflow.

### Form and parameter preview

- Simplified duplicate form containers, explanatory UI, and obsolete interactions while keeping conditional fields stably ordered and clearly indented by dependency.
- Moved the optimizer selector before learning-rate and scheduler controls while keeping optimizer-specific parameters below the shared controls.
- The sidebar TOML preview continues to reflect the actual runtime arguments and now de-emphasizes application defaults that must still be passed explicitly. Copied TOML remains unchanged.

### Fixes and cleanup

- Fixed the timestep-distribution chart in parameter documentation and aligned training-monitor log counts and progress-state updates.
- Simplified environment-loading messages and removed stale frontend calls, duplicate constants, and unused styles left by preset removal.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.3.5...v2.3.6)

## v2.3.5 - 2026-08-10

This release adds native PyTorch Muon support for Anima LoRA and completes the path from UI configuration and validation through sd-scripts startup and CUDA updates. It also unifies image previews across training artifacts, Tagger, and Tag Editor.

### Muon optimizer

- Added native `torch.optim.Muon` to the Anima LoRA optimizer menu while keeping it hidden for SDXL. sd-scripts uses the native `Muon` selector directly without an additional wrapper.
- Added controls for learning-rate scaling, momentum, Nesterov momentum, Newton-Schulz iteration count and coefficients, `eps`, and weight decay. The product default uses `match_rms_adamw`, with `2e-5` as the Anima learning-rate starting point.
- Explicitly passes the product default `weight_decay=0` to sd-scripts, overriding PyTorch Muon's library default of `0.1` so the UI and actual training configuration stay aligned.
- Added parameter-domain, Anima-only visibility, frontend filtering, and configuration-adaptation coverage. The generated argument set creates native Muon through sd-scripts and completes a CUDA `backward()` and `step()` update.
- Expanded the English and Chinese optimizer guides with Muon versus AdamW behavior, parameter effects, compute costs, comparison guidance, and a layout that remains readable in narrow documentation panes.

### Image previews

- Added a unified image-preview API that generates WebP thumbnails, previews, and inspection images for datasets, training artifacts, and Tagger while preserving direct access to originals.
- Added a large-image lightbox, zoom and pan, and open-original actions to Tag Editor, and removed legacy image routes and duplicate cache implementations.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.3.4...v2.3.5)

## v2.3.4 - 2026-08-09

This patch release fixes training state not appearing immediately on the training page, Dashboard, and sidebar after a task is created successfully.

### Training state synchronization

- Update the shared training state and task identifiers as soon as the start request succeeds, without waiting for the next WebSocket event.
- Fetch a fresh realtime snapshot to reconcile backend task state, so a new task appears without a page refresh when using SSH port forwarding, a proxy, or a delayed network connection.
- Prevent an older in-flight snapshot from masking the newly created task and add frontend regression coverage for state updates and the snapshot race.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.3.3...v2.3.4)

## v2.3.3 - 2026-08-08

This patch release aligns layout and interaction patterns across the trainer, improves the Tagger single-image review workflow, and fixes details in startup output, training monitoring, and Tag Editor navigation.

### Startup and UI consistency

- Improved Windows and Linux startup progress and ready output. Service, TensorBoard, and log paths now wrap naturally in narrow consoles instead of being constrained by persistent panel borders.
- Aligned page shells, toolbar heights, controls, typography, and scrolling across Dashboard, Tagger, and Settings, reducing pixel shifts and visual discontinuity when switching views.
- Fixed the localized “Running” state in training history and standardized the Chinese training-summary term for Epoch as “轮次”.
- Fixed the top loading indicator remaining active when Tag Editor opens without a selected dataset directory.

### Tagger single-image workspace

- Added wheel zoom, drag-to-pan, and double-click or toolbar reset to fit the preview; removed the ineffective preview-background toggle.
- Made the Total Tags area vertically resizable with pointer and keyboard controls, constrained by the available space in the left pane.
- Made the confidence-category arrow, name, and count region a full-width expand/collapse control while keeping visibility and copy actions independent.

### Timestep settings and documentation

- Moved the per-subset sampling-offset editor after `weighting_scheme` and its conditional fields, with a direct link to the relevant guide section.
- Clarified that subset offsets work only with `sigmoid`, `shift`, and `flux_shift`; under `sigma`, `logit_normal` and `mode` change the shared base distribution rather than an individual subset offset.
- Updated the English and Chinese timestep guides, field hints, and regression coverage accordingly.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.3.2...v2.3.3)

## v2.3.2 - 2026-08-08

This patch release fixes training-monitor log and preview behavior and refines the layout of SDXL training-objective settings.

### Training monitor

- Preview samples now prefer the generation timestamp, training progress, and prompt index encoded in trainer filenames. The latest sample and training order remain correct after copied or restored output folders change file modification times.
- Fixed invalid tail parameters on the initial full-log request and immediately clear stale loading state when the training task or log source changes.
- Switching between training order and latest-first on the Samples tab now reorders existing preview nodes in place instead of rebuilding the entire grid, avoiding flicker and transient broken images.
- Removed the duplicate “Latest sample” card from Overview and used the space to expand training diagnostics.

### SDXL parameter form

- Moved `zero_terminal_snr` beside `v_parameterization`. It remains visible only when v-parameterization is enabled, but is no longer rendered as an indented child field.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.3.1...v2.3.2)

## v2.3.1 - 2026-08-08

This patch release updates the timestep parameter guide with a new per-subset offset section and fixes wording and references.

### Parameter documentation

- Added a "Per-subset timestep offsets" section to the timestep guide (`docs/parameters/timesteps*.md`): numeric-prefix subset rules, the `subset_timestep_offsets` mapping and its `dataset.toml` conversion, the offset formula and the sampling modes where it is active, plus a recommended range and comparison tips.
- Updated the parameter activation matrix and common misconceptions, fixed wording in both languages, and pinned the evidence references to the reviewed revision (2026-08-08).

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.3.0...v2.3.1)

## v2.3.0 - 2026-08-07

This release focuses on a complete per-training-subset timestep sampling offset workflow, with direct visual comparison of the training regions before and after each offset. It also completes regularization dataset support and auditable training-step estimation.

### Per-subset timestep sampling offset

- Added a subset editor below the existing timestep controls so numeric-prefix training folders such as `10_face` and `3_full_body` can configure `timestep_sampling.offset` independently, with decimal keyboard input, steppers, undo, and reset actions.
- Training now generates a complete sd-scripts `dataset.toml` and passes it through `--dataset_config`; empty and zero values are omitted, stale subsets are rejected, and regularization subsets always remain unbiased.
- Expanded the timestep chart with baseline, overall training, and individual subset scopes, comparing distributions, median timestep movement, and low-, mid-, and high-noise region shares.
- Clarified that offset is applied to the normal sample before sigmoid: negative values favor low-noise detail, positive values favor high-noise structure, and the setting is active only for `sigmoid`, `shift`, and `flux_shift`.

### Datasets and training steps

- Added Anima regularization dataset controls for enabling regularization, selecting its directory, and setting prior loss weight, with training and regularization subsets distinguished in step estimates.
- Aligned step estimation with sd-scripts directory registration, bucketing, and ceiling rules, and exposed the complete calculation as verifiable steps.

### Upstream sync

- Updated vendored `sd-scripts` to `37a1cbb` (`v0.11.1-30-g37a1cbb`): added per-subset `timestep_sampling.offset` and the `--show_timesteps_offset` preview flag, updated IPEX libraries, and fixed typos.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.2.4...v2.3.0)

## v2.2.4 - 2026-08-05

This patch release improves the training parameter guides with FAQ sections, a unified evidence format, and consistent terminology.

### Parameter Documentation

- Added "Frequently asked questions" sections to the LoRA+ and optimizer guides, covering ratio selection, disabled combinations, and replaced recommended values.
- Unified the evidence format across all three guides with a fact-check date and pinned revision links; the timestep guide now has an "Evidence and references" section.
- Standardized terminology (checkpoint, seed, repeats) and fixed the corrupted Lion reference hash in the English guide.
- Added a "Training Parameter Guides" entry to both READMEs.

[Full changelog](https://github.com/amenorira/lora-scripts-anima/compare/v2.2.3...v2.2.4)

## v2.2.3 - 2026-08-03

This patch release restores more natural, practical timestep, LoRA+, and optimizer parameter guides while removing brittle tests that locked documentation wording, visual styling, and internal implementation details.

### Parameter Documentation

- Restored the practical bilingual timestep and LoRA+ guides while preserving links from training fields to their relevant sections.
- Restored the bilingual optimizer guide to its readable pre-rewrite version while retaining coverage of supported optimizers and settings.

### Test Maintenance

- Removed low-value assertions for fixed wording, source revisions, CSS layouts, and source-code string snapshots.
- Retained tests for documentation routes, registered field anchors, configuration generation, training adapters, and runtime behavior.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.2.2...v2.2.3)

## v2.2.2 - 2026-08-03

This patch release aligns LoRA form behavior across the UI, configuration adapter, and validator; it also updates bilingual guidance and built-in parameter documentation with reviewable pinned upstream sources.

### Parameter Contracts and Form

- Unified the effective Automagic3 default for a missing `max_lr` at `1e3` while preserving explicit values from existing presets and API requests.
- Corrected the behavior boundaries and linked guidance for LoRA+, AdaFactor, Prodigy-family optimizers, offload modes, scheduler cycles, and non-square resolution previews.
- Reworked shorthand wording, terminology casing, and redundant parentheticals in both locales so labels, hints, and lock reasons have distinct roles.

### Documentation and Sources

- Updated the timestep, LoRA+, and optimizer guides to distinguish upstream mechanisms, current-trainer behavior, and configuration values, with pinned revisions and a verification date.
- Corrected source attribution for Automagic3 and EmoSens: they are integrated upstream optimizers, while the current trainer supplies sd-scripts adapters, runtime connections, and compatibility constraints.

### Regression Protection

- Added automated coverage for Automagic3 defaults, LoRA+ restrictions, offload combinations, scheduler guidance, resolution previews, and pinned upstream links.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.2.1...v2.2.2)

## v2.2.1 - 2026-08-02

This patch release refactors the Tag Editor's data and session workflows and improves the desktop training dashboard when working with large sample, log, and output collections.

### Tag Editor

- Refactored the Tag Editor repository, session, snapshot, and timeline layers, consolidating frontend/backend state contracts and expanding regression coverage.
- Improved responsive image-grid cards so images and editing details remain stable and readable across desktop window widths.

### Training Dashboard

- Fixed sample cards overlapping across rows and hiding filenames, introduced a stable responsive gallery that preserves full images, and added training-order and latest-first modes.
- Removed exact overlap between HTTP snapshots and WebSocket replay, collapsed adjacent `tqdm` updates for the same step, and aligned visible rows across full-log, paginated, and live modes.
- Added output-file search, type filters, independent sorting for models and other files, visible-result selection, and batch actions, while improving table typography, row height, and narrow-window scrolling.
- Unified desktop typography across the four dashboard tabs, diagnostics, status badges, and supporting metrics, with complete Chinese and English UI copy.

### Regression Protection

- Added automated coverage for log overlap, same-step replacement, paginated totals, sample ordering, and output filtering and sorting.
- Verified regular and narrow desktop layouts in the browser, ensuring sample cards do not overlap, output tables scroll locally, and the page has no horizontal overflow.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.2.0...v2.2.1)

## v2.2.0 - 2026-08-01

This release unifies the desktop workspace and startup experience, expands optimizer metadata and Anima learning-rate coupling, and further refines the Tagger UI and training documentation.

### Desktop Workspace and Startup Experience

- Refactored application startup, logging initialization, and server output to present access URLs, runtime details, and startup state together, with clearer failure fallback.
- Unified desktop layouts and control sizing across training pages, Tagger, and shared UI, reducing duplicate styles and improving information density in narrow windows.
- Refined the Tagger single-image workspace, model configuration, and result presentation so category thresholds, character tags, and editing actions are easier to scan.

### Anima Learning-Rate Coupling and Compatibility

- Changed every `setIfDefault` rule to use explicit field provenance, preserving manual input, imports, presets, and legacy local drafts even when a value happens to equal a default.
- Persisted provenance per training route and profile; resetting one field re-enables its current dependency-aware recommendation, while a full reset restores all profile defaults.
- Derived Anima learning-rate placeholders directly from registry `autoValue` rules and removed the separately maintained frontend recommendation map.

### Optimizers and Training Configuration

- Added centralized optimizer metadata covering parameter defaults, applicability, and serialization contracts, while refining Anima optimizer learning-rate and scheduler defaults.
- Refactored Krea 2 configuration adaptation and training-field registration to reduce duplicated frontend/backend definitions and broaden regression coverage.
- Fixed preset-application undo and field-provenance restoration so automatic recommendations do not overwrite user configuration.

### Documentation

- Corrected the evidence boundaries for `cosine_with_restarts`, Anima rank/alpha, Schedule-Free warmup, and Lion weight decay, with upstream references pinned to revisions reviewed on 2026-07-31.
- Reduced repeated LR values so the optimizer guide's learning-rate table is the single detailed recommendation matrix.
- Fully refreshed the Chinese and English READMEs, parameter guides, and UI copy so training backends, installation flows, and runtime boundaries remain consistent.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.1.0...v2.2.0)

## v2.1.0 - 2026-07-30

This release redesigns the Tagger workflow and systematically refines training parameter copy, optimizer documentation, and advanced Krea 2 configuration.

### Tagger Workspace

- Rebuilt Tagger as a dedicated workspace for single-image inspection, batch processing, result editing, and caption-file output.
- Added WD EVA02 Large v3, WD ViT Large v3, CL Tagger v1.02, and Camie Tagger v2 with model-specific category thresholds and character-tag controls.
- Improved model selection, single-image layout, confidence results, and tag formatting, while fixing stale selection state and incorrect model names.
- Removed the local LLM tag-generation path that did not form a stable workflow, keeping the ONNX Tagger runtime boundary predictable.

### Training Parameters and Optimizers

- Audited visible SDXL, Anima, and Krea 2 fields, separating concise labels from defaults, applicability, coupling, and side-effect guidance.
- Corrected the semantics of Batch size, gradient accumulation, Dropout, timestep sampling, Loss weighting, CAME, AdaFactor, Schedule-Free, and ten learning-rate schedulers.
- Added bilingual optimizer parameter guides and completed StableAdamW support for weight decay, Kahan summation, and argument serialization.
- Added dropdown guidance for Krea 2 timestep, attention, and optimizer choices, and corrected Lion8bit, cache fingerprint, and RAW/Turbo DiT descriptions.

### Krea 2 FP8 and Compatibility

- Merged `fp8_base` and the non-independent `fp8_scaled` setting into one dynamic-scaling FP8 toggle while still emitting both musubi arguments when enabled.
- Continued accepting legacy `fp8_scaled` values in presets and API payloads, normalizing them from `fp8_base` during validation.
- Versioned the field-schema fallback asset so upgrades do not retain stale labels or omit newly added hints.

### Regression Coverage

- Added contracts for merged FP8 behavior, legacy payloads, scheduler descriptions, bilingual i18n, visible field titles, and field-asset cache invalidation.
- The full unit suite covers the Tagger workspace, multi-core training, field schemas, optimizer arguments, and Krea 2 configuration generation.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.0.1...v2.1.0)

## v2.0.1 - 2026-07-26

This patch release focuses on training-monitoring, optimizer coupling, dependency-download, and documentation-navigation issues found after v2.0.0.

### Training Logs and Live Monitoring

- Compacted terminal-width `tqdm` progress bars in web training logs to a stable width, preventing long blank regions and wrapped metrics.
- Unified learning-rate scientific notation across log parsing, TensorBoard increments, and frontend fallback paths, eliminating format changes such as `e-5` versus `e-05`.
- Suppressed routine `httpx` request logs from the TensorBoard reverse proxy so Rich's live progress row is not repeatedly frozen into the console history.

### Optimizer Configuration

- Fixed optimizer switches resetting linked fields such as `weight_decay`, `max_grad_norm`, `betas`, and `eps` to incorrect defaults.
- Changed the recommended `AdamWScheduleFree` learning rate for Anima and SDXL from the library-wide `0.0025` default to the more conservative LoRA-oriented value `3e-4`.
- Synchronized the frontend offline field fallback and optimizer contract tests while preserving user-entered learning rates.

### Installation and Documentation

- Shortened per-source Flash Attention connection timeouts, removed duplicate retries against the same source, and separated API and wheel proxies for more reliable fallback.
- Fixed documentation navigation highlighting that could jump from a short section to the following section too early while scrolling.
- Completed and aligned the bilingual v2.0.0 changelogs with full version history and language-switch links.

### Regression Coverage

- Added tests for optimizer-linked resets, Flash Attention fallback, training-log cleanup, live LR formatting, console logger levels, and documentation section tracking.

[Full changes](https://github.com/amenorira/lora-scripts-anima/compare/v2.0.0...v2.0.1)

## v2.0.0 - 2026-07-25

This is a training-architecture-level update. v2.0.0 introduces a multi-core training system, officially integrates Krea 2 RAW DiT LoRA, and upgrades the default training stack to PyTorch 2.10.0 + CUDA 13.0. Training configuration, cache preflight checks, environment management, parameter previews, and built-in documentation have also been systematically reorganized around multi-core workflows.

### Multi-Core Training Architecture

- Added an explicit training-core registry that isolates fields, parameter validation, command generation, and launch flows for each trainer.
- `sd-scripts` continues to handle SDXL and Anima, while `musubi-tuner` handles Krea 2 RAW DiT LoRA.
- LyCORIS remains available as an optional adapter core through `lycoris.kohya`.
- The frontend switches fields, presets, optimizers, and timestep options based on the active training type, preventing parameters from different cores from contaminating each other.
- TOML import and export, parameter previews, training preflight checks, and task monitoring all support core switching.

### Krea 2 RAW DiT LoRA

- Fully integrated Krea 2 models, VAE, the Qwen3-VL text encoder, and dataset TOML configuration.
- Added latent and text-encoder caching with pre-training checks that ensure caches are complete and still match the images, captions, and models.
- Automatically collect Krea 2 dataset caches, reducing manual maintenance of cache paths and intermediate files.
- Added training command generation, progress estimation, log monitoring, stopping, and interrupted-run recovery.
- Added Krea 2-specific optimizer, scheduler, timestep sampling, and network parameter options.
- Fixed Krea 2 parameter-preview highlighting, preset export, field naming, and custom-optimizer injection boundaries.

### Shared CUDA 13 Training Environment

- Upgraded the default training environment from PyTorch 2.10.0 + cu128 to PyTorch 2.10.0 + cu130.
- RTX 30, 40, and 50 series GPUs now use a unified CUDA 13.0 training stack.
- Existing cu128 `venv` environments migrate on the next launch, while new installations use cu130 directly.
- Installed xformers, FlashAttention, Triton, and bitsandbytes packages are rematched to the new environment.
- ONNX Runtime GPU moves to the CUDA 13-compatible version, with a fix for accidental removal caused by a stale dependency-version cache during the same launch.
- Machines without an NVIDIA GPU can still complete environment installation and run the GUI; only training requires an NVIDIA GPU.

### Krea 2 Runtime Management

- Krea 2 shares the project-root `venv` with the main application, replacing the separate core environment.
- `requirements-musubi-krea2.txt` converges the shared dependencies required by Krea 2.
- Normal startup performs only a fast metadata check. When versions are correct, it does not rerun pip, uninstall dependencies, or import the complete training stack.
- Full import verification still runs after dependency synchronization and before actual Krea 2 tasks.
- A legacy `venv/cores/musubi` is no longer read, written, or deleted automatically and can be removed manually after the new environment is confirmed working.

### Parameter Configuration and Previews

- Enhanced TOML and training-command previews so each form change can be located in the generated parameters.
- Improved multi-select menus, preset loading, core switching, and automatic cross-field value synchronization.
- Fixed inconsistent timestep sampling options between Anima and Krea 2.
- Added Anima and Krea 2 timestep distribution previews with histogram, density, cumulative-distribution, and signal-to-noise-ratio views.
- Improved LoRA+ parameter coupling, optimizer compatibility constraints, and interface guidance.

### Built-In Training Guides

- Added complete bilingual timestep guides covering common sampling methods, parameter meanings, distribution characteristics, and recommended use cases.
- Rewrote the LoRA+ guide with learning-rate ratios, optimizer compatibility, and configuration guidance.
- Added tables of contents, anchor navigation, formula layout, and contextual entry points from parameter controls.
- Improved desktop and narrow-screen layouts so long formulas, tables, and navigation remain readable in smaller windows.

### Startup and Environment Management

- Added immediate stage messages and dynamic progress to the Windows and Linux launchers.
- Simplified normal startup output while preserving diagnostic logs for installation and dependency issues.
- Changed the environment page to progressive loading to reduce the initial wait and perceived unresponsiveness.
- Optimized Krea 2 runtime probing so healthy environments do not repeat expensive checks on every launch.

### Upstream Synchronization

- Updated vendored `sd-scripts` to `6565877` (`v0.11.1-9-g6565877`).
- Added compatibility for Anima aesthetics weight keys and fixed dataset handling for custom caption separators and tags-only metadata.
- Updated vendored LyCORIS to `a72bb1b`, adding a weight-only FP8 bypass and matching for new model modules.
- Added a pinned `musubi-tuner` snapshot as the Krea 2 training core while keeping upstream sources inside the `vendor/` boundary.

### Upgrade Notes

- The first launch after upgrading may spend additional time migrating CUDA and PyTorch dependencies. Allow the launcher to finish.
- CUDA 13.0 requires NVIDIA driver R580 or newer.
- The project requires 64-bit Python 3.10 through 3.12; Python 3.12 is recommended.
- If the existing `venv` was created with Python 3.13 or 3.14, remove or rename only the project-local `venv`, then run the launcher again.
- Krea 2 requires both latent and Qwen3-VL text-encoder caches before training. The interface blocks launch when caches are missing or stale.

### Regression Protection

This release adds regression coverage for the multi-core architecture, Krea 2 configuration and caching, timestep previews, built-in documentation, launchers, the shared runtime, parameter contracts, and realtime state, covering the primary behavioral boundaries of this architecture upgrade.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.3.3...v2.0.0)

## v1.3.3 - 2026-07-19

Unified trainer realtime communication and improved slow remote connections while strengthening output discovery and the reliability and responsive behavior of the tag editor.

### Realtime Communication and Slow Connections

- Unified task state, training progress, log increments, and hardware data over the same-origin `/ws/realtime` endpoint, with backend instance identification, snapshot restoration, and reconnection.
- Clearly distinguished delayed realtime data from a disconnected backend, and cleared stale instance state after backend restarts to avoid presenting expired tasks and monitoring data as current.
- Enabled slow-connection compatibility by default: the complete sample list remains visible, thumbnails load through a low-priority single-request queue, and background image requests pause when realtime data is delayed.
- Added versioned cache URLs for previews and optimized the monitor-tab layout and history loading so image transfers do not compete with critical realtime information.

### Training Outputs and Tag Editor

- Added a bilingual `output_dir.txt` to every training run directory to record the actual locations of models, checkpoints, training state, and previews, with synchronized cleanup when history is deleted.
- Changed tag-editor text mode to update in-memory state immediately and record history with debouncing; pending edits are settled before saving, changing images, undoing, or leaving the page.
- Fixed empty-tag draft restoration, unsaved-change protection during recursive scans and reloads, and preservation of dirty state and drafts after partial save failures.
- Made batch operations target selected images by default, prioritized relative paths in file search and display, and fixed `Ctrl+F`, native input undo, and rename-button overlap with counters.
- Improved editor-panel width, image-preview height, toolbar wrapping, and narrow layouts at 1100px and 900px.

### Verification

- Added contract tests for realtime communication, weak-network loading, cross-directory outputs, and the tag editor.
- Verified the tag editor on desktop and narrow layouts with a dataset containing 12 images and 88 unique tags.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.3.2...v1.3.3)

## v1.3.2 - 2026-07-19

Completed a code-quality pass that strictly preserves existing behavior and API contracts, lowers maintenance costs, and adds regression protection for important compatibility behavior.

### Server Structure and Task Maintenance

- Split the previous monolithic API router into system, tagger, and environment modules while preserving the `backend.server.api.router` compatibility entry point, every `/api/*` path, and all request and response structures.
- Extracted shared TTL cleanup for three types of completed environment jobs while preserving install-log deletion callbacks and the existing 600-second cleanup timing.
- Extracted shared lazy ONNX Session creation for taggers while preserving Torch CUDA library loading, CUDA/CPU provider order, SessionOptions logging level, and exception propagation.

### Dead-Code Cleanup and Verification

- Removed frontend definitions overridden by final mixins, unused private members, unused local imports, and comment-only legacy code while preserving effective conditions and stop-training interactions.
- Added source-contract tests for API routes, task cleanup, ONNX helpers, and frontend mixins to lock down behavior-preserving boundaries.
- Passed all 93 unit tests, Python compilation checks, and configuration-fallback consistency checks.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.3.1...v1.3.2)

## v1.3.1 - 2026-07-18

Fixed Rich log colors lost when the v1.3.0 Windows launcher took ownership of GUI output, and moved the Python automatic-startup hook from the repository root into an internal tools directory.

### Console Colors and Exit Codes

- Stopped piping the GUI process through PowerShell `Out-Host`, allowing Rich to recognize the interactive terminal again and restore colored timestamps, levels, and messages.
- Stored the GUI exit code in independent launcher state, preserving normal exits, error returns, and automatic restart after ZIP repair returns code 23.
- Added real-PTY smoke verification and normal ZIP-repair entry tests for colored ANSI output, argument forwarding, and restart return codes.

### Internal Python Startup Hook

- Moved root-level `sitecustomize.py` into `tools/python_startup/` so new users are less likely to open an internal compatibility file accidentally.
- Made Windows and Linux launchers and training subprocesses inject the internal startup-hook directory consistently; direct backend-module execution also loads it explicitly.
- Preserved the bitsandbytes compatibility fix for Windows Chinese code pages and expanded automatic-loading and subprocess-encoding tests.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.3.0...v1.3.1)

## v1.3.0 - 2026-07-18

Redesigned first-run installation on Windows so users downloading the GitHub ZIP can prepare the environment automatically and safely convert the folder into a repository that supports future `git pull` updates.

### First-Run Installation on Windows

- Reduced `start.bat` to a Windows PowerShell 5.1-compatible entry point and moved environment detection, installation, repository repair, and GUI launch into the new PowerShell bootstrap.
- Automatically reused 64-bit Python 3.10-3.12; when no compatible interpreter is available, the bootstrap can install official Python 3.12.10 for the current user without replacing newer versions or changing the default interpreter.
- Preferred Git installation through winget, with fallback to a pinned official Git for Windows installer validated by SHA-256 and Authenticode signature.
- Added percentage, size, live speed, and ETA to downloads; silent installation and `venv` creation stages show activity and elapsed time, while pip and Git retain native progress output.
- Standardized English / Chinese installation messages and configured the current-user PATH, Git Bash Here, and required Explorer context-menu entries.

### ZIP Repository Repair and Data Protection

- Detected GitHub ZIP folders without `.git`, fetched complete `main` history and tags, and saved changed files, the remote commit, and a manifest to `bootstrap-backups/<timestamp>.zip` before aligning sources.
- Created a local `main` tracking `origin/main` after repair, set `pull.ff=only`, and restarted the launcher once; later updates remain an explicit user action through `git pull`.
- Excluded `venv`, models, caches, outputs, logs, Hugging Face data, and the entire user `config` directory from source alignment, without running `git clean` or hard-resetting user directories.
- Left valid repositories untouched; damaged repositories or repositories with an unverifiable origin receive a bilingual warning. Git installation or repair failure does not block the trainer from starting.

### Arguments, Linux, and Tests

- Kept core dependency installation enabled under `--quiet/-q` while skipping optional Git changes by default, and added `--setup-git` and `--skip-git-setup` for noninteractive or explicit behavior.
- Added bilingual Python, Git, and ZIP-download guidance to the Linux launcher without invoking distribution package managers or `sudo` automatically.
- Added Windows contract and temporary-remote integration tests covering Chinese and spaced paths, source backups, user-data protection, damaged repositories, download failures, and ordinary `git pull` after repair.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.2.0...v1.3.0)

## v1.2.0 - 2026-07-16

Added complete support for saving training artifacts outside the trainer directory, including other directories on the same drive and different drive letters. Each run can choose its own output directory while TensorBoard, previews, logs, and history monitoring remain stable.

### Custom Output Directories

- Write models, training checkpoints, and sample previews to the selected output directory while keeping configuration, terminal logs, TensorBoard data, training results, and task mappings inside the trainer.
- Allow every run to use a different output directory, with unified handling for same-drive, cross-directory, and cross-drive paths instead of relying on paths relative to the trainer.
- Validate directory availability and write permission before launch. The default directory adds no notice; custom directories show only one necessary status line and block launch when unavailable.

### Monitoring, History, and Compatibility

- Read external artifacts through task mappings in the monitor, preserving sample previews, file listings, downloads, and minimum-loss checkpoint detection.
- Read TensorBoard data from the trainer's internal log directory so historical curves remain available when tasks use different artifact directories or an external directory is temporarily unavailable.
- Automatically import compatible legacy cross-directory training records; deleting history removes only internal logs and monitoring data, never user training artifacts.
- Added task-path mappings and path-traversal validation to prevent invalid access through external paths.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.1.3...v1.2.0)

## v1.1.3 - 2026-07-16

Improved first-time Windows installation and startup by handling unsupported Python versions and Microsoft Store placeholders automatically, while reducing the chance that new users launch internal source files by mistake.

### Python Installation and Environment Selection

- Made the Windows launcher prefer a compatible project `venv`, then search for 64-bit Python 3.12, 3.11, and 3.10 in order while skipping Microsoft Store Python placeholders.
- When only Python 3.13/3.14 is installed, allow official Python 3.12 to be installed side by side for the current user without removing existing versions or changing the system default PATH.
- Validate the Python Software Foundation digital signature when downloading Python 3.12 automatically, stopping with a manual download URL when validation fails.
- Applied the same supported-version limits to the Linux launcher and added explicit recovery instructions for an incompatible existing `venv`.

### Launch Entry Points and Documentation

- Moved root-level `gui.py` into `backend/gui.py` and made launch scripts use the internal module consistently, reducing accidental launches that bypass environment preparation.
- Show an immediate, friendly error when an internal module is launched with an unsupported interpreter instead of attempting dependency repair and later failing on incompatible wheels.
- Updated Chinese and English prerequisite documentation for Python, Git, automatically installed PyTorch/CUDA, and the differences between Windows and Linux environment handling.
- Fixed overlap between the training-page scrollbar and the hit area of adjacent controls.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.1.2...v1.1.3)

## v1.1.2 - 2026-07-15

Improved visual hierarchy and interaction feedback in both themes, preserving neutral-gray surfaces while restoring clear, vivid text, group colors, and status colors.

### Themes and Visual Hierarchy

- Changed the dark theme to a more comfortable neutral-gray hierarchy and rebalanced brightness differences among the page background, sidebar, cards, inputs, and overlays.
- Kept gray concentrated in backgrounds and surfaces while restoring vivid body text, parameter groups, status messages, and code highlighting so the interface no longer appears uniformly muted.
- Fine-tuned surface hierarchy and borders in the light theme so both themes share the same information density and visual logic.

### Toggles and Notification Feedback

- Redesigned global toggles with improved dimensions, tracks, knobs, and state feedback, including hover, pressed, keyboard-focus, and disabled states with restrained motion.
- Changed notifications to neutral surfaces with colored icons, lightweight status fills, and low-contrast full borders, removing the left color stripe and large saturated status areas.
- Completed warning notifications with multiline wrapping, long-text handling, stacking, and narrow-screen layouts, and adjusted duration by error, warning, and normal-message severity.
- Replaced bouncing and scaling with short-distance fades while continuing to respect reduced-motion preferences.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.1.1...v1.1.2)

## v1.1.1 - 2026-07-13

Upgraded training monitoring into a dense professional console and fixed several interaction issues involving historical logs, output files, and realtime refreshes.

### Training Monitor Console

- Added a sticky task control bar, compact hardware metrics, responsive tabs, and a 12-column overview layout that concentrates status, progress, key metrics, and samples in the first viewport.
- Replaced the duplicate large Loss chart with rule-based training diagnostics showing trend changes, coefficient of variation, minimum observed Loss, decision rationale, and the exact statistical window.
- Added collapsed algorithm details and applicability boundaries that disclose data sources, window rules, and thresholds, and clarify that diagnostics do not determine image quality, overfitting, or the best checkpoint.
- Changed SSE updates to lightweight partial refreshes, preserved existing Loss data during reconnection, and redrew monitor content immediately after language changes.

### Logs, Samples, and Output Files

- Fixed incorrect log counts when opening history for the first time, the unavailable initial-screen "Top" button in full logs, and carriage-return log updates splitting into multiple lines.
- Preserved incremental log append, pagination, search, copy, download, and scroll position while reorganizing the sticky toolbar hierarchy.
- Changed sample previews to a non-cropping layout with progressive loading and keyboard lightbox navigation; output files now use an aligned table and batch-selection actions.
- Always highlight the minimum-Loss checkpoint, preferring the newer archive when Loss values are equal.

### Visual Design and Accessibility

- Standardized site panels to square corners and tightened buttons and inputs to subtle corners, removing unnecessary gradients, shadows, and highly saturated callouts from the monitor.
- Added standard tab semantics, keyboard navigation, focus styling, connection-status text, and reduced-motion support.
- Improved Chinese and English monitor copy, idle-state explanations, historical-data labels, and training-diagnostic descriptions.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.1.0...v1.1.1)

## v1.1.0 - 2026-07-13

Upgraded the desktop interface and interactions while preserving the existing layout and color-coded LoRA parameter groups, improving information density, state readability, and page responsiveness.

### Interface and State Redesign

- Unified borders, corner radii, and hierarchy across cards, forms, buttons, selects, and the sidebar, reducing excessive curves, shadows, and decoration for a more desktop-productivity-oriented interface.
- Preserved color identification for LoRA parameter groups and narrowed the selected sidebar marker to a short vertical line for quick location with restrained visual weight.
- Redesigned environment status, model entries, and download actions to reduce highly saturated state colors and correct content alignment.
- Simplified the log toolbar by removing the low-frequency "Go to line N" control and freeing horizontal space for search, pagination, and copy actions.
- Unified training-type and ordinary select interactions and indicator widths, and improved alignment of labels, values, and formulas in the training-step area.

### Page Transitions and Animation Performance

- Added lightweight page-transition progress so the first visit to the training page responds visually before mounting the heavier form.
- Cached the training-form DOM and Alpine state, pausing only polling when leaving and reusing the existing state when returning to avoid repeated initialization pauses.
- Batched conditional parameter visibility into a single FLIP layout transition with more natural nonlinear easing for showing, hiding, and repositioning surrounding fields.
- Added cleanup and fallbacks for background tabs, interrupted animations, rapid reverse transitions, and reduced-motion preferences to avoid stale animation state and wasted resources.
- Reduced persistent dropdown DOM and repeated window-size reads, lowering rendering and listener overhead on inactive views.

### Training Steps and Localization

- Changed the training-step estimation API to return structured error codes and parameters so the frontend can show readable messages in the active language.
- Added Chinese and English messages for dataset, resolution, GPU, bucketing, and image-reading errors instead of displaying mixed-language backend errors directly.
- Corrected the source of step-validation error text before training and added localized error-context and frontend-contract regression tests.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.0.2...v1.1.0)

## v1.0.2 - 2026-07-12

Updated training-step estimation and the interface so users can confirm the actual training scale before a run starts.

### Training-Step Calculation

- Added a training-step calculation area showing source image count, directory repeats, batch size, gradient accumulation, epochs, GPU count, and estimated total steps.
- Explained training samples, batches per epoch, optimizer steps per epoch, and final total steps through a readable step-by-step formula.
- Reused sd-scripts image scanning, bucketing, and ceiling rules so estimates match actual training.
- Recalculated automatically after changing the dataset directory or related training parameters, with a manual refresh action.
- Forced a fresh scan and validation before starting training to avoid stale dataset statistics.

### Interface Improvements

- Preserved the previous result during recalculation and fixed the calculation area's height so controls below it do not move vertically.
- Added theoretical effective-batch display to clarify the relationship among batch size, gradient accumulation, and multiple GPUs.
- Preserved the existing descriptions of gradient accumulation and gradient checkpointing so the independent parameters are not mistaken for automatic coupling.
- Added regression tests for backend calculation, comparison against sd-scripts bucketing, and frontend refresh behavior.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.0.1...v1.0.2)

## v1.0.1 - 2026-07-11

A stability and usability update focused on tag-editing efficiency for large datasets and training-monitor state management.

### Tag Editor Improvements

- Combined image listing and tag-frequency scanning to reduce repeated disk traversal for large datasets.
- Added 320px list thumbnails and a 960px preview cache to reduce image loading time.
- Moved batch saving, batch editing, and preview operations to background threads so service responses remain responsive.
- Changed history to incremental changes to reduce memory usage during continuous editing.
- Fixed undo and redo for global tag renaming and improved history-detail display.
- Added select-current-page, select-all-filtered-results, and a narrow-screen vertical layout.
- Improved dialog semantics, automatic focus, and image-preview interactions.

### Stability Fixes

- Fixed historical logs remaining in the training monitor after leaving a historical task detail view.
- Fixed recursive dataset caches returning stale tags after saving a single image.
- Fixed stale indexes causing inaccurate statistics after a tag-frequency request failed.
- Added automatic size-limited thumbnail-cache cleanup to prevent unbounded disk usage over time.
- Added backend and frontend contract regression tests for the tag editor.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.0.0...v1.0.1)

## v1.0.0 - 2026-07-11

The first stable release, providing complete local Anima and SDXL LoRA training workflows.

### Major Features

- A local FastAPI and Alpine.js training workspace integrating the `sd-scripts` training engine.
- Anima (Qwen3 + T5 dual encoders) and SDXL LoRA training.
- Training parameter forms, TOML previews, preset management, and strict model-specific validation.
- Realtime hardware monitoring, training logs, history, Loss statistics, and a preview lightbox.
- A built-in tag editor, WD14 automatic tagging, model downloads, and training-environment management.
- Chinese and English interfaces, light and dark themes, and Windows/Linux launch scripts.

### Stable-Release Improvements

- Fixed mixed training-sample previews, scanning stalls, and multiline sample-prompt composition.
- Improved training-log viewing and training-task concurrency-slot management.
- Aligned field ranges, model groups, and Anima/SDXL resolution constraints with `sd-scripts`.
- Strengthened validation for Anima models, VAE, Qwen3, dropout, token, and timestep parameters.
- Improved performance of image counting, preview scanning, and training launch paths.
- Reduced duplicate field hints and synchronized API configuration with the frontend offline fallback.

[Full diff](https://github.com/amenorira/lora-scripts-anima/compare/v1.0.0-rc.3...v1.0.0)
