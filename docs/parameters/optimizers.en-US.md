<a name="guide-title"></a>
# Optimizer Selection and Parameter Guide

<a name="quick-choice"></a>
## Quick selection

An optimizer controls how gradients update trainable weights, directly shaping convergence speed, optimizer-state VRAM usage, and update stability. This guide covers all four model types: Anima, SDXL, MOSS-Image, and Krea 2.

- **First run or clean baseline**: use `AdamW8bit` with the selected model type's default learning rate and scheduler (on Windows AMD ROCm where `bitsandbytes` 8-bit optimizers are unavailable, start with `AdamW`, or `AdaFactor` / `CAME` when VRAM is tight).
- **Tight optimizer-state VRAM**: start with an `8bit` variant; if memory still overflows, compare `PagedAdamW8bit` or factorized `CAME`.
- **Isolated loss spikes or low-precision weight drift**: keep data and learning rate fixed and compare [`StableAdamW`](#stableadamw-options).
- **Less manual step-size sweeping**: compare [`Prodigy`](#prodigy-options) or [`ProdigyPlusScheduleFree`](#prodigyplus-options) and scale step size via `d_coef`.

| Tuning goal | Candidates to compare | What to inspect |
| --- | --- | --- |
| Establish a reliable baseline | `AdamW8bit` | Checkpoint samples across stages, peak VRAM, and time per step |
| Reduce optimizer-state memory | `AdamW8bit`, `CAME`; `PagedAdamW8bit` when VRAM still overflows | Peak VRAM and any step-time slowdown from CPU/GPU paging |
| Suppress update spikes or low-precision rounding drift | `StableAdamW`, `ADOPT` | Spike reduction in gradient norms and sample consistency across checkpoints |
| Estimate step size automatically or run without an external schedule | `Prodigy`, `ProdigyPlusScheduleFree`, `RAdamScheduleFree`, `AdamWScheduleFree` | Growth of `D` in logs and the earliest checkpoint that captures target features |
| Test orthogonalized or subspace-preconditioned updates | `Muon`, `LoRA-Muon`, `LoRA-RITE`, `SOAP` | Early convergence speed, extra compute per step, and overfitting onset |

<a name="optimizer-type"></a>
## Available optimizers and starting learning rates

<span id="limits"></span>
<span id="stable-comparison"></span>
<span id="starting-configs"></span>

The tables below list all 24 optimizers organized by the UI dropdown's five groups, along with project starting learning rates (applied automatically only to unedited default values) and key constraints. Memory notes refer to optimizer state only; peak VRAM also depends on resolution, rank, batch size, caching, and preview generation.

**1. AdamW and storage variants**

| Optimizer | Mechanism and role | Anima start LR | Other model types | Key constraints and notes |
| --- | --- | ---: | --- | --- |
| `AdamW8bit` | Everyday default; quantizes large state tensors to 8-bit and keeps small ones in FP32 | `2e-5` | SDXL / MOSS / Krea 2: `1e-4` | `amsgrad` unsupported; threshold set by [`min_8bit_size`](#min-8bit-size) |
| `AdamW` | Unquantized baseline reference | `2e-5` | SDXL / MOSS / Krea 2: `1e-4` | Higher state VRAM than 8-bit; supports [`fused`](#adamw-fused) and [`foreach`](#foreach) |
| `PagedAdamW8bit` | Pages 8-bit optimizer state to system RAM when GPU memory fills up | `2e-5` | SDXL / MOSS / Krea 2: `1e-4` | Same update math as `AdamW8bit`; active paging adds CPU/GPU transfer overhead |

**2. Built-in stabilization**

| Optimizer | Mechanism and role | Anima start LR | Other model types | Key constraints and notes |
| --- | --- | ---: | --- | --- |
| `StableAdamW` | AdamW with internal update RMS clipping and Kahan compensated summation | `2e-5` | SDXL / MOSS / Krea 2: `1e-4` | Uses more state VRAM than `AdamW8bit`; project default `weight_decay=0` |
| `ADOPT` | Normalizes current gradients with the previous second moment and bounds elements by step count | `2e-5` | SDXL / MOSS / Krea 2: `1e-4` | Same state VRAM as `AdamW`; step 1 initializes squared stats; project default `weight_decouple=True` |
| `CAME` | Row/column-factorized second moments and residuals with confidence scaling and RMS clipping | `1.5e-5` | SDXL / MOSS / Krea 2: `1e-4` | Uses three betas; good low-state-memory comparison against `AdamW8bit` |
| `AdaFactor` | Factorized low-memory state; defaults to manual LR with internal RMS clipping | `2e-5` (manual) | SDXL / MOSS / Krea 2: `1e-4` (manual) | Locks `max_grad_norm=0`; enabling `relative_step` switches to step-based auto LR and disables LoRA+ |

**3. Momentum-difference and sign updates**

| Optimizer | Mechanism and role | Anima start LR | Other model types | Key constraints and notes |
| --- | --- | ---: | --- | --- |
| `Adan` | Nesterov momentum tracking both gradients and consecutive gradient differences | `1e-5` | SDXL / MOSS / Krea 2: `5e-5` | Uses three betas with roughly 2× the state VRAM of `AdamW`; larger effective step size, starting at half of AdamW |
| `MARS` | Variance-reduced gradient corrections from consecutive steps to dampen mini-batch/timestep noise | `2e-5` | SDXL / MOSS / Krea 2: `1e-4` | Defaults to `mars_type=adamw` and `optimize_1d=True`; lower LR if switching to `lion` |
| `Lion` / `Lion8bit` / `PagedLion8bit` | Sign-momentum updates keeping only first-moment state | `5e-6` | SDXL / MOSS / Krea 2: `2e-5` | Usable LR range is roughly 3–10× smaller than AdamW; sweep independently |

**4. Internal LR estimation and scheduling**

| Optimizer | Mechanism and role | Anima start LR | Other model types | Key constraints and notes |
| --- | --- | ---: | --- | --- |
| `Prodigy` | D-adaptation automatic step-size scale estimation (`D`) | `1.0` (locked) | SDXL / MOSS / Krea 2: `1.0` (locked) | Locks `learning_rate=1.0` across all model types (tune [`d_coef`](#prodigy-options) instead); switches default scheduler to `cosine`; incompatible with [LoRA+](#loraplus) |
| `ProdigyPlusScheduleFree` | Automatic `D` estimation with Schedule-Free weight averaging | `1.0` (locked) | SDXL / MOSS / Krea 2: `1.0` (locked) | Locks `learning_rate=1.0` and external scheduler to `constant`; locks `max_grad_norm=0` while internal scaling is active; incompatible with LoRA+ |
| `RAdamScheduleFree` | RAdam variance rectification with Schedule-Free averaging; needs neither warmup nor decay schedule | `1e-4` | SDXL / MOSS / Krea 2: `3e-4` | Locks external scheduler to `constant` and external warmup to `0`; no internal warmup needed |
| `AdamWScheduleFree` | Replaces external LR decay schedules with iterate averaging | `1e-4` | SDXL / MOSS / Krea 2: `3e-4` | Locks external scheduler to `constant`; internal [`warmup_steps`](#schedulefree-warmup) defaults to `50` |
| `Automagic3` / `Automagic4` | Per-group sign-agreement LR adaptation; v4 also scales down high-sensitivity elements (v4 deprecated upstream) | `1e-4` | SDXL / MOSS / Krea 2: `1e-4` | Locks scheduler to `constant` and keeps trainable weights in FP32; `fused=True` requires 1 GPU, accumulation `1`, `max_grad_norm=0`, and no `fp16` |
| `Automagic5` | 8-bit first-moment momentum; adapts per-group LR from alignment between gradients and recent update directions, and isolates dominant 2D gradient directions to curb overshoot | `1e-4` | SDXL / MOSS / Krea 2: `1e-4` | Locks scheduler to `constant`, keeps trainable weights in FP32, and disables [LoRA+](#loraplus); same `fused=True` requirements; optional CUDA Triton acceleration |
| `EmoSens` | Loss-driven global automatic LR control with convergence notifications | `0.1` | MOSS / Krea 2: `0.1`; SDXL: `1.0` | Requires 1 GPU, accumulation `1`, and no `fp16`; locks scheduler to `constant`; ignores component LRs and incompatible with LoRA+ |

**5. Matrix-structure updates**

| Optimizer | Mechanism and role | Anima start LR | Other model types | Key constraints and notes |
| --- | --- | ---: | --- | --- |
| `Muon` | Newton-Schulz momentum orthogonalization on 2D matrices | `2e-5` | MOSS / Krea 2: `1e-4` (SDXL unsupported) | 2D parameters only; disable `use_scalar` and `train_norm` under LyCORIS |
| `LoRA-Muon` | Paired `lora_down` / `lora_up` spectral descent on the low-rank manifold | `0.02` | Krea 2: `0.1` (SDXL / MOSS unsupported) | Supports Anima native LoRA, Krea 2 native LoRA, and **Krea 2 LoCon** (`use_scalar` and DoRA off); incompatible with LoRA+ |
| `LoRA-RITE` | Scale-invariant low-rank preconditioning across equivalent A/B factor pairs | `1e-4` | Krea 2: `1e-4` (SDXL / MOSS unsupported) | Same network support as `LoRA-Muon`; uses internal clipping and locks `max_grad_norm=0`; incompatible with LoRA+ |
| `SOAP` | Runs Adam-style updates in a rotated gradient-covariance eigenbasis | `2e-5` | SDXL / MOSS / Krea 2: `1e-4` | Preconditioner matrices add VRAM and compute; caps preconditioned axis size at `256` and defaults `weight_decay=0` |

> **Choosing among the top three**: start with `AdamW8bit`. Compare `CAME` when optimizer-state VRAM is tight, or `StableAdamW` at the same learning rate when update spikes or `full_bf16` rounding errors appear. See [Common parameters](#parameters) and [Optimizer-specific options](#specific-options) below for full tuning details.

<a name="parameters"></a>
## Common optimization and schedule parameters

<a name="learning-rate"></a>
### Learning rate (learning_rate)

Too low a learning rate leaves facial features, outfits, or style traits underfit; too high a rate triggers loss spikes, color blowout, or early memorization of training poses and backgrounds. After switching optimizers or network scaling, start from the [table above](#optimizer-type) and compare checkpoints across epochs with fixed prompts and seeds.

- **Component overrides**: `unet_lr` (DiT / U-Net) and `text_encoder_lr` fall back to `learning_rate` when blank, and override their respective parameter groups when populated. Krea 2 uses dedicated `krea_*` fields for weight decay, betas, and eps with the same semantics described below.
- **`network_alpha / network_dim` scaling**: this ratio scales the forward output of the LoRA branch. MOSS-Image defaults to `rank=16, alpha=1` at `1e-4`, whereas Anima and Krea 2 default to `rank=32, alpha=32` (scale `1.0`). Lower the learning rate when migrating an upstream `alpha=1` recipe to `alpha=dim`.
- **Lion weight decay**: Lion's starting rate is roughly 1/3 to 1/10 of AdamW's. This trainer keeps its own `weight_decay` default (`0`); raise `weight_decay` by roughly 3–10× only if reproducing the original Lion paper recipe.

<a name="scheduler-warmup"></a>
### Learning rate scheduler and warmup (lr_scheduler / lr_warmup_steps)

Default schedulers for new configs: `cosine_with_restarts` on SDXL, and `constant` on Anima, MOSS-Image, and Krea 2. When testing warmup, start with `constant_with_warmup` or `cosine` and keep warmup within `5%` of total optimizer steps (Krea 2 and `warmup_stable_decay` also accept fractional ratios in `[0, 1)`).

**Optimizer-owned scheduling and automatic rules:**

- **Locked to `constant` with `0` external warmup**: `RAdamScheduleFree`, `AdamWScheduleFree`, `ProdigyPlusScheduleFree`, `Automagic3`, `Automagic4`, `Automagic5`, `EmoSens`, and `AdaFactor` when `relative_step=True`.
- **Prodigy schedule pairing**: selecting `Prodigy` switches an unedited scheduler to `cosine`. Avoid `cosine_with_restarts` with `Prodigy` (restarts disturb `D` estimation); setting nonzero `lr_warmup_steps` automatically enables `safeguard_warmup=True` on both sd-scripts and Krea 2.

| Scheduler | Curve behavior and when to use | Dedicated controls and notes |
| --- | --- | --- |
| `constant` / `constant_with_warmup` | Holds the base rate flat (after optional warmup); ideal for short runs where you pick the best saved checkpoint | Krea 2 rejects nonzero warmup on `constant`; switch to `constant_with_warmup` instead |
| `cosine` | Smooth single-cycle cosine decay to `0`; standard choice when total steps are fixed and you want gentle late-stage settling | No extra fields |
| `cosine_with_min_lr` | Cosine decay with a floor to prevent near-zero updates at the end | `lr_scheduler_min_lr_ratio` (`0–1` floor) and `lr_scheduler_num_cycles` |
| `cosine_with_restarts` | Periodic cosine restarts controlled by `lr_scheduler_num_cycles` (`1` matches single cosine) | Sudden upward jumps at restarts; avoid with adaptive step-size optimizers |
| `warmup_stable_decay` (WSD) | Warmup → flat plateau → late decay; balances full-speed mid-run learning with clean convergence | `lr_warmup_steps` + `lr_decay_steps` must fit within total steps; `warmup_type` (default `linear`) and `decay_type` (default `cosine`) accept `linear`, `cosine`, `1-sqrt`; `lr_scheduler_min_lr_ratio` sets both warmup start and decay floor |
| `piecewise_constant` | Stepwise multiplier changes at exact cumulative step boundaries | `step_rules` uses `multiplier:end_step,...,final_multiplier` (e.g. `1:1000,0.5:1600,0.1` for 100% at 0–999, 50% at 1000–1599, 10% from 1600+); locks `lr_warmup_steps=0` |
| `linear` / `polynomial` | Linear or power-law decay after warmup (`polynomial` ends at `1e-7` on sd-scripts) | `lr_scheduler_power` sets the exponent (default `1.0`) |
| `inverse_sqrt` | `1 / √(1 + Δstep / timescale)` decay after warmup | `lr_scheduler_timescale` follows warmup steps, or defaults to `100` without warmup (upstream `10000` targets 10k+ step runs) |
| `rex` (Krea 2 only) | Warms up from the minimum floor to the base rate, then decays along a reciprocal REX curve | `lr_scheduler_min_lr_ratio` defaults to `0.01` (1% of base) when blank; requires a known total step count |

Click **View learning-rate curve** below the scheduler field to inspect warmup spans, decay bends, and start/halfway/end readouts. When training multiple components (DiT + text encoder, or Krea 2 LoRA+ Down/Up groups), switch components in the preview sidebar. The curve shows the external scheduler output; the optimizer computes its internal adaptive step size separately during training.

![Learning-rate curve in the ComfyUI theme: 10,000 steps, 500 warmup steps, and cosine decay](../images/lr-preview.en-US.png)

<a name="gradient-clipping"></a>
### Gradient clipping threshold (max_grad_norm)

Labeled **Gradient clipping threshold** in the form. Standard optimizers default to `1.0` (global L2 norm clipping against isolated gradient spikes); `0` disables clipping. Excessively small positive thresholds suppress normal learning.

**Optimizer-specific locks and defaults:**

- **Locked to `0`** (uses internal clipping or avoids double scaling): `AdaFactor`, `LoRA-RITE`, and `ProdigyPlusScheduleFree` whenever `use_stableadamw=True` (default) or `eps=None`. Enabling `Automagic` `fused=True` also requires `0`.
- **Auto-set to `0` if unedited** (remains editable): `Prodigy` (external clipping can dampen `D` growth) and `LoRA-Muon` on Anima / Krea 2.
- **Active as usual**: `AdamW` family, `StableAdamW`, `ADOPT`, `CAME`, `Lion` family, `Adan`, `MARS`, `RAdamScheduleFree`, `AdamWScheduleFree`, `SOAP`, `EmoSens`, and non-fused `Automagic`.

<a name="weight-decay"></a>
### Weight decay (weight_decay)

Weight decay shrinks trainable weights to restrain unbounded growth. Excessive values hinder feature fitting; `0` disables decay. Project starting values fall into two groups:

- **Default `0.01`**: `AdamW`, `AdamW8bit`, `PagedAdamW8bit`, `Adan` (overrides library `0`), `EmoSens`.
- **Default `0`**: `StableAdamW` (overrides library `0.01`), `ADOPT`, `CAME`, `AdaFactor`, `MARS`, `Lion` family, `Prodigy`, `ProdigyPlusScheduleFree`, `RAdamScheduleFree`, `AdamWScheduleFree`, `Automagic3/4/5`, `Muon` (overrides PyTorch's `0.1`), `LoRA-Muon`, `LoRA-RITE`, `SOAP` (overrides library `0.01`).

Keep the project default for character LoRAs first; match `weight_decay` across runs when isolating pure algorithm differences (such as `AdamW8bit` vs `StableAdamW`).

<a name="betas"></a>
### Momentum coefficients (betas)

`betas` set the exponential smoothing windows for gradient statistics: values closer to `1` retain longer history and react more slowly; lower values track recent gradients faster. Keep defaults unless diagnosing a specific issue:

| Optimizers | Default `betas` | Statistics controlled |
| --- | --- | --- |
| `AdamW` family | `0.9, 0.999` | First-moment gradient mean and second-moment squared-gradient mean (`0.99–0.995` works well for ~`1000`-step runs) |
| `ADOPT` | `0.9, 0.99` | Normalized-gradient EMA and previous-step squared-gradient EMA (overrides library `0.9, 0.9999`; use `0.9999` for 10k+ step runs) |
| `StableAdamW`, `Lion` family, `Prodigy`, `ProdigyPlusScheduleFree`, `RAdamScheduleFree`, `AdamWScheduleFree`, `LoRA-RITE` | `0.9, 0.99` | Update interpolation/EMA pair on Lion; first and second moments on the others (overrides library `0.9, 0.999` on the last three; `0.999` remains usable at `≥ 2000` steps) |
| `MARS` | `0.95, 0.99` | Variance-corrected gradient EMA and squared corrected-gradient EMA |
| `EmoSens` | `0.9, 0.995` | First- and second-moment gradient averages |
| `SOAP` | `0.95, 0.95` | Rotated-space moments (second value also drives preconditioner EMA when `shampoo_beta` is blank) |
| `Adan` | `0.98, 0.92, 0.99` | Gradient EMA, gradient-difference EMA, and lookahead squared-gradient EMA |
| `CAME` | `0.9, 0.999, 0.9999` | First moment, factored second moment, and residual confidence |

<a name="eps"></a>
### Numerical stabilizer (eps)

`eps` prevents division by tiny denominators. Keep defaults unless investigating reproducible NaNs:

- **Default `1e-8`**: `AdamW` family, `StableAdamW`, `Prodigy`, `ProdigyPlusScheduleFree`, `RAdamScheduleFree`, `AdamWScheduleFree`, `EmoSens`, `Adan`, `MARS`, `SOAP`.
- **Special defaults**: `ADOPT` uses `1e-6` (previous-step RMS floor); `Muon` uses `1e-7` (orthogonalization floor); `LoRA-RITE` uses `1e-6` (root epsilon, squared internally); `Automagic3/4/5` uses `1e-30`; `ProdigyPlusScheduleFree` accepts `None` to switch to scale-invariant Adam-atan2 updates (locking `max_grad_norm=0`). `AdaFactor` and `CAME` expose separate stabilizer fields.

<a name="min-8bit-size"></a>
### Minimum 8-bit tensor size (min_8bit_size)

Available for `AdamW8bit`, `PagedAdamW8bit`, `Lion8bit`, and `PagedLion8bit` (default `4096`). Tensors with fewer than `4096` elements keep FP32 state; larger tensors use 8-bit quantization. Raise to `16384` to test whether tiny low-rank tensors suffer quantization drift.

<a name="foreach"></a>
### Batched tensor updates (foreach)

Available for `AdamW`, `StableAdamW`, `ADOPT`, `CAME`, `Adan`, `MARS`, `RAdamScheduleFree`, `AdamWScheduleFree`, and Krea 2's `Lion`:

- **Auto** (`auto`, default): follows each optimizer's built-in default.
- **Enabled** (`true`): batches multi-tensor operations to cut GPU kernel launch overhead; faster per step, with slightly higher transient peak VRAM.
- **Disabled** (`false`): updates one tensor at a time to save peak VRAM; cannot be enabled alongside `AdamW` `fused=True`.

<a name="adamw-fused"></a>
### AdamW fused updates (fused)

Available for `AdamW`. **Enabled** (`true`) dispatches a fused CUDA optimizer kernel to reduce launch overhead, and conflicts with `foreach=True` or custom `differentiable=True` (blocked automatically in the UI). **Auto** (`auto`) preserves PyTorch defaults and explicit custom arguments.

<a name="loraplus"></a>
### LoRA+ compatibility

LoRA+ works with most optimizers except **`Prodigy`, `ProdigyPlusScheduleFree`, `Automagic5`, `EmoSens`, `LoRA-RITE`, and `LoRA-Muon`** (whose global step adaptation, independent LR groups, or A/B factor pairing conflicts with split group rates; the UI disables and locks LoRA+ automatically).

- `AdaFactor` requires turning off both [`relative_step` and `warmup_init`](#adafactor-options).
- `Automagic3 / Automagic4` require every group's multiplied starting rate to stay within `[min_lr, max_lr]`. See the [LoRA+ guide](lora-plus.en-US.md#optimizer-compatibility) for ratio recommendations.

<a name="specific-options"></a>
## Optimizer-specific options

<a name="stableadamw-options"></a>
### StableAdamW options

- **Kahan summation** (`kahan_sum`, on by default): compensates for low-precision rounding drift during weight addition. Primarily benefits `full_bf16` runs where trainable LoRA weights themselves are BF16 (`mixed_precision=bf16` alone keeps LoRA weights in FP32).
- **Decoupled weight decay** (`weight_decouple`, on by default): applies standard AdamW decoupled decay; no effect when `weight_decay=0`, and recommended to keep enabled.

<a name="adopt-options"></a>
### ADOPT options

ADOPT normalizes the current gradient with the **previous step's** RMS second moment √<i>v</i><sub><i>t</i>−1</sub> (collecting squared statistics on step 1 and updating weights from step 2 onward) while clamping normalized gradients by <i>t</i><sup>0.25</sup> to dampen spikes under small batches and noisy timesteps:

- **Decoupled weight decay** (`weight_decouple`, on by default): overrides library `False` so nonzero `weight_decay` uses AdamW-style decoupled decay.
- **Cautious updates** (`cautious`, off by default): keeps only momentum components matching the normalized gradient's sign.
- **`betas`** defaults to `0.9, 0.99` (overrides library `0.9, 0.9999`; use `0.99–0.995` around `1000` steps and `0.9999` for 10k+ step runs) and **`eps`** defaults to `1e-6`, sharing `AdamW`'s starting learning rates (`2e-5` on Anima, `1e-4` elsewhere).

<a name="came-options"></a>
### CAME options

<span id="came-clipping"></span>

- **Internal clip threshold** (`clip_threshold`, default `1.0`): clips the RMS of internal updates independently of global `max_grad_norm`; lower values tighten clipping when spikes recur.
- **Decay and stabilizers**: `weight_decouple` (on) and `fixed_decay` (off) configure decay scaling; `ams_bound` (off) tracks maximum historical residual variance; `eps1` (`1e-30`) and `eps2` (`1e-16`) stabilize squared gradients and residuals. Leave these at defaults for standard runs.

<a name="adan-options"></a>
### Adan options

Adan combines current gradients with consecutive gradient differences for faster lookahead updates, giving a larger effective step size than AdamW: start at `1e-5` on Anima and `5e-5` on SDXL / MOSS-Image / Krea 2. `weight_decouple` is enabled by default (`1 − lr × weight_decay` before updates); Adan's internal `max_grad_norm` stays `0` while clipping is handled by the form's [Gradient clipping threshold](#gradient-clipping).

<a name="mars-options"></a>
### MARS options

MARS applies variance-reduced corrections from consecutive gradients to suppress mini-batch and timestep variance across all tensor dimensions (including 1D norms, scalar weights, and 4D convolutions):

| Parameter | Default | Role and tuning direction |
| --- | --- | --- |
| `gamma` | `0.025` | Strength of the previous-step gradient-difference correction; `0` disables variance correction |
| `mars_type` | `adamw` | Update backend: `adamw` uses second-moment scaling (`2e-5` on Anima, `1e-4` elsewhere); `lion` switches to sign updates (reduce LR by 3–10×); `shampoo` orthogonalizes 2D+ updates |
| `cautious` | `False` | Masks momentum components whose sign disagrees with the current gradient |
| `optimize_1d` | `True` | Enabled by default (overriding library `False`) so 1D and scalar parameters follow each parameter group's LR and decay, preserving component LRs and LoRA+ |

<a name="prodigy-options"></a>
### Prodigy options

Prodigy estimates step-size scale `D` online. **Across every model type (both sd-scripts and Krea 2), the UI and validator lock `learning_rate` (and component LRs) to `1.0`**; adjust adaptive step strength through `d_coef` instead:

- **`d_coef`** (default `1.0`): step-size estimate multiplier. Try `1.2–2.0` if convergence lags, or `0.5–0.8` if early checkpoints overfit or oscillate.
- **`d0`** (default `1e-6`): initial `D` estimate before adaptation ramps up; project `betas` defaults to `(0.9, 0.99)` for faster second-moment tracking on short LoRA runs.
- **`safeguard_warmup`** (off by default): prevents premature `D` inflation during external warmup; enabled automatically when `lr_warmup_steps > 0`.

<a name="prodigyplus-options"></a>
### ProdigyPlusScheduleFree options

<span id="stochastic-rounding"></span>

Combines Prodigy step-size estimation with Schedule-Free iterate averaging (used automatically during evaluation and checkpoint saving), locking `learning_rate=1.0` and external `lr_scheduler=constant`.

**Primary controls:**

- **`d_coef`** (default `1.0`) and **`d0`** (default `1e-6`): same role as `Prodigy`; tune `d_coef` first when scaling adaptive step size.
- **`schedulefree_c`** (default `0`): `0` uses standard cumulative averaging; positive integers enable windowed averaging where larger values reflect recent updates faster and smaller values smooth more heavily.
- **`prodigy_steps`** (default `0`): freezes `D` and frees estimation buffers after the specified step, useful once `D` has stabilized in the first half of training (`0` estimates throughout training).
- **`d_limiter`** (on by default): caps per-step `D` growth to roughly `19%` at `d_coef=1` to prevent early step blowups.

**Diagnostic and experimental switches (keep defaults for routine runs):**

| Parameter | Default | When to change |
| --- | --- | --- |
| `use_stableadamw` (`prodigyplus_use_stableadamw / krea_prodigyplus_use_stableadamw` in UI) | On | Clips update RMS and locks `max_grad_norm=0`; disable only when diagnosing suppressed step sizes |
| `factored` / `factored_fp32` | On / On | Row/column second-moment approximation in FP32 to save VRAM; disable `factored` when investigating NaNs or stalled `D` |
| `split_groups` / `split_groups_mean` | On / Off | Estimates `D` per parameter group (e.g. DiT vs text encoder) by default; `split_groups_mean` shares their harmonic mean |
| `weight_decay_by_lr` | On | Scales decay by the adaptive step size; reassess `weight_decay` if toggled |
| `use_bias_correction` | Off | RAdam-style bias correction and auto-warmup; slows `D` growth; turn back off if `D` stalls |
| `use_speed` / `use_cautious` / `use_orthograd` | Off | Experimental: SPEED directional peak estimator (warns with nonzero decay), sign-aligned masking, and weight-orthogonal projection; enable only to reproduce experiments or specific upstream recipes, and keep off for routine runs |

BF16 stochastic rounding follows the library default without a separate form toggle; `use_grams`, `use_adopt`, `use_focus`, and `beta3` can be supplied via custom `optimizer_args` (`fused_back_pass` is unsupported).

<a name="radam-schedulefree-options"></a>
### RAdamScheduleFree options

`RAdamScheduleFree` pairs RAdam variance rectification with Schedule-Free iterate averaging, **eliminating both warmup tuning and external decay schedules** (external scheduler locked to `constant` and external warmup locked to `0`).

- **`silent_sgd_phase`** (on by default): accumulates second-moment statistics during the first few unrectified steps without applying raw SGD updates. Keep enabled.

<a name="schedulefree-warmup"></a>
### AdamWScheduleFree warmup (warmup_steps)

`AdamWScheduleFree` ignores external `lr_warmup_steps` and uses internal `warmup_steps` (`schedulefree_warmup_steps` / `krea_schedulefree_warmup_steps`), defaulting to `50` to stabilize early second-moment cold start. Raise to `3%–5%` of total steps on long runs, or choose warmup-free [`RAdamScheduleFree`](#radam-schedulefree-options).

<a name="adafactor-options"></a>
### AdaFactor options

`AdaFactor` replaces full second-moment matrices with row/column factors and defaults to manual learning rates (`max_grad_norm` is always locked to `0` in favor of internal `clip_threshold`):

- **Manual learning-rate mode** (project default `relative_step=False`, `scale_parameter=False`, `warmup_init=False`): uses the entered `learning_rate` (`2e-5` on Anima, `1e-4` elsewhere) and supports external schedulers and LoRA+ directly.
- **Relative-step mode**: enabling `relative_step=True` (which auto-enables `scale_parameter`) derives step size from step count and parameter RMS, ignoring entered `learning_rate`, external schedulers, and LoRA+. `warmup_init` only takes effect in this mode.
- **`clip_threshold`** (`1.0`) and **`eps`** (`1e-30, 1e-3`): internal RMS clip and stabilizer pair; keep defaults.

<a name="automagic-lr"></a>
### Automagic3 / Automagic4 parameters

Adaptive optimizers from AI Toolkit ([Automagic3](https://github.com/ostris/ai-toolkit/blob/c2864bba48a6f94ab1171d9df47b1335f8306355/toolkit/optimizers/automagic3.py) / [Automagic4](https://github.com/ostris/ai-toolkit/blob/534d462ff622e334e1a65b42884d96d98315d75a/toolkit/optimizers/automagic4.py)). Both raise a group's learning rate when recent updates agree in sign and lower it when signs alternate; Automagic4 also dampens updates to high-sensitivity elements (measuring baseline statistics on step 1 and updating weights from step 2 onward). Automagic4 was removed from the upstream UI due to LR instability; prefer [`Automagic5`](#automagic5-options) for new runs (Automagic4 remains available here for legacy configs).

| Parameter | Default | Accepted range | Role and tuning guidance |
| --- | ---: | --- | --- |
| `learning_rate` | `1e-4` | Positive within `[min_lr, max_lr]` | Starting rate for new runs (component overrides and LoRA+ multiplied rates must also fit within the bounds) |
| `min_lr` / `max_lr` | `1e-8` / `1e-3` | `0 < min_lr ≤ max_lr` | Adaptive LR floor and ceiling; raise `max_lr` if TensorBoard curves pin against the ceiling while underfitting |
| `polarity_history` | `8` | Integer `2–64` | Recent update window used to score sign agreement; larger windows smooth changes at higher VRAM cost |
| `clip_threshold` | `1.0` | `> 0` | Internal RMS and per-element clip limit; lower values clip more aggressively |
| `sensitivity_quantile` | `0.9` | v4 only; `(0, 1]` | Group sensitivity reference quantile; lower values dampen a larger share of sensitive weights |
| `step_target` | `0.1` | v4 only; `(0, 2)` | Neutral direction-flip point; higher values bias the controller toward raising LR |
| `fused` | `False` | Boolean | Updates each parameter during backpropagation and frees its gradient immediately to save VRAM |
| `beta2` | `0.99` | `[0, 1)` | Squared-gradient smoothing (ai-toolkit default `0.999`); values closer to `1` retain history longer and respond more slowly to new gradients. Use `0.99–0.995` around `1000` steps (`0.995` for unaccumulated small batches or diverse datasets), `0.999` for `≥ 2000` steps, and generally `≥ 0.98` |
| `eps` / `weight_decay` | `1e-30` / `0` | `> 0` / `≥ 0` | Division floor and weight shrinkage |

**Execution and resume constraints**: external scheduler is locked to `constant`, and trainable parameters stay in FP32 (`full_bf16` is auto-disabled while BF16 mixed-precision compute remains available). `fused=True` requires **1 GPU, gradient accumulation `1`, `max_grad_norm=0`, and `mixed_precision` set to `bf16` or `no`**. Resuming with optimizer state restores saved adaptive rates and sign history (changes to the LR bounds apply on the next adjustment step).

<a name="automagic5-options"></a>
### Automagic5 parameters

Adaptive optimizer from AI Toolkit ([Automagic5](https://github.com/ostris/ai-toolkit/blob/e933fafb58cd88407dd244fbd0adcbbc84b21781/toolkit/optimizers/automagic5.py)). Each step runs in two stages:

1. **Compute the update**: `beta1` maintains 8-bit first-moment momentum and `beta2` scales gradient magnitudes; on 2D+ weight matrices, `dir_decay` also tracks the strongest shared gradient direction and normalizes it separately via Householder rotation, preventing element-wise scaling from over-amplifying that direction and causing overshoot.
2. **Adapt the learning rate**: each step measures cosine alignment between the current gradient and recent update direction, smooths that multi-step consistency via `snr_decay`, and adjusts the group learning rate within `[min_lr, max_lr]` at a rate bounded by `lr_rate` (raising when directions stay aligned, lowering when they alternate, and decaying as late-stage signal fades).

**Primary parameters (tune these first):**

- **`learning_rate`** (default `1e-4`, overrides upstream `1e-6`): starting learning rate. Per-step adjustments are bounded by `lr_rate` (at most about ±3.2% per step by default), so climbing from `1e-6` to `1e-4` takes several hundred steps; starting at `1e-4` avoids a long ramp-up on short LoRA runs. Lower to `5e-5` if early steps overfit or show artifacts.
- **`min_lr` / `max_lr`** (default `1e-8` / `1e-3`, overrides upstream `max_lr=1e3`): lower and upper bounds for adaptive learning rates. Raise `max_lr` if the monitor's learning-rate curve stays at the ceiling while samples remain underfit.
- **`beta1` / `beta2`** (default `0.9` / `0.99`): `beta1` sets the 8-bit first-moment momentum smoothing and also serves as the historical direction for learning-rate decisions, giving smoother updates closer to `1` (setting `0` disables momentum and delegates direction tracking to `move_decay`). `beta2` smooths squared-gradient statistics: `0.99–0.995` works well around `1000` steps (`0.995` for `batch=1`), `0.999` for `≥ 2000` steps, and generally `≥ 0.98`.

**LR control and runtime parameters (keep defaults for routine runs):**

| Parameter | Stage | Default | Accepted range | Role and tuning guidance |
| --- | --- | ---: | --- | --- |
| `snr_decay` | LR control | `0.875` | `[0, 1)` | Smooths the multi-step direction-consistency decision (`7/8`, ~8-step window) so single-step gradient noise does not whip the learning rate around; raise to `0.9–0.95` if the LR curve fluctuates heavily |
| `lr_rate` | LR control | `0.03125` | `> 0` | Maximum per-step learning-rate adjustment (`1/32`, ~±3.2%/step); higher values react faster, while excessively high values can cause repeated oscillation |
| `auto_pools` | LR control | `False` | Boolean | Each parameter group shares one learning rate by default; enabling this adjusts shallow, middle, and deep layers independently. In coupled architectures such as LoRA or residual blocks, some groups tend to drift downward; keep off for routine runs |
| `dir_decay` | Update | `0.9` | `[0, 1)` | Smoothing factor tracking the dominant gradient direction on 2D+ matrices (~10-step window) for Householder normalization; usually keep default |
| `move_decay` | History direction | `0.984375` | `beta1=0` only; `[0, 1)` | When first-moment momentum is off, weight updates themselves are not smoothed; this tracks only a ~64-step (`63/64`) historical direction used to decide learning-rate changes |
| `fused` | Memory & speed | `False` | Boolean | Updates each parameter as its gradient arrives during backpropagation and frees the gradient immediately to save VRAM (overrides upstream `True`); subject to the fused constraints below |
| `use_triton` | Memory & speed | `False` | Boolean | Uses fused Triton kernels on NVIDIA CUDA with Triton installed to accelerate optimizer steps (overrides upstream `True`), with first-step compilation caching; gains are minor on typical LoRAs, so enable mainly at large ranks or parameter counts; falls back to PyTorch automatically if Triton is missing, and is forced off on AMD ROCm and CPU |
| `eps` / `weight_decay` | Numerics & decay | `1e-30` / `0` | `> 0` / `≥ 0` | Division-by-zero floor and decoupled weight decay; keep defaults for routine runs |

**Execution and resume constraints**: external scheduler is locked to `constant` and external warmup to `0`; **incompatible with [LoRA+](#loraplus)** (per-group multipliers split parameters into independent adaptive LR groups and break the `lora_down` / `lora_up` ratio); trainable parameters remain in FP32 (`full_bf16` is auto-disabled while BF16 mixed-precision forward compute stays available; upstream `kahan` / `kahan_bits` apply only to BF16 weights and are omitted from the UI). `fused=True` requires **1 GPU, gradient accumulation `1`, `max_grad_norm=0`, and `mixed_precision=fp16` disabled**. Resuming with optimizer state restores adaptive learning rates and momentum state, while direction-consistency statistics re-accumulate over a brief transition during the first few resumed steps.

<a name="emosens-options"></a>
### EmoSens v3.9.3 options

<span id="emosens-v393"></span>

EmoSens adapts a single global learning rate from training loss dynamics ([upstream guide](https://github.com/muooon/EmoSens) / [v3.9.3 source](https://github.com/muooon/EmoSens/blob/e2c7bb3293baeb339a2d4a21f21ccbdc0260d3be/optimizer/emosens.py)). `learning_rate` acts as a multiplier: **`0.1` for Transformer / DiT LoRA (Anima, MOSS-Image, Krea 2)** (internal LR ceiling `3e-4`) and **`1.0` for U-Net LoRA (SDXL)** (ceiling `3e-3`, capped at `3e-3` above `1.0`).

- **`stopcoef`** (default `0.04`): convergence hint threshold. Triggers when training settles and recent average loss is `≤ stopcoef`; higher values trigger earlier, `0` disables.
- **`notify`** (on by default): prints `[READY TO STOP]` in logs so you can inspect nearby checkpoints and decide when to stop.
- **`use_shadow`** (off by default): keeps an extra shadow copy of weights to blend against sudden loss jumps, increasing VRAM usage.
- **Restrictions**: requires **1 GPU, gradient accumulation locked to `1`, and `bf16` or `no` mixed precision**; locks external scheduler to `constant`; applies one unified LR across all trained parameters (ignores `unet_lr`/`text_encoder_lr` differences and disables LoRA+). Keep multiplier, `notify`, and `use_shadow` unchanged when resuming.

<a name="muon-options"></a>
### Muon options

Muon applies Newton-Schulz polynomial orthogonalization to 2D momentum matrices (`lora_down` and `lora_up` separately), storing a single momentum state while adding small matrix multiplications per step. Supported on **Anima, MOSS-Image, and Krea 2** (unsupported on 4D Conv kernels in SDXL).

- **2D parameter constraint**: under `lycoris.kohya`, disable `use_scalar` and `train_norm` (both introduce 1D/scalar tensors and are blocked by validation).
- **Scale and decay**: default `adjust_lr_fn=match_rms_adamw` scales updates by matrix dimensions to match AdamW RMS, letting Anima start at `2e-5` and MOSS / Krea 2 at `1e-4` (switching to `original` requires retuning to a much higher LR). `weight_decay` defaults to `0` (overriding PyTorch's `0.1`).
- **Momentum and NS iterations**: `momentum=0.95` (`[0, 1)`), `nesterov=True`, `ns_steps=5`, `ns_coefficients=3.4445, -4.775, 2.0315`, `eps=1e-7`. Keep `ns_steps` and coefficients at defaults for normal runs and vary only LR or decay.

<a name="lora-muon-options"></a>
### LoRA-Muon options

Plain Muon updates `lora_down` and `lora_up` independently, making optimization sensitive to uneven factor magnitudes. LoRA-Muon updates each `down/up` pair jointly, preconditioning directions with the opposite factor's Gram inverse square root before orthogonalization. Compare it against `AdamW8bit` or `Muon` when testing faster early feature capture or scale-balanced low-rank updates.

**Tuning signals**: start Anima at `0.02` and Krea 2 at `0.1` (note that a populated `unet_lr` overrides `learning_rate` on the backbone). Rapid pose lock-in, oversaturated color blocks, or sharp loss jumps within the first few hundred steps indicate an excessive rate; step down by `0.5×` increments. Recalibrate LR whenever `network_alpha / network_dim` changes.

| Parameter | Default | Accepted range | Role and recommendation |
| --- | ---: | --- | --- |
| `learning_rate` / `weight_decay` | Anima `0.02`, Krea 2 `0.1` / `0` | `≥ 0`, with `lr × wd < 1` | Composed update budget and split decoupled decay; tune `learning_rate` first and keep `max_grad_norm` at `0` |
| `momentum` | `0.9` | `0 ≤ m < 1` | First-moment gradient EMA coefficient |
| `ns_steps` / `inv_sqrt_steps` | `8` / `7` | Integer `1–8` / `1–7` | Matrix-sign and Gram inverse-root iteration counts; keep defaults |
| `msign_eps` / `inv_sqrt_eps` / `inv_sqrt_gamma` | `1e-20` / `1e-5` / `1.001` | `≥ 0` / `≥ 0` / `> 0` | Matrix-sign floor, Gram regularization floor, and inverse-root damping |
| `gauge_rebalance` (`alpha` / `interval` / `power_steps`) | `False` (`1.0` / `1` / `2`) | Toggle + controls | Periodically equalizes `down/up` spectral norms; enable for separate comparisons if long runs show factor imbalance |

**Compatibility limits**: supports **Anima native `networks.lora_anima`, Krea 2 native `networks.lora_krea2`, and Krea 2 `lycoris.kohya` LoCon (`use_scalar` and DoRA off)**; unsupported on Anima LoCon, SDXL, MOSS-Image, LoHa/LoKr, and [LoRA+](#loraplus). Internal matrix math and momentum stay in FP32 automatically, and standard external schedulers apply.

<a name="lorarite-options"></a>
### LoRA-RITE options

LoRA-RITE removes factor-scale distortion and preconditions low-rank updates so equivalent A/B factorizations produce consistent updates. Network support matches `LoRA-Muon`: **Anima native LoRA, Krea 2 native LoRA, and Krea 2 LoCon (`use_scalar` and DoRA off)**; incompatible with LoRA+.

- **Learning rate**: start Anima and Krea 2 at `1e-4` and sweep `5e-5–2e-4`.
- **`clip_unmagnified_grad`** (default `1.0`): clips unmagnified internal gradient norms (`0` disables); global `max_grad_norm` is locked to `0`.
- **`betas`** (`0.9, 0.99`, overriding library `0.9, 0.999`; `0.999` remains usable at `≥ 2000` steps) and **`eps`** (`1e-6`, squared internally).

<a name="soap-options"></a>
### SOAP options

SOAP periodically updates a gradient-covariance eigenbasis and runs Adam updates in that rotated space (building preconditioner state on step 1 and updating weights from step 2). Start at `2e-5` on Anima and `1e-4` on other model types; avoid the library's `3e-3` full-model default.

| Parameter | Default | Role and memory/compute tradeoff |
| --- | --- | --- |
| `max_precondition_dim` | `256` | Largest tensor axis included in matrix preconditioning (overrides library `10000`); longer axes fall back to elementwise scaling. In FP32, a 512-dim axis costs ~2 MiB and 1024-dim costs ~8 MiB per pair; raising it substantially increases VRAM usage and eigendecomposition cost |
| `precondition_frequency` | `10` | Optimizer steps between eigenbasis updates; higher values save compute, lower values adapt faster |
| `shampoo_beta` | Blank (uses 2nd beta) | Preconditioner EMA factor; default `betas=(0.95, 0.95)` |
| `normalize_gradient` / `correct_bias` / `precondition_1d` | Off / On / Off | RMS-normalizes updates, corrects zero-init bias, or preconditions 1D tensors (`train_norm`) within `max_precondition_dim` |

Project `weight_decay` defaults to `0` (written explicitly to override library `0.01`), and global `max_grad_norm` applies normally.

<a name="troubleshooting"></a>
## Troubleshooting and controlled comparisons

<span id="scenarios"></span>
<span id="ab-testing"></span>

| Observed symptom | Check first (data & setup) | Optimizer / LR action |
| --- | --- | --- |
| 1–5 image dataset memorizes pose or background early | Duplicate compositions; whether captions describe pose/background variations | Lower `AdamW8bit` LR (e.g. Anima `1e-5–1.5e-5`), save checkpoints more often, and pick an earlier epoch |
| Flat loss with weak likeness or poor prompt response | Trigger word, captions, preview prompt/CFG, and effective step count | Once data is verified, nudge LR up by `1.5×–2×` or extend total steps |
| Mixed-quality images cause isolated loss/gradient spikes | Locate blurred crops, extreme aspect ratios, or noisy captions in the spiking batch | Clean bad samples, then compare [`StableAdamW`](#stableadamw-options) or tighten `max_grad_norm` |
| `NaN / Inf` during training | Order-of-magnitude LR typos, precision flags, corrupted images, or broken resume state | Fix the root cause first rather than masking persistent divergence with aggressive clipping |
| Optimizer state triggers VRAM OOM | Resolution, batch size, latent/text caching, and preview memory | Move from full precision to `AdamW8bit` / `CAME`, then `PagedAdamW8bit` or `AdaFactor` |

**Controlled A/B rules**: follow the [controlled comparison procedure](timesteps.en-US.md#comparison-method). Initialize each optimizer fresh from the same base checkpoint, keeping dataset, captions, effective batch size (`batch size × accumulation × GPUs`), total update steps, and preview seeds identical. For optimizers on different LR scales (`AdamW8bit` vs `Lion`, `LoRA-Muon`, or `Prodigy`), find a working LR for each first and compare their best checkpoints at equal training budgets.

<a name="faq"></a>
## Frequently asked questions

**Why did the learning rate change automatically when I switched model type or optimizer?**

Automatic recommendations update values that are still at their schema default or a previous automatic recommendation; manual edits and imported values stay untouched. Switching to `Prodigy` or `ProdigyPlusScheduleFree` is the exception: every model type locks `learning_rate` to `1.0`.

**Why is Prodigy's learning rate locked to `1.0` on Anima, SDXL, MOSS-Image, and Krea 2?**

`Prodigy` uses D-adaptation, where `learning_rate` is only a base scaling factor. Both the sd-scripts and Krea 2 runtimes lock it to `1.0` so leftover rates like `1e-4` cannot stall training; scale the adaptive step size with [`d_coef`](#prodigy-options) instead.

**Why is `weight_decay` set to `0` in generated configs for `StableAdamW` and `SOAP`?**

Both upstream packages default to `0.01`, so this trainer explicitly writes `0` to match its LoRA baseline. Match `weight_decay` manually when running strict single-variable comparisons against `AdamW8bit` (`0.01`).

<a name="evidence"></a>
## Evidence and references

Defaults, auto-value rules, and argument contracts live in `backend/training/fields/optimizer_metadata.py`, `backend/training/config/optimizer_contracts.py`, `backend/training/fields/field_registry.py`, and `backend/training/fields/krea2_fields.py`; `LoRA-Muon` provenance is documented in `vendor/lora_muon/SOURCE.md`. Upstream references:

- [Anima model card](https://huggingface.co/circlestone-labs/Anima/blob/f7382c4bf9d7ffe4ceea593a0adbb470c56dd79b/README.md); [sd-scripts Anima training docs](https://github.com/kohya-ss/sd-scripts/blob/37a1cbbc5725ed2a3575506e7bd2001c9908ac92/docs/anima_train_network.md)
- [pytorch-optimizer](https://github.com/kozistr/pytorch_optimizer/tree/3d08fa02cb6617d4d12365ca0f7d643b72e8cbe8); [bitsandbytes optimizers](https://github.com/bitsandbytes-foundation/bitsandbytes/tree/a2b90e6eae31a958e6b4d85edf2cfb2b91e9ce29); [Transformers schedulers](https://github.com/huggingface/transformers/blob/71c6f699ac9b3f8fc42a6a3e9dc59034c349a678/src/transformers/optimization.py)
- [CAME paper](https://arxiv.org/abs/2307.02047) & [repo](https://github.com/yangluo7/CAME/tree/e77c5c022eaf71f1efb82a1433032cdcd5c52610); [Lion paper](https://arxiv.org/abs/2302.06675) & [repo](https://github.com/google/automl/tree/6a54c8741e7c3265d4547c4f35f47a0391122dc5/lion)
- [Prodigy paper](https://arxiv.org/abs/2306.06101); [Schedule-Free paper](https://arxiv.org/abs/2405.15682) & [repo](https://github.com/facebookresearch/schedule_free/tree/70785b53e778d0e872c0bbb75ff4ee54ee10c291)
- [Adan paper](https://arxiv.org/abs/2208.06677); [ADOPT paper](https://arxiv.org/abs/2411.02853); [MARS paper](https://arxiv.org/abs/2411.10438); [LoRA+ paper](https://arxiv.org/abs/2402.12354)
- [LoRA-RITE paper](https://arxiv.org/abs/2410.20625) & [repo](https://github.com/gkevinyen5418/LoRA-RITE/tree/d4186b6fedb39300d23c00ce0334db09719da9fc); [LoRA-Muon paper](https://arxiv.org/abs/2606.12921)
