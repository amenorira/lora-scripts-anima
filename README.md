<div align="center">

# lora-scripts-anima

_支持 Anima、SDXL、MOSS-Image 与 Krea 2 的本地 LoRA 训练工作台_

支持 **Windows / Linux** | **NVIDIA CUDA & AMD ROCm** | **中 / 英 / 日三语界面**

<p>
  <a href="https://github.com/amenorira/lora-scripts-anima"><img alt="GitHub 仓库星标" src="https://img.shields.io/github/stars/amenorira/lora-scripts-anima"></a>
  <a href="https://raw.githubusercontent.com/amenorira/lora-scripts-anima/main/LICENSE"><img alt="许可证：MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-red.svg"></a>
</p>

<p>
  <a href="https://github.com/amenorira/lora-scripts-anima/blob/main/README-en.md">English</a> |
  <a href="https://github.com/amenorira/lora-scripts-anima/blob/main/README-ja.md">日本語</a>
</p>

<p>
  <a href="#快速开始">快速开始</a> |
  <a href="#支持的模型与参考显存">支持模型</a> |
  <a href="#核心功能与界面一览">核心功能</a> |
  <a href="#pre-training-previews">训练前预览</a> |
  <a href="#训练参数指南">参数指南</a> |
  <a href="#启动参数与目录结构">启动参数</a>
</p>

![训练监控概览、硬件遥测与运行控制](docs/images/monitor-overview.zh-CN.jpg)

| 训练表单、步数计算与实时 TOML 预览 | 逐样本训练集诊断与高残差异常图排查 |
| :---: | :---: |
| ![训练表单与训练步数计算](docs/images/training-form.zh-CN.jpg) | ![训练集诊断总览](docs/images/dataset-diagnostics.zh-CN.jpg) |

<sub>覆盖模型断点下载、自动打标、AI 标注、标签编辑、正则图生成、LoRA Rank 调整、开训前可视化预览与训练中实时监控（图中样本与诊断为演示数据）。</sub>

</div>

---

## 快速开始

### 安装与启动

| 平台 | 获取方式 | 启动命令 |
|------|----------|----------|
| Windows（新手推荐） | 在 GitHub 点击 **Code → Download ZIP** 并完整解压 | 双击 `start.bat`（或终端运行 `.\start.bat`） |
| Windows / Linux | `git clone --depth 1 --no-tags https://github.com/amenorira/lora-scripts-anima.git` | Windows：`.\start.bat`<br>Linux：`bash start.sh` |

首次启动会自动探测本机显卡环境并列出具体安装包清单，确认后创建 `venv` 并完成安装（附加 `--quiet` / `-q` 可免交互自动安装）。终端打印 `READY / 服务已就绪` 后，在浏览器打开 **[http://127.0.0.1:12333](http://127.0.0.1:12333)**（若 12333 端口被占用，将自动改用 `30000–30020` 并在终端提示实际地址）。

### 环境要求

- **操作系统与 Python**：支持 64 位 Windows 与 Linux。Windows 首次运行可按提示为当前用户并行安装 64 位 Python 3.12（不影响已有 Python 与系统 PATH），ZIP 版还可自动安装 Git；Linux 请先安装 `git`、`python3.12` 及 `python3.12-venv`。
- **显卡与驱动**：
  - **NVIDIA（CUDA）**：需 **R580 或更新驱动**，启动器自动安装 **PyTorch 2.12.1 + CUDA 13.0**（支持 RTX 30 / 40 / 50 系列）。
  - **AMD（ROCm）**：Linux 自动安装 **PyTorch 2.12.1 + ROCm 7.2**（推荐 RDNA3 RX 7000 / RDNA4 RX 9000 / CDNA）；Windows 提供实验性单卡支持，需 **Windows 11 + Adrenalin 26.2.2 或更新驱动**（支持 RDNA3 RX 7900 等 / RDNA4 RX 9070 等 / Strix Halo），启动器自动安装 **ROCm 7.2.1 SDK + PyTorch 2.9.1 + ROCm 7.2.1** 与 `onnxruntime-directml`。
  - 同时存在 NVIDIA 独显与核显时自动优先 NVIDIA 独显；无独立训练显卡也可启动界面整理数据集与配置。

<details>
<summary>ZIP 仓库初始化、切换 dev 分支与环境重建说明</summary>

- **Windows ZIP 自动转 Git 仓库**：若目录中没有 `.git`，`start.bat` 会询问是否安装 Git for Windows 并初始化为跟踪 `main` 分支的可更新仓库（选推荐项即可）。有差异的旧源码会先备份至 `bootstrap-backups/<时间>.zip`，`venv`、`models`、`output`、`config`、`cache`、`logs` 等用户目录受保护不会被覆盖或清理；同步完成后启动器会自动重启一次并继续部署环境。同步开始前失败仅显示警告并继续启动；同步中途失败会停止启动并保留备份记录以便重试。
- **切换到 `dev` 分支**：浅克隆后首次切换到 `dev` 可执行：
  ```sh
  git remote set-branches --add origin dev
  git fetch origin
  git switch --track origin/dev
  ```
  后续可用 `git switch main` / `git switch dev` 切换；需要完整历史或标签时运行 `git fetch --unshallow` 或 `git fetch --tags`。
- **重建虚拟环境**：若现有 `venv` 由不兼容的 Python 版本创建，或将项目目录复制到不同显卡厂商的机器（如从 NVIDIA 机器复制到 AMD 机器）导致后端不匹配，重命名或删除项目下的 `venv` 目录后重新运行启动脚本即可重建干净环境（启动器会发出警告并停止启动，不会原地混装）。`ameCORE` 与 `sd-scripts` 共用主 `venv`（公共依赖见[项目依赖清单](requirements.txt)，厂商专属包由 `tools/runtime_profiles.py` 按后端管理）。

</details>

## 支持的模型与参考显存

| 底模 | 训练引擎 | 原生算法 | LyCORIS 算法 | 1024 分辨率参考显存（Batch 1） |
|------|----------|----------|--------------|-------------------------------|
| SDXL | [sd-scripts](https://github.com/kohya-ss/sd-scripts) | LoRA / LoHa / LoKr | [LoCon / LoHa / LoKr](https://github.com/KohakuBlueleaf/LyCORIS) | ≥ 8 GB |
| Anima | [sd-scripts](https://github.com/kohya-ss/sd-scripts) | LoRA / LoHa / LoKr | LoCon / LoHa / LoKr | ≈ 6.5 GB 起（bf16 + 梯度检查点） |
| MOSS-Image | [sd-scripts](https://github.com/kohya-ss/sd-scripts) | LoRA / LoHa / LoKr | — | ≈ 9–10 GB（ConvRot INT8，块交换可降至 ≈ 5.2 GB）/ ≈ 13.5 GB（bf16） |
| Krea 2 RAW DiT | ameCORE | LoRA | LoCon / LoHa / LoKr | 支持缩放 FP8 / ConvRot INT8 与块交换 |

- **基础模型一键下载**：启动后可在侧栏 **环境管理 → 模型库** 按组件核对并断点下载 Anima、Krea 2、MOSS-Image 所需主模型、VAE、文本编码器与预览加速 LoRA（默认保存至 `models/`）。
- **MOSS-Image**：可选训练 DiT 的文本输入投影与细化层，Qwen 文本编码器保持冻结。
- **Krea 2**：由内置训练核心 **ameCORE** 驱动，支持在线或磁盘缓存潜变量与 Qwen3-VL 文本特征，原生兼容实时运行控制、预览采样与训练集诊断。
- 不同显卡与块交换配置的实测数据见[显存与速度实测指南](docs/parameters/memory-optimization.zh-CN.md)。

## 核心功能与界面一览

### 1. 训练配置、优化器与 4 项训练前预览

- **分组表单与配置管理**：实时计算每轮样本与总步数并预览训练 TOML；可通过训练页边缘的环形悬浮按钮打开 **子集配置** 弹窗，集中调整各子集重复次数与时间步偏移；支持导出 YAML 配置、导入 YAML 与旧版扁平 TOML（自动忽略不支持的字段并提示），并可在 **训练记录** 回看历史运行与产物。
- **LyCORIS 适配器弹窗**：支持 LoCon / LoHa / LoKr，按算法动态展示专属参数，可选内核后端（`auto` / `Triton` / `TileLang` / `compile` / `Torch`）、LoRA+、DoRA 及按模块筛选训练目标（注意力、MLP、AdaLN 等）。
- **20+ 内置优化器**：涵盖 AdamW（含 8-bit / Paged）、StableAdamW、ADOPT、CAME、Adan、MARS、Lion（含 8-bit / Paged）、Prodigy、ProdigyPlusScheduleFree、RAdamScheduleFree、AdamWScheduleFree、AdaFactor、Muon、SOAP、LoRA-RITE，以及内置的 Automagic3 / Automagic4 / Automagic5、实验性 LoRA-Muon 与自适应优化器 **EmoSens v3.9.3**（位于 `vendor/emo_optimizer/`，按 Loss 变化自动调节步长并在日志提示停止时机；SDXL 默认 LR `1.0`，Anima / MOSS-Image / Krea 2 默认 `0.1`，`constant` 调度、预热 `0`，要求单卡、梯度累积 `1`、禁用 fp16，不支持 LoRA+ 与分量学习率），切换优化器时自动填入对应起始值并提示约束。
- **预览提示词编排**：采样预览支持设置质量词、正负向提示词，或直接从训练集标签中勾选编排。

| 预览采样与提示词设置 | 从训练集标签编排预览提示词 |
| --- | --- |
| ![预览采样与提示词设置](docs/images/preview-settings.zh-CN.jpg) | ![从训练集标签编辑预览提示词](docs/images/preview-prompts.zh-CN.jpg) |

<a id="pre-training-previews"></a>

**4 项训练前可视化预览**——开训前即可核对关键设置：
- **分桶与裁剪预览**：在数据集设置下点击 **「查看裁剪预览」**，检查原图尺寸、分桶分配、裁切区域与放大情况。
- **时间步分布预览**：查看概率密度、Loss 权重、高 / 中 / 低噪区间占比与中位时间步偏移（见[时间步指南](docs/parameters/timesteps.zh-CN.md)）。
- **学习率曲线预览**：按步读取预热、衰减与重启过程，切换查看 DiT 或文本编码器生效学习率（见[优化器与学习率调度指南](docs/parameters/optimizers.zh-CN.md)）。
- **矩阵结构与体积预览**：训练 Anima、MOSS-Image 或 Krea 2 时，按模块查看矩阵分解形状、生效 Rank / Alpha、参数量及**预计权重文件大小**（见[矩阵结构与文件大小指南](docs/parameters/matrix-preview.zh-CN.md)）。

| 时间步分布预览 | 学习率曲线预览 |
| --- | --- |
| ![时间步分布预览：概率密度曲线、Loss 权重与噪声区间占比](docs/images/timestep-preview.zh-CN.png) | ![学习率曲线预览：预热与余弦衰减曲线](docs/images/lr-preview.zh-CN.png) |

![矩阵结构预览：LoKr 的 Kronecker 分解与参数量](docs/images/shape-preview.zh-CN.png)

### 2. 实时监控、运行控制与样本 / 训练集诊断

- **硬件与曲线监控**：实时采集 NVIDIA / AMD GPU 利用率、显存、温度、功耗及 CPU / RAM 占用，集成 Loss 趋势分析、实时日志与内置 TensorBoard。
- **训练中运行控制**：`sd-scripts` 与 `ameCORE`（SDXL / Anima / MOSS-Image / Krea 2）训练途中均可随时暂停 / 恢复、立即保存权重或训练状态、手动触发预览采样，并支持从存档续训。
- **样本对比与训练集诊断**：按批次浏览并固定不同阶段的预览图进行横排对比；基于逐样本 Loss 记录按同时间步区间的**残差**与每轮下降斜率定位难学、漏标错标或裁切不当的异常图片，支持单图审片并直达标签编辑器。

| 训练样本浏览与生成信息 | 不同训练阶段的样本固定对比 |
| --- | --- |
| ![训练样本列表与预览侧栏](docs/images/sample-browser.zh-CN.jpg) | ![不同训练阶段的样本对比](docs/images/sample-comparison.zh-CN.jpg) |

![训练集诊断单图审片弹窗](docs/images/dataset-diagnostics-detail.zh-CN.jpg)

### 3. 数据集打标、清洗、正则图与 LoRA 调整（侧栏「工具」）

- **Tagger 打标器**：集成 WD EVA02-Large、WD ViT-Large、CL Tagger、Camie Tagger 与 [PixAI Tagger v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0)（本地 PyTorch 推理，支持画风分类，首次下载约 1.95 GB），支持单图检查、分类阈值调节与批量写入。
- **AI 标注**：独立工作区，对接兼容 OpenAI（Chat Completions / Responses）或 Anthropic Messages 协议的视觉模型接口，支持长 / 中 / 短多档位描述生成与未完成项补跑。
- **标签编辑器**：支持标签块与文本双视图、批量查找替换、增删去重、排序清理与版本历史还原，内置离线 **Danbooru 中文词典** 检索与悬浮释义卡。
- **正则图生成**：按提示词在本地批量采样生成正则化图片，支持中断续生、失败项重试与单图重新生成。
- **LoRA Rank 调整**：支持 `.safetensors`、`.pt`、`.pth`、`.ckpt` 的固定 Rank（降秩或补零升秩）与动态 Rank（按 Frobenius 保留率、奇异值累计或比值）调整及精度转换，提供逐层奇异值分析、目标文件大小反推与交互式分布图表。

### 4. 环境管理、注意力加速与桌面体验（侧栏「环境管理」）

- **运行环境与模型库**：查看 Python / PyTorch / GPU 后端（CUDA / ROCm）及 `sd-scripts`、`ameCORE`、`LyCORIS` 就绪状态，一键下载基础模型与离线标签词典。
- **注意力与训练加速**：
  - **Anima / MOSS-Image / Krea 2**：共用 `attn_mode`（`torch` / `flash` / `xformers`）与 `split_attn`，默认使用 `torch`（PyTorch SDPA；AMD ROCm 已通过内置 SDPA / AOTriton 提供 FlashAttention 加速，Windows ROCm 训练时自动启用 `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`）。NVIDIA CUDA 用户如需独立加速包，可在环境管理页一键安装 FlashAttention 2、xFormers 或 **MOSS 文本加速（FLA + Conv1D）**（AMD ROCm 自动回退纯 PyTorch 原生实现，可正常训练）。
  - **SDXL**：可在性能优化中按环境启用 `sdpa`（AMD ROCm 默认）或 `xformers`（NVIDIA CUDA）。
- **多语言与桌面主题**：支持简体中文、English、日本語界面与内置参数说明（自动识别浏览器语言并保存偏好），提供浅色、深色、ComfyUI 三种主题及后端连接状态指示。
- **首页更新日志与内置更新器**：首页采用双栏布局浏览全部历史版本与跨版本更新汇总，并集成只读更新检查与更新重启入口（详见[后续更新](#后续更新)）。

## 训练参数指南

内置参数文档位于 `docs/parameters/`（也可在界面侧栏 **参数说明** 中按章节、参数名与正文检索，或在表单字段旁弹窗查阅、跳转 **完整文档** 并放大文档截图）：

- [网络参数指南](docs/parameters/network-parameters.zh-CN.md)：LoRA / LoHa / LoKr 算法选型、Rank / Alpha、DoRA、MOSS 文本投影层与 Krea 2 目标模块
- [LoRA+ 指南](docs/parameters/lora-plus.zh-CN.md)：上下矩阵分设学习率的原理、推荐倍率、优化器兼容性与效果判断
- [AdaLN 调制层指南](docs/parameters/adaln.zh-CN.md)：调制层作用、原生网络与 LyCORIS 默认包含范围差异及适用场景
- [矩阵结构与文件大小指南](docs/parameters/matrix-preview.zh-CN.md)：逐模块矩阵形状、参数量对齐方法、支持边界与保存体积估算
- [优化器与学习率调度指南](docs/parameters/optimizers.zh-CN.md)：5 个分组快速选型、各底模初始学习率、调度器对比与专属参数
- [时间步指南](docs/parameters/timesteps.zh-CN.md)：流匹配时间步采样、高 / 中 / 低噪学习目标、Loss 权重与子集采样偏移
- [显存与速度实测指南](docs/parameters/memory-optimization.zh-CN.md)：不同显存档位推荐配置、梯度检查点跳过块数、限制显存占用、ConvRot INT8 与块交换实测
- [训练集诊断指南](docs/parameters/dataset-diagnostics.zh-CN.md)：逐样本残差与斜率 6 态判定、区域着色筛选与异常图片排查流程

## 日常更新与远程访问

### 后续更新

- **内置更新器（推荐）**：通过 `start.bat` 或 `start.sh` 启动且位于官方 Git 仓库时，可在首页顶栏或 **通用设置 → 应用更新** 中检查更新，在首页预览跨版本三语更新日志，并在上述入口或左下角状态弹窗中点击 **更新并重启**。
  - **检测与重启流程**：后台检查在缓存目录内只读进行，不会改动主仓库；点击更新后由启动器接管，完成分支快进合并、按需同步 Python 依赖并自动重启，页面在服务就绪后自动刷新。
  - **安全保护条件**：存在运行中任务、已跟踪文件的本地修改、分支分叉或未认证的远程连接（需本机访问或开启 `--auth`）时会自动阻止更新。
  - **自动检查与 ZIP 版**：自动检查频率可在 **通用设置 → 应用更新** 设为每次启动时、每 6 小时（默认）、每天、每周或关闭；ZIP 解压版同样支持轻量新版本检测。
- **手动更新**：更新前请先关闭训练器。Windows 用户双击 **`update.bat`**，更新完成后运行 `start.bat`；Linux 或手动更新在项目根目录执行 `git pull --ff-only`。更新仅快进当前分支，不会覆盖 `config/`、`models/`、`train/`、`output/` 等用户目录；遇到源码本地修改、暂存改动或分支分叉时会自动停止。

<details>
<summary>旧版配置保留与跨目录升级说明</summary>

默认配置模板位于 `tools/defaults/`，启动时仅补建缺失文件，不会覆盖已有配置。旧版曾纳入跟踪的采样提示词与 Accelerate 配置在升级时会先自动备份并原样保留。若早期下载的旧目录没有 `update.bat`，可在 PowerShell 运行 `& "新ZIP目录\update.bat" "--bootstrap-root=旧项目目录绝对路径"` 直接完成迁移，无需替换旧环境。

</details>

### 远程访问与慢速连接

通过 SSH 远程访问时只需转发 GUI 端口；在 GUI 地址末尾加上 `/tensorboard/` 即可打开内置 TensorBoard（如 `http://127.0.0.1:12333/tensorboard/`，本地转发端口不同时请替换为对应端口；启动异常可查看 `logs/tensorboard.log`）。

若远程加载预览图拖慢实时状态更新，可在 **通用设置 → 慢速远程连接兼容** 中开启逐张加载缩略图。未手动更改时，若浏览器报告低速网络或省流量模式，该项将默认开启。

## 启动参数与目录结构

可在启动脚本后附加参数，例如 `.\start.bat --listen` 或 `bash start.sh --port 12345`。

需要为局域网访问设置密码时，用 `.\start.bat --listen --auth "用户名:密码"` 启动（或通过 `--auth-file` 凭据文件 / `ANIMA_AUTH` 环境变量传入，避免密码出现在终端历史和进程列表中），打开面板后按浏览器提示登录。单独使用 `--listen` 时，能连接此端口的设备均可操作训练面板。通过不受信任的网络访问时，请使用 HTTPS 反向代理或 SSH 隧道加密连接。

<details>
<summary>查看全部启动参数</summary>

| 参数名称 | 适用范围 | 类型 | 默认值 | 说明 |
|---------|----------|------|--------|------|
| `--host` | 后端服务 | str | `"127.0.0.1"` | Web 服务监听主机名 |
| `--port` | 后端服务 | int | `12333` | Web 服务监听端口（未显式指定且占用时回退至 `30000–30020`；显式指定时启用严格端口） |
| `--strict-port` | 后端服务 | bool | `false` | 目标端口被占用时直接报错退出，不自动回退 |
| `--listen` | 后端服务 | bool | `false` | 监听 `0.0.0.0`，允许局域网或外部访问 |
| `--auth` | 后端服务 | str | 未启用 | 为面板、API、WebSocket 和 TensorBoard 代理启用 HTTP Basic 认证。格式为 `用户名:密码`，适用于所有监听地址 |
| `--auth-file` | 后端服务 | str | 未启用 | 从文件首个非空行读取 `用户名:密码` 作为 HTTP Basic 认证凭据 |
| `--data-dir` | 后端服务 | str | 项目根目录 | 指定 `models`、`train`、`output`、`config`、`logs` 的外部数据根目录（也可用环境变量 `ANIMA_DATA_DIR`） |
| `--root-path` | 后端服务 | str | 空 | 反向代理子路径前缀，如 `/proxy/12333`（也可用环境变量 `ANIMA_ROOT_PATH`） |
| `--forwarded-allow-ips` | 后端服务 | str | `"127.0.0.1"` | 信任 `X-Forwarded-*` 请求头的代理 IP（也可用环境变量 `ANIMA_FORWARDED_ALLOW_IPS`） |
| `--skip-prepare-environment` | 后端服务 | bool | `false` | 跳过启动时的运行环境依赖检查与修复 |
| `--skip-prepare-onnxruntime` | 后端服务 | bool | `false` | 仅跳过 ONNX Runtime（CUDA / DirectML / CPU）的安装检查 |
| `--disable-tensorboard` | 后端服务 | bool | `false` | 不随 GUI 启动内置 TensorBoard |
| `--tensorboard-port` | 后端服务 | int | `0` | 内部 TensorBoard 端口，`0` 为自动分配（通过 `/tensorboard/` 访问） |
| `--dev` | 后端服务 | bool | `false` | 开发者模式（启用 CORS 与热重载） |
| `--backend` | 启动脚本 | str | `auto` | 指定 GPU 加速后端：`auto` / `cuda` / `rocm`（也可用环境变量 `ANIMA_GPU_BACKEND`） |
| `--quiet` / `-q` | 启动脚本 | bool | `false` | 免交互自动创建 `venv` 并安装依赖；默认跳过可选的 Git 修复提示 |
| `--skip-runtime-sync` | 启动脚本 | bool | `false` | 跳过启动前对兼容 GPU PyTorch（`>=2.9.1` CUDA / ROCm）的同步覆盖（也可用 `ANIMA_SKIP_RUNTIME_SYNC=1`） |
| `--venv` | Linux 启动器 | str | `./venv` | 指定虚拟环境目录路径（也可用环境变量 `ANIMA_VENV_DIR`） |
| `--use-system-python` | Linux 启动器 | bool | `false` | 直接复用系统 Python 3.12 而不创建/使用项目 `venv`（也可用 `ANIMA_USE_SYSTEM_PYTHON=1`） |
| `--setup-git` | Windows 启动器 | bool | `false` | 非交互执行推荐的 Git 安装与 ZIP 仓库初始化 |
| `--skip-git-setup` | Windows 启动器 | bool | `false` | 本次启动跳过 Git 安装与仓库初始化提示 |

</details>

### 常用用户目录

- `models/` — 基础模型、VAE、文本编码器与预览加速 LoRA 默认存放目录
- `train/` — 训练数据集（图片与同名标注文件）默认目录
- `output/` — 训练产出的权重、续训存档、采样预览与运行记录
- `config/` — 自动保存的表单草稿、预设与本地配置
- `logs/` — 应用日志（`anima.log`）与 `tensorboard.log`

<details>
<summary>查看完整项目与源码目录树</summary>

```text
lora-scripts-anima/
├── models/ / train/ / output/  ← 模型、训练集与训练输出目录（受保护用户数据）
├── config/ / logs/             ← 本地配置草稿与运行日志
├── amecore/                    ← 内置高性能训练核心（Krea 2）
├── vendor/
│   ├── sd-scripts/             ← Anima / SDXL / MOSS-Image 训练引擎（固定上游快照）
│   ├── lycoris/                ← LyCORIS 适配器后端（固定上游快照）
│   ├── emo_optimizer/          ← EmoSens v3.9.3 自适应优化器
│   ├── automagic_optimizer/    ← Automagic3 / Automagic4 / Automagic5 自适应优化器
│   └── lora_muon/              ← LoRA-Muon 实验性优化器
├── backend/                    ← FastAPI 后端
│   ├── server/                 ← 应用装配、HTTP 路由、静态资源与代理
│   ├── core/                   ← 实时任务协调、安装任务生命周期与内置更新器
│   ├── training/               ← 字段注册表、配置校验、数据集估算、缓存与进程执行
│   ├── monitor/                ← 训练监控、样本对比、历史记录与训练集诊断
│   ├── tensorboard/            ← 内置 TensorBoard 服务、插件与界面集成
│   ├── tageditor/              ← 标签编辑器后端
│   ├── tagger/                 ← 自动打标（WD / CL / Camie / PixAI）与 AI 标注接口
│   ├── regularization/         ← 正则图生成、采样与任务恢复
│   ├── lora_resize/            ← LoRA Rank 调整与逐层奇异值分析
│   └── gui.py                  ← GUI 服务入口（由启动脚本调用）
├── frontend/                   ← Alpine.js SPA 前端
│   ├── js/                     ← 按模块组织的脚本（app / training / monitor / environment / tagger / tag-editor / tag-dictionary / regularization / lora-resize / docs / shared）
│   ├── templates/              ← 按需加载的工作区 HTML 模板
│   ├── tensorboard/            ← TensorBoard 启动、主题与时间步图表
│   └── css/ / i18n/ / assets/   ← 样式、三语词条与静态资源
├── docs/                       ← 内置参数指南（docs/parameters/）与界面截图
├── tools/                      ← 启动引导、运行时 Profile、加速器安装与工具（开发脚本位于 tools/dev/）
├── tests/                      ← 后端回归与前端交互测试
├── start.bat / start.sh        ← Windows / Linux 一键启动脚本
├── update.bat                  ← Windows 一键快进更新脚本
└── requirements.txt            ← 全项目公共依赖清单（PyTorch 与厂商专属包由 tools/runtime_profiles.py 管理）
```

</details>

## 致谢

- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) — Anima / SDXL / MOSS-Image 训练引擎
- [KohakuBlueleaf/LyCORIS](https://github.com/KohakuBlueleaf/LyCORIS) — LoCon / LoHa / LoKr 训练算法与适配器支持
- [Akegarasu/lora-scripts](https://github.com/Akegarasu/lora-scripts) — 早期设计参考

## 许可证

本项目以 [MITNC-1.0（MIT + NO CLAUDE）许可证](LICENSE)（`LicenseRef-MITNC-1.0`）发布。本许可证仅适用于本项目原创源码与文档，不限制用户自行训练产出的模型权重或数据集。`vendor/`、`frontend/js/vendor/` 及 `frontend/assets/fonts/` 下的第三方组件各自保留其原始许可证（Apache-2.0 / MIT / BSD-3-Clause / SIL OFL 1.1 等）。
