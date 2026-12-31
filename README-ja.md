<div align="center">

# lora-scripts-anima

_Anima・SDXL・MOSS-Image・Krea 2 対応のローカル LoRA 学習ワークベンチ_

**Windows / Linux** | **NVIDIA CUDA & AMD ROCm** | **日本語 / 中文 / English**

<p>
  <a href="https://github.com/amenorira/lora-scripts-anima"><img alt="GitHub スター数" src="https://img.shields.io/github/stars/amenorira/lora-scripts-anima"></a>
  <a href="https://raw.githubusercontent.com/amenorira/lora-scripts-anima/main/LICENSE"><img alt="ライセンス：MITNC-1.0" src="https://img.shields.io/badge/License-MITNC--1.0-red.svg"></a>
</p>

<p>
  <a href="https://github.com/amenorira/lora-scripts-anima/blob/main/README.md">中文</a> |
  <a href="https://github.com/amenorira/lora-scripts-anima/blob/main/README-en.md">English</a>
</p>

<p>
  <a href="#クイックスタート">クイックスタート</a> |
  <a href="#対応モデルと目安-vram">対応モデル</a> |
  <a href="#主な機能と画面ツアー">主な機能</a> |
  <a href="#pre-training-previews">学習前プレビュー</a> |
  <a href="#学習パラメータガイド">ガイド</a> |
  <a href="#起動引数とディレクトリ構成">起動引数</a>
</p>

![学習モニター概要・ハードウェア監視・実行制御](docs/images/monitor-overview.ja-JP.jpg)

| 学習フォーム・ステップ数計算・リアルタイム TOML プレビュー | サンプル別データセット診断・高残差画像の抽出 |
| :---: | :---: |
| ![学習フォームとステップ数の計算](docs/images/training-form.ja-JP.jpg) | ![データセット診断の概要](docs/images/dataset-diagnostics.ja-JP.jpg) |

<sub>モデル取得、自動タグ付け、AI キャプション、タグ一括編集、正則化画像生成、LoRA ランク調整、事前プレビュー、リアルタイム監視までを 1 つのローカル画面に統合（画面のサンプルと診断はデモ用です）。</sub>

</div>

---

## クイックスタート

### インストールと起動

| OS | 入手方法 | 起動コマンド |
|----|----------|--------------|
| Windows（初心者向け） | GitHub で **Code → Download ZIP** を選び、すべて展開 | `start.bat` をダブルクリック（またはターミナルで `.\start.bat`） |
| Windows / Linux | `git clone --depth 1 --no-tags https://github.com/amenorira/lora-scripts-anima.git` | Windows：`.\start.bat`<br>Linux：`bash start.sh` |

初回起動時は検出された GPU 環境と導入パッケージ一覧を表示し、確認後に仮想環境 `venv` の作成と依存パッケージの導入を行います（`--quiet` / `-q` を付けると確認なしで自動実行します）。ターミナルに `READY / 服务已就绪` と表示されたら、ブラウザで **[http://127.0.0.1:12333](http://127.0.0.1:12333)** を開いてください（ポート 12333 が使用中の場合は `30000〜30020` の空きポートへ自動変更し、URL をターミナルに表示します）。

### 動作環境

- **OS と Python**：64 ビット版 Windows または Linux。Windows では初回起動時に、案内に従って現在のユーザー向けに 64 ビット版 Python 3.12 を既存環境や `PATH` に影響させず導入でき、ZIP 版では Git も導入できます。Linux では事前に `git`、`python3.12`、`python3.12-venv` をインストールしてください。
- **GPU とドライバ**：
  - **NVIDIA（CUDA）**：**R580 以降のドライバ**が必要です。起動スクリプトは RTX 30 / 40 / 50 シリーズに対応する **PyTorch 2.12.1 + CUDA 13.0** を導入します。
  - **AMD（ROCm）**：Linux では **PyTorch 2.12.1 + ROCm 7.2**（RDNA3 RX 7000 / RDNA4 RX 9000 / CDNA 推奨）を導入します。Windows では **Windows 11 + Adrenalin 26.2.2 以降**（RDNA3 RX 7900 等 / RDNA4 RX 9070 等 / Strix Halo）向けに実験的な単一 GPU 対応を提供し、**ROCm 7.2.1 SDK + PyTorch 2.9.1 + ROCm 7.2.1** と `onnxruntime-directml` を自動導入します。
  - NVIDIA 外部 GPU と内蔵 GPU が共存する場合は自動的に NVIDIA CUDA を優先します。対応 GPU がない環境でも GUI を起動してデータセットや設定を編集できます。

<details>
<summary>ZIP 版の Git 初期化・dev ブランチへの切り替え・venv の再構築</summary>

- **Windows ZIP 版の自動リポジトリ初期化**：フォルダ内に `.git` がない場合、`start.bat` は Git for Windows の導入と `main` ブランチを追跡する更新可能なリポジトリへの初期化を提案します（推奨の選択肢を選んでください）。差分のある古いソースファイルは先に `bootstrap-backups/<日時>.zip` へ退避し、`venv`・`models`・`output`・`config`・`cache`・`logs` などのユーザーデータは保護されます。同期完了後、起動スクリプトが自動的に一度再起動してから `venv` を構築します。同期開始前に失敗した場合は警告のみ表示して起動を続行し、同期途中に失敗した場合は起動を停止して再試行用にバックアップ記録を保持します。
- **`dev` ブランチへの切り替え**：浅いクローンから初めて `dev` へ切り替える際は次のコマンドを実行します。
  ```sh
  git remote set-branches --add origin dev
  git fetch origin
  git switch --track origin/dev
  ```
  以降は `git switch main` / `git switch dev` で切り替えられます。完全な履歴は `git fetch --unshallow`、タグは `git fetch --tags` で取得できます。
- **`venv` の作り直し**：非対応バージョンの Python で作成した `venv` がある場合や、プロジェクトフォルダを別メーカーの GPU 環境（例：NVIDIA → AMD）へコピーしてバックエンドが不一致となった場合は、`venv` フォルダの名前を変更または削除して起動スクリプトを再実行してください（既存環境への混在インストールは行わず、警告を表示して起動を停止します）。`ameCORE` と `sd-scripts` はメインの `venv` を共有します（共通依存は [依存パッケージ一覧](requirements.txt)、ベンダー別パッケージは `tools/runtime_profiles.py` で管理）。

</details>

## 対応モデルと目安 VRAM

| ベースモデル | 学習エンジン | ネイティブ方式 | LyCORIS 方式 | 1024 解像度の目安 VRAM（Batch 1） |
|--------------|--------------|----------------|--------------|------------------------------------|
| SDXL | [sd-scripts](https://github.com/kohya-ss/sd-scripts) | LoRA / LoHa / LoKr | [LoCon / LoHa / LoKr](https://github.com/KohakuBlueleaf/LyCORIS) | 8 GB 以上 |
| Anima | [sd-scripts](https://github.com/kohya-ss/sd-scripts) | LoRA / LoHa / LoKr | LoCon / LoHa / LoKr | 約 6.5 GB〜（bf16 + 勾配チェックポイント） |
| MOSS-Image | [sd-scripts](https://github.com/kohya-ss/sd-scripts) | LoRA / LoHa / LoKr | — | 約 9〜10 GB（ConvRot INT8、ブロックスワップで約 5.2 GB まで削減可）/ 約 13.5 GB（bf16） |
| Krea 2 RAW DiT | ameCORE | LoRA | LoCon / LoHa / LoKr | スケール付き FP8 / ConvRot INT8・ブロックスワップ対応 |

- **ベースモデルのワンクリック取得**：起動後、サイドバー **環境 → モデル** からコンポーネント単位で配置状況を確認し、Anima・Krea 2・MOSS-Image のメインモデル、VAE、テキストエンコーダ、プレビュー用 LoRA を `models/` へレジューム対応で直接ダウンロードできます。
- **MOSS-Image**：Qwen テキストエンコーダを凍結したまま、DiT のテキスト入力射影層とリファイナ層を任意で学習対象に含められます。
- **Krea 2**：内蔵学習エンジン **ameCORE** で動作し、オンライン / ディスクの潜在変数・Qwen3-VL テキストキャッシュ、リアルタイム実行制御、プレビューサンプリング、データセット診断に対応します。
- GPU やブロックスワップ別の実測値は [VRAM と速度の実測ガイド](docs/parameters/memory-optimization.ja-JP.md) を参照してください。

## 主な機能と画面ツアー

### 1. 学習設定・オプティマイザ・4 種類の事前プレビュー

- **グループ別フォームと設定管理**：ステップ数計算と生成される TOML をリアルタイムに確認しながら編集でき、学習画面端の円形フローティングボタンから **サブセット設定** モーダルを開いて、各サブセットの繰り返し回数やタイムステップオフセットをまとめて調整できます。YAML エクスポートや YAML / 旧フラット TOML のインポート（未対応項目の通知付き）に対応し、過去の実行は **学習履歴** から確認できます。
- **LyCORIS アダプタ設定**：LoCon / LoHa / LoKr に対応し、カーネルバックエンド（`auto` / `Triton` / `TileLang` / `compile` / `Torch`）、LoRA+、DoRA、対象モジュール（Attention、MLP、AdaLN など）の絞り込みを設定できます。
- **20 種類以上のオプティマイザ**：AdamW（標準 / 8-bit / Paged）、StableAdamW、ADOPT、CAME、Adan、MARS、Lion（標準 / 8-bit / Paged）、Prodigy、ProdigyPlusScheduleFree、RAdamScheduleFree、AdamWScheduleFree、AdaFactor、Muon、SOAP、LoRA-RITE に加え、内蔵の Automagic3 / Automagic4 / Automagic5、実験的な LoRA-Muon、適応型の **EmoSens v3.9.3**（`vendor/emo_optimizer/` 収録。損失変化に応じて学習率を自動調整し停止目安をログ表示。既定値は SDXL `1.0`、Anima / MOSS-Image / Krea 2 `0.1`、`constant` スケジューラ・ウォームアップ `0`、単一 GPU・勾配累積 `1`・fp16 無効が必須、LoRA+・コンポーネント別学習率は非対応）を搭載しています。切り替え時は既定の開始値を自動入力し、制約事項を案内します。
- **プレビュープロンプト編集**：品質・ポジティブ・ネガティブプロンプトの直接入力に加え、学習データのタグから選択・並べ替えできます。

| プレビューのサンプリングとプロンプト設定 | 学習データのタグからプロンプトを編集 |
| --- | --- |
| ![プレビューのサンプリングとプロンプトの設定](docs/images/preview-settings.ja-JP.jpg) | ![学習データのタグからプレビュープロンプトを編集](docs/images/preview-prompts.ja-JP.jpg) |

<a id="pre-training-previews"></a>

**4 種類の学習前プレビュー**で開始前に設定を確認できます：
- **バケットとトリミングのプレビュー**：データセット設定の **「トリミングをプレビュー」** から、元画像サイズ、バケット割り当て、トリミング範囲、拡大の有無を事前確認できます。
- **タイムステップ分布プレビュー**：確率密度、損失の重み、高・中・低ノイズ領域の割合と中央値シフトを確認できます（詳しくは [タイムステップガイド](docs/parameters/timesteps.ja-JP.md)）。
- **学習率曲線プレビュー**：ウォームアップ・減衰・リスタート推移や DiT / テキストエンコーダ別の学習率を確認できます（詳しくは [オプティマイザとスケジューラのガイド](docs/parameters/optimizers.ja-JP.md)）。
- **行列構造とファイルサイズのプレビュー**：Anima / MOSS-Image / Krea 2 でモジュール別の行列形状、実効 Rank / Alpha、パラメータ数、**推定重みファイルサイズ**を確認できます（詳しくは [行列構造とファイルサイズのガイド](docs/parameters/matrix-preview.ja-JP.md)）。

| タイムステップ分布プレビュー | 学習率曲線プレビュー |
| --- | --- |
| ![タイムステップ分布プレビュー：確率密度、損失の重み、ノイズ領域の割合](docs/images/timestep-preview.ja-JP.jpg) | ![学習率曲線プレビュー：ウォームアップとコサイン減衰](docs/images/lr-preview.ja-JP.jpg) |

![行列構造プレビュー：LoKr のクロネッカー分解とパラメータ数](docs/images/shape-preview.ja-JP.jpg)

### 2. リアルタイム監視・実行制御・サンプル / データセット診断

- **リソースと損失の監視**：NVIDIA / AMD GPU の使用率・VRAM・温度・消費電力、CPU / RAM 使用率、損失推移の診断、リアルタイムログ、内蔵 TensorBoard を統合しています。
- **学習中の実行制御**：`sd-scripts` と `ameCORE`（SDXL / Anima / MOSS-Image / Krea 2）の学習中はいつでも一時停止・再開、重みや学習状態の即時保存、手動プレビュー生成を実行でき、保存済み状態からの再開も全 4 モデルに対応します。
- **サンプル比較とデータセット診断**：段階ごとのサンプルを固定して並べ比べられるほか、サンプル別損失ログに基づき同じノイズ区間での**残差**とエポックごとの傾きから学習しにくい画像やタグ・トリミング不備を特定し、タグ編集へ直接移動できます。

| 学習サンプル一覧と生成情報 | 学習段階ごとのサンプル比較 |
| --- | --- |
| ![学習サンプル一覧とプレビューのサイドバー](docs/images/sample-browser.ja-JP.jpg) | ![異なる学習段階のサンプル比較](docs/images/sample-comparison.ja-JP.jpg) |

![データセット診断の画像別詳細](docs/images/dataset-diagnostics-detail.ja-JP.jpg)

### 3. タグ付け・AI キャプション・正則化・LoRA 調整（サイドバー「ツール」）

- **Tagger**：WD EVA02-Large、WD ViT-Large、CL Tagger、Camie Tagger、[PixAI Tagger v1.0](https://huggingface.co/pixai-labs/pixai-tagger-v1.0)（ローカル PyTorch 推論・スタイルタグ対応、初回のみ約 1.95 GB を取得）を統合し、1 枚単位の確認、カテゴリ別のしきい値調整、一括出力を行えます。
- **AI キャプション**：独立したワークスペースから OpenAI 互換（Chat Completions / Responses）や Anthropic Messages プロトコルの画像対応 API に接続し、複数の長さプリセットによる生成や未完了分の追加生成を行えます。
- **タグ編集**：タグチップとテキストの切り替え、一括検索・置換、重複除去、並べ替え、クリーンアップ、編集履歴からの復元に加え、オフライン **Danbooru 中国語辞書** 検索とホバーカードを備えています。
- **正則化画像の生成**：プロンプトからローカルで正則化画像を一括生成でき、中断からの再開、失敗項目の再試行、1 枚単位の再生成に対応します。
- **LoRA ランク調整**：`.safetensors`・`.pt`・`.pth`・`.ckpt` の固定ランク（圧縮・ゼロ埋め拡張）および動的ランク（Frobenius 保持率、特異値の累積・比率）調整と精度変換に対応し、層別特異値解析、目標ファイルサイズからのしきい値逆算、対話型グラフを備えています。

### 4. 実行環境・Attention 高速化・デスクトップ体験（サイドバー「環境」）

- **実行環境とモデル**：Python / PyTorch / GPU バックエンド（CUDA / ROCm）や `sd-scripts`、`ameCORE`、`LyCORIS` の準備状態を確認し、ベースモデルやオフライン辞書をレジューム対応で直接取得できます。
- **Attention と学習の高速化**：
  - **Anima / MOSS-Image / Krea 2**：`attn_mode`（`torch` / `flash` / `xformers`）と `split_attn` を共通で使用し、既定値は `torch` です（PyTorch SDPA。AMD ROCm では組み込みの SDPA / AOTriton による FlashAttention 高速化に対応し、Windows ROCm 学習時は `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` を自動で有効化します）。NVIDIA CUDA 環境では「環境」画面から外部 FlashAttention 2・xFormers や **MOSS テキスト高速化（FLA + Conv1D）** を追加導入できます（AMD ROCm の MOSS 学習は自動で PyTorch ネイティブ実装にフォールバックします）。
  - **SDXL**：パフォーマンス設定で `sdpa`（AMD ROCm 既定）または `xformers`（NVIDIA CUDA）を有効化できます。
- **多言語 UI とテーマ**：日本語・中国語・英語の UI と内蔵ガイド（ブラウザ言語の自動検出と設定保存に対応）、ライト・ダーク・ComfyUI の 3 テーマ、バックエンド接続状態の表示を備えています。
- **更新履歴と内蔵アップデータ**：ホーム画面の 2 カラム構成で全バージョンの履歴や複数バージョン横断の要約を閲覧できるほか、リポジトリを変更しない更新確認と自動再起動付きの更新に対応します（詳しくは[更新方法](#更新方法)）。

## 学習パラメータガイド

詳細なガイドは `docs/parameters/` に収録しており、サイドバーの **パラメータガイド** から見出し・パラメータ名・本文を検索できるほか、各設定項目のヘルプモーダルからも参照や **全文を開く** からの移動、スクリーンショットの拡大表示ができます。

- [ネットワークパラメータガイド](docs/parameters/network-parameters.ja-JP.md)：LoRA / LoHa / LoKr の比較、Rank / Alpha、DoRA、MOSS テキスト層、Krea 2 対象モジュール
- [LoRA+ ガイド](docs/parameters/lora-plus.ja-JP.md)：上下行列で学習率を分ける仕組み、推奨倍率、オプティマイザ互換性、効果の見極め方
- [AdaLN モジュレーション層ガイド](docs/parameters/adaln.ja-JP.md)：モジュレーション層の役割、ネイティブと LyCORIS の既定範囲の違い、有効化が適する場面
- [行列構造とファイルサイズのガイド](docs/parameters/matrix-preview.ja-JP.md)：モジュール別の行列形状、アルゴリズム間のパラメータ数の揃え方、対応範囲、保存容量の推定
- [オプティマイザとスケジューラのガイド](docs/parameters/optimizers.ja-JP.md)：5 グループ別の選び方、モデル別の初期学習率、スケジューラ比較、専用オプション
- [タイムステップガイド](docs/parameters/timesteps.ja-JP.md)：flow matching のサンプリング、高・中・低ノイズ域の役割、損失の重み、サブセットオフセット
- [VRAM と速度の実測ガイド](docs/parameters/memory-optimization.ja-JP.md)：VRAM 容量別の推奨設定、勾配チェックポイントの部分スキップ、VRAM 使用量の制限、ConvRot INT8、ブロックスワップ実測値
- [データセット診断ガイド](docs/parameters/dataset-diagnostics.ja-JP.md)：サンプル別の残差と傾きによる 6 段階判定、領域着色フィルタ、問題画像の確認手順

## 更新方法とリモート接続

### 更新方法

- **内蔵アップデータ（推奨）**：公式 Git リポジトリから `start.bat` または `start.sh` で起動している場合、ホーム画面上部または **一般設定 → アプリの更新** から更新確認を行い、ホーム画面で複数バージョンにまたがる 3 言語の更新履歴をプレビューできます。**更新して再起動** はこれらの画面または左下のステータス詳細から実行できます。
  - **確認と再起動の流れ**：確認処理はキャッシュ内のみで完結し、リポジトリのファイルは変更しません。適用時は起動スクリプトへ引き継いでブランチのファストフォワード、必要に応じた Python 依存関係の同期、自動再起動を行い、準備完了後にブラウザが自動で再読み込みされます。
  - **安全ブロック条件**：実行中のタスク、追跡中ファイルのローカル変更、ブランチの分岐がある場合、または未認証のリモート接続時（ローカル接続または `--auth` が必要）は安全のため更新がブロックされます。
  - **自動確認と ZIP 版**：自動確認の頻度は **一般設定 → アプリの更新** で「起動ごと」「6 時間ごと（既定）」「毎日」「毎週」「オフ」から選べます。ZIP 展開版でも軽量な新バージョン確認に対応します。
- **手動更新**：更新前に本ツールを終了してください。Windows では **`update.bat`** をダブルクリックし、完了後に `start.bat` を起動します。Linux または手動更新ではプロジェクトのルートフォルダで `git pull --ff-only` を実行します。更新処理は現在のブランチをファストフォワードで進め、`config/`・`models/`・`train/`・`output/` などのユーザーデータは変更しません。追跡中のソースに未コミット・ステージ済みの変更や履歴の分岐がある場合は安全のため停止します。

<details>
<summary>旧設定の引き継ぎと旧フォルダからの移行</summary>

初期設定のテンプレートは `tools/defaults/` にあり、起動時は不足している設定ファイルのみを作成します。過去に Git 管理対象だったサンプルプロンプトや Accelerate 設定は、更新時に自動バックアップしたうえで元の内容を保持します。`update.bat` がない古いフォルダを更新する場合は、PowerShell で `& "新ZIPフォルダ\update.bat" "--bootstrap-root=旧プロジェクトの絶対パス"` を実行すると、仮想環境を作り直さずに移行できます。

</details>

### リモート接続と低速回線

SSH 経由で利用する場合は GUI のポートのみを転送します。URL の末尾に `/tensorboard/` を付けると内蔵 TensorBoard を開けます（例：`http://127.0.0.1:12333/tensorboard/`。ローカル側の転送ポートが異なる場合はそのポートに読み替えてください。起動に失敗した場合は `logs/tensorboard.log` を確認してください）。

リモート環境でプレビュー画像の読み込みによりリアルタイム更新が遅くなる場合は、**一般設定 → 低速接続向けモード** をオンにするとサムネイルを 1 枚ずつ読み込みます。手動で変更するまでは、ブラウザが低速接続またはデータセーバーを報告した場合に自動でオンになります。

## 起動引数とディレクトリ構成

必要に応じて起動スクリプトへ引数を渡せます（例：`.\start.bat --listen`、`bash start.sh --port 12345`）。

LAN 内でパスワードを求める場合は `.\start.bat --listen --auth "ユーザー名:パスワード"`（シェルの履歴やプロセス一覧にパスワードを残さない場合は `--auth-file` または環境変数 `ANIMA_AUTH` を利用）で起動し、ブラウザの認証画面でログインします。`--listen` だけで起動すると、ポートに接続できる端末からトレーナーを操作できます。信頼できないネットワークでは、HTTPS リバースプロキシまたは SSH トンネルで接続を暗号化してください。

<details>
<summary>すべての起動引数を表示</summary>

| 引数 | 対象 | 型 | 既定値 | 説明 |
|------|------|----|--------|------|
| `--host` | バックエンド | str | `"127.0.0.1"` | サーバーの待ち受けホスト名 |
| `--port` | バックエンド | int | `12333` | サーバーの待ち受けポート（未指定で使用中の場合は `30000〜30020` にフォールバック。明示指定時は厳密ポートモード） |
| `--strict-port` | バックエンド | bool | `false` | 指定ポートが使用中の場合にフォールバックせず即座にエラー終了 |
| `--listen` | バックエンド | bool | `false` | `0.0.0.0` で待ち受け、LAN・外部アクセスを許可 |
| `--auth` | バックエンド | str | 無効 | すべての待ち受けアドレスで UI、API、WebSocket、TensorBoard プロキシに HTTP Basic 認証を適用。形式は `ユーザー名:パスワード` |
| `--auth-file` | バックエンド | str | 無効 | ファイルの最初の空でない行から `ユーザー名:パスワード` を読み込んで HTTP Basic 認証を適用 |
| `--data-dir` | バックエンド | str | プロジェクト直下 | `models`・`train`・`output`・`config`・`logs` の外部データ基準ディレクトリ（環境変数 `ANIMA_DATA_DIR` でも指定可） |
| `--root-path` | バックエンド | str | 空 | リバースプロキシのサブパス接頭辞（例：`/proxy/12333`。環境変数 `ANIMA_ROOT_PATH` でも指定可） |
| `--forwarded-allow-ips` | バックエンド | str | `"127.0.0.1"` | `X-Forwarded-*` ヘッダーを信頼するプロキシ IP（環境変数 `ANIMA_FORWARDED_ALLOW_IPS` でも指定可） |
| `--skip-prepare-environment` | バックエンド | bool | `false` | 起動時の依存環境チェック・修復を省略 |
| `--skip-prepare-onnxruntime` | バックエンド | bool | `false` | ONNX Runtime（CUDA / DirectML / CPU）のチェックのみ省略 |
| `--disable-tensorboard` | バックエンド | bool | `false` | GUI と同時に内蔵 TensorBoard を起動しない |
| `--tensorboard-port` | バックエンド | int | `0` | TensorBoard の内部ポート。`0` は自動割り当て（アクセスは `/tensorboard/` 経由） |
| `--dev` | バックエンド | bool | `false` | 開発者モード（CORS と自動リロードを有効化） |
| `--backend` | 起動スクリプト | str | `auto` | GPU バックエンドを指定：`auto` / `cuda` / `rocm`（環境変数 `ANIMA_GPU_BACKEND` でも指定可） |
| `--quiet` / `-q` | 起動スクリプト | bool | `false` | 確認なしで `venv` と依存パッケージを導入（オプションの Git 初期化確認は省略） |
| `--skip-runtime-sync` | 起動スクリプト | bool | `false` | 互換性のある既存 CUDA / ROCm PyTorch（`>=2.9.1`）を維持して上書き同期を省略（`ANIMA_SKIP_RUNTIME_SYNC=1` でも指定可） |
| `--venv` | Linux 起動処理 | str | `./venv` | 仮想環境ディレクトリのパスを指定（環境変数 `ANIMA_VENV_DIR` でも指定可） |
| `--use-system-python` | Linux 起動処理 | bool | `false` | プロジェクトの `venv` を使わずシステムの Python 3.12 を再利用（`ANIMA_USE_SYSTEM_PYTHON=1` でも指定可） |
| `--setup-git` | Windows 起動処理 | bool | `false` | 推奨の Git 導入と ZIP リポジトリ初期化を非対話で実行 |
| `--skip-git-setup` | Windows 起動処理 | bool | `false` | 今回の起動では Git 導入・リポジトリ初期化の確認を表示しない |

</details>

### 主なユーザー用フォルダ

- `models/` — ベースモデル、VAE、テキストエンコーダ、プレビュー高速化 LoRA の既定保存先
- `train/` — 学習データセット（画像と同名のキャプションファイル）の既定フォルダ
- `output/` — 出力された重み、再開用ステート、プレビュー画像、実行記録
- `config/` — 自動保存されたフォームの下書き、プリセット、ローカル設定
- `logs/` — アプリケーションログ（`anima.log`）および `tensorboard.log`

<details>
<summary>プロジェクト全体のディレクトリ構成を表示</summary>

```text
lora-scripts-anima/
├── models/ / train/ / output/  ← モデル・学習データ・出力先（保護対象のユーザーデータ）
├── config/ / logs/             ← ローカル設定・自動保存・実行ログ
├── amecore/                    ← 内蔵学習ランタイムエンジン（Krea 2）
├── vendor/
│   ├── sd-scripts/             ← Anima / SDXL / MOSS-Image 学習エンジン（上流の固定スナップショット）
│   ├── lycoris/                ← LyCORIS アダプタバックエンド（上流の固定スナップショット）
│   ├── emo_optimizer/          ← EmoSens v3.9.3 適応型オプティマイザ
│   ├── automagic_optimizer/    ← Automagic3 / Automagic4 / Automagic5 適応型オプティマイザ
│   └── lora_muon/              ← 実験的な LoRA-Muon オプティマイザ
├── backend/                    ← FastAPI バックエンド
│   ├── server/                 ← アプリ構成、HTTP ルート、静的配信、プロキシ
│   ├── core/                   ← リアルタイムタスク調整・インストール処理管理・内蔵アップデータ
│   ├── training/               ← フィールド定義、設定検証、ステップ数推定、キャッシュ、実行管理
│   ├── monitor/                ← リソース監視、サンプル比較、履歴、データセット診断
│   ├── tensorboard/            ← 内蔵 TensorBoard サービス・プラグイン・UI 連携
│   ├── tageditor/              ← タグ編集バックエンド
│   ├── tagger/                 ← 自動タグ付け（WD / CL / Camie / PixAI）・AI キャプション API
│   ├── regularization/         ← 正則化画像の生成・サンプリング・復旧
│   ├── lora_resize/            ← LoRA ランク調整・層別特異値解析
│   └── gui.py                  ← GUI サーバーの内部エントリ（起動スクリプトから呼び出し）
├── frontend/                   ← Alpine.js SPA フロントエンド
│   ├── js/                     ← 機能別モジュール（app / training / monitor / environment / tagger / tag-editor / tag-dictionary / regularization / lora-resize / docs / shared）
│   ├── templates/              ← オンデマンド読み込みのワークスペース HTML
│   ├── tensorboard/            ← TensorBoard 起動・テーマ・タイムステップグラフ
│   └── css/ / i18n/ / assets/   ← スタイル、3 言語翻訳ファイル、静的アセット
├── docs/                       ← 内蔵パラメータガイド（docs/parameters/）と画面スクリーンショット
├── tools/                      ← 起動・ランタイムプロファイル・高速化導入ツール（開発用は tools/dev/）
├── tests/                      ← バックエンド回帰テスト・フロントエンド操作テスト
├── start.bat / start.sh        ← Windows / Linux 起動スクリプト
├── update.bat                  ← Windows ファストフォワード更新スクリプト
└── requirements.txt            ← バックエンドと両学習エンジンで共有する共通依存一覧（PyTorch とベンダー別パッケージは tools/runtime_profiles.py で管理）
```

</details>

## 謝辞

- [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) — Anima / SDXL / MOSS-Image 学習エンジン
- [KohakuBlueleaf/LyCORIS](https://github.com/KohakuBlueleaf/LyCORIS) — LoCon / LoHa / LoKr の学習アルゴリズムとアダプタ
- [Akegarasu/lora-scripts](https://github.com/Akegarasu/lora-scripts) — 早期設計の参考

## ライセンス

本プロジェクトは [MITNC-1.0（MIT + NO CLAUDE）ライセンス](LICENSE)（`LicenseRef-MITNC-1.0`）で公開しています。本ライセンスは本プロジェクト独自のソースコードおよびドキュメントにのみ適用され、ユーザーが独自に学習して生成したモデル重みやデータセットを制限しません。`vendor/`、`frontend/js/vendor/`、`frontend/assets/fonts/` 内のサードパーティコンポーネントは、それぞれ元のライセンス（Apache-2.0 / MIT / BSD-3-Clause / SIL OFL 1.1 など）を保持します。
