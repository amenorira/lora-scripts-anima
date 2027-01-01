#!/usr/bin/env bash
# start.sh - One-stop: environment check -> install -> launch
# Run: bash start.sh [--backend auto|cuda|rocm] [--venv DIR] [--skip-runtime-sync] [--quiet] [gui args...]

export ANIMA_STARTUP_STARTED_AT="$(date +%s.%N)"
ORIG_ARGS=("$@")
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="${ANIMA_VENV_DIR:-$SCRIPT_DIR/venv}"
GPU_BACKEND="${ANIMA_GPU_BACKEND:-auto}"
USE_SYSTEM_PYTHON=0
SKIP_RUNTIME_SYNC=0
SKIP_FAST_STARTUP=0
VERIFY_ENV=0
PIP_MIRROR_PREPARED=0
ANIMA_PIP_CACHE_FILE="${ANIMA_CACHE_DIR:-$SCRIPT_DIR/cache}/pip_session-$$.json"
export ANIMA_PIP_CACHE_FILE
_cleanup_pip_cache() {
    rm -f "$ANIMA_PIP_CACHE_FILE" 2>/dev/null || true
}
trap '_cleanup_pip_cache' EXIT
case "${ANIMA_USE_SYSTEM_PYTHON:-0}" in
    1|true|TRUE|yes|YES|on|ON) USE_SYSTEM_PYTHON=1 ;;
esac
case "${ANIMA_SKIP_RUNTIME_SYNC:-0}" in
    1|true|TRUE|yes|YES|on|ON) SKIP_RUNTIME_SYNC=1 ;;
esac
case "${ANIMA_SKIP_FAST_STARTUP:-0}" in
    1|true|TRUE|yes|YES|on|ON) SKIP_FAST_STARTUP=1 ;;
esac

# Match backend.log.COLORS without requiring Python during bootstrap.
_C_TEXT='' _C_TIME='' _C_ACCENT='' _C_SUCCESS='' _C_WARNING='' _C_ERROR='' _C_RESET=''
if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    _C_TEXT=$'\033[38;2;224;230;237m' _C_TIME=$'\033[2;36m'
    _C_ACCENT=$'\033[38;2;77;224;206m' _C_SUCCESS=$'\033[38;2;114;219;131m'
    _C_WARNING=$'\033[38;2;255;209;102m' _C_ERROR=$'\033[38;2;255;120;120m' _C_RESET=$'\033[0m'
fi
_console_message() {
    local text="$*" color="$_C_TEXT" prefix=''
    case "$text" in
        '[ERROR]'*|'[FAIL]'*) color="$_C_ERROR" ;;
        '[Notice]'*) color="$_C_WARNING" ;;
        '[Done]'*) color="$_C_SUCCESS" ;;
        '['*) color="$_C_ACCENT" ;;
    esac
    if [[ "$text" == '['*']'* ]]; then
        prefix="${text%%]*}]"; text="${text#*]}"
    fi
    printf '%s%s%s%s%s\n' "$color" "$prefix" "$_C_TEXT" "$text" "$_C_RESET"
}
_startup_row() {
    printf '\r\033[2K%s%s  %s%s %sPreparing startup environment / 正在准备启动环境%s%s' \
        "$_C_TIME" "$STARTUP_SPINNER_TIMESTAMP" "$_C_RESET$_C_ACCENT" "$1" "$_C_TEXT" "${2:-}" "$_C_RESET"
}

STARTUP_SPINNER_PID=""
STARTUP_SPINNER_STARTED=""
STARTUP_SPINNER_TIMESTAMP=""
_startup_spinner() {
    # Match Rich's default "dots" spinner before Python is available.
    local frames=('⠋' '⠙' '⠹' '⠸' '⠼' '⠴' '⠦' '⠧' '⠇' '⠏')
    local frame=0
    while true; do
        local spinner="${frames[frame % ${#frames[@]}]}"
        local elapsed=$(( ($(date +%s%N) - STARTUP_SPINNER_STARTED) / 100000000 ))
        _startup_row "$spinner" "  $((elapsed / 10)).$((elapsed % 10))s"
        frame=$((frame + 1))
        sleep 0.08
    done
}

_start_startup_spinner() {
    STARTUP_SPINNER_TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')
    if [ -t 1 ]; then
        printf '%slora-scripts-anima%s\n' "$_C_ACCENT" "$_C_RESET"
        STARTUP_SPINNER_STARTED=$(date +%s%N)
        _startup_spinner &
        STARTUP_SPINNER_PID=$!
        trap '_stop_startup_spinner; _cleanup_pip_cache' EXIT
        trap '_stop_startup_spinner; _cleanup_pip_cache; exit 130' INT TERM
    else
        printf 'lora-scripts-anima\n%s  > Preparing startup environment / 正在准备启动环境\n' "$STARTUP_SPINNER_TIMESTAMP"
    fi
}

_stop_startup_spinner() {
    if [ -n "$STARTUP_SPINNER_PID" ]; then
        kill "$STARTUP_SPINNER_PID" >/dev/null 2>&1 || true
        wait "$STARTUP_SPINNER_PID" 2>/dev/null || true
        STARTUP_SPINNER_PID=""
        _startup_row '>'
        printf '\n'
    fi
    trap '_cleanup_pip_cache' EXIT
    trap - INT TERM
}

_print_usage() {
    cat <<'EOF'
Usage / 用法: bash start.sh [launcher options] [backend.gui options]

Launcher options / 启动器参数:
  --backend auto|cuda|rocm   GPU acceleration backend (default: auto, env: ANIMA_GPU_BACKEND)
                             显卡加速后端（默认 auto，支持环境变量 ANIMA_GPU_BACKEND）
  --venv DIR                 Virtual environment directory (default: ./venv, env: ANIMA_VENV_DIR)
                             指定虚拟环境目录（默认 ./venv）
  --use-system-python        Use host Python 3.12 directly instead of creating a venv
                             直接使用系统 Python 3.12，不创建 venv
  --skip-runtime-sync        Keep preinstalled CUDA/ROCm PyTorch >= 2.9.1 without overwriting
                             保留已安装的 CUDA/ROCm PyTorch (>= 2.9.1)，跳过运行时覆盖
  --quiet, -q                Auto-confirm initial venv installation
                             首次安装时自动确认
  --help, -h                 Show this launcher help message / 显示此帮助信息

All other arguments (e.g. --host, --port, --listen, --data-dir, --root-path, --strict-port)
are forwarded to `python -m backend.gui`.
EOF
}

QUIET=0
GUI_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --help|-h)
            _stop_startup_spinner
            _print_usage
            exit 0
            ;;
        --quiet|-q)
            QUIET=1
            shift
            ;;
        --backend)
            if [ $# -lt 2 ]; then
                _stop_startup_spinner
                _console_message "[FAIL] --backend requires a value (auto, cuda, or rocm). / --backend 需要指定参数值（auto、cuda 或 rocm）。"
                exit 2
            fi
            GPU_BACKEND="$2"
            shift 2
            ;;
        --backend=*)
            GPU_BACKEND="${1#--backend=}"
            shift
            ;;
        --venv)
            if [ $# -lt 2 ]; then
                _stop_startup_spinner
                _console_message "[FAIL] --venv requires a directory path. / --venv 需要指定目录路径。"
                exit 2
            fi
            VENV_DIR="$2"
            shift 2
            ;;
        --venv=*)
            VENV_DIR="${1#--venv=}"
            shift
            ;;
        --use-system-python)
            USE_SYSTEM_PYTHON=1
            shift
            ;;
        --skip-runtime-sync)
            SKIP_RUNTIME_SYNC=1
            shift
            ;;
        --skip-prepare-onnxruntime)
            export ANIMA_SKIP_PREPARE_ONNXRUNTIME=1
            GUI_ARGS+=("$1")
            shift
            ;;
        --verify-env)
            VERIFY_ENV=1
            GUI_ARGS+=("$1")
            shift
            ;;
        --data-dir|--root-path)
            if [ $# -lt 2 ]; then
                _stop_startup_spinner
                _console_message "[FAIL] $1 requires a value. / $1 需要提供参数值。"
                exit 2
            fi
            GUI_ARGS+=("$1" "$2")
            shift 2
            ;;
        --data-dir=*|--root-path=*|--strict-port)
            GUI_ARGS+=("$1")
            shift
            ;;
        *)
            GUI_ARGS+=("$1")
            shift
            ;;
    esac
done

case "$GPU_BACKEND" in
    ''|auto|AUTO) GPU_BACKEND="auto" ;;
    cuda|CUDA) GPU_BACKEND="cuda" ;;
    rocm|ROCM) GPU_BACKEND="rocm" ;;
    *)
        GPU_BACKEND="$(printf '%s' "$GPU_BACKEND" | tr '[:upper:]' '[:lower:]')"
        case "$GPU_BACKEND" in
            auto|cuda|rocm) ;;
            *)
                _stop_startup_spinner
                _console_message "[FAIL] Invalid --backend value '$GPU_BACKEND' (expected: auto, cuda, or rocm). / 无效的 --backend 参数 '$GPU_BACKEND'（可选：auto、cuda、rocm）。"
                exit 2
                ;;
        esac
        ;;
esac

VENV_PYTHON="$VENV_DIR/bin/python"

export HF_HOME="${ANIMA_HF_CACHE_DIR:-${HF_HOME:-$SCRIPT_DIR/huggingface}}"
export PYTHONUTF8=1
STARTUP_HOOKS="$SCRIPT_DIR/tools/python_startup"
case ":${PYTHONPATH:-}:" in
    *":$STARTUP_HOOKS:"*) ;;
    *) export PYTHONPATH="$STARTUP_HOOKS${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

_write_updater_error() {
    local msg="$1"
    local cache_dir="${ANIMA_CACHE_DIR:-$SCRIPT_DIR/cache}/updater"
    mkdir -p "$cache_dir" 2>/dev/null || return 0
    local py_bin=""
    if [ -x "$VENV_PYTHON" ]; then
        py_bin="$VENV_PYTHON"
    elif command -v python3 >/dev/null 2>&1; then
        py_bin="$(command -v python3)"
    fi
    if [ -n "$py_bin" ]; then
        "$py_bin" -c 'import json, sys, time, pathlib; p = pathlib.Path(sys.argv[1]); p.write_text(json.dumps({"message": sys.argv[2], "timestamp": time.time(), "launcher": "start.sh"}, ensure_ascii=False, indent=2), encoding="utf-8")' \
            "$cache_dir/last-update-error.json" "$msg" 2>/dev/null || true
    fi
}

_abort_update_reload() {
    _write_updater_error "$1"
    _console_message "$2"
    _console_message "[Notice] Automatic restart was skipped. Resolve the error above and run start.sh again. / 已中止自动重启，请解决上方错误后重新运行 start.sh。"
    exit 1
}

_normalize_repo_location() {
    local val="$1"
    val="${val#"${val%%[![:space:]]*}"}"
    val="${val%"${val##*[![:space:]]}"}"
    [ -z "$val" ] && return 0
    val="$(printf '%s' "$val" | tr '\\' '/')"
    local lower host path
    lower="$(printf '%s' "$val" | tr '[:upper:]' '[:lower:]')"
    if [[ "$lower" =~ ^git@([^:/[:space:]]+):(.+)$ ]]; then
        host="${BASH_REMATCH[1]}"
        path="${BASH_REMATCH[2]}"
        while [[ "$path" == /* ]]; do path="${path#/}"; done
        while [[ "$path" == */ ]]; do path="${path%/}"; done
        path="${path%.git}"
        while [[ "$path" == */ ]]; do path="${path%/}"; done
        printf '%s/%s' "$host" "$path"
        return 0
    fi
    if [[ "$lower" =~ ^(https?|ssh)://([^@/[:space:]]+@)?([^/[:space:]]+)/(.+)$ ]]; then
        host="${BASH_REMATCH[3]}"
        path="${BASH_REMATCH[4]}"
        while [[ "$path" == /* ]]; do path="${path#/}"; done
        while [[ "$path" == */ ]]; do path="${path%/}"; done
        path="${path%.git}"
        while [[ "$path" == */ ]]; do path="${path%/}"; done
        printf '%s/%s' "$host" "$path"
        return 0
    fi
    if [[ "$lower" == file://* ]]; then
        val="${val:7}"
    fi
    if [ -e "$val" ] && command -v realpath >/dev/null 2>&1; then
        val="$(realpath "$val" 2>/dev/null || printf '%s' "$val")"
    fi
    val="$(printf '%s' "$val" | tr '[:upper:]' '[:lower:]')"
    while [[ "$val" == */ ]]; do val="${val%/}"; done
    val="${val%.git}"
    while [[ "$val" == */ ]]; do val="${val%/}"; done
    printf '%s' "$val"
}

_apply_git_update_and_reload() {
    if ! command -v git >/dev/null 2>&1; then
        _abort_update_reload "git executable not found" "[ERROR] git is required to apply updates. / 应用更新需要 git。"
    fi
    local marker
    for marker in "$SCRIPT_DIR"/.anima_tmp/git-*-incomplete.json; do
        [ -e "$marker" ] || continue
        _abort_update_reload "incomplete recovery marker present: ${marker#$SCRIPT_DIR/}" "[ERROR] Unfinished Git recovery marker found (${marker#$SCRIPT_DIR/}); update aborted. / 检测到未完成的 Git 恢复标记（${marker#$SCRIPT_DIR/}），已中止更新。"
    done
    if [ ! -e "$SCRIPT_DIR/.git" ]; then
        _abort_update_reload "not a git repository" "[ERROR] Current directory is not a Git repository. / 当前目录不是 Git 仓库。"
    fi
    local origin_url expected_origin
    origin_url="$(GIT_TERMINAL_PROMPT=0 git -C "$SCRIPT_DIR" remote get-url origin 2>/dev/null || true)"
    expected_origin="${ANIMA_UPDATE_ALLOWED_ORIGIN:-https://github.com/amenorira/lora-scripts-anima.git}"
    if [ -z "$origin_url" ] || [ "$(_normalize_repo_location "$origin_url")" != "$(_normalize_repo_location "$expected_origin")" ]; then
        _abort_update_reload "origin remote does not match official repository" "[ERROR] Origin remote does not match the official repository; update aborted. / origin 远端地址与官方仓库不一致，已中止更新。"
    fi
    local branch upstream
    branch="$(GIT_TERMINAL_PROMPT=0 git -C "$SCRIPT_DIR" symbolic-ref --quiet --short HEAD 2>/dev/null || true)"
    upstream="$(GIT_TERMINAL_PROMPT=0 git -C "$SCRIPT_DIR" rev-parse --abbrev-ref '@{upstream}' 2>/dev/null || true)"
    if [ -z "$branch" ] || [ "$upstream" != "origin/$branch" ]; then
        _abort_update_reload "branch '$branch' does not track origin/$branch" "[ERROR] Branch does not track origin/$branch. / 当前分支未追踪 origin/$branch。"
    fi
    local staged changed
    staged="$(GIT_TERMINAL_PROMPT=0 git -c core.quotepath=false -C "$SCRIPT_DIR" diff --cached --name-only 2>/dev/null || true)"
    changed="$(GIT_TERMINAL_PROMPT=0 git -c core.quotepath=false -C "$SCRIPT_DIR" diff --name-only HEAD -- 2>/dev/null | grep -Ev '^(\.venv|bootstrap-backups|cache|config|git|huggingface|logs|models|output|py310|python|venv|wd14_tagger_model)(/|$)' || true)"
    if [ -n "$staged" ] || [ -n "$changed" ]; then
        _abort_update_reload "working tree has local modifications" "[ERROR] Working tree has local modifications; update aborted. / 检测到本地未提交修改，已中止更新。"
    fi
    _console_message "[Update] Updating branch $branch. Keep this terminal open; the trainer will restart here automatically. / 正在更新 $branch 分支，请保持此终端开启，完成后将在此自动重启。"
    if ! GIT_TERMINAL_PROMPT=0 git -C "$SCRIPT_DIR" fetch --progress --no-tags origin "+refs/heads/${branch}:refs/remotes/origin/${branch}"; then
        _abort_update_reload "git fetch failed" "[ERROR] Failed to fetch remote branch. / 拉取远端分支失败。"
    fi
    if ! GIT_TERMINAL_PROMPT=0 git -C "$SCRIPT_DIR" merge --ff-only --no-edit "refs/remotes/origin/${branch}"; then
        _abort_update_reload "git merge --ff-only failed" "[ERROR] Fast-forward merge failed. / 快速合并失败。"
    fi
    _console_message "[Done] Update complete; restarting the trainer... / 更新完成，正在重新启动训练器……"
    _cleanup_pip_cache
    exec bash "$SCRIPT_DIR/start.sh" "${ORIG_ARGS[@]}"
}

# -- Fast launch path (single Python process; falls back cleanly on exit 24) --
FAST_CACHE_FILE="${ANIMA_CACHE_DIR:-$SCRIPT_DIR/cache}/startup_env_ok.json"
if [ "$USE_SYSTEM_PYTHON" != "1" ] \
    && [ "$GPU_BACKEND" = "auto" ] \
    && [ "$SKIP_RUNTIME_SYNC" != "1" ] \
    && [ "$VERIFY_ENV" != "1" ] \
    && [ "$SKIP_FAST_STARTUP" != "1" ] \
    && [ -x "$VENV_PYTHON" ] \
    && [ -f "$FAST_CACHE_FILE" ]; then
    ANIMA_FAST_LAUNCH=1 ANIMA_MANAGED_LAUNCHER=1 ANIMA_LAUNCHER_KIND=start.sh "$VENV_PYTHON" -m backend.gui "${GUI_ARGS[@]}"
    FAST_RC=$?
    if [ "$FAST_RC" -eq 25 ]; then
        _apply_git_update_and_reload
    fi
    if [ "$FAST_RC" -ne 24 ]; then
        exit "$FAST_RC"
    fi
fi

_start_startup_spinner

# -- Bootstrap: select 64-bit Python 3.12 --
# Prefer an existing compatible venv (unless --use-system-python is set), then a
# versioned interpreter. Python 3.13/3.14 cannot install some pinned wheels used by this project.
_is_supported_python() {
    "$1" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32 else 1)' >/dev/null 2>&1
}

PYTHON_BIN=""
PYTHON_SOURCE=""

if [ "$USE_SYSTEM_PYTHON" != "1" ] && [ -f "$VENV_PYTHON" ]; then
    if ! _is_supported_python "$VENV_PYTHON"; then
        _stop_startup_spinner
        _console_message "[FAIL] Existing venv uses an unsupported Python version or architecture. / 现有 venv 使用了不受支持的 Python 版本或架构。"
        "$VENV_PYTHON" --version 2>/dev/null || true
        _console_message "       Supported: 64-bit Python 3.12. / 支持 64 位 Python 3.12。"
        _console_message "       Rename or remove only this project's venv folder ($VENV_DIR), then rerun start.sh. / 请只重命名或删除本项目的 venv 文件夹后重新运行 start.sh。"
        exit 1
    fi
    PYTHON_BIN="$VENV_PYTHON"
    PYTHON_SOURCE="existing venv"
else
    for candidate in python3.12 python3 python; do
        command -v "$candidate" >/dev/null 2>&1 || continue
        candidate_path="$(command -v "$candidate")"
        if _is_supported_python "$candidate_path"; then
            PYTHON_BIN="$candidate_path"
            PYTHON_SOURCE="$candidate"
            break
        fi
    done
fi

if [ -z "$PYTHON_BIN" ]; then
    _stop_startup_spinner
    _console_message "[FAIL] No compatible 64-bit Python installation was found. / 未找到兼容的 64 位 Python。"
    _console_message "       Required: 64-bit Python 3.12. / 需要 64 位 Python 3.12。"
    _console_message "       Python 3.13/3.14 may remain installed side by side. / Python 3.13/3.14 可以并行保留。"
    _console_message "       Install Python 3.12 and venv support, for example: / 请安装 Python 3.12 和 venv 支持，例如："
    _console_message "       sudo apt install python3.12 python3.12-venv"
    exit 1
fi

if [ "$USE_SYSTEM_PYTHON" = "1" ]; then
    export ANIMA_USE_SYSTEM_PYTHON=1
    RUNTIME_PYTHON="$PYTHON_BIN"
    PYTHON_SOURCE="system ($PYTHON_SOURCE)"
else
    RUNTIME_PYTHON="$VENV_PYTHON"
fi

_stop_startup_spinner
_console_message "[Setup] Using Python from $PYTHON_SOURCE: $PYTHON_BIN / 正在使用 Python：$PYTHON_BIN"
"$PYTHON_BIN" --version

if ! command -v git >/dev/null 2>&1; then
    _console_message "[Notice] Git was not found. It is optional for launch but required for git pull updates; install it with your distribution package manager. / 未找到 Git；启动训练器不依赖 Git，但使用 git pull 更新时需要，请通过发行版包管理器安装。"
elif [ ! -e "$SCRIPT_DIR/.git" ]; then
    _console_message "[Notice] This appears to be a ZIP download. Automatic ZIP-to-Git repair is currently Windows-only; Linux users should use git clone for updateable installs. / 当前目录看起来是 ZIP 下载版；自动转换为 Git 仓库目前仅支持 Windows，Linux 如需更新请使用 git clone。"
fi

# -- Isolated pip/PyTorch mirror selection & failover --
# Host pip.ini/pip.conf and system PIP_*/UV_* mirror variables are ignored inside
# managed installs; tools.pip_runner probes real wheel throughput once per launch,
# caches results in ANIMA_PIP_CACHE_FILE, and handles bounded failover retries.
_is_interactive_install() {
    [ "$QUIET" != "1" ] && [ -t 0 ]
}

_ensure_pip_mirror() {
    if [ "$PIP_MIRROR_PREPARED" = "1" ]; then
        return 0
    fi
    PIP_MIRROR_PREPARED=1
    local py="${1:-$RUNTIME_PYTHON}"
    [ -f "$py" ] || py="$PYTHON_BIN"
    local args=(-B -m tools.pip_runner prepare)
    if _is_interactive_install; then
        args+=(--interactive)
    fi
    "$py" "${args[@]}"
}

_pip_install() {
    local py="$1"
    shift
    local no_uv=0
    if [ "${1:-}" = "--no-uv" ]; then
        no_uv=1
        shift
    fi
    local args=(-B -m tools.pip_runner install)
    if _is_interactive_install; then
        args+=(--interactive)
    fi
    if [ "$no_uv" = "1" ]; then
        args+=(--no-uv)
    fi
    args+=(-- "$@")
    "$py" "${args[@]}"
}

# -- Install function --
do_install() {
    local install_started
    install_started="$(date +%s)"

    export PIP_DISABLE_PIP_VERSION_CHECK=1
    export PIP_PREFER_BINARY=1
    export ANIMA_PIP_KEEP_SESSION_TMP=1

    _console_message ""
    _console_message "[1/4] Virtual Environment / 创建虚拟环境与升级 pip"
    if [ ! -f "$VENV_PYTHON" ]; then
        "$PYTHON_BIN" -m venv "$VENV_DIR" || { _console_message "[ERROR] Failed to create venv. / 创建 venv 失败。"; exit 1; }
        _ensure_pip_mirror "$VENV_PYTHON" || { _console_message "[ERROR] PyPI mirror probe failed. / PyPI 下载源检测失败。"; exit 1; }
        _pip_install "$VENV_PYTHON" --no-uv --upgrade pip || true
    fi
    _ensure_pip_mirror "$VENV_PYTHON" || { _console_message "[ERROR] PyPI mirror probe failed. / PyPI 下载源检测失败。"; exit 1; }

    local bootstrap_args=(-X utf8 -m tools.ensure_runtime --bootstrap --backend "$GPU_BACKEND")
    if _is_interactive_install; then
        bootstrap_args+=(--interactive)
    fi
    "$VENV_PYTHON" "${bootstrap_args[@]}"
    if [ $? -ne 0 ]; then _console_message "[ERROR] PyTorch runtime installation failed. / PyTorch 运行时安装失败。"; exit 1; fi

    _console_message ""
    _console_message "[4/4] Project Dependencies / 安装公共项目依赖  requirements.txt"
    _pip_install "$VENV_PYTHON" -r requirements.txt
    if [ $? -ne 0 ]; then _console_message "[ERROR] Project dependencies install failed. / 项目依赖安装失败。"; exit 1; fi

    unset ANIMA_PIP_KEEP_SESSION_TMP
    "$VENV_PYTHON" -B -m tools.pip_runner cleanup --include-rocm >/dev/null 2>&1 || true

    local elapsed=$(( $(date +%s) - install_started ))
    local mm=$(( elapsed / 60 ))
    local ss=$(( elapsed % 60 ))
    _console_message ""
    _console_message "[Done] Installation complete ($(printf '%02d:%02d' "$mm" "$ss")) / 全部依赖安装完成（总用时 $(printf '%02d:%02d' "$mm" "$ss")）"
    export ANIMA_STARTUP_STARTED_AT="$(date +%s.%N)"
}

# -- Venv check --
if [ "$USE_SYSTEM_PYTHON" != "1" ] && [ ! -f "$VENV_PYTHON" ]; then
    _console_message "[Notice] Virtual environment (venv) not found at $VENV_DIR. / 未找到虚拟环境（$VENV_DIR）。"
    "$PYTHON_BIN" -X utf8 -m tools.runtime_profiles probe --backend "$GPU_BACKEND" --format text
    if [ "$QUIET" = "1" ]; then
        _console_message "  --quiet mode: auto-installing... / --quiet 模式：自动安装……"
        do_install
    else
        _console_message "   1. Install / 安装"
        _console_message "   2. Exit / 退出"
        _console_message ""
        read -r -p "Enter option (1/2) / 请输入选项 (1/2): " CHOICE
        if [ "$CHOICE" != "1" ]; then
            _console_message "Cancelled. / 已取消。"
            exit 0
        fi
        do_install
    fi
fi

# -- Managed GPU runtime synchronization --
RUNTIME_SYNC_ARGS=(--backend "$GPU_BACKEND")
if [ "$SKIP_RUNTIME_SYNC" = "1" ]; then
    export ANIMA_SKIP_RUNTIME_SYNC=1
    RUNTIME_SYNC_ARGS+=(--skip-runtime-sync)
fi
if _is_interactive_install; then
    RUNTIME_SYNC_ARGS+=(--interactive)
fi
"$RUNTIME_PYTHON" -X utf8 -m tools.ensure_runtime "${RUNTIME_SYNC_ARGS[@]}"
RUNTIME_RC=$?
if [ "$RUNTIME_RC" -eq 2 ]; then
    _console_message "[ERROR] Virtual environment does not match this machine's GPU backend. See details above. / 当前虚拟环境与本机显卡后端不匹配，请按上方提示处理。"
    exit 2
fi
if [ "$RUNTIME_RC" -ne 0 ]; then
    _console_message "[ERROR] GPU runtime synchronization failed. / GPU 运行时同步失败。"
    exit "$RUNTIME_RC"
fi

# -- Launch --
ANIMA_FAST_LAUNCH="" ANIMA_MANAGED_LAUNCHER=1 ANIMA_LAUNCHER_KIND=start.sh "$RUNTIME_PYTHON" -m backend.gui "${GUI_ARGS[@]}"
GUI_RC=$?
if [ "$GUI_RC" -eq 25 ]; then
    _apply_git_update_and_reload
fi
exit "$GUI_RC"
