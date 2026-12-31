@echo off
REM Keep this wrapper ASCII-only; bilingual UTF-8 output is handled by PowerShell.
setlocal
set "ANIMA_STARTUP_CMD_TIME=%TIME%"
chcp 65001 >nul 2>&1
cd /d "%~dp0"
title lora-scripts-anima

if not exist "%~dp0venv\Scripts\python.exe" goto :full_bootstrap
if not exist "%~dp0.git" goto :full_bootstrap
if exist "%~dp0.anima_tmp\git-repair-incomplete.json" goto :full_bootstrap
if exist "%~dp0.anima_tmp\git-update-incomplete.json" goto :full_bootstrap
if /i "%ANIMA_SKIP_FAST_STARTUP%"=="1" goto :full_bootstrap
if /i "%ANIMA_SKIP_FAST_STARTUP%"=="true" goto :full_bootstrap
if /i "%ANIMA_SKIP_FAST_STARTUP%"=="yes" goto :full_bootstrap
if /i "%ANIMA_SKIP_FAST_STARTUP%"=="on" goto :full_bootstrap
if defined ANIMA_GPU_BACKEND if not "%ANIMA_GPU_BACKEND%"=="" if /i not "%ANIMA_GPU_BACKEND%"=="auto" goto :full_bootstrap
if not defined ANIMA_CACHE_DIR if not exist "%~dp0cache\startup_env_ok.json" goto :full_bootstrap

set "_ANIMA_FAST_OK=1"
call :check_fast_args %*
if not "%_ANIMA_FAST_OK%"=="1" goto :full_bootstrap

setlocal
if not defined HF_HOME set "HF_HOME=%~dp0huggingface"
set "PYTHONUTF8=1"
if defined PYTHONPATH set "PYTHONPATH=%~dp0tools\python_startup;%PYTHONPATH%"
if not defined PYTHONPATH set "PYTHONPATH=%~dp0tools\python_startup"
set "ANIMA_FAST_LAUNCH=1"
set "ANIMA_MANAGED_LAUNCHER=1"
set "ANIMA_LAUNCHER_KIND=start.bat"
"%~dp0venv\Scripts\python.exe" -m backend.gui %*
set "_ANIMA_RC=%ERRORLEVEL%"
endlocal & set "_ANIMA_RC=%_ANIMA_RC%"
if "%_ANIMA_RC%"=="24" goto :full_bootstrap
if "%_ANIMA_RC%"=="25" goto :apply_update_and_restart
pause
exit /b %_ANIMA_RC%

:full_bootstrap
set "ANIMA_FAST_LAUNCH="
set "ANIMA_MANAGED_LAUNCHER=1"
set "ANIMA_LAUNCHER_KIND=start.bat"
if not exist "%~dp0tools\bootstrap_windows.ps1" (
    echo [ERROR] Windows bootstrap script is missing.
    pause
    exit /b 1
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\bootstrap_windows.ps1" %*
set "_ANIMA_RC=%ERRORLEVEL%"

if "%_ANIMA_RC%"=="23" goto :restart_after_repair
if "%_ANIMA_RC%"=="25" goto :apply_update_and_restart

pause
exit /b %_ANIMA_RC%

:apply_update_and_restart
if not exist "%~dp0tools\bootstrap_windows.ps1" (
    echo [ERROR] Windows bootstrap script is missing.
    pause
    exit /b 1
)
set "ANIMA_BOOTSTRAP_RESTARTED="
REM Tail-chain update + reload on one command line to stay safe across self-updates without nesting call/setlocal.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\bootstrap_windows.ps1" --bootstrap-action=update --bootstrap-auto-restart && (endlocal & "%~f0" %*)
set "_ANIMA_UPD_RC=%ERRORLEVEL%"
pause
exit /b %_ANIMA_UPD_RC%

:restart_after_repair
if "%ANIMA_BOOTSTRAP_RESTARTED%"=="1" (
    echo [WARN] Bootstrap already restarted once; please run start.bat again.
    pause
    exit /b 1
)
set "ANIMA_BOOTSTRAP_RESTARTED=1"
call "%~f0" %*
exit /b %ERRORLEVEL%

:check_fast_args
if "%~1"=="" if "%~2"=="" exit /b 0
if "%~1"=="" shift & goto :check_fast_args
set "_ARG=%~1"
if /i "%_ARG%"=="--setup-git" set "_ANIMA_FAST_OK=0"& exit /b 0
if /i "%_ARG%"=="--skip-git-setup" set "_ANIMA_FAST_OK=0"& exit /b 0
if /i "%_ARG%"=="--backend" set "_ANIMA_FAST_OK=0"& exit /b 0
if /i "%_ARG:~0,10%"=="--backend=" set "_ANIMA_FAST_OK=0"& exit /b 0
if /i "%_ARG:~0,12%"=="--bootstrap-" set "_ANIMA_FAST_OK=0"& exit /b 0
if /i "%_ARG%"=="--quiet" set "_ANIMA_FAST_OK=0"& exit /b 0
if /i "%_ARG%"=="-q" set "_ANIMA_FAST_OK=0"& exit /b 0
if /i "%_ARG%"=="--skip-runtime-sync" set "_ANIMA_FAST_OK=0"& exit /b 0
if /i "%_ARG%"=="--verify-env" set "_ANIMA_FAST_OK=0"& exit /b 0
shift
goto :check_fast_args
