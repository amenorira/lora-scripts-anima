# 开发测试

测试重点覆盖配置转换、文件保护、任务生命周期和关键前端交互。日常修改只运行相关模块，无需每次运行整个套件。

保留失败回滚、原文件保护、任务互斥与取消、训练配置往返，以及前端保存和异步请求的关键回归。静态文案、字段排列、重复兼容分支和第三方算法一致性检查已精简；新增测试优先覆盖会影响训练、文件或未保存编辑的行为。

用例数量以运行结果为准：Python 前端运行器在 unittest 中计为一个用例，具体前端用例由 Node.js 单独报告。手动 Windows 启动器检查不计入默认套件。

在项目根目录使用项目 venv 和统一入口执行，不使用 pytest。测试基于标准库 unittest，前端检查需要 PATH 中支持 `--test-timeout` 的 Node.js，版本检查需要 Git。

```bash
# Windows：精简回归套件（包含 JavaScript 检查）
venv/Scripts/python.exe -B tools/dev/run_tests.py
# Linux
./venv/bin/python -B tools/dev/run_tests.py
# 只运行相关模块
venv/Scripts/python.exe -B tools/dev/run_tests.py tests.training.test_network_config
# 只运行前端回归（包含入口资源路径和全量应用脚本语法检查）
venv/Scripts/python.exe -B tools/dev/run_tests.py tests.test_frontend
# 单个或多个前端文件也走统一入口，复用并发、超时和缓存隔离
venv/Scripts/python.exe -B tools/dev/run_tests.py tests/frontend/cloud-frontend.test.cjs
# 排查耗时：限制搜集范围，并列出最慢的 15 项
venv/Scripts/python.exe -B tools/dev/run_tests.py discover -s tests -t . --durations 15
```

默认逐项显示测试名，前端输出实时透传。测试发现或单项 Python 测试超过 60 秒会打印线程调用栈，供定位等待位置；这项诊断不会强制中断 Python 测试。前端最多并发 4 个文件，单文件限时 60 秒、整套限时 120 秒；整套超时或中断会终止前端进程树。测试中的训练字段读取和配置往返 Python 子进程限时 30 秒，Windows 目录联接命令限时 10 秒。

训练控制回归保留一次完整训练器子进程启动和真实断点保存/恢复检查，其余控制文件、进度与提示词场景在当前测试进程复用依赖，并在每次执行后恢复入口安装的钩子，避免重复冷启动训练依赖。

代理运行时若长时间没有进展，保留最后一个测试名和调用栈，用统一入口只重跑对应模块；不要再启动一份全量测试。开发日志写入 `cache/dev/<任务名>/`。

## Windows 启动器

仅在修改启动器或更新流程时，手动运行 3 项备份、更新保护和失败恢复检查，需要 Windows、Git 与 PowerShell：

```bash
venv/Scripts/python.exe -B tools/dev/check_windows_bootstrap.py
```

Git/MSYS 的 `NtCreateDirectoryObject` / `0xC0000022` 表示子进程创建系统对象被拒绝，应排查执行环境权限；它与 PyTorch 编译缓存目录无关。

## 测试产物

统一入口在加载项目模块前，将临时文件和编译缓存强制归入 `cache/tests/`（覆盖继承的缓存路径），并禁止测试及子进程写入 Python 字节码缓存。独立诊断脚本应在使用临时文件或导入训练依赖前调用 `tools.runtime_paths.configure_test_paths()`。

诊断脚本、截图和开发日志放入 `cache/dev/<任务名>/`。这套隔离仅用于测试和诊断，不得接入正常启动或训练流程。
