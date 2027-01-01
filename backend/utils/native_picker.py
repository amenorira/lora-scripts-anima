"""Windows native file & directory picker via COM IFileOpenDialog.

Only Windows exposes the native picker; Linux and macOS report unavailable so
the frontend quietly falls back to the built-in web file browser without
requiring tkinter or emitting startup warnings.
"""

from __future__ import annotations

import ctypes
import functools
import os
import sys
import threading
from typing import Iterable, Sequence

if sys.platform == "win32":
    from ctypes import wintypes
else:
    wintypes = None

from backend.log import log

_dpi_initialized = False
_picker_lock = threading.Lock()
last_dir = ""

# Windows COM / Win32 constants
_CLSCTX_INPROC_SERVER = 0x1
_COINIT_APARTMENTTHREADED = 0x2
_COINIT_DISABLE_OLE1DDE = 0x4
_S_OK, _S_FALSE = 0, 1
_RPC_E_CHANGED_MODE = -2147417850        # 0x80010106
_HRESULT_ERROR_CANCELLED = -2147023673   # 0x800704C7

_FOS_NOCHANGEDIR = 0x00000008
_FOS_PICKFOLDERS = 0x00000020
_FOS_FORCEFILESYSTEM = 0x00000040
_FOS_PATHMUSTEXIST = 0x00000800
_FOS_FILEMUSTEXIST = 0x00001000
_SIGDN_FILESYSPATH = 0x80058000

_WS_POPUP = 0x80000000
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TOOLWINDOW = 0x00000080

# COM vtable slot indices (IUnknown / IModalWindow / IFileDialog / IShellItem)
_VT_RELEASE, _VT_SHOW = 2, 3
_VT_SET_FILE_TYPES, _VT_SET_FILE_TYPE_INDEX = 4, 5
_VT_SET_OPTIONS, _VT_GET_OPTIONS = 9, 10
_VT_SET_FOLDER, _VT_SET_TITLE, _VT_GET_RESULT = 12, 17, 20
_VT_ISHELLITEM_GET_DISPLAY_NAME = 5


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _COMDLG_FILTERSPEC(ctypes.Structure):
    _fields_ = [("pszName", ctypes.c_wchar_p), ("pszSpec", ctypes.c_wchar_p)]


_CLSID_FILE_OPEN_DIALOG = _GUID(
    0xDC1C5A9C, 0xE88A, 0x4DDE, (ctypes.c_ubyte * 8)(0xA5, 0xA1, 0x60, 0xF8, 0x2A, 0x20, 0xAE, 0xF7)
)
_IID_IFILE_OPEN_DIALOG = _GUID(
    0xD57C7288, 0xD4AD, 0x4768, (ctypes.c_ubyte * 8)(0xBE, 0x02, 0x9D, 0x96, 0x95, 0x32, 0xD9, 0x60)
)
_IID_ISHELL_ITEM = _GUID(
    0x43826D1E, 0xE718, 0x42EE, (ctypes.c_ubyte * 8)(0xBC, 0x55, 0xA1, 0xE2, 0x61, 0xC3, 0x7B, 0xFE)
)


def is_available() -> bool:
    """原生文件选择器是否可用（仅 Windows 启用，其余平台统一走内置浏览器）。"""
    return sys.platform == "win32"


def is_busy() -> bool:
    return _picker_lock.locked()


def try_begin_session() -> bool:
    """非阻塞尝试占用单实例选择器会话，已有弹窗打开时返回 False。"""
    return _picker_lock.acquire(blocking=False)


def end_session() -> None:
    """释放单实例选择器会话锁。"""
    try:
        _picker_lock.release()
    except RuntimeError:
        pass


def _normalize_filetypes(filetypes: str | Sequence[tuple[str, str]] | None) -> list[tuple[str, str]]:
    """把通用 filetypes 参数规范为 (label, semicolon-separated spec) 列表。"""
    if not filetypes or filetypes == "*":
        return []
    if isinstance(filetypes, str):
        spec = ";".join(p for p in filetypes.replace(",", ";").replace(" ", ";").split(";") if p)
        return [(spec, spec)] if spec else []

    specs: list[tuple[str, str]] = []
    for item in filetypes:
        if not isinstance(item, (tuple, list)) or len(item) < 2:
            continue
        label = str(item[0] or "").strip()
        raw_pattern = item[1]
        if isinstance(raw_pattern, (tuple, list)):
            spec = ";".join(str(t).strip() for t in raw_pattern if str(t).strip())
        else:
            spec = ";".join(p for p in str(raw_pattern or "").strip().replace(" ", ";").split(";") if p)
        if spec:
            specs.append((label or spec, spec))
    return specs


def _resolve_initial_dir(initialdir: str = "") -> str:
    """确定对话框初始目录：优先上次目录，其次传入目录，最后当前工作目录。"""
    for candidate in (last_dir, initialdir, os.getcwd()):
        if candidate and os.path.isdir(candidate):
            return os.path.abspath(candidate)
    return ""


def _set_dpi_awareness() -> None:
    """声明进程 DPI 感知，避免高分屏缩放下系统文件对话框发糊。"""
    global _dpi_initialized
    if _dpi_initialized:
        return
    _dpi_initialized = True
    if os.name != "nt":
        return
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except (AttributeError, OSError):
        pass
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        shcore.SetProcessDpiAwareness(2)
        return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.WinDLL("user32", use_last_error=True).SetProcessDPIAware()
    except (AttributeError, OSError):
        pass


@functools.lru_cache(maxsize=1)
def _get_win32_dlls():
    """加载并缓存弹窗所需的 7 个基础 Windows API 签名。"""
    c_vp, c_l, c_p = ctypes.c_void_p, ctypes.c_long, ctypes.POINTER
    dw, lpwsz = wintypes.DWORD, wintypes.LPCWSTR

    ole32 = ctypes.WinDLL("ole32")
    ole32.CoInitializeEx.argtypes, ole32.CoInitializeEx.restype = [c_vp, dw], c_l
    ole32.CoUninitialize.argtypes, ole32.CoUninitialize.restype = [], None
    ole32.CoCreateInstance.argtypes = [c_p(_GUID), c_vp, dw, c_p(_GUID), c_p(c_vp)]
    ole32.CoCreateInstance.restype = c_l
    ole32.CoTaskMemFree.argtypes, ole32.CoTaskMemFree.restype = [c_vp], None

    shell32 = ctypes.WinDLL("shell32")
    shell32.SHCreateItemFromParsingName.argtypes = [lpwsz, c_vp, c_p(_GUID), c_p(c_vp)]
    shell32.SHCreateItemFromParsingName.restype = c_l

    user32 = ctypes.WinDLL("user32")
    user32.CreateWindowExW.argtypes = [
        dw, lpwsz, lpwsz, dw, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, c_vp,
    ]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.DestroyWindow.argtypes, user32.DestroyWindow.restype = [wintypes.HWND], wintypes.BOOL

    return ole32, shell32, user32


def _vtable_call(com_ptr: ctypes.c_void_p, index: int, restype, *argtypes):
    vtable = ctypes.cast(com_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vtable[index])
    return lambda *args: fn(com_ptr, *args)


def _com_release(com_ptr: ctypes.c_void_p | None) -> None:
    if com_ptr and com_ptr.value:
        try:
            _vtable_call(com_ptr, _VT_RELEASE, ctypes.c_ulong)()
        except Exception:
            pass


def _configure_dialog(
    dialog_ptr: ctypes.c_void_p,
    shell32,
    *,
    pick_folders: bool,
    initial_dir: str,
    title: str,
    file_specs: Iterable[tuple[str, str]],
) -> None:
    """配置 IFileOpenDialog 的选项、标题、过滤器与初始目录。"""
    options = wintypes.DWORD(0)
    hr = _vtable_call(dialog_ptr, _VT_GET_OPTIONS, ctypes.c_long, ctypes.POINTER(wintypes.DWORD))(
        ctypes.byref(options)
    )
    if hr < 0:
        raise OSError(f"IFileDialog::GetOptions failed (hr={hr:#x})")

    flags = options.value | _FOS_FORCEFILESYSTEM | _FOS_PATHMUSTEXIST | _FOS_NOCHANGEDIR
    flags |= _FOS_PICKFOLDERS if pick_folders else _FOS_FILEMUSTEXIST
    hr = _vtable_call(dialog_ptr, _VT_SET_OPTIONS, ctypes.c_long, wintypes.DWORD)(flags)
    if hr < 0:
        raise OSError(f"IFileDialog::SetOptions failed (hr={hr:#x})")

    if title:
        _vtable_call(dialog_ptr, _VT_SET_TITLE, ctypes.c_long, wintypes.LPCWSTR)(str(title))

    specs = list(file_specs)
    if not pick_folders and specs:
        filter_array = (_COMDLG_FILTERSPEC * len(specs))(
            *(_COMDLG_FILTERSPEC(name, spec) for name, spec in specs)
        )
        hr = _vtable_call(
            dialog_ptr, _VT_SET_FILE_TYPES, ctypes.c_long, wintypes.UINT, ctypes.POINTER(_COMDLG_FILTERSPEC)
        )(len(specs), filter_array)
        if hr >= 0:
            _vtable_call(dialog_ptr, _VT_SET_FILE_TYPE_INDEX, ctypes.c_long, wintypes.UINT)(1)

    if initial_dir and os.path.isdir(initial_dir):
        folder_item = ctypes.c_void_p()
        try:
            hr = shell32.SHCreateItemFromParsingName(
                os.path.abspath(initial_dir), None, ctypes.byref(_IID_ISHELL_ITEM), ctypes.byref(folder_item)
            )
            if hr >= 0 and folder_item.value:
                _vtable_call(dialog_ptr, _VT_SET_FOLDER, ctypes.c_long, ctypes.c_void_p)(folder_item)
        finally:
            _com_release(folder_item)


def _run_windows_dialog(
    *,
    pick_folders: bool,
    initial_dir: str = "",
    title: str = "",
    filetypes: str | Sequence[tuple[str, str]] | None = None,
) -> str:
    """在当前 STA 线程弹出 Windows 现代 IFileOpenDialog 并返回选中路径。"""
    _set_dpi_awareness()
    ole32, shell32, user32 = _get_win32_dlls()

    hr_init = ole32.CoInitializeEx(None, _COINIT_APARTMENTTHREADED | _COINIT_DISABLE_OLE1DDE)
    should_uninit = hr_init in (_S_OK, _S_FALSE)
    if hr_init < 0 and hr_init != _RPC_E_CHANGED_MODE:
        raise OSError(f"CoInitializeEx failed (hr={hr_init:#x})")

    dialog_ptr, result_item, owner_hwnd = ctypes.c_void_p(), ctypes.c_void_p(), 0
    try:
        hr = ole32.CoCreateInstance(
            ctypes.byref(_CLSID_FILE_OPEN_DIALOG), None, _CLSCTX_INPROC_SERVER,
            ctypes.byref(_IID_IFILE_OPEN_DIALOG), ctypes.byref(dialog_ptr),
        )
        if hr < 0 or not dialog_ptr.value:
            raise OSError(f"CoCreateInstance(IFileOpenDialog) failed (hr={hr:#x})")

        _configure_dialog(
            dialog_ptr, shell32, pick_folders=pick_folders, initial_dir=initial_dir,
            title=title, file_specs=_normalize_filetypes(filetypes),
        )

        # 用不可见置顶工具窗口作 owner，让系统弹窗稳定出现在浏览器前方。
        owner_hwnd = user32.CreateWindowExW(
            _WS_EX_TOPMOST | _WS_EX_TOOLWINDOW, "STATIC", "", _WS_POPUP,
            0, 0, 0, 0, None, None, None, None,
        ) or 0

        hr_show = _vtable_call(dialog_ptr, _VT_SHOW, ctypes.c_long, wintypes.HWND)(owner_hwnd)
        if hr_show == _HRESULT_ERROR_CANCELLED:
            return ""
        if hr_show < 0:
            raise OSError(f"IModalWindow::Show failed (hr={hr_show:#x})")

        hr_res = _vtable_call(
            dialog_ptr, _VT_GET_RESULT, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p)
        )(ctypes.byref(result_item))
        if hr_res < 0 or not result_item.value:
            return ""

        path_ptr = ctypes.c_void_p()
        hr_name = _vtable_call(
            result_item, _VT_ISHELLITEM_GET_DISPLAY_NAME, ctypes.c_long,
            wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p),
        )(_SIGDN_FILESYSPATH, ctypes.byref(path_ptr))
        if hr_name < 0 or not path_ptr.value:
            return ""

        try:
            return ctypes.wstring_at(path_ptr.value)
        finally:
            ole32.CoTaskMemFree(path_ptr)
    finally:
        if owner_hwnd:
            try:
                user32.DestroyWindow(owner_hwnd)
            except Exception:
                pass
        _com_release(result_item)
        _com_release(dialog_ptr)
        if should_uninit:
            ole32.CoUninitialize()


def open_file_selector(initialdir: str = "", title: str = "", filetypes="*") -> str:
    """打开 Windows 原生文件选择对话框，取消或不可用时返回空字符串。"""
    global last_dir
    if not is_available():
        return ""
    try:
        filename = _run_windows_dialog(
            pick_folders=False, initial_dir=_resolve_initial_dir(initialdir),
            title=title, filetypes=filetypes,
        )
        if filename:
            last_dir = os.path.dirname(filename)
        return filename
    except Exception as exc:
        log.warning("Native file dialog failed / 原生文件选择窗口调用失败: %s", exc)
        return ""


def open_directory_selector(initialdir: str = "", title: str = "") -> str:
    """打开 Windows 原生文件夹选择对话框，取消或不可用时返回空字符串。"""
    global last_dir
    if not is_available():
        return ""
    try:
        directory = _run_windows_dialog(
            pick_folders=True, initial_dir=_resolve_initial_dir(initialdir), title=title,
        )
        if directory:
            last_dir = directory
        return directory
    except Exception as exc:
        log.warning("Native folder dialog failed / 原生目录选择窗口调用失败: %s", exc)
        return ""
