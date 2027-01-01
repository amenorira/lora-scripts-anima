"""Tests for Windows native file/folder picker and /api/pick_file routes."""

from __future__ import annotations

import asyncio
import builtins
import ctypes
import importlib.util
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.server.routes import system as system_routes
from backend.utils import native_picker


class NativePickerUnitTests(unittest.TestCase):
    def tearDown(self) -> None:
        native_picker.end_session()

    def test_import_safe_on_non_windows_without_wintypes(self):
        real_import = builtins.__import__

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            if (name == "ctypes" and fromlist and "wintypes" in fromlist) or name == "ctypes.wintypes":
                raise ValueError("_type_ 'v' not supported")
            return real_import(name, globals, locals, fromlist, level)

        spec = importlib.util.spec_from_file_location("_test_native_picker_linux", native_picker.__file__)
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, "platform", "linux"), \
             patch.object(builtins, "__import__", side_effect=guarded_import):
            spec.loader.exec_module(module)
            self.assertIsNone(module.wintypes)
            self.assertFalse(module.is_available())

    def test_is_available_windows_only_without_warning(self):
        with patch.object(native_picker.sys, "platform", "win32"):
            self.assertTrue(native_picker.is_available())
        for other in ("linux", "darwin"):
            with patch.object(native_picker.sys, "platform", other), \
                 patch.object(native_picker.log, "warning") as warn_mock:
                self.assertFalse(native_picker.is_available())
                self.assertEqual(native_picker.open_file_selector(), "")
                self.assertEqual(native_picker.open_directory_selector(), "")
                warn_mock.assert_not_called()

    def test_normalize_filetypes(self):
        self.assertEqual(native_picker._normalize_filetypes("*"), [])
        self.assertEqual(native_picker._normalize_filetypes(None), [])
        self.assertEqual(
            native_picker._normalize_filetypes([
                ("Model files", "*.safetensors;*.ckpt;*.pt;*.pth"),
                ("Images", "*.png *.jpg"),
                ("All files", "*.*"),
                ("Empty", ""),
            ]),
            [
                ("Model files", "*.safetensors;*.ckpt;*.pt;*.pth"),
                ("Images", "*.png;*.jpg"),
                ("All files", "*.*"),
            ],
        )
        self.assertEqual(
            native_picker._normalize_filetypes([("", ("*.txt", "*.md"))]),
            [("*.txt;*.md", "*.txt;*.md")],
        )

    def test_resolve_initial_dir_priority(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            prev_last = native_picker.last_dir
            try:
                native_picker.last_dir = tmp1
                self.assertEqual(native_picker._resolve_initial_dir(tmp2), os.path.abspath(tmp1))

                native_picker.last_dir = os.path.join(tmp1, "does-not-exist")
                self.assertEqual(native_picker._resolve_initial_dir(tmp2), os.path.abspath(tmp2))

                native_picker.last_dir = ""
                self.assertEqual(
                    native_picker._resolve_initial_dir(os.path.join(tmp2, "missing")),
                    os.path.abspath(os.getcwd()),
                )
            finally:
                native_picker.last_dir = prev_last

    def test_single_session_lock(self):
        self.assertFalse(native_picker.is_busy())
        self.assertTrue(native_picker.try_begin_session())
        self.assertTrue(native_picker.is_busy())
        self.assertFalse(native_picker.try_begin_session())
        native_picker.end_session()
        self.assertFalse(native_picker.is_busy())
        native_picker.end_session()

    @unittest.skipUnless(sys.platform == "win32", "Windows COM IFileOpenDialog check")
    def test_windows_com_dialog_configure_and_owner_window_lifecycle(self):
        """Verify real COM IFileOpenDialog creation, configuration and cleanup without blocking UI."""
        ole32, shell32, user32 = native_picker._get_win32_dlls()
        hr_init = ole32.CoInitializeEx(
            None, native_picker._COINIT_APARTMENTTHREADED | native_picker._COINIT_DISABLE_OLE1DDE
        )
        should_uninit = hr_init in (native_picker._S_OK, native_picker._S_FALSE)
        self.assertTrue(hr_init >= 0 or hr_init == native_picker._RPC_E_CHANGED_MODE)

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                for pick_folders in (False, True):
                    dialog_ptr = ctypes.c_void_p()
                    try:
                        hr = ole32.CoCreateInstance(
                            ctypes.byref(native_picker._CLSID_FILE_OPEN_DIALOG),
                            None,
                            native_picker._CLSCTX_INPROC_SERVER,
                            ctypes.byref(native_picker._IID_IFILE_OPEN_DIALOG),
                            ctypes.byref(dialog_ptr),
                        )
                        self.assertGreaterEqual(hr, 0)
                        self.assertTrue(bool(dialog_ptr.value))

                        native_picker._configure_dialog(
                            dialog_ptr,
                            shell32,
                            pick_folders=pick_folders,
                            initial_dir=tmpdir,
                            title="测试原生对话框",
                            file_specs=[
                                ("模型文件", "*.safetensors;*.ckpt;*.pt;*.pth"),
                                ("所有文件", "*.*"),
                            ],
                        )
                    finally:
                        native_picker._com_release(dialog_ptr)

                owner_hwnd = user32.CreateWindowExW(
                    native_picker._WS_EX_TOPMOST | native_picker._WS_EX_TOOLWINDOW,
                    "STATIC", "", native_picker._WS_POPUP,
                    0, 0, 0, 0, None, None, None, None,
                )
                self.assertTrue(bool(owner_hwnd))
                self.assertTrue(bool(user32.DestroyWindow(owner_hwnd)))
            finally:
                if should_uninit:
                    ole32.CoUninitialize()


class NativePickerRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        app = FastAPI()
        app.include_router(system_routes.router, prefix="/api")
        self.client = TestClient(app)

    def tearDown(self) -> None:
        native_picker.end_session()

    def test_file_picker_available_reflects_backend_state(self):
        with patch.object(system_routes, "native_picker_is_available", return_value=True):
            res = self.client.get("/api/file_picker_available")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["data"], {"available": True})

        with patch.object(system_routes, "native_picker_is_available", return_value=False):
            res = self.client.get("/api/file_picker_available")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["data"], {"available": False})

    def test_pick_file_unavailable_and_invalid_type(self):
        with patch.object(system_routes, "native_picker_is_available", return_value=False):
            res = self.client.get("/api/pick_file", params={"picker_type": "folder"})
            self.assertEqual(res.json()["status"], "fail")
            self.assertIn("unavailable", res.json()["message"])

        with patch.object(system_routes, "native_picker_is_available", return_value=True):
            res = self.client.get("/api/pick_file", params={"picker_type": "unknown-type"})
            self.assertEqual(res.json()["status"], "fail")
            self.assertFalse(native_picker.is_busy())

    def test_pick_file_busy_rejects_without_queueing(self):
        self.assertTrue(native_picker.try_begin_session())
        with patch.object(system_routes, "native_picker_is_available", return_value=True), \
             patch.object(system_routes, "open_directory_selector") as open_dir_mock:
            res = self.client.get("/api/pick_file", params={"picker_type": "folder"})
            self.assertEqual(res.json()["status"], "busy")
            open_dir_mock.assert_not_called()

    def test_cancelled_request_keeps_session_locked_until_dialog_closes(self):
        entered = threading.Event()
        release_dialog = threading.Event()

        def blocking_dialog(_initialdir: str, _title: str) -> str:
            entered.set()
            release_dialog.wait(timeout=5)
            return ""

        async def run_scenario():
            with patch.object(system_routes, "native_picker_is_available", return_value=True), \
                 patch.object(system_routes, "open_directory_selector", side_effect=blocking_dialog):
                task = asyncio.create_task(system_routes.pick_file(picker_type="folder"))
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertTrue(native_picker.is_busy())
                release_dialog.set()
                for _ in range(100):
                    if not native_picker.is_busy():
                        break
                    await asyncio.sleep(0.01)
                self.assertFalse(native_picker.is_busy())

        asyncio.run(run_scenario())

    def test_pick_file_folder_success_and_cancel_release_session(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            chosen = str(Path(tmpdir))
            with patch.object(system_routes, "native_picker_is_available", return_value=True), \
                 patch.object(system_routes, "open_directory_selector", return_value=chosen):
                res = self.client.get("/api/pick_file", params={"picker_type": "folder", "title": "选择目录"})
                body = res.json()
                self.assertEqual(body["status"], "success")
                self.assertTrue(body["data"]["path"])
                self.assertFalse(native_picker.is_busy())

        with patch.object(system_routes, "native_picker_is_available", return_value=True), \
             patch.object(system_routes, "open_directory_selector", return_value=""):
            res = self.client.get("/api/pick_file", params={"picker_type": "folder"})
            body = res.json()
            self.assertEqual(body["status"], "fail")
            self.assertIn("cancelled", body["message"])
            self.assertFalse(native_picker.is_busy())


if __name__ == "__main__":
    unittest.main()
