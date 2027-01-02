import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import runtime_profiles as rp


def _host(gpus, *, has_kfd=None):
    return {
        "gpus": gpus,
        "has_nvidia": any(g["vendor"] == "nvidia" for g in gpus),
        "has_amd": any(g["vendor"] == "amd" for g in gpus),
        "has_amd_discrete": any(g["vendor"] == "amd" and not g["is_integrated"] for g in gpus),
        "has_kfd": has_kfd,
    }


class ProfileDefinitionAndSelectionTests(unittest.TestCase):
    def test_auto_select_prefers_cuda_when_nvidia_dgpu_and_amd_igpu_coexist(self):
        host = _host([
            {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576, "pnp_id": "PCI\\VEN_10DE"},
            {"name": "AMD Radeon(TM) Graphics", "vendor": "amd", "is_integrated": True, "vram_mb": 512, "pnp_id": "PCI\\VEN_1002"},
        ])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            self.assertEqual(rp.select_profile("auto", "win32", host).profile_id, "cuda130")
            self.assertEqual(rp.select_profile("auto", "linux", host).profile_id, "cuda130")

    def test_auto_select_rocm_by_platform_for_amd_host(self):
        host = _host([
            {"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "is_integrated": False, "vram_mb": 24576, "pnp_id": "PCI\\VEN_1002"},
        ])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            self.assertEqual(rp.select_profile("auto", "win32", host).profile_id, "rocm_win")
            self.assertEqual(rp.select_profile("auto", "linux", host).profile_id, "rocm_linux")

    def test_explicit_backend_and_env_override(self):
        nv_host = _host([
            {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
        ])
        self.assertEqual(rp.select_profile("rocm", "win32", nv_host).profile_id, "rocm_win")
        self.assertEqual(rp.select_profile("rocm", "linux", nv_host).profile_id, "rocm_linux")

        with patch.dict(os.environ, {rp.ENV_GPU_BACKEND: "rocm"}):
            self.assertEqual(rp.select_profile("auto", "linux", nv_host).profile_id, "rocm_linux")
            # Explicit argument overrides env var
            self.assertEqual(rp.select_profile("cuda", "linux", nv_host).profile_id, "cuda130")


class VenvDetectionAndMismatchTests(unittest.TestCase):
    def test_marker_roundtrip_and_fallback_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv_root = Path(tmp) / "venv"
            marker = rp.write_venv_profile_marker(venv_root, rp.ROCM_WIN_PROFILE)
            self.assertEqual(marker.name, rp.VENV_PROFILE_MARKER)
            data = rp.read_venv_profile_marker(venv_root)
            self.assertIsNotNone(data)
            self.assertEqual(data["profile_id"], "rocm_win")
            self.assertEqual(data["backend"], "rocm")
            # Even before torch dist-info exists, marker identifies backend
            self.assertEqual(rp.detect_installed_backend(venv_root=venv_root), "rocm")
            # Explicit torch version takes precedence over marker
            self.assertEqual(
                rp.detect_installed_backend(venv_root=venv_root, installed_torch_version="2.12.1+cu130"),
                "cuda",
            )

    def test_no_false_positive_for_same_vendor_or_nvidia_with_amd_igpu(self):
        nv_plus_amd_igpu = _host([
            {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
            {"name": "AMD Radeon(TM) Graphics", "vendor": "amd", "is_integrated": True, "vram_mb": 512, "pnp_id": None},
        ])
        amd_only = _host([
            {"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
        ])
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(rp.ENV_GPU_BACKEND, None)
            self.assertFalse(rp.check_venv_hardware_mismatch("cuda", nv_plus_amd_igpu, "auto")["mismatch"])
            self.assertFalse(rp.check_venv_hardware_mismatch("rocm", amd_only, "auto")["mismatch"])
            self.assertFalse(rp.check_venv_hardware_mismatch("cuda", _host([]), "auto")["mismatch"])
            self.assertFalse(rp.check_venv_hardware_mismatch(None, amd_only, "auto")["mismatch"])

    def test_system_python_and_external_dir_mismatch_never_suggests_deleting_dir(self):
        amd_host = _host([
            {"name": "AMD Radeon RX 9070 XT", "vendor": "amd", "is_integrated": False, "vram_mb": 16384, "pnp_id": "PCI\\VEN_1002"},
        ])
        for target_path in ("/usr", "/tmp/external-python"):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(rp.ENV_GPU_BACKEND, None)
                res = rp.check_venv_hardware_mismatch(
                    "cuda",
                    amd_host,
                    requested_backend="auto",
                    venv_path=target_path,
                    python_executable="/usr/bin/python3.12",
                    platform_name="linux",
                )
            self.assertTrue(res["mismatch"])
            self.assertNotIn("删除", res["message_zh"])
            self.assertNotIn("delete", res["message_en"].lower())
            self.assertIn("--use-system-python", res["message_zh"])


class VersionMatchAndFormattingTests(unittest.TestCase):
    def test_torch_version_matches_profile(self):
        self.assertTrue(rp.torch_version_matches_profile("2.12.1+cu130", "0.27.1+cu130", "cuda130"))
        self.assertFalse(rp.torch_version_matches_profile("2.12.1+cu128", "0.27.1+cu128", "cuda130"))

        self.assertTrue(rp.torch_version_matches_profile("2.12.1+rocm7.2", "0.27.1+rocm7.2", "rocm_linux"))
        self.assertTrue(rp.torch_version_matches_profile("2.12.1+rocm7.2.1", "0.27.1+rocm7.2.1", "rocm_linux"))
        self.assertFalse(rp.torch_version_matches_profile("2.12.1+cu130", "0.27.1+cu130", "rocm_linux"))

        self.assertTrue(rp.torch_version_matches_profile("2.9.1+rocm7.2.1", "0.24.1+rocm7.2.1", "rocm_win"))
        self.assertFalse(rp.torch_version_matches_profile("2.9.1+rocm7.2", "0.24.1+rocm7.2", "rocm_win"))
        self.assertFalse(rp.torch_version_matches_profile(None, "0.24.1+rocm7.2.1", "rocm_win"))

    def test_resolve_onnxruntime_spec_cpu_uses_plain_onnxruntime(self):
        pkg, pinned, spec = rp.resolve_onnxruntime_spec("cpu", platform_name="linux", env_version="")
        self.assertEqual((pkg, pinned, spec), ("onnxruntime", None, "onnxruntime"))

    def test_install_plan_formats_vram_gb_and_warns_on_low_disk_space(self):
        host = _host([
            {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
        ])
        with patch.object(rp, "_disk_free_info", return_value=(9.4, "D:")):
            low_text = rp.format_install_plan(host, rp.CUDA130_PROFILE, use_color=False)
        self.assertIn("24 GB", low_text)
        self.assertIn("9.4 GB", low_text)
        self.assertIn("15+", low_text)

        with patch.object(rp, "_disk_free_info", return_value=(40.0, "D:")):
            ok_text = rp.format_install_plan(host, rp.CUDA130_PROFILE, use_color=False)
        self.assertIn("24 GB", ok_text)
        self.assertNotIn("15+", ok_text)


class HostDetectionAndCLITests(unittest.TestCase):
    def test_windows_host_probe_prefers_registry_without_spawning_subprocesses(self):
        reg_gpus = [
            {"name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU", "vendor": "nvidia", "is_integrated": False, "vram_mb": 12227, "pnp_id": "PCI\\VEN_10DE&DEV_2F18"},
            {"name": "AMD Radeon(TM) 610M", "vendor": "amd", "is_integrated": True, "vram_mb": 512, "pnp_id": "PCI\\VEN_1002&DEV_13C0"},
        ]
        with patch.object(rp, "_probe_windows_registry", return_value=reg_gpus), \
             patch.object(rp, "_probe_windows_cim") as cim_mock, \
             patch.object(rp, "_probe_windows_wmic") as wmic_mock, \
             patch.object(rp, "_probe_nvidia_smi") as nv_mock:
            info = rp.detect_host_gpus(platform_name="win32")
        self.assertTrue(info["has_nvidia"])
        self.assertTrue(info["has_amd"])
        self.assertFalse(info["has_amd_discrete"])
        self.assertEqual(info["gpus"][0]["vram_mb"], 12227)
        cim_mock.assert_not_called()
        wmic_mock.assert_not_called()
        nv_mock.assert_not_called()

    def test_windows_host_probe_enriches_registry_nvidia_only_when_vram_missing(self):
        reg_gpus = [
            {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": None, "pnp_id": "PCI\\VEN_10DE&DEV_2684"},
        ]
        with patch.object(rp, "_probe_windows_registry", return_value=reg_gpus), \
             patch.object(rp, "_probe_windows_cim") as cim_mock, \
             patch.object(rp, "_probe_nvidia_smi", return_value=[
                 {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24564, "pnp_id": None}
             ]) as nv_mock:
            info = rp.detect_host_gpus(platform_name="win32")
        cim_mock.assert_not_called()
        nv_mock.assert_called_once()
        self.assertEqual(info["gpus"][0]["vram_mb"], 24564)

    def test_windows_host_probe_merges_cim_and_nvidia_smi(self):
        cim_json = json.dumps([
            {"Name": "NVIDIA GeForce RTX 4090", "PNPDeviceID": "PCI\\VEN_10DE&DEV_2684", "AdapterRAM": 4293918720},
            {"Name": "AMD Radeon(TM) Graphics", "PNPDeviceID": "PCI\\VEN_1002&DEV_164E", "AdapterRAM": 536870912},
            {"Name": "Microsoft Remote Display Adapter", "PNPDeviceID": "SWD\\REMOTEDISPLAY", "AdapterRAM": 0},
        ])
        with patch.object(rp, "_probe_windows_registry", return_value=[]), \
             patch.object(rp, "_probe_nvidia_smi", return_value=[
                 {"name": "NVIDIA GeForce RTX 4090", "vendor": "nvidia", "is_integrated": False, "vram_mb": 24564, "pnp_id": None}
             ]), patch.object(rp.shutil, "which", return_value="powershell"), \
             patch.object(rp, "_run_probe", return_value=cim_json):
            info = rp.detect_host_gpus(platform_name="win32")
        self.assertTrue(info["has_nvidia"])
        self.assertTrue(info["has_amd"])
        self.assertFalse(info["has_amd_discrete"])
        self.assertIsNone(info["has_kfd"])
        self.assertEqual(len(info["gpus"]), 2)
        self.assertEqual(info["gpus"][0]["vram_mb"], 24564)
        self.assertTrue(info["gpus"][1]["is_integrated"])

    def test_windows_registry_probe_filters_phantom_gpus_supports_multi_gpu_and_driverless_devices(self):
        fake_keys = {
            "0000": {"DriverDesc": "GameViewer Virtual Display Adapter", "MatchingDeviceId": "Root\\GameViewerIddDriver"},
            "0001": {
                "DriverDesc": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
                "MatchingDeviceId": "PCI\\VEN_10DE&DEV_2F18",
                "HardwareInformation.qwMemorySize": 12227 * 1024 * 1024,
            },
            "0002": {
                "DriverDesc": "AMD Radeon(TM) 610M",
                "MatchingDeviceId": "PCI\\VEN_1002&DEV_13C0",
                "HardwareInformation.qwMemorySize": 512 * 1024 * 1024,
            },
            # Stale phantom card left after swapping GPU without DDU.
            "0003": {
                "DriverDesc": "NVIDIA GeForce RTX 3090",
                "MatchingDeviceId": "PCI\\VEN_10DE&DEV_2204",
                "HardwareInformation.qwMemorySize": 24576 * 1024 * 1024,
            },
            # Brand-new GPU running on generic Microsoft Basic Display Adapter.
            "0004": {
                "DriverDesc": "Microsoft Basic Display Adapter",
                "MatchingDeviceId": "PCI\\CC_0300",
            },
        }

        class _FakeKey:
            def __init__(self, data):
                self.data = data

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def Close(self):
                pass

        class _FakeWinreg:
            HKEY_LOCAL_MACHINE = object()

            @staticmethod
            def OpenKey(parent, path):
                if parent is _FakeWinreg.HKEY_LOCAL_MACHINE:
                    return _FakeKey(fake_keys)
                if path in parent.data:
                    return _FakeKey(parent.data[path])
                raise OSError("missing subkey")

            @staticmethod
            def QueryValueEx(key, name):
                if name in key.data:
                    return key.data[name], 1
                raise OSError("missing value")

        present_multi = [
            ("ROOT\\DISPLAY\\0000", "0000", "GameViewer Virtual Display Adapter"),
            ("PCI\\VEN_10DE&DEV_2F18&SUBSYS_60541D05\\1", "0001", "NVIDIA GeForce RTX 5070 Ti Laptop GPU"),
            ("PCI\\VEN_1002&DEV_13C0&SUBSYS_50041D05\\2", "0002", "AMD Radeon(TM) 610M"),
        ]
        with patch.dict(sys.modules, {"winreg": _FakeWinreg}), \
             patch.object(rp, "_present_windows_display_devices", return_value=present_multi):
            gpus = rp._probe_windows_registry()
        self.assertEqual([g["name"] for g in gpus], ["NVIDIA GeForce RTX 5070 Ti Laptop GPU", "AMD Radeon(TM) 610M"])
        self.assertEqual([g["vendor"] for g in gpus], ["nvidia", "amd"])
        self.assertEqual([g["vram_mb"] for g in gpus], [12227, 512])

        # Phantom NVIDIA key 0003 is ignored when only driverless AMD GPU 0004 is present.
        present_driverless_amd = [
            ("PCI\\VEN_1002&DEV_744C&SUBSYS_00000000\\1", "0004", "Microsoft Basic Display Adapter"),
        ]
        with patch.dict(sys.modules, {"winreg": _FakeWinreg}), \
             patch.object(rp, "_present_windows_display_devices", return_value=present_driverless_amd):
            amd_only = rp._probe_windows_registry()
        self.assertEqual(len(amd_only), 1)
        self.assertEqual(amd_only[0]["vendor"], "amd")
        self.assertEqual(amd_only[0]["pnp_id"], "PCI\\VEN_1002&DEV_744C&SUBSYS_00000000\\1")

        # When cfgmgr32 is unavailable (None), registry probe returns [] so CIM fallback runs.
        with patch.dict(sys.modules, {"winreg": _FakeWinreg}), \
             patch.object(rp, "_present_windows_display_devices", return_value=None), \
             patch.object(rp, "_probe_windows_cim", return_value=[
                 {"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "is_integrated": False, "vram_mb": 4095, "pnp_id": "PCI\\VEN_1002"}
             ]) as cim_mock, \
             patch.object(rp, "_probe_nvidia_smi", return_value=[]):
            info = rp.detect_host_gpus(platform_name="win32")
        cim_mock.assert_called_once()
        self.assertTrue(info["has_amd"])
        self.assertFalse(info["has_nvidia"])

    @unittest.skipUnless(sys.platform == "win32", "cfgmgr32 multi-string ctypes parsing test")
    def test_present_windows_display_devices_splits_utf16_multi_string_for_multiple_gpus(self):
        import ctypes

        multi = "ROOT\\DISPLAY\\0000\x00PCI\\VEN_10DE&DEV_2F18\\1\x00PCI\\VEN_1002&DEV_13C0\\2\x00\x00"
        dev_props = {
            1: (f"{rp._DISPLAY_CLASS_GUID.upper()}\\0000", "Virtual Display"),
            2: (f"{rp._DISPLAY_CLASS_GUID}\\0001", "NVIDIA RTX"),
            3: (f"{rp._DISPLAY_CLASS_GUID}\\0002", "AMD iGPU"),
        }
        id_to_inst = {
            "ROOT\\DISPLAY\\0000": 1,
            "PCI\\VEN_10DE&DEV_2F18\\1": 2,
            "PCI\\VEN_1002&DEV_13C0\\2": 3,
        }

        class _FakeFn:
            def __init__(self, impl):
                self._impl = impl
                self.argtypes = None
                self.restype = None

            def __call__(self, *args):
                return self._impl(*args)

        class _FakeCfgmgr32:
            def __init__(self):
                self.CM_Get_Device_ID_List_SizeW = _FakeFn(self._get_size)
                self.CM_Get_Device_ID_ListW = _FakeFn(self._get_list)
                self.CM_Locate_DevNodeW = _FakeFn(self._locate)
                self.CM_Get_DevNode_Registry_PropertyW = _FakeFn(self._get_prop)

            @staticmethod
            def _get_size(size_ptr, _guid, _flags):
                size_ptr._obj.value = len(multi)
                return rp._CR_SUCCESS

            @staticmethod
            def _get_list(_guid, buf, buf_len, _flags):
                for idx, ch in enumerate(multi[:buf_len]):
                    buf[idx] = ch
                return rp._CR_SUCCESS

            @staticmethod
            def _locate(inst_ptr, dev_id, flags):
                assert flags == rp._CM_LOCATE_DEVNODE_NORMAL
                inst_ptr._obj.value = id_to_inst[dev_id]
                return rp._CR_SUCCESS

            @staticmethod
            def _get_prop(devinst, prop, _reg_type, buf, _len_ptr, _flags):
                val = dev_props[devinst][0 if prop == rp._CM_DRP_DRIVER else 1]
                buf.value = val
                return rp._CR_SUCCESS

        with patch.object(ctypes, "WinDLL", return_value=_FakeCfgmgr32()):
            devices = rp._present_windows_display_devices()
        self.assertEqual(devices, [
            ("ROOT\\DISPLAY\\0000", "0000", "Virtual Display"),
            ("PCI\\VEN_10DE&DEV_2F18\\1", "0001", "NVIDIA RTX"),
            ("PCI\\VEN_1002&DEV_13C0\\2", "0002", "AMD iGPU"),
        ])

    def test_cli_probe_and_check_mismatch_exit_codes(self):
        amd_host = _host([
            {"name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "is_integrated": False, "vram_mb": 24576, "pnp_id": None},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            venv_root = Path(tmp) / "venv"
            rp.write_venv_profile_marker(venv_root, rp.CUDA130_PROFILE)

            buf = io.StringIO()
            with patch.object(rp, "detect_host_gpus", return_value=amd_host), \
                 patch.dict(os.environ, {}, clear=False), \
                 patch.object(sys, "stdout", buf):
                os.environ.pop(rp.ENV_GPU_BACKEND, None)
                rc_probe = rp.main(["probe", "--platform", "win32", "--format", "json"])
            self.assertEqual(rc_probe, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["profile"]["profile_id"], "rocm_win")

            buf2 = io.StringIO()
            with patch.object(rp, "detect_host_gpus", return_value=amd_host), \
                 patch.dict(os.environ, {}, clear=False), \
                 patch.object(sys, "stdout", buf2):
                os.environ.pop(rp.ENV_GPU_BACKEND, None)
                rc_mismatch = rp.main(["check-mismatch", "--venv", str(venv_root), "--platform", "win32", "--format", "json"])
            self.assertEqual(rc_mismatch, 2)
            mismatch_payload = json.loads(buf2.getvalue())
            self.assertTrue(mismatch_payload["mismatch"])

            # Rewrite marker as rocm_win -> exit code 0
            rp.write_venv_profile_marker(venv_root, rp.ROCM_WIN_PROFILE)
            buf3 = io.StringIO()
            with patch.object(rp, "detect_host_gpus", return_value=amd_host), \
                 patch.dict(os.environ, {}, clear=False), \
                 patch.object(sys, "stdout", buf3):
                os.environ.pop(rp.ENV_GPU_BACKEND, None)
                rc_ok = rp.main(["check-mismatch", "--venv", str(venv_root), "--platform", "win32", "--format", "json"])
            self.assertEqual(rc_ok, 0)
            self.assertFalse(json.loads(buf3.getvalue())["mismatch"])


if __name__ == "__main__":
    unittest.main()
