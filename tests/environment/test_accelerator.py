from importlib.machinery import PathFinder
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

from backend.core.install_jobs import InstallJobs
from backend.utils import accelerator as accel


def _make_fake_props(
    *,
    name: str,
    total_memory_gb: int = 24,
    major: int = 8,
    minor: int = 9,
    multi_processor_count: int = 128,
    gcn_arch_name: str | None = None,
):
    attrs = {
        "name": name,
        "total_memory": total_memory_gb * (1024**3),
        "major": major,
        "minor": minor,
        "multi_processor_count": multi_processor_count,
    }
    if gcn_arch_name is not None:
        attrs["gcnArchName"] = gcn_arch_name
    return types.SimpleNamespace(**attrs)


def _make_fake_torch(
    *,
    version: str,
    cuda_ver: str | None = None,
    hip_ver: str | None = None,
    available: bool = True,
    gpus: list | None = None,
    bf16_supported: bool = True,
    has_fp8: bool = True,
    has_sdpa: bool = True,
):
    gpu_list = list(gpus or [])
    mod = types.ModuleType("torch")
    mod.__version__ = version
    mod.version = types.SimpleNamespace(cuda=cuda_ver, hip=hip_ver)
    if has_fp8:
        mod.float8_e4m3fn = object()

    cuda_ns = types.SimpleNamespace(
        is_available=lambda: available,
        device_count=lambda: len(gpu_list),
        get_device_properties=lambda idx: gpu_list[idx],
        is_bf16_supported=lambda: bf16_supported,
    )
    mod.cuda = cuda_ns

    cudnn_ns = types.SimpleNamespace(
        is_available=lambda: bool(cuda_ver and available),
        version=lambda: 90700 if cuda_ver else None,
    )
    mod.backends = types.SimpleNamespace(cudnn=cudnn_ns)

    func_ns = types.SimpleNamespace()
    if has_sdpa:
        func_ns.scaled_dot_product_attention = lambda *a, **kw: None
    mod.nn = types.SimpleNamespace(functional=func_ns)
    return mod


class AcceleratorCapabilitiesTests(unittest.TestCase):
    def setUp(self):
        accel.clear_accelerator_cache()
        self.addCleanup(accel.clear_accelerator_cache)

    def test_cuda_sm89_capabilities(self):
        fake_torch = _make_fake_torch(
            version="2.12.1+cu130",
            cuda_ver="13.0",
            gpus=[_make_fake_props(name="NVIDIA GeForce RTX 4090", total_memory_gb=24, major=8, minor=9)],
        )
        pkgs = {"bitsandbytes": "0.50.2", "triton-windows": "3.7.1.post27", "xformers": "0.0.35"}
        with patch.dict(sys.modules, {"torch": fake_torch}), \
             patch.object(sys, "platform", "win32"), \
             patch.object(accel, "_package_version", side_effect=lambda name: pkgs.get(name)), \
             patch.object(accel, "_find_bnb_shared_libs", return_value=[Path("libbitsandbytes_cuda130.dll")]), \
             patch("tools.flash_attention.current_status", return_value={"can_install": True}), \
             patch("tools.moss_acceleration.current_status", return_value={"can_install": True, "reason": None}):
            snap = accel.get_accelerator_capabilities(force_refresh=True)

        self.assertEqual(snap["vendor"], "nvidia")
        self.assertEqual(snap["backend"], "cuda")
        self.assertEqual(snap["backend_version"], "13.0")
        self.assertEqual(snap["backend_label"], "CUDA 13.0")
        self.assertEqual(snap["visible_devices_env"], "CUDA_VISIBLE_DEVICES")
        self.assertEqual(snap["torch_device_type"], "cuda")
        self.assertEqual(snap["gpus"][0]["arch"], "sm_89")
        self.assertFalse(snap["gpus"][0]["is_integrated"])

        caps = snap["capabilities"]
        self.assertTrue(caps["bf16"])
        self.assertTrue(caps["tf32"])
        self.assertTrue(caps["fp8_software_dequant"])
        self.assertEqual(caps["fp8_scaled_mm_dtype"], "e4m3fn")
        self.assertTrue(caps["sdpa"])
        self.assertTrue(caps["flash_attn"]["supported"])
        self.assertTrue(caps["flash_attn"]["can_install"])
        self.assertTrue(caps["xformers"]["supported"])
        self.assertTrue(caps["xformers"]["installed"])
        self.assertTrue(caps["triton"]["installed"])
        self.assertEqual(caps["triton"]["package"], "triton-windows")
        self.assertTrue(caps["moss_accel"]["can_install"])
        self.assertTrue(caps["bitsandbytes_8bit"]["available"])
        self.assertEqual(caps["lycoris_kernel_backend"], "auto")
        self.assertTrue(caps["multi_gpu"])
        self.assertEqual(caps["onnx_providers"], ["CUDAExecutionProvider", "CPUExecutionProvider"])

        self.assertTrue(accel.is_cuda_backend())
        self.assertFalse(accel.is_rocm_backend())

    def test_rocm_linux_rdna3_rdna4_cdna3_capabilities(self):
        # 1. RDNA3 (gfx1100): fp8_software_dequant=True, fp8_scaled_mm_dtype=None, tf32=False
        rdna3_torch = _make_fake_torch(
            version="2.12.1+rocm7.2",
            hip_ver="7.2.53150-abc123",
            gpus=[_make_fake_props(name="AMD Radeon RX 7900 XTX", total_memory_gb=24, gcn_arch_name="gfx1100:sramecc+:xnack-")],
        )
        pkgs = {"pytorch-triton-rocm": "3.7.0", "bitsandbytes": "0.50.2"}
        with patch.dict(sys.modules, {"torch": rdna3_torch}), \
             patch.object(sys, "platform", "linux"), \
             patch.object(accel, "_package_version", side_effect=lambda name: pkgs.get(name)), \
             patch.object(accel, "_find_bnb_shared_libs", return_value=[Path("libbitsandbytes_rocm72.so")]), \
             patch.object(accel, "_verify_bnb_rocm_native_library", return_value=(True, None)):
            snap = accel.get_accelerator_capabilities(force_refresh=True)

        self.assertEqual(snap["vendor"], "amd")
        self.assertEqual(snap["backend"], "rocm")
        self.assertEqual(snap["visible_devices_env"], "HIP_VISIBLE_DEVICES")
        self.assertEqual(snap["gpus"][0]["arch"], "gfx1100")

        caps = snap["capabilities"]
        self.assertTrue(caps["bf16"])
        self.assertFalse(caps["tf32"])
        self.assertTrue(caps["fp8_software_dequant"])
        self.assertIsNone(caps["fp8_scaled_mm_dtype"])
        self.assertTrue(caps["sdpa"])
        self.assertFalse(caps["flash_attn"]["can_install"])
        self.assertFalse(caps["xformers"]["can_install"])
        self.assertFalse(caps["moss_accel"]["can_install"])
        self.assertTrue(caps["triton"]["supported"])
        self.assertTrue(caps["triton"]["installed"])
        self.assertFalse(caps["triton"]["can_install"])
        self.assertEqual(caps["triton"]["package"], "pytorch-triton-rocm")
        self.assertEqual(caps["triton"]["reason"], "bundled_with_rocm")
        self.assertTrue(caps["bitsandbytes_8bit"]["supported"])
        self.assertTrue(caps["bitsandbytes_8bit"]["available"])
        self.assertEqual(caps["lycoris_kernel_backend"], "torch")
        self.assertTrue(caps["multi_gpu"])
        self.assertEqual(
            caps["onnx_providers"],
            ["MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"],
        )
        self.assertTrue(accel.is_rocm_backend())

        # 2. RDNA4 (gfx1201): native e4m3fn
        rdna4_torch = _make_fake_torch(
            version="2.12.1+rocm7.2",
            hip_ver="7.2",
            gpus=[_make_fake_props(name="AMD Radeon RX 9070 XT", total_memory_gb=16, gcn_arch_name="gfx1201")],
        )
        with patch.dict(sys.modules, {"torch": rdna4_torch}), \
             patch.object(sys, "platform", "linux"), \
             patch.object(accel, "_package_version", return_value=None):
            rdna4_caps = accel.get_accelerator_capabilities(force_refresh=True)["capabilities"]
        self.assertEqual(rdna4_caps["fp8_scaled_mm_dtype"], "e4m3fn")
        self.assertFalse(rdna4_caps["tf32"])

        # 3. CDNA3 (gfx942): native e4m3fnuz
        cdna3_torch = _make_fake_torch(
            version="2.12.1+rocm7.2",
            hip_ver="7.2",
            gpus=[_make_fake_props(name="AMD Instinct MI300X", total_memory_gb=192, gcn_arch_name="gfx942")],
        )
        with patch.dict(sys.modules, {"torch": cdna3_torch}), \
             patch.object(sys, "platform", "linux"), \
             patch.object(accel, "_package_version", return_value=None):
            cdna3_caps = accel.get_accelerator_capabilities(force_refresh=True)["capabilities"]
        self.assertEqual(cdna3_caps["fp8_scaled_mm_dtype"], "e4m3fnuz")
        self.assertFalse(cdna3_caps["tf32"])

    def test_rocm_windows_capabilities_and_discrete_gpu_filtering(self):
        win_rocm_torch = _make_fake_torch(
            version="2.9.1+rocm7.2.1",
            hip_ver="7.2.1",
            gpus=[
                _make_fake_props(name="AMD Radeon RX 7900 XTX", total_memory_gb=24, gcn_arch_name="gfx1100"),
                _make_fake_props(name="AMD Radeon(TM) Graphics", total_memory_gb=1, gcn_arch_name="gfx1036"),
            ],
        )
        with patch.dict(sys.modules, {"torch": win_rocm_torch}), \
             patch.object(sys, "platform", "win32"), \
             patch.object(accel, "_package_version", return_value=None), \
             patch.object(accel, "_find_bnb_shared_libs", return_value=[]):
            snap = accel.get_accelerator_capabilities(force_refresh=True)

        self.assertEqual(snap["backend_label"], "ROCm 7.2.1")
        self.assertEqual(accel.preferred_discrete_gpu_indices(snap["gpus"]), [0])
        # All-iGPU fallback returns all indices instead of empty list
        self.assertEqual(accel.preferred_discrete_gpu_indices([snap["gpus"][1]]), [1])

        caps = snap["capabilities"]
        self.assertFalse(caps["multi_gpu"])
        self.assertFalse(caps["tf32"])
        self.assertTrue(caps["fp8_software_dequant"])
        self.assertIsNone(caps["fp8_scaled_mm_dtype"])
        self.assertFalse(caps["triton"]["supported"])
        self.assertFalse(caps["triton"]["can_install"])
        self.assertEqual(caps["triton"]["reason"], "rocm_windows_unsupported")
        self.assertFalse(caps["bitsandbytes_8bit"]["supported"])
        self.assertFalse(caps["bitsandbytes_8bit"]["available"])
        self.assertEqual(caps["lycoris_kernel_backend"], "torch")
        self.assertEqual(caps["onnx_providers"], ["DmlExecutionProvider", "CPUExecutionProvider"])

    def test_cpu_fallback_and_cache_isolation(self):
        cpu_torch = _make_fake_torch(version="2.12.1+cpu", available=False)
        with patch.dict(sys.modules, {"torch": cpu_torch}), \
             patch.object(accel, "_package_version", return_value=None):
            snap = accel.get_accelerator_capabilities(force_refresh=True)
            self.assertEqual(snap["vendor"], "cpu")
            self.assertEqual(snap["backend"], "cpu")
            self.assertEqual(snap["backend_label"], "CPU")
            self.assertEqual(snap["torch_device_type"], "cpu")
            self.assertFalse(snap["capabilities"]["bf16"])
            self.assertFalse(snap["capabilities"]["tf32"])
            self.assertFalse(snap["capabilities"]["fp8_software_dequant"])
            self.assertFalse(snap["capabilities"]["multi_gpu"])
            self.assertEqual(snap["capabilities"]["onnx_providers"], ["CPUExecutionProvider"])

            # Mutating returned snapshot must not corrupt cached copy
            snap["backend"] = "mutated"
            snap2 = accel.get_accelerator_capabilities()
            self.assertEqual(snap2["backend"], "cpu")

    def test_rocm_linux_bitsandbytes_rejects_cpu_lib_version_mismatch_and_mock_loader(self):
        rdna3_torch = _make_fake_torch(
            version="2.12.1+rocm7.2",
            hip_ver="7.2.53150-abc123",
            gpus=[_make_fake_props(name="AMD Radeon RX 7900 XTX", total_memory_gb=24, gcn_arch_name="gfx1100")],
        )
        pkgs = {"pytorch-triton-rocm": "3.7.0", "bitsandbytes": "0.50.2"}

        # 1. Only libbitsandbytes_cpu.so exists (no libbitsandbytes_rocm*.so) -> must be unavailable
        # even if importing bitsandbytes succeeds.
        fake_bnb = types.ModuleType("bitsandbytes")
        with patch.dict(sys.modules, {"torch": rdna3_torch, "bitsandbytes": fake_bnb}), \
             patch.object(sys, "platform", "linux"), \
             patch.object(accel, "_package_version", side_effect=lambda name: pkgs.get(name)), \
             patch.object(accel, "_find_bnb_shared_libs", side_effect=lambda patterns: [] if any("rocm" in p for p in patterns) else [Path("libbitsandbytes_cpu.so")]):
            bnb_cap = accel.get_accelerator_capabilities(force_refresh=True)["capabilities"]["bitsandbytes_8bit"]
        self.assertTrue(bnb_cap["supported"])
        self.assertFalse(bnb_cap["available"])
        self.assertEqual(bnb_cap["reason"], "rocm_library_missing")

        # 2. Only ROCm 6.x binary present on ROCm 7.2 runtime -> version mismatch.
        with patch.dict(sys.modules, {"torch": rdna3_torch}), \
             patch.object(sys, "platform", "linux"), \
             patch.object(accel, "_package_version", side_effect=lambda name: pkgs.get(name)), \
             patch.object(accel, "_find_bnb_shared_libs", return_value=[Path("libbitsandbytes_rocm62.so")]):
            bnb_cap = accel.get_accelerator_capabilities(force_refresh=True)["capabilities"]["bitsandbytes_8bit"]
        self.assertFalse(bnb_cap["available"])
        self.assertEqual(bnb_cap["reason"], "rocm_version_mismatch")

        # 3. Matching .so reported, but cextension fell back to ErrorHandlerMockBNBNativeLibrary.
        rocm_so = Path("libbitsandbytes_rocm72.so")

        class ErrorHandlerMockBNBNativeLibrary:
            compiled_with_cuda = False

        mock_cext = types.ModuleType("bitsandbytes.cextension")
        mock_cext.ErrorHandlerMockBNBNativeLibrary = ErrorHandlerMockBNBNativeLibrary
        mock_cext.lib = ErrorHandlerMockBNBNativeLibrary()
        with patch.dict(sys.modules, {"torch": rdna3_torch, "bitsandbytes.cextension": mock_cext}), \
             patch.object(sys, "platform", "linux"), \
             patch.object(accel, "_package_version", side_effect=lambda name: pkgs.get(name)), \
             patch.object(accel, "_find_bnb_shared_libs", return_value=[rocm_so]):
            bnb_cap = accel.get_accelerator_capabilities(force_refresh=True)["capabilities"]["bitsandbytes_8bit"]
        self.assertFalse(bnb_cap["available"])
        self.assertEqual(bnb_cap["reason"], "rocm_library_load_failed")

        # 4. CPU-only BNBNativeLibrary (compiled_with_cuda=False) -> rejected.
        cpu_cext = types.ModuleType("bitsandbytes.cextension")
        cpu_cext.ErrorHandlerMockBNBNativeLibrary = ErrorHandlerMockBNBNativeLibrary
        cpu_cext.lib = types.SimpleNamespace(compiled_with_cuda=False)
        with patch.dict(sys.modules, {"torch": rdna3_torch, "bitsandbytes.cextension": cpu_cext}), \
             patch.object(sys, "platform", "linux"), \
             patch.object(accel, "_package_version", side_effect=lambda name: pkgs.get(name)), \
             patch.object(accel, "_find_bnb_shared_libs", return_value=[rocm_so]):
            bnb_cap = accel.get_accelerator_capabilities(force_refresh=True)["capabilities"]["bitsandbytes_8bit"]
        self.assertFalse(bnb_cap["available"])
        self.assertEqual(bnb_cap["reason"], "rocm_cpu_fallback")

        # 5. Real GPU native library loaded (compiled_with_cuda=True) -> available.
        ok_cext = types.ModuleType("bitsandbytes.cextension")
        ok_cext.ErrorHandlerMockBNBNativeLibrary = ErrorHandlerMockBNBNativeLibrary
        ok_cext.lib = types.SimpleNamespace(compiled_with_cuda=True)
        with patch.dict(sys.modules, {"torch": rdna3_torch, "bitsandbytes.cextension": ok_cext}), \
             patch.object(sys, "platform", "linux"), \
             patch.object(accel, "_package_version", side_effect=lambda name: pkgs.get(name)), \
             patch.object(accel, "_find_bnb_shared_libs", return_value=[rocm_so]):
            bnb_cap = accel.get_accelerator_capabilities(force_refresh=True)["capabilities"]["bitsandbytes_8bit"]
        self.assertTrue(bnb_cap["available"])
        self.assertIsNone(bnb_cap["reason"])

    def test_refresh_discovers_new_modules_even_with_unchanged_directory_mtime(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(accel, "_probe_capabilities", return_value={}):
            root = Path(directory)
            for name, refresh in (("after_install", accel.clear_accelerator_cache),
                                  ("manual", lambda: accel.get_accelerator_capabilities(force_refresh=True))):
                self.assertIsNone(PathFinder.find_spec(name, [directory]))
                before = root.stat()
                (root / f"{name}.py").touch()
                os.utime(root, ns=(before.st_atime_ns, before.st_mtime_ns))
                refresh()
                self.assertIsNotNone(PathFinder.find_spec(name, [directory]))

    def test_install_job_completion_invalidates_cached_triton_capability(self):
        fake_torch = _make_fake_torch(
            version="2.12.1+cu130",
            cuda_ver="13.0",
            gpus=[_make_fake_props(name="NVIDIA GeForce RTX 4090", total_memory_gb=24, major=8, minor=9)],
        )
        pkgs = {"bitsandbytes": "0.50.2"}
        jobs = InstallJobs("triton", log_lines=10)

        def fake_installer(emit):
            pkgs["triton-windows"] = "3.7.1.post27"
            emit(message="installed triton")
            return 0

        async def _noop_register(*_args, **_kwargs):
            return None

        def _drive_coro(coro):
            try:
                coro.send(None)
            except StopIteration as exc:
                return exc.value
            raise AssertionError("Coroutine unexpectedly yielded")

        with patch.dict(sys.modules, {"torch": fake_torch}), \
             patch.object(sys, "platform", "win32"), \
             patch.object(accel, "_package_version", side_effect=lambda name: pkgs.get(name)), \
             patch.object(accel, "_find_bnb_shared_libs", return_value=[Path("libbitsandbytes_cuda130.dll")]), \
             patch("tools.flash_attention.current_status", return_value={"can_install": True}), \
             patch("tools.moss_acceleration.current_status", return_value={"can_install": True, "reason": None}), \
             patch("backend.core.install_jobs.tm.claim_external", return_value=True), \
             patch("backend.core.install_jobs.tm.release_external"), \
             patch("backend.core.install_jobs.realtime_tasks.register", side_effect=_noop_register):
            before = accel.get_accelerator_capabilities(force_refresh=True)
            self.assertFalse(before["capabilities"]["triton"]["installed"])

            res = _drive_coro(jobs.start(fake_installer))
            self.assertTrue(res["success"])
            job_id = res["job_id"]
            deadline = time.monotonic() + 3.0
            while not jobs.snapshot(job_id)["done"] and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(jobs.snapshot(job_id)["done"])

            # Without passing force_refresh, cached snapshot must be updated via fast package refresh.
            with patch.object(accel, "_probe_capabilities", side_effect=AssertionError("must not full-probe")):
                after = accel.get_accelerator_capabilities()
            self.assertTrue(after["capabilities"]["triton"]["installed"])

    def test_probe_all_runtime_info_returns_runtime_report_and_capabilities(self):
        fake_torch = _make_fake_torch(
            version="2.12.1+cu130",
            cuda_ver="13.0",
            gpus=[
                _make_fake_props(name="NVIDIA GeForce RTX 4090", total_memory_gb=24, major=8, minor=9, multi_processor_count=128),
            ],
        )
        pkgs = {"bitsandbytes": "0.50.2", "triton-windows": "3.7.1.post27", "xformers": "0.0.35"}
        with patch.dict(sys.modules, {"torch": fake_torch}), \
             patch.object(sys, "platform", "win32"), \
             patch.object(accel, "_package_version", side_effect=lambda name: pkgs.get(name)), \
             patch.object(accel, "_find_bnb_shared_libs", return_value=[Path("libbitsandbytes_cuda130.dll")]), \
             patch("tools.flash_attention.current_status", return_value={"can_install": True}), \
             patch("tools.moss_acceleration.current_status", return_value={"can_install": True, "reason": None}):
            payload = accel.probe_all_runtime_info()

        rr = payload["runtime_report"]
        caps = payload["capabilities"]
        self.assertEqual(rr["torch_version"], "2.12.1+cu130")
        self.assertEqual(rr["backend"], "CUDA 13.0")
        self.assertEqual(rr["backend_type"], "cuda")
        self.assertEqual(rr["vendor"], "nvidia")
        self.assertEqual(rr["cudnn_version"], 90700)
        self.assertEqual(len(rr["gpus"]), 1)
        gpu = rr["gpus"][0]
        self.assertEqual(gpu["vram_mib"], 24 * 1024)
        self.assertEqual(gpu["major"], 8)
        self.assertEqual(gpu["minor"], 9)
        self.assertEqual(gpu["cores"], 128)
        self.assertEqual(caps["backend"], "cuda")
        self.assertEqual(caps["backend_label"], "CUDA 13.0")

    def test_pending_probe_coalescing_and_generation_guard(self):
        import threading

        snapshot = {
            "vendor": "nvidia",
            "backend": "cuda",
            "backend_version": "13.0",
            "backend_label": "CUDA 13.0",
            "platform": "win32",
            "torch_version": "2.12.1+cu130",
            "torch_device_type": "cuda",
            "visible_devices_env": "CUDA_VISIBLE_DEVICES",
            "gpus": [],
            "capabilities": {},
        }
        started = threading.Event()
        release = threading.Event()

        def waiter(timeout=None):
            started.set()
            return release.wait(timeout)

        gen = accel.register_pending_probe(waiter, timeout=5.0)
        results: list[dict] = []

        def consumer():
            results.append(accel.get_accelerator_capabilities(force_refresh=False))

        with patch.object(accel, "_probe_capabilities", side_effect=AssertionError("must not locally probe")):
            t = threading.Thread(target=consumer)
            t.start()
            self.assertTrue(started.wait(2.0))
            self.assertTrue(accel.apply_capabilities_snapshot(snapshot, expected_generation=gen))
            accel.unregister_pending_probe(waiter)
            release.set()
            t.join(timeout=5.0)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["backend_label"], "CUDA 13.0")

        # Stale generation must be rejected after clear_accelerator_cache()
        accel.clear_accelerator_cache()
        self.assertFalse(accel.apply_capabilities_snapshot(snapshot, expected_generation=gen))

    def test_pending_probe_failure_falls_back_to_local_probe(self):
        fallback = {"backend": "cpu", "backend_label": "CPU", "gpus": [], "capabilities": {}}
        accel.register_pending_probe(lambda _timeout=None: True, timeout=0.1)
        with patch.object(accel, "_probe_capabilities", return_value=fallback) as local_probe:
            snap = accel.get_accelerator_capabilities(force_refresh=False)
        local_probe.assert_called_once()
        self.assertEqual(snap["backend"], "cpu")

    def test_cli_probe_json_isolates_stdout_noise(self):
        import io
        import json

        fake_payload = {"runtime_report": {"backend": "CPU", "gpus": []}, "capabilities": {"backend": "cpu"}}

        def noisy_probe():
            print("noisy third-party banner")
            return fake_payload

        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with patch.object(accel, "probe_all_runtime_info", side_effect=noisy_probe), \
             patch.object(sys, "stdout", out_buf), \
             patch.object(sys, "stderr", err_buf):
            rc = accel._main(["--probe-json"])

        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out_buf.getvalue()), fake_payload)
        self.assertIn("noisy third-party banner", err_buf.getvalue())

    def test_probe_runs_without_holding_cache_lock_and_guards_stale_writeback(self):
        # Calling clear_accelerator_cache() during _probe_capabilities() must not deadlock
        # and must prevent the invalidated probe snapshot from populating _cached_capabilities.
        stale = {"backend": "stale", "gpus": [], "capabilities": {}}
        fresh = {"backend": "fresh", "gpus": [], "capabilities": {}}
        calls = [0]

        def fake_probe():
            calls[0] += 1
            if calls[0] == 1:
                accel.clear_accelerator_cache()
                return stale
            return fresh

        with patch.object(accel, "_probe_capabilities", side_effect=fake_probe):
            first = accel.get_accelerator_capabilities(force_refresh=True)
            second = accel.get_accelerator_capabilities(force_refresh=False)

        self.assertEqual(first["backend"], "stale")
        self.assertEqual(second["backend"], "fresh")
        self.assertEqual(calls[0], 2)

    def test_package_refresh_guards_aba_reprobes_on_torch_change_and_skips_rocm_bnb_import(self):
        snap = {
            "vendor": "nvidia", "backend": "cuda", "backend_version": "13.0", "backend_label": "CUDA 13.0",
            "platform": "win32", "torch_version": "2.12.1+cu130", "torch_device_type": "cuda",
            "visible_devices_env": "CUDA_VISIBLE_DEVICES", "capabilities": {"triton": {"installed": False}},
            "gpus": [{"index": 0, "name": "RTX 4090", "memory_gb": 24, "arch": "sm_89", "is_integrated": False}],
        }
        # 1. ABA / clear during refresh cannot overwrite cached state with stale result.
        pkgs = {"torch": "2.12.1+cu130", "bitsandbytes": "0.50.2"}
        calls = [0]

        def clearing_ver(name):
            if name == "xformers":
                calls[0] += 1
                if calls[0] == 1:
                    accel.clear_accelerator_cache(packages_only=True)
            return pkgs.get(name)

        with patch.object(accel, "_package_version", side_effect=clearing_ver):
            accel.apply_capabilities_snapshot(snap, hw_fp=("2.12.1+cu130", None, True))
            accel.get_accelerator_capabilities(refresh_packages=True)
            self.assertFalse(accel._cache_meta[1])

        # 2. Torch change or probe_ok=False with torch absent uses subprocess probe & guards devices.
        new_report = {"torch_version": "2.13.0+cu130", "cuda_available": True, "backend": "CUDA 13.0", "backend_type": "cuda", "vendor": "nvidia", "gpus": []}
        new_caps = {**snap, "torch_version": "2.13.0+cu130"}
        saved_torch = sys.modules.pop("torch", None)
        try:
            with patch.object(accel, "_package_version", side_effect=lambda name: pkgs.get(name)), \
                 patch.object(accel, "run_probe_subprocess", return_value=(new_report, new_caps, ("2.13.0+cu130", None, True))) as sub, \
                 patch("backend.utils.devices.apply_torch_gpu_report") as apply_dev:
                accel.apply_capabilities_snapshot(snap, hw_fp=("2.12.1+cu130", None, True))
                pkgs["torch"] = "2.13.0+cu130"
                self.assertEqual(accel.get_accelerator_capabilities(refresh_packages=True)["torch_version"], "2.13.0+cu130")
                sub.assert_called_once()
                apply_dev.assert_called_once()
            # Subprocess failure degrades to CPU without importing torch.
            with patch.object(accel, "_package_version", side_effect=lambda name: pkgs.get(name)), \
                 patch.object(accel, "run_probe_subprocess", side_effect=RuntimeError("boom")):
                accel.clear_accelerator_cache()
                fallback = accel.get_accelerator_capabilities()
                self.assertEqual(fallback["backend"], "cpu")
                self.assertNotIn("torch", sys.modules)
                self.assertFalse(accel._cache_meta[2][2])
                self.assertIsNone(accel._pending_probe_waiter)
        finally:
            if saved_torch is not None:
                sys.modules["torch"] = saved_torch

        # 3. Linux ROCm fast refresh skips native bnb import when .so signature is unchanged.
        rocm_snap = {**snap, "vendor": "amd", "backend": "rocm", "backend_version": "7.2", "platform": "linux",
                     "torch_version": "2.12.1+rocm7.2", "capabilities": {"bitsandbytes_8bit": {"supported": True, "available": True, "reason": None}}}
        sig = ("0.50.2", (("libbitsandbytes_rocm72.so", 10, 100),))
        with patch.object(accel, "_package_version", return_value="2.12.1+rocm7.2"), \
             patch.object(accel, "_rocm_bnb_signature", return_value=sig), \
             patch.object(accel, "_verify_bnb_rocm_native_library", side_effect=AssertionError("must not import bnb")):
            accel.apply_capabilities_snapshot(rocm_snap, hw_fp=("2.12.1+rocm7.2", sig, True))
            refreshed = accel.get_accelerator_capabilities(refresh_packages=True)
            self.assertTrue(refreshed["capabilities"]["bitsandbytes_8bit"]["available"])

        # 4. wait_pending_probe honors registered timeout override.
        seen_t = []
        w = lambda t=None: seen_t.append(t)
        accel.register_pending_probe(w, timeout=2.5)
        accel.wait_pending_probe()
        accel.unregister_pending_probe(w)
        self.assertEqual(seen_t, [2.5])


if __name__ == "__main__":
    unittest.main()
