"""Unit tests for multi-vendor GPU telemetry providers in backend.monitor.hardware."""
from __future__ import annotations

import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from backend.monitor import hardware


class HardwareMonitorProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        hardware.reset_gpu_provider_cache()

    def tearDown(self) -> None:
        hardware.reset_gpu_provider_cache()

    def test_linux_sysfs_amd_provider_reads_metrics_and_sorts_discrete_first(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            drm = Path(td)

            # card0: Intel GPU (should be ignored)
            intel_dev = drm / "card0" / "device"
            intel_dev.mkdir(parents=True)
            (intel_dev / "vendor").write_text("0x8086\n", encoding="utf-8")

            # card1: AMD integrated GPU (smaller VRAM, should sort second)
            igpu = drm / "card1" / "device"
            (igpu / "hwmon" / "hwmon0").mkdir(parents=True)
            (igpu / "vendor").write_text("0x1002\n", encoding="utf-8")
            (igpu / "uevent").write_text("PCI_SLOT_NAME=0000:c5:00.0\n", encoding="utf-8")
            (igpu / "mem_info_vram_used").write_text(str(128 * 1024 * 1024), encoding="utf-8")
            (igpu / "mem_info_vram_total").write_text(str(512 * 1024 * 1024), encoding="utf-8")
            (igpu / "gpu_busy_percent").write_text("4\n", encoding="utf-8")
            (igpu / "hwmon" / "hwmon0" / "temp1_input").write_text("42000\n", encoding="utf-8")
            (igpu / "hwmon" / "hwmon0" / "power1_input").write_text("12500000\n", encoding="utf-8")

            # card2: AMD discrete GPU (should sort FIRST at index 0)
            dgpu = drm / "card2" / "device"
            (dgpu / "hwmon" / "hwmon1").mkdir(parents=True)
            (dgpu / "vendor").write_text("0x1002\n", encoding="utf-8")
            (dgpu / "product_name").write_text("AMD Radeon RX 7900 XTX\n", encoding="utf-8")
            (dgpu / "mem_info_vram_used").write_text(str(10240 * 1024 * 1024), encoding="utf-8")
            (dgpu / "mem_info_vram_total").write_text(str(24576 * 1024 * 1024), encoding="utf-8")
            (dgpu / "gpu_busy_percent").write_text("92\n", encoding="utf-8")
            (dgpu / "mem_busy_percent").write_text("64\n", encoding="utf-8")
            (dgpu / "hwmon" / "hwmon1" / "temp1_label").write_text("junction\n", encoding="utf-8")
            (dgpu / "hwmon" / "hwmon1" / "temp1_input").write_text("78000\n", encoding="utf-8")
            (dgpu / "hwmon" / "hwmon1" / "temp2_label").write_text("edge\n", encoding="utf-8")
            (dgpu / "hwmon" / "hwmon1" / "temp2_input").write_text("65400\n", encoding="utf-8")
            (dgpu / "hwmon" / "hwmon1" / "power1_average").write_text("295600000\n", encoding="utf-8")

            lspci_calls = []

            def fake_lspci() -> dict[str, str]:
                lspci_calls.append(1)
                return {"0000:c5:00.0": "AMD Radeon(TM) Graphics"}

            provider = hardware.LinuxSysfsAmdProvider(drm_root=drm, lspci_loader=fake_lspci)
            self.assertTrue(provider.is_available())
            inventory = (
                {"index": 1, "name": "AMD Radeon RX 7900 XTX"},
                {"index": 0, "name": "AMD Radeon(TM) Graphics"},
            )
            with patch.object(hardware.devices, "torch_gpus", inventory), \
                 patch.object(hardware, "_build_os_gpu_providers", return_value=[provider]):
                info = hardware.gpu_info(force=True)
                # Second read reuses cached names/lspci
                _ = provider.read()

        self.assertEqual(len(lspci_calls), 1)
        self.assertIsNotNone(info)
        self.assertEqual(len(info["gpus"]), 2)
        self.assertEqual(info["gpus"][0]["index"], 1)
        self.assertEqual(info["name"], "AMD Radeon RX 7900 XTX")
        self.assertEqual(info["vram_used_mb"], 10240)
        self.assertEqual(info["vram_total_mb"], 24576)
        self.assertEqual(info["gpu_load_pct"], 92)
        self.assertEqual(info["mem_load_pct"], 64)
        self.assertEqual(info["temperature_c"], 65)  # edge preferred over junction
        self.assertEqual(info["power_w"], 295.6)

        igpu_out = info["gpus"][1]
        self.assertEqual(igpu_out["index"], 0)
        self.assertEqual(igpu_out["name"], "AMD Radeon(TM) Graphics")
        self.assertEqual(igpu_out["vram_total_mb"], 512)
        self.assertIsNone(igpu_out["mem_load_pct"])
        self.assertEqual(igpu_out["temperature_c"], 42)
        self.assertEqual(igpu_out["power_w"], 12.5)

    def test_masked_identical_cards_match_by_bus_only(self):
        inventory = ({"index": 0, "name": "RX", "pci_bus_id": 10},)
        samples = [{"name": "RX", "pci_bus_id": 4}, {"name": "RX", "pci_bus_id": 10}]
        with patch.object(hardware.devices, "torch_gpus", inventory):
            info = hardware._format_gpu_payload(samples)
            self.assertEqual([g["index"] for g in info["gpus"]], [0, None])
            self.assertIsNone(hardware._format_gpu_payload(samples[:1])["gpus"][0]["index"])

    def test_windows_pdh_and_adl_parsers_and_provider_merge(self) -> None:
        eng_samples = [
            ("pid_100_luid_0x00000000_0x00010001_phys_0_eng_0_engtype_3D", 35.4),
            ("pid_200_luid_0x00000000_0x00010001_phys_0_eng_0_engtype_3D", 44.6),
            ("pid_200_luid_0x00000000_0x00010001_phys_0_eng_1_engtype_Compute_0", 91.2),
            ("pid_300_luid_0x00000000_0x00010001_phys_0_eng_2_engtype_Copy", 99.0),
            ("pid_400_luid_0x00000000_0x00020002_phys_0_eng_0_engtype_3D", 3.2),
        ]
        loads = hardware._parse_pdh_engine_samples(eng_samples)
        # 3D summed across PIDs = 80.0, Compute_0 = 91.2 -> max(3D/Compute) = 91 (Copy ignored)
        self.assertEqual(loads["0x00000000_0x00010001"], 91)
        self.assertEqual(loads["0x00000000_0x00020002"], 3)

        mem_samples = [
            ("luid_0x00000000_0x00010001_phys_0", 12288 * 1024 * 1024),
            ("luid_0x00000000_0x00020002_phys_0", 128 * 1024 * 1024),
        ]
        mem = hardware._parse_pdh_memory_samples(mem_samples)
        self.assertEqual(mem["0x00000000_0x00010001"], 12288)
        self.assertEqual(mem["0x00000000_0x00020002"], 128)

        adl_parsed = hardware._parse_adl_pmlog_sensors({
            hardware._ADL_PMLOG_TEMPERATURE_EDGE: 66,
            hardware._ADL_PMLOG_ASIC_POWER: 275,
            hardware._ADL_PMLOG_INFO_ACTIVITY_MEM: 48,
        })
        self.assertEqual(adl_parsed["temperature_c"], 66)
        self.assertEqual(adl_parsed["power_w"], 275.0)
        self.assertEqual(adl_parsed["mem_load_pct"], 48)

        # Full WindowsAmdProvider merge with DXGI LUID correlation
        reg_gpus = [
            {"name": "AMD Radeon RX 7900 XTX", "vram_total_mb": 24576, "is_integrated": False},
            {"name": "AMD Radeon(TM) Graphics", "vram_total_mb": 512, "is_integrated": True},
        ]
        fake_pdh = MagicMock()
        fake_pdh.sample.return_value = (loads, mem)
        fake_adl = MagicMock()
        fake_adl.sample.return_value = [{"name": "AMD Radeon RX 7900 XTX", **adl_parsed}]
        dxgi_list = [
            {"name": "AMD Radeon RX 7900 XTX", "luid": "0x00000000_0x00010001"},
            {"name": "AMD Radeon(TM) Graphics", "luid": "0x00000000_0x00020002"},
        ]

        provider = hardware.WindowsAmdProvider(
            registry_loader=lambda: reg_gpus,
            pdh_reader=fake_pdh,
            adl_reader=fake_adl,
            dxgi_loader=lambda: dxgi_list,
        )
        self.assertTrue(provider.is_available())
        with patch.object(hardware, "_build_os_gpu_providers", return_value=[provider]):
            info = hardware.gpu_info(force=True)

        self.assertIsNotNone(info)
        self.assertEqual(info["name"], "AMD Radeon RX 7900 XTX")
        self.assertEqual(info["vram_used_mb"], 12288)
        self.assertEqual(info["vram_total_mb"], 24576)
        self.assertEqual(info["gpu_load_pct"], 91)
        self.assertEqual(info["mem_load_pct"], 48)
        self.assertEqual(info["temperature_c"], 66)
        self.assertEqual(info["power_w"], 275.0)
        # iGPU without ADL metrics gracefully has None thermal/power
        self.assertIsNone(info["gpus"][1]["temperature_c"])
        self.assertIsNone(info["gpus"][1]["power_w"])

    def test_windows_identical_cards_do_not_inherit_adl_order(self):
        cards = [{"name": "RX"}, {"name": "RX"}]
        adl = [{"name": "RX", "pci_bus_id": 2}, {"name": "RX", "pci_bus_id": 1}]
        merged = hardware._merge_windows_amd_metrics(cards, {}, {}, adl)
        self.assertEqual([gpu["pci_bus_id"] for gpu in merged], [None, None])
        single = hardware._merge_windows_amd_metrics(cards[:1], {}, {}, adl[:1])
        self.assertEqual(single[0]["pci_bus_id"], 2)

    def test_torch_fallback_never_forces_import_on_cpu_and_reads_when_loaded(self) -> None:
        # 1. When torch is not loaded in sys.modules, TorchCudaMemProvider must not import it
        saved_torch = sys.modules.pop("torch", None)
        try:
            with patch.object(hardware, "_build_os_gpu_providers", return_value=[]):
                self.assertIsNone(hardware.gpu_info(force=True))
                self.assertNotIn("torch", sys.modules)
        finally:
            if saved_torch is not None:
                sys.modules["torch"] = saved_torch

        hardware.reset_gpu_provider_cache()

        # 2. When torch is already loaded with a ROCm GPU, fallback reports VRAM with None load/thermal/power
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda i: "AMD Radeon RX 7900 XTX",
            mem_get_info=lambda i: (14 * 1024**3, 24 * 1024**3),
        )
        with patch.dict(sys.modules, {"torch": fake_torch}), \
             patch.object(hardware, "_build_os_gpu_providers", return_value=[]):
            info = hardware.gpu_info(force=True)

        self.assertIsNotNone(info)
        self.assertEqual(info["name"], "AMD Radeon RX 7900 XTX")
        self.assertEqual(info["vram_used_mb"], 10240)
        self.assertEqual(info["vram_total_mb"], 24576)
        self.assertIsNone(info["gpu_load_pct"])
        self.assertIsNone(info["mem_load_pct"])
        self.assertIsNone(info["temperature_c"])
        self.assertIsNone(info["power_w"])

    def test_slow_gpu_sample_does_not_block_system_sample(self) -> None:
        gpu_entered = threading.Event()
        release_gpu = threading.Event()

        def slow_gpu() -> dict:
            gpu_entered.set()
            release_gpu.wait(5.0)
            return {"name": "Slow GPU", "vram_used_mb": 1, "vram_total_mb": 2}

        fake_sys = {"cpu_name": "Fast CPU", "cpu_pct": 12.0, "ram_used_gb": 4.0, "ram_total_gb": 16.0, "ram_pct": 25.0}
        gpu_result: list[dict | None] = []
        with patch.object(hardware, "_gpu_info_raw", side_effect=slow_gpu), \
             patch.object(hardware, "_sys_info_raw", return_value=fake_sys):
            worker = threading.Thread(target=lambda: gpu_result.append(hardware.gpu_info(force=True)))
            worker.start()
            self.assertTrue(gpu_entered.wait(2.0))
            try:
                self.assertEqual(hardware.system_info(force=True), fake_sys)
            finally:
                release_gpu.set()
                worker.join(timeout=5.0)

        self.assertEqual(gpu_result, [{"name": "Slow GPU", "vram_used_mb": 1, "vram_total_mb": 2}])

    def test_slow_reader_exceeding_ttl_uses_post_read_timestamp_for_cache(self) -> None:
        now = [100.0]
        calls = [0]
        entered = threading.Event()
        release = threading.Event()

        def fake_monotonic() -> float:
            return now[0]

        def slow_reader() -> dict:
            calls[0] += 1
            entered.set()
            release.wait(5.0)
            # Simulate a slow driver taking longer than the 1.0s force TTL.
            now[0] += 2.5
            return {"sample": calls[0]}

        first_res: list[dict | None] = []
        second_res: list[dict | None] = []
        with patch.object(hardware._time, "monotonic", side_effect=fake_monotonic):
            t1 = threading.Thread(target=lambda: first_res.append(hardware._read_sample("gpu", slow_reader, True)))
            t1.start()
            self.assertTrue(entered.wait(2.0))

            t2 = threading.Thread(target=lambda: second_res.append(hardware._read_sample("gpu", slow_reader, True)))
            t2.start()
            # Give t2 a moment to queue on the per-kind lock before releasing t1.
            threading.Event().wait(0.05)
            release.set()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

            # Immediate follow-up call right after slow_reader returns must also hit cache.
            now[0] += 0.2
            third = hardware._read_sample("gpu", slow_reader, True)

        self.assertEqual(calls[0], 1)
        self.assertEqual(first_res, [{"sample": 1}])
        self.assertEqual(second_res, [{"sample": 1}])
        self.assertEqual(third, {"sample": 1})

    def test_sys_info_raw_calls_cgroup_memory_only_on_linux(self) -> None:
        fake_psutil = SimpleNamespace(
            cpu_percent=lambda interval=None: 10.0,
            virtual_memory=lambda: SimpleNamespace(total=32 * 1024**3, used=8 * 1024**3, percent=25.0),
        )
        with patch.dict(sys.modules, {"psutil": fake_psutil}), \
             patch.object(hardware, "_get_cpu_name", return_value="Test CPU"):
            with patch.object(hardware.sys, "platform", "win32"), \
                 patch.object(hardware, "_read_cgroup_memory") as cgroup_win:
                info_win = hardware._sys_info_raw()
                cgroup_win.assert_not_called()
                self.assertEqual(info_win["ram_total_gb"], 32.0)

            with patch.object(hardware.sys, "platform", "linux"), \
                 patch.object(hardware, "_read_cgroup_memory", return_value=(4 * 1024**3, 16 * 1024**3)) as cgroup_linux:
                info_linux = hardware._sys_info_raw()
                cgroup_linux.assert_called_once_with(host_total=32 * 1024**3)
                self.assertEqual(info_linux["ram_total_gb"], 16.0)
                self.assertEqual(info_linux["ram_used_gb"], 4.0)


class HardwareCgroupMemoryTests(unittest.TestCase):
    def test_cgroup_v2_finite_limit_overrides_bare_metal_host_ram(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            v2 = Path(td) / "v2"
            v1 = Path(td) / "v1"
            v2.mkdir()
            limit = 16 * 1024**3
            used = 4 * 1024**3
            (v2 / "memory.max").write_text(f"{limit}\n", encoding="utf-8")
            (v2 / "memory.current").write_text(f"{used}\n", encoding="utf-8")

            res = hardware._read_cgroup_memory(v2_dir=v2, v1_dir=v1, host_total=128 * 1024**3)
            self.assertEqual(res, (used, limit))

            # Unlimited ("max") returns None
            (v2 / "memory.max").write_text("max\n", encoding="utf-8")
            self.assertIsNone(hardware._read_cgroup_memory(v2_dir=v2, v1_dir=v1, host_total=128 * 1024**3))

            # Limit >= host_total returns None
            (v2 / "memory.max").write_text(f"{256 * 1024**3}\n", encoding="utf-8")
            self.assertIsNone(hardware._read_cgroup_memory(v2_dir=v2, v1_dir=v1, host_total=128 * 1024**3))


if __name__ == "__main__":
    unittest.main()
