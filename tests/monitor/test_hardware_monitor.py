"""Unit tests for multi-vendor GPU telemetry providers in backend.monitor.hardware."""
from __future__ import annotations

import json
import sys
import tempfile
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

    def test_nvml_provider_preserves_legacy_schema(self) -> None:
        fake_pynvml = types.ModuleType("pynvml")
        fake_pynvml.NVML_TEMPERATURE_GPU = 0
        fake_pynvml.nvmlInit = MagicMock()
        fake_pynvml.nvmlShutdown = MagicMock()
        fake_pynvml.nvmlDeviceGetCount = MagicMock(return_value=2)
        fake_pynvml.nvmlDeviceGetHandleByIndex = MagicMock(side_effect=lambda i: f"h{i}")
        fake_pynvml.nvmlDeviceGetName = MagicMock(side_effect=[b"NVIDIA GeForce RTX 4090", "NVIDIA RTX 3090"])
        fake_pynvml.nvmlDeviceGetMemoryInfo = MagicMock(
            side_effect=[
                SimpleNamespace(used=4 * 1024**3, total=24 * 1024**3),
                SimpleNamespace(used=2 * 1024**3, total=24 * 1024**3),
            ]
        )
        fake_pynvml.nvmlDeviceGetUtilizationRates = MagicMock(
            side_effect=[SimpleNamespace(gpu=75, memory=40), SimpleNamespace(gpu=10, memory=5)]
        )
        fake_pynvml.nvmlDeviceGetTemperature = MagicMock(side_effect=[68, RuntimeError("unsupported")])
        fake_pynvml.nvmlDeviceGetPowerUsage = MagicMock(side_effect=[315400, RuntimeError("unsupported")])

        with patch.dict(sys.modules, {"pynvml": fake_pynvml}), \
             patch.object(hardware, "_nvml_ready", False):
            provider = hardware.NvmlProvider()
            self.assertTrue(provider.is_available())
            with patch.object(hardware, "_build_os_gpu_providers", return_value=[provider]):
                info = hardware.gpu_info(force=True)

        self.assertIsNotNone(info)
        self.assertEqual(len(info["gpus"]), 2)
        self.assertEqual(info["name"], "NVIDIA GeForce RTX 4090")
        self.assertEqual(info["vram_used_mb"], 4096)
        self.assertEqual(info["vram_total_mb"], 24576)
        self.assertEqual(info["gpu_load_pct"], 75)
        self.assertEqual(info["mem_load_pct"], 40)
        self.assertEqual(info["temperature_c"], 68)
        self.assertEqual(info["power_w"], 315.4)
        self.assertIsNone(info["gpus"][1]["temperature_c"])
        self.assertIsNone(info["gpus"][1]["power_w"])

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

    def test_matching_only_integrated_gpu_keeps_discrete_first(self):
        inventory = ({"index": 1, "name": "AMD Radeon RX 7900 XTX"}, {"index": 0, "name": "AMD Radeon(TM) Graphics"})
        samples = [{"name": "Navi 31 [Radeon RX 7900 XTX]"}, {"name": "AMD Radeon(TM) Graphics"}]
        with patch.object(hardware.devices, "torch_gpus", inventory):
            info = hardware._format_gpu_payload(samples)
        self.assertEqual(info["name"], samples[0]["name"])
        self.assertEqual([g["index"] for g in info["gpus"]], [None, 0])

    def test_masked_identical_cards_match_by_bus_only(self):
        inventory = ({"index": 0, "name": "RX", "pci_bus_id": 10},)
        samples = [{"name": "RX", "pci_bus_id": 4}, {"name": "RX", "pci_bus_id": 10}]
        with patch.object(hardware.devices, "torch_gpus", inventory):
            info = hardware._format_gpu_payload(samples)
            self.assertEqual([g["index"] for g in info["gpus"]], [0, None])
            self.assertIsNone(hardware._format_gpu_payload(samples[:1])["gpus"][0]["index"])

    def test_rocm_smi_json_parser_handles_metrics_and_ordering(self) -> None:
        sample = json.dumps({
            "card0": {
                "Card Series": "AMD Radeon(TM) Graphics",
                "VRAM Total Memory (B)": str(512 * 1024 * 1024),
                "VRAM Total Used Memory (B)": str(64 * 1024 * 1024),
                "GPU use (%)": "2",
                "Temperature (Sensor edge) (C)": "40.0",
                "Average Graphics Package Power (W)": "9.5",
            },
            "card1": {
                "Card Series": "AMD Radeon RX 9070 XT",
                "VRAM Total Memory (B)": str(16384 * 1024 * 1024),
                "VRAM Total Used Memory (B)": str(8192 * 1024 * 1024),
                "GPU use (%)": "88",
                "GPU memory use (%)": "51",
                "Temperature (Sensor edge) (C)": "62.4",
                "Average Graphics Package Power (W)": "240.35",
            },
        })
        gpus = hardware._parse_rocm_smi_json(sample)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["name"], "AMD Radeon RX 9070 XT")
        self.assertEqual(gpus[0]["vram_used_mb"], 8192)
        self.assertEqual(gpus[0]["vram_total_mb"], 16384)
        self.assertEqual(gpus[0]["gpu_load_pct"], 88)
        self.assertEqual(gpus[0]["mem_load_pct"], 51)
        self.assertEqual(gpus[0]["temperature_c"], 62)
        self.assertEqual(gpus[0]["power_w"], 240.3)
        self.assertEqual(gpus[1]["name"], "AMD Radeon(TM) Graphics")

    def test_windows_registry_64bit_vram_and_discrete_first_sorting(self) -> None:
        raw_entries = [
            {
                "subkey": "0000",
                "HardwareInformation.AdapterString": "NVIDIA GeForce RTX 4090",
                "MatchingDeviceId": r"pci\ven_10de&dev_2684",
                "HardwareInformation.qwMemorySize": 24 * 1024**3,
            },
            {
                "subkey": "0001",
                "HardwareInformation.AdapterString": "AMD Radeon(TM) Graphics".encode("utf-16-le") + b"\x00\x00",
                "MatchingDeviceId": r"pci\ven_1002&dev_164e",
                "HardwareInformation.qwMemorySize": 512 * 1024**2,
            },
            {
                "subkey": "0002",
                "HardwareInformation.AdapterString": "AMD Radeon RX 7900 XTX".encode("utf-16-le") + b"\x00\x00",
                "MatchingDeviceId": r"pci\ven_1002&dev_744c",
                # 24 GiB > 4 GiB 32-bit WMI cap
                "HardwareInformation.qwMemorySize": 24 * 1024**3,
            },
        ]
        parsed = hardware._parse_windows_amd_registry_entries(raw_entries)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["name"], "AMD Radeon RX 7900 XTX")
        self.assertEqual(parsed[0]["vram_total_mb"], 24576)
        self.assertFalse(parsed[0]["is_integrated"])
        self.assertEqual(parsed[1]["name"], "AMD Radeon(TM) Graphics")
        self.assertEqual(parsed[1]["vram_total_mb"], 512)
        self.assertTrue(parsed[1]["is_integrated"])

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

    def test_windows_amd_provider_survives_unavailable_adl_and_pdh(self) -> None:
        reg_gpus = [{"name": "AMD Radeon RX 9070 XT", "vram_total_mb": 16384, "is_integrated": False}]
        fake_pdh = MagicMock()
        fake_pdh.sample.return_value = ({}, {})
        fake_adl = MagicMock()
        fake_adl.sample.return_value = []
        provider = hardware.WindowsAmdProvider(
            registry_loader=lambda: reg_gpus,
            pdh_reader=fake_pdh,
            adl_reader=fake_adl,
            dxgi_loader=lambda: [],
        )
        with patch.object(hardware, "_build_os_gpu_providers", return_value=[provider]):
            info = hardware.gpu_info(force=True)
        self.assertIsNotNone(info)
        self.assertEqual(info["vram_total_mb"], 16384)
        self.assertEqual(info["vram_used_mb"], 0)
        self.assertIsNone(info["gpu_load_pct"])
        self.assertIsNone(info["temperature_c"])
        self.assertIsNone(info["power_w"])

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


if __name__ == "__main__":
    unittest.main()
