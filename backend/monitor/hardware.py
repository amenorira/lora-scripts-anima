"""
硬件监控 — 多厂商 GPU（NVIDIA NVML / Linux AMD sysfs·amdsmi·rocm-smi / Windows AMD Registry·PDH·ADL2 / PyTorch 兜底）+ CPU/RAM (psutil)
"""
from __future__ import annotations

import atexit
import ctypes
import json
import platform
import re
import shutil
import subprocess
import sys
import threading
import time as _time
from pathlib import Path
from typing import Any, Callable

from backend.log import log
from backend.utils import devices
from tools.runtime_profiles import classify_gpu_vendor, is_integrated_gpu_name

_logged_hw_errors: set[str] = set()


def _log_hw_error_once(key: str, exc: Exception) -> None:
    if key not in _logged_hw_errors:
        _logged_hw_errors.add(key)
        log.debug("Hardware telemetry error (%s): %s", key, exc)

_nvml_ready = False

_cpu_name_cache: str | None = None
_samples: dict[str, tuple[float, dict | None]] = {}
_sample_locks_guard = threading.Lock()
_sample_locks: dict[str, threading.Lock] = {
    "gpu": threading.Lock(),
    "system": threading.Lock(),
}
_SAMPLE_TTL = 5.0

_provider_lock = threading.Lock()
_active_gpu_provider: _GpuProvider | None = None
_os_providers_probed = False


def _ensure_nvml() -> bool:
    global _nvml_ready
    if _nvml_ready:
        return True
    try:
        import pynvml
        pynvml.nvmlInit()
        _nvml_ready = True
        atexit.register(pynvml.nvmlShutdown)
        return True
    except Exception:
        return False


def _get_sample_lock(kind: str) -> threading.Lock:
    lock = _sample_locks.get(kind)
    if lock is not None:
        return lock
    with _sample_locks_guard:
        lock = _sample_locks.get(kind)
        if lock is None:
            lock = threading.Lock()
            _sample_locks[kind] = lock
        return lock


def _read_sample(kind, reader, force):
    """Coalesce concurrent consumers; sample only while telemetry is requested."""
    with _get_sample_lock(kind):
        now = _time.monotonic()
        cached = _samples.get(kind)
        ttl = 1.0 if force else _SAMPLE_TTL
        if cached is None or now - cached[0] >= ttl:
            value = reader()
            sampled_at = _time.monotonic()
            cached = (sampled_at, value)
            _samples[kind] = cached
        return cached[1]


def _pci_bus_id(bdf: str) -> int | None:
    match = re.search(r"([0-9a-fA-F]{2}):[0-9a-fA-F]{2}\.[0-7]$", bdf)
    return int(match[1], 16) if match else None


def _torch_indices(samples: list[dict], inventory: tuple[dict, ...]) -> list[int | None]:
    """监控驱动的枚举顺序与 PyTorch 无关，只采用两边都唯一的匹配。"""
    indices = [item.get("torch_index") for item in samples]
    for key in ("pci_bus_id", "name"):
        for gpu in inventory:
            value = gpu.get(key)
            if value is None or gpu["index"] in indices or sum(g.get(key) == value for g in inventory) != 1:
                continue
            matches = [i for i, item in enumerate(samples) if item.get(key) == value]
            if len(matches) != 1 or indices[matches[0]] is not None:
                continue
            pos = matches[0]
            if key == "name" and gpu.get("pci_bus_id") is not None and samples[pos].get("pci_bus_id") is not None:
                continue
            indices[pos] = gpu["index"]
    return indices


def _format_gpu_payload(gpus: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """Normalize a list of GPU telemetry dicts into the backward-compatible payload."""
    if not gpus:
        return None
    inventory = devices.torch_gpus
    indices = _torch_indices(gpus, inventory)
    normalized: list[dict[str, Any]] = []
    for item, index in zip(gpus, indices):
        normalized.append({
            "index": index,
            "name": str(item.get("name") or "GPU"),
            "vram_used_mb": int(item.get("vram_used_mb") or 0),
            "vram_total_mb": int(item.get("vram_total_mb") or 0),
            "gpu_load_pct": item.get("gpu_load_pct"),
            "mem_load_pct": item.get("mem_load_pct"),
            "temperature_c": item.get("temperature_c"),
            "power_w": item.get("power_w"),
        })
    # 首选卡未匹配时保留驱动侧的独显优先顺序，避免只匹配到核显时将它置顶。
    if inventory and inventory[0]["index"] in indices:
        order = {gpu["index"]: pos for pos, gpu in enumerate(inventory)}
        normalized.sort(key=lambda gpu: order.get(gpu["index"], len(order)))
    result: dict[str, Any] = {"gpus": normalized}
    # 向后兼容：将第一个 GPU 的字段提升到顶层
    first = normalized[0]
    result.update({k: v for k, v in first.items() if k != "index"})
    return result


def _sort_amd_gpus_discrete_first(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order discrete AMD GPUs ahead of integrated GPUs, preserving relative order."""
    return sorted(
        entries,
        key=lambda item: (
            1 if item.get("is_integrated", is_integrated_gpu_name(str(item.get("name") or ""), "amd")) else 0,
            -(int(item.get("vram_total_mb") or 0)),
            int(item.get("_sort_order", item.get("index", 0))),
        ),
    )


def _clamp_pct(value: float | int | None) -> int | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num != num:  # NaN
        return None
    return max(0, min(100, int(round(num))))


class _GpuProvider:
    name: str = "base"

    def is_available(self) -> bool:
        return False

    def read(self) -> list[dict[str, Any]] | None:
        return None

    def close(self) -> None:
        pass


# ── 1. NVIDIA NVML Provider ──────────────────────────────────

class NvmlProvider(_GpuProvider):
    name = "nvml"

    def is_available(self) -> bool:
        if not _ensure_nvml():
            return False
        try:
            import pynvml
            return int(pynvml.nvmlDeviceGetCount()) > 0
        except Exception:
            return False

    def read(self) -> list[dict[str, Any]] | None:
        if not _ensure_nvml():
            return None
        try:
            import pynvml
            device_count = pynvml.nvmlDeviceGetCount()
            gpus: list[dict[str, Any]] = []
            for i in range(device_count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                name = pynvml.nvmlDeviceGetName(handle)
                if isinstance(name, bytes):
                    name = name.decode("utf-8", errors="replace")
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)

                try:
                    bus = pynvml.nvmlDeviceGetPciInfo(handle).bus
                except Exception:
                    bus = None

                try:
                    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                except Exception:
                    temp = None

                try:
                    power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
                    power_w = round(power_mw / 1000, 1)
                except Exception:
                    power_w = None

                gpus.append({
                    "index": i,
                    "pci_bus_id": bus,
                    "name": name,
                    "vram_used_mb": round(mem.used / (1024 * 1024)),
                    "vram_total_mb": round(mem.total / (1024 * 1024)),
                    "gpu_load_pct": util.gpu,
                    "mem_load_pct": util.memory,
                    "temperature_c": temp,
                    "power_w": power_w,
                })
            return gpus or None
        except Exception:
            return None


# ── 2. Linux AMD Providers (amdsmi -> sysfs -> rocm-smi) ─────

class AmdSmiProvider(_GpuProvider):
    name = "amdsmi"

    def __init__(self) -> None:
        self._initialized = False
        self._mod: Any = None

    def is_available(self) -> bool:
        if self._initialized and self._mod is not None:
            return True
        try:
            import amdsmi  # type: ignore[import-not-found]
            amdsmi.amdsmi_init()
            handles = amdsmi.amdsmi_get_processor_handles()
            if not handles:
                try:
                    amdsmi.amdsmi_shut_down()
                except Exception:
                    pass
                return False
            self._mod = amdsmi
            self._initialized = True
            atexit.register(self.close)
            return True
        except Exception:
            return False

    def close(self) -> None:
        if self._initialized and self._mod is not None:
            try:
                self._mod.amdsmi_shut_down()
            except Exception:
                pass
            self._initialized = False

    def read(self) -> list[dict[str, Any]] | None:
        if not self.is_available() or self._mod is None:
            return None
        amdsmi = self._mod
        try:
            handles = amdsmi.amdsmi_get_processor_handles()
            entries: list[dict[str, Any]] = []
            for idx, handle in enumerate(handles):
                name = f"AMD GPU {idx}"
                try:
                    asic = amdsmi.amdsmi_get_gpu_asic_info(handle)
                    if isinstance(asic, dict):
                        name = str(asic.get("market_name") or asic.get("name") or name).strip() or name
                except Exception:
                    pass

                vram_used_mb = 0
                vram_total_mb = 0
                try:
                    vram = amdsmi.amdsmi_get_gpu_vram_usage(handle)
                    if isinstance(vram, dict):
                        # amdsmi reports MiB in vram_used / vram_total
                        used = vram.get("vram_used", 0)
                        total = vram.get("vram_total", 0)
                        if total > 1024 * 1024:  # guard against byte units
                            vram_used_mb = round(used / (1024 * 1024))
                            vram_total_mb = round(total / (1024 * 1024))
                        else:
                            vram_used_mb = int(round(used))
                            vram_total_mb = int(round(total))
                except Exception:
                    pass

                gpu_load: int | None = None
                mem_load: int | None = None
                try:
                    act = amdsmi.amdsmi_get_gpu_activity(handle)
                    if isinstance(act, dict):
                        gpu_load = _clamp_pct(act.get("gfx_activity"))
                        mem_load = _clamp_pct(act.get("umc_activity"))
                except Exception:
                    pass

                temp_c: int | None = None
                try:
                    for sensor_attr in ("EDGE", "JUNCTION"):
                        sensor = getattr(getattr(amdsmi, "AmdSmiTemperatureType", None), sensor_attr, None)
                        metric = getattr(getattr(amdsmi, "AmdSmiTemperatureMetric", None), "CURRENT", None)
                        if sensor is not None and metric is not None:
                            raw_t = amdsmi.amdsmi_get_temp_metric(handle, sensor, metric)
                            if isinstance(raw_t, (int, float)) and 0 <= raw_t <= 150:
                                temp_c = int(round(raw_t))
                                break
                except Exception:
                    pass

                power_w: float | None = None
                try:
                    pinfo = amdsmi.amdsmi_get_power_info(handle)
                    if isinstance(pinfo, dict):
                        raw_p = pinfo.get("average_socket_power")
                        if raw_p in (None, "N/A"):
                            raw_p = pinfo.get("current_socket_power")
                        if isinstance(raw_p, (int, float)) and raw_p >= 0:
                            # Some versions return Watts, others return microWatts
                            power_w = round(raw_p / 1_000_000, 1) if raw_p > 10_000 else round(float(raw_p), 1)
                except Exception:
                    pass

                try:
                    bus = _pci_bus_id(amdsmi.amdsmi_get_gpu_device_bdf(handle))
                except Exception:
                    bus = None
                entries.append({
                    "index": idx,
                    "pci_bus_id": bus,
                    "_sort_order": idx,
                    "name": name,
                    "is_integrated": is_integrated_gpu_name(name, "amd"),
                    "vram_used_mb": vram_used_mb,
                    "vram_total_mb": vram_total_mb,
                    "gpu_load_pct": gpu_load,
                    "mem_load_pct": mem_load,
                    "temperature_c": temp_c,
                    "power_w": power_w,
                })
            return _sort_amd_gpus_discrete_first(entries) or None
        except Exception:
            return None


def _read_sysfs_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None


def _read_sysfs_int(path: Path) -> int | None:
    raw = _read_sysfs_text(path)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _read_sysfs_hwmon_metrics(device_dir: Path) -> tuple[int | None, float | None]:
    """Read (temperature_c, power_w) from device/hwmon/hwmon* preferring edge/junction temp."""
    hwmon_root = device_dir / "hwmon"
    if not hwmon_root.is_dir():
        return None, None
    temp_c: int | None = None
    power_w: float | None = None
    try:
        hwmon_dirs = sorted(p for p in hwmon_root.iterdir() if p.is_dir() and p.name.startswith("hwmon"))
    except OSError:
        return None, None

    for hwmon in hwmon_dirs:
        if temp_c is None:
            labeled: dict[str, int] = {}
            first_temp: int | None = None
            try:
                temp_files = sorted(hwmon.glob("temp*_input"))
            except OSError:
                temp_files = []
            for tf in temp_files:
                val = _read_sysfs_int(tf)
                if val is None or val <= 0:
                    continue
                deg = int(round(val / 1000.0))
                if first_temp is None:
                    first_temp = deg
                stem = tf.name[:-len("_input")]
                label = (_read_sysfs_text(hwmon / f"{stem}_label") or "").lower()
                if label:
                    labeled[label] = deg
                elif stem == "temp1":
                    labeled.setdefault("_temp1", deg)
            for key in ("edge", "junction", "_temp1"):
                if key in labeled:
                    temp_c = labeled[key]
                    break
            if temp_c is None and first_temp is not None:
                temp_c = first_temp

        if power_w is None:
            for pfile in ("power1_average", "power1_input"):
                pval = _read_sysfs_int(hwmon / pfile)
                if pval is not None and pval >= 0:
                    power_w = round(pval / 1_000_000.0, 1)
                    break

    return temp_c, power_w


def _default_lspci_slot_map() -> dict[str, str]:
    lspci = shutil.which("lspci")
    if not lspci:
        return {}
    try:
        res = subprocess.run(
            [lspci, "-D"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if res.returncode != 0 or not res.stdout:
        return {}
    slot_map: dict[str, str] = {}
    for line in res.stdout.splitlines():
        m = re.match(r"^([0-9a-fA-F:.]+)\s+[^:]+:\s+(.+)$", line.strip())
        if m:
            slot_map[m.group(1).lower()] = m.group(2).strip()
    return slot_map


class LinuxSysfsAmdProvider(_GpuProvider):
    """Zero-dependency Linux AMD GPU telemetry reader via /sys/class/drm."""

    name = "linux_sysfs_amd"

    def __init__(
        self,
        drm_root: Path | None = None,
        lspci_loader: Callable[[], dict[str, str]] | None = None,
    ) -> None:
        self._drm_root = drm_root or Path("/sys/class/drm")
        self._lspci_loader = lspci_loader or _default_lspci_slot_map
        self._lspci_cache: dict[str, str] | None = None
        self._name_cache: dict[str, str] = {}

    def _amd_card_dirs(self) -> list[tuple[int, Path]]:
        if not self._drm_root.is_dir():
            return []
        cards: list[tuple[int, Path]] = []
        try:
            for entry in self._drm_root.iterdir():
                if not re.fullmatch(r"card\d+", entry.name):
                    continue
                device_dir = entry / "device"
                vendor = (_read_sysfs_text(device_dir / "vendor") or "").lower()
                if vendor == "0x1002":
                    cards.append((int(entry.name[4:]), device_dir))
        except OSError:
            return []
        cards.sort(key=lambda pair: pair[0])
        return cards

    def _resolve_card_name(self, card_num: int, device_dir: Path) -> str:
        cache_key = str(device_dir)
        if cache_key in self._name_cache:
            return self._name_cache[cache_key]

        name = _read_sysfs_text(device_dir / "product_name") or ""
        if not name:
            slot: str | None = None
            uevent = _read_sysfs_text(device_dir / "uevent") or ""
            for line in uevent.splitlines():
                if line.startswith("PCI_SLOT_NAME="):
                    slot = line.split("=", 1)[1].strip().lower()
                    break
            if slot:
                if self._lspci_cache is None:
                    self._lspci_cache = self._lspci_loader()
                name = self._lspci_cache.get(slot, "")
        if not name:
            dev_hex = _read_sysfs_text(device_dir / "device") or ""
            name = f"AMD Radeon ({dev_hex})" if dev_hex else f"AMD GPU {card_num}"

        self._name_cache[cache_key] = name
        return name

    def is_available(self) -> bool:
        return bool(self._amd_card_dirs())

    def read(self) -> list[dict[str, Any]] | None:
        cards = self._amd_card_dirs()
        if not cards:
            return None
        entries: list[dict[str, Any]] = []
        for card_num, device_dir in cards:
            name = self._resolve_card_name(card_num, device_dir)
            used_bytes = _read_sysfs_int(device_dir / "mem_info_vram_used")
            total_bytes = _read_sysfs_int(device_dir / "mem_info_vram_total")
            gpu_busy = _read_sysfs_int(device_dir / "gpu_busy_percent")
            mem_busy = _read_sysfs_int(device_dir / "mem_busy_percent")
            temp_c, power_w = _read_sysfs_hwmon_metrics(device_dir)

            entries.append({
                "index": card_num,
                "pci_bus_id": _pci_bus_id(device_dir.resolve().name),
                "_sort_order": card_num,
                "name": name,
                "is_integrated": is_integrated_gpu_name(name, "amd"),
                "vram_used_mb": round(used_bytes / (1024 * 1024)) if used_bytes is not None and used_bytes >= 0 else 0,
                "vram_total_mb": round(total_bytes / (1024 * 1024)) if total_bytes is not None and total_bytes > 0 else 0,
                "gpu_load_pct": _clamp_pct(gpu_busy),
                "mem_load_pct": _clamp_pct(mem_busy),
                "temperature_c": temp_c,
                "power_w": power_w,
            })
        return _sort_amd_gpus_discrete_first(entries) or None


def _parse_rocm_smi_json(raw_json: str) -> list[dict[str, Any]]:
    """Parse `rocm-smi --showuse --showmeminfo vram --showtemp --showpower --showproductname --json`."""
    try:
        payload = json.loads(raw_json)
    except ValueError:
        return []
    if not isinstance(payload, dict):
        return []

    def _first_float(entry: dict[str, Any], keys: tuple[str, ...]) -> float | None:
        for key in keys:
            val = entry.get(key)
            if val is None or val == "" or str(val).strip().upper() == "N/A":
                continue
            try:
                return float(str(val).strip().rstrip("%W").strip())
            except ValueError:
                continue
        return None

    entries: list[dict[str, Any]] = []
    for order, (card_key, card_data) in enumerate(sorted(payload.items())):
        if not isinstance(card_data, dict):
            continue
        if not str(card_key).lower().startswith("card"):
            continue
        name = ""
        for k in ("Card Series", "Card Model", "Market Name", "Card model"):
            val = card_data.get(k)
            if isinstance(val, str) and val.strip() and val.strip().upper() != "N/A":
                name = val.strip()
                break
        if not name:
            name = f"AMD GPU ({card_key})"

        total_b = _first_float(card_data, ("VRAM Total Memory (B)",))
        used_b = _first_float(card_data, ("VRAM Total Used Memory (B)",))
        gpu_use = _first_float(card_data, ("GPU use (%)",))
        mem_use = _first_float(card_data, ("GPU memory use (%)", "GPU Memory Allocated (VRAM%)"))
        temp = _first_float(
            card_data,
            (
                "Temperature (Sensor edge) (C)",
                "Temperature (Sensor junction) (C)",
                "Temperature (Sensor memory) (C)",
            ),
        )
        power = _first_float(
            card_data,
            (
                "Average Graphics Package Power (W)",
                "Current Socket Graphics Package Power (W)",
                "Average Power (W)",
            ),
        )
        entries.append({
            "index": order,
            "pci_bus_id": _pci_bus_id(str(card_data.get("PCI Bus", ""))),
            "_sort_order": order,
            "name": name,
            "is_integrated": is_integrated_gpu_name(name, "amd"),
            "vram_used_mb": round(used_b / (1024 * 1024)) if used_b is not None and used_b >= 0 else 0,
            "vram_total_mb": round(total_b / (1024 * 1024)) if total_b is not None and total_b > 0 else 0,
            "gpu_load_pct": _clamp_pct(gpu_use),
            "mem_load_pct": _clamp_pct(mem_use),
            "temperature_c": int(round(temp)) if temp is not None else None,
            "power_w": round(power, 1) if power is not None else None,
        })
    return _sort_amd_gpus_discrete_first(entries)


class RocmSmiCliProvider(_GpuProvider):
    name = "rocm_smi_cli"

    def __init__(self, timeout: float = 3.0) -> None:
        self._timeout = timeout
        self._exe = shutil.which("rocm-smi")

    def is_available(self) -> bool:
        return bool(self._exe)

    def read(self) -> list[dict[str, Any]] | None:
        if not self._exe:
            return None
        try:
            res = subprocess.run(
                [
                    self._exe,
                    "--showuse",
                    "--showmeminfo",
                    "vram",
                    "--showtemp",
                    "--showpower",
                    "--showproductname",
                    "--showbus",
                    "--json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if res.returncode != 0 or not res.stdout:
            return None
        parsed = _parse_rocm_smi_json(res.stdout)
        return parsed or None


# ── 3. Windows AMD Provider (Registry + PDH + ADL2) ──────────

_DISPLAY_CLASS_REG_PATH = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
_PDH_LUID_RE = re.compile(r"luid_(0x[0-9a-fA-F]+_0x[0-9a-fA-F]+)", re.IGNORECASE)
_PDH_ENGINE_RE = re.compile(
    r"luid_(0x[0-9a-fA-F]+_0x[0-9a-fA-F]+).*?eng_(\d+)_engtype_(.+)$",
    re.IGNORECASE,
)


def _decode_reg_string(value: Any) -> str:
    if isinstance(value, str):
        return value.replace("\x00", "").strip()
    if isinstance(value, (bytes, bytearray)):
        # Windows display class often stores AdapterString as UTF-16LE REG_BINARY
        for enc in ("utf-16-le", "utf-8", "mbcs"):
            try:
                decoded = bytes(value).decode(enc, errors="ignore").replace("\x00", "").strip()
                if decoded:
                    return decoded
            except Exception:
                continue
    return ""


def _decode_reg_memory_bytes(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value if value > 0 else None
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        if len(raw) in (4, 8):
            val = int.from_bytes(raw, byteorder="little", signed=False)
            return val if val > 0 else None
    return None


def _parse_windows_amd_registry_entries(raw_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter and sort AMD display adapter registry snapshots (discrete-first, 64-bit VRAM)."""
    parsed: list[dict[str, Any]] = []
    for order, entry in enumerate(raw_entries):
        matching_id = _decode_reg_string(entry.get("MatchingDeviceId"))
        adapter_str = _decode_reg_string(entry.get("HardwareInformation.AdapterString"))
        driver_desc = _decode_reg_string(entry.get("DriverDesc"))
        name = adapter_str or driver_desc
        if not name and not matching_id:
            continue
        vendor = classify_gpu_vendor(name, pnp_id=matching_id)
        if vendor != "amd":
            continue
        if matching_id and "ven_1002" not in matching_id.lower():
            continue

        mem_bytes = _decode_reg_memory_bytes(entry.get("HardwareInformation.qwMemorySize"))
        if mem_bytes is None:
            mem_bytes = _decode_reg_memory_bytes(entry.get("HardwareInformation.MemorySize"))
        vram_total_mb = round(mem_bytes / (1024 * 1024)) if mem_bytes else 0

        parsed.append({
            "index": order,
            "_sort_order": order,
            "subkey": str(entry.get("subkey") or f"{order:04d}"),
            "name": name or "AMD Radeon GPU",
            "matching_device_id": matching_id,
            "vram_total_mb": vram_total_mb,
            "is_integrated": is_integrated_gpu_name(name, "amd"),
        })
    return _sort_amd_gpus_discrete_first(parsed)


def _read_windows_amd_registry_gpus() -> list[dict[str, Any]]:
    try:
        import winreg  # type: ignore[import-not-found]
    except ImportError:
        return []
    raw_entries: list[dict[str, Any]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS_REG_PATH) as root:
            idx = 0
            while True:
                try:
                    sub_name = winreg.EnumKey(root, idx)
                except OSError:
                    break
                idx += 1
                if not re.fullmatch(r"\d{4}", sub_name):
                    continue
                try:
                    with winreg.OpenKey(root, sub_name) as sub:
                        entry: dict[str, Any] = {"subkey": sub_name}
                        for key_name in (
                            "HardwareInformation.AdapterString",
                            "DriverDesc",
                            "MatchingDeviceId",
                            "HardwareInformation.qwMemorySize",
                            "HardwareInformation.MemorySize",
                        ):
                            try:
                                val, _ = winreg.QueryValueEx(sub, key_name)
                                entry[key_name] = val
                            except OSError:
                                pass
                        raw_entries.append(entry)
                except OSError:
                    continue
    except OSError:
        return []
    return _parse_windows_amd_registry_entries(raw_entries)


def _normalize_luid(raw_luid: str) -> str:
    return raw_luid.strip().lower()


def _parse_pdh_engine_samples(samples: list[tuple[str, float]]) -> dict[str, int]:
    """Aggregate PDH `\\GPU Engine(*)\\Utilization Percentage` per LUID (max across 3D/Compute)."""
    # Multiple PIDs can share the same (luid, eng_id, engtype); sum per engine first.
    engine_totals: dict[str, dict[tuple[str, str], float]] = {}
    for instance_name, value in samples:
        if not instance_name:
            continue
        m = _PDH_ENGINE_RE.search(instance_name)
        if not m:
            continue
        luid = _normalize_luid(m.group(1))
        eng_id = m.group(2)
        eng_type = m.group(3).strip().lower()
        try:
            pct = float(value)
        except (TypeError, ValueError):
            continue
        if pct < 0 or pct != pct:
            continue
        per_luid = engine_totals.setdefault(luid, {})
        key = (eng_id, eng_type)
        per_luid[key] = per_luid.get(key, 0.0) + pct

    result: dict[str, int] = {}
    for luid, engines in engine_totals.items():
        preferred = [
            val for (_, etype), val in engines.items()
            if etype == "3d" or etype.startswith("compute")
        ]
        peak = max(preferred) if preferred else (max(engines.values()) if engines else 0.0)
        clamped = _clamp_pct(peak)
        if clamped is not None:
            result[luid] = clamped
    return result


def _parse_pdh_memory_samples(samples: list[tuple[str, float | int]]) -> dict[str, int]:
    """Aggregate PDH `\\GPU Adapter Memory(*)\\Dedicated Usage` per LUID in MiB."""
    usage_bytes: dict[str, float] = {}
    for instance_name, value in samples:
        if not instance_name:
            continue
        m = _PDH_LUID_RE.search(instance_name)
        if not m:
            continue
        luid = _normalize_luid(m.group(1))
        try:
            used = float(value)
        except (TypeError, ValueError):
            continue
        if used < 0 or used != used:
            continue
        # Multiple physical nodes under one LUID: take max/sum conservatively (single node normally)
        usage_bytes[luid] = max(usage_bytes.get(luid, 0.0), used)
    return {luid: round(b / (1024 * 1024)) for luid, b in usage_bytes.items()}


def _enumerate_windows_dxgi_amd_luids() -> list[dict[str, Any]]:
    """Best-effort DXGI Adapter1 enumeration to map AMD GPUs to exact PDH LUIDs."""
    if sys.platform != "win32":
        return []
    try:
        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", ctypes.c_uint32),
                ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

        class _DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", ctypes.c_uint32),
                ("DeviceId", ctypes.c_uint32),
                ("SubSysId", ctypes.c_uint32),
                ("Revision", ctypes.c_uint32),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", _LUID),
                ("Flags", ctypes.c_uint32),
            ]

        # IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
        iid_factory1 = _GUID(
            0x770AAE78, 0xF26F, 0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        dxgi = ctypes.WinDLL("dxgi.dll")
        create_fn = dxgi.CreateDXGIFactory1
        create_fn.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        create_fn.restype = ctypes.c_long

        factory_ptr = ctypes.c_void_p()
        if create_fn(ctypes.byref(iid_factory1), ctypes.byref(factory_ptr)) != 0 or not factory_ptr.value:
            return []

        release_proto = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)
        enum_proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
        get_desc1_proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1))

        def _vtable_fn(obj_ptr: ctypes.c_void_p, index: int, proto: Any) -> Any:
            vtable = ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            return proto(vtable[index])

        enum_adapters1 = _vtable_fn(factory_ptr, 12, enum_proto)
        release_factory = _vtable_fn(factory_ptr, 2, release_proto)

        results: list[dict[str, Any]] = []
        try:
            idx = 0
            while idx < 32:
                adapter_ptr = ctypes.c_void_p()
                hr = enum_adapters1(factory_ptr, idx, ctypes.byref(adapter_ptr))
                if hr != 0 or not adapter_ptr.value:
                    break
                idx += 1
                release_adapter = _vtable_fn(adapter_ptr, 2, release_proto)
                try:
                    get_desc1 = _vtable_fn(adapter_ptr, 10, get_desc1_proto)
                    desc = _DXGI_ADAPTER_DESC1()
                    if get_desc1(adapter_ptr, ctypes.byref(desc)) == 0 and desc.VendorId == 0x1002:
                        high_u32 = desc.AdapterLuid.HighPart & 0xFFFFFFFF
                        low_u32 = desc.AdapterLuid.LowPart & 0xFFFFFFFF
                        luid = f"0x{high_u32:08x}_0x{low_u32:08x}"
                        name = desc.Description.strip()
                        results.append({
                            "name": name,
                            "luid": luid,
                            "vram_total_mb": round(desc.DedicatedVideoMemory / (1024 * 1024)),
                            "is_integrated": is_integrated_gpu_name(name, "amd"),
                        })
                finally:
                    release_adapter(adapter_ptr)
        finally:
            release_factory(factory_ptr)
        return _sort_amd_gpus_discrete_first(results)
    except Exception:
        return []


class _PDH_FMT_COUNTERVALUE_UNION(ctypes.Union):
    _fields_ = [
        ("longValue", ctypes.c_long),
        ("doubleValue", ctypes.c_double),
        ("largeValue", ctypes.c_longlong),
        ("AnsiStringValue", ctypes.c_char_p),
        ("WideStringValue", ctypes.c_wchar_p),
    ]


class _PDH_FMT_COUNTERVALUE(ctypes.Structure):
    _fields_ = [
        ("CStatus", ctypes.c_ulong),
        ("union", _PDH_FMT_COUNTERVALUE_UNION),
    ]


class _PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
    _fields_ = [
        ("szName", ctypes.c_wchar_p),
        ("FmtValue", _PDH_FMT_COUNTERVALUE),
    ]


_PDH_FMT_DOUBLE = 0x00000200
_PDH_FMT_LARGE = 0x00000400
_PDH_MORE_DATA = 0x800007D2
_PDH_CSTATUS_VALID_DATA = 0x00000000
_PDH_CSTATUS_NEW_DATA = 0x00000001


class _WindowsPdhGpuReader:
    """Pure ctypes Windows PDH reader for GPU engine utilization and dedicated VRAM usage."""

    def __init__(self, initial_sample_delay: float = 0.05) -> None:
        self._delay = initial_sample_delay
        self._pdh: Any = None
        self._query = ctypes.c_void_p()
        self._engine_counter = ctypes.c_void_p()
        self._memory_counter = ctypes.c_void_p()
        self._opened = False
        self._primed = False
        self._lock = threading.Lock()

    def _ensure_open(self) -> bool:
        if self._opened:
            return True
        if sys.platform != "win32":
            return False
        try:
            pdh = ctypes.WinDLL("pdh.dll")
            pdh.PdhOpenQueryW.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
            pdh.PdhOpenQueryW.restype = ctypes.c_uint32
            pdh.PdhAddEnglishCounterW.argtypes = [
                ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
            ]
            pdh.PdhAddEnglishCounterW.restype = ctypes.c_uint32
            pdh.PdhAddCounterW.argtypes = [
                ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
            ]
            pdh.PdhAddCounterW.restype = ctypes.c_uint32
            pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
            pdh.PdhCollectQueryData.restype = ctypes.c_uint32
            pdh.PdhGetFormattedCounterArrayW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_void_p,
            ]
            pdh.PdhGetFormattedCounterArrayW.restype = ctypes.c_uint32
            pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            pdh.PdhCloseQuery.restype = ctypes.c_uint32

            query = ctypes.c_void_p()
            if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)) != 0:
                return False

            def _add_counter(path: str, handle_out: ctypes.c_void_p) -> bool:
                if pdh.PdhAddEnglishCounterW(query, path, None, ctypes.byref(handle_out)) == 0:
                    return True
                return pdh.PdhAddCounterW(query, path, None, ctypes.byref(handle_out)) == 0

            eng_counter = ctypes.c_void_p()
            mem_counter = ctypes.c_void_p()
            eng_ok = _add_counter(r"\GPU Engine(*)\Utilization Percentage", eng_counter)
            mem_ok = _add_counter(r"\GPU Adapter Memory(*)\Dedicated Usage", mem_counter)
            if not eng_ok and not mem_ok:
                pdh.PdhCloseQuery(query)
                return False

            self._pdh = pdh
            self._query = query
            self._engine_counter = eng_counter if eng_ok else ctypes.c_void_p()
            self._memory_counter = mem_counter if mem_ok else ctypes.c_void_p()
            self._opened = True
            atexit.register(self.close)
            return True
        except Exception:
            return False

    def _read_counter_array(self, counter: ctypes.c_void_p, fmt: int) -> list[tuple[str, float]]:
        if not counter.value or self._pdh is None:
            return []
        buf_size = ctypes.c_uint32(0)
        item_count = ctypes.c_uint32(0)
        status = self._pdh.PdhGetFormattedCounterArrayW(
            counter, fmt, ctypes.byref(buf_size), ctypes.byref(item_count), None
        )
        if status != _PDH_MORE_DATA or buf_size.value == 0:
            return []
        raw_buf = ctypes.create_string_buffer(buf_size.value)
        status = self._pdh.PdhGetFormattedCounterArrayW(
            counter, fmt, ctypes.byref(buf_size), ctypes.byref(item_count), ctypes.byref(raw_buf)
        )
        if status != 0:
            return []
        count = item_count.value
        items_ptr = ctypes.cast(raw_buf, ctypes.POINTER(_PDH_FMT_COUNTERVALUE_ITEM_W))
        out: list[tuple[str, float]] = []
        for i in range(count):
            item = items_ptr[i]
            cstatus = item.FmtValue.CStatus
            if cstatus not in (_PDH_CSTATUS_VALID_DATA, _PDH_CSTATUS_NEW_DATA):
                continue
            name = item.szName or ""
            if fmt == _PDH_FMT_DOUBLE:
                val = float(item.FmtValue.union.doubleValue)
            else:
                val = float(item.FmtValue.union.largeValue)
            out.append((name, val))
        return out

    def sample(self) -> tuple[dict[str, int], dict[str, int]]:
        """Return (load_by_luid_pct, vram_used_by_luid_mb)."""
        with self._lock:
            if not self._ensure_open():
                return {}, {}
            try:
                if not self._primed:
                    if self._pdh.PdhCollectQueryData(self._query) != 0:
                        return {}, {}
                    if self._delay > 0:
                        _time.sleep(self._delay)
                    self._primed = True
                if self._pdh.PdhCollectQueryData(self._query) != 0:
                    return {}, {}
                eng_raw = self._read_counter_array(self._engine_counter, _PDH_FMT_DOUBLE)
                mem_raw = self._read_counter_array(self._memory_counter, _PDH_FMT_LARGE)
                return _parse_pdh_engine_samples(eng_raw), _parse_pdh_memory_samples(mem_raw)
            except Exception:
                return {}, {}

    def close(self) -> None:
        with self._lock:
            if self._opened and self._pdh is not None and self._query.value:
                try:
                    self._pdh.PdhCloseQuery(self._query)
                except Exception:
                    pass
            self._opened = False
            self._primed = False
            self._query = ctypes.c_void_p()


# AMD ADL2 constants & structures (atiadlxx.dll)
_ADL_MAX_PATH = 256
_ADL_PMLOG_MAX_SENSORS = 256
_ADL_PMLOG_TEMPERATURE_EDGE = 8
_ADL_PMLOG_SOC_POWER = 17
_ADL_PMLOG_INFO_ACTIVITY_GFX = 19
_ADL_PMLOG_INFO_ACTIVITY_MEM = 20
_ADL_PMLOG_ASIC_POWER = 23
_ADL_PMLOG_TEMPERATURE_HOTSPOT = 27
_ADL_PMLOG_TEMPERATURE_GFX = 28
_ADL_PMLOG_GFX_POWER = 30
_ADL_PMLOG_BOARD_POWER = 56
_ADL_DL_THERMAL_TEMPERATURE_EDGE = 1

_ADL_MAIN_MALLOC_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)


class _ADLAdapterInfo(ctypes.Structure):
    _fields_ = [
        ("iSize", ctypes.c_int),
        ("iAdapterIndex", ctypes.c_int),
        ("strUDID", ctypes.c_char * _ADL_MAX_PATH),
        ("iBusNumber", ctypes.c_int),
        ("iDeviceNumber", ctypes.c_int),
        ("iFunctionNumber", ctypes.c_int),
        ("iVendorID", ctypes.c_int),
        ("strAdapterName", ctypes.c_char * _ADL_MAX_PATH),
        ("strDisplayName", ctypes.c_char * _ADL_MAX_PATH),
        ("iPresent", ctypes.c_int),
        ("iExist", ctypes.c_int),
        ("strDriverPath", ctypes.c_char * _ADL_MAX_PATH),
        ("strDriverPathExt", ctypes.c_char * _ADL_MAX_PATH),
        ("strPNPString", ctypes.c_char * _ADL_MAX_PATH),
        ("iOSDisplayIndex", ctypes.c_int),
    ]


class _ADLSingleSensorData(ctypes.Structure):
    _fields_ = [
        ("supported", ctypes.c_int),
        ("value", ctypes.c_int),
    ]


class _ADLPMLogDataOutput(ctypes.Structure):
    _fields_ = [
        ("iSize", ctypes.c_int),
        ("sensors", _ADLSingleSensorData * _ADL_PMLOG_MAX_SENSORS),
    ]


def _parse_adl_pmlog_sensors(sensor_values: dict[int, int]) -> dict[str, int | float | None]:
    """Extract normalized temperature, power, and optional activity from ADL2 PMLog sensors."""
    temp_c: int | None = None
    for sid in (_ADL_PMLOG_TEMPERATURE_EDGE, _ADL_PMLOG_TEMPERATURE_HOTSPOT, _ADL_PMLOG_TEMPERATURE_GFX):
        val = sensor_values.get(sid)
        if val is not None and 0 < val <= 135:
            temp_c = int(val)
            break

    power_w: float | None = None
    for sid in (_ADL_PMLOG_BOARD_POWER, _ADL_PMLOG_ASIC_POWER, _ADL_PMLOG_GFX_POWER, _ADL_PMLOG_SOC_POWER):
        val = sensor_values.get(sid)
        if val is not None and 0 <= val <= 2000:
            power_w = round(float(val), 1)
            break

    gpu_load = _clamp_pct(sensor_values.get(_ADL_PMLOG_INFO_ACTIVITY_GFX))
    mem_load = _clamp_pct(sensor_values.get(_ADL_PMLOG_INFO_ACTIVITY_MEM))
    return {
        "temperature_c": temp_c,
        "power_w": power_w,
        "gpu_load_pct": gpu_load,
        "mem_load_pct": mem_load,
    }


class _WindowsAdlReader:
    """Best-effort AMD ADL2 reader via atiadlxx.dll for temperature and power."""

    def __init__(self) -> None:
        self._dll: Any = None
        self._context = ctypes.c_void_p()
        self._malloc_cb: Any = None
        self._initialized = False
        self._failed = False
        self._adapters: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def _ensure_init(self) -> bool:
        if self._initialized:
            return True
        if self._failed or sys.platform != "win32":
            return False
        try:
            msvcrt = ctypes.cdll.msvcrt
            msvcrt.malloc.argtypes = [ctypes.c_size_t]
            msvcrt.malloc.restype = ctypes.c_void_p

            def _alloc(size: int) -> int | None:
                return msvcrt.malloc(max(1, int(size)))

            self._malloc_cb = _ADL_MAIN_MALLOC_CALLBACK(_alloc)

            dll = ctypes.CDLL("atiadlxx.dll")
            dll.ADL2_Main_Control_Create.argtypes = [
                _ADL_MAIN_MALLOC_CALLBACK, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p),
            ]
            dll.ADL2_Main_Control_Create.restype = ctypes.c_int
            dll.ADL2_Main_Control_Destroy.argtypes = [ctypes.c_void_p]
            dll.ADL2_Main_Control_Destroy.restype = ctypes.c_int
            dll.ADL2_Adapter_NumberOfAdapters_Get.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
            dll.ADL2_Adapter_NumberOfAdapters_Get.restype = ctypes.c_int
            dll.ADL2_Adapter_AdapterInfo_Get.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_ADLAdapterInfo), ctypes.c_int,
            ]
            dll.ADL2_Adapter_AdapterInfo_Get.restype = ctypes.c_int

            if hasattr(dll, "ADL2_New_QueryPMLogData_Get"):
                dll.ADL2_New_QueryPMLogData_Get.argtypes = [
                    ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_ADLPMLogDataOutput),
                ]
                dll.ADL2_New_QueryPMLogData_Get.restype = ctypes.c_int
            if hasattr(dll, "ADL2_OverdriveN_Temperature_Get"):
                dll.ADL2_OverdriveN_Temperature_Get.argtypes = [
                    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                ]
                dll.ADL2_OverdriveN_Temperature_Get.restype = ctypes.c_int

            ctx = ctypes.c_void_p()
            if dll.ADL2_Main_Control_Create(self._malloc_cb, 1, ctypes.byref(ctx)) != 0 or not ctx.value:
                self._failed = True
                return False

            num_adapters = ctypes.c_int(0)
            if dll.ADL2_Adapter_NumberOfAdapters_Get(ctx, ctypes.byref(num_adapters)) != 0 or num_adapters.value <= 0:
                dll.ADL2_Main_Control_Destroy(ctx)
                self._failed = True
                return False

            info_array = (_ADLAdapterInfo * num_adapters.value)()
            if dll.ADL2_Adapter_AdapterInfo_Get(ctx, info_array, ctypes.sizeof(info_array)) != 0:
                dll.ADL2_Main_Control_Destroy(ctx)
                self._failed = True
                return False

            seen_bus: set[int] = set()
            adapters: list[dict[str, Any]] = []
            for item in info_array:
                # AMD ADL SDK defines ATI_VENDOR_ID as decimal 1002 (0x03EA), while PCI vendor ID is 0x1002.
                if item.iVendorID not in (1002, 0x1002):
                    continue
                if item.iBusNumber in seen_bus:
                    continue
                seen_bus.add(item.iBusNumber)
                name = bytes(item.strAdapterName).split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
                adapters.append({
                    "adapter_index": int(item.iAdapterIndex),
                    "bus_number": int(item.iBusNumber),
                    "name": name,
                    "is_integrated": is_integrated_gpu_name(name, "amd"),
                })

            self._dll = dll
            self._context = ctx
            self._adapters = _sort_amd_gpus_discrete_first(adapters)
            self._initialized = True
            atexit.register(self.close)
            return bool(self._adapters)
        except Exception:
            self._failed = True
            return False

    def sample(self) -> list[dict[str, Any]]:
        """Return list of {name, temperature_c, power_w, gpu_load_pct, mem_load_pct} per physical AMD GPU."""
        with self._lock:
            if not self._ensure_init():
                return []
            results: list[dict[str, Any]] = []
            for adapter in self._adapters:
                idx = adapter["adapter_index"]
                parsed: dict[str, int | float | None] = {
                    "temperature_c": None,
                    "power_w": None,
                    "gpu_load_pct": None,
                    "mem_load_pct": None,
                }
                try:
                    if hasattr(self._dll, "ADL2_New_QueryPMLogData_Get"):
                        pm = _ADLPMLogDataOutput()
                        pm.iSize = ctypes.sizeof(_ADLPMLogDataOutput)
                        if self._dll.ADL2_New_QueryPMLogData_Get(self._context, idx, ctypes.byref(pm)) == 0:
                            sensor_map = {
                                sid: int(pm.sensors[sid].value)
                                for sid in range(_ADL_PMLOG_MAX_SENSORS)
                                if pm.sensors[sid].supported
                            }
                            parsed = _parse_adl_pmlog_sensors(sensor_map)
                except Exception:
                    pass

                if parsed["temperature_c"] is None and hasattr(self._dll, "ADL2_OverdriveN_Temperature_Get"):
                    try:
                        temp_milli = ctypes.c_int(0)
                        if self._dll.ADL2_OverdriveN_Temperature_Get(
                            self._context, idx, _ADL_DL_THERMAL_TEMPERATURE_EDGE, ctypes.byref(temp_milli)
                        ) == 0:
                            deg = int(round(temp_milli.value / 1000.0))
                            if 0 < deg <= 135:
                                parsed["temperature_c"] = deg
                    except Exception:
                        pass

                results.append({"name": adapter["name"], "pci_bus_id": adapter["bus_number"], **parsed})
            return results

    def close(self) -> None:
        with self._lock:
            if self._initialized and self._dll is not None and self._context.value:
                try:
                    self._dll.ADL2_Main_Control_Destroy(self._context)
                except Exception:
                    pass
            self._initialized = False
            self._context = ctypes.c_void_p()


def _merge_windows_amd_metrics(
    registry_gpus: list[dict[str, Any]],
    pdh_loads: dict[str, int],
    pdh_mem_mb: dict[str, int],
    adl_metrics: list[dict[str, Any]],
    dxgi_adapters: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Combine Registry GPU inventory with PDH live load/VRAM and ADL2 thermal/power data."""
    if not registry_gpus:
        return []

    dxgi_list = list(dxgi_adapters or [])
    all_luids = sorted(set(pdh_loads.keys()) | set(pdh_mem_mb.keys()))
    used_luids: set[str] = set()
    used_adl: set[int] = set()

    def _pick_luid(gpu: dict[str, Any], pos: int) -> str | None:
        g_name = str(gpu.get("name") or "").strip().lower()
        # 1. Match via DXGI name/order if available
        for entry in dxgi_list:
            luid = _normalize_luid(str(entry.get("luid") or ""))
            if not luid or luid in used_luids:
                continue
            if g_name and str(entry.get("name") or "").strip().lower() == g_name:
                used_luids.add(luid)
                return luid
        if pos < len(dxgi_list):
            luid = _normalize_luid(str(dxgi_list[pos].get("luid") or ""))
            if luid and luid not in used_luids:
                used_luids.add(luid)
                return luid
        # 2. If only one PDH LUID exists, use it for the primary GPU
        if len(all_luids) == 1 and all_luids[0] not in used_luids:
            used_luids.add(all_luids[0])
            return all_luids[0]
        # 3. Fallback: pick unused LUID with highest dedicated usage (dGPU typically uses more)
        remaining = [luid for luid in all_luids if luid not in used_luids]
        if remaining:
            remaining.sort(key=lambda k: -(pdh_mem_mb.get(k, 0)))
            chosen = remaining[0]
            used_luids.add(chosen)
            return chosen
        return None

    def _pick_adl(gpu: dict[str, Any], pos: int) -> dict[str, Any]:
        g_name = str(gpu.get("name") or "").strip().lower()
        for idx, item in enumerate(adl_metrics):
            if idx in used_adl:
                continue
            a_name = str(item.get("name") or "").strip().lower()
            if g_name and a_name and (a_name == g_name or a_name in g_name or g_name in a_name):
                used_adl.add(idx)
                return item
        if pos < len(adl_metrics) and pos not in used_adl:
            used_adl.add(pos)
            return adl_metrics[pos]
        return {}

    merged: list[dict[str, Any]] = []
    for pos, gpu in enumerate(registry_gpus):
        luid = _pick_luid(gpu, pos)
        adl = _pick_adl(gpu, pos)
        vram_total = int(gpu.get("vram_total_mb") or 0)
        vram_used = pdh_mem_mb.get(luid, 0) if luid is not None else 0
        if vram_total > 0:
            vram_used = min(vram_used, vram_total)
        gpu_load = pdh_loads.get(luid) if luid is not None else None
        if gpu_load is None:
            gpu_load = adl.get("gpu_load_pct")
        # 同型号卡在 DXGI 和 ADL 中的顺序可能不同，不能按位置推断总线。
        name = gpu.get("name")
        bus = None
        if name and name == adl.get("name") and all(
            sum(item.get("name") == name for item in source) == 1 for source in (registry_gpus, adl_metrics)
        ):
            bus = adl.get("pci_bus_id")
        merged.append({
            "index": pos,
            "pci_bus_id": bus,
            "name": str(name or f"AMD GPU {pos}"),
            "vram_used_mb": vram_used,
            "vram_total_mb": vram_total,
            "gpu_load_pct": gpu_load,
            "mem_load_pct": adl.get("mem_load_pct"),
            "temperature_c": adl.get("temperature_c"),
            "power_w": adl.get("power_w"),
        })
    return merged


class WindowsAmdProvider(_GpuProvider):
    """Windows AMD GPU telemetry using Registry + PDH + ADL2 (stdlib only)."""

    name = "windows_amd"

    def __init__(
        self,
        registry_loader: Callable[[], list[dict[str, Any]]] | None = None,
        pdh_reader: _WindowsPdhGpuReader | None = None,
        adl_reader: _WindowsAdlReader | None = None,
        dxgi_loader: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> None:
        self._registry_loader = registry_loader or _read_windows_amd_registry_gpus
        self._pdh = pdh_reader or _WindowsPdhGpuReader()
        self._adl = adl_reader or _WindowsAdlReader()
        self._dxgi_loader = dxgi_loader or _enumerate_windows_dxgi_amd_luids
        self._registry_cache: list[dict[str, Any]] | None = None
        self._dxgi_cache: list[dict[str, Any]] | None = None

    def _get_registry_gpus(self) -> list[dict[str, Any]]:
        if self._registry_cache is None:
            self._registry_cache = self._registry_loader()
        return self._registry_cache

    def is_available(self) -> bool:
        return bool(self._get_registry_gpus())

    def read(self) -> list[dict[str, Any]] | None:
        reg_gpus = self._get_registry_gpus()
        if not reg_gpus:
            return None
        if self._dxgi_cache is None:
            try:
                self._dxgi_cache = self._dxgi_loader()
            except Exception:
                self._dxgi_cache = []
        pdh_loads, pdh_mem = self._pdh.sample()
        adl_metrics = self._adl.sample()
        return _merge_windows_amd_metrics(reg_gpus, pdh_loads, pdh_mem, adl_metrics, self._dxgi_cache) or None

    def close(self) -> None:
        self._pdh.close()
        self._adl.close()


# ── 4. PyTorch CUDA/ROCm Fallback Provider ───────────────────

class TorchCudaMemProvider(_GpuProvider):
    """Final fallback reading VRAM from an already-loaded PyTorch GPU runtime.

    Deliberately inspects ``sys.modules.get("torch")`` without forcing
    ``import torch`` on CPU-only machines so server startup stays fast.
    """

    name = "torch_cuda_mem"

    def __init__(self, *, allow_import: bool = False) -> None:
        self._allow_import = allow_import

    def _get_torch(self) -> Any:
        mod = sys.modules.get("torch")
        if mod is None and self._allow_import:
            try:
                import torch as _torch
                mod = _torch
            except Exception:
                return None
        return mod

    def is_available(self) -> bool:
        torch_mod = self._get_torch()
        if torch_mod is None:
            return False
        try:
            return bool(torch_mod.cuda.is_available()) and int(torch_mod.cuda.device_count()) > 0
        except Exception:
            return False

    def read(self) -> list[dict[str, Any]] | None:
        torch_mod = self._get_torch()
        if torch_mod is None:
            return None
        try:
            if not torch_mod.cuda.is_available():
                return None
            count = int(torch_mod.cuda.device_count())
            gpus: list[dict[str, Any]] = []
            for i in range(count):
                name = str(torch_mod.cuda.get_device_name(i))
                free_b, total_b = torch_mod.cuda.mem_get_info(i)
                used_b = max(0, int(total_b) - int(free_b))
                gpus.append({
                    "index": i,
                    "torch_index": i,
                    "name": name,
                    "vram_used_mb": round(used_b / (1024 * 1024)),
                    "vram_total_mb": round(int(total_b) / (1024 * 1024)),
                    "gpu_load_pct": None,
                    "mem_load_pct": None,
                    "temperature_c": None,
                    "power_w": None,
                })
            return gpus or None
        except Exception:
            return None


# ── Provider Chain Selection & Public API ────────────────────

def _build_os_gpu_providers() -> list[_GpuProvider]:
    providers: list[_GpuProvider] = [NvmlProvider()]
    sys_name = platform.system()
    if sys_name == "Linux":
        providers.extend([AmdSmiProvider(), LinuxSysfsAmdProvider(), RocmSmiCliProvider()])
    elif sys_name == "Windows":
        providers.append(WindowsAmdProvider())
    return providers


def _select_gpu_provider() -> _GpuProvider | None:
    global _active_gpu_provider, _os_providers_probed
    with _provider_lock:
        if _active_gpu_provider is not None:
            return _active_gpu_provider
        if not _os_providers_probed:
            _os_providers_probed = True
            for provider in _build_os_gpu_providers():
                try:
                    if provider.is_available():
                        _active_gpu_provider = provider
                        return provider
                except Exception as exc:
                    _log_hw_error_once(f"probe:{type(provider).__name__}", exc)
                    continue
        # Only check TorchCudaMemProvider if torch is already loaded in sys.modules
        torch_fallback = TorchCudaMemProvider(allow_import=False)
        if torch_fallback.is_available():
            _active_gpu_provider = torch_fallback
            return torch_fallback
        return None


def reset_gpu_provider_cache() -> None:
    """Clear cached GPU provider selection and telemetry samples (for testing/reload)."""
    global _active_gpu_provider, _os_providers_probed
    with _provider_lock:
        if _active_gpu_provider is not None:
            try:
                _active_gpu_provider.close()
            except Exception:
                pass
        _active_gpu_provider = None
        _os_providers_probed = False
    with _sample_locks_guard:
        lock_items = list(_sample_locks.items())
    for kind, lock in lock_items:
        with lock:
            _samples.pop(kind, None)


def _gpu_info_raw() -> dict | None:
    provider = _select_gpu_provider()
    if provider is None:
        return None
    try:
        gpus = provider.read()
        return _format_gpu_payload(gpus)
    except Exception as exc:
        _log_hw_error_once("gpu_info_raw", exc)
        return None


def gpu_info(force: bool = False) -> dict | None:
    """Return shared telemetry with a five-second cache, or one second when forced."""
    return _read_sample("gpu", _gpu_info_raw, force)


def _get_cpu_name() -> str:
    """获取 CPU 型号名称"""
    global _cpu_name_cache
    if _cpu_name_cache is not None:
        return _cpu_name_cache
    name = ""
    try:
        if platform.system() == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            try:
                name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
            finally:
                winreg.CloseKey(key)
        else:
            try:
                with open("/proc/cpuinfo") as f:
                    for line in f:
                        if line.startswith("model name"):
                            name = line.split(":", 1)[1].strip()
                            break
            except Exception:
                pass
    except Exception:
        pass
    _cpu_name_cache = name or platform.processor() or ""
    return _cpu_name_cache


def _read_cgroup_memory(
    *,
    v2_dir: Path = Path("/sys/fs/cgroup"),
    v1_dir: Path = Path("/sys/fs/cgroup/memory"),
    host_total: int | None = None,
) -> tuple[int, int] | None:
    """Read container memory (used, limit) from Linux cgroup v2 or v1 when finite and < host RAM."""
    # cgroup v2
    try:
        raw_max = (v2_dir / "memory.max").read_text(encoding="utf-8").strip()
        if raw_max and raw_max != "max":
            limit = int(raw_max)
            used = int((v2_dir / "memory.current").read_text(encoding="utf-8").strip())
            if limit > 0 and used >= 0 and (host_total is None or limit < host_total):
                return used, limit
    except (OSError, ValueError):
        pass

    # cgroup v1 fallback (unlimited is typically ~8 EiB sentinel >= 1 << 60)
    try:
        raw_limit = (v1_dir / "memory.limit_in_bytes").read_text(encoding="utf-8").strip()
        limit = int(raw_limit)
        if 0 < limit < (1 << 60) and (host_total is None or limit < host_total):
            used = int((v1_dir / "memory.usage_in_bytes").read_text(encoding="utf-8").strip())
            if used >= 0:
                return used, limit
    except (OSError, ValueError):
        pass

    return None


def _sys_info_raw() -> dict | None:
    """CPU / RAM 使用率（容器环境下优先上报 cgroup 内存上限与用量）"""
    try:
        import psutil
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        cpu_name = _get_cpu_name()
        cgroup_mem = _read_cgroup_memory(host_total=mem.total) if sys.platform == "linux" else None
        if cgroup_mem is not None:
            used_bytes, total_bytes = cgroup_mem
            ram_used_gb = round(used_bytes / (1024**3), 1)
            ram_total_gb = round(total_bytes / (1024**3), 1)
            ram_pct = round(min(100.0, max(0.0, (used_bytes / total_bytes) * 100.0)), 1)
        else:
            ram_used_gb = round(mem.used / (1024**3), 1)
            ram_total_gb = round(mem.total / (1024**3), 1)
            ram_pct = mem.percent
        return {
            "cpu_name": cpu_name,
            "cpu_pct": cpu,
            "ram_used_gb": ram_used_gb,
            "ram_total_gb": ram_total_gb,
            "ram_pct": ram_pct,
        }
    except Exception as exc:
        _log_hw_error_once("sys_info_raw", exc)
        return None


def system_info(force: bool = False) -> dict | None:
    """Return system telemetry; see :func:`gpu_info` for ``force`` semantics."""
    return _read_sample("system", _sys_info_raw, force)
