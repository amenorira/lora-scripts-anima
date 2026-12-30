"""Training runtime and profile registry.

The application historically treated model_train_type as both a UI preset and
an executable backend selector. That works while every run is handled by
sd-scripts, but becomes unsafe as soon as a profile has a different command
line, dataset format, or import environment. This module makes that boundary
explicit while preserving the legacy model_train_type values.
"""
from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from backend.constants import REPO_ROOT, SD_SCRIPTS_DIR, VENDOR_ROOT


AMECORE_DIR = REPO_ROOT / "amecore"
AMECORE_REPO = "amenorira/lora-scripts-anima"


def _amecore_version() -> dict[str, str | None]:
    """Read the standalone ameCORE VERSION file without importing torch."""
    version: str | None = None
    try:
        text = (AMECORE_DIR / "VERSION").read_text(encoding="utf-8").strip()
        version = text or None
    except OSError:
        pass
    return {
        "version": version,
        "repo": AMECORE_REPO,
    }


def _vendor_version(name: str) -> dict[str, str | None]:
    """Read the same tracked upstream fields shown for sd-scripts."""
    info: dict[str, str | None] = {
        "repo": None,
        "local_branch": None,
        "local_commit": None,
        "sync_date": None,
        "tag": None,
        "version": None,
        "describe": None,
    }
    track_file = VENDOR_ROOT / f".{name}-version"
    try:
        upstream = tomllib.loads(track_file.read_text(encoding="utf-8")).get("upstream", {})
    except (OSError, tomllib.TOMLDecodeError):
        return info
    info["repo"] = upstream.get("repo")
    info["local_branch"] = upstream.get("branch")
    info["local_commit"] = upstream.get("commit")
    info["sync_date"] = upstream.get("sync_date")
    info["tag"] = upstream.get("tag")
    info["version"] = upstream.get("version")
    info["describe"] = upstream.get("describe")
    return info


class TrainingProfileError(ValueError):
    """Raised when a requested profile and runtime do not agree."""


@dataclass(frozen=True)
class TrainingEngine:
    """A process runtime with its own source tree and environment policy."""

    id: str
    label: str
    root: Path
    pythonpath: tuple[Path, ...]
    uses_sd_scripts_hooks: bool
    description: str
    python_executable: Path | None = None
    builtin: bool = False


@dataclass(frozen=True)
class TrainingProfile:
    """A user-selectable model/training combination executed by one runtime."""

    id: str
    engine_id: str
    label: str
    trainer_file: str
    adapter_id: str
    group: str
    description: str
    host_engine_id: str | None = None


@dataclass(frozen=True)
class TrainingAdapter:
    """A first-class adaptation core, optionally mounted on one or more engines."""

    id: str
    host_engine_id: str
    label: str
    description: str
    network_module: str | None = None
    mounted: bool = False
    supported_engines: tuple[str, ...] = ()

    def supports_engine(self, engine_id: str) -> bool:
        targets = self.supported_engines or (self.host_engine_id,)
        return engine_id in targets


ENGINES: dict[str, TrainingEngine] = {
    "sd_scripts": TrainingEngine(
        id="sd_scripts",
        label="sd-scripts",
        root=SD_SCRIPTS_DIR,
        pythonpath=(),
        uses_sd_scripts_hooks=True,
        description="SDXL, Anima and MOSS-Image trainer runtime.",
    ),
    "amecore": TrainingEngine(
        id="amecore",
        label="ameCORE",
        root=AMECORE_DIR,
        pythonpath=(),
        uses_sd_scripts_hooks=False,
        description="Built-in ame's Composable Optimized Runtime Engine for Krea 2 and future architectures.",
        builtin=True,
    ),
}


PROFILES: dict[str, TrainingProfile] = {
    "sdxl-lora": TrainingProfile(
        id="sdxl-lora",
        engine_id="sd_scripts",
        label="SDXL LoRA",
        trainer_file="./vendor/sd-scripts/sdxl_train_network.py",
        adapter_id="sd_native",
        group="sdxl",
        description="sd-scripts SDXL LoRA profile.",
    ),
    "anima-lora": TrainingProfile(
        id="anima-lora",
        engine_id="sd_scripts",
        label="Anima LoRA",
        trainer_file="./vendor/sd-scripts/anima_train_network.py",
        adapter_id="sd_native",
        group="anima",
        description="sd-scripts Anima LoRA profile.",
    ),
    "krea2-lora": TrainingProfile(
        id="krea2-lora",
        engine_id="amecore",
        label="Krea 2 LoRA",
        trainer_file="./amecore/cli.py",
        adapter_id="amecore_native",
        group="krea2",
        description="ameCORE Krea 2 RAW DiT LoRA / LyCORIS profile.",
    ),
    "moss-image-lora": TrainingProfile(
        id="moss-image-lora",
        engine_id="sd_scripts",
        label="MOSS-Image LoRA",
        trainer_file="./vendor/sd-scripts/moss_image_train_network.py",
        adapter_id="sd_native",
        group="moss_image",
        description="sd-scripts MOSS-Image native LoRA / LoHa / LoKr profile.",
    ),
}


ADAPTERS: dict[str, TrainingAdapter] = {
    "sd_native": TrainingAdapter(
        id="sd_native",
        host_engine_id="sd_scripts",
        label="sd-scripts native LoRA",
        description="Native sd-scripts LoRA/LoHa/LoKr network modules.",
        supported_engines=("sd_scripts",),
    ),
    "amecore_native": TrainingAdapter(
        id="amecore_native",
        host_engine_id="amecore",
        label="ameCORE native LoRA",
        description="Built-in ameCORE native LoRA network module.",
        network_module="amecore.lora_krea2",
        supported_engines=("amecore",),
    ),
    "lycoris": TrainingAdapter(
        id="lycoris",
        host_engine_id="sd_scripts",
        label="LyCORIS",
        description="Independent LyCORIS adapter core mounted via lycoris.kohya.",
        network_module="lycoris.kohya",
        mounted=True,
        supported_engines=("sd_scripts", "amecore"),
    ),
}


def get_engine(engine_id: str) -> TrainingEngine:
    try:
        return ENGINES[engine_id]
    except KeyError as exc:
        raise TrainingProfileError(
            f"Unsupported training engine: {engine_id} / 不支持的训练核心: {engine_id}"
        ) from exc


def get_profile(profile_id: str) -> TrainingProfile:
    try:
        return PROFILES[profile_id]
    except KeyError as exc:
        raise TrainingProfileError(
            f"Unsupported training profile: {profile_id} / 不支持的训练配置档: {profile_id}"
        ) from exc


def get_adapter(adapter_id: str) -> TrainingAdapter:
    try:
        return ADAPTERS[adapter_id]
    except KeyError as exc:
        raise TrainingProfileError(
            f"Unsupported training adapter: {adapter_id} / 不支持的适配器核心: {adapter_id}"
        ) from exc


def resolve_training_profile(config: dict[str, Any]) -> TrainingProfile:
    """Resolve and normalize legacy/new runtime selectors in-place.

    model_train_type remains the persisted profile key for backward
    compatibility. Validate any engine_id and adapter_id supplied by clients
    against the registered training profile.
    """

    profile_id = str(config.get("model_train_type") or "sdxl-lora")
    profile = get_profile(profile_id)

    requested_engine = config.get("engine_id")
    if requested_engine not in (None, "", profile.engine_id):
        raise TrainingProfileError(
            f"Profile {profile_id} belongs to {profile.engine_id}, not {requested_engine} / "
            "训练配置档与训练核心不匹配"
        )

    requested_adapter = str(config.get("adapter_id") or "")
    requested_network = config.get("network_module")
    if profile.id == "moss-image-lora" and (
        requested_adapter == "lycoris" or requested_network == "lycoris.kohya"
    ):
        raise TrainingProfileError("MOSS-Image currently supports native sd-scripts networks only / MOSS 暂不支持 LyCORIS")

    adapter_id = requested_adapter or profile.adapter_id
    if requested_network == "lycoris.kohya":
        if requested_adapter and requested_adapter != "lycoris":
            raise TrainingProfileError(
                "lycoris.kohya requires the LyCORIS adapter / lycoris.kohya 必须使用 LyCORIS 适配器核心"
            )
        adapter_id = "lycoris"

    adapter = get_adapter(adapter_id)
    if not adapter.supports_engine(profile.engine_id):
        raise TrainingProfileError(
            f"Adapter {adapter_id} cannot run on {profile.engine_id} / 适配器核心与训练引擎不兼容"
        )
    if adapter.network_module:
        if requested_network in (None, "", adapter.network_module):
            config["network_module"] = adapter.network_module
        else:
            raise TrainingProfileError(
                f"Adapter {adapter_id} requires network_module={adapter.network_module} / "
                f"适配器核心必须使用 network_module={adapter.network_module}"
            )

    config["model_train_type"] = profile.id
    config["engine_id"] = profile.engine_id
    config["adapter_id"] = adapter_id
    return profile


def profile_payload() -> dict[str, Any]:
    """Return a JSON-safe capability summary for environment/UI consumers."""

    engines = []
    engine_availability: dict[str, bool] = {}
    for engine in ENGINES.values():
        item = asdict(engine)
        item["root"] = str(engine.root)
        item["pythonpath"] = [str(path) for path in engine.pythonpath]
        if engine.python_executable is not None:
            item["python_executable"] = str(engine.python_executable)
            item["runtime_ready"] = engine.python_executable.is_file()
        else:
            item["python_executable"] = None
            item["runtime_ready"] = True
        item["available"] = engine.root.is_dir() and item["runtime_ready"]
        if engine.id == "amecore":
            item["version"] = _amecore_version()
        engine_availability[engine.id] = item["available"]
        engines.append(item)

    profiles = []
    for profile in PROFILES.values():
        item = asdict(profile)
        item["available"] = engine_availability[profile.engine_id]
        profiles.append(item)

    adapters = []
    for adapter in ADAPTERS.values():
        item = asdict(adapter)
        item["supported_engines"] = list(adapter.supported_engines or (adapter.host_engine_id,))
        item["available"] = any(
            engine_availability.get(engine_id, False) for engine_id in item["supported_engines"]
        )
        if adapter.id == "lycoris":
            item["version"] = _vendor_version("lycoris")
        adapters.append(item)

    return {"engines": engines, "profiles": profiles, "adapters": adapters}


def engine_pythonpaths(engine_id: str) -> tuple[Path, ...]:
    """Return source-only paths; every engine uses the main application venv."""

    return get_engine(engine_id).pythonpath
