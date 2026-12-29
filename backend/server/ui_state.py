"""Backend persistence for frontend UI preferences and form drafts.

Stores browser ``localStorage`` entries in ``CONFIG_DIR / "ui_state.json"``
so deployments with ephemeral URL origins (such as Colab + Cloudflare Quick
Tunnels) keep themes, panel widths, and LoRA training forms across restarts.

Format (UTF-8 JSON):
    {
      "version": 1,
      "updated_at": "2026-11-29T04:00:00Z",
      "entries": {
        "anima-theme": "dark",
        "anima-form-train-basic": { ... }
      }
    }

JSON-encoded objects/arrays are stored as native JSON values for readability
and decoded back to JSON strings for ``localStorage``. Sensitive API keys
(``anima-moss-workflow.api.apiKey``) and ephemeral task/recovery keys are
never written to disk.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import threading
from pathlib import Path
from typing import Any

from backend import constants
from backend.log import log
from backend.utils.file_io import atomic_write_text, read_text

SCHEMA_VERSION = 1
STATE_FILENAME = "ui_state.json"
UI_SETTINGS_KEY = "anima-ui-settings"
MAX_PAYLOAD_BYTES = 2 * 1024 * 1024  # 2 MiB safety cap
MAX_KEYS = 512

_ALLOWED_PREFIXES = ("anima-", "anima_", "tagEditor_")
_EXCLUDED_EXACT = frozenset({
    "anima-tagger-task-id",
    "anima-ai-tagger-task-id",
    "anima-reg-run",
    "anima-form-train-master",
    "anima-form-train-anima",
    "anima-form-profiles-train-master",
    "anima-form-profiles-train-anima",
    "anima-form-profile-sources-v1-train-master",
    "anima-form-profile-sources-v1-train-anima",
    "anima_env_cards",
    "anima-tagger-api-settings",
    "anima-ai-caption-options",
})
_EXCLUDED_PREFIXES = ("tagEditor_draft_",)

_lock = threading.Lock()
# (path_str, mtime_ns, size) -> (updated_at, stored_entries, flat_entries)
_read_cache: tuple[tuple[str, int, int], str | None, dict[str, Any], dict[str, str]] | None = None


def state_path() -> Path:
    """Return the active ``ui_state.json`` path under ``CONFIG_DIR``."""
    return constants.CONFIG_DIR / STATE_FILENAME


def clear_cache() -> None:
    """Clear the in-memory read cache (used in tests)."""
    global _read_cache
    with _lock:
        _read_cache = None


def is_allowed_key(key: str) -> bool:
    """Return True if ``key`` should be persisted in ``ui_state.json``."""
    if not isinstance(key, str) or not key or len(key) > 256:
        return False
    if key in _EXCLUDED_EXACT or key.startswith(_EXCLUDED_PREFIXES):
        return False
    return key.startswith(_ALLOWED_PREFIXES)


def _sanitize_moss_workflow(value: Any) -> Any:
    """Strip plaintext ``api.apiKey`` from ``anima-moss-workflow``."""
    if not isinstance(value, dict):
        return value
    cleaned = copy.deepcopy(value)
    api = cleaned.get("api")
    if isinstance(api, dict):
        api.pop("apiKey", None)
    return cleaned


def _to_stored_value(key: str, raw: str) -> Any:
    """Convert a ``localStorage`` string to a readable JSON value for disk."""
    if key == "anima-theme" and raw == "vscode":
        return "dark"
    stripped = raw.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, (dict, list)):
            if key == "anima-moss-workflow":
                return _sanitize_moss_workflow(parsed)
            return parsed
    return raw


def _to_storage_string(key: str, value: Any) -> str | None:
    """Convert a value stored in ``ui_state.json`` back to a ``localStorage`` string."""
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        if key == "anima-moss-workflow":
            value = _sanitize_moss_workflow(value)
        try:
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError):
            return None
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value)
    if key == "anima-theme" and text == "vscode":
        return "dark"
    return text


def _normalize_entries(raw_entries: Any) -> tuple[dict[str, Any], dict[str, str]]:
    stored: dict[str, Any] = {}
    flat: dict[str, str] = {}
    if not isinstance(raw_entries, dict):
        return stored, flat
    for key, val in raw_entries.items():
        if not is_allowed_key(key) or val is None:
            continue
        if isinstance(val, str):
            val = _to_stored_value(key, val)
        elif key == "anima-moss-workflow" and isinstance(val, dict):
            val = _sanitize_moss_workflow(val)
        encoded = _to_storage_string(key, val)
        if encoded is None:
            continue
        stored[key] = val
        flat[key] = encoded
    return stored, flat


def _read_state_locked() -> tuple[bool, bool, str | None, dict[str, Any], dict[str, str]]:
    """Return ``(exists, corrupt, updated_at, stored_entries, flat_entries)``."""
    global _read_cache
    path = state_path()
    try:
        st = path.stat()
    except FileNotFoundError:
        _read_cache = None
        return False, False, None, {}, {}
    except OSError as exc:
        log.warning("Could not stat UI state file %s: %s", path, exc)
        return False, False, None, {}, {}

    cache_key = (str(path), st.st_mtime_ns, st.st_size)
    if _read_cache is not None and _read_cache[0] == cache_key:
        _, updated_at, cached_stored, cached_flat = _read_cache
        return True, False, updated_at, copy.deepcopy(cached_stored), dict(cached_flat)

    try:
        parsed = json.loads(read_text(path, encoding="utf-8"))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("entries"), dict):
            raise ValueError("ui_state.json must contain an 'entries' object")
    except Exception as exc:
        log.warning("UI state file %s is unreadable/corrupt: %s", path, exc)
        _read_cache = None
        return False, True, None, {}, {}

    updated_at = parsed.get("updated_at") if isinstance(parsed.get("updated_at"), str) else None
    stored, flat = _normalize_entries(parsed["entries"])
    _read_cache = (cache_key, updated_at, copy.deepcopy(stored), dict(flat))
    return True, False, updated_at, stored, flat


def sync_download_source(entries: dict[str, Any] | None = None) -> str:
    """Sync persisted or provided UI settings downloadSource into network_mirror."""
    from tools.network_mirror import set_download_source

    if entries is None:
        with _lock:
            _, _, _, entries, _ = _read_state_locked()
    raw = entries.get(UI_SETTINGS_KEY) if isinstance(entries, dict) else None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            raw = None
    return set_download_source(raw.get("downloadSource") if isinstance(raw, dict) else None)


def sync_update_check_interval(entries: dict[str, Any] | None = None) -> str:
    """Apply persisted ``anima-ui-settings.updateCheckInterval`` to the updater."""
    from backend.core.updater import set_update_check_interval

    if entries is None:
        with _lock:
            _, _, _, entries, _ = _read_state_locked()
    raw = entries.get(UI_SETTINGS_KEY) if isinstance(entries, dict) else None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            raw = None
    return set_update_check_interval(raw.get("updateCheckInterval") if isinstance(raw, dict) else None)


def load_ui_state() -> dict[str, Any]:
    """Load persisted UI state entries for the frontend."""
    with _lock:
        exists, corrupt, updated_at, _, flat = _read_state_locked()
    return {
        "exists": exists,
        "corrupt": corrupt,
        "updated_at": updated_at if exists else None,
        "entries": flat,
    }


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _backup_corrupt_file(path: Path) -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{STATE_FILENAME}.corrupt.{stamp}")
    counter = 1
    while backup.exists():
        backup = path.with_name(f"{STATE_FILENAME}.corrupt.{stamp}.{counter}")
        counter += 1
    try:
        path.replace(backup)
        log.warning("Backed up corrupt UI state file to %s", backup)
    except OSError as exc:
        log.warning("Could not back up corrupt UI state file %s: %s", path, exc)


def patch_ui_state(
    set_entries: dict[str, Any] | None = None,
    remove_keys: list[str] | None = None,
    *,
    replace: bool = False,
    only_if_missing: bool = False,
) -> dict[str, Any]:
    """Apply allowlisted updates and atomically write ``CONFIG_DIR / ui_state.json``."""
    global _read_cache

    if set_entries is not None and not isinstance(set_entries, dict):
        raise ValueError("Invalid set payload / 无效的配置写入数据")
    if remove_keys is not None and not isinstance(remove_keys, list):
        raise ValueError("Invalid remove payload / 无效的配置删除列表")

    set_map = set_entries or {}
    rem_list = remove_keys or []
    if len(set_map) + len(rem_list) > MAX_KEYS:
        raise ValueError("Too many UI state keys / 配置项数量超出限制")

    with _lock:
        exists, corrupt, updated_at, current_stored, current_flat = _read_state_locked()
        if only_if_missing and (exists or corrupt):
            return {
                "exists": exists,
                "corrupt": corrupt,
                "updated_at": updated_at if exists else None,
                "entries": current_flat,
            }

        next_stored = {} if replace else copy.deepcopy(current_stored)

        for key in rem_list:
            if is_allowed_key(key):
                next_stored.pop(key, None)

        for key, raw_val in set_map.items():
            if not is_allowed_key(key):
                continue
            if raw_val is None:
                next_stored.pop(key, None)
            elif isinstance(raw_val, str):
                next_stored[key] = _to_stored_value(key, raw_val)

        next_stored, next_flat = _normalize_entries(next_stored)
        if len(next_stored) > MAX_KEYS:
            raise ValueError("Too many UI state keys / 配置项数量超出限制")

        if exists and next_stored == current_stored:
            return {
                "exists": True,
                "corrupt": False,
                "updated_at": updated_at,
                "entries": current_flat,
            }

        new_updated_at = _now_iso()
        doc = {
            "version": SCHEMA_VERSION,
            "updated_at": new_updated_at,
            "entries": dict(sorted(next_stored.items())),
        }
        serialized = json.dumps(doc, indent=2, ensure_ascii=False)
        if len(serialized.encode("utf-8")) > MAX_PAYLOAD_BYTES:
            raise ValueError("UI state payload too large / 界面配置文件体积超出限制")

        path = state_path()
        if corrupt and path.exists():
            _backup_corrupt_file(path)

        atomic_write_text(path, serialized)
        try:
            st = path.stat()
            cache_key = (str(path), st.st_mtime_ns, st.st_size)
            _read_cache = (cache_key, new_updated_at, copy.deepcopy(next_stored), dict(next_flat))
        except OSError:
            _read_cache = None

        result = {
            "exists": True,
            "corrupt": False,
            "updated_at": new_updated_at,
            "entries": next_flat,
        }

    if replace or UI_SETTINGS_KEY in set_map or UI_SETTINGS_KEY in rem_list:
        sync_download_source(next_stored)
        sync_update_check_interval(next_stored)
    return result
