"""Versioned application-level training configuration snapshots."""
from __future__ import annotations

import math
import os
from backend.utils.file_io import atomic_write_text, read_text
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import yaml

from backend.training.config.attention_config import normalize_attention_config
from backend.training.config.krea2_options import KREA2_PROFILE_ID, normalize_krea2_legacy_form

from backend.training.fields.field_registry import get_all_fields, get_fields_json, field_applies_to_profile
from backend.training.config.optimizer_contracts import (
    LORA_MUON_LEGACY_FIELD_ALIASES,
    normalize_lora_muon_form_fields,
)


TRAINING_CONFIG_NAME = "training.yaml"
TRAINING_CONFIG_SCHEMA_VERSION = 2
SUPPORTED_TRAINING_CONFIG_SCHEMAS = {1, 2}
MAX_TRAINING_CONFIG_BYTES = 5 * 1024 * 1024
SECTION_ORDER = [
    "model",
    "network",
    "training",
    "optimizer",
    "regularization",
    "caption",
    "performance",
    "save",
    "preview",
    "misc",
]
INTERNAL_PROFILE_KEYS = {"model_train_type", "engine_id", "adapter_id", "gpu_ids"}
APPLICATION_YAML_MARKERS = ("kind", "schema_version", "profile", "parameters", "form")


class TrainingConfigError(ValueError):
    """Raised when a training YAML/TOML document is invalid or unsupported."""

    def __init__(self, message: str, *, code: str | None = None, **params):
        super().__init__(message)
        self.code = code
        self.params = params


class _UniqueKeySafeLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise TrainingConfigError("YAML mapping keys must be scalar values") from exc
        if duplicate:
            raise TrainingConfigError(f"Duplicate YAML key: {key}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _visible_sections(profile_id: str) -> list[dict[str, Any]]:
    target_by_key = {}
    for raw_field in get_all_fields():
        target_by_key.setdefault(str(raw_field.get("key")), raw_field.get("target"))
    result = []
    for section in get_fields_json().get("sections", []):
        fields = []
        for field in section.get("fields", []):
            field = {**field, "_target": target_by_key.get(str(field.get("key")))}
            if field_applies_to_profile(field, profile_id):
                fields.append(field)
        if fields:
            result.append({"key": section["key"], "fields": fields})
    return result


def _condition_keys(field: dict[str, Any]) -> list[str]:
    conditions: list[dict[str, Any]] = []
    show_if = field.get("showIf")
    if isinstance(show_if, dict):
        conditions.append(show_if)
    elif isinstance(show_if, list):
        conditions.extend(item for item in show_if if isinstance(item, dict))
    show_if_any = field.get("showIfAny")
    if isinstance(show_if_any, list):
        for group in show_if_any:
            if isinstance(group, list):
                conditions.extend(item for item in group if isinstance(item, dict))
    return [str(item["key"]) for item in conditions if item.get("key")]


def _value_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return str(int(value))
    return str(value)


def _values_equal(value: Any, expected: Any) -> bool:
    if _value_text(value) == _value_text(expected):
        return True
    if (
        isinstance(expected, (int, float))
        and not isinstance(expected, bool)
        and not isinstance(value, bool)
    ):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False
        return math.isfinite(number) and number == float(expected)
    return False


def _condition_matches(condition: dict[str, Any], form: dict[str, Any]) -> bool:
    value = form.get(condition.get("key"))
    if "eq" in condition:
        expected = condition["eq"]
        if _values_equal(value, expected):
            return True
        alternatives = condition.get("or")
        return isinstance(alternatives, list) and any(
            _values_equal(value, item) for item in alternatives
        )
    if "neq" in condition:
        return value not in (None, "") and not _values_equal(value, condition["neq"])
    return True


def _field_is_active(field: dict[str, Any], form: dict[str, Any]) -> bool:
    show_if = field.get("showIf")
    if isinstance(show_if, dict) and not _condition_matches(show_if, form):
        return False
    if isinstance(show_if, list) and not all(
        _condition_matches(item, form) for item in show_if if isinstance(item, dict)
    ):
        return False
    show_if_any = field.get("showIfAny")
    if isinstance(show_if_any, list) and not any(
        isinstance(group, list)
        and all(_condition_matches(item, form) for item in group if isinstance(item, dict))
        for group in show_if_any
    ):
        return False
    return True


def _is_empty_value(value: Any) -> bool:
    if value is None or value == "":
        return True
    return isinstance(value, float) and value != value


def _dependency_parent(
    field: dict[str, Any],
    field_defs: dict[str, dict[str, Any]],
    form: dict[str, Any],
    *,
    subgroup: str | None,
) -> str | None:
    candidates = []
    for order, key in enumerate(_condition_keys(field)):
        parent = field_defs.get(key)
        if not parent or key not in form or parent.get("section") != field.get("section"):
            continue
        if subgroup and parent.get("subGroup") != subgroup:
            continue
        field_type = parent.get("type")
        priority = 0 if field_type == "toggle" else 1 if field_type == "select" else 2
        candidates.append((priority, order, key))
    candidates.sort()
    return candidates[0][2] if candidates else None


def _state_key(field: dict[str, Any]) -> str:
    if field.get("type") == "toggle":
        return "enabled"
    if field.get("type") == "select":
        return "selected"
    return "value"


def _render_field_tree(
    key: str,
    form: dict[str, Any],
    field_defs: dict[str, dict[str, Any]],
    children: dict[str, list[str]],
    included_keys: set[str],
) -> Any:
    child_keys = children.get(key, [])
    if not child_keys:
        return form[key]
    rendered: dict[str, Any] = {}
    if key in included_keys:
        rendered[_state_key(field_defs[key])] = form[key]
    rendered["options"] = {
            child: _render_field_tree(child, form, field_defs, children, included_keys)
            for child in child_keys
    }
    return rendered


def group_training_form(
    form: dict[str, Any],
    profile_id: str,
) -> dict[str, Any]:
    """Group flat form values by UI section and conditional parent fields."""
    sections = _visible_sections(profile_id)
    field_defs: dict[str, dict[str, Any]] = {}
    section_fields: dict[str, list[str]] = {}
    for section in sections:
        for field in section["fields"]:
            key = str(field["key"])
            field_defs[key] = field
            section_fields.setdefault(section["key"], []).append(key)

    included_keys = set()
    for key, value in form.items():
        field = field_defs.get(key)
        if not field or key in INTERNAL_PROFILE_KEYS:
            continue
        if field.get("hidden") and field.get("_target") != "ui":
            continue
        if not _field_is_active(field, form) or (_is_empty_value(value) and not (value == "" and field.get("keepEmpty"))):
            continue
        # Application YAML is a versioned form snapshot. Keep active defaults
        # explicit so importing an older document cannot silently adopt newer
        # registry defaults. Runtime TOML omission remains a separate concern.
        included_keys.add(key)

    context_keys = set(included_keys)
    for key in list(included_keys):
        current = key
        visited: set[str] = set()
        while current not in visited:
            visited.add(current)
            field = field_defs.get(current)
            if not field:
                break
            parent = _dependency_parent(
                field,
                field_defs,
                form,
                subgroup=field.get("subGroup"),
            )
            if not parent or parent not in form:
                break
            context_keys.add(parent)
            current = parent

    grouped: dict[str, Any] = {}
    consumed = set(INTERNAL_PROFILE_KEYS)
    for section_key in SECTION_ORDER:
        available = [
            key
            for key in section_fields.get(section_key, [])
            if key in form and key in context_keys and key not in consumed
        ]
        if not available:
            continue
        section_output: dict[str, Any] = {}
        subgroup_names: list[str] = []
        for key in available:
            subgroup = field_defs[key].get("subGroup")
            if subgroup and subgroup not in subgroup_names:
                subgroup_names.append(subgroup)

        containers: list[tuple[str | None, list[str]]] = [(None, [
            key for key in available if not field_defs[key].get("subGroup")
        ])]
        containers.extend((name, [
            key for key in available if field_defs[key].get("subGroup") == name
        ]) for name in subgroup_names)

        for subgroup, keys in containers:
            if not keys:
                continue
            children: dict[str, list[str]] = {}
            child_set: set[str] = set()
            for key in keys:
                parent = _dependency_parent(
                    field_defs[key], field_defs, form, subgroup=subgroup
                )
                if parent in keys and parent != key:
                    children.setdefault(parent, []).append(key)
                    child_set.add(key)
            rendered = {
                key: _render_field_tree(key, form, field_defs, children, included_keys)
                for key in keys
                if key not in child_set
            }
            if subgroup:
                section_output[subgroup] = rendered
            else:
                section_output.update(rendered)
            consumed.update(keys)
        if section_output:
            grouped[section_key] = section_output

    unknown = {
        key: value
        for key, value in form.items()
        if key not in field_defs
        and key not in INTERNAL_PROFILE_KEYS
        and not key.startswith("_")
        and not _is_empty_value(value)
    }
    if unknown:
        grouped.setdefault("misc", {}).update(unknown)
    return grouped


def extract_training_form(document: dict[str, Any]) -> dict[str, Any]:
    """Return the flat form expected by the frontend from any supported schema."""
    if document.get("schema_version") == 1:
        flat = dict(document.get("form") or {})
        profile_id = flat.get("model_train_type") or (document.get("profile") or {}).get("id")
        normalize_attention_config(flat)
        normalize_lora_muon_form_fields(flat)
        if profile_id == KREA2_PROFILE_ID:
            normalize_krea2_legacy_form(flat)
        _normalize_preview_form(flat)
        return flat

    field_keys = {
        str(field["key"])
        for section in get_fields_json().get("sections", [])
        for field in section.get("fields", [])
    }
    field_keys.update(LORA_MUON_LEGACY_FIELD_ALIASES)
    flat: dict[str, Any] = {}

    def visit(mapping: dict[str, Any]) -> None:
        for key, value in mapping.items():
            if key in field_keys:
                if isinstance(value, dict) and "options" in value:
                    for marker in ("enabled", "selected", "value"):
                        if marker in value:
                            flat[key] = value[marker]
                            break
                    options = value.get("options")
                    if isinstance(options, dict):
                        visit(options)
                else:
                    flat[key] = value
            elif isinstance(value, dict):
                visit(value)

    parameters = document.get("parameters") or {}
    misc = parameters.get("misc")
    if isinstance(misc, dict):
        visit({key: value for key, value in misc.items() if key in field_keys})
    # Structured sections take precedence over legacy copies in misc.
    visit({key: value for key, value in parameters.items() if key != "misc"})
    # Preserve unknown API parameters from misc so the frontend can list
    # unsupported fields during import.
    if isinstance(misc, dict):
        for key, value in misc.items():
            if key not in field_keys:
                flat[key] = value
    flat["model_train_type"] = document["profile"]["id"]
    normalize_lora_muon_form_fields(flat)
    normalize_attention_config(flat)
    if flat.get("model_train_type") == KREA2_PROFILE_ID:
        normalize_krea2_legacy_form(flat)
    _normalize_preview_form(flat)
    return flat


def _normalize_preview_form(form):
    from backend.training.preview.config import normalize_form

    try:
        normalize_form(form)
    except ValueError as exc:
        raise TrainingConfigError(
            str(exc),
            code=getattr(exc, "code", None),
            **(getattr(exc, "params", None) or {}),
        ) from exc


def build_training_config(
    form: dict[str, Any],
    *,
    profile_id: str,
    created_at: str | None = None,
    document_id: str | None = None,
) -> dict[str, Any]:
    """Build the user-facing configuration saved beside each training run."""
    if not isinstance(form, dict):
        raise TrainingConfigError("Training form snapshot must be an object")
    form = dict(form)
    normalize_attention_config(form)
    normalize_lora_muon_form_fields(form)
    resolved_document_id = str(document_id or uuid4())
    try:
        UUID(resolved_document_id)
    except (ValueError, TypeError, AttributeError) as exc:
        raise TrainingConfigError("Training document_id must be a UUID") from exc

    document: dict[str, Any] = {
        "kind": "training",
        "schema_version": TRAINING_CONFIG_SCHEMA_VERSION,
        "document_id": resolved_document_id,
        "created_at": created_at or datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    app_version = str(os.environ.get("ANIMA_VERSION") or "").strip()
    if app_version:
        document["app_version"] = app_version
    document["profile"] = {"id": str(profile_id)}
    document["parameters"] = group_training_form(form, profile_id)
    return document


def dump_training_config(document: dict[str, Any]) -> str:
    return yaml.safe_dump(
        document,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        # Leave long scalar values on their original line; viewers can wrap
        # them to their own width without adding serialization line breaks.
        width=MAX_TRAINING_CONFIG_BYTES,
    )


def write_training_config(path: str | Path, document: dict[str, Any]) -> None:
    """Atomically write a generated training YAML document."""
    atomic_write_text(Path(path), dump_training_config(document))


def _validate_training_document(
    document: Any,
    *,
    allowed_kinds: set[str] | None = None,
) -> dict[str, Any]:
    allowed = allowed_kinds or {"training"}
    if not isinstance(document, dict):
        raise TrainingConfigError("Training YAML root must be an object")
    kind = document.get("kind")
    if not isinstance(kind, str) or kind not in allowed:
        if any(marker in document for marker in APPLICATION_YAML_MARKERS):
            raise TrainingConfigError("Unsupported YAML kind", code="configYamlUnsupportedKind")
        raise TrainingConfigError("Unsupported YAML kind")
    schema_version = document.get("schema_version")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise TrainingConfigError(
            f"Unsupported training YAML schema: {schema_version}",
            code="configYamlInvalidField",
            field="schema_version",
        )
    if schema_version not in SUPPORTED_TRAINING_CONFIG_SCHEMAS:
        raise TrainingConfigError(
            f"Unsupported training YAML schema: {schema_version}",
            code="configYamlUnsupportedSchema",
            version=str(schema_version),
        )
    document_id = document.get("document_id")
    if document_id is not None:
        try:
            UUID(str(document_id))
        except (ValueError, TypeError, AttributeError) as exc:
            raise TrainingConfigError(
                "Training YAML document_id must be a UUID",
                code="configYamlInvalidField",
                field="document_id",
            ) from exc
    profile = document.get("profile")
    profile_id = profile.get("id") if isinstance(profile, dict) else None
    if not isinstance(profile_id, str) or not profile_id.strip():
        raise TrainingConfigError(
            "Training YAML profile.id is required",
            code="configYamlInvalidField",
            field="profile.id",
        )
    if schema_version == 1:
        if not isinstance(document.get("form"), dict):
            raise TrainingConfigError(
                "Training YAML form must be an object",
                code="configYamlInvalidField",
                field="form",
            )
    elif not isinstance(document.get("parameters"), dict):
        raise TrainingConfigError(
            "Training YAML parameters must be an object",
            code="configYamlInvalidField",
            field="parameters",
        )
    return document


def parse_training_config_text(
    content: str,
    *,
    allowed_kinds: set[str] | None = None,
) -> dict[str, Any]:
    """Safely parse and validate an application-level YAML document."""
    if len(content.encode("utf-8")) > MAX_TRAINING_CONFIG_BYTES:
        raise TrainingConfigError("Training YAML is too large", code="configFileTooLarge")
    try:
        document = yaml.load(content, Loader=_UniqueKeySafeLoader)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise TrainingConfigError(f"Invalid training YAML: {exc}") from exc
    return _validate_training_document(document, allowed_kinds=allowed_kinds)


def load_training_config(path: str | Path) -> dict[str, Any]:
    """Safely load and validate a generated training YAML document."""
    source = Path(path)
    if source.stat().st_size > MAX_TRAINING_CONFIG_BYTES:
        raise TrainingConfigError("Training YAML is too large", code="configFileTooLarge")
    try:
        content = read_text(source)
    except (OSError, UnicodeDecodeError) as exc:
        raise TrainingConfigError(f"Invalid training YAML: {exc}") from exc
    return parse_training_config_text(content)
