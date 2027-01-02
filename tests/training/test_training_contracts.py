import json
from pathlib import Path
import unittest


from backend.training.config.validation import validate_training_config
from backend.training.config.adapter import adapt_config
from backend.training.fields.field_registry import field_applies_to_profile, get_fields_json
from tests.helpers import valid_training_config as valid_anima_config
from tests.training.test_moss_image import moss_config


class TrainingValidationTests(unittest.TestCase):

    def test_sdxl_text_cache_requires_backbone_only_at_both_backend_boundaries(self):
        for disk in (False, True):
            for unet_only, te_only in ((False, False), (False, True), (True, True), (True, False)):
                with self.subTest(disk=disk, unet_only=unet_only, te_only=te_only):
                    config = dict(valid_anima_config(), model_train_type="sdxl-lora",
                                  network_module="networks.lora", network_train_unet_only=unet_only,
                                  network_train_text_encoder_only=te_only,
                                  cache_text_encoder_outputs=not disk,
                                  cache_text_encoder_outputs_to_disk=disk)
                    errors = validate_training_config(config.copy())
                    if unet_only and not te_only:
                        self.assertEqual(errors, [])
                        adapted, _ = adapt_config(config)
                        self.assertTrue(adapted["network_train_unet_only"])
                    else:
                        self.assertTrue(any("SDXL Text Encoder caching" in error for error in errors), errors)
                        with self.assertRaisesRegex(ValueError, "SDXL Text Encoder caching"):
                            adapt_config(config)

    def test_partial_checkpointing_h2d_guard_preserves_safe_ring_configurations(self):
        for factory in (valid_anima_config, moss_config):
            for swapped, skipped, ring, h2d, blocked in (
                (6, 4, 2, True, True), (8, 8, 2, True, True),
                (6, 0, 2, True, False), (6, 2, 2, True, False),
                (6, 3, 3, True, False), (6, 8, 6, True, False),
                (6, 8, 2, False, False),
            ):
                with self.subTest(profile=factory.__name__, swapped=swapped, skipped=skipped, ring=ring, h2d=h2d):
                    config = factory()
                    config.update(gradient_checkpointing=True, blocks_to_swap=swapped,
                                  gradient_checkpointing_skip_blocks=skipped, block_swap_ring_size=ring,
                                  block_swap_h2d_only=h2d)
                    original = config.copy()
                    errors = validate_training_config(config)
                    self.assertEqual(any("gradient_checkpointing_skip_blocks" in error for error in errors), blocked, errors)
                    if blocked:
                        with self.assertRaisesRegex(ValueError, "gradient_checkpointing_skip_blocks"):
                            adapt_config(original)
                    else:
                        self.assertEqual(errors, [])
                        native, _ = adapt_config(original)
                        self.assertEqual(native["gradient_checkpointing_skip_blocks"], skipped)
                    self.assertEqual(original["gradient_checkpointing_skip_blocks"], skipped)
                    self.assertEqual(original["block_swap_ring_size"], ring)

    def test_vram_limit_fraction_enforces_bounds_and_exports_toml_float(self):
        import tomllib
        from backend.training.config import toml_writer

        profiles = (
            ("sdxl-lora", lambda: dict(valid_anima_config(), model_train_type="sdxl-lora", network_module="networks.lora")),
            ("anima-lora", valid_anima_config),
            ("moss-image-lora", moss_config),
            ("krea2-lora", lambda: dict(
                valid_anima_config(),
                model_train_type="krea2-lora",
                network_module="amecore.lora_krea2",
                text_encoder="qwen3vl.safetensors",
                resolution="1024,1024",
            )),
        )
        for profile_id, factory in profiles:
            with self.subTest(profile=profile_id, case="empty"):
                config = factory()
                config["vram_limit_fraction"] = ""
                self.assertEqual(validate_training_config(config), [])
                adapted, _ = adapt_config(config)
                self.assertNotIn("vram_limit_fraction", adapted)

            for raw, expected in ((0.9, 0.9), (0.92, 0.92), (1, 1.0), ("1", 1.0)):
                with self.subTest(profile=profile_id, raw=raw):
                    config = factory()
                    config["vram_limit_fraction"] = raw
                    self.assertEqual(validate_training_config(config), [])
                    self.assertIsInstance(config["vram_limit_fraction"], float)
                    adapted, _ = adapt_config({**factory(), "vram_limit_fraction": raw})
                    self.assertIs(type(adapted["vram_limit_fraction"]), float)
                    parsed = tomllib.loads(toml_writer.dumps(adapted))
                    self.assertIs(type(parsed["vram_limit_fraction"]), float)
                    self.assertEqual(parsed["vram_limit_fraction"], expected)

            for invalid in (0, 0.0, -0.1, 1.01, True):
                with self.subTest(profile=profile_id, invalid=invalid):
                    config = factory()
                    config["vram_limit_fraction"] = invalid
                    errors = validate_training_config(config)
                    self.assertTrue(any("vram_limit_fraction" in error for error in errors), errors)

    def test_output_name_validation_rejects_invalid_characters_and_dot_names(self):
        base_sd = {
            "model_train_type": "anima-lora",
            "pretrained_model_name_or_path": "./models/base.safetensors",
            "vae": "./models/vae.safetensors",
            "qwen3": "./models/qwen.safetensors",
            "train_data_dir": "./train",
            "output_dir": "./output",
            "resolution": "1024,1024",
            "network_module": "networks.lora_anima",
            "network_dim": 16,
            "network_alpha": 16,
            "optimizer_type": "AdamW8bit",
            "learning_rate": "1e-4",
            "output_name": "valid_lora",
        }
        base_krea = {
            "model_train_type": "krea2-lora",
            "pretrained_model_name_or_path": "./models/dit.safetensors",
            "vae": "./models/vae.safetensors",
            "text_encoder": "./models/te.safetensors",
            "train_data_dir": "./train",
            "caption_extension": ".txt",
            "output_dir": "./output",
            "resolution": "1024,1024",
            "network_module": "amecore.lora_krea2",
            "network_dim": 16,
            "network_alpha": 16,
            "optimizer_type": "AdamW8bit",
            "learning_rate": "1e-4",
            "max_train_epochs": 1,
            "output_name": "valid_krea",
        }
        self.assertEqual(validate_training_config(dict(base_sd)), [])
        self.assertEqual(validate_training_config(dict(base_krea)), [])
        for bad_name in ("bad/name", "bad:name", "bad*name", ".", "..", "a\nb"):
            sd_err = validate_training_config({**base_sd, "output_name": bad_name})
            krea_err = validate_training_config({**base_krea, "output_name": bad_name})
            self.assertTrue(any(e.startswith("output_name:") for e in sd_err), bad_name)
            self.assertTrue(any(e.startswith("output_name:") for e in krea_err), bad_name)


class FieldSchemaContractTests(unittest.TestCase):
    PROFILES = ("sdxl-lora", "anima-lora", "moss-image-lora", "krea2-lora")
    LEGACY_KEYS = frozenset({
        "auto_value", "autoValue",
        "readonly_if", "readonlyIf",
        "readonly_if_any", "readonlyIfAny",
        "readonly_reason_key", "readonlyReasonKey",
        "set_if_default", "setIfDefault",
        "set_target", "setTarget",
        "_or",
    })

    @staticmethod
    def _all_json_fields() -> list[dict]:
        return [
            field
            for section in get_fields_json()["sections"]
            for field in section["fields"]
        ]

    @classmethod
    def _profile_fields(cls, profile_id: str) -> dict[str, dict]:
        return {
            field["key"]: field
            for field in cls._all_json_fields()
            if field_applies_to_profile(field, profile_id)
        }

    @staticmethod
    def _iter_condition_clauses(when) -> list[dict]:
        if isinstance(when, dict):
            return [when]
        if isinstance(when, list):
            return list(when)
        return []

    @staticmethod
    def _load_i18n_field_keys() -> dict[str, set[str]]:
        root = Path(__file__).resolve().parents[2] / "frontend" / "i18n"
        return {
            locale: set(json.loads((root / f"{locale}.json").read_text(encoding="utf-8"))["field"].keys())
            for locale in ("zh-CN", "en-US", "ja-JP")
        }

    def _assert_no_legacy_keys(self, node, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                self.assertNotIn(key, self.LEGACY_KEYS, f"Legacy key {key!r} found at {path}")
                self._assert_no_legacy_keys(value, f"{path}.{key}")
        elif isinstance(node, list):
            for index, item in enumerate(node):
                self._assert_no_legacy_keys(item, f"{path}[{index}]")

    def _assert_valid_condition(self, when, context: str) -> None:
        clauses = self._iter_condition_clauses(when)
        self.assertTrue(clauses, f"Empty condition in {context}")
        for clause in clauses:
            self.assertIsInstance(clause, dict, f"Condition clause must be dict in {context}")
            self.assertIsInstance(clause.get("key"), str, f"Condition missing key in {context}")
            self.assertTrue(
                any(op in clause for op in ("eq", "neq", "gt")),
                f"Condition missing operator in {context}: {clause}",
            )

    def test_fields_json_migrated_schema_has_zero_legacy_keys_and_valid_rule_shapes(self):
        i18n_fields = self._load_i18n_field_keys()

        all_fields = self._all_json_fields()
        self.assertTrue(all_fields)
        for field in all_fields:
            label = f"{field['key']}({field.get('profiles') or field.get('group') or 'shared'})"
            self._assert_no_legacy_keys(field, label)

            for idx, rule in enumerate(field.get("defaultRules", [])):
                ctx = f"{label}.defaultRules[{idx}]"
                self._assert_valid_condition(rule.get("when"), ctx)
                self.assertIn("value", rule, ctx)
                self.assertEqual(set(rule.keys()), {"when", "value"}, ctx)

            for idx, lock in enumerate(field.get("locks", [])):
                ctx = f"{label}.locks[{idx}]"
                self._assert_valid_condition(lock.get("when"), ctx)
                reason_key = lock.get("reasonKey")
                self.assertIsInstance(reason_key, str, ctx)
                self.assertTrue(reason_key.startswith("field."), ctx)
                short_key = reason_key.split(".", 1)[1]
                for locale, keys in i18n_fields.items():
                    self.assertIn(short_key, keys, f"{ctx} missing in {locale}: {reason_key}")
                self.assertTrue(set(lock.keys()).issubset({"when", "value", "reasonKey"}), ctx)

        # Pure readonly locks must not serialize a `value` key.
        sd_fields = self._profile_fields("anima-lora")
        for key in ("automagic_fused", "cache_latents", "cache_latents_to_disk",
                    "cache_text_encoder_outputs", "cache_text_encoder_outputs_to_disk",
                    "vae_disable_cache"):
            self.assertTrue(sd_fields[key].get("locks"), key)
            for lock in sd_fields[key]["locks"]:
                self.assertNotIn("value", lock, key)

        for profile_id in ("moss-image-lora", "krea2-lora"):
            frozen_fields = self._profile_fields(profile_id)
            for key in ("network_train_unet_only", "network_train_text_encoder_only"):
                self.assertTrue(frozen_fields[key].get("locks"), (profile_id, key))
                for lock in frozen_fields[key]["locks"]:
                    self.assertNotIn("value", lock, (profile_id, key))

        krea_fields = self._profile_fields("krea2-lora")
        for key in ("fp8_scaled", "convrot_int8", "bypass_mode", "dora_wd"):
            self.assertTrue(krea_fields[key].get("locks"), key)
            for lock in krea_fields[key]["locks"]:
                self.assertNotIn("value", lock, key)

    def test_fields_json_value_rules_form_dag_for_all_profiles(self):
        for profile_id in self.PROFILES:
            with self.subTest(profile=profile_id):
                fields = self._profile_fields(profile_id)
                graph: dict[str, set[str]] = {key: set() for key in fields}
                in_degree: dict[str, int] = {key: 0 for key in fields}

                for target_key, field in fields.items():
                    value_rules = [
                        *field.get("defaultRules", []),
                        *[lock for lock in field.get("locks", []) if "value" in lock],
                    ]
                    deps: set[str] = set()
                    for rule in value_rules:
                        for clause in self._iter_condition_clauses(rule["when"]):
                            deps.add(clause["key"])
                    self.assertNotIn(target_key, deps, f"Self-loop on {profile_id}.{target_key}")
                    for dep in deps:
                        self.assertIn(dep, fields, f"Unknown dependency {dep!r} in {profile_id}.{target_key}")
                        graph[dep].add(target_key)
                        in_degree[target_key] += 1

                queue = [key for key, deg in in_degree.items() if deg == 0]
                visited = 0
                while queue:
                    node = queue.pop()
                    visited += 1
                    for nxt in graph[node]:
                        in_degree[nxt] -= 1
                        if in_degree[nxt] == 0:
                            queue.append(nxt)
                remaining = [key for key, deg in in_degree.items() if deg > 0]
                self.assertEqual(visited, len(fields), f"Cycle in {profile_id} value rules: {remaining}")


if __name__ == "__main__":
    unittest.main()
