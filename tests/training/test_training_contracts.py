import json
from pathlib import Path
import unittest


from backend.training.config.validation import validate_training_config
from backend.training.config.adapter import adapt_config
from backend.training.config.optimizer_contracts import (
    ADAFACTOR_OPTIMIZER_TYPE,
    LORA_MUON_OPTIMIZER_TYPE,
    PRODIGY_LR_FACTOR,
    PRODIGY_OPTIMIZER_TYPE,
    PRODIGYPLUS_OPTIMIZER_TYPE,
)
from backend.training.fields.field_registry import field_applies_to_profile, get_fields_json
from backend.training.fields.optimizer_metadata import (
    SD_SCRIPTS_PROFILE,
    internal_scheduler_selectors,
)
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
    def _condition_values(clause: dict) -> set:
        values = set()
        if "eq" in clause:
            values.add(clause["eq"])
        for extra in clause.get("or", ()):
            values.add(extra)
        return values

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
        for locale, keys in i18n_fields.items():
            self.assertNotIn("krea_lr_scheduler_internalLocked", keys, locale)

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

    def test_fields_json_profile_specific_rule_contracts(self):
        anima_fields = self._profile_fields("anima-lora")
        moss_fields = self._profile_fields("moss-image-lora")
        krea_fields = self._profile_fields("krea2-lora")

        # 1. lr_scheduler defaultByGroup covers anima/moss_image/krea2; internal schedulers stay unified.
        sd_sched = anima_fields["lr_scheduler"]
        self.assertEqual(sd_sched["default"], "cosine_with_restarts")
        self.assertEqual(
            sd_sched["defaultByGroup"],
            {"anima": "constant", "moss_image": "constant", "krea2": "constant"},
        )
        self.assertEqual(
            sd_sched["defaultRules"],
            [{"when": {"key": "optimizer_type", "eq": PRODIGY_OPTIMIZER_TYPE}, "value": "cosine"}],
        )
        sd_internal_lock = sd_sched["locks"][0]
        self.assertEqual(sd_internal_lock["value"], "constant")
        self.assertEqual(
            self._condition_values(sd_internal_lock["when"]),
            set(internal_scheduler_selectors(SD_SCRIPTS_PROFILE)),
        )

        # 2. text_encoder_lr lock order: Krea 2 and MOSS freeze locks must precede Prodigy lock.
        te_locks = moss_fields["text_encoder_lr"]["locks"]
        self.assertGreaterEqual(len(te_locks), 3)
        self.assertEqual(
            te_locks[0],
            {
                "when": {"key": "model_train_type", "eq": "krea2-lora"},
                "value": "",
                "reasonKey": "field.kreaTextEncoderFrozen",
            },
        )
        self.assertEqual(
            te_locks[1],
            {
                "when": {"key": "model_train_type", "eq": "moss-image-lora"},
                "value": "",
                "reasonKey": "field.mossTextEncoderFrozen",
            },
        )
        self.assertEqual(te_locks[2]["value"], PRODIGY_LR_FACTOR)
        self.assertEqual(
            self._condition_values(te_locks[2]["when"]),
            {PRODIGY_OPTIMIZER_TYPE, PRODIGYPLUS_OPTIMIZER_TYPE},
        )
        self.assertEqual(te_locks[2]["reasonKey"], "field.text_encoder_lr_prodigyLocked")

        # 3. Krea 2 unified quantization mutual exclusion and LyCORIS bypass/DoRA pure readonly locks.
        self.assertEqual(
            krea_fields["fp8_scaled"]["locks"],
            [
                {
                    "when": {"key": "convrot_int8", "eq": True},
                    "reasonKey": "field.kreaQuantMutuallyExclusive",
                }
            ],
        )
        self.assertIn(
            {
                "when": [
                    {"key": "model_train_type", "eq": "krea2-lora"},
                    {"key": "fp8_scaled", "eq": True},
                ],
                "reasonKey": "field.kreaQuantMutuallyExclusive",
            },
            krea_fields["convrot_int8"]["locks"],
        )
        for quant_key in ("fp8_scaled", "convrot_int8"):
            self.assertIn(
                {
                    "when": [
                        {"key": "model_train_type", "eq": "krea2-lora"},
                        {"key": "network_module", "eq": "lycoris.kohya"},
                        {"key": quant_key, "eq": True},
                    ],
                    "reasonKey": "field.kreaQuantLycorisLocked",
                },
                krea_fields["bypass_mode"]["locks"],
            )
            self.assertIn(
                {
                    "when": [
                        {"key": "model_train_type", "eq": "krea2-lora"},
                        {"key": quant_key, "eq": True},
                    ],
                    "reasonKey": "field.kreaQuantLycorisLocked",
                },
                krea_fields["dora_wd"]["locks"],
            )

        # 3b. Krea 2 LoRA-Muon max_grad_norm soft default = 0 is preserved alongside anima-lora.
        krea_mgn = krea_fields["max_grad_norm"]
        self.assertTrue(
            any(
                rule.get("value") == 0
                and any(c.get("key") == "optimizer_type" and LORA_MUON_OPTIMIZER_TYPE in self._condition_values(c)
                        for c in self._iter_condition_clauses(rule["when"]))
                and any(c.get("key") == "model_train_type" and "krea2-lora" in self._condition_values(c)
                        for c in self._iter_condition_clauses(rule["when"]))
                for rule in krea_mgn["defaultRules"]
            ),
            krea_mgn["defaultRules"],
        )

        # 4. Krea 2 timestep_sampling additions, doc anchors, and preserve_distribution_shape visibility.
        krea_ts_values = {opt["v"] for opt in krea_fields["timestep_sampling"]["options"]}
        self.assertTrue({"krea2_shift", "logsnr"}.issubset(krea_ts_values))
        self.assertEqual(krea_fields["timestep_sampling"]["defaultByGroup"]["krea2"], "krea2_shift")
        for key in ("min_timestep", "max_timestep"):
            self.assertEqual(
                krea_fields[key].get("docAnchorByProfile"),
                {"sdxl-lora": "sdxl-range", "krea2-lora": "krea-range"},
                key,
            )
        self.assertEqual(krea_fields["preserve_distribution_shape"].get("docSlug"), "timesteps")
        self.assertEqual(krea_fields["preserve_distribution_shape"].get("docAnchor"), "krea-range")
        self.assertEqual(
            krea_fields["preserve_distribution_shape"]["showIfAny"],
            [[{"key": "min_timestep", "neq": ""}], [{"key": "max_timestep", "neq": ""}]],
        )

        # 5. Krea 2 profile-specific numeric bounds.
        self.assertEqual(krea_fields["blocks_to_swap"]["constraintsByGroup"]["krea2"], {"max": 26})
        self.assertEqual(krea_fields["gradient_checkpointing_skip_blocks"]["constraintsByGroup"]["krea2"], {"max": 28})
        self.assertEqual(krea_fields["bucket_reso_steps"]["constraintsByGroup"]["krea2"], {"min": 16, "step": 16})

        # 6. split_attn and persistent_data_loader_workers are value-bearing locks across profiles.
        self.assertNotIn("defaultRules", anima_fields["split_attn"])
        self.assertEqual(
            anima_fields["split_attn"]["locks"],
            [
                {
                    "when": {"key": "attn_mode", "eq": "xformers"},
                    "value": True,
                    "reasonKey": "field.split_attnXformersLocked",
                }
            ],
        )
        for profile_id in self.PROFILES:
            p_fields = self._profile_fields(profile_id)
            self.assertEqual(
                p_fields["persistent_data_loader_workers"]["locks"],
                [
                    {
                        "when": {"key": "max_data_loader_n_workers", "eq": 0},
                        "value": False,
                        "reasonKey": "field.persistent_data_loader_workersLocked",
                    }
                ],
                profile_id,
            )


if __name__ == "__main__":
    unittest.main()
