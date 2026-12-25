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
    KREA2_PROFILE,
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
            self.assertIn("krea_bypass_modeDropoutLocked", keys, locale)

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

        moss_fields = self._profile_fields("moss-image-lora")
        for key in ("network_train_unet_only", "network_train_text_encoder_only"):
            self.assertTrue(moss_fields[key].get("locks"), key)
            for lock in moss_fields[key]["locks"]:
                self.assertNotIn("value", lock, key)

        krea_fields = self._profile_fields("krea2-lora")
        for key in ("automagic_fused", "blocks_to_swap", "fp8_base", "turbo_dit", "convrot_int8", "turbo_lora"):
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

        # 1. lr_scheduler defaultByGroup replaces anima-lora auto rule; internal schedulers stay unified.
        sd_sched = anima_fields["lr_scheduler"]
        self.assertEqual(sd_sched["default"], "cosine_with_restarts")
        self.assertEqual(sd_sched["defaultByGroup"], {"anima": "constant", "moss_image": "constant"})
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

        # 2. MOSS text_encoder_lr lock order: MOSS freeze must precede Prodigy lock.
        te_locks = moss_fields["text_encoder_lr"]["locks"]
        self.assertGreaterEqual(len(te_locks), 2)
        self.assertEqual(
            te_locks[0],
            {
                "when": {"key": "model_train_type", "eq": "moss-image-lora"},
                "value": "",
                "reasonKey": "field.mossTextEncoderFrozen",
            },
        )
        self.assertEqual(te_locks[1]["value"], PRODIGY_LR_FACTOR)
        self.assertEqual(
            self._condition_values(te_locks[1]["when"]),
            {PRODIGY_OPTIMIZER_TYPE, PRODIGYPLUS_OPTIMIZER_TYPE},
        )
        self.assertEqual(te_locks[1]["reasonKey"], "field.text_encoder_lr_prodigyLocked")

        # 3. Krea 2 LoRA-Muon max_grad_norm soft default preserved via anima-lora -> krea2-lora translation.
        krea_mgn = krea_fields["max_grad_norm"]
        self.assertIn(
            {
                "when": [
                    {"key": "optimizer_type", "eq": LORA_MUON_OPTIMIZER_TYPE},
                    {"key": "model_train_type", "eq": "krea2-lora"},
                ],
                "value": 0,
            },
            krea_mgn["defaultRules"],
        )
        self.assertIn(
            {"when": {"key": "optimizer_type", "eq": "prodigyopt.Prodigy"}, "value": 0},
            krea_mgn["defaultRules"],
        )

        # 4. Krea 2 bypass_mode lock order and lycoris.kohya guards.
        self.assertEqual(
            krea_fields["bypass_mode"]["locks"],
            [
                {
                    "when": [
                        {"key": "network_module", "eq": "lycoris.kohya"},
                        {"key": "fp8_base", "eq": True},
                    ],
                    "value": True,
                    "reasonKey": "field.krea_bypass_modeHint",
                },
                {
                    "when": [
                        {"key": "network_module", "eq": "lycoris.kohya"},
                        {"key": "convrot_int8", "eq": True},
                    ],
                    "value": True,
                    "reasonKey": "field.krea_bypass_modeHint",
                },
                {
                    "when": [
                        {"key": "network_module", "eq": "lycoris.kohya"},
                        {"key": "dora_wd", "eq": True},
                    ],
                    "value": False,
                    "reasonKey": "field.krea_bypass_modeHint",
                },
                {
                    "when": [
                        {"key": "network_module", "eq": "lycoris.kohya"},
                        {"key": "lycoris_algo", "eq": "lora"},
                        {"key": "dropout", "gt": 0},
                    ],
                    "value": True,
                    "reasonKey": "field.krea_bypass_modeDropoutLocked",
                },
            ],
        )

        # 5. Krea 2 lr_warmup_steps has constant -> 0 lock plus internal scheduler selectors.
        krea_warmup_locks = krea_fields["lr_warmup_steps"]["locks"]
        self.assertEqual(
            krea_warmup_locks[0],
            {
                "when": {"key": "lr_scheduler", "eq": "constant"},
                "value": 0,
                "reasonKey": "field.lr_warmup_steps_internalLocked",
            },
        )
        self.assertIn(
            {
                "when": {"key": "lr_scheduler", "eq": "piecewise_constant"},
                "value": 0,
                "reasonKey": "field.lr_warmup_steps_internalLocked",
            },
            krea_warmup_locks,
        )
        krea_internal_lock = next(
            lock for lock in krea_warmup_locks
            if isinstance(lock["when"], dict) and lock["when"].get("key") == "optimizer_type"
        )
        self.assertEqual(krea_internal_lock["value"], 0)
        self.assertEqual(
            self._condition_values(krea_internal_lock["when"]),
            set(internal_scheduler_selectors(KREA2_PROFILE)),
        )
        self.assertIn(
            {
                "when": [
                    {"key": "optimizer_type", "eq": ADAFACTOR_OPTIMIZER_TYPE},
                    {"key": "krea_adafactor_relative_step", "eq": True},
                ],
                "value": 0,
                "reasonKey": "field.lr_warmup_steps_internalLocked",
            },
            krea_warmup_locks,
        )

        # 6. split_attn and persistent_data_loader_workers are value-bearing locks.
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

    def test_krea2_optimizer_field_declares_legacy_values_and_aliases_from_single_source(self):
        from backend.training.config.krea2_options import (
            CURATED_OPTIMIZERS,
            HIDDEN_LEGACY_OPTIMIZERS,
            LEGACY_OPTIMIZER_ALIASES,
            VISIBLE_OPTIMIZERS,
        )

        krea_opt = self._profile_fields("krea2-lora")["optimizer_type"]
        visible = {
            opt["v"]
            for group in krea_opt.get("groups", [])
            for opt in group.get("options", [])
        }
        legacy = set(krea_opt.get("legacyValues", []))
        self.assertEqual(visible, set(VISIBLE_OPTIMIZERS))
        self.assertEqual(legacy, set(HIDDEN_LEGACY_OPTIMIZERS))
        self.assertTrue(visible.isdisjoint(legacy))
        self.assertEqual(visible | legacy, set(CURATED_OPTIMIZERS))
        self.assertEqual(krea_opt.get("valueAliases"), dict(LEGACY_OPTIMIZER_ALIASES))

    def test_krea2_native_import_normalizes_legacy_aliases_and_adafactor_scheduler(self):
        from backend.training.config.config_import import import_native_training_form
        from backend.training.config.musubi_krea2 import extract_krea2_optimizer_form

        # Without optimizer_args, legacy aliases still normalize and hidden legacy torch optimizers survive.
        self.assertEqual(
            extract_krea2_optimizer_form({"optimizer_type": "AdamW8bit"})["optimizer_type"],
            "adamw8bit",
        )
        self.assertEqual(
            extract_krea2_optimizer_form({"optimizer_type": "Prodigy"})["optimizer_type"],
            "prodigyopt.Prodigy",
        )
        self.assertEqual(
            extract_krea2_optimizer_form({"optimizer_type": "CAME"})["optimizer_type"],
            "pytorch_optimizer.CAME",
        )
        for hidden in ("torch.optim.Adam", "torch.optim.RAdam", "torch.optim.NAdam", "torch.optim.SGD"):
            self.assertEqual(
                extract_krea2_optimizer_form({"optimizer_type": hidden})["optimizer_type"],
                hidden,
            )
        # Missing or non-string optimizer_type is safely ignored.
        self.assertEqual(extract_krea2_optimizer_form({}), {})
        self.assertEqual(extract_krea2_optimizer_form({"optimizer_type": None}), {"optimizer_type": None})
        self.assertEqual(extract_krea2_optimizer_form({"optimizer_type": 123}), {"optimizer_type": 123})

        # Native TOML with omitted optimizer_args defaults AdaFactor relative_step=True before normalizing lr_scheduler.
        ada_default = import_native_training_form(
            {"optimizer_type": "adafactor", "lr_scheduler": "adafactor"},
            profile_id="krea2-lora",
        )
        self.assertEqual(ada_default["optimizer_type"], "AdaFactor")
        self.assertIs(ada_default["krea_adafactor_relative_step"], True)
        self.assertEqual(ada_default["lr_scheduler"], "constant")

        # Explicit relative_step=False or non-AdaFactor must NOT normalize lr_scheduler="adafactor".
        ada_fixed = import_native_training_form(
            {
                "optimizer_type": "AdaFactor",
                "optimizer_args": ["relative_step=False"],
                "lr_scheduler": "adafactor",
            },
            profile_id="krea2-lora",
        )
        self.assertIs(ada_fixed["krea_adafactor_relative_step"], False)
        self.assertEqual(ada_fixed["lr_scheduler"], "adafactor")

        non_ada = import_native_training_form(
            {"optimizer_type": "AdamW8bit", "lr_scheduler": "adafactor"},
            profile_id="krea2-lora",
        )
        self.assertEqual(non_ada["optimizer_type"], "adamw8bit")
        self.assertEqual(non_ada["lr_scheduler"], "adafactor")


if __name__ == "__main__":
    unittest.main()
