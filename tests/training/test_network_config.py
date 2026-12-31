import copy
import unittest

from backend.training.config.adapter import adapt_config
from backend.training.config.config_import import import_native_training_form
from backend.training.config.network_config import extract_network_form, validate_network_preset
from backend.training.config.training_config import TrainingConfigError
from backend.training.config.validation import validate_training_config
from backend.training.shape_preview import ShapePreviewError, inspect_network


class NetworkConfigTests(unittest.TestCase):
    def test_import_preserves_precedence_types_and_unknown_arguments(self):
        original = {
            "model_train_type": "anima-lora", "network_module": "lycoris.kohya", "lokr_factor": 4,
            "network_args": ["algo=lokr", "factor=8", "rank_dropout=0.1", "rank_dropout=0.2",
                             "use_tucker=True", "custom=a=b", "unrecognized", "preset=attn-mlp"],
            "network_args_custom": "custom=explicit\nrank_dropout=0.3\nfactor=16",
        }
        snapshot = copy.deepcopy(original)
        form = extract_network_form(original)
        self.assertEqual(original, snapshot)
        self.assertEqual(form["lokr_factor"], 4)
        self.assertEqual(form["rank_dropout"], 0.3)
        self.assertIs(form["use_tucker"], True)
        self.assertEqual(form["network_args_custom"], "custom=a=b\nunrecognized\ncustom=explicit")
        self.assertNotIn("network_args", form)
        config, _ = adapt_config(form)
        args = dict(item.split("=", 1) for item in config["network_args"])
        self.assertEqual(args["factor"], "4")
        self.assertEqual(args["custom"], "explicit")


    def test_empty_target_presets_are_rejected_at_launch_in_all_argument_forms(self):
        for preset in ("attn-only", "unet-convblock-only"):
            for setting in ({"lycoris_preset": preset}, {"network_args": [f"preset={preset}"]},
                            {"network_args_custom": f"preset={preset}"}):
                form = {"model_train_type": "anima-lora", "network_module": "lycoris.kohya", **setting}
                with self.subTest(preset=preset, setting=setting):
                    with self.assertRaisesRegex(ValueError, preset):
                        adapt_config(form)
                    with self.assertRaisesRegex(ValueError, preset):
                        validate_network_preset(form)
                    # An explicit valid control still has priority over advanced arguments.
                    adapt_config({**form, "lycoris_preset": "full"})
                    adapt_config({**form, "model_train_type": "sdxl-lora"})
            errors = validate_training_config({"model_train_type": "anima-lora", "lycoris_preset": preset})
            self.assertTrue(any("lycoris_preset" in error for error in errors))

    def test_import_and_krea2_shape_preview_emit_structured_error_codes(self):
        with self.assertRaises(TrainingConfigError) as profile_ctx:
            import_native_training_form({"model_train_type": "retired-profile"})
        self.assertEqual(profile_ctx.exception.code, "configUnknownProfile")
        self.assertEqual(profile_ctx.exception.params, {"profile": "retired-profile"})

        with self.assertRaises(TrainingConfigError) as args_ctx:
            extract_network_form({"model_train_type": "anima-lora", "network_args": 1})
        self.assertEqual(args_ctx.exception.code, "configNetworkArgsMustBeList")

        with self.assertRaises(ShapePreviewError) as preview_ctx:
            inspect_network({"model_train_type": "krea2-lora", "module_dropout": 2})
        self.assertEqual(preview_ctx.exception.code, "shapePreviewInvalidKrea2Network")
        self.assertEqual(preview_ctx.exception.params, {"fields": "module_dropout"})

    def test_train_mlp_field_order_adaptation_and_real_network_effect(self):
        from backend.training.fields.field_registry import (
            ANIMA_MLP_EXCLUDE_PATTERN,
            LYCORIS_ANIMA_MLP_EXCLUDE,
            MOSS_MLP_EXCLUDE_PATTERN,
            get_fields_json,
        )

        network_fields = next(s["fields"] for s in get_fields_json()["sections"] if s["key"] == "network")
        keys = [field["key"] for field in network_fields]
        self.assertLess(keys.index("train_mlp"), keys.index("train_adaln"))
        mlp_field = next(field for field in network_fields if field["key"] == "train_mlp")
        self.assertIs(mlp_field["default"], True)

        # Default (enabled or omitted): no exclude_patterns injected, train_mlp never leaks to TOML.
        adapted_default, _ = adapt_config({
            "model_train_type": "anima-lora", "network_module": "networks.lora_anima",
        })
        self.assertNotIn("train_mlp", adapted_default)
        self.assertFalse(any(a.startswith("exclude_patterns=") for a in adapted_default.get("network_args", [])))

        # Disabled on Anima native: merges with custom exclude_patterns and coexists with train_adaln.
        adapted_anima, _ = adapt_config({
            "model_train_type": "anima-lora",
            "network_module": "networks.lora_anima",
            "train_mlp": False,
            "train_adaln": True,
            "network_args_custom": r"exclude_patterns=['^custom\\.layer$']",
        })
        self.assertNotIn("train_mlp", adapted_anima)
        args = dict(item.split("=", 1) for item in adapted_anima["network_args"])
        self.assertEqual(args["exclude_patterns"], repr(["^custom\\.layer$", ANIMA_MLP_EXCLUDE_PATTERN]))
        self.assertIn("include_patterns", args)

        # Real constructor verification via shape_preview (FakeTensorMode):
        # Anima native LoRA: removes blocks.*.mlp.*, keeps attention, adaln_modulation_mlp, and llm_adapter mlp.
        base_preview = inspect_network({
            "model_train_type": "anima-lora", "network_module": "networks.lora_anima",
            "network_dim": 16, "network_alpha": 16, "network_train_unet_only": True,
            "train_mlp": True, "train_adaln": True, "train_llm_adapter": True, "save_precision": "bf16",
        })
        no_mlp_preview = inspect_network({
            "model_train_type": "anima-lora", "network_module": "networks.lora_anima",
            "network_dim": 16, "network_alpha": 16, "network_train_unet_only": True,
            "train_mlp": False, "train_adaln": True, "train_llm_adapter": True, "save_precision": "bf16",
        })
        base_names = {g["name"] for g in base_preview["groups"]}
        no_mlp_names = {g["name"] for g in no_mlp_preview["groups"]}
        self.assertTrue(any(name.startswith("blocks.*.mlp.") for name in base_names))
        self.assertFalse(any(name.startswith("blocks.*.mlp.") for name in no_mlp_names))
        self.assertTrue(any("adaln_modulation_mlp" in name for name in no_mlp_names))
        self.assertTrue(any("llm_adapter." in name and ".mlp." in name for name in no_mlp_names))
        self.assertTrue(any("blocks.*.self_attn." in name for name in no_mlp_names))
        self.assertLess(no_mlp_preview["estimatedBytes"], base_preview["estimatedBytes"])

        # Anima LyCORIS: writes preset exclude_name and really excludes blocks.*.mlp.* in LyCORIS constructor.
        lyco_base = inspect_network({
            "model_train_type": "anima-lora", "network_module": "lycoris.kohya", "lycoris_algo": "lora",
            "lycoris_preset": "attn-mlp", "lycoris_anima_sd_default": True, "lycoris_anima_train_adaln": True,
            "network_dim": 16, "network_alpha": 16, "network_train_unet_only": True,
            "train_mlp": True, "save_precision": "bf16",
        })
        lyco_no_mlp = inspect_network({
            "model_train_type": "anima-lora", "network_module": "lycoris.kohya", "lycoris_algo": "lora",
            "lycoris_preset": "attn-mlp", "lycoris_anima_sd_default": True, "lycoris_anima_train_adaln": True,
            "network_dim": 16, "network_alpha": 16, "network_train_unet_only": True,
            "train_mlp": False, "save_precision": "bf16",
        })
        self.assertTrue(any(g["name"].startswith("blocks.*.mlp.") for g in lyco_base["groups"]))
        self.assertFalse(any(g["name"].startswith("blocks.*.mlp.") for g in lyco_no_mlp["groups"]))
        self.assertTrue(any("adaln_modulation_mlp" in g["name"] for g in lyco_no_mlp["groups"]))
        self.assertLess(lyco_no_mlp["estimatedBytes"], lyco_base["estimatedBytes"])

        adapted_lyco, _ = adapt_config({
            "model_train_type": "anima-lora", "network_module": "lycoris.kohya",
            "lycoris_preset": "full", "train_mlp": False,
        })
        lyco_args = dict(item.split("=", 1) for item in adapted_lyco["network_args"])
        with open(lyco_args["preset"], encoding="utf-8") as handle:
            preset_text = handle.read()
        self.assertIn(LYCORIS_ANIMA_MLP_EXCLUDE.replace("\\", "\\\\"), preset_text)

        # MOSS-Image native: excludes layers.*.proj.ffn_* while keeping layers.*.proj.{q,k,v,o}.
        adapted_moss, _ = adapt_config({
            "model_train_type": "moss-image-lora", "network_module": "networks.lora_generic", "train_mlp": False,
        })
        moss_args = dict(item.split("=", 1) for item in adapted_moss["network_args"])
        self.assertEqual(moss_args["exclude_patterns"], repr([MOSS_MLP_EXCLUDE_PATTERN]))
        moss_base = inspect_network({
            "model_train_type": "moss-image-lora", "network_module": "networks.lora_generic",
            "network_dim": 16, "network_alpha": 1, "network_train_unet_only": True,
            "train_mlp": True, "save_precision": "bf16",
        })
        moss_no_mlp = inspect_network({
            "model_train_type": "moss-image-lora", "network_module": "networks.lora_generic",
            "network_dim": 16, "network_alpha": 1, "network_train_unet_only": True,
            "train_mlp": False, "save_precision": "bf16",
        })
        self.assertTrue(any(".proj.ffn_" in g["name"] for g in moss_base["groups"]))
        self.assertFalse(any(".proj.ffn_" in g["name"] for g in moss_no_mlp["groups"]))
        self.assertTrue(any(g["name"] == "layers.*.proj.q" for g in moss_no_mlp["groups"]))
        self.assertLess(moss_no_mlp["estimatedBytes"], moss_base["estimatedBytes"])

    def test_validation_contract_parity_cases(self):
        # SDXL & Krea 2 reject min_timestep >= max_timestep; empty or strictly smaller values are allowed.
        for profile in ("sdxl-lora", "krea2-lora"):
            for bad_ts in (
                {"min_timestep": 600, "max_timestep": 500},
                {"min_timestep": 500, "max_timestep": 500},
            ):
                self.assertTrue(any(
                    "min_timestep" in e for e in validate_training_config({"model_train_type": profile, **bad_ts})
                ), (profile, bad_ts))
            for valid_ts in (
                {"min_timestep": "", "max_timestep": 500},
                {"min_timestep": 200, "max_timestep": 600},
            ):
                self.assertFalse(any(
                    "min_timestep" in e for e in validate_training_config({"model_train_type": profile, **valid_ts})
                ), (profile, valid_ts))

        # Both native networks.lokr and lycoris.kohya(lokr) reject bool/non-finite/decimal/0/<-1, allow -1/8/""/None/omitted.
        from backend.training.config.option_contracts import validate_lokr_factor
        for bad in (True, False, float("nan"), float("inf"), 1.5, "1.5", 0, -2):
            self.assertIsNotNone(validate_lokr_factor(bad)[1], bad)
        for ok_val in (-1, 1, 8, "4", "", None):
            self.assertIsNone(validate_lokr_factor(ok_val)[1], ok_val)
        for mod_cfg in (
            {"network_module": "networks.lokr"},
            {"network_module": "lycoris.kohya", "lycoris_algo": "lokr"},
        ):
            for bad in (0, -2, "1.5", True):
                errs = validate_training_config({"model_train_type": "sdxl-lora", **mod_cfg, "lokr_factor": bad})
                self.assertTrue(any("lokr_factor" in e for e in errs), (mod_cfg, bad, errs))
            for ok_val in (-1, 8, "", None):
                errs = validate_training_config({"model_train_type": "sdxl-lora", **mod_cfg, "lokr_factor": ok_val})
                self.assertFalse(any("lokr_factor" in e for e in errs), (mod_cfg, ok_val, errs))
            errs = validate_training_config({"model_train_type": "sdxl-lora", **mod_cfg})
            self.assertFalse(any("lokr_factor" in e for e in errs), (mod_cfg, "omitted", errs))
        krea_empty_factor = {
            "model_train_type": "krea2-lora",
            "network_module": "lycoris.kohya",
            "lycoris_algo": "lokr",
            "lycoris_preset": "full",
            "lokr_factor": "",
        }
        self.assertFalse(any("lokr_factor" in e for e in validate_training_config(dict(krea_empty_factor))))
        krea_adapted, _ = adapt_config(dict(krea_empty_factor))
        self.assertIn("algo=lokr", krea_adapted["network_args"])
        self.assertFalse(any(item.startswith("preset=") for item in krea_adapted["network_args"]))
        self.assertFalse(any(item.startswith("factor=") for item in krea_adapted["network_args"]))

        # Resolution step: 16 for Anima/MOSS, 32 for SDXL.
        self.assertTrue(any("resolution" in e for e in validate_training_config({
            "model_train_type": "anima-lora", "resolution": "1000,1024",
        })))
        self.assertFalse(any("resolution" in e for e in validate_training_config({
            "model_train_type": "moss-image-lora", "resolution": "1008,1024",
        })))
        self.assertTrue(any("resolution" in e for e in validate_training_config({
            "model_train_type": "sdxl-lora", "resolution": "1008,1024",
        })))

        # base_weights_multiplier: reject non-numeric/non-finite/bool and misaligned counts.
        for bad_mult in ("abc", "0.5, nan", [0.5, float("inf")], [True], "0.5"):
            errs = validate_training_config({
                "model_train_type": "sdxl-lora",
                "base_weights": ["a.safetensors", "b.safetensors"],
                "base_weights_multiplier": bad_mult,
            })
            self.assertTrue(any("base_weights_multiplier" in e for e in errs), (bad_mult, errs))
        adapted_list, _ = adapt_config({
            "model_train_type": "sdxl-lora",
            "base_weights": ["a.safetensors", "b.safetensors"],
            "base_weights_multiplier": [0.5, 1.0],
        })
        self.assertEqual(adapted_list["base_weights_multiplier"], [0.5, 1.0])
        self.assertFalse(any("base_weights_multiplier" in e for e in validate_training_config({
            "model_train_type": "sdxl-lora", "base_weights": "a.safetensors,b.safetensors", "base_weights_multiplier": "0.5,0.8",
        })))

        # MOSS ignores hidden loraplus_text_encoder_lr_ratio.
        moss_errs = validate_training_config({
            "model_train_type": "moss-image-lora",
            "network_module": "networks.lora_generic",
            "enable_loraplus": True,
            "loraplus_text_encoder_lr_ratio": 4,
        })
        self.assertTrue(any("enable_loraplus" in e for e in moss_errs), moss_errs)
        moss_adapted, _ = adapt_config({
            "model_train_type": "moss-image-lora",
            "network_module": "networks.lora_generic",
            "enable_loraplus": True,
            "loraplus_lr_ratio": 2,
            "loraplus_text_encoder_lr_ratio": 4,
        })
        self.assertNotIn("loraplus_text_encoder_lr_ratio=4", moss_adapted.get("network_args", []))

        # enable_loraplus requires a ratio on applicable modules only.
        self.assertTrue(any("enable_loraplus" in e for e in validate_training_config({
            "model_train_type": "anima-lora", "network_module": "networks.lora_anima", "enable_loraplus": True,
        })))
        self.assertFalse(any("enable_loraplus" in e for e in validate_training_config({
            "model_train_type": "anima-lora", "network_module": "networks.lora_anima",
            "enable_loraplus": True, "loraplus_lr_ratio": 4,
        })))
        self.assertFalse(any("enable_loraplus" in e for e in validate_training_config({
            "model_train_type": "anima-lora", "network_module": "lycoris.kohya",
            "lycoris_algo": "loha", "enable_loraplus": True,
        })))
        self.assertTrue(any("enable_loraplus" in e for e in validate_training_config({
            "model_train_type": "anima-lora", "network_module": "lycoris.kohya",
            "lycoris_algo": "lora", "enable_loraplus": True,
        })))


if __name__ == "__main__":
    unittest.main()
