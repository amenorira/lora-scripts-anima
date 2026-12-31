"""Krea 2 (ameCORE) network config, target selection, YAML round-trip, and shape preview tests."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

import toml

from backend.server.routes import training as routes
from backend.training.config.adapter import adapt_config
from backend.training.config.krea2 import (
    LYCORIS_NETWORK_MODULE,
    NATIVE_NETWORK_MODULE,
    krea2_linear_target_names,
    selected_krea2_targets,
)
from backend.training.config.training_config import (
    build_training_config,
    dump_training_config,
    extract_training_form,
    parse_training_config_text,
)
from backend.training.config.validation import validate_training_config
from backend.training.shape_preview import inspect_network
from tests.training.test_multi_core_krea2 import krea2_config


class Krea2NetworkConfigTests(unittest.TestCase):
    def test_target_modes_counts_and_regex_preservation(self):
        self.assertEqual(len(krea2_linear_target_names()), 264)
        self.assertEqual(len(selected_krea2_targets({"krea_target_mode": "all"})), 264)
        self.assertEqual(len(selected_krea2_targets({"krea_target_mode": "blocks"})), 224)
        self.assertEqual(len(selected_krea2_targets({"krea_target_mode": "attention"})), 140)
        custom = selected_krea2_targets({
            "krea_target_mode": "custom",
            "krea_target_include": r"blocks\.0\..*" + "\nfirst",
            "krea_target_exclude": r".*\.mlp\..*",
        })
        self.assertEqual(len(custom), 6)  # blocks.0.attn.{wq,wk,wv,wo,gate} + first

    def test_serialization_and_portable_yaml_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = krea2_config(root)
            config.update(
                network_module=LYCORIS_NETWORK_MODULE,
                lycoris_algo="lokr",
                lokr_factor=8,
                full_matrix=True,
                use_scalar=True,
                rs_lora=True,
                module_dropout=0.1,
                krea_target_mode="custom",
                krea_target_include=r"blocks\.0\..*" + "\nfirst",
                krea_target_exclude=r".*\.mlp\..*",
                fp8_scaled=True,
            )
            self.assertEqual(validate_training_config(dict(config)), [])
            native, _ = adapt_config(dict(config))
            arguments = dict(item.split("=", 1) for item in native["network_args"])
            self.assertEqual(native["network_module"], LYCORIS_NETWORK_MODULE)
            self.assertEqual(arguments["algo"], "lokr")
            self.assertEqual(arguments["factor"], "8")
            self.assertEqual(arguments["full_matrix"], "true")
            self.assertEqual(arguments["module_dropout"], "0.1")
            # Quantization forces bypass_mode=true for LyCORIS and never emits sd-scripts preset=
            self.assertEqual(arguments["bypass_mode"], "true")
            self.assertNotIn("preset", arguments)
            # Regex backslashes must survive adapter untouched (not converted to '/')
            self.assertEqual(native["krea_target_include"], r"blocks\.0\..*" + "\nfirst")
            self.assertEqual(native["krea_target_exclude"], r".*\.mlp\..*")
            self.assertEqual(toml.loads(toml.dumps(native)), native)

            document = build_training_config(config, profile_id="krea2-lora")
            restored = extract_training_form(parse_training_config_text(dump_training_config(document)))
            response = asyncio.run(routes.parse_training_toml(
                routes.TrainingTomlParseRequest(content=dump_training_config(document))
            )).model_dump()
            self.assertEqual(response["status"], "success", response)
            self.assertEqual(response["data"]["data"], restored)
            merged_restored = {**krea2_config(root), **restored}
            self.assertEqual(validate_training_config(dict(merged_restored)), [])
            self.assertEqual(adapt_config(dict(merged_restored))[0], native)

    def test_shape_preview_matches_krea2_native_and_lycoris_target_modes(self):
        native_all = inspect_network({
            "model_train_type": "krea2-lora",
            "network_module": NATIVE_NETWORK_MODULE,
            "network_dim": 16,
            "network_alpha": 16,
            "krea_target_mode": "all",
            "save_precision": "bf16",
        })
        native_blocks = inspect_network({
            "model_train_type": "krea2-lora",
            "network_module": NATIVE_NETWORK_MODULE,
            "network_dim": 16,
            "network_alpha": 16,
            "krea_target_mode": "blocks",
            "save_precision": "bf16",
        })
        native_attn = inspect_network({
            "model_train_type": "krea2-lora",
            "network_module": NATIVE_NETWORK_MODULE,
            "network_dim": 16,
            "network_alpha": 16,
            "krea_target_mode": "attention",
            "save_precision": "bf16",
        })
        lyco_custom = inspect_network({
            "model_train_type": "krea2-lora",
            "network_module": LYCORIS_NETWORK_MODULE,
            "lycoris_algo": "lokr",
            "lokr_factor": 8,
            "network_dim": 16,
            "network_alpha": 16,
            "krea_target_mode": "custom",
            "krea_target_include": r"blocks\.0\..*" + "\nfirst",
            "krea_target_exclude": r".*\.mlp\..*",
            "save_precision": "bf16",
        })
        self.assertEqual(native_all["moduleCount"], 264)
        self.assertEqual(native_blocks["moduleCount"], 224)
        self.assertEqual(native_attn["moduleCount"], 140)
        self.assertEqual(lyco_custom["moduleCount"], 6)
        self.assertGreater(native_all["estimatedBytes"], native_blocks["estimatedBytes"])
        self.assertGreater(native_blocks["estimatedBytes"], native_attn["estimatedBytes"])

    def test_invalid_and_ineffective_settings_fail_before_launch(self):
        cases = [
            ({"network_module": "networks.lokr"}, "network_module"),
            ({"network_module": "networks.lora_anima"}, "amecore.lora_krea2"),
            ({"lycoris_algo": "unknown"}, "lycoris_algo"),
            ({"lokr_factor": 0}, "lokr_factor"),
            ({"lokr_factor": 1.5}, "lokr_factor"),
            ({"krea_target_mode": "custom", "krea_target_include": "["}, "regex"),
            ({"krea_target_mode": "custom", "krea_target_include": "no-such-layer"}, "no Krea 2"),
            ({"krea_target_mode": "custom", "krea_target_exclude": ".*"}, "no Krea 2"),
            ({"fp8_scaled": True, "convrot_int8": True}, "mutually exclusive"),
            ({"fp8_scaled": True, "dora_wd": True}, "DoRA"),
            ({"convrot_int8": True, "dora_wd": True}, "DoRA"),
            ({"fp8_base": True, "fp8_scaled": False}, "fp8_scaled"),
            ({"network_train_unet_only": False}, "Qwen3-VL"),
            ({"module_dropout": 2}, "module_dropout"),
        ]
        for changes, message in cases:
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as tmp:
                config = krea2_config(Path(tmp))
                config.update(network_module=LYCORIS_NETWORK_MODULE, lycoris_algo="lokr")
                config.update(changes)
                errors = validate_training_config(dict(config))
                self.assertTrue(any(message in e for e in errors), (changes, errors))

    def test_omitted_unet_only_and_shape_preview_do_not_conflict_or_mutate_form(self):
        from backend.training.config.option_contracts import validate_sd_option_dependencies

        # Krea 2 allows omitting network_train_unet_only when TE caching is enabled
        # (ameCORE defaults it to True), while explicit False is still rejected.
        for cache_key in ("cache_text_encoder_outputs", "cache_text_encoder_outputs_to_disk"):
            self.assertEqual(
                validate_sd_option_dependencies({"model_train_type": "krea2-lora", cache_key: True}),
                [],
            )
            self.assertTrue(
                validate_sd_option_dependencies({
                    "model_train_type": "krea2-lora",
                    cache_key: True,
                    "network_train_unet_only": False,
                })
            )
        # SDXL and MOSS-Image still require explicit network_train_unet_only=True for TE caching
        # (sd-scripts defaults --network_train_unet_only to False).
        for profile in ("sdxl-lora", "moss-image-lora"):
            self.assertTrue(
                validate_sd_option_dependencies({
                    "model_train_type": profile,
                    "cache_text_encoder_outputs": True,
                })
            )

        # Shape preview normalizes Krea 2 unet_only before adapt_config without mutating caller form.
        for extra in (
            {"cache_text_encoder_outputs": True},
            {"cache_text_encoder_outputs_to_disk": True, "network_train_unet_only": False},
        ):
            form = {
                "model_train_type": "krea2-lora",
                "network_module": NATIVE_NETWORK_MODULE,
                "network_dim": 16,
                "network_alpha": 16,
                "krea_target_mode": "attention",
                "save_precision": "bf16",
                **extra,
            }
            snapshot = dict(form)
            preview = inspect_network(form)
            self.assertEqual(preview["moduleCount"], 140)
            self.assertEqual(form, snapshot)


if __name__ == "__main__":
    unittest.main()
