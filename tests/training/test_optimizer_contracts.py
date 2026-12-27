import unittest


from backend.training.config.adapter import adapt_config
from backend.training.config.musubi_krea2 import _build_krea2_optimizer_args, _normalize_krea2_defaults
from backend.training.config.optimizer_contracts import (
    ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE,
    ADOPT_OPTIMIZER_TYPE,
    AUTOMAGIC4_OPTIMIZER_TYPE,
    AUTOMAGIC5_OPTIMIZER_TYPE,
    CAME_OPTIMIZER_TYPE,
    INVERSE_SQRT_TIMESCALE_DEFAULT,
    LORA_MUON_OPTIMIZER_TYPE,
    LORARITE_OPTIMIZER_TYPE,
    MARS_OPTIMIZER_TYPE,
    MUON_OPTIMIZER_TYPE,
    OPTIMIZER_LEARNING_RATES,
    PRODIGY_OPTIMIZER_TYPE,
    PRODIGYPLUS_OPTIMIZER_TYPE,
    PROJECT_BETAS_OVERRIDES,
    RADAM_SCHEDULEFREE_OPTIMIZER_TYPE,
    SOAP_MAX_PRECONDITION_DIM_DEFAULT,
    SOAP_OPTIMIZER_TYPE,
    STABLE_ADAMW_OPTIMIZER_TYPE,
    parse_optimizer_args,
)
from backend.training.fields.field_registry import FIELDS
from backend.training.fields.krea2_fields import KREA2_FIELDS
from backend.training.fields.optimizer_metadata import SD_SCRIPTS_PROFILE, KREA2_PROFILE, optimizer_selectors
from backend.training.config.validation import validate_training_config
from tests.helpers import valid_training_config


def valid_config(optimizer_type: str, train_type: str = "anima-lora") -> dict:
    config = valid_training_config(
        train_type, resolution="1024,1024", optimizer_type=optimizer_type,
        gradient_accumulation_steps=1, mixed_precision="bf16",
    )
    if optimizer_type in {PRODIGY_OPTIMIZER_TYPE, PRODIGYPLUS_OPTIMIZER_TYPE}:
        config["learning_rate"] = "1.0"
    return config


class OptimizerValidationTests(unittest.TestCase):
    def test_validates_optimizer_specific_parameter_domains(self):
        cases = (
            (CAME_OPTIMIZER_TYPE, {"betas": "0.9, 0.999"}, "exactly 3"),
            (CAME_OPTIMIZER_TYPE, {"betas": "0.9, 0.999, 1.1"}, "item 2"),
            (PRODIGY_OPTIMIZER_TYPE, {"prodigy_d0": "0"}, "d0"),
            ("AdamW", {"weight_decay": -0.01}, "weight_decay"),
            ("AdamW8bit", {"optimizer_args": ["optim_bits=8"]}, "one of"),
            (ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE, {"schedulefree_warmup_steps": 1.5}, "integer"),
            (STABLE_ADAMW_OPTIMIZER_TYPE, {"betas": "0.9"}, "exactly 2"),
            (STABLE_ADAMW_OPTIMIZER_TYPE, {"betas": "0.9, 1.0"}, "item 1"),
            (STABLE_ADAMW_OPTIMIZER_TYPE, {"eps": "-1e-8"}, "eps"),
            (STABLE_ADAMW_OPTIMIZER_TYPE, {"stableadamw_kahan_sum": "yes"}, "true or false"),
            ("PagedAdamW8bit", {"bnb_min_8bit_size": -1}, "min_8bit_size"),
            (MUON_OPTIMIZER_TYPE, {"muon_ns_steps": 0}, "ns_steps"),
            (MUON_OPTIMIZER_TYPE, {"muon_ns_coefficients": "1, 2"}, "exactly 3"),
            (MUON_OPTIMIZER_TYPE, {"muon_adjust_lr_fn": "unknown"}, "one of"),
            (LORA_MUON_OPTIMIZER_TYPE, {"ns_steps": 0}, "ns_steps"),
            (LORA_MUON_OPTIMIZER_TYPE, {"inv_sqrt_steps": 8}, "inv_sqrt_steps"),
            (LORA_MUON_OPTIMIZER_TYPE, {"momentum": 1.0}, "momentum"),
            (SOAP_OPTIMIZER_TYPE, {"max_precondition_dim": 0}, "max_precondition_dim"),
            (SOAP_OPTIMIZER_TYPE, {"precondition_frequency": 0}, "precondition_frequency"),
            (SOAP_OPTIMIZER_TYPE, {"shampoo_beta": 1.0}, "shampoo_beta"),
            (SOAP_OPTIMIZER_TYPE, {"betas": "0.95"}, "exactly 2"),
            (SOAP_OPTIMIZER_TYPE, {"precondition_1d": "yes"}, "true or false"),
            ("Lion", {"optimizer_args": ["weight_decouple=True"]}, "unsupported argument"),
            (ADOPT_OPTIMIZER_TYPE, {"betas": "0.9"}, "exactly 2"),
            (ADOPT_OPTIMIZER_TYPE, {"adopt_cautious": "yes"}, "true or false"),
            (MARS_OPTIMIZER_TYPE, {"mars_gamma": -0.1}, "gamma"),
            (MARS_OPTIMIZER_TYPE, {"mars_type": "invalid"}, "one of"),
            (RADAM_SCHEDULEFREE_OPTIMIZER_TYPE, {"eps": "0"}, "eps"),
            (RADAM_SCHEDULEFREE_OPTIMIZER_TYPE, {"optimizer_args": ["warmup_steps=10"]}, "unsupported argument"),
        )
        for optimizer_type, updates, expected in cases:
            with self.subTest(optimizer_type=optimizer_type, updates=updates):
                config = valid_config(optimizer_type)
                config.update(updates)
                errors = validate_training_config(config)
                self.assertTrue(any(expected in error for error in errors), errors)

    def test_rejects_unknown_arguments_for_known_optimizers(self):
        config = valid_config("AdamW")
        config["optimizer_args"] = ["silently_ignored_option=1"]
        errors = validate_training_config(config)
        self.assertTrue(any("unsupported argument" in error for error in errors), errors)

    def test_retires_ademamix_and_exposes_new_optimizers(self):
        for profile in (SD_SCRIPTS_PROFILE, KREA2_PROFILE):
            selectors = optimizer_selectors(profile)
            self.assertFalse(any("ademamix" in item.lower() for item in selectors), selectors)
            self.assertIn(AUTOMAGIC4_OPTIMIZER_TYPE, selectors)
            self.assertIn(AUTOMAGIC5_OPTIMIZER_TYPE, selectors)
        self.assertIn(ADOPT_OPTIMIZER_TYPE, optimizer_selectors(SD_SCRIPTS_PROFILE))
        self.assertIn(MARS_OPTIMIZER_TYPE, optimizer_selectors(SD_SCRIPTS_PROFILE))
        self.assertIn(RADAM_SCHEDULEFREE_OPTIMIZER_TYPE, optimizer_selectors(SD_SCRIPTS_PROFILE))
        self.assertIn("schedulefree.RAdamScheduleFree", optimizer_selectors(KREA2_PROFILE))

    def test_normalizes_weight_decay_fallbacks_and_krea_prodigy_warmup(self):
        for opt, expected_wd in ((MUON_OPTIMIZER_TYPE, 0.0), (STABLE_ADAMW_OPTIMIZER_TYPE, 0.0),
                                 (SOAP_OPTIMIZER_TYPE, 0.0), ("pytorch_optimizer.Adan", 0.01)):
            adapted, _ = adapt_config({"model_train_type": "anima-lora", "optimizer_type": opt})
            parsed, _ = parse_optimizer_args(adapted)
            self.assertEqual(parsed["weight_decay"], expected_wd)

        radam, _ = adapt_config({
            "model_train_type": "anima-lora",
            "optimizer_type": RADAM_SCHEDULEFREE_OPTIMIZER_TYPE,
            "lr_scheduler": "cosine",
            "lr_warmup_steps": 25,
            "foreach": "auto",
            "radam_schedulefree_silent_sgd_phase": True,
        })
        self.assertEqual(radam["lr_scheduler"], "constant")
        self.assertEqual(radam["lr_warmup_steps"], 0)
        radam_args, _ = parse_optimizer_args(radam)
        self.assertNotIn("foreach", radam_args)
        self.assertIs(radam_args["silent_sgd_phase"], True)

        krea_prodigy = {"optimizer_type": "prodigyopt.Prodigy", "lr_scheduler": "cosine", "lr_warmup_steps": 50}
        _normalize_krea2_defaults(krea_prodigy)
        krea_args, _ = parse_optimizer_args({"optimizer_args": _build_krea2_optimizer_args(krea_prodigy)})
        self.assertIs(krea_args["safeguard_warmup"], True)

        self.assertEqual(OPTIMIZER_LEARNING_RATES[("Lion", "Lion8bit", "PagedLion8bit")]["krea2-lora"], "2e-5")
        self.assertEqual(
            OPTIMIZER_LEARNING_RATES[(ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE, RADAM_SCHEDULEFREE_OPTIMIZER_TYPE)]["krea2-lora"],
            "3e-4",
        )
        self.assertEqual(OPTIMIZER_LEARNING_RATES[("pytorch_optimizer.Adan",)]["krea2-lora"], "5e-5")
        self.assertEqual(OPTIMIZER_LEARNING_RATES[(CAME_OPTIMIZER_TYPE,)]["krea2-lora"], "1e-4")

    def test_short_run_betas_soap_precondition_dim_and_inverse_sqrt_timescale_defaults(self):
        krea_selectors = {
            ADOPT_OPTIMIZER_TYPE: ADOPT_OPTIMIZER_TYPE,
            LORARITE_OPTIMIZER_TYPE: LORARITE_OPTIMIZER_TYPE,
            ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE: "schedulefree.AdamWScheduleFree",
            RADAM_SCHEDULEFREE_OPTIMIZER_TYPE: "schedulefree.RAdamScheduleFree",
        }
        for opt, expected_betas in PROJECT_BETAS_OVERRIDES.items():
            with self.subTest(optimizer=opt):
                adapted, _ = adapt_config({"model_train_type": "anima-lora", "optimizer_type": opt})
                self.assertEqual(parse_optimizer_args(adapted)[0]["betas"], expected_betas)

                overridden, _ = adapt_config({
                    "model_train_type": "anima-lora",
                    "optimizer_type": opt,
                    "betas": "0.9, 0.99",
                    "optimizer_args_custom": "betas=(0.9, 0.999)",
                })
                self.assertEqual(parse_optimizer_args(overridden)[0]["betas"], (0.9, 0.999))

                krea_args, _ = parse_optimizer_args({
                    "optimizer_args": _build_krea2_optimizer_args({"optimizer_type": krea_selectors[opt]}),
                })
                self.assertEqual(krea_args["betas"], expected_betas)

        soap_default, _ = adapt_config({"model_train_type": "anima-lora", "optimizer_type": SOAP_OPTIMIZER_TYPE})
        self.assertEqual(parse_optimizer_args(soap_default)[0]["max_precondition_dim"], SOAP_MAX_PRECONDITION_DIM_DEFAULT)
        soap_override, _ = adapt_config({
            "model_train_type": "anima-lora",
            "optimizer_type": SOAP_OPTIMIZER_TYPE,
            "max_precondition_dim": SOAP_MAX_PRECONDITION_DIM_DEFAULT,
            "optimizer_args_custom": "max_precondition_dim=512",
        })
        self.assertEqual(parse_optimizer_args(soap_override)[0]["max_precondition_dim"], 512)

        for registry in (FIELDS, KREA2_FIELDS):
            timescale_field = next(field for field in registry if field["key"] == "lr_scheduler_timescale")
            self.assertEqual(timescale_field["default"], INVERSE_SQRT_TIMESCALE_DEFAULT)

    def test_prodigy_safeguard_warmup_behavior_by_engine(self):
        adapted, _ = adapt_config({
            "model_train_type": "anima-lora",
            "optimizer_type": "Prodigy",
            "lr_scheduler": "cosine",
            "lr_warmup_steps": 50,
            "optimizer_args_custom": "safeguard_warmup=False",
        })
        parsed, _ = parse_optimizer_args(adapted)
        self.assertIs(parsed["safeguard_warmup"], True)

        krea_args, _ = parse_optimizer_args({
            "optimizer_args": _build_krea2_optimizer_args({
                "optimizer_type": "prodigyopt.Prodigy",
                "lr_warmup_steps": 50,
                "optimizer_args_custom": "safeguard_warmup=False",
            }),
        })
        self.assertIs(krea_args["safeguard_warmup"], False)

    def test_training_package_lazy_exports(self):
        import backend.training as training

        self.assertTrue(callable(training.get_automagic_fused_conflicts))
        self.assertTrue(callable(training.get_emosens_conflicts))
        self.assertTrue(callable(training.validate_training_config))


if __name__ == "__main__":
    unittest.main()
