from pathlib import Path
import subprocess
import sys
import unittest


from backend.training.config.adapter import adapt_config
from backend.training.config.optimizer_contracts import (
    ADAMW_SCHEDULEFREE_OPTIMIZER_TYPE,
    ADOPT_OPTIMIZER_TYPE,
    CAME_OPTIMIZER_TYPE,
    LORA_MUON_OPTIMIZER_TYPE,
    MARS_OPTIMIZER_TYPE,
    MUON_OPTIMIZER_TYPE,
    PRODIGY_OPTIMIZER_TYPE,
    PRODIGYPLUS_OPTIMIZER_TYPE,
    PROJECT_BETAS_OVERRIDES,
    RADAM_SCHEDULEFREE_OPTIMIZER_TYPE,
    SOAP_MAX_PRECONDITION_DIM_DEFAULT,
    SOAP_OPTIMIZER_TYPE,
    STABLE_ADAMW_OPTIMIZER_TYPE,
    parse_optimizer_args,
)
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

        krea_prodigy, _ = adapt_config({
            "model_train_type": "krea2-lora",
            "optimizer_type": PRODIGY_OPTIMIZER_TYPE,
            "lr_scheduler": "cosine",
            "lr_warmup_steps": 50,
        })
        krea_args, _ = parse_optimizer_args(krea_prodigy)
        self.assertIs(krea_args["safeguard_warmup"], True)

    def test_short_run_betas_and_soap_precondition_dim_defaults(self):
        for opt, expected_betas in PROJECT_BETAS_OVERRIDES.items():
            for train_type in ("anima-lora", "krea2-lora"):
                with self.subTest(optimizer=opt, train_type=train_type):
                    adapted, _ = adapt_config({"model_train_type": train_type, "optimizer_type": opt})
                    self.assertEqual(parse_optimizer_args(adapted)[0]["betas"], expected_betas)

                    overridden, _ = adapt_config({
                        "model_train_type": train_type,
                        "optimizer_type": opt,
                        "betas": "0.9, 0.99",
                        "optimizer_args_custom": "betas=(0.9, 0.999)",
                    })
                    self.assertEqual(parse_optimizer_args(overridden)[0]["betas"], (0.9, 0.999))

        soap_default, _ = adapt_config({"model_train_type": "anima-lora", "optimizer_type": SOAP_OPTIMIZER_TYPE})
        self.assertEqual(parse_optimizer_args(soap_default)[0]["max_precondition_dim"], SOAP_MAX_PRECONDITION_DIM_DEFAULT)
        soap_override, _ = adapt_config({
            "model_train_type": "anima-lora",
            "optimizer_type": SOAP_OPTIMIZER_TYPE,
            "max_precondition_dim": SOAP_MAX_PRECONDITION_DIM_DEFAULT,
            "optimizer_args_custom": "max_precondition_dim=512",
        })
        self.assertEqual(parse_optimizer_args(soap_override)[0]["max_precondition_dim"], 512)

    def test_prodigy_safeguard_warmup_enforced_across_profiles(self):
        for train_type in ("anima-lora", "krea2-lora"):
            with self.subTest(train_type=train_type):
                adapted, _ = adapt_config({
                    "model_train_type": train_type,
                    "optimizer_type": PRODIGY_OPTIMIZER_TYPE,
                    "lr_scheduler": "cosine",
                    "lr_warmup_steps": 50,
                    "optimizer_args_custom": "safeguard_warmup=False",
                })
                parsed, _ = parse_optimizer_args(adapted)
                self.assertIs(parsed["safeguard_warmup"], True)

    def test_training_package_lazy_exports(self):
        repo_root = Path(__file__).resolve().parents[2]
        script = (
            "import sys\n"
            "import backend.training as training\n"
            "assert callable(training.get_automagic_fused_conflicts)\n"
            "assert callable(training.get_emosens_conflicts)\n"
            "assert callable(training.validate_training_config)\n"
            "assert 'backend.training.execution.supervisor' not in sys.modules\n"
            "assert 'torch' not in sys.modules\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
