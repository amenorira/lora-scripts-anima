import asyncio
from pathlib import Path
import tempfile
import tomllib
import unittest

import toml

from backend.server.models import TrainingTomlParseRequest
from backend.server.routes.training import parse_training_toml
from backend.training.config import toml_writer
from backend.training.execution.supervisor import _read_run_meta


class TrainingTomlParseTests(unittest.TestCase):
    @staticmethod
    def _parse(content: str, model_train_type: str | None = None):
        return asyncio.run(parse_training_toml(TrainingTomlParseRequest(
            content=content, model_train_type=model_train_type)))

    @staticmethod
    def _preview_config_formats(preview):
        from backend.training.config.training_config import dump_training_config

        form = {"model_train_type": "anima-lora", **preview}
        document = {"kind": "training", "profile": {"id": "anima-lora"}}
        return {
            "toml": toml.dumps(form),
            "yaml-v1": dump_training_config({**document, "schema_version": 1, "form": form}),
            "yaml-v2": dump_training_config({**document, "schema_version": 2, "parameters": {"preview": preview}}),
        }

    def test_run_summary_and_import_preserve_quoted_paths_and_comments(self):
        content = "\ufeffoutput_name = \"demo#1\" # comment\npretrained_model_name_or_path = 'C:\\models\\a#b.safetensors'\nmax_train_steps = 1_000\n"
        result = self._parse(content)
        self.assertEqual(result.status, "success", result.message)
        self.assertEqual(result.data["data"]["output_name"], "demo#1")
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"
            config.write_text(content, encoding="utf-8")
            meta = _read_run_meta(config.parent, "anima_train.py")
            self.assertEqual((meta["output_name"], meta["model"], meta["total_steps"]),
                             ("demo#1", "a#b.safetensors", "1000"))
            config.write_text("pretrained_model_name_or_path = 'models/krea#1.safetensors'", encoding="utf-8")
            krea_meta = _read_run_meta(config.parent, "./amecore/cli.py")
            self.assertEqual((krea_meta["model"], krea_meta["train_type"]), ("krea#1.safetensors", "krea2-lora"))
            config.write_text('output_name = "unfinished', encoding="utf-8")
            self.assertEqual(_read_run_meta(config.parent, "anima_train.py")["output_name"], "")

    def test_preview_fields_share_normalization_across_native_and_yaml_imports(self):
        cases = [
            ({}, {}),
            ({"preview_sampler": "", "preview_scheduler": "", "preview_loras": []},
             {"preview_sampler": "euler", "preview_scheduler": "native", "preview_loras": []}),
            ({"preview_sampler": "heun", "preview_scheduler": "simple", "preview_loras": [
                {"path": " external.safetensors ", "multiplier": "-0.5"},
                {"path": "", "multiplier": ""},
            ]}, {"preview_sampler": "heun", "preview_scheduler": "simple", "preview_loras": [
                {"path": "external.safetensors", "multiplier": -0.5},
                {"path": "", "multiplier": ""},
            ]}),
        ]
        keys = ("preview_sampler", "preview_scheduler", "preview_loras")
        for preview, expected in cases:
            for format_name, content in self._preview_config_formats(preview).items():
                with self.subTest(format=format_name, preview=preview):
                    response = self._parse(content)
                    self.assertEqual(response.status, "success", response.message)
                    form = response.data["data"]
                    self.assertEqual({key: form[key] for key in keys if key in form}, expected)

    def test_invalid_preview_fields_return_configuration_errors_in_all_import_formats(self):
        cases = [
            ({"preview_sampler": "unknown"}, "Unsupported preview sampler"),
            ({"preview_scheduler": "unknown"}, "Unsupported preview scheduler"),
            *[({"preview_loras": [{"path": "x.safetensors", "multiplier": value}]}, "multiplier must be finite")
              for value in (10**400, -10**400)],
        ]
        for preview, message in cases:
            for format_name, content in self._preview_config_formats(preview).items():
                with self.subTest(format=format_name, preview=preview):
                    response = self._parse(content)
                    self.assertEqual(response.status, "fail")
                    self.assertIn(message, response.message)

    def test_toml_writer_round_trip(self):
        cases = {
            "paths": {
                "train": r"D:\datasets\xyz人物", "model": r"C:\models\xl\base.safetensors",
                "forward": "D:/lora训练/测试用", "trailing": "D:\\data\\",
                "relative": "./models/anima.safetensors", "unc": r"\\nas\share\x63",
                "ends_with_x": "D:\\data\\x",
            },
            "escapes": {"quote": 'say "hi"', "newline": "a\nb", "tab": "a\tb",
                        "control": "a\x01b", "backslash_quote": '\\"'},
            "scalars": {"lr": 2e-5, "big_float": 1000.0, "steps": 2000,
                        "enabled": True, "disabled": False, "args": ["algo=lokr", "conv_dim=32"]},
            "empty": {"array": [], "table": {}},
            "dataset": {
                "general": {"resolution": [1024, 1024], "enable_bucket": True},
                "datasets": [{"subsets": [{
                    "image_dir": r"D:\datasets\xyz人物\10_cat", "num_repeats": 10,
                    "is_reg": False, "class_tokens": "cat",
                    "custom_attributes": {"timestep_sampling": {"offset": 0.5}},
                }]}],
            },
        }
        for name, config in cases.items():
            for parser in (tomllib, toml):
                with self.subTest(case=name, parser=parser.__name__):
                    self.assertEqual(parser.loads(toml_writer.dumps(config)), config)


if __name__ == "__main__":
    unittest.main()
