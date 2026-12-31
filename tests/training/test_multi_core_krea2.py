"""Krea 2 + ameCORE multi-core registry, preflight, launch, and preview tests."""
from __future__ import annotations

import asyncio
import json
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.server.routes import training as training_routes
from backend.tasks import TaskManager
from backend.training.config import krea2 as krea2_mod
from backend.training.core_registry import (
    TrainingProfileError,
    get_engine,
    get_profile,
    profile_payload,
    resolve_training_profile,
)
from backend.training.execution import launch, sd_scripts_preflight, supervisor
from backend.training.execution.preparation import TrainingPreparation
from backend.training.fields.field_registry import FIELDS, field_applies_to_profile
from tests.helpers import valid_training_config


def _write_minimal_safetensors(path: Path, specs: dict[str, tuple[str, list[int], int]]) -> None:
    """Write a byte-exact minimal safetensors file accepted by safetensors.safe_open."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {}
    offset = 0
    for name, (dtype, shape, nbytes) in specs.items():
        tensors[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    header = json.dumps(tensors).encode("utf-8")
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"\x00" * offset)


def krea2_config(root: Path, *, prequantized_dit: bool = False) -> dict:
    """Build a valid Krea 2 (ameCORE) training form pointing to temp files."""
    config = {}
    for field in FIELDS:
        if not field_applies_to_profile(field, "krea2-lora"):
            continue
        default_by_group = field.get("default_by_group") or {}
        if "krea2" in default_by_group:
            config[field["key"]] = default_by_group["krea2"]
        elif "default" in field:
            config[field["key"]] = field["default"]

    models = root / "models"
    models.mkdir(parents=True, exist_ok=True)
    bf16 = {"blocks.0.attn.wq.weight": ("BF16", [2, 2], 8)}
    dit_specs = (
        {**bf16, "blocks.0.attn.wq.comfy_quant": ("U8", [2], 2)}
        if prequantized_dit
        else bf16
    )
    _write_minimal_safetensors(models / "raw.safetensors", dit_specs)
    _write_minimal_safetensors(models / "vae.safetensors", bf16)
    _write_minimal_safetensors(models / "qwen3vl.safetensors", bf16)

    train = root / "train"
    subset = train / "1_subject"
    subset.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color=(120, 140, 160)).save(subset / "portrait.png")
    (subset / "portrait.txt").write_text("a portrait", encoding="utf-8")

    config.update(
        {
            "model_train_type": "krea2-lora",
            "pretrained_model_name_or_path": str(models / "raw.safetensors"),
            "vae": str(models / "vae.safetensors"),
            "text_encoder": str(models / "qwen3vl.safetensors"),
            "train_data_dir": str(train),
            "output_dir": str(root / "output"),
            "output_name": "krea2_test",
            "resolution": "1024,1024",
            "network_module": "amecore.lora_krea2",
            "network_train_unet_only": True,
            "network_train_text_encoder_only": False,
            "enable_preview": False,
        }
    )
    return config


class AmeCoreRegistryTests(unittest.TestCase):
    def test_builtin_amecore_engine_and_krea2_profile_contracts(self):
        engine = get_engine("amecore")
        self.assertTrue(engine.builtin)
        self.assertFalse(engine.uses_sd_scripts_hooks)
        self.assertEqual(engine.label, "ameCORE")

        profile = get_profile("krea2-lora")
        self.assertEqual(profile.engine_id, "amecore")
        self.assertEqual(profile.trainer_file, "./amecore/cli.py")
        self.assertEqual(profile.adapter_id, "amecore_native")
        self.assertEqual(profile.group, "krea2")

        # Default adapter resolves to amecore_native -> amecore.lora_krea2
        cfg_native = {"model_train_type": "krea2-lora"}
        resolved = resolve_training_profile(cfg_native)
        self.assertEqual(resolved.id, "krea2-lora")
        self.assertEqual(cfg_native["engine_id"], "amecore")
        self.assertEqual(cfg_native["adapter_id"], "amecore_native")
        self.assertEqual(cfg_native["network_module"], "amecore.lora_krea2")

        # LyCORIS is mounted on both sd_scripts and amecore
        cfg_lyco = {"model_train_type": "krea2-lora", "network_module": "lycoris.kohya"}
        resolve_training_profile(cfg_lyco)
        self.assertEqual(cfg_lyco["adapter_id"], "lycoris")

        # Mismatched engine or adapter is rejected
        with self.assertRaises(TrainingProfileError):
            resolve_training_profile({"model_train_type": "krea2-lora", "engine_id": "sd_scripts"})
        with self.assertRaises(TrainingProfileError):
            resolve_training_profile({"model_train_type": "krea2-lora", "adapter_id": "sd_native"})

        payload = profile_payload()
        engine_ids = {item["id"] for item in payload["engines"]}
        self.assertEqual(engine_ids, {"sd_scripts", "amecore"})
        lycoris_adapter = next(item for item in payload["adapters"] if item["id"] == "lycoris")
        self.assertIn("amecore", lycoris_adapter["supported_engines"])

        # ameCORE 独立版本字段与全称对齐，且控制面读取零拉起 torch
        import subprocess
        import sys
        from backend.constants import REPO_ROOT

        expected_ver = (REPO_ROOT / "amecore" / "VERSION").read_text(encoding="utf-8").strip()
        self.assertTrue(expected_ver)
        self.assertIn("ame's Composable Optimized Runtime Engine", engine.description)
        amecore_engine = next(item for item in payload["engines"] if item["id"] == "amecore")
        self.assertEqual(
            amecore_engine["version"],
            {"version": expected_ver, "repo": "amenorira/lora-scripts-anima"},
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys\n"
                    "from backend.training.core_registry import profile_payload\n"
                    "p = profile_payload()\n"
                    "eng = next(e for e in p['engines'] if e['id'] == 'amecore')\n"
                    f"assert eng['version'] == {{'version': {expected_ver!r}, 'repo': 'amenorira/lora-scripts-anima'}}\n"
                    "assert 'torch' not in sys.modules, 'core_registry.profile_payload 不应拉起 torch'\n"
                ),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


class Krea2UnifiedLaunchTests(unittest.TestCase):
    def test_launch_and_supervisor_command_use_amecore_cli_without_sd_scripts_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = krea2_config(root)
            cfg.update(
                fp8_scaled=True,
                krea_target_mode="attention",
                timestep_sampling="krea2_shift",
                min_timestep=100,
                max_timestep=900,
                preserve_distribution_shape=True,
                enable_preview=True,
                positive_prompts="portrait of a girl",
            )
            captured: dict = {}

            def fake_launcher(toml_file, trainer_file, gpu_ids, cpu_threads, **kwargs):
                captured["toml_file"] = Path(toml_file)
                captured["trainer_file"] = trainer_file
                captured["kwargs"] = kwargs
                return {"status": "success", "data": {"task_id": kwargs["reserved_task"].task_id}}

            manager = TaskManager()
            task = manager.reserve_task()
            prep = TrainingPreparation(task, fake_launcher)
            result = asyncio.run(launch.prepare_run(dict(cfg), prep))
            self.assertEqual(result["status"], "success", result)
            self.assertEqual(captured["trainer_file"], "./amecore/cli.py")
            self.assertEqual(captured["kwargs"]["engine_id"], "amecore")
            self.assertEqual(captured["kwargs"]["extra_args"], ["--arch", "krea2"])
            self.assertIn("ANIMA_RUN_CONTROL_DIR", captured["kwargs"]["extra_env"])

            run_dir = Path(captured["kwargs"]["run_dir"])
            parsed_toml = tomllib.loads((run_dir / "config.toml").read_text(encoding="utf-8"))
            self.assertEqual(parsed_toml["network_module"], "amecore.lora_krea2")
            self.assertTrue(parsed_toml["fp8_scaled"])
            self.assertEqual(parsed_toml["krea_target_mode"], "attention")
            self.assertTrue(parsed_toml["preserve_distribution_shape"])
            self.assertTrue(parsed_toml["sample_prompts"].endswith("prompts.json"))

            # Verify supervisor builds direct amecore/cli.py command (no sd_scripts_entry.py wrapper)
            engine = get_engine("amecore")
            cmd = supervisor._build_train_command(
                engine,
                Path("amecore/cli.py"),
                str(captured["toml_file"]),
                [0],
                cpu_threads=2,
                use_accelerate=True,
                config_argument="--config_file",
                extra_args=captured["kwargs"]["extra_args"],
                control_root=captured["kwargs"]["extra_env"]["ANIMA_RUN_CONTROL_DIR"],
            )
            self.assertFalse(any("sd_scripts_entry.py" in part for part in cmd), cmd)
            self.assertIn("--arch", cmd)
            self.assertEqual(cmd[cmd.index("--arch") + 1], "krea2")

            # Verify supervisor environment sets ANIMA_TRAIN_ENGINE=amecore & ANIMA_TRAIN_ARCH=krea2
            env = supervisor._build_train_env(
                artifact_dir=str(run_dir),
                task_id="task1234",
                run_dir=str(run_dir),
                engine_id="amecore",
                trainer_file="./amecore/cli.py",
                profile_id="krea2-lora",
            )
            self.assertEqual(env["ANIMA_TRAIN_ENGINE"], "amecore")
            self.assertEqual(env["ANIMA_TRAIN_ARCH"], "krea2")
            self.assertNotIn("LORA_SCRIPTS_TRUE_LR_LOGGING", env)

            # _read_run_meta prefers explicit profile_id / config model_train_type over cli.py fallback
            custom_dir = root / "meta_probe"
            custom_dir.mkdir()
            (custom_dir / "config.toml").write_text('model_train_type = "future-lora"\n', encoding="utf-8")
            self.assertEqual(supervisor._read_run_meta(custom_dir, "./amecore/cli.py")["train_type"], "future-lora")
            self.assertEqual(
                supervisor._read_run_meta(custom_dir, "./amecore/cli.py", profile_id="explicit-lora")["train_type"],
                "explicit-lora",
            )

    def test_prequantized_convrot_int8_checkpoint_blocks_fp8_base_weights_and_dora(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = krea2_config(root, prequantized_dit=True)
            self.assertEqual(krea2_mod.validate_model_files(dict(cfg)), [])

            fp8_errors = krea2_mod.validate_model_files({**cfg, "fp8_scaled": True})
            self.assertTrue(any("fp8_scaled" in e for e in fp8_errors), fp8_errors)

            bw_errors = krea2_mod.validate_model_files({**cfg, "base_weights": [str(root / "models" / "vae.safetensors")]})
            self.assertTrue(any("base_weights" in e for e in bw_errors), bw_errors)

            dora_errors = krea2_mod.validate_model_files({
                **cfg,
                "network_module": "lycoris.kohya",
                "dora_wd": True,
            })
            self.assertTrue(any("dora_wd" in e for e in dora_errors), dora_errors)

            # After adapt_config folds top-level dora_wd into network_args, preflight must still block it.
            from backend.training.config.adapter import adapt_config

            adapted, _ = adapt_config({
                **cfg,
                "network_module": "lycoris.kohya",
                "lycoris_algo": "lora",
                "dora_wd": True,
            })
            self.assertNotIn("dora_wd", adapted)
            self.assertIn("dora_wd=true", adapted.get("network_args", []))
            folded_errors = krea2_mod.validate_model_files(adapted)
            self.assertTrue(any("dora_wd" in e for e in folded_errors), folded_errors)
            _, preflight_error = asyncio.run(sd_scripts_preflight.check_input_files(adapted, "krea2-lora"))
            self.assertIsNotNone(preflight_error)
            self.assertEqual(preflight_error["data"]["errorCode"], "modelFilesInvalid")

            # Custom network_args_custom dora_wd=true is also caught without top-level dora_wd.
            custom_cfg = {
                k: v for k, v in cfg.items() if k != "dora_wd"
            }
            custom_cfg.update(network_module="lycoris.kohya", network_args_custom="dora_wd=true")
            custom_errors = krea2_mod.validate_model_files(custom_cfg)
            self.assertTrue(any("dora_wd" in e for e in custom_errors), custom_errors)
            quant_custom_errors = krea2_mod.validate_config({**custom_cfg, "fp8_scaled": True})
            self.assertTrue(any("dora_wd" in e for e in quant_custom_errors), quant_custom_errors)

    def test_invalid_krea2_options_are_rejected_and_release_task_slot(self):
        cases = (
            ({"fp8_scaled": True, "convrot_int8": True}, "mutually exclusive"),
            ({"fp8_scaled": True, "base_weights": ["base.safetensors"]}, "base_weights"),
            ({"krea_target_mode": "custom", "krea_target_include": "no-such-layer"}, "no Krea 2"),
            ({"sample_width": 1000}, "multiples of 16"),
        )
        app = FastAPI()
        app.include_router(training_routes.router, prefix="/api")
        manager = TaskManager(max_concurrent=1)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(training_routes, "tm", manager), \
             patch.object(training_routes, "run_train") as launch_mock, \
             TestClient(app) as client:
            base = krea2_config(Path(tmp))
            for changes, expected in cases:
                with self.subTest(changes=changes):
                    response = client.post("/api/run", json={**base, **changes})
                    self.assertEqual(response.status_code, 200)
                    result = response.json()
                    self.assertEqual(result["status"], "fail")
                    self.assertEqual(result["data"]["errorCode"], "invalidTrainingConfig")
                    self.assertIn(expected, result["message"])
                    reserved = manager.reserve_task()
                    self.assertIsNotNone(reserved, "Rejected configuration must release the training slot")
                    manager.release_reserved(reserved)
            launch_mock.assert_not_called()

    def test_same_stem_images_are_rejected_when_disk_cache_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = krea2_config(Path(tmp))
            cfg["cache_latents_to_disk"] = True
            subset = Path(cfg["train_data_dir"]) / "1_subject"
            (subset / "portrait.jpg").write_bytes(b"image")
            threads, error = asyncio.run(sd_scripts_preflight.check_input_files(cfg, "krea2-lora"))
            self.assertIsNone(threads)
            self.assertIsNotNone(error)
            self.assertEqual(error["data"]["errorCode"], "imageCacheConflict")

    def test_krea2_preview_activate_external_loras_does_not_mutate_base_weights(self):
        import torch
        from safetensors.torch import save_file
        from backend.training.preview.krea2 import activate_preview_loras

        class _MiniDiT(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([torch.nn.Module()])
                self.blocks[0].attn = torch.nn.Module()
                self.blocks[0].attn.wq = torch.nn.Linear(8, 8, bias=False)

            def forward(self, x):
                return self.blocks[0].attn.wq(x)

        torch.manual_seed(0)
        dit = _MiniDiT()
        x = torch.randn(2, 8)
        base_out = dit(x).detach().clone()
        base_w = dit.blocks[0].attn.wq.weight.detach().clone()

        with tempfile.TemporaryDirectory() as tmp:
            lora_path = Path(tmp) / "turbo.safetensors"
            save_file(
                {
                    "lora_unet_blocks_0_attn_wq.lora_down.weight": torch.ones(2, 8) * 0.25,
                    "lora_unet_blocks_0_attn_wq.lora_up.weight": torch.ones(8, 2) * 0.5,
                    "lora_unet_blocks_0_attn_wq.alpha": torch.tensor(2.0),
                },
                str(lora_path),
            )
            with activate_preview_loras(dit, [{"path": str(lora_path), "multiplier": 1.0}], "cpu"):
                preview_out = dit(x)
                self.assertFalse(torch.allclose(preview_out, base_out))
            # Base weights and outputs remain untouched after exiting context.
            torch.testing.assert_close(dit.blocks[0].attn.wq.weight, base_w)
            torch.testing.assert_close(dit(x), base_out)

    def test_krea2_audit_field_visibility_optimizer_timestep_and_wandb_contracts(self):
        from backend.training.config.adapter import adapt_config
        from backend.training.config.config_import import import_native_training_form
        from backend.training.config.optimizer_contracts import LORA_MUON_OPTIMIZER_TYPE, LORARITE_OPTIMIZER_TYPE
        from backend.training.config.validation import validate_training_config
        from backend.training.fields.field_registry import get_fields_json

        # 1) Krea 2 表单隐藏 lowram 与 train_norm；log_with 移除 wandb/all
        fields_by_key = {
            field["key"]: field
            for section in get_fields_json()["sections"]
            for field in section["fields"]
        }
        for hidden_key in ("lowram", "train_norm"):
            group = fields_by_key[hidden_key].get("group")
            self.assertIsInstance(group, list)
            self.assertNotIn("krea2", group)
            self.assertIn("anima", group)
        log_with_values = [opt["v"] for opt in fields_by_key["log_with"]["options"]]
        self.assertEqual(log_with_values, ["tensorboard"])

        # 2) 旧配置 log_with="wandb"/"all" 导入与适配平滑回退 tensorboard 并记录 warning
        for legacy in ("wandb", "all"):
            imported = import_native_training_form({"log_with": legacy}, profile_id="krea2-lora")
            self.assertEqual(imported["log_with"], "tensorboard")
            adapted, warnings = adapt_config({"model_train_type": "krea2-lora", "log_with": legacy})
            self.assertEqual(adapted["log_with"], "tensorboard")
            self.assertTrue(any(f"log_with={legacy}" in w for w in warnings), warnings)

        # 3) LoRA-Muon / LoRA-RITE + lycoris.kohya：省略默认 lycoris_algo 放行；use_scalar / dora_wd / train_norm 均拦截
        with tempfile.TemporaryDirectory() as tmp:
            base_cfg = krea2_config(Path(tmp))
            minimal_lyco_base = {
                k: v for k, v in base_cfg.items()
                if k not in ("lycoris_algo", "use_scalar", "dora_wd", "train_norm")
            }
            for opt_type in (LORA_MUON_OPTIMIZER_TYPE, LORARITE_OPTIMIZER_TYPE):
                ok_errs = validate_training_config({
                    **minimal_lyco_base,
                    "network_module": "lycoris.kohya",
                    "optimizer_type": opt_type,
                    "max_grad_norm": 0,
                })
                self.assertEqual(ok_errs, [], f"{opt_type} 省略默认 lycoris_algo 不应报错: {ok_errs}")

                for bad_extra in (
                    {"use_scalar": True},
                    {"dora_wd": True},
                    {"train_norm": True},
                    {"network_args": ["algo=lora", "use_scalar=true"]},
                    {"network_args_custom": "dora_wd=true"},
                    {"lycoris_algo": "lokr"},
                ):
                    errs = validate_training_config({
                        **minimal_lyco_base,
                        "network_module": "lycoris.kohya",
                        "optimizer_type": opt_type,
                        "max_grad_norm": 0,
                        **bad_extra,
                    })
                    self.assertTrue(errs, f"{opt_type} 应拒绝 {bad_extra}")

        # 4) Krea 2 下 min_timestep >= max_timestep（含相等与缺省边界）后端拦截
        for bad_ts in (
            {"min_timestep": 500, "max_timestep": 500},
            {"min_timestep": 700, "max_timestep": 300},
            {"min_timestep": 1000, "max_timestep": ""},
            {"min_timestep": "", "max_timestep": 0},
        ):
            errs = validate_training_config({"model_train_type": "krea2-lora", **bad_ts})
            self.assertTrue(any("min_timestep" in e for e in errs), (bad_ts, errs))


if __name__ == "__main__":
    unittest.main()
