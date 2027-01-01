"""Regression tests for training path resolution with external ANIMA_DATA_DIR / overrides."""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import tomllib
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from backend import constants
from backend.tasks import TaskManager
from backend.training.cache.rebuild import delete_te_cache, sd_scripts_cache_files
from backend.training.config.adapter import adapt_config
from backend.training.config import krea2 as krea2_config_mod
from backend.training.config.storage_paths import (
    normalize_training_path,
    resolve_training_path,
)
from backend.training.core_registry import get_profile
from backend.training.datasets.crop_preview import inspect_crops
from backend.training.datasets.prompt_tags import inspect_prompt_tags
from backend.training.datasets.sd_dataset_config import build_sd_scripts_dataset_config
from backend.training.datasets.step_estimator import estimate_training_steps
from backend.training.execution import launch, launch_sd_scripts, sd_scripts_preflight
from backend.training.execution.preparation import TrainingPreparation
from backend.training.fields.field_registry import FIELDS, field_applies_to_profile
from backend.training.preview.config import normalize_loras

STORAGE_ENV_KEYS = (
    "ANIMA_DATA_DIR",
    "ANIMA_MODELS_DIR",
    "ANIMA_TRAIN_DIR",
    "ANIMA_OUTPUT_DIR",
    "ANIMA_CONFIG_DIR",
    "ANIMA_LOGS_DIR",
    "ANIMA_CACHE_DIR",
    "ANIMA_HF_CACHE_DIR",
)


@contextmanager
def storage_env(**overrides: str | Path | None):
    """Temporarily configure ANIMA_* storage env vars and refresh backend.constants."""
    saved = {key: os.environ.get(key) for key in STORAGE_ENV_KEYS}
    try:
        for key in STORAGE_ENV_KEYS:
            os.environ.pop(key, None)
        for key, value in overrides.items():
            if value is not None:
                os.environ[key] = str(value)
        constants.refresh_storage_paths()
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old
        constants.refresh_storage_paths()


def _write_png(path: Path, size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(120, 140, 160)).save(path)


def _write_minimal_safetensors(path: Path, tensors: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps(tensors).encode("utf-8")
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"\x00" * 16)


def _krea2_default_form() -> dict:
    form = {}
    for field in FIELDS:
        if not field_applies_to_profile(field, "krea2-lora"):
            continue
        default_by_group = field.get("default_by_group") or {}
        if "krea2" in default_by_group:
            form[field["key"]] = default_by_group["krea2"]
        elif "default" in field:
            form[field["key"]] = field["default"]
    form["model_train_type"] = "krea2-lora"
    form["output_name"] = "ext_krea2"
    return form


class StoragePathHelperTests(unittest.TestCase):
    def test_per_directory_override_only_rewrites_overridden_root(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            custom_models = Path(temp_dir) / "nvme_models"
            custom_output = Path(temp_dir) / "custom_out"
            outside = (Path(temp_dir) / "outside" / "file.safetensors").resolve()
            with storage_env(ANIMA_MODELS_DIR=custom_models):
                self.assertEqual(
                    Path(normalize_training_path("./models/a.safetensors")),
                    (custom_models / "a.safetensors").resolve(),
                )
                # Un-overridden roots stay relative as in default local install.
                self.assertEqual(normalize_training_path("./train"), "./train")
                self.assertEqual(normalize_training_path("./output"), "./output")
                # Direct resolve_training_path assertions (logical root, explicit absolute).
                self.assertEqual(
                    resolve_training_path("./models/a.safetensors"),
                    (custom_models / "a.safetensors").resolve(),
                )
                self.assertEqual(resolve_training_path(outside), outside)
            with storage_env(ANIMA_OUTPUT_DIR=custom_output):
                self.assertEqual(
                    resolve_training_path("./output/run1"),
                    (custom_output / "run1").resolve(),
                )


class SdScriptsExternalDataDirTests(unittest.TestCase):
    def _populate_external_anima(self, ext: Path) -> None:
        _write_minimal_safetensors(
            ext / "models" / "anima-base-v1.0.safetensors",
            {"blocks.0.attn.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}},
        )
        _write_minimal_safetensors(
            ext / "models" / "qwen_image_vae.safetensors",
            {"vae.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}},
        )
        _write_minimal_safetensors(
            ext / "models" / "qwen_3_06b_base.safetensors",
            {"te.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}},
        )
        _write_minimal_safetensors(
            ext / "models" / "style_lora.safetensors",
            {"lora.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}},
        )
        subset = ext / "train" / "3_extchar"
        _write_png(subset / "a.png")
        (subset / "a.txt").write_text("ext_tag_only, masterpiece", encoding="utf-8")
        _write_png(subset / "b.png")
        (subset / "b.txt").write_text("ext_tag_only, portrait", encoding="utf-8")
        reg_subset = ext / "train" / "reg_only" / "2_person"
        _write_png(reg_subset / "r.png")
        (ext / "config").mkdir(parents=True, exist_ok=True)
        (ext / "config" / "prompts.txt").write_text("1girl, solo --w 512 --h 512 --s 12\n", encoding="utf-8")

    def test_adapt_preflight_dataset_estimator_preview_and_launch_use_external_data_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ext = Path(temp_dir) / "ext_data"
            outside_abs = (Path(temp_dir) / "outside" / "explicit.safetensors").resolve()
            outside_abs.parent.mkdir(parents=True, exist_ok=True)
            outside_abs.write_bytes(b"explicit")
            self._populate_external_anima(ext)

            with storage_env(ANIMA_DATA_DIR=ext):
                raw_config = {
                    "model_train_type": "anima-lora",
                    "pretrained_model_name_or_path": "./models/anima-base-v1.0.safetensors",
                    "vae": "./models/qwen_image_vae.safetensors",
                    "qwen3": "./models/qwen_3_06b_base.safetensors",
                    "train_data_dir": "./train",
                    "enable_reg_data": True,
                    "reg_data_dir": "./train/reg_only",
                    "output_dir": "./output",
                    "output_name": "ext_anima",
                    "logging_dir": "./logs",
                    "resume": "./output/prev_state",
                    "network_weights": str(outside_abs),
                    "base_weights": f"./models/style_lora.safetensors, {outside_abs}",
                    "sample_prompts": "./config/prompts.txt",
                    "t5xxl": "./models/t5xxl.safetensors",
                    "clip_l": "./models/clip_l.safetensors",
                    "clip_g": "./models/clip_g.safetensors",
                    "dataset_config": "./config/custom_dataset.toml",
                    "resolution": "1024,1024",
                    "enable_bucket": True,
                    "bucket_reso_steps": 16,
                    "min_bucket_reso": 256,
                    "max_bucket_reso": 2048,
                    "train_batch_size": 1,
                    "max_train_epochs": 2,
                    "gradient_accumulation_steps": 1,
                    "learning_rate": "1e-4",
                    "network_module": "networks.lora_anima",
                    "network_dim": 16,
                    "network_alpha": 16,
                    "optimizer_type": "AdamW8bit",
                    "lr_scheduler": "constant",
                    "mixed_precision": "bf16",
                    "save_precision": "bf16",
                    "cache_latents": True,
                    "cache_latents_to_disk": True,
                    "cache_text_encoder_outputs": True,
                    "cache_text_encoder_outputs_to_disk": False,
                    "enable_preview": True,
                    "preview_loras": [{"path": "./models/style_lora.safetensors", "multiplier": 0.8}],
                }

                # 1. Adapter resolves logical storage paths and leaves explicit absolute paths untouched.
                adapted, _ = adapt_config(dict(raw_config))
                self.assertEqual(
                    Path(adapted["pretrained_model_name_or_path"]),
                    (ext / "models" / "anima-base-v1.0.safetensors").resolve(),
                )
                self.assertEqual(Path(adapted["vae"]), (ext / "models" / "qwen_image_vae.safetensors").resolve())
                self.assertEqual(Path(adapted["qwen3"]), (ext / "models" / "qwen_3_06b_base.safetensors").resolve())
                self.assertEqual(Path(adapted["train_data_dir"]), (ext / "train").resolve())
                self.assertEqual(Path(adapted["reg_data_dir"]), (ext / "train" / "reg_only").resolve())
                self.assertEqual(Path(adapted["output_dir"]), (ext / "output").resolve())
                self.assertEqual(Path(adapted["logging_dir"]), (ext / "logs").resolve())
                self.assertEqual(Path(adapted["resume"]), (ext / "output" / "prev_state").resolve())
                self.assertEqual(Path(adapted["sample_prompts"]), (ext / "config" / "prompts.txt").resolve())
                self.assertEqual(Path(adapted["t5xxl"]), (ext / "models" / "t5xxl.safetensors").resolve())
                self.assertEqual(Path(adapted["clip_l"]), (ext / "models" / "clip_l.safetensors").resolve())
                self.assertEqual(Path(adapted["clip_g"]), (ext / "models" / "clip_g.safetensors").resolve())
                self.assertEqual(Path(adapted["dataset_config"]), (ext / "config" / "custom_dataset.toml").resolve())
                # Explicit absolute path preserved verbatim (modulo POSIX slash normalization in adapter).
                self.assertEqual(Path(adapted["network_weights"]), outside_abs)
                self.assertEqual(
                    [Path(p) for p in adapted["base_weights"]],
                    [(ext / "models" / "style_lora.safetensors").resolve(), outside_abs],
                )

                # 2. Preflight input file checks succeed with logical relative paths too.
                threads, error = asyncio.run(
                    sd_scripts_preflight.check_input_files(
                        {
                            "train_data_dir": "./train",
                            "reg_data_dir": "./train/reg_only",
                            "pretrained_model_name_or_path": "./models/anima-base-v1.0.safetensors",
                            "qwen3": "./models/qwen_3_06b_base.safetensors",
                            "vae": "./models/qwen_image_vae.safetensors",
                        },
                        "anima-lora",
                    )
                )
                self.assertIsNone(error)
                self.assertEqual(threads, 2)

                # 3. Step estimate, dataset config, crop preview, prompt tags, preview LoRAs all use external root.
                estimate = estimate_training_steps(
                    {
                        "model_train_type": "anima-lora",
                        "train_data_dir": "./train",
                        "resolution": "1024,1024",
                        "enable_bucket": False,
                        "train_batch_size": 1,
                        "max_train_epochs": 2,
                    }
                )
                self.assertEqual(estimate["original_images"], 2)
                self.assertEqual(estimate["repeated_samples"], 6)
                self.assertEqual(estimate["subsets"][0]["name"], "3_extchar")

                dataset_cfg = build_sd_scripts_dataset_config({"train_data_dir": "./train"}, {"3_extchar": 0.2})
                self.assertEqual(
                    Path(dataset_cfg["datasets"][0]["subsets"][0]["image_dir"]),
                    (ext / "train" / "3_extchar").resolve(),
                )

                crops = inspect_crops(
                    {
                        "model_train_type": "anima-lora",
                        "train_data_dir": "./train",
                        "resolution": "64,64",
                        "enable_bucket": False,
                    }
                )
                self.assertEqual(len(crops["items"]), 2)
                self.assertEqual(crops["items"][0]["name"], "3_extchar/a.png")

                tags = inspect_prompt_tags({"model_train_type": "anima-lora", "train_data_dir": "./train"})
                self.assertEqual(tags["image_count"], 2)
                self.assertEqual(tags["tags"][0]["tag"], "ext_tag_only")

                resolved_loras = normalize_loras(
                    [{"path": "./models/style_lora.safetensors", "multiplier": 0.7}],
                    check_files=True,
                )
                self.assertEqual(
                    Path(resolved_loras[0]["path"]),
                    (ext / "models" / "style_lora.safetensors").resolve(),
                )

                # 4. Cache scan & TE cache deletion resolve "./train" under external TRAIN_DIR.
                te_file = ext / "train" / "3_extchar" / "a_anima_te.npz"
                te_file.write_bytes(b"te")
                _, text_caches = sd_scripts_cache_files({"train_data_dir": "./train"}, "anima-lora")
                self.assertEqual(text_caches, {te_file.resolve()})
                deleted, delete_errors = delete_te_cache(["./train"])
                self.assertEqual(deleted, 1)
                self.assertEqual(delete_errors, [])
                self.assertFalse(te_file.exists())

                # 5. Full launch_sd_scripts.prepare_run resolves output_dir & writes TOML pointing to external paths.
                captured: dict = {}

                def fake_launcher(toml_file, trainer_file, gpu_ids, cpu_threads, **kwargs):
                    captured["toml_file"] = Path(toml_file)
                    captured["kwargs"] = kwargs
                    return {"status": "success", "data": {"task_id": kwargs["reserved_task"].task_id}}

                manager = TaskManager()
                task = manager.reserve_task()
                prep = TrainingPreparation(task, fake_launcher)
                launch_config = dict(raw_config)
                launch_config.pop("resume")
                launch_config.pop("t5xxl")
                launch_config.pop("clip_l")
                launch_config.pop("clip_g")
                launch_config.pop("dataset_config")
                launch_config["subset_timestep_offsets"] = {"3_extchar": 0.15}
                launch_config["preview_loras"] = []
                launch_config["enable_preview"] = False
                launch_config["sample_prompts"] = "./config/prompts.txt"

                result = asyncio.run(
                    launch_sd_scripts.prepare_run(
                        launch_config,
                        None,
                        "20261128-120000",
                        dict(launch_config),
                        prep,
                        get_profile("anima-lora"),
                    )
                )
                self.assertEqual(result["status"], "success", result)
                run_dir = Path(captured["kwargs"]["run_dir"])
                artifact_dir = Path(captured["kwargs"]["artifact_dir"])
                self.assertEqual(run_dir, artifact_dir)
                self.assertEqual(run_dir.parent, (ext / "output").resolve())
                self.assertEqual(captured["toml_file"].parent, (ext / "config" / "autosave").resolve())

                parsed_toml = tomllib.loads((run_dir / "config.toml").read_text(encoding="utf-8"))
                self.assertEqual(
                    Path(parsed_toml["pretrained_model_name_or_path"]),
                    (ext / "models" / "anima-base-v1.0.safetensors").resolve(),
                )
                self.assertEqual(Path(parsed_toml["train_data_dir"]), (ext / "train").resolve())
                self.assertEqual(Path(parsed_toml["reg_data_dir"]), (ext / "train" / "reg_only").resolve())
                self.assertEqual(Path(parsed_toml["network_weights"]), outside_abs)
                parsed_ds = tomllib.loads((run_dir / "dataset.toml").read_text(encoding="utf-8"))
                self.assertEqual(
                    Path(parsed_ds["datasets"][0]["subsets"][0]["image_dir"]),
                    (ext / "train" / "3_extchar").resolve(),
                )

    def test_preflight_does_not_fallback_to_repo_root_when_external_dir_is_empty(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ext = Path(temp_dir) / "empty_ext"
            (ext / "models").mkdir(parents=True)
            (ext / "train").mkdir(parents=True)
            with storage_env(ANIMA_DATA_DIR=ext):
                _, error = asyncio.run(
                    sd_scripts_preflight.check_input_files(
                        {
                            "train_data_dir": "./train",
                            "pretrained_model_name_or_path": "./models/anima-base-v1.0.safetensors",
                            "qwen3": "./models/qwen_3_06b_base.safetensors",
                            "vae": "./models/qwen_image_vae.safetensors",
                        },
                        "anima-lora",
                    )
                )
                self.assertIsNotNone(error)
                self.assertEqual(error["data"]["errorCode"], "datasetUnavailable")


class Krea2ExternalDataDirTests(unittest.TestCase):
    def _populate_external_krea2(self, ext: Path) -> None:
        bf16_header = {"blocks.0.attn.wq.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}
        _write_minimal_safetensors(ext / "models" / "diffusion_models" / "krea2_raw_bf16.safetensors", bf16_header)
        _write_minimal_safetensors(ext / "models" / "vae" / "qwen_image_vae.safetensors", bf16_header)
        _write_minimal_safetensors(ext / "models" / "text_encoders" / "qwen3vl_4b_bf16.safetensors", bf16_header)
        subset = ext / "train" / "2_krea_subj"
        _write_png(subset / "portrait.png")
        (subset / "portrait.txt").write_text("a krea portrait", encoding="utf-8")

    def test_krea2_validation_preflight_cache_dataset_and_launch_use_external_data_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            ext = Path(temp_dir) / "ext_krea2"
            outside_weights = (Path(temp_dir) / "outside" / "init_lora.safetensors").resolve()
            outside_weights.parent.mkdir(parents=True, exist_ok=True)
            outside_weights.write_bytes(b"lora")
            self._populate_external_krea2(ext)

            with storage_env(ANIMA_DATA_DIR=ext):
                form = _krea2_default_form()
                form["network_weights"] = str(outside_weights)
                form["subset_timestep_offsets"] = {"2_krea_subj": 0.1}
                form["enable_preview"] = False

                # Step estimation with default ./train (DreamBooth subfolder structure).
                est = estimate_training_steps(dict(form))
                self.assertEqual(est["original_images"], 1)
                self.assertEqual(est["repeated_samples"], 2)

                # Unified validation + adapt_config normalize logical paths and keep explicit absolute path.
                from backend.training.config.validation import validate_training_config

                self.assertEqual(validate_training_config(dict(form)), [])
                adapted, _ = adapt_config(dict(form))
                self.assertEqual(
                    Path(adapted["pretrained_model_name_or_path"]),
                    (ext / "models" / "diffusion_models" / "krea2_raw_bf16.safetensors").resolve(),
                )
                self.assertEqual(Path(adapted["vae"]), (ext / "models" / "vae" / "qwen_image_vae.safetensors").resolve())
                self.assertEqual(Path(adapted["text_encoder"]), (ext / "models" / "text_encoders" / "qwen3vl_4b_bf16.safetensors").resolve())
                self.assertEqual(Path(adapted["train_data_dir"]), (ext / "train").resolve())
                self.assertEqual(Path(adapted["network_weights"]), outside_weights)
                self.assertEqual(krea2_config_mod.validate_model_files(dict(form)), [])

                # Cache scan finds _krea2.npz / _krea2_te.npz under external TRAIN_DIR.
                latent_cache = ext / "train" / "2_krea_subj" / "portrait_1024x1024_krea2.npz"
                text_cache = ext / "train" / "2_krea_subj" / "portrait_krea2_te.npz"
                latent_cache.write_bytes(b"lat")
                text_cache.write_bytes(b"txt")
                self.assertEqual(
                    sd_scripts_cache_files({"train_data_dir": "./train"}, "krea2-lora"),
                    ({latent_cache.resolve()}, {text_cache.resolve()}),
                )

                # Unified launch.prepare_run resolves output_dir, writes TOML/dataset.toml, and passes --arch krea2.
                captured: dict = {}

                def fake_launcher(toml_file, trainer_file, gpu_ids, cpu_threads, **kwargs):
                    captured["toml_file"] = Path(toml_file)
                    captured["trainer_file"] = trainer_file
                    captured["kwargs"] = kwargs
                    return {"status": "success", "data": {"task_id": kwargs["reserved_task"].task_id}}

                manager = TaskManager()
                task = manager.reserve_task()
                prep = TrainingPreparation(task, fake_launcher)
                result = asyncio.run(launch.prepare_run({**form, "_cache_action": "keep"}, prep))
                self.assertEqual(result["status"], "success", result)
                self.assertEqual(captured["trainer_file"], "./amecore/cli.py")
                self.assertEqual(captured["kwargs"]["engine_id"], "amecore")
                extra_args = captured["kwargs"]["extra_args"]
                self.assertEqual(extra_args[:2], ["--arch", "krea2"])
                self.assertIn("--dataset_config", extra_args)

                run_dir = Path(captured["kwargs"]["run_dir"])
                artifact_dir = Path(captured["kwargs"]["artifact_dir"])
                self.assertEqual(run_dir, artifact_dir)
                self.assertEqual(run_dir.parent, (ext / "output").resolve())
                self.assertEqual(captured["toml_file"].parent, (ext / "config" / "autosave").resolve())

                parsed_krea_toml = tomllib.loads((run_dir / "config.toml").read_text(encoding="utf-8"))
                self.assertEqual(
                    Path(parsed_krea_toml["pretrained_model_name_or_path"]),
                    (ext / "models" / "diffusion_models" / "krea2_raw_bf16.safetensors").resolve(),
                )
                self.assertEqual(Path(parsed_krea_toml["vae"]), (ext / "models" / "vae" / "qwen_image_vae.safetensors").resolve())
                self.assertEqual(Path(parsed_krea_toml["text_encoder"]), (ext / "models" / "text_encoders" / "qwen3vl_4b_bf16.safetensors").resolve())
                self.assertEqual(Path(parsed_krea_toml["network_weights"]), outside_weights)
                self.assertEqual(parsed_krea_toml["network_module"], "amecore.lora_krea2")
                parsed_krea_ds = tomllib.loads((run_dir / "dataset.toml").read_text(encoding="utf-8"))
                self.assertEqual(
                    Path(parsed_krea_ds["datasets"][0]["subsets"][0]["image_dir"]),
                    (ext / "train" / "2_krea_subj").resolve(),
                )


class DefaultLocalInstallPreservationTests(unittest.TestCase):
    def test_unset_anima_data_dir_keeps_relative_paths_in_generated_configs(self):
        with storage_env():
            adapted, _ = adapt_config(
                {
                    "model_train_type": "anima-lora",
                    "pretrained_model_name_or_path": "./models/anima-base-v1.0.safetensors",
                    "vae": "./models/qwen_image_vae.safetensors",
                    "qwen3": "./models/qwen_3_06b_base.safetensors",
                    "train_data_dir": "./train",
                    "output_dir": "./output",
                    "logging_dir": "./logs",
                    "output_name": "local_lora",
                    "resolution": "1024,1024",
                    "network_module": "networks.lora_anima",
                    "network_dim": 16,
                    "network_alpha": 16,
                    "optimizer_type": "AdamW8bit",
                    "learning_rate": "1e-4",
                }
            )
            self.assertEqual(adapted["pretrained_model_name_or_path"], "./models/anima-base-v1.0.safetensors")
            self.assertEqual(adapted["vae"], "./models/qwen_image_vae.safetensors")
            self.assertEqual(adapted["qwen3"], "./models/qwen_3_06b_base.safetensors")
            self.assertEqual(adapted["train_data_dir"], "./train")
            self.assertEqual(adapted["output_dir"], "./output")
            self.assertEqual(adapted["logging_dir"], "./logs")

            krea_adapted, _ = adapt_config(_krea2_default_form())
            self.assertEqual(krea_adapted["pretrained_model_name_or_path"], "./models/diffusion_models/krea2_raw_bf16.safetensors")
            self.assertEqual(krea_adapted["vae"], "./models/vae/qwen_image_vae.safetensors")
            self.assertEqual(krea_adapted["text_encoder"], "./models/text_encoders/qwen3vl_4b_bf16.safetensors")
            self.assertEqual(krea_adapted["train_data_dir"], "./train")


if __name__ == "__main__":
    unittest.main()
