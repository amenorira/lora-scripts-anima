"""Unit tests for Lean Cloud Polish backend endpoints and cloud runtime fixes."""
from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import constants, launch_utils
from backend.monitor import hardware
from backend.server.routes import system as system_routes
from backend.training import checkpoint_state
from backend.training.config.musubi_krea2 import KREA2_FIELDS, validate_krea2_config
from backend.training.config.validation import validate_training_config


def _create_valid_state_dir(state_dir: Path, *, step: int | None = None) -> None:
    """Create a minimal valid Accelerate state directory accepted by resumable_state()."""
    state_dir.mkdir(parents=True, exist_ok=True)
    for name in ("random_states_0.pkl", "optimizer.bin", "scheduler.bin", "pytorch_model.bin"):
        with zipfile.ZipFile(state_dir / name, "w") as zf:
            zf.writestr("data.pkl", b"ok" * 32)
    if step is not None:
        (state_dir / "train_state.json").write_text(json.dumps({"global_step": step}), encoding="utf-8")


class SystemCloudRoutesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.repo = self.base / "repo"
        self.train = self.repo / "train"
        self.models = self.repo / "models"
        self.config = self.repo / "config"
        self.output = self.repo / "output"
        self.outside = self.base / "outside"
        for d in (self.repo / "backend", self.train, self.models, self.config, self.output, self.outside):
            d.mkdir(parents=True, exist_ok=True)

        app = FastAPI()
        app.include_router(system_routes.router, prefix="/api")
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def _patch_roots(self):
        stack = ExitStack()
        for mod in (system_routes, constants):
            stack.enter_context(patch.object(mod, "REPO_ROOT", self.repo))
            stack.enter_context(patch.object(mod, "TRAIN_DIR", self.train))
            stack.enter_context(patch.object(mod, "SD_MODELS_DIR", self.models))
            stack.enter_context(patch.object(mod, "CONFIG_DIR", self.config))
            stack.enter_context(patch.object(mod, "OUTPUT_DIR", self.output))
        return stack

    def test_get_files_state_dir_lists_only_resumable_states(self):
        run_a = self.output / "anime_lora_20261128"
        epoch_state = run_a / "anime-000002-state"
        _create_valid_state_dir(epoch_state, step=420)

        run_b = self.output / "style_run"
        step_state = run_b / "style-step000750-state"
        _create_valid_state_dir(step_state)

        # Incomplete state should be ignored
        broken_state = run_a / "anime-000003-state"
        broken_state.mkdir(parents=True)
        (broken_state / checkpoint_state.SAVE_IN_PROGRESS).touch()
        (broken_state / "train_state.json").write_text('{"global_step": 600}', encoding="utf-8")

        with self._patch_roots():
            resp = self.client.get("/api/get_files", params={"pick_type": "state-dir"})
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(payload["status"], "success")
        files = payload["data"]["files"]
        by_name = {item["name"]: item for item in files}
        self.assertEqual(set(by_name.keys()), {"anime-000002-state", "style-step000750-state"})

        ep = by_name["anime-000002-state"]
        self.assertEqual(ep["run_name"], "anime_lora_20261128")
        self.assertEqual(ep["epoch"], 2)
        self.assertEqual(ep["step"], 420)
        self.assertGreater(ep["size"], 0)
        self.assertEqual(ep["size"], ep["size_bytes"])
        self.assertTrue(ep["path"].endswith("output/anime_lora_20261128/anime-000002-state"))

        st = by_name["style-step000750-state"]
        self.assertEqual(st["run_name"], "style_run")
        self.assertEqual(st["step"], 750)
        self.assertIsNone(st["epoch"])

    def test_get_files_model_and_saved_model_exact_extensions_and_skip_noise_dirs(self):
        # Populate SD_MODELS_DIR with valid models (including uppercase extension) and false-positive names.
        for rel in (
            "base.safetensors",
            "UPPER.SAFETENSORS",
            "legacy.ckpt",
            "weights.pt",
            "lora_legacy.pth",
            "nested/sub/deep_model.pt",
            "prompts.txt",
            "optimizer.bin",
            "caption.txt",
            "concept_0001.png",
            "backup.safetensors.bak",
            "backup.pth.bak",
        ):
            target = self.models / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"data")

        # Populate OUTPUT_DIR with models, noise files, skipped dirs (sample/log/logs/*-state), and deep custom subdir.
        for rel in (
            "run1/lora.safetensors",
            "run1/lora_v2.pth",
            "run1/UPPER.SAFETENSORS",
            "run1/prompts.txt",
            "run1/optimizer.bin",
            "run1/caption.txt",
            "run1/concept_0001.png",
            "run1/sample/preview_fake.safetensors",
            "run1/log/events_fake.pt",
            "run1/logs/legacy_fake.ckpt",
            "custom/a/b/c/d/deep_lora.safetensors",
        ):
            target = self.output / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"data")
        state_dir = self.output / "run1" / "run1-000001-state"
        _create_valid_state_dir(state_dir, step=100)
        (state_dir / "model.safetensors").write_bytes(b"state-weights")
        (state_dir / "scaler.pt").write_bytes(b"state-scaler")

        with self._patch_roots():
            r_models = self.client.get("/api/get_files", params={"pick_type": "model-file"})
            r_saved = self.client.get("/api/get_files", params={"pick_type": "model-saved-file"})

        self.assertEqual(r_models.status_code, 200)
        model_names = {item["name"] for item in r_models.json()["data"]["files"]}
        self.assertEqual(
            model_names,
            {"base.safetensors", "UPPER.SAFETENSORS", "legacy.ckpt", "weights.pt", "lora_legacy.pth", "deep_model.pt"},
        )

        self.assertEqual(r_saved.status_code, 200)
        saved_names = {item["name"] for item in r_saved.json()["data"]["files"]}
        self.assertEqual(
            saved_names,
            {"lora.safetensors", "lora_v2.pth", "UPPER.SAFETENSORS", "deep_lora.safetensors"},
        )

        captured_types = []
        with ExitStack() as stack:
            stack.enter_context(patch.object(system_routes, "tk_is_available", return_value=True))
            stack.enter_context(patch.object(
                system_routes,
                "open_file_selector",
                side_effect=lambda _d, _t, ft: (captured_types.append(ft), "")[1],
            ))
            r_pick = self.client.get("/api/pick_file", params={"picker_type": "model-file"})
        self.assertEqual(r_pick.status_code, 200)
        self.assertEqual(len(captured_types), 1)
        self.assertIn("*.pth", captured_types[0][0][1])

    def test_mkdir_defaults_to_train_dir_and_enforces_security(self):
        with self._patch_roots():
            # Default parent -> TRAIN_DIR
            r = self.client.post("/api/files/mkdir", json={"parent": "", "name": "10_alice"})
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual(body["status"], "success")
            self.assertEqual(body["name"], "10_alice")
            self.assertEqual(body["path"], "./train/10_alice")
            self.assertTrue((self.train / "10_alice").is_dir())

            # Duplicate returns 409
            r_dup = self.client.post("/api/files/mkdir", json={"parent": "./train", "name": "10_alice"})
            self.assertEqual(r_dup.status_code, 409)

            # Invalid names rejected
            for bad_name in ("", "   ", ".", "..", "a..b", "a/b", "a\\b", "bad\x01name", "c:drive"):
                resp = self.client.post("/api/files/mkdir", json={"parent": "", "name": bad_name})
                self.assertEqual(resp.status_code, 400, f"Expected 400 for name={bad_name!r}")

            # Outside writable roots rejected (including REPO_ROOT and backend/ when DATA_DIR==REPO_ROOT)
            for bad_parent in (str(self.outside), str(self.repo), "./backend", "../outside"):
                resp = self.client.post("/api/files/mkdir", json={"parent": bad_parent, "name": "pwn"})
                self.assertEqual(resp.status_code, 403, f"Expected 403 for parent={bad_parent!r}")
                self.assertFalse((self.outside / "pwn").exists())

            # Allowed inside OUTPUT_DIR and SD_MODELS_DIR
            r_out = self.client.post("/api/files/mkdir", json={"parent": "./output", "name": "custom_out"})
            self.assertEqual(r_out.status_code, 200)
            self.assertTrue((self.output / "custom_out").is_dir())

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
            **{f["key"]: f["default"] for f in KREA2_FIELDS if "default" in f},
            "model_train_type": "krea2-lora",
            "dit": "./models/dit.safetensors",
            "vae": "./models/vae.safetensors",
            "text_encoder": "./models/te.safetensors",
            "train_data_dir": "./train",
            "dataset_cache_dir": "./train/.krea2-cache",
            "caption_extension": ".txt",
            "output_dir": "./output",
            "resolution": "1024,1024",
            "network_module": "networks.lora_krea2",
            "network_dim": 16,
            "network_alpha": 16,
            "optimizer_type": "AdamW8bit",
            "learning_rate": 1e-4,
            "krea_training_duration_mode": "epochs",
            "max_train_epochs": 1,
            "output_name": "valid_krea",
        }
        self.assertEqual(validate_training_config(dict(base_sd)), [])
        self.assertEqual(validate_krea2_config(dict(base_krea)), [])
        for bad_name in ("bad/name", "bad:name", "bad*name", ".", "..", "a\nb"):
            sd_err = validate_training_config({**base_sd, "output_name": bad_name})
            krea_err = validate_krea2_config({**base_krea, "output_name": bad_name})
            self.assertTrue(any(e.startswith("output_name:") for e in sd_err), bad_name)
            self.assertTrue(any(e.startswith("output_name:") for e in krea_err), bad_name)

    def test_external_data_dir_does_not_bypass_writable_root_confinement(self):
        ext_data = self.base / "ext_data"
        ext_train = ext_data / "train"
        ext_models = ext_data / "models"
        ext_config = ext_data / "config"
        ext_output = ext_data / "output"
        ext_logs = ext_data / "logs"
        for d in (ext_train, ext_models, ext_config, ext_output, ext_logs):
            d.mkdir(parents=True, exist_ok=True)

        with ExitStack() as stack:
            stack.enter_context(patch.object(system_routes, "REPO_ROOT", self.repo))
            stack.enter_context(patch.object(system_routes, "TRAIN_DIR", ext_train))
            stack.enter_context(patch.object(system_routes, "SD_MODELS_DIR", ext_models))
            stack.enter_context(patch.object(system_routes, "CONFIG_DIR", ext_config))
            stack.enter_context(patch.object(system_routes, "OUTPUT_DIR", ext_output))

            # Mkdir escaping TRAIN_DIR into DATA_DIR root or LOGS_DIR MUST be 403
            for bad_parent in ("train/..", str(ext_data), str(ext_logs)):
                r_mk = self.client.post("/api/files/mkdir", json={"parent": bad_parent, "name": "escaped"})
                self.assertEqual(r_mk.status_code, 403, f"Expected 403 mkdir in {bad_parent!r}")
                self.assertFalse((ext_data / "escaped").exists())

            # Normal mkdir inside external TRAIN_DIR works cleanly
            r_ok_mk = self.client.post("/api/files/mkdir", json={"parent": "", "name": "cloud_ds"})
            self.assertEqual(r_ok_mk.status_code, 200)
            self.assertTrue((ext_train / "cloud_ds").is_dir())


class HardwareCgroupMemoryTests(unittest.TestCase):
    def test_cgroup_v2_finite_limit_overrides_bare_metal_host_ram(self):
        with tempfile.TemporaryDirectory() as td:
            v2 = Path(td) / "v2"
            v1 = Path(td) / "v1"
            v2.mkdir()
            limit = 16 * 1024**3
            used = 4 * 1024**3
            (v2 / "memory.max").write_text(f"{limit}\n", encoding="utf-8")
            (v2 / "memory.current").write_text(f"{used}\n", encoding="utf-8")

            res = hardware._read_cgroup_memory(v2_dir=v2, v1_dir=v1, host_total=128 * 1024**3)
            self.assertEqual(res, (used, limit))

            # Unlimited ("max") returns None
            (v2 / "memory.max").write_text("max\n", encoding="utf-8")
            self.assertIsNone(hardware._read_cgroup_memory(v2_dir=v2, v1_dir=v1, host_total=128 * 1024**3))

            # Limit >= host_total returns None
            (v2 / "memory.max").write_text(f"{256 * 1024**3}\n", encoding="utf-8")
            self.assertIsNone(hardware._read_cgroup_memory(v2_dir=v2, v1_dir=v1, host_total=128 * 1024**3))


class LaunchUtilsAndCloudPolishTests(unittest.TestCase):
    def test_check_environment_checks_separate_output_and_models_mounts(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = base / "ws"
            out = base / "drive_out"
            models = base / "drive_models"
            for d in (ws, out, models):
                d.mkdir()

            devs = {str(ws): 1, str(out): 2, str(models): 3}
            frees = {str(ws): 50 * 1024**3, str(out): 5 * 1024**3, str(models): 20 * 1024**3}

            def fake_stat(p, **_kwargs):
                return SimpleNamespace(st_dev=devs[str(p)])

            def fake_usage(p):
                return SimpleNamespace(free=frees[str(p)], total=100 * 1024**3, used=0)

            import backend.constants as constants

            with patch.object(launch_utils, "_ENV_CHECKED", False), \
                 patch.object(launch_utils, "base_dir_path", return_value=ws), \
                 patch.object(constants, "OUTPUT_DIR", out), \
                 patch.object(constants, "SD_MODELS_DIR", models), \
                 patch.object(launch_utils.os, "stat", side_effect=fake_stat), \
                 patch.object(launch_utils.shutil, "disk_usage", side_effect=fake_usage), \
                 patch.object(launch_utils.log, "error") as log_err, \
                 patch.object(launch_utils.log, "warning") as log_warn:
                free_gb = launch_utils.check_environment()

            self.assertEqual(free_gb, 50)
            self.assertEqual(log_err.call_count, 1)
            self.assertIn("output", str(log_err.call_args))
            self.assertEqual(log_warn.call_count, 1)
            self.assertIn("models", str(log_warn.call_args))


if __name__ == "__main__":
    unittest.main()
