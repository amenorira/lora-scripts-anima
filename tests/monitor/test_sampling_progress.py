"""Tests for preview-image sampling progress parsing and monitor integration."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from backend.monitor import live_snapshot, monitor
from backend.monitor.run_control import TrainingControl
from backend.monitor.training import (
    detect_non_fatal_sample_error,
    parse_activity_update,
    parse_log_progress,
    parse_sampling_update,
)
from backend.training.preview.prompt_file import count_scheduled_prompts


class SamplingLogParserTests(unittest.TestCase):
    def test_denoising_steps_bar_does_not_pollute_training_progress(self):
        lines = [
            "steps:  10%|#---------| 100/1000 [01:40<10:00, 1.00s/it, avr_loss=0.145]",
            "generating sample images at step / サンプル画像生成 ステップ: 100",
            "prompt: a landscape",
            "Denoising steps:  40%|####------| 12/30 [00:02<00:03, 6.0it/s]",
        ]
        train_progress = parse_log_progress(lines)
        self.assertEqual(train_progress["step"], 100)
        self.assertEqual(train_progress["total_steps"], 1000)
        self.assertEqual(train_progress["percent"], 10.0)
        self.assertEqual(train_progress["speed"], "1.00s/it")
        self.assertEqual(train_progress["eta"], "10:00")

        # Native status mode also ignores Denoising steps when extracting speed/eta
        native = {"step": 100, "total_steps": 1000, "percent": 10.0}
        native_progress = parse_log_progress(lines, native=native)
        self.assertEqual(native_progress["speed"], "1.00s/it")
        self.assertEqual(native_progress["eta"], "10:00")

    def test_anima_multi_prompt_sampling_and_exit(self):
        lines = [
            "steps:   3%|#---------| 50/2000 [00:50<32:00, 1.00s/it, avr_loss=0.123]",
            "2026-12-09 13:52:19 INFO     Generating sample images at step 50  anima_train_utils.py:488",
            "2026-12-09 13:52:19 INFO       prompt: 1girl, solo, size: 832x1216, steps: 30",
            "Sampling:  60%|######----| 18/30 [00:03<00:02,  5.49it/s]",
        ]
        state, starts = parse_sampling_update(lines)
        self.assertEqual(starts, 1)
        self.assertEqual(state, {
            "phase": "sampling",
            "image_index": 1,
            "step": 18,
            "total_steps": 30,
            "train_step": 50,
        })

        # Reaching final step / solver completion switches to decoding
        state, starts = parse_sampling_update(
            [
                "Sampling: 100%|##########| 30/30 [00:05<00:00,  5.48it/s]",
                "2026-12-09 13:52:25 INFO     Preview finished / 预览采样完成: steps=30, model evaluations=30",
            ],
            state=state,
        )
        self.assertEqual(starts, 0)
        self.assertEqual(state["phase"], "decoding")
        self.assertEqual(state["step"], 30)

        # Next prompt advances image_index and resets step count
        state, _ = parse_sampling_update(
            [
                "2026-12-09 13:52:26 INFO       prompt: 1girl, night sky, size: 832x1216, steps: 30",
                "Sampling:  20%|##--------| 6/30 [00:01<00:04,  5.48it/s]",
            ],
            state=state,
        )
        self.assertEqual(state["phase"], "sampling")
        self.assertEqual(state["image_index"], 2)
        self.assertEqual(state["step"], 6)

        # Epoch increment or next training step clears sampling state
        for line in ("epoch 2/40", "steps:   3%|#---------| 51/2000 [01:01<35:00, 1.05s/it]"):
            self.assertEqual(parse_sampling_update([line], state=state), (None, 0))

    def test_sdxl_and_musubi_formats_ignore_negative_prompt_and_loading_bars(self):
        lines = [
            "generating sample images at step / サンプル画像生成 ステップ: 100",
            "prompt: a landscape",
            "negative_prompt: blurry, lowres",
            "Loading model.safetensors:  50%|#####-----| 50/100 [00:01<00:01]",
            "Denoising steps:  40%|####------| 12/30 [00:02<00:03, 6.0it/s]",
        ]
        state, _ = parse_sampling_update(lines)
        self.assertEqual(state["image_index"], 1)
        self.assertEqual(state["step"], 12)
        self.assertEqual(state["total_steps"], 30)

        # Unnamed tqdm bar (Flux / SDXL) also updates progress
        state, _ = parse_sampling_update([" 80%|########--| 24/30 [00:04<00:01]"], state=state)
        self.assertEqual(state["step"], 24)

    def test_multi_process_omits_image_counts_and_keeps_step_progress(self):
        lines = [
            "Generating sample images at step 50",
            "  prompt: prompt a",
            "  prompt: prompt b",
            "Sampling:  50%|#####-----| 10/20 [00:02<00:02]",
        ]
        state, _ = parse_sampling_update(lines, multi_process=True)
        self.assertEqual(state["image_index"], 0)
        self.assertEqual(state["step"], 10)
        self.assertEqual(state["total_steps"], 20)

    def test_count_scheduled_prompts_supports_txt_json_and_toml(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            txt = root / "prompts.txt"
            txt.write_text(
                "\n".join([
                    "# comment",
                    "",
                    "1girl --w 832 --h 1216 --s 30",
                    "overridden --s 0 --s 20",
                    "reserved prompt --s 0",
                    # sd-scripts line format only parses --s, not --sample_steps
                    "non-reserved flag --sample_steps 0 --d 1",
                ]),
                encoding="utf-8",
            )
            self.assertEqual(count_scheduled_prompts(txt), 3)

            js = root / "prompts.json"
            js.write_text('[{"prompt":"a","sample_steps":30},{"prompt":"b"},{"prompt":"c","sample_steps":0}]', encoding="utf-8")
            self.assertEqual(count_scheduled_prompts(js), 2)

            tm = root / "prompts.toml"
            tm.write_text(
                "[prompt]\nwidth = 1024\n\n"
                "[[prompt.subset]]\nprompt = 'a'\n\n"
                "[[prompt.subset]]\nprompt = 'b'\nsample_steps = 25\n\n"
                "[[prompt.subset]]\nprompt = 'c'\nsample_steps = 0\n",
                encoding="utf-8",
            )
            self.assertEqual(count_scheduled_prompts(tm), 2)


class MonitorSamplingIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_prompt_file_changes_apply_only_to_the_next_live_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.txt"
            (path.parent / "manifest.json").write_text(json.dumps({"preview_prompts": [{"prompt": p} for p in "abc"]}))
            (path.parent / "status.json").write_text('{"schema_version":1,"state":"running"}')
            for profile, expected in (("moss-image-lora", 2), ("krea2-lora", 3)):
                inst = monitor.TaskMonitor()
                record = {"run_path": tmp, "extra": {"profile_id": profile}}
                ctrl = TrainingControl(Path(tmp), False) if profile == "moss-image-lora" else None
                path.write_text("cat\ndog\nbird\n", encoding="utf-8")
                log = Path(tmp) / "train_87654321.log"
                log.write_text("Generating sample images at step 50\nprompt: cat\n", encoding="utf-8")
                with (
                    self.subTest(profile=profile),
                    patch.object(monitor, "find_run_record_by_task_id", return_value=record),
                    patch.object(monitor, "read_run_config", return_value={"sample_prompts": str(path)}),
                    patch.object(monitor.tm, "get_task", return_value=SimpleNamespace(control=ctrl)),
                    patch.object(inst, "_collect_tb_incremental", new_callable=AsyncMock),
                    patch.object(inst, "_collect_artifact_update", new_callable=AsyncMock),
                    patch.object(inst, "_update_console_progress"),
                    patch.object(monitor.realtime_hub, "publish", new_callable=AsyncMock),
                    patch.object(monitor, "count_scheduled_prompts", wraps=count_scheduled_prompts) as count,
                ):
                    await inst._collect_task_data("87654321")
                    self.assertEqual(inst.latest_progress("87654321")["sampling"]["image_total"], 3)
                    path.write_text("cat\ndog\nbird --s 0\n", encoding="utf-8")
                    with log.open("a", encoding="utf-8") as stream:
                        stream.write("prompt: dog\n")
                    await inst._collect_task_data("87654321")
                    self.assertEqual(inst.latest_progress("87654321")["sampling"]["image_total"], 3)
                    self.assertEqual(count.call_count, 1)
                    with log.open("a", encoding="utf-8") as stream:
                        stream.write("Generating sample images at step 100\nprompt: cat\n")
                    await inst._collect_task_data("87654321")
                    self.assertEqual(inst.latest_progress("87654321")["sampling"]["image_total"], expected)
                    self.assertEqual(count.call_count, 2 if ctrl else 1)

    def test_two_fast_batches_in_one_poll_keep_only_unsaved_manual_decoding(self):
        inst = monitor.TaskMonitor()
        snap = {"state": "running", "last_sample_time": None, "manual_sample_pending": True}
        inst._advance_sampling_progress("fast", None, snap, {})
        start = "Generating sample images at step 50"
        done = "Sampling: 100%|##########| 1/1 [00:01<00:00]"
        delta = {"lines": [start, "prompt: scheduled", done, start, "prompt: manual", done]}
        snap["last_sample_time"] = 1000
        current, changed = inst._advance_sampling_progress("fast", delta, snap, {"step": 50})
        self.assertTrue(changed)
        self.assertEqual(current["phase"], "decoding")
        inst._merge_progress("fast", {"sampling": current})
        snap.update(last_sample_time=1001, manual_sample_pending=False)
        self.assertEqual(inst._advance_sampling_progress("fast", None, snap, {}), (None, True))

        # If both commands already finished before the poll, don't revive decoding.
        inst._advance_sampling_progress("finished", None, snap, {})
        snap.update(last_sample_time=1002)
        self.assertEqual(inst._advance_sampling_progress("finished", delta, snap, {}), (None, False))

    async def test_consecutive_scheduled_then_manual_sampling_in_same_poll_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            rc_dir = root / "log" / ".run-control"
            rc_dir.mkdir(parents=True)
            (rc_dir / "manifest.json").write_text(
                json.dumps({
                    "run_id": "r1",
                    "training": {"num_processes": 1},
                    "preview_prompts": [
                        {"prompt": "p1", "sample_steps": 30},
                        {"prompt": "p2", "sample_steps": 30},
                        {"prompt": "reserved", "sample_steps": 0},
                    ],
                }),
                encoding="utf-8",
            )
            status_path = rc_dir / "status.json"

            def write_status(step=50, saved_at=None):
                status = {
                    "schema_version": 1, "run_id": "r1", "state": "running",
                    "progress": {"global_step": step, "max_train_steps": 200},
                    "last_sample": {"time": saved_at, "step": 50} if saved_at else None,
                }
                status_path.write_text(json.dumps(status), encoding="utf-8")

            write_status()
            ctrl = TrainingControl(rc_dir, multi_process=False)
            self.assertEqual(ctrl.monitor_snapshot()["prompt_total"], 2)

            inst = monitor.TaskMonitor()
            events = []

            async def fake_publish(topic, event_type, payload):
                if event_type == "task.progress":
                    events.append(payload["data"])

            async def tick(*lines):
                if lines:
                    with (root / "train_12345678.log").open("a", encoding="utf-8") as log:
                        log.write("\n".join(lines) + "\n")
                before = len(events)
                await inst._collect_task_data("12345678")
                self.assertEqual(len(events), before + 1)
                return events[-1]

            fake_task = SimpleNamespace(control=ctrl)
            record = {"run_path": str(root), "artifact_available": False}

            with (
                patch.object(monitor, "find_run_record_by_task_id", return_value=record),
                patch.object(monitor, "read_run_config", return_value={"output_name": "demo"}),
                patch.object(monitor.tm, "get_task", return_value=fake_task),
                patch.object(inst, "_collect_tb_incremental", new_callable=AsyncMock),
                patch.object(inst, "_collect_artifact_update", new_callable=AsyncMock),
                patch.object(inst, "_update_console_progress"),
                patch.object(monitor.realtime_hub, "publish", side_effect=fake_publish),
            ):
                event = await tick("Generating sample images at step 50", "prompt: p1",
                                   "Sampling:  90%|#########-| 27/30 [00:05<00:00]")
                self.assertEqual(event["sampling"], {
                    "phase": "sampling", "image_index": 1, "image_total": 2, "step": 27, "total_steps": 30,
                })

                # Tick 2: scheduled saved + manual started in same tick
                ctrl.name = "1_sample.json"
                ctrl.action = "sample"
                ctrl.command_run_id = "r1"
                write_status(saved_at=1000)
                event = await tick("Sampling: 100%|##########| 30/30 [00:05<00:00]",
                                   "Generating sample images at step 50", "prompt: manual",
                                   "Sampling:  10%|#---------| 3/30 [00:00<00:05]")
                self.assertEqual(event["sampling"], {
                    "phase": "sampling", "image_index": 1, "image_total": None, "step": 3, "total_steps": 30,
                })

                event = await tick("Sampling:  60%|######----| 18/30 [00:03<00:02]")
                self.assertEqual(event["sampling"]["step"], 18)
                write_status(saved_at=1010)
                self.assertIsNone((await tick())["sampling"])
                write_status(step=51, saved_at=1010)
                event = await tick("steps:  26%|###-------| 51/200 [01:02<03:00, 1.00s/it]")
                self.assertEqual(event["step"], 51)
                self.assertIsNone(event["sampling"])

    async def test_live_snapshot_uses_task_monitor_as_single_sampling_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            root.mkdir()
            record = {
                "run_path": str(root),
                "artifact_path": str(root),
                "run_dir": "output/run",
                "artifact_dir": "output/run",
                "artifact_available": False,
                "artifact_external": False,
                "preview_enabled": True,
                "gpu_processes": 1,
                "extra": {},
            }
            fake_live_progress = {
                "log_total": 3,
                "log_lines": [
                    "Generating sample images at step 50",
                    "  prompt: stale tail prompt",
                    "Sampling:  60%|######----| 18/30 [00:03<00:02]",
                ],
                "step": 50,
                "total_steps": 200,
                "percent": 25.0,
            }
            with (
                patch.object(live_snapshot, "find_run_record_by_task_id", return_value=record),
                patch.object(live_snapshot, "read_tensorboard_loss", return_value=[]),
                patch.object(live_snapshot, "has_dataset_diagnostics", return_value=False),
                patch.object(live_snapshot, "read_run_config", return_value={}),
                patch.object(live_snapshot, "newest_previews", return_value=[]),
                patch.object(live_snapshot, "read_run_log_progress", return_value=fake_live_progress),
                patch.object(live_snapshot.task_monitor, "live_log", return_value=object()),
                patch.object(live_snapshot.task_monitor, "latest_progress", return_value={"step": 50, "sampling": None}),
            ):
                snap = await live_snapshot.build_live_monitor_snapshot(
                    tasks=[{"id": "task-1", "status": "RUNNING"}],
                    detail=True,
                )
            # Does not re-parse stale tail lines independently of task_monitor
            self.assertIsNone(snap["sampling"])

            # SDXL torch_compile=True activates compiling phase in live_snapshot fallback before step 1
            sdxl_start_progress = {
                "log_total": 2,
                "log_lines": ["running training / 学習開始", "epoch 1/10"],
                "step": 0,
                "total_steps": 200,
                "percent": 0.0,
            }
            with (
                patch.object(live_snapshot, "find_run_record_by_task_id", return_value=record),
                patch.object(live_snapshot, "read_tensorboard_loss", return_value=[]),
                patch.object(live_snapshot, "has_dataset_diagnostics", return_value=False),
                patch.object(live_snapshot, "read_run_config", return_value={"torch_compile": True}),
                patch.object(live_snapshot, "newest_previews", return_value=[]),
                patch.object(live_snapshot, "read_run_log_progress", return_value=sdxl_start_progress),
                patch.object(live_snapshot.task_monitor, "live_log", return_value=object()),
                patch.object(live_snapshot.task_monitor, "latest_progress", return_value={"step": 0, "sampling": None}),
            ):
                snap_sdxl = await live_snapshot.build_live_monitor_snapshot(
                    tasks=[{"id": "task-1", "status": "RUNNING"}],
                    detail=True,
                )
            self.assertEqual(snap_sdxl["activity"]["phase"], "compiling")

    def test_transient_status_read_failure_and_fast_decoding_handoff_preserve_sampling(self):
        inst = monitor.TaskMonitor()
        # Tick 1: scheduled 2-image pass starts, status already has an old last_sample_time
        snap_1 = {
            "state": "running", "prompt_total": 2, "multi_process": False,
            "last_sample_time": 1000.0, "manual_sample_pending": False,
        }
        delta_1 = {
            "lines": [
                "Generating sample images at step 50",
                "  prompt: p1",
                "Sampling:  50%|#####-----| 15/30 [00:02<00:02]",
            ],
            "reset": False,
        }
        s1, _ = inst._advance_sampling_progress("t1", delta_1, snap_1, {"step": 50})
        inst._last_progress["t1"] = {"sampling": s1}
        self.assertEqual(s1, {"phase": "sampling", "image_index": 1, "image_total": 2, "step": 15, "total_steps": 30})

        # Tick 2: transient status.json read failure returns empty dict
        s2, _ = inst._advance_sampling_progress("t1", None, {}, {})
        inst._last_progress["t1"] = {"sampling": s2}
        self.assertEqual(s2["step"], 15)

        # Tick 3: status.json recovers with the SAME old timestamp (1000.0) -> must NOT clear!
        s3, _ = inst._advance_sampling_progress("t1", None, snap_1, {"step": 50})
        inst._last_progress["t1"] = {"sampling": s3}
        self.assertEqual(s3["step"], 15)

        # Tick 4: previous pass saves (2000.0) AND fast new round already reaches decoding in same tick
        snap_4 = {**snap_1, "last_sample_time": 2000.0, "manual_sample_pending": True}
        delta_4 = {
            "lines": [
                "Sampling: 100%|##########| 30/30 [00:05<00:00]",
                "Generating sample images at step 50",
                "  prompt: fast manual",
                "Sampling: 100%|##########| 10/10 [00:01<00:00]",
            ],
            "reset": False,
        }
        s4, _ = inst._advance_sampling_progress("t1", delta_4, snap_4, {"step": 50})
        self.assertEqual(s4, {"phase": "decoding", "image_index": 1, "image_total": None, "step": 10, "total_steps": 10})

    def test_queued_manual_command_during_scheduled_batch_does_not_force_total_to_one(self):
        inst = monitor.TaskMonitor()
        snap = {
            "state": "running", "prompt_total": 2, "multi_process": False,
            "last_sample_time": None, "manual_sample_pending": True,
        }
        delta = {
            "lines": [
                "Generating sample images at step 50",
                "  prompt: sched 1",
                "Sampling:  33%|###-------| 10/30 [00:01<00:02]",
            ],
            "reset": False,
        }
        s, _ = inst._advance_sampling_progress("t2", delta, snap, {"step": 50})
        self.assertIsNone(s["image_total"])
        self.assertEqual(s["step"], 10)


class TrainingActivityAndEpochTests(unittest.TestCase):
    def test_sd_scripts_full_lifecycle_activities_and_fp8_quantization(self):
        st = parse_activity_update(["read caption:  70%|#######---| 140/200 [00:01<00:00]"])
        self.assertEqual(st, {"phase": "reading_captions", "current": 140, "total": 200, "percent": 70, "unit": "items"})

        st = parse_activity_update(["caching latents...", " 75%|#######---| 36/48 [00:08<00:02]"], state=st)
        self.assertEqual(st, {"phase": "caching_latents", "current": 36, "total": 48, "percent": 75, "unit": "items"})

        st = parse_activity_update([
            "Loading Qwen3 text encoder from /models/qwen3_0.6b.safetensors",
            "Loading qwen3_0.6b.safetensors:  45%|####5-----| 120/268 [00:01<00:01]",
        ], state=st)
        self.assertEqual(st, {"phase": "loading_text_encoder", "current": 120, "total": 268, "percent": 45, "unit": "percent"})

        st = parse_activity_update(["Loading MOSS-Image text encoder (Qwen3.5-9B)..."], state=st)
        self.assertEqual(st["phase"], "loading_text_encoder")

        st = parse_activity_update([
            "Loading Anima DiT model with attn_mode=sdpa...",
            "Loading anima.safetensors:  78%|#######---| 78/100 [00:04<00:01]",
        ], state=st)
        self.assertEqual(st, {"phase": "loading_model", "current": 78, "total": 100, "percent": 78, "unit": "percent"})

        # After safetensors finishes at 100%, an unlabeled key tqdm transitions to FP8 quantization.
        st = parse_activity_update([
            "Loading anima.safetensors: 100%|##########| 100/100 [00:05<00:00]",
            " 62%|######----| 148/240 [00:03<00:02]",
        ], state=st)
        self.assertEqual(st, {"phase": "quantizing_fp8", "current": 148, "total": 240, "percent": 62, "unit": "percent"})

        # Compiled mode shows compiling phase before step 1, then clears on step > 0.
        st = parse_activity_update(["running training / 学習開始"], state=st, compiled=True)
        self.assertEqual(st["phase"], "compiling")
        st = parse_activity_update(["steps:   1%|----------| 1/1000 [00:12<03:00:00]"], state=st, compiled=True)
        self.assertIsNone(st)

        # Checkpoint save appears during disk write and clears on model saved or next epoch header.
        st = parse_activity_update(["saving checkpoint: output/demo.safetensors"], state=st)
        self.assertEqual(st["phase"], "saving_checkpoint")
        st = parse_activity_update(["model saved."], state=st)
        self.assertIsNone(st)

        st = parse_activity_update(["saving checkpoint: output/demo-000001.safetensors", "epoch 2/10"], state=st)
        self.assertIsNone(st)

        st = parse_activity_update(["saving last state."], state=st)
        self.assertEqual(st["phase"], "saving_state")
        st = parse_activity_update(["training finished"], state=st)
        self.assertIsNone(st)

    def test_sdxl_checkpoint_diffusers_and_external_vae_loading(self):
        # Checkpoint path: process -> checkpoint -> UNet -> dual text encoders -> built-in VAE -> external VAE
        st = parse_activity_update(["loading model for process 0/1"])
        self.assertEqual(st["phase"], "loading_model")
        st = parse_activity_update(["load StableDiffusion checkpoint: /models/sdxl_base.safetensors"], state=st)
        self.assertEqual(st["phase"], "loading_model")
        st = parse_activity_update(["building U-Net", "loading U-Net from checkpoint"], state=st)
        self.assertEqual(st["phase"], "loading_model")
        st = parse_activity_update(["building text encoders"], state=st)
        self.assertEqual(st["phase"], "loading_text_encoder")
        st = parse_activity_update(["loading text encoders from checkpoint"], state=st)
        self.assertEqual(st["phase"], "loading_text_encoder")
        st = parse_activity_update(["building VAE", "loading VAE from checkpoint"], state=st)
        self.assertEqual(st["phase"], "loading_vae")
        st = parse_activity_update(["load VAE: /models/sdxl_vae.safetensors"], state=st)
        self.assertEqual(st["phase"], "loading_vae")

        # Diffusers pretrained directory with pipeline components tqdm keeps loading_model + percent
        st = parse_activity_update([
            "load Diffusers pretrained models: stabilityai/stable-diffusion-xl-base-1.0, variant=fp16",
            "Loading pipeline components...:  57%|#####7----| 4/7 [00:02<00:01]",
        ])
        self.assertEqual(st, {"phase": "loading_model", "current": 4, "total": 7, "percent": 57, "unit": "percent"})

    def test_krea2_streaming_cache_and_turbo_weight_swap(self):
        # Real Krea 2 latent cache log sequence: singular "latent cache" -> VAE load -> cache_latents:Encoding dataset -> stream tqdm
        st = parse_activity_update(["[Krea 2 cache] latent cache / 图像 Latent 缓存"])
        self.assertEqual(st["phase"], "caching_latents")
        st = parse_activity_update(["INFO:__main__:Loading VAE model from /m/ae.safetensors"], state=st)
        self.assertEqual(st["phase"], "loading_vae")
        st = parse_activity_update([
            "INFO:musubi_tuner.cache_latents:Encoding dataset [0]",
            "12it [00:05, 2.34it/s]",
            "Saving cache for item img12 at /c/img12.safetensors, latents shape: torch.Size([16, 1, 128, 128])",
        ], state=st)
        self.assertEqual(st, {"phase": "caching_latents", "current": 12, "total": None, "percent": None, "unit": "batches"})

        st = parse_activity_update([
            "INFO:musubi_tuner.krea2_train_network:cache Text Encoder outputs for sample prompt: /tmp/prompts.txt",
        ], state=st)
        self.assertEqual(st["phase"], "encoding_prompts")

        st = parse_activity_update([
            "2026-12-09 13:52:19 INFO       cache TE outputs for: 1girl, saving checkpoint: test, running training",
            "INFO:musubi_tuner.training.trainer_base:prompt: running training",
            "INFO:musubi_tuner.training.trainer_base:negative_prompt: training finished",
        ], state=st)
        self.assertEqual(st["phase"], "encoding_prompts")

        st = parse_activity_update([
            "[Krea 2 cache] text encoder cache / 文本编码缓存",
            "INFO:musubi_tuner.krea2_cache_text_encoder_outputs:Item 0: track_01, prompt: athlete running training outdoors, model saved",
            " 50%|#####-----| 8/16 [00:04<00:04]",
        ], state=st)
        self.assertEqual(st, {"phase": "caching_text", "current": 8, "total": 16, "percent": 50, "unit": "items"})

        st = parse_activity_update(["Loading Krea 2 text encoder (Qwen3-VL) weights from /m/te.safetensors"], state=st)
        self.assertEqual(st["phase"], "loading_text_encoder")

        st = parse_activity_update([
            "Loading FLUX.2 AE weights from /m/ae.safetensors",
            "Loading ae.safetensors:  60%|######----| 60/100 [00:01<00:01]",
        ], state=st)
        self.assertEqual(st, {"phase": "loading_vae", "current": 60, "total": 100, "percent": 60, "unit": "percent"})

        st = parse_activity_update(["Loading Krea 2 DiT weights from /m/dit.safetensors"], state=st)
        self.assertEqual(st["phase"], "loading_model")

        st = parse_activity_update([
            "Krea 2: loading Turbo weights for sampling (M2, GPU-direct) from turbo.safetensors",
            "Loading turbo.safetensors:  64%|######----| 64/100 [00:02<00:01]",
        ], state=st)
        self.assertEqual(st["phase"], "turbo_loading")
        self.assertEqual(st["percent"], 64)

        # Integrated sampling -> turbo_restoring handoff without run_control last_sample_time
        inst = monitor.TaskMonitor()
        inst._last_progress["k2"] = {"step": 100}
        samp, _ = inst._advance_sampling_progress(
            "k2",
            {"lines": ["Generating sample images at step 100", "prompt: cat", "Denoising steps: 100%|##########| 8/8 [00:02<00:00]"], "reset": False},
            {},
            {"step": 100},
        )
        self.assertEqual(samp["phase"], "decoding")
        inst._last_progress["k2"]["sampling"] = samp

        restore_delta = {
            "lines": [
                "Krea 2: restoring RAW weights after sampling (M2)",
                "Loading raw.safetensors:  45%|####5-----| 45/100 [00:01<00:01]",
            ],
            "reset": False,
        }
        samp2, _ = inst._advance_sampling_progress("k2", restore_delta, {}, {"step": 100})
        self.assertIsNone(samp2)
        act2, _, _, _ = inst._advance_activity_progress("k2", restore_delta, {}, {"step": 100}, samp2, False)
        self.assertEqual(act2, {"phase": "turbo_restoring", "current": 45, "total": 100, "percent": 45, "unit": "percent"})
        inst._last_progress["k2"]["activity"] = act2

        done_delta = {"lines": ["Krea 2: RAW weights restored"], "reset": False}
        act3, _, _, _ = inst._advance_activity_progress("k2", done_delta, {}, {"step": 100}, None, False)
        self.assertIsNone(act3)

    def test_parse_log_progress_extracts_steps_per_epoch_and_non_fatal_warning_lifecycle(self):
        prog = parse_log_progress([
            "  num batches per epoch / 1epochのバッチ数: 105",
            "  gradient accumulation steps / 勾配を合計するステップ数 = 2",
            "steps:  10%|#---------| 53/530 [01:00<09:00, 1.13s/it]",
        ])
        self.assertEqual(prog["steps_per_epoch"], 53)

        self.assertIsNotNone(detect_non_fatal_sample_error(["Preview prompt encoding failed"]))

        inst = monitor.TaskMonitor()
        inst._last_progress["w1"] = {"step": 50}
        act, _, warn, warn_changed = inst._advance_activity_progress(
            "w1",
            {"lines": ["Preview prompt encoding failed"], "error_line": 688, "total": 688, "reset": False},
            {"state": "running"},
            {"step": 50},
            None,
            False,
        )
        self.assertIsNone(act)
        self.assertTrue(warn_changed)
        self.assertEqual(warn["kind"], "sample_failed")
        self.assertEqual(warn["line"], 688)
        inst._merge_progress("w1", {"non_fatal_warning": warn})

        # Next successful sample save auto-clears the warning.
        _, _, warn2, warn_changed2 = inst._advance_activity_progress(
            "w1",
            {"lines": [], "reset": False},
            {"state": "running"},
            {"step": 50},
            None,
            True,
        )
        self.assertTrue(warn_changed2)
        self.assertIsNone(warn2)

    def test_step_zero_activity_recovery_and_warning_line_precision(self):
        # Prompt text containing "preview" and "failed" (with or without logger prefix) must not trigger warning.
        self.assertIsNone(detect_non_fatal_sample_error([
            "  prompt: preview of a failed experiment",
            "INFO:musubi_tuner.training.trainer_base:prompt: Preview prompt encoding failed",
        ]))

        # Exact line calculation from delta offset + index for WARNING-level sample error.
        inst = monitor.TaskMonitor()
        inst._last_progress["w2"] = {"step": 50}
        _, _, warn, _ = inst._advance_activity_progress(
            "w2",
            {
                "offset": 500,
                "lines": ["INFO ok", "WARNING Preview CUDA cleanup failed", "INFO after"],
                "error_line": 12,
                "total": 503,
                "reset": False,
            },
            {"state": "running"},
            {"step": 50},
            None,
            False,
        )
        self.assertEqual(warn["line"], 502)

        # sample_at_first (step 0) finishing must resume compiling/warming_up, not regress to starting.
        inst2 = monitor.TaskMonitor()
        inst2._sampling_meta["s0"] = {"compiled": True}
        inst2._last_progress["s0"] = {"step": 0}
        act1, _, _, _ = inst2._advance_activity_progress(
            "s0",
            {"lines": ["running training / 学習開始"], "reset": False},
            {"state": "running"},
            {"step": 0},
            {"phase": "sampling", "image_index": 1, "step": 1, "total_steps": 10},
            False,
        )
        self.assertIsNone(act1)
        act2, _, _, _ = inst2._advance_activity_progress(
            "s0",
            {"lines": ["Krea 2: restoring RAW weights after sampling (M1)", "Krea 2: RAW weights restored"], "reset": False},
            {"state": "running"},
            {"step": 0},
            None,
            True,
        )
        self.assertEqual(act2["phase"], "compiling")

        # Standalone cache completion at step 0 must stay cleared instead of flashing back to starting.
        inst3 = monitor.TaskMonitor()
        inst3._last_progress["c0"] = {"step": 0}
        act_c1, _, _, _ = inst3._advance_activity_progress(
            "c0",
            {"lines": ["[Krea 2 cache] latents", "[Krea 2 cache] completed"], "reset": False},
            {"state": "running"},
            {"step": 0},
            None,
            False,
        )
        self.assertIsNone(act_c1)
        act_c2, _, _, _ = inst3._advance_activity_progress(
            "c0",
            {"lines": [], "reset": False},
            {"state": "running"},
            {"step": 0},
            None,
            False,
        )
        self.assertIsNone(act_c2)


if __name__ == "__main__":
    unittest.main()
