import tempfile
import unittest
import asyncio
import json
import math
from pathlib import Path

from PIL import Image
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from backend.monitor import training
from backend.monitor import routes, run_registry
from backend.monitor.sample_metadata import write_sample_batch
from tests.monitor.test_cross_drive_outputs import CrossDriveSandbox


class SampleEpochLossTests(unittest.TestCase):
    def test_step_loss_keeps_last_finite_value_before_windowing_and_across_polls(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            writer = EventFileWriter(str(run / "log"))
            tags = ("loss/current", "loss/average")

            def record(step, value):
                writer.add_event(Event(step=step, summary=Summary(value=[
                    Summary.Value(tag=tag, simple_value=value) for tag in tags
                ])))

            try:
                for step in range(0, 400, 2):
                    for value in (0, step, math.nan):
                        record(step, value)
                writer.flush()
                initial = training.read_tensorboard_incremental(run_dir=directory)
                for step in (380, 398):
                    record(step, -step)
                    record(step, math.inf)
                writer.flush()
                updates = training.read_tensorboard_incremental(run_dir=directory)
                snapshot = training.read_tensorboard_loss(run_dir=directory, downsample_to=10)
                expected = [{"step": s, "value": -s if s in (380, 398) else s} for s in range(0, 400, 2)]
                for series in snapshot:
                    tag = series["tag"]
                    self.assertEqual(len(initial[tag]), 200)
                    if tag == "loss/current":
                        self.assertEqual(updates[tag][-1]["wall_time"], series["latest_wall_time"])
                    live = {p["step"]: {"step": p["step"], "value": p["value"]} for p in initial[tag] + updates[tag]}
                    self.assertEqual([p["step"] for p in updates[tag]], [380, 398])
                    self.assertEqual(list(live.values()), expected)
                    self.assertEqual(series["diagnostic_points"], expected[-160:])
            finally:
                writer.close()
                training._tb_cache.pop(str(run / "log"), None)
                training._tb_live_cache.pop(str(run / "log"), None)

    def test_nonfinite_loss_values_do_not_reach_history_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            writer = EventFileWriter(str(run / "log"))
            try:
                for step, value in enumerate([.5, .125, .25, .5, math.inf, .75, math.nan], start=1):
                    writer.add_event(Event(step=step, summary=Summary(value=[
                        Summary.Value(tag="loss/average", simple_value=math.nan if step == 1 else value),
                        Summary.Value(tag="loss/current", simple_value=-math.inf if step == 1 else value),
                        Summary.Value(tag="lr/unet", simple_value=value),
                        Summary.Value(tag="loss/epoch", simple_value=-math.inf),
                    ])))
                writer.flush()
                snapshot = training.read_tensorboard_loss(run_dir=str(run), limit=5)
                json.dumps(snapshot, allow_nan=False)
                by_tag = {series["tag"]: series for series in snapshot}
                self.assertEqual(set(by_tag), {"loss/average", "loss/current", "lr/unet"})
                for tag, series in by_tag.items():
                    self.assertEqual([p["step"] for p in series["points"]], [3, 4, 6])
                    self.assertEqual(series["diagnostic_points"], series["points"])
                    self.assertEqual(series["latest"], .75)
                    self.assertEqual(series["max"], .75)
                    expected_min = (.25, 3) if tag == "lr/unet" else (.125, 2)
                    self.assertEqual((series["min"], series["min_step"]), expected_min)
            finally:
                writer.close()
                training._tb_cache.pop(str(run / "log"), None)

    def test_full_loss_minimum_survives_display_window_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            writer = EventFileWriter(str(run / "log"))
            try:
                for step in range(1, 9):
                    writer.add_event(Event(step=step, summary=Summary(value=[
                        Summary.Value(tag="loss/average", simple_value=step / 10),
                    ])))
                writer.flush()
                series, = training.read_tensorboard_loss(run_dir=str(run), limit=4, downsample_to=3)
                self.assertEqual([point["step"] for point in series["diagnostic_points"]], [5, 6, 7, 8])
                self.assertEqual(len(series["points"]), 3)
                self.assertEqual(series["min_step"], 1)
                self.assertAlmostEqual(series["min"], .1)
            finally:
                writer.close()
                training._tb_cache.pop(str(run / "log"), None)

    def test_epoch_partitions_survive_downsampling_and_incremental_reads(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            writer = EventFileWriter(str(run / "log"))
            tags = ("loss/epoch", "loss/timestep/epoch/low", "loss/timestep/epoch/mid", "loss/timestep/epoch/high")

            def record(epoch):
                writer.add_event(Event(wall_time=epoch, step=epoch, summary=Summary(value=[
                    Summary.Value(tag=tag, simple_value=.1 / epoch) for tag in tags
                ])))
                writer.flush()

            try:
                for epoch in range(1, 8):
                    record(epoch)
                snapshot = training.read_tensorboard_loss(run_dir=str(run), downsample_to=3)
                self.assertEqual({series["tag"] for series in snapshot}, set(tags))
                for series in snapshot:
                    self.assertEqual([point["step"] for point in series["points"]], list(range(1, 8)))
                initial = training.read_tensorboard_incremental(run_dir=str(run))
                self.assertEqual(set(initial), set(tags))
                record(8)
                incremental = training.read_tensorboard_incremental(run_dir=str(run))
                for tag in tags:
                    self.assertEqual([point["step"] for point in incremental[tag]], [8])
                self.assertEqual(training.read_tensorboard_incremental(run_dir=str(run)), {})
            finally:
                writer.close()
                training._tb_cache.pop(str(run / "log"), None)
                training._tb_live_cache.pop(str(run / "log"), None)

    def test_tb_per_entry_lock_isolates_runs_and_serializes_same_run(self):
        import threading

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_a, run_b = root / "run_a", root / "run_b"
            writer_a = EventFileWriter(str(run_a / "log"))
            writer_b = EventFileWriter(str(run_b / "log"))

            def record(writer, step, value):
                writer.add_event(Event(step=step, summary=Summary(value=[
                    Summary.Value(tag="loss/average", simple_value=value),
                ])))
                writer.flush()

            try:
                record(writer_a, 1, 0.5)
                record(writer_b, 1, 0.25)
                self.assertEqual(training.read_tensorboard_loss(run_dir=str(run_a))[0]["latest"], 0.5)
                self.assertEqual(training.read_tensorboard_loss(run_dir=str(run_b))[0]["latest"], 0.25)
                self.assertEqual(training.read_tensorboard_incremental(run_dir=str(run_a))["loss/average"][0]["step"], 1)

                # Trigger Reload() on cached run_a full accumulator.
                record(writer_a, 2, 0.4)
                ea_a = training._tb_cache[str(run_a / "log")][-1]
                orig_reload = ea_a.Reload
                orig_tags = ea_a.Tags
                reload_entered = threading.Event()
                release_reload = threading.Event()
                reloading = False
                overlap = False

                def blocking_reload():
                    nonlocal reloading
                    reloading = True
                    reload_entered.set()
                    release_reload.wait(5)
                    try:
                        return orig_reload()
                    finally:
                        reloading = False

                def checked_tags():
                    nonlocal overlap
                    if reloading:
                        overlap = True
                    return orig_tags()

                ea_a.Reload = blocking_reload
                ea_a.Tags = checked_tags

                res_a1, res_a2 = [], []
                a2_done = threading.Event()
                t1 = threading.Thread(target=lambda: res_a1.append(training.read_tensorboard_loss(run_dir=str(run_a))))
                t1.start()
                self.assertTrue(reload_entered.wait(2))

                # Unrelated run_b and run_a's live incremental reader must not block on run_a's full Reload().
                self.assertEqual(training.read_tensorboard_loss(run_dir=str(run_b))[0]["latest"], 0.25)
                live_delta = training.read_tensorboard_incremental(run_dir=str(run_a))
                self.assertEqual([p["step"] for p in live_delta["loss/average"]], [2])

                # A concurrent reader on the SAME run_a full accumulator must wait for Reload().
                def read_a2():
                    res_a2.append(training.read_tensorboard_loss(run_dir=str(run_a)))
                    a2_done.set()

                t2 = threading.Thread(target=read_a2)
                t2.start()
                self.assertFalse(a2_done.wait(0.05))

                release_reload.set()
                t1.join(timeout=5)
                t2.join(timeout=5)

                self.assertTrue(a2_done.is_set())
                self.assertFalse(overlap)
                self.assertAlmostEqual(res_a1[0][0]["latest"], 0.4)
                self.assertAlmostEqual(res_a2[0][0]["latest"], 0.4)
            finally:
                writer_a.close()
                writer_b.close()
                for run in (run_a, run_b):
                    key = str(run / "log")
                    training._tb_cache.pop(key, None)
                    training._tb_live_cache.pop(key, None)
                    training._tb_event_path_cache.pop(key, None)


class SampleSourceLossTests(CrossDriveSandbox):
    def setUp(self):
        super().setUp()
        self.writers = {}
        self.external.joinpath("sample").mkdir()
        for name, hour, overall in (("original", 9, .12), ("resumed", 11, .07)):
            run = self.output / name
            self._write_config(run / "config.toml", self.external, name)
            run_registry.write_run_record(run, artifact_dir=self.external, task_id=name + "-task",
                                          created_at=f"2026-11-17T{hour - 1:02d}:00:00")
            (run / "result.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            (run / "train_test.log").write_text(
                f"epoch 6/10\n2026-11-17 {hour:02d}:00:00 INFO Generating sample images at step 2400\n"
                f"2026-11-17 {hour:02d}:01:00 INFO done\n", encoding="utf-8")
            writer = EventFileWriter(str(run / "log"))
            self.writers[name] = writer
            for epoch, value in ((5, overall + .03), (6, overall)):
                self.record(name, epoch, value)
            for prompt in (0, 1):
                relative = f"sample/demo_e000006_{prompt:02d}_20261117{hour:02d}0015_42.png"
                Image.new("RGB", (8, 8)).save(self.external / relative)
                if prompt == 1:
                    write_sample_batch(self.external,
                        {"id": f"{name}-task:123:anima:6:2400:1", "epoch": 6, "step": 2400,
                         "order": hour, "expected": 1, "status": "complete"},
                        {relative: {"params": {}, "prompt_index": prompt}})

    def tearDown(self):
        for name, writer in self.writers.items():
            writer.close()
            training._tb_cache.pop(str(self.output / name / "log"), None)
            training._tb_epoch_cache.pop(str(self.output / name / "log"), None)
        super().tearDown()

    def record(self, name, epoch, value):
        self.writers[name].add_event(Event(step=epoch, summary=Summary(value=[
            Summary.Value(tag="loss/epoch", simple_value=value),
            Summary.Value(tag="loss/timestep/epoch/low", simple_value=value / 2),
            Summary.Value(tag="loss/current", simple_value=value * 2),
        ])))
        self.writers[name].flush()

    def test_original_and_resumed_views_read_each_images_own_loss_for_both_metadata_generations(self):
        for selected, foreign, expected in (("resumed", "original", .12), ("original", "resumed", .07)):
            with self.subTest(selected=selected):
                response = asyncio.run(routes.monitor_run_detail(f"output/{selected}"))
                items = response["data"]["previews"]
                self.assertEqual(len(items), 4)
                self.assertEqual(len({item["sample"]["batch_id"] for item in items}), 4)
                other = [item["sample"] for item in items if item["sample"]["loss_run_dir"] == f"output/{foreign}"]
                self.assertEqual({item["metadata_source"] for item in other}, {"filename", "recorded"})
                for sample in other:
                    self.assertAlmostEqual(sample["epoch_loss"]["values"]["overall"], expected)
                    self.assertAlmostEqual(sample["epoch_loss"]["previous"]["overall"], expected + .03)
                    self.assertAlmostEqual(sample["epoch_loss"]["values"]["low"], expected / 2)
                    self.assertEqual(sample["step"], 2400)
                self.assertTrue(all("epoch_loss" not in item["sample"] for item in items
                                    if item["sample"]["loss_run_dir"] == f"output/{selected}"))
                refreshed = asyncio.run(routes.monitor_previews(run_dir=f"output/{selected}", task_id="", refresh=1, limit=0))
                self.assertEqual(refreshed["data"], items)


class CheckpointLossLightweightPathTests(CrossDriveSandbox):
    def _make_run_with_events(self, name: str, events: list[tuple[int, dict[str, float]]], *, log_text: str = "") -> tuple[Path, Path]:
        run = self.output / name
        art = self.external / name
        art.mkdir(parents=True, exist_ok=True)
        self._write_config(run / "config.toml", art, name)
        run_registry.write_run_record(run, artifact_dir=art, task_id=f"{name}-task")
        if log_text:
            (run / "train_test.log").write_text(log_text, encoding="utf-8")
        writer = EventFileWriter(str(run / "log"))
        try:
            for step, tag_values in events:
                writer.add_event(Event(step=step, summary=Summary(value=[
                    Summary.Value(tag=tag, simple_value=val) for tag, val in tag_values.items()
                ])))
            writer.flush()
        finally:
            writer.close()
        self.addCleanup(lambda: training._tb_cache.pop(str(run / "log"), None))
        self.addCleanup(lambda: training._tb_event_path_cache.pop(str(run / "log"), None))
        return run, art

    def test_lightweight_checkpoint_loss_handles_edge_cases_and_skips_tb_without_models(self):
        from unittest.mock import patch
        from backend.monitor.artifacts import list_output_files
        from backend.monitor.checkpoints import enrich_model_files_with_loss_events

        log_text = "steps: 100%|██| 50/50 avr_loss=0.456\nsaving checkpoint: /tmp/demo-000009.safetensors\n"
        run, art = self._make_run_with_events(
            "mixed_tags",
            [
                (1, {"loss/epoch_average": math.nan, "loss/average": math.nan, "loss/current": 0.9, "lr/unet": 1e-4}),
                (2, {"loss/epoch_average": 0.52, "loss/average": 0.50, "loss/current": 0.48, "lr/unet": 1e-4}),
                (2, {"loss/epoch_average": 0.99}),
                (10, {"loss/average": 0.40, "loss/current": 0.39, "lr/unet": 1e-4}),
                (20, {"loss/average": math.nan, "loss/current": 0.31}),
                (25, {"loss/average": 0.30, "loss/current": 0.28}),
                (30, {"loss/average": math.inf, "loss/current": 0.22}),
            ],
            log_text=log_text,
        )
        expected_cases = (
            ("demo-000002.safetensors", 0.52, "loss/epoch_average", 2, None),
            ("demo-000009.safetensors", 0.456, "log", None, True),
            ("demo-step00000001.safetensors", None, None, None, None),
            ("demo-step00000010.safetensors", 0.40, "loss/average", 10, False),
            ("demo-step00000020.safetensors", 0.40, "loss/average", 10, True),
            ("demo-step00000028.safetensors", 0.30, "loss/average", 25, True),
            ("demo.safetensors", 0.30, "loss/average", None, None),
        )
        for fname, *_ in expected_cases:
            (art / fname).write_bytes(b"weights")

        light_files = list_output_files(str(art), run)
        tb_events = training.read_tensorboard_checkpoint_events(str(run))
        self.assertNotIn("lr/unet", tb_events)
        enrich_model_files_with_loss_events(light_files, tb_events, str(run))

        by_name = {item["name"]: item for item in light_files}
        for name, expected_loss, source, step, approx in expected_cases:
            item = by_name[name]
            if expected_loss is None:
                self.assertIsNone(item["ckpt_loss"], name)
            else:
                self.assertAlmostEqual(item["ckpt_loss"], expected_loss, places=6, msg=name)
            self.assertEqual((item.get("loss_source"), item.get("loss_step"), item.get("loss_approximate")),
                             (source, step, approx), name)

        # Case 2: non-finite loss/average falls back to loss/current for step checkpoints.
        run_cur, art_cur = self._make_run_with_events(
            "fallback_current",
            [(5, {"loss/average": math.nan, "loss/current": 0.61}),
             (10, {"loss/average": math.inf, "loss/current": 0.55}),
             (15, {"loss/current": math.nan})],
        )
        for fname in ("cur-step00000010.safetensors", "cur-step00000015.safetensors", "cur.safetensors"):
            (art_cur / fname).write_bytes(b"weights")
        cur_light = list_output_files(str(art_cur), run_cur)
        enrich_model_files_with_loss_events(cur_light, training.read_tensorboard_checkpoint_events(str(run_cur)), str(run_cur))
        cur = {item["name"]: item for item in cur_light}
        self.assertEqual((cur["cur-step00000010.safetensors"]["loss_source"], cur["cur-step00000010.safetensors"]["loss_approximate"]), ("loss/current", False))
        self.assertAlmostEqual(cur["cur-step00000015.safetensors"]["ckpt_loss"], 0.55, places=6)
        self.assertEqual((cur["cur-step00000015.safetensors"]["loss_step"], cur["cur-step00000015.safetensors"]["loss_approximate"]), (10, True))
        self.assertEqual((cur["cur.safetensors"]["ckpt_loss"], cur["cur.safetensors"]["loss_source"]), (None, "loss/average"))

        # Case 3 & 4: monitor_outputs skips TB without models and enriches when models exist.
        run_nm, art_nm = self.output / "no_models", self.external / "no_models"
        art_nm.mkdir(parents=True, exist_ok=True)
        self._write_config(run_nm / "config.toml", art_nm, "no_models")
        run_registry.write_run_record(run_nm, artifact_dir=art_nm, task_id="no-models-task")
        (art_nm / "notes.txt").write_text("only text", encoding="utf-8")
        with patch.object(routes, "read_tensorboard_checkpoint_events", side_effect=AssertionError("TB must not be read")):
            resp = asyncio.run(routes.monitor_outputs("output/no_models", ""))
        self.assertEqual((resp["status"], len(resp["data"])), ("success", 1))
        resp_models = asyncio.run(routes.monitor_outputs("output/mixed_tags", ""))
        self.assertEqual((resp_models["status"], resp_models["data"]), ("success", light_files))
