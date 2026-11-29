import asyncio
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.monitor import history, run_registry
from backend.monitor.artifacts import newest_previews
from backend.monitor.monitor import TaskMonitor
from backend.monitor.run_control import TrainingControl


class CrossDriveSandbox(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        self.output = self.root / "output"
        self.autosave = self.root / "config" / "autosave"
        self.external = self.root / "external-output"
        self.output.mkdir(parents=True)
        self.autosave.mkdir(parents=True)
        self.external.mkdir(parents=True)

        self._patches = ExitStack()
        self._patches.enter_context(patch.object(run_registry, "REPO_ROOT", self.root))
        self._patches.enter_context(patch.object(run_registry, "OUTPUT_DIR", self.output))
        self._patches.enter_context(patch.object(run_registry, "AUTOSAVE_DIR", self.autosave))
        history.invalidate_history_cache()

    def tearDown(self):
        self._patches.close()
        history.invalidate_history_cache()
        self._temp.cleanup()

    @staticmethod
    def _write_config(path: Path, artifact_dir: Path, name: str = "demo") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f'output_name = "{name}"\n'
            f'output_dir = "{artifact_dir.as_posix()}"\n'
            'pretrained_model_name_or_path = "model.safetensors"\n'
            'learning_rate = 0.0001\n'
            'network_dim = 32\n'
            'max_train_epochs = 2\n',
            encoding="utf-8",
        )


class RunRegistryTests(CrossDriveSandbox):
    def test_state_archives_and_size_include_distributed_checkpoint_members(self):
        import torch
        from torch.distributed import checkpoint
        from backend.monitor.artifacts import list_output_files
        from backend.monitor.routes import _output_archive_files

        state = self.external / "sharded-state"
        state.mkdir()
        groups = ("pytorch_model_fsdp_0", "pytorch_model_fsdp_1", "optimizer_0", "optimizer_1")
        for folder in groups:
            writer = checkpoint.FileSystemWriter(state / folder, thread_count=2)
            checkpoint.save({"weight": torch.ones(2), "bias": torch.ones(1)}, storage_writer=writer)
        torch.save({}, state / "random_states_0.pkl")
        shard_dir = state / "pytorch_model_fsdp_0"
        (shard_dir / ".private").write_bytes(b"hidden")
        (shard_dir / "__private").write_bytes(b"hidden")
        members = dict((path.relative_to(state).as_posix(), path.stat().st_size)
                       for path, _ in _output_archive_files(self.external, [state.name]))
        self.assertEqual(set(members), {"random_states_0.pkl"} | {
            f"{folder}/{name}" for folder in groups
            for name in (".metadata", "__0_0.distcp", "__0_1.distcp")
        })
        item, = list_output_files(str(self.external))
        self.assertEqual((item["category"], item["resumable"]), ("state", False))
        self.assertEqual(item["size"], sum(members.values()))

    def test_download_preserves_commas_and_literal_percent_escapes_in_each_path(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from backend.monitor.routes import router

        state = self.external / "demo,v2-state"
        state.mkdir()
        (state / "optimizer.bin").write_bytes(b"opt")
        name = "literal%2C.txt"
        (self.external / name).write_text("keep")
        app = FastAPI()
        app.include_router(router)
        record = {"artifact_available": True, "artifact_path": str(self.external)}
        with TestClient(app) as client, patch("backend.monitor.routes._resolve_run_record", return_value=record):
            for selections in ([state.name], [state.name, name]):
                response = client.get("/monitor/outputs/download", params=[("path", p) for p in selections])
                with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                    self.assertEqual(archive.namelist(), [state.name + "/optimizer.bin", *selections[1:]])

    def test_download_all_excludes_active_temporary_archives_inside_artifact_root(self):
        from backend.monitor.routes import download_outputs

        downloads = self.external / "downloads"
        downloads.mkdir()
        (downloads / ".download-concurrent.zip").touch()
        (self.external / "result.txt").write_bytes(b"result")
        record = {"artifact_available": True, "artifact_path": str(self.external)}

        async def _fetch():
            response = await download_outputs("run", "", "")
            chunks = []
            async for chunk in response.body_iterator:
                chunks.append(chunk)
            return b"".join(chunks)

        with patch("backend.monitor.routes._resolve_run_record", return_value=record):
            payload = asyncio.run(_fetch())
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            self.assertEqual(archive.namelist(), ["result.txt"])
            self.assertEqual(archive.read("result.txt"), b"result")

    def test_output_archive_includes_visible_members_once_for_overlapping_selections(self):
        from backend.monitor.routes import _output_archive_files

        state = self.external / "demo-state"
        state.mkdir()
        weights = state / "model.safetensors"
        weights.touch()
        (state / ".private").touch()
        members = list(_output_archive_files(self.external, ["demo-state", "demo-state/model.safetensors", "."]))
        self.assertEqual(members, [(weights.resolve(), Path("demo-state/model.safetensors"))])

    def test_multi_process_monitor_refreshes_late_rank_files_without_an_event(self):
        sample = self.external / "sample"
        sample.mkdir()
        (sample / "demo_000002_00_20261114090002.png").write_bytes(b"latest")
        record = {"artifact_available": True, "artifact_path": self.external}
        monitor = TaskMonitor()
        control = TrainingControl(self.root, multi_process=False)
        (self.root / "manifest.json").write_text('{"training":{"num_processes":2}}')
        (self.root / "events.jsonl").write_text('{"event":"samples_generated"}\n')
        clock = SimpleNamespace(monotonic=lambda: 10.0)

        async def collect():
            with (
                patch("backend.monitor.monitor.time", clock),
                patch("backend.monitor.monitor.tm.get_task", return_value=SimpleNamespace(control=control)),
                patch("backend.monitor.monitor.realtime_hub.subscriber_count", return_value=1),
                patch("backend.monitor.monitor.realtime_hub.publish") as publish,
            ):
                await monitor._collect_artifact_update("sample", record)
                (sample / "demo_000001_00_20261114090001.png").write_bytes(b"earlier")
                clock.monotonic = lambda: 12.0
                await monitor._collect_artifact_update("sample", record)
                clock.monotonic = lambda: 14.0
                await monitor._collect_artifact_update("sample", record)
                (self.external / "model.safetensors").write_bytes(b"model")
                clock.monotonic = lambda: 16.0
                await monitor._collect_artifact_update("sample", record)
                clock.monotonic = lambda: 18.0
                await monitor._collect_artifact_update("sample", record)
                self.assertEqual(
                    [(args.args[2]["output_count"], args.args[2]["previews_changed"]) for args in publish.await_args_list],
                    [(2, True), (3, False)],
                )

        asyncio.run(collect())
        previews = newest_previews(str(self.external))
        self.assertEqual(len(previews), 2)
        self.assertIn("000002", previews[-1]["name"])

    def test_deleting_history_keeps_models_checkpoints_and_previews(self):
        for suffix, external in (("external", True), ("default", False)):
            with self.subTest(storage=suffix):
                internal = self.output / f"delete_{suffix}"
                artifact = (self.external / internal.name) if external else internal
                artifact.mkdir(parents=True)
                self._write_config(internal / "config.toml", artifact, suffix)
                run_registry.write_run_record(internal, artifact_dir=artifact, task_id=f"task-{suffix}")

                (internal / "train_task.log").write_text("log", encoding="utf-8")
                (internal / "result.json").write_text("{}", encoding="utf-8")
                (internal / "prompts.json").write_text('["prompt copy"]', encoding="utf-8")
                with (internal / "config.toml").open("a", encoding="utf-8") as config:
                    saved_dir = "/previous-machine/run" if external else internal.as_posix()
                    config.write(f'sample_prompts = "{saved_dir}/prompts.json"\nlogging_dir = "{saved_dir}/log"\n')
                source = self.root / "prompts.json"
                source.write_text('["original"]', encoding="utf-8")
                (internal / "output_dir.txt").write_text(str(artifact), encoding="utf-8")
                (internal / "log").mkdir()
                (internal / "log" / "events.out.tfevents.test").write_bytes(b"tb")
                (artifact / "sample").mkdir(exist_ok=True)
                (artifact / "sample" / "preview.png").write_bytes(b"image")
                (artifact / "demo.safetensors").write_bytes(b"weights")
                (artifact / "demo-state").mkdir()
                (artifact / "demo-state" / "state.json").write_text("{}", encoding="utf-8")

                self.assertTrue(run_registry.mark_run_deleted(internal))
                self.assertFalse((internal / "config.toml").exists())
                self.assertFalse((internal / "prompts.json").exists())
                self.assertEqual(source.read_text(encoding="utf-8"), '["original"]')
                self.assertFalse((internal / "train_task.log").exists())
                self.assertFalse((internal / "output_dir.txt").exists())
                self.assertFalse((internal / "log").exists())
                self.assertTrue((artifact / "demo.safetensors").exists())
                self.assertTrue((artifact / "sample" / "preview.png").exists())
                self.assertTrue((artifact / "demo-state" / "state.json").exists())
                tombstone = json.loads((internal / "task_meta.json").read_text(encoding="utf-8"))
                self.assertTrue(tombstone["deleted"])
                self.assertIsNone(run_registry.load_run_record(internal))


    def test_deleting_history_preserves_unrelated_prompt_file_in_artifacts(self):
        internal = self.output / "inline-run"
        self._write_config(internal / "config.toml", internal)
        run_registry.write_run_record(internal, artifact_dir=internal, task_id="inline")
        user_file = internal / "prompts.json"
        user_file.write_text('["my prompts"]', encoding="utf-8")
        self.assertTrue(run_registry.mark_run_deleted(internal))
        self.assertTrue(user_file.exists())

    def test_live_log_cursor_keeps_overwrites_and_resets(self):
        log = self.output / "train_tail.log"
        log.write_bytes(b"log\n" * 1100 + b"open frame")
        monitor = TaskMonitor()
        with patch("backend.monitor.monitor.find_train_log_path", return_value=log):
            initial = monitor._read_log_delta("tail")
            self.assertEqual((initial["total"], len(initial["lines"])), (1101, 1000))
            self.assertTrue(initial["truncated"])
            with log.open("ab") as stream:
                stream.write(b" completed\nnext\n")
            delta = monitor._read_log_delta("tail")
            self.assertEqual((delta["offset"], delta["lines"]), (1100, ["open frame completed", "next"]))
            log.write_bytes(b"replacement\n")
            reset = monitor._read_log_delta("tail")
            self.assertTrue(reset["reset"])
            self.assertEqual((reset["offset"], reset["lines"]), (0, ["replacement"]))

    def test_history_page_eviction_preserves_active_and_last_finished_indexes(self):
        from backend.monitor.live_snapshot import read_run_log_progress
        from backend.monitor.log_files import read_log_slice

        log = self.output / "train_live.log"
        log.write_text("steps: 1%| | 5/600 [00:11<21:50, 2.20s/it]\n")
        monitor = TaskMonitor()
        read_run_log_progress(self.output, 2, monitor.live_log("live"))
        generation = read_log_slice(log)["generation"]
        for finished in (False, True):
            if finished:
                monitor._cleanup_task("live")
            for i in range(5):
                history_log = self.root / f"history{i}.log"
                history_log.write_text("other run\n")
                read_log_slice(history_log)
            self.assertEqual(read_log_slice(log)["generation"], generation)

    def test_truncated_log_resets_stream_after_path_cache_expires(self):
        from backend.monitor import log_files

        task_id = "11223344-abcd"
        log = self.output / "train_11223344.log"
        log.write_text("training\n")
        monitor = TaskMonitor()
        with (patch.object(log_files, "OUTPUT_DIR", self.output),
              patch.object(log_files, "_log_file_cache", {}),
              patch.object(log_files.time, "time", return_value=100) as clock):
            monitor._read_log_delta(task_id, self.output)
            generation = log_files.read_log_slice(log)["generation"]
            clock.return_value += log_files._LOG_FILE_CACHE_TTL + 1
            log.write_bytes(b"")
            delta = monitor._read_log_delta(task_id, self.output)
            self.assertIsNotNone(delta)
            self.assertEqual((delta["reset"], delta["total"], delta["lines"]), (True, 0, []))
            self.assertGreater(log_files.read_log_slice(log)["generation"], generation)
            self.assertIsNone(monitor._read_log_delta(task_id, self.output))


if __name__ == "__main__":
    unittest.main()
