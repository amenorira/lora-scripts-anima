import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from backend.monitor import sample_metadata
from backend.monitor.artifacts import newest_previews
from backend.monitor.sample_metadata import file_version, read_sample_records, write_sample_batch


class SampleMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = self.root / "sample" / "demo_000200_00_20261114090000_42.png"
        self.image.parent.mkdir()
        Image.new("RGB", (64, 80)).save(self.image)
        self.relative = self.image.relative_to(self.root).as_posix()
        self.batch = {"id": "batch-200", "order": 200, "step": 200, "epoch": None, "expected": 1, "status": "complete"}
        self.params = {"architecture": "anima", "prompt": "portrait", "negative_prompt": "blur", "seed": 42,
                       "width": 64, "height": 80, "steps": 30, "cfg_scale": 5.0, "sampler": "euler",
                       "scheduler": "native", "flow_shift": 3.0, "loras": []}

    def write(self, *, batch=None, params=None, rank=0, processes=1, extra=None):
        item = {"params": params or self.params, "prompt_index": 0, **(extra or {})}
        return write_sample_batch(self.root, batch or self.batch, {self.relative: item}, process_index=rank, num_processes=processes)

    def read(self):
        return read_sample_records(self.root, {self.relative: file_version(self.image)})

    def test_pairing_preserves_prompt_negative_seed_and_effective_settings(self):
        self.write()
        initial = self.read()[self.relative]
        self.assertTrue(initial["comparable"])
        self.assertEqual(initial["batch_status"], "complete")
        for key, value in (("prompt", "profile"), ("negative_prompt", "text"), ("seed", 43), ("cfg_scale", 7)):
            params = {**self.params, key: value}
            self.write(params=params)
            changed = self.read()[self.relative]
            self.assertNotEqual(initial["pair_key"], changed["pair_key"])
            if key in {"prompt", "negative_prompt"}:
                self.assertNotEqual(initial["prompt_id"], changed["prompt_id"])
            self.assertEqual(initial["condition_key"] == changed["condition_key"], key != "cfg_scale")
        self.write(batch={**self.batch, "id": "batch-400", "step": 400, "order": 400})
        later = self.read()[self.relative]
        self.assertEqual(initial["pair_key"], later["pair_key"])

    def test_unverified_or_random_parameters_never_pair(self):
        self.write(extra={"params_complete": False})
        self.assertFalse(self.read()[self.relative]["comparable"])
        for seed in (None, -1):
            self.write(params={**self.params, "seed": seed})
            sample = self.read()[self.relative]
            self.assertFalse(sample["comparable"])
            self.assertIsNone(sample["condition_key"])

    def test_recorded_sample_ownership_survives_a_shared_artifact_directory(self):
        original = "original-task:1790000000000000000:anima:6:2400:1"
        resumed = "resumed-task:1790000000000000001:krea2:6:2400:1"
        self.write(batch={**self.batch, "id": original, "epoch": 6, "step": 2400})
        second = self.image.with_name("demo_e000006_00_20261115090000_42.png")
        Image.new("RGB", (64, 80)).save(second)
        write_sample_batch(self.root, {**self.batch, "id": resumed, "epoch": 6, "step": 2400},
                           {second.relative_to(self.root).as_posix(): {"params": self.params, "prompt_index": 0}})
        previews = newest_previews(str(self.root), force_refresh=True)
        self.assertEqual({item["sample"]["task_id"] for item in previews}, {"original-task", "resumed-task"})
        self.assertEqual({item["sample"]["epoch"] for item in previews}, {6})
        for index, (identifier, expected) in enumerate((("task:123:moss_image:None:400:2", "task"),
                                                       ("task:123:anima:0:0:1", "task"), ("custom:epoch:6", None))):
            with self.subTest(identifier=identifier):
                self.write(batch={**self.batch, "id": identifier, "order": 201 + index})
                self.assertEqual(self.read()[self.relative]["task_id"], expected)

    def test_initial_or_resumed_first_sample_never_claims_epoch_zero(self):
        for step in (0, 600):
            with self.subTest(step=step):
                self.write(batch={**self.batch, "epoch": 0, "step": step, "current_epoch": 3})
                sample = self.read()[self.relative]
                self.assertEqual((sample["stage_kind"], sample["stage_value"]), ("step", step))
                self.assertIsNone(sample["epoch"])
                self.assertEqual(sample["batch_label"], f"Step {step}")

    def test_uint64_seeds_remain_exact_for_browser_dimensions(self):
        first_seed = 2 ** 63 + 10
        self.write(params={**self.params, "seed": first_seed})
        first = self.read()[self.relative]
        self.write(params={**self.params, "seed": first_seed + 1})
        second = self.read()[self.relative]
        self.assertEqual(first["seed"], str(first_seed))
        self.assertEqual(first["params"]["seed"], str(first_seed))
        self.assertNotEqual(first["seed"], second["seed"])
        self.assertNotEqual(first["pair_key"], second["pair_key"])
        self.assertEqual(first["condition_key"], second["condition_key"])
        weights = {"path": "model.safetensors", "mtime_ns": 1790000000000000001}
        self.write(params={**self.params, "base_model": weights, "loras": [weights], "model_variant": {"base": weights}})
        recorded = self.read()[self.relative]
        self.assertEqual(recorded["params"]["loras"][0]["mtime_ns"], str(weights["mtime_ns"]))
        self.assertEqual(recorded["params"]["model_variant"]["base"]["mtime_ns"], str(weights["mtime_ns"]))

    def test_metadata_only_completion_invalidates_preview_cache(self):
        self.write(batch={**self.batch, "status": "running"})
        initial = newest_previews(str(self.root), run_dir="output/sample-metadata-test")
        version = initial[0]["version"]
        self.write()
        complete = newest_previews(str(self.root), run_dir="output/sample-metadata-test")
        self.assertEqual(complete[0]["version"], version)
        self.assertEqual(complete[0]["sample"]["batch_status"], "complete")
        self.assertNotEqual(initial[0]["sample"]["metadata_version"], complete[0]["sample"]["metadata_version"])

    def test_in_place_manifest_changes_refresh_on_ttl_or_force(self):
        path = self.write(batch={**self.batch, "status": "running"})
        with patch.object(sample_metadata.time, "monotonic", return_value=0):
            first = newest_previews(str(self.root), force_refresh=True)
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["batch"]["status"] = "complete"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with patch.object(sample_metadata.time, "monotonic", return_value=1):
            self.assertIs(newest_previews(str(self.root)), first)
        with patch.object(sample_metadata.time, "monotonic", return_value=6):
            complete = newest_previews(str(self.root))
        self.assertEqual(complete[0]["sample"]["batch_status"], "complete")
        payload["batch"]["status"] = "failed"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with patch.object(sample_metadata.time, "monotonic", return_value=7):
            forced = newest_previews(str(self.root), force_refresh=True)
        self.assertEqual(forced[0]["sample"]["batch_status"], "failed")

    def test_replaced_image_rejects_stale_record_and_legacy_stays_unpaired(self):
        self.write()
        Image.new("RGB", (80, 64), "red").save(self.image)
        self.assertEqual(self.read(), {})
        sample = newest_previews(str(self.root), force_refresh=True)[0]["sample"]
        self.assertEqual(sample["metadata_source"], "filename")
        self.assertFalse(sample["comparable"])
        self.assertEqual(sample["seed"], 42)

    def test_invalid_manifest_path_does_not_discard_valid_samples(self):
        path = self.write()
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["items"]["sample/\x00.png"] = {"file_version": "1-1", "params": {}}
        path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertEqual(set(self.read()), {self.relative})

    def test_force_refresh_recovers_transient_manifest_read_failures(self):
        rank_zero = self.write(rank=0, processes=2)
        self.write(rank=1, processes=2)
        original = Path.read_text

        def unreadable(path, *args, **kwargs):
            if path == rank_zero:
                raise PermissionError("temporarily locked")
            return original(path, *args, **kwargs)

        with patch.object(Path, "read_text", unreadable):
            partial = newest_previews(str(self.root), force_refresh=True)[0]["sample"]
        self.assertEqual((partial["metadata_source"], partial["batch_status"]), ("recorded", "running"))
        self.assertEqual(newest_previews(str(self.root), force_refresh=True)[0]["sample"]["batch_status"], "complete")

        with patch.object(Path, "read_text", side_effect=PermissionError("temporarily locked")):
            fallback = newest_previews(str(self.root), force_refresh=True)[0]["sample"]
        self.assertEqual(fallback["metadata_source"], "filename")
        self.assertEqual(newest_previews(str(self.root), force_refresh=True)[0]["sample"]["metadata_source"], "recorded")

    def test_rank_merge_rejects_conflicts_and_large_counts_are_bounded(self):
        batch = {**self.batch, "expected": 1}
        self.write(batch=batch, rank=0, processes=2)
        self.assertEqual(self.read()[self.relative]["batch_status"], "running")
        self.write(batch=batch, rank=1, processes=2)
        self.assertEqual(self.read()[self.relative]["batch_status"], "complete")
        self.write(batch=batch, params={**self.params, "cfg_scale": 7}, rank=1, processes=2)
        self.assertEqual(self.read(), {})
        self.write(batch={**batch, "step": 201}, rank=1, processes=2)
        self.assertEqual(self.read(), {})
        path = self.write(batch=batch, rank=0, processes=2)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["num_processes"] = 10 ** 30
        data["batch"].update(id="huge-process-count", order=1000)
        path.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(self.read()[self.relative]["batch_status"], "running")

    def test_batch_cache_and_early_exit_preserve_batch_saved_conflicts_and_bypass_ttl(self):
        img_a1 = self.image
        img_a2 = self.root / "sample" / "demo_000200_01_20261114090001_43.png"
        img_b1 = self.root / "sample" / "demo_000400_00_20261114090500_44.png"
        Image.new("RGB", (64, 80)).save(img_a2)
        Image.new("RGB", (64, 80)).save(img_b1)
        rel_a1 = img_a1.relative_to(self.root).as_posix()
        rel_a2 = img_a2.relative_to(self.root).as_posix()
        rel_b1 = img_b1.relative_to(self.root).as_posix()

        batch_a = {"id": "batch-a", "order": 200, "step": 200, "epoch": None, "expected": 2, "status": "complete"}
        batch_b = {"id": "batch-b", "order": 400, "step": 400, "epoch": None, "expected": 1, "status": "complete"}
        # Batch A has 2 items across 2 ranks, with a rank conflict on img_a2 only.
        write_sample_batch(
            self.root,
            batch_a,
            {
                rel_a1: {"params": self.params, "prompt_index": 0},
                rel_a2: {"params": self.params, "prompt_index": 1},
            },
            process_index=0,
            num_processes=2,
        )
        write_sample_batch(
            self.root,
            batch_a,
            {
                rel_a2: {"params": {**self.params, "cfg_scale": 9.0}, "prompt_index": 1},
            },
            process_index=1,
            num_processes=2,
        )
        batch_b_path = write_sample_batch(
            self.root,
            batch_b,
            {rel_b1: {"params": self.params, "prompt_index": 0}},
            process_index=0,
            num_processes=1,
        )

        # 1. Batch-level early exit: requesting only Batch B skips Batch A completely (0 _safe_path for Batch A).
        safe_calls: list[str] = []
        orig_safe_path = sample_metadata._safe_path

        def spy_safe_path(root, relative):
            safe_calls.append(relative)
            return orig_safe_path(root, relative)

        with patch.object(sample_metadata, "_safe_path", side_effect=spy_safe_path):
            only_b = read_sample_records(self.root, {rel_b1: file_version(img_b1)})
        self.assertEqual(set(only_b), {rel_b1})
        self.assertEqual(safe_calls, [rel_b1])

        # 2. Requesting only rel_a1 still evaluates rel_a2 so batch_saved=2 and conflict -> status="failed" stay exact.
        res_a = read_sample_records(self.root, {rel_a1: file_version(img_a1)})
        self.assertEqual(set(res_a), {rel_a1})
        self.assertEqual(res_a[rel_a1]["batch_saved"], 2)
        self.assertEqual(res_a[rel_a1]["batch_status"], "failed")

        # 3. Repeated query hits _batch_resolved_cache with 0 _safe_path / _normalize calls, and mutations never leak.
        res_a[rel_a1]["batch_status"] = "mutated"
        res_a[rel_a1]["params"]["prompt"] = "mutated"
        with patch.object(sample_metadata, "_safe_path", side_effect=AssertionError("should hit batch cache")), \
             patch.object(sample_metadata, "_normalize", side_effect=AssertionError("should hit batch cache")):
            res_a_cached = read_sample_records(self.root, {rel_a1: file_version(img_a1)})
        self.assertEqual(res_a_cached[rel_a1]["batch_saved"], 2)
        self.assertEqual(res_a_cached[rel_a1]["batch_status"], "failed")
        self.assertEqual(res_a_cached[rel_a1]["params"]["prompt"], "portrait")

        # 4. bypass_ttl=True picks up new files without evicting unchanged _batch_doc_cache entries.
        newest_previews(str(self.root), force_refresh=True)
        img_c1 = self.root / "sample" / "demo_000600_00_20261114091000_45.png"
        Image.new("RGB", (64, 80)).save(img_c1)
        rel_c1 = img_c1.relative_to(self.root).as_posix()
        batch_c = {"id": "batch-c", "order": 600, "step": 600, "epoch": None, "expected": 1, "status": "complete"}
        batch_c_path = write_sample_batch(
            self.root,
            batch_c,
            {rel_c1: {"params": self.params, "prompt_index": 0}},
        )

        read_files: list[Path] = []
        orig_read_text = Path.read_text

        def spy_read_text(path_self, *args, **kwargs):
            read_files.append(path_self)
            return orig_read_text(path_self, *args, **kwargs)

        with patch.object(Path, "read_text", spy_read_text):
            auto_previews = newest_previews(str(self.root), bypass_ttl=True)
        self.assertEqual({p["path"] for p in auto_previews}, {rel_a1, rel_a2, rel_b1, rel_c1})
        self.assertIn(batch_c_path, read_files)
        self.assertNotIn(batch_b_path, read_files)

        # Manual force_refresh=True still re-reads unchanged manifests from disk.
        read_files.clear()
        with patch.object(Path, "read_text", spy_read_text):
            newest_previews(str(self.root), force_refresh=True)
        self.assertIn(batch_b_path, read_files)

    def test_bypass_ttl_recovers_from_transient_permission_error_single_and_multi_rank(self):
        # Completed older batch stays cached while transient PermissionError retries recover.
        img_done = self.root / "sample" / "demo_000100_00_20261114090000_11.png"
        Image.new("RGB", (64, 80)).save(img_done)
        rel_done = img_done.relative_to(self.root).as_posix()
        done_path = write_sample_batch(
            self.root,
            {"id": "batch-done", "order": 100, "step": 100, "epoch": None, "expected": 1, "status": "complete"},
            {rel_done: {"params": self.params, "prompt_index": 0}},
        )
        newest_previews(str(self.root), force_refresh=True)

        # Dual-rank batch where rank 1 fails transiently with PermissionError on first read.
        img_r0 = self.root / "sample" / "demo_000200_00_20261114090500_22.png"
        img_r1 = self.root / "sample" / "demo_000200_01_20261114090500_23.png"
        Image.new("RGB", (64, 80)).save(img_r0)
        Image.new("RGB", (64, 80)).save(img_r1)
        rel_r0 = img_r0.relative_to(self.root).as_posix()
        rel_r1 = img_r1.relative_to(self.root).as_posix()
        batch_multi = {"id": "batch-multi", "order": 200, "step": 200, "epoch": None, "expected": 2, "status": "complete"}
        write_sample_batch(
            self.root, batch_multi, {rel_r0: {"params": self.params, "prompt_index": 0}},
            process_index=0, num_processes=2,
        )
        r1_path = write_sample_batch(
            self.root, batch_multi, {rel_r1: {"params": self.params, "prompt_index": 1}},
            process_index=1, num_processes=2,
        )

        orig_read_text = Path.read_text
        fail_once = {"armed": True}
        read_files: list[Path] = []

        def flaky_read_text(path_self, *args, **kwargs):
            read_files.append(path_self)
            if fail_once["armed"] and path_self == r1_path:
                fail_once["armed"] = False
                raise PermissionError("locked by writer")
            return orig_read_text(path_self, *args, **kwargs)

        with patch.object(Path, "read_text", flaky_read_text):
            first = {p["path"]: p["sample"] for p in newest_previews(str(self.root), bypass_ttl=True)}
        self.assertEqual(first[rel_r0]["batch_status"], "running")
        self.assertEqual(first[rel_r0]["batch_saved"], 1)
        self.assertEqual(first[rel_r1]["metadata_source"], "filename")

        # Next bypass_ttl=True retries both the failed rank and its running peer, without re-reading done_path.
        read_files.clear()
        with patch.object(Path, "read_text", flaky_read_text):
            recovered = {p["path"]: p["sample"] for p in newest_previews(str(self.root), bypass_ttl=True)}
        self.assertEqual(recovered[rel_r0]["batch_status"], "complete")
        self.assertEqual(recovered[rel_r0]["batch_saved"], 2)
        self.assertEqual(recovered[rel_r1]["metadata_source"], "recorded")
        self.assertEqual(recovered[rel_r1]["batch_status"], "complete")
        self.assertEqual(recovered[rel_r1]["batch_saved"], 2)
        self.assertNotIn(done_path, read_files)
