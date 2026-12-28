"""Regression checks for the diagnostics journal and versioned API."""
import json
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.monitor import dataset_diagnostics as diagnostics, run_registry
from backend.monitor.dataset_diagnostics.index import LossIndex
from backend.monitor.routes import router
from tests.monitor.test_cross_drive_outputs import CrossDriveSandbox


class DatasetDiagnosticsIndexTests(CrossDriveSandbox):
    def setUp(self):
        super().setUp()
        diagnostics.clear_dataset_diagnostics_cache()
        run = self.output / "index"
        run.mkdir()
        self._write_config(run / "config.toml", self.external / "index", "index")
        run_registry.write_run_record(run, artifact_dir=self.external / "index", extra={"profile_id": "anima-lora"})
        control = run / "log" / ".run-control"
        control.mkdir(parents=True)
        self.path = control / "loss.jsonl"
        self.record = run_registry.load_run_record(run)
        self.add({"run_id": "first"})

    def tearDown(self):
        diagnostics.clear_dataset_diagnostics_cache()
        super().tearDown()

    def add(self, *rows, mode="a"):
        with self.path.open(mode, encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")

    @staticmethod
    def sample(image, timestep, loss, epoch=1, step=1):
        return {"image": str(image), "timestep": timestep, "loss": loss, "step": step, "epoch": epoch,
                "dataset": 0, "subset": 0, "width": 512, "height": 512, "batch_size": 2}

    def test_only_appended_rows_are_reindexed_and_local_images_are_checked_once(self):
        a, b, c = [self.root / f"{name}.png" for name in ("a", "b", "c")]
        initial = [self.sample(image, timestep, (i + 1) / 1000, 1 + i % 4, i)
                   for i in range(40) for image in (a, b) for timestep in (.2, .5, .8)]
        self.add(*initial)
        original_bins = LossIndex.bins
        processed = []

        def track_bins(index, values):
            processed.append(len(values))
            return original_bins(index, values)

        with patch.object(LossIndex, "bins", track_bins), patch.object(
            diagnostics, "_scan_local_image_dir", wraps=diagnostics._scan_local_image_dir,
        ) as scan_dir, patch.object(
            diagnostics, "_resolve_local_image_with_stat", wraps=diagnostics._resolve_local_image_with_stat,
        ) as stat_single:
            first = diagnostics.analyze_dataset_diagnostics(self.record, num_bins=3)
            self.assertEqual(processed, [len(initial)])
            self.assertEqual(scan_dir.call_count, 0)
            self.assertEqual(stat_single.call_count, 2)
            same = diagnostics.analyze_dataset_diagnostics(self.record, num_bins=3, known_revision=first["revision"])
            self.assertEqual(same, {"revision": first["revision"], "unchanged": True})
            self.assertEqual(processed, [len(initial)])
            self.assertEqual(scan_dir.call_count, 0)
            self.assertEqual(stat_single.call_count, 2)

            processed.clear()
            self.add(self.sample(a, .5, .4, 5, 41), self.sample(c, .5, .3, 5, 42))
            updated = diagnostics.analyze_dataset_diagnostics(self.record, num_bins=3)
            self.assertEqual(processed, [2])
            self.assertEqual(scan_dir.call_count, 0)
            self.assertEqual(stat_single.call_count, 3)
            self.assertNotEqual(first["revision"], updated["revision"])

            processed.clear()
            detail = diagnostics.read_dataset_diagnostic_image(
                self.record, num_bins=3, image_id=next(image["image_id"] for image in updated["by_image"] if image["name"] == "c.png"),
            )
            self.assertEqual(processed, [1])
            self.assertEqual(scan_dir.call_count, 0)
            self.assertEqual(stat_single.call_count, 3)
            self.assertEqual(detail["revision"], updated["revision"])
            self.assertEqual(detail["by_timestep"], updated["by_timestep"])

            c.touch()
            checked = diagnostics.analyze_dataset_diagnostics(self.record, num_bins=3, refresh_local=True)
            self.assertEqual(scan_dir.call_count, 0)
            self.assertEqual(stat_single.call_count, 6)
            self.assertNotEqual(checked["revision"], updated["revision"])
            c_img = next(image for image in checked["by_image"] if image["name"] == "c.png")
            self.assertTrue(bool(c_img["thumb_url"]))
            self.assertNotIn("local_available", c_img)
            self.assertNotIn("comparable_epochs", c_img)
            self.assertNotIn("first_epoch_residual", c_img)
            self.assertNotIn("last_epoch_residual", c_img)

            # Detail refresh_local=True also bumps local_generation so overview revision/urls stay fresh
            c.write_bytes(b"updated-image-bytes")
            detail_refreshed = diagnostics.read_dataset_diagnostic_image(
                self.record, num_bins=3, image_id=c_img["image_id"], refresh_local=True,
            )
            self.assertEqual(stat_single.call_count, 7)
            self.assertNotEqual(detail_refreshed["revision"], checked["revision"])
            self.assertNotEqual(detail_refreshed["image"]["thumb_url"], c_img["thumb_url"])

        self._assert_cold_parity(checked)
        self.add(self.sample(c, .98, .5), self.sample(b, .98, .4))
        rebinned = diagnostics.analyze_dataset_diagnostics(self.record, num_bins=3)
        self.assertEqual(rebinned["by_timestep"][-1]["timestep_to"], .98)
        self._assert_cold_parity(rebinned)

    def _assert_cold_parity(self, indexed):
        diagnostics.clear_dataset_diagnostics_cache()
        cold = diagnostics.analyze_dataset_diagnostics(self.record, num_bins=3)
        self.assertEqual({k: v for k, v in indexed["summary"].items() if k != "mean_loss"},
                         {k: v for k, v in cold["summary"].items() if k != "mean_loss"})
        self.assertAlmostEqual(indexed["summary"]["mean_loss"], cold["summary"]["mean_loss"])
        for warm_bin, cold_bin in zip(indexed["by_timestep"], cold["by_timestep"], strict=True):
            self.assertEqual(warm_bin["count"], cold_bin["count"])
            self.assertAlmostEqual(warm_bin["mean_loss"], cold_bin["mean_loss"])
        cold_images = {image["image_id"]: image for image in cold["by_image"]}
        for image in indexed["by_image"]:
            comparison = cold_images[image["image_id"]]
            for field in ("count", "comparable_count", "epochs", "status", "resolutions", "subsets"):
                self.assertEqual(image[field], comparison[field])
            for field in ("mean_loss", "mean_residual", "slope"):
                if image[field] is None:
                    self.assertIsNone(comparison[field])
                else:
                    self.assertAlmostEqual(image[field], comparison[field])

    def test_http_revision_and_isolation_across_selections_and_log_rewrite(self):
        self.add(self.sample("first.png", .1, 1.))
        self.add({"run_id": "second"}, self.sample("second.png", .3, 2.))
        app = FastAPI()
        app.include_router(router)
        url = "/monitor/dataset-diagnostics"
        with TestClient(app) as client:
            ref = {"run_dir": self.record["run_dir"]}
            first = client.get(url, params={**ref, "run_id": "first"}).json()["data"]
            reply = client.get(url, params={**ref, "run_id": "first", "known_revision": first["revision"]}).json()
            self.assertEqual(reply["revision"], first["revision"])
            self.assertEqual(reply["data"], {"revision": first["revision"], "unchanged": True})
            second = client.get(url, params={**ref, "known_revision": first["revision"]}).json()["data"]
            self.assertEqual(second["run_id"], "second")
            self.assertNotEqual(second["revision"], first["revision"])
            combined = client.get(url, params={**ref, "run_id": "all"}).json()["data"]
            self.assertEqual({image["name"] for image in combined["by_image"]}, {"first.png", "second.png"})
            wrong = client.get(url + "/image", params={**ref, "image_id": first["by_image"][0]["image_id"]})
            self.assertEqual(wrong.status_code, 404)
            detail = client.get(url + "/image", params={**ref, "run_id": "first", "image_id": first["by_image"][0]["image_id"]})
            self.assertEqual(detail.json()["data"]["revision"], first["revision"])

            samples = [self.sample(f"replacement{i}.png", .5, i + 1., step=i) for i in range(6)]
            self.add({"run_id": "replacement"}, *samples, mode="w")
            rewritten = client.get(url, params={**ref, "known_revision": second["revision"]}).json()["data"]
            self.assertEqual(rewritten["available_runs"], ["replacement"])
            self.assertEqual(rewritten["summary"]["samples"], 6)
            self.assertEqual({image["name"] for image in rewritten["by_image"]}, {f"replacement{i}.png" for i in range(6)})

    def test_cache_eviction_preserves_revisions_and_file_isolation(self):
        self.add(self.sample("common.png", .25, 1.0))
        other_run = self.output / "other-index"
        control = other_run / "log" / ".run-control"
        control.mkdir(parents=True)
        loss = control / "loss.jsonl"
        loss.write_text(json.dumps({"run_id": "first"}) + "\n" + json.dumps(self.sample("common.png", .25, 2.0)) + "\n",
                        encoding="utf-8")
        other_record = {**self.record, "run_dir": "output/other-index", "run_path": other_run}
        with patch.object(diagnostics, "_MAX_CACHED_FILES", 1):
            first = diagnostics.analyze_dataset_diagnostics(self.record)
            other = diagnostics.analyze_dataset_diagnostics(other_record)
            self.assertEqual(other["by_image"][0]["mean_loss"], 2.0)
            self.assertNotEqual(first["revision"], other["revision"])
            self.assertEqual(diagnostics.analyze_dataset_diagnostics(self.record, known_revision=first["revision"]),
                             {"revision": first["revision"], "unchanged": True})
            detail = diagnostics.read_dataset_diagnostic_image(self.record, image_id=first["by_image"][0]["image_id"])
            self.assertEqual(detail["revision"], first["revision"])
            self.assertEqual(detail["image"]["mean_loss"], 1.0)

    def test_partial_trailing_epoch_with_single_peer_does_not_hijack_slope(self):
        diagnostics.clear_dataset_diagnostics_cache()
        self.add({"run_id": "partial_ep"}, mode="w")
        step = 0
        # 3 complete epochs with 4 images at constant parity (slope == 0)
        for ep in (1, 2, 3):
            for name in ("a.png", "b.png", "c.png", "d.png"):
                step += 1
                self.add(self.sample(name, 0.5, 0.2, ep, step))
        # Incomplete 4th epoch: only 1 peer (b.png) with huge outlier loss before training stopped
        self.add(self.sample("a.png", 0.5, 0.2, 4, step + 1), self.sample("b.png", 0.5, 0.02, 4, step + 2))
        res = diagnostics.analyze_dataset_diagnostics(self.record, min_count=1)
        a_item = next(img for img in res["by_image"] if img["name"] == "a.png")
        self.assertAlmostEqual(a_item["slope"], 0.0)

    def test_batch_scandir_matches_single_stat_including_symlinks_and_missing(self):
        import os

        folder = self.root / "batch_dir"
        folder.mkdir()
        img1 = folder / "one.png"
        img2 = folder / "two.JPG"
        strasse = folder / "Straße.png"
        img1.write_bytes(b"pngdata")
        img2.write_bytes(b"jpgdata-longer")
        strasse.write_bytes(b"strasse-data")
        missing = folder / "missing.png"
        bad_ext = folder / "notes.txt"
        bad_ext.write_text("not-image", encoding="utf-8")
        dir_as_png = folder / "subdir.png"
        dir_as_png.mkdir()
        sym_valid = folder / "link_ok.png"
        sym_bad_target = folder / "link_txt.png"
        has_symlinks = False
        try:
            os.symlink(img1, sym_valid)
            os.symlink(bad_ext, sym_bad_target)
            has_symlinks = True
        except OSError:
            pass

        keys = [
            str(img1),
            str(img2),
            str(strasse),
            str(folder / "Strasse.png"),
            str(missing),
            str(bad_ext),
            str(dir_as_png),
        ]
        for idx in range(diagnostics._BATCH_SCANDIR_MIN_FILES):
            pad = folder / f"pad_{idx}.png"
            if idx % 2 == 0:
                pad.write_bytes(f"pad-{idx}".encode())
            keys.append(str(pad))
        if os.name == "nt":
            keys.append(str(folder / "ONE.PNG"))
        if has_symlinks:
            keys.extend([str(sym_valid), str(sym_bad_target)])

        expected = {
            k: ((str(r), v) if r is not None else (None, ""))
            for k, (r, v) in ((k, diagnostics._resolve_local_image_with_stat(k)) for k in keys)
        }
        with patch.object(diagnostics, "_scan_local_image_dir", wraps=diagnostics._scan_local_image_dir) as scan_spy:
            batch = diagnostics._stat_local_images_batch(str(self.path), keys, cache_epoch=(99, 1))
            self.assertEqual(scan_spy.call_count, 1)
        self.assertEqual(batch, expected)
        self.assertEqual(batch[str(folder / "Strasse.png")], (None, ""))
        self.assertEqual(batch[str(strasse)][0], str(strasse.resolve()))
        if os.name == "nt":
            self.assertEqual(batch[str(folder / "ONE.PNG")][0], str(img1.resolve()))
        self.assertEqual(batch[str(missing)], (None, ""))
        self.assertEqual(batch[str(bad_ext)], (None, ""))
        self.assertEqual(batch[str(dir_as_png)], (None, ""))
        if has_symlinks:
            self.assertEqual(batch[str(sym_valid)][0], str(img1.resolve()))
            self.assertEqual(batch[str(sym_bad_target)], (None, ""))

    def test_evicted_state_late_write_and_drop_do_not_clobber_reopened_instance(self):
        img = self.root / "reopen.png"
        img.write_bytes(b"initial")
        self.add(self.sample(img, 0.5, 0.25, epoch=1, step=1))

        # Bump old instance's local_generation to a high number
        diagnostics.analyze_dataset_diagnostics(self.record, min_count=1)
        for _ in range(4):
            diagnostics.analyze_dataset_diagnostics(self.record, min_count=1, refresh_local=True)
        old_epoch, _ = diagnostics._local_stat_cache[str(self.path)]
        old_token, old_gen = old_epoch
        self.assertGreaterEqual(old_gen, 5)

        # Evict old instance from _file_cache via another run
        other_run = self.output / "evict-reopen-other"
        other_ctrl = other_run / "log" / ".run-control"
        other_ctrl.mkdir(parents=True)
        (other_ctrl / "loss.jsonl").write_text(
            json.dumps({"run_id": "r2"}) + "\n" + json.dumps(self.sample("other.png", 0.5, 0.2)) + "\n",
            encoding="utf-8",
        )
        other_rec = {**self.record, "run_dir": "output/evict-reopen-other", "run_path": other_run}
        with patch.object(diagnostics, "_MAX_CACHED_FILES", 1):
            diagnostics.analyze_dataset_diagnostics(other_rec, min_count=1)
        self.assertNotIn(str(self.path), diagnostics._local_stat_cache)

        # Reopen the original run: new _LossFileState gets higher state_token and starts at generation=1
        with patch.object(diagnostics, "_MAX_CACHED_FILES", 1):
            reopened = diagnostics.analyze_dataset_diagnostics(self.record, min_count=1)
        self.assertTrue(bool(reopened["by_image"][0]["thumb_url"]))
        new_epoch, new_items = diagnostics._local_stat_cache[str(self.path)]
        new_token, new_gen = new_epoch
        self.assertGreater(new_token, old_token)
        self.assertEqual(new_gen, 2)
        self.assertLess(new_gen, old_gen)

        # Late write from evicted instance with higher generation must be ignored
        diagnostics._store_local_stat_entries(str(self.path), (old_token, old_gen + 10), {"late.png": ("late", "9-9")})
        self.assertEqual(diagnostics._local_stat_cache[str(self.path)][0], new_epoch)
        self.assertNotIn("late.png", diagnostics._local_stat_cache[str(self.path)][1])
        self.assertIn(reopened["by_image"][0]["image"], new_items)

        # Late drop from evicted instance must not delete new instance's bucket
        diagnostics._drop_local_stat_bucket(str(self.path), max_token=old_token)
        self.assertIn(str(self.path), diagnostics._local_stat_cache)
        diagnostics._drop_local_stat_bucket(str(self.path), max_token=new_token)
        self.assertNotIn(str(self.path), diagnostics._local_stat_cache)

    def test_unicode_casefold_dirs_same_filename_stay_distinct_while_ascii_case_aliases_merge(self):
        from PIL import Image

        dir_sharp = self.root / "Straße"
        dir_ss = self.root / "Strasse"
        dir_other = self.root / "other"
        dir_sharp.mkdir()
        dir_ss.mkdir()
        dir_other.mkdir()

        p_sharp = dir_sharp / "img0.png"
        p_ss = dir_ss / "img0.png"
        p_other = dir_other / "img0.png"
        Image.new("RGB", (20, 20), (200, 30, 30)).save(p_sharp)
        Image.new("RGB", (36, 36), (30, 200, 30)).save(p_ss)
        Image.new("RGB", (24, 24), (30, 30, 200)).save(p_other)

        p_other_upper = str(dir_other / "IMG0.PNG")
        sharp_row = self.sample(p_sharp, 0.5, 0.1, epoch=1, step=1)
        ss_row = self.sample(p_ss, 0.5, 0.9, epoch=1, step=2)
        other_rows = [
            self.sample(p_other, 0.5, 0.2, epoch=1, step=3),
            self.sample(p_other_upper, 0.5, 0.4, epoch=1, step=4),
        ]

        for order_name, first_rows in (("forward", [sharp_row, ss_row]), ("reverse", [ss_row, sharp_row])):
            with self.subTest(order=order_name):
                diagnostics.clear_dataset_diagnostics_cache()
                self.add({"run_id": f"unicode-{order_name}"}, *first_rows, *other_rows, mode="w")
                result = diagnostics.analyze_dataset_diagnostics(self.record, num_bins=3, min_count=1)
                self.assertEqual(len(result["by_image"]), 3)

                by_parent = {}
                for entry in result["by_image"]:
                    norm_key = entry["image"].replace("\\", "/")
                    parent = norm_key.rsplit("/", 2)[-2]
                    by_parent[parent] = entry
                self.assertEqual(set(by_parent), {"Straße", "Strasse", "other"})

                sharp_entry = by_parent["Straße"]
                ss_entry = by_parent["Strasse"]
                other_entry = by_parent["other"]
                self.assertNotEqual(sharp_entry["image_id"], ss_entry["image_id"])
                self.assertEqual(sharp_entry["count"], 1)
                self.assertAlmostEqual(sharp_entry["mean_loss"], 0.1, places=6)
                self.assertEqual(ss_entry["count"], 1)
                self.assertAlmostEqual(ss_entry["mean_loss"], 0.9, places=6)
                self.assertEqual(other_entry["count"], 2)
                self.assertAlmostEqual(other_entry["mean_loss"], 0.3, places=6)

                dir_keys = [d["key"] for d in result["by_directory"]]
                self.assertEqual(len(dir_keys), 3)
                self.assertTrue(any("Straße" in key for key in dir_keys))
                self.assertTrue(any("Strasse" in key for key in dir_keys))

                sharp_detail = diagnostics.read_dataset_diagnostic_image(
                    self.record, image_id=sharp_entry["image_id"], min_count=1,
                )
                ss_detail = diagnostics.read_dataset_diagnostic_image(
                    self.record, image_id=ss_entry["image_id"], min_count=1,
                )
                self.assertEqual(sharp_detail["file_info"]["width"], 20)
                self.assertEqual(ss_detail["file_info"]["width"], 36)
