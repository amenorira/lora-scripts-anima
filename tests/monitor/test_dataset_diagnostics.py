import json
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from backend.monitor import dataset_diagnostics, run_registry
from backend.monitor.routes import router as monitor_router
from backend.server.routes.image_preview import router as image_preview_router
from tests.monitor.test_cross_drive_outputs import CrossDriveSandbox


class DatasetDiagnosticsTests(CrossDriveSandbox):
    def setUp(self):
        super().setUp()
        dataset_diagnostics.clear_dataset_diagnostics_cache()

    def tearDown(self):
        dataset_diagnostics.clear_dataset_diagnostics_cache()
        super().tearDown()

    def _create_run(
        self,
        name: str = "demo",
        *,
        profile: str = "anima-lora",
        manifest: dict | None = None,
        loss_lines: list[str] | None = None,
    ) -> Path:
        run = self.output / name
        run.mkdir(parents=True, exist_ok=True)
        self._write_config(run / "config.toml", self.external / name, name)
        with (run / "config.toml").open("a", encoding="utf-8") as stream:
            stream.write('caption_extension = ".txt"\n')
        run_registry.write_run_record(
            run,
            artifact_dir=self.external / name,
            task_id=f"{name}-task",
            extra={"profile_id": profile},
        )
        ctrl = run / "log" / ".run-control"
        ctrl.mkdir(parents=True, exist_ok=True)
        if manifest is not None:
            (ctrl / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if loss_lines is not None:
            (ctrl / "loss.jsonl").write_text("\n".join(loss_lines) + ("\n" if loss_lines else ""), encoding="utf-8")
        return run

    def test_incremental_read_handles_incomplete_line_and_reset(self):
        manifest = {"training": {"num_processes": 2}}
        run = self._create_run("inc", profile="sdxl-lora", manifest=manifest, loss_lines=[json.dumps({"run_id": "r1", "ts": 1.0})])
        loss_path = run / "log" / ".run-control" / "loss.jsonl"
        row1 = json.dumps({"step": 1, "epoch": 1, "image": "a.png", "timestep": 500.0, "loss": 0.25, "width": 512, "height": 512})
        row2 = json.dumps({"step": 2, "epoch": 2, "image": "a.png", "timestep": 500.0, "loss": 0.20, "width": 512, "height": 512})
        # Append complete row1 + incomplete trailing line
        with loss_path.open("ab") as f:
            f.write((row1 + "\n" + row2[:20]).encode("utf-8"))

        record = run_registry.load_run_record(run)
        first = dataset_diagnostics.analyze_dataset_diagnostics(record, min_count=1)
        self.assertEqual(first["summary"]["samples"], 1)
        self.assertTrue(first["summary"]["multi_gpu_partial"])
        self.assertEqual(first["timestep_scale"], "thousand")
        self.assertFalse(first["summary"]["has_slope"])

        # Complete the second line
        with loss_path.open("ab") as f:
            f.write((row2[20:] + "\n").encode("utf-8"))
        second = dataset_diagnostics.analyze_dataset_diagnostics(record, min_count=1)
        self.assertEqual(second["summary"]["samples"], 2)

        # Truncate and rewrite with fewer bytes
        loss_path.write_text(json.dumps({"run_id": "r2", "ts": 2.0}) + "\n" + row1 + "\n", encoding="utf-8")
        third = dataset_diagnostics.analyze_dataset_diagnostics(record, min_count=1)
        self.assertEqual(third["run_id"], "r2")
        self.assertEqual(third["summary"]["samples"], 1)

    def test_http_routes_and_image_preview_security(self):
        img = self.root / "sample_pic.png"
        Image.new("RGB", (32, 32), (20, 180, 90)).save(img)
        img.with_suffix(".txt").write_text("cat, grass", encoding="utf-8")

        run_ok = self._create_run(
            "api_ok",
            loss_lines=[
                json.dumps({"run_id": "r1", "ts": 1.0}),
                json.dumps({"step": 1, "epoch": 1, "image": str(img), "timestep": 0.5, "loss": 0.3, "width": 512, "height": 512}),
            ],
        )
        run_krea = self._create_run("api_krea", profile="krea2-lora")
        run_legacy = self._create_run("api_legacy", profile="sdxl-lora")

        test_app = FastAPI()
        test_app.include_router(monitor_router, prefix="/api")
        test_app.include_router(image_preview_router, prefix="/api")
        with TestClient(test_app) as client:
            resp = client.get("/api/monitor/dataset-diagnostics", params={"run_dir": "output/api_ok", "min_count": 1})
            self.assertEqual(resp.status_code, 200)
            payload = resp.json()["data"]
            self.assertTrue(payload["available"])
            image_id = payload["by_image"][0]["image_id"]

            detail_resp = client.get("/api/monitor/dataset-diagnostics/image", params={"run_dir": "output/api_ok", "image_id": image_id})
            self.assertEqual(detail_resp.status_code, 200)
            self.assertEqual(detail_resp.json()["data"]["caption"]["text"], "cat, grass")

            with patch("backend.image_preview.IMAGE_PREVIEW_CACHE_DIR", self.root / "preview-cache"):
                preview_resp = client.get("/api/image-preview", params={"scope": "loss_sample", "run_dir": "output/api_ok", "path": image_id, "variant": "thumb"})
                self.assertEqual(preview_resp.status_code, 200)
                self.assertEqual(preview_resp.headers["content-type"], "image/webp")

            # Reject unknown / traversal paths
            self.assertEqual(
                client.get("/api/image-preview", params={"scope": "loss_sample", "run_dir": "output/api_ok", "path": "../secret.png", "variant": "thumb"}).status_code,
                404,
            )
            self.assertEqual(
                client.get("/api/image-preview", params={"scope": "loss_sample", "run_dir": "output/api_ok", "path": "0" * 16, "variant": "thumb"}).status_code,
                404,
            )
            self.assertEqual(
                client.get("/api/monitor/dataset-diagnostics/image", params={"run_dir": "output/api_ok", "image_id": "bad"}).status_code,
                404,
            )

            # Unsupported & legacy states
            krea_data = client.get("/api/monitor/dataset-diagnostics", params={"run_dir": "output/api_krea"}).json()["data"]
            self.assertEqual((krea_data["available"], krea_data["reason"]), (False, "unsupported_engine"))

            legacy_data = client.get("/api/monitor/dataset-diagnostics", params={"run_dir": "output/api_legacy"}).json()["data"]
            self.assertEqual((legacy_data["available"], legacy_data["reason"]), (False, "not_recorded"))

    def test_historical_manifest_isolation_and_expected_coverage(self):
        lines = [
            json.dumps({"run_id": "r1", "ts": 1.0}),
            json.dumps({"step": 1, "epoch": 1, "image": "old/a.png", "timestep": 0.4, "loss": 0.25, "dataset": 0, "subset": 0, "width": 512, "height": 512, "batch_size": 1, "loss_weight": 1.0}),
            json.dumps({"step": 2, "epoch": 1, "image": "old/b.png", "timestep": 0.6, "loss": 0.30, "dataset": 0, "subset": 0, "width": 512, "height": 512, "batch_size": 1, "loss_weight": 1.0}),
            json.dumps({"run_id": "r2", "ts": 2.0}),
            json.dumps({"step": 1, "epoch": 1, "image": "reg/c.png", "timestep": 0.4, "loss": 0.20, "dataset": 0, "subset": 0, "width": 512, "height": 512, "batch_size": 1, "loss_weight": 1.0}),
        ]
        manifest = {
            "run_id": "r2",
            "args": {"timestep_sampling": "sigmoid", "min_timestep": 100, "max_timestep": 900},
            "metadata": {
                "ss_datasets": [
                    {
                        "subsets": [
                            {"image_dir": "new_reg_sub", "is_reg": True, "img_count": 10, "num_repeats": 3},
                        ]
                    }
                ]
            },
        }
        run = self._create_run("multi_run_iso", manifest=manifest, loss_lines=lines)
        record = run_registry.load_run_record(run)

        latest = dataset_diagnostics.analyze_dataset_diagnostics(record, run_id="r2", min_count=1)
        self.assertEqual(latest["summary"]["images_total"], 1)
        self.assertEqual(latest["summary"]["images_expected"], 10)
        self.assertEqual(latest["by_subset"][0]["label"], "new_reg_sub")
        self.assertEqual(latest["by_subset"][0]["is_reg"], True)
        self.assertEqual(latest["by_subset"][0]["expected_images"], 10)
        self.assertEqual(latest["by_subset"][0]["num_repeats"], 3)
        self.assertEqual(latest["sampling_config"]["timestep_sampling"], "sigmoid")

        # Viewing older segment r1 or merged "all" must not inherit r2 manifest labels, is_reg, config, or expected count
        for sel in ("r1", "all"):
            hist = dataset_diagnostics.analyze_dataset_diagnostics(record, run_id=sel, min_count=1)
            self.assertIsNone(hist["summary"]["images_expected"])
            self.assertEqual(hist["sampling_config"], {})
            self.assertEqual(hist["by_subset"][0]["label"], "0-0")
            self.assertIsNone(hist["by_subset"][0]["is_reg"])
            self.assertNotIn("expected_images", hist["by_subset"][0])

    def test_long_log_preserves_first_non_finite_before_truncation(self):
        lines = [json.dumps({"run_id": "long1", "ts": 1.0})]
        for step in range(1, 506):
            is_nan = step in (1, 505)
            lines.append(json.dumps({
                "step": step, "epoch": 1 + (step - 1) // 100, "image": "hero.png",
                "timestep": 0.5, "loss": (None if is_nan else 0.25),
                "dataset": 0, "subset": 0, "width": 512, "height": 512, "batch_size": 1,
            }))
        run = self._create_run("long_nan", loss_lines=lines)
        record = run_registry.load_run_record(run)
        ov = dataset_diagnostics.analyze_dataset_diagnostics(record, min_count=1)
        img_id = ov["by_image"][0]["image_id"]
        detail = dataset_diagnostics.read_dataset_diagnostic_image(record, image_id=img_id, min_count=1)
        self.assertTrue(detail["samples_truncated"])
        self.assertEqual(len(detail["samples"]), 500)
        self.assertEqual(detail["first_non_finite"]["step"], 1)
        self.assertEqual(detail["first_non_finite"]["epoch"], 1)
        self.assertTrue(detail["first_non_finite"]["non_finite"])
        self.assertEqual(detail["thresholds"]["high_residual"], 0.20)
        # Early NaN sample at step 1 must be preserved in plotted samples even after 500-item truncation
        self.assertEqual(detail["samples"][0]["step"], 1)
        self.assertTrue(detail["samples"][0]["non_finite"])
        self.assertEqual(detail["samples"][-1]["step"], 505)

    def test_timestep_profile_quartiles_trend_and_nan_attribution(self):
        # Single-epoch run keeps trend=None and omits p25/p75 when < 4 samples in bin
        single_lines = [json.dumps({"run_id": "ep1", "ts": 1.0})]
        for idx, (t, loss) in enumerate(((0.90, 0.40), (0.91, 0.50), (0.10, 0.20)), start=1):
            single_lines.append(json.dumps({
                "step": idx, "epoch": 1, "image": f"s{idx}.png",
                "timestep": t, "loss": loss,
                "dataset": 0, "subset": 0, "width": 512, "height": 512, "batch_size": 1,
            }))
        single_run = self._create_run("single_ep", loss_lines=single_lines)
        single_ov = dataset_diagnostics.analyze_dataset_diagnostics(run_registry.load_run_record(single_run), min_count=1)
        self.assertIsNone(single_ov["noise_zones"]["high"]["trend"])
        self.assertIsNone(single_ov["timestep_profile"]["bins"][16]["trend"])
        self.assertIsNone(single_ov["timestep_profile"]["bins"][16]["p25"])

        # Multi-epoch run computes bin quartiles (>= 4 samples), epoch-halves trend, NaN attribution, and extended config
        lines = [json.dumps({"run_id": "ep4", "ts": 1.0})]
        step = 0
        # High-noise bin 16 (t ~ 0.90) drops 0.60 -> 0.30 (-50%); Low-noise bin 2 (t ~ 0.12) stays flat 0.20 -> 0.20
        for ep in (1, 2, 3, 4):
            hi_base = 0.60 if ep <= 2 else 0.30
            for img, offset in (("a.png", -0.05), ("b.png", 0.05)):
                step += 1
                lines.append(json.dumps({
                    "step": step, "epoch": ep, "image": img, "timestep": 0.90, "loss": hi_base + offset,
                    "dataset": 0, "subset": 0, "width": 1024, "height": 1024, "batch_size": 1,
                }))
                step += 1
                lines.append(json.dumps({
                    "step": step, "epoch": ep, "image": img, "timestep": 0.12, "loss": 0.20 + offset * 0.2,
                    "dataset": 0, "subset": 0, "width": 1024, "height": 1024, "batch_size": 1,
                }))
        # Two NaN rows in high-noise bin 16 and one in low-noise bin 0
        lines.append(json.dumps({"step": step + 1, "epoch": 4, "image": "a.png", "timestep": 0.91, "loss": None, "dataset": 0, "subset": 0, "width": 1024, "height": 1024, "batch_size": 1}))
        lines.append(json.dumps({"step": step + 2, "epoch": 4, "image": "b.png", "timestep": 0.92, "loss": None, "dataset": 0, "subset": 0, "width": 1024, "height": 1024, "batch_size": 1}))
        lines.append(json.dumps({"step": step + 3, "epoch": 4, "image": "a.png", "timestep": 0.02, "loss": None, "dataset": 0, "subset": 0, "width": 1024, "height": 1024, "batch_size": 1}))

        manifest = {
            "args": {
                "timestep_sampling": "truncated_logit_normal",
                "discrete_flow_shift": 2.0,
                "logit_mean": 0.1,
                "logit_std": 1.1,
                "timestep_cutoff": 0.95,
                "timestep_uniform_ratio": 0.05,
                "resolution": [1024, 1024],
            }
        }
        run = self._create_run("multi_ep_rich", manifest=manifest, loss_lines=lines)
        ov = dataset_diagnostics.analyze_dataset_diagnostics(run_registry.load_run_record(run), min_count=1)
        cfg = ov["sampling_config"]
        self.assertEqual(cfg["logit_mean"], 0.1)
        self.assertEqual(cfg["logit_std"], 1.1)
        self.assertEqual(cfg["timestep_cutoff"], 0.95)
        self.assertEqual(cfg["timestep_uniform_ratio"], 0.05)
        self.assertEqual(cfg["resolution"], "1024,1024")

        self.assertAlmostEqual(ov["noise_zones"]["high"]["trend"], -0.5, places=4)
        self.assertAlmostEqual(ov["noise_zones"]["low"]["trend"], 0.0, places=4)
        self.assertEqual(ov["noise_zones"]["high"]["non_finite_count"], 2)
        self.assertEqual(ov["noise_zones"]["low"]["non_finite_count"], 1)

        bin_hi = ov["timestep_profile"]["bins"][16]
        self.assertEqual(bin_hi["count"], 8)
        self.assertEqual(bin_hi["non_finite_count"], 2)
        self.assertAlmostEqual(bin_hi["trend"], -0.5, places=4)
        self.assertIsNotNone(bin_hi["p25"])
        self.assertIsNotNone(bin_hi["p75"])
        self.assertGreater(bin_hi["p75"], bin_hi["p25"])
        self.assertEqual(ov["timestep_profile"]["bins"][0]["non_finite_count"], 1)

    def test_subset_timestep_offset_alignment(self):
        lines = [
            json.dumps({"run_id": "old", "ts": 1.0}),
            json.dumps({"step": 1, "epoch": 1, "image": "old/a.png", "timestep": 0.4, "loss": 0.25, "dataset": 0, "subset": 0, "width": 512, "height": 512, "batch_size": 1}),
            json.dumps({"run_id": "curr", "ts": 2.0}),
            json.dumps({"step": 1, "epoch": 1, "image": "char/a.png", "timestep": 0.6, "loss": 0.30, "dataset": 0, "subset": 0, "width": 1024, "height": 1024, "batch_size": 1}),
            json.dumps({"step": 2, "epoch": 1, "image": "reg/b.png", "timestep": 0.5, "loss": 0.22, "dataset": 0, "subset": 1, "width": 1024, "height": 1024, "batch_size": 1, "loss_weight": 0.5}),
            json.dumps({"step": 3, "epoch": 1, "image": "plain/c.png", "timestep": 0.5, "loss": 0.24, "dataset": 0, "subset": 2, "width": 1024, "height": 1024, "batch_size": 1}),
        ]
        manifest = {
            "run_id": "curr",
            "args": {"timestep_sampling": "sigmoid", "sigmoid_scale": 1.0},
            "metadata": {
                "ss_datasets": [
                    {
                        "subsets": [
                            {"image_dir": "10_char", "is_reg": False, "img_count": 5, "num_repeats": 2},
                            {"image_dir": "1_reg", "is_reg": True, "img_count": 5, "num_repeats": 1},
                            {"image_dir": "5_plain", "is_reg": False, "img_count": 5, "num_repeats": 1},
                        ]
                    }
                ]
            },
        }
        run = self._create_run("subset_offset", manifest=manifest, loss_lines=lines)
        # First config subset (empty_skipped) is skipped at runtime, shifting surviving subset indices by +1.
        dataset_toml = "\n".join([
            "[[datasets]]",
            "[[datasets.subsets]]",
            'image_dir = "D:/ds/empty_skipped"',
            "num_repeats = 1",
            "[datasets.subsets.custom_attributes.timestep_sampling]",
            "offset = -1.5",
            "",
            "[[datasets.subsets]]",
            'image_dir = "D:/ds/10_char"',
            "num_repeats = 2",
            "[datasets.subsets.custom_attributes.timestep_sampling]",
            "offset = 0.85",
            "",
            "[[datasets.subsets]]",
            'image_dir = "D:/ds/1_reg"',
            "is_reg = true",
            "num_repeats = 1",
            "[datasets.subsets.custom_attributes.timestep_sampling]",
            "offset = -0.7",
            "",
            "[[datasets.subsets]]",
            'image_dir = "D:/ds/5_plain"',
            "num_repeats = 1",
            "",
        ])
        (run / "dataset.toml").write_text(dataset_toml, encoding="utf-8")
        record = run_registry.load_run_record(run)
        curr = dataset_diagnostics.analyze_dataset_diagnostics(record, run_id="curr", min_count=1)
        self.assertEqual([item["key"] for item in curr["by_subset"]], ["0-0", "0-2", "0-1"])
        by_sub = {item["key"]: item for item in curr["by_subset"]}
        self.assertAlmostEqual(by_sub["0-0"]["timestep_offset"], 0.85)
        self.assertAlmostEqual(by_sub["0-1"]["timestep_offset"], -0.7)
        self.assertNotIn("timestep_offset", by_sub["0-2"])

        # Inherit custom_attributes.timestep_sampling.offset from [[datasets]] and [general]
        inherited_toml = "\n".join([
            "[general.custom_attributes.timestep_sampling]",
            "offset = 0.25",
            "",
            "[[datasets]]",
            "[datasets.custom_attributes.timestep_sampling]",
            "offset = 0.45",
            "[[datasets.subsets]]",
            'image_dir = "D:/ds/10_char"',
            "num_repeats = 2",
            "[[datasets.subsets]]",
            'image_dir = "D:/ds/1_reg"',
            "is_reg = true",
            "num_repeats = 1",
            "[[datasets.subsets]]",
            'image_dir = "D:/ds/5_plain"',
            "num_repeats = 1",
            "[datasets.subsets.custom_attributes.timestep_sampling]",
            "offset = -0.3",
        ])
        (run / "dataset.toml").write_text(inherited_toml, encoding="utf-8")
        dataset_diagnostics.clear_dataset_diagnostics_cache()
        inherited = dataset_diagnostics.analyze_dataset_diagnostics(record, run_id="curr", min_count=1)
        inh_sub = {item["key"]: item for item in inherited["by_subset"]}
        self.assertAlmostEqual(inh_sub["0-0"]["timestep_offset"], 0.45)
        self.assertAlmostEqual(inh_sub["0-1"]["timestep_offset"], 0.45)
        self.assertAlmostEqual(inh_sub["0-2"]["timestep_offset"], -0.3)

        for hist_id in ("old", "all"):
            hist = dataset_diagnostics.analyze_dataset_diagnostics(record, run_id=hist_id, min_count=1)
            for item in hist["by_subset"]:
                self.assertNotIn("timestep_offset", item)

    def test_trajectory_has_no_future_leakage_for_converging_identical_images(self):
        # P0-1: 3 identical images converging 1.0 -> 0.2 synchronously must stay at 0.0 / normal every epoch
        lines = [json.dumps({"run_id": "conv", "ts": 1.0})]
        step = 0
        for ep, loss_val in ((1, 1.0), (2, 0.8), (3, 0.6), (4, 0.4), (5, 0.2)):
            for name in ("a.png", "b.png", "c.png"):
                step += 1
                lines.append(json.dumps({
                    "step": step, "epoch": ep, "image": name,
                    "dataset": 0, "subset": 0, "timestep": 0.5, "loss": loss_val,
                    "width": 512, "height": 512, "batch_size": 1, "loss_weight": 1.0,
                }))
        run = self._create_run("conv_no_leak", loss_lines=lines)
        record = run_registry.load_run_record(run)
        ov = dataset_diagnostics.analyze_dataset_diagnostics(record, min_count=3)
        a_img = next(item for item in ov["by_image"] if item["name"] == "a.png")
        detail = dataset_diagnostics.read_dataset_diagnostic_image(record, image_id=a_img["image_id"], min_count=3)
        traj = detail["trajectory"]
        self.assertEqual([pt["epoch"] for pt in traj], [3, 4, 5])
        for pt in traj:
            self.assertAlmostEqual(pt["mean_residual"], 0.0, places=6)
            self.assertAlmostEqual(pt["slope"], 0.0, places=6)
            self.assertEqual(pt["status"], "normal")

    def test_reg_mode_isolates_baseline_supports_fallback_and_detail_flags(self):
        # P0-2 & Contract #1/#2/#3: exclude low-loss reg images from train baseline, pure-reg fallback, lightweight flags
        lines = [json.dumps({"run_id": "reg_iso", "ts": 1.0})]
        step = 0
        for ep in (1, 2, 3):
            for name in ("train_a.png", "train_b.png"):
                step += 1
                lines.append(json.dumps({
                    "step": step, "epoch": ep, "image": f"train/{name}",
                    "dataset": 0, "subset": 0, "timestep": 0.5, "loss": 0.50,
                    "width": 512, "height": 512, "batch_size": 1, "loss_weight": 1.0,
                }))
            for name in ("reg_a.png", "reg_b.png"):
                step += 1
                lines.append(json.dumps({
                    "step": step, "epoch": ep, "image": f"reg/{name}",
                    "dataset": 0, "subset": 1, "timestep": 0.5, "loss": 0.10,
                    "width": 512, "height": 512, "batch_size": 1, "loss_weight": 0.5,
                }))
        manifest = {
            "run_id": "reg_iso",
            "metadata": {
                "ss_datasets": [{
                    "subsets": [
                        {"image_dir": "10_train", "is_reg": False, "img_count": 2, "num_repeats": 1},
                        {"image_dir": "1_reg", "is_reg": True, "img_count": 2, "num_repeats": 1},
                    ]
                }]
            },
        }
        run = self._create_run("reg_iso_run", manifest=manifest, loss_lines=lines)
        record = run_registry.load_run_record(run)

        all_res = dataset_diagnostics.analyze_dataset_diagnostics(record, min_count=1, reg_mode="all")
        excl_res = dataset_diagnostics.analyze_dataset_diagnostics(record, min_count=1, reg_mode="exclude")
        only_res = dataset_diagnostics.analyze_dataset_diagnostics(record, min_count=1, reg_mode="only")

        self.assertEqual(all_res["reg_mode"], "all")
        self.assertEqual(excl_res["reg_mode"], "exclude")
        self.assertEqual(only_res["reg_mode"], "only")
        for res in (all_res, excl_res, only_res):
            self.assertTrue(res["summary"]["has_reg_images"])
            self.assertEqual(res["summary"]["train_images_total"], 2)
            self.assertEqual(res["summary"]["reg_images_total"], 2)

        # In "all", low-loss reg images pull training image residual above +0.20 (attention); in "exclude", train images are 0.0 (normal)
        all_train = next(img for img in all_res["by_image"] if img["name"] == "train_a.png")
        excl_train = next(img for img in excl_res["by_image"] if img["name"] == "train_a.png")
        self.assertGreater(all_train["mean_residual"], 0.20)
        self.assertAlmostEqual(excl_train["mean_residual"], 0.0, places=6)
        self.assertEqual(excl_train["status"], "normal")
        self.assertEqual(excl_res["summary"]["images_total"], 2)
        self.assertEqual(excl_res["summary"]["images_expected"], 2)
        self.assertEqual(only_res["summary"]["images_total"], 2)
        self.assertEqual({img["is_reg"] for img in only_res["by_image"]}, {True})

        # HTTP detail endpoint with reg_mode & lightweight flags (include_local=false, include_profile=false)
        app = FastAPI()
        app.include_router(monitor_router, prefix="/api")
        with TestClient(app) as client:
            light = client.get(
                "/api/monitor/dataset-diagnostics/image",
                params={
                    "run_dir": record["run_dir"],
                    "image_id": excl_train["image_id"],
                    "min_count": 1,
                    "reg_mode": "exclude",
                    "include_local": "false",
                    "include_profile": "false",
                },
            ).json()["data"]
            self.assertEqual(light["reg_mode"], "exclude")
            self.assertAlmostEqual(light["image"]["mean_residual"], 0.0, places=6)
            self.assertNotIn("caption", light)
            self.assertNotIn("file_info", light)
            self.assertNotIn("by_timestep", light)
            self.assertNotIn("timestep_profile", light)

            # Reg image excluded when reg_mode=exclude -> 404
            reg_id = only_res["by_image"][0]["image_id"]
            self.assertEqual(
                client.get(
                    "/api/monitor/dataset-diagnostics/image",
                    params={"run_dir": record["run_dir"], "image_id": reg_id, "reg_mode": "exclude"},
                ).status_code,
                404,
            )

        # Pure-reg run with reg_mode="exclude" auto-falls back to "all"
        pure_reg_lines = [
            json.dumps({"run_id": "pure_reg", "ts": 1.0}),
            json.dumps({"step": 1, "epoch": 1, "image": "reg/only.png", "dataset": 0, "subset": 0, "timestep": 0.5, "loss": 0.2, "width": 512, "height": 512, "batch_size": 1, "loss_weight": 0.5}),
        ]
        pure_reg_manifest = {"run_id": "pure_reg", "metadata": {"ss_datasets": [{"subsets": [{"image_dir": "1_reg", "is_reg": True, "img_count": 1}]}]}}
        pure_reg_run = self._create_run("pure_reg_run", manifest=pure_reg_manifest, loss_lines=pure_reg_lines)
        pure_res = dataset_diagnostics.analyze_dataset_diagnostics(run_registry.load_run_record(pure_reg_run), min_count=1, reg_mode="exclude")
        self.assertEqual(pure_res["reg_mode"], "all")
        self.assertEqual(pure_res["summary"]["images_total"], 1)

    def test_pure_and_mixed_nan_groups_remain_visible_with_consistent_counts(self):
        # P0-3: pure-NaN group and mixed-NaN group remain in by_subset / by_resolution / by_directory
        lines = [
            json.dumps({"run_id": "nan_groups", "ts": 1.0}),
            json.dumps({"step": 1, "epoch": 1, "image": "ok/a.png", "dataset": 0, "subset": 0, "timestep": 0.5, "loss": 0.25, "width": 512, "height": 512, "batch_size": 1}),
            json.dumps({"step": 2, "epoch": 1, "image": "ok/b_nan.png", "dataset": 0, "subset": 0, "timestep": 0.5, "loss": None, "width": 512, "height": 512, "batch_size": 1}),
            json.dumps({"step": 3, "epoch": 1, "image": "bad/c_nan.png", "dataset": 0, "subset": 1, "timestep": 0.6, "loss": None, "width": 768, "height": 512, "batch_size": 1}),
            json.dumps({"step": 4, "epoch": 1, "image": "bad/d_nan.png", "dataset": 0, "subset": 1, "timestep": 0.6, "loss": None, "width": 768, "height": 512, "batch_size": 1}),
        ]
        manifest = {
            "run_id": "nan_groups",
            "metadata": {"ss_datasets": [{"subsets": [{"image_dir": "ok_sub", "is_reg": False}, {"image_dir": "bad_sub", "is_reg": False}]}]},
        }
        run = self._create_run("nan_groups_run", manifest=manifest, loss_lines=lines)
        res = dataset_diagnostics.analyze_dataset_diagnostics(run_registry.load_run_record(run), min_count=1)
        by_sub = {item["key"]: item for item in res["by_subset"]}
        by_reso = {item["key"]: item for item in res["by_resolution"]}
        self.assertEqual(by_sub["0-0"]["images"], 2)
        self.assertEqual(by_sub["0-0"]["non_finite_count"], 1)
        self.assertEqual(by_sub["0-1"]["images"], 2)
        self.assertEqual(by_sub["0-1"]["non_finite_count"], 2)
        self.assertEqual(by_sub["0-1"]["label"], "bad_sub")
        self.assertEqual(by_reso["768x512"]["images"], 2)
        self.assertEqual(by_reso["768x512"]["non_finite_count"], 2)
        for dim in ("by_subset", "by_resolution", "by_directory"):
            for item in res[dim]:
                self.assertLessEqual(item["non_finite_count"], item["images"])

    def test_traditional_dir_mode_same_named_train_and_reg_subdirs(self):
        train_img = self.root / "train_root" / "1_person" / "a.png"
        reg_img = self.root / "reg_root" / "1_person" / "b.png"
        train_img.parent.mkdir(parents=True)
        reg_img.parent.mkdir(parents=True)
        train_img.touch()
        reg_img.touch()
        manifest = {
            "run_id": "trad",
            "args": {
                "train_data_dir": str(self.root / "train_root"),
                "reg_data_dir": str(self.root / "reg_root"),
            },
            "metadata": {
                "ss_dataset_dirs": {"1_person": {"n_repeats": 3, "img_count": 5}},
                "ss_reg_dataset_dirs": {"1_person": {"n_repeats": 1, "img_count": 7}},
            },
        }
        lines = [
            json.dumps({"run_id": "trad", "ts": 1.0}),
            json.dumps({"step": 1, "epoch": 1, "image": str(train_img), "dataset": 0, "subset": 0, "timestep": 0.5, "loss": 0.4, "width": 512, "height": 512, "batch_size": 1, "loss_weight": 1.0}),
            json.dumps({"step": 2, "epoch": 1, "image": str(reg_img), "dataset": 0, "subset": 1, "timestep": 0.5, "loss": 0.2, "width": 512, "height": 512, "batch_size": 1, "loss_weight": 1.0}),
        ]
        run = self._create_run("trad_same_dir", manifest=manifest, loss_lines=lines)
        rec = run_registry.load_run_record(run)

        excl = dataset_diagnostics.analyze_dataset_diagnostics(rec, min_count=1, reg_mode="exclude")
        self.assertTrue(excl["summary"]["has_reg_images"])
        self.assertEqual(excl["summary"]["train_images_total"], 1)
        self.assertEqual(excl["summary"]["reg_images_total"], 1)
        self.assertEqual(excl["summary"]["images_total"], 1)
        self.assertEqual(excl["by_image"][0]["name"], "a.png")
        self.assertFalse(excl["by_image"][0]["is_reg"])
        self.assertEqual(excl["summary"]["images_expected"], 5)
        self.assertEqual(excl["by_subset"][0]["num_repeats"], 3)

        only = dataset_diagnostics.analyze_dataset_diagnostics(rec, min_count=1, reg_mode="only")
        self.assertEqual(only["summary"]["images_total"], 1)
        self.assertEqual(only["by_image"][0]["name"], "b.png")
        self.assertTrue(only["by_image"][0]["is_reg"])
        self.assertEqual(only["summary"]["images_expected"], 7)
        self.assertEqual(only["by_subset"][0]["num_repeats"], 1)

    def test_same_image_dual_train_and_reg_roles_filter_independently(self):
        manifest = {
            "run_id": "dual",
            "metadata": {
                "ss_datasets": [
                    {"subsets": [{"image_dir": "1_train", "is_reg": False, "img_count": 1}]},
                    {"subsets": [{"image_dir": "1_reg", "is_reg": True, "img_count": 1}]},
                ]
            },
        }
        lines = [
            json.dumps({"run_id": "dual", "ts": 1.0}),
            json.dumps({"step": 1, "epoch": 1, "image": "shared/a.png", "dataset": 0, "subset": 0, "timestep": 0.5, "loss": 1.0, "width": 512, "height": 512, "batch_size": 1}),
            json.dumps({"step": 2, "epoch": 1, "image": "shared/a.png", "dataset": 1, "subset": 0, "timestep": 0.5, "loss": 10.0, "width": 512, "height": 512, "batch_size": 1}),
        ]
        run = self._create_run("dual_role", manifest=manifest, loss_lines=lines)
        rec = run_registry.load_run_record(run)

        all_res = dataset_diagnostics.analyze_dataset_diagnostics(rec, min_count=1, reg_mode="all")
        excl_res = dataset_diagnostics.analyze_dataset_diagnostics(rec, min_count=1, reg_mode="exclude")
        only_res = dataset_diagnostics.analyze_dataset_diagnostics(rec, min_count=1, reg_mode="only")

        self.assertTrue(all_res["summary"]["has_reg_images"])
        self.assertEqual(all_res["reg_mode"], "all")
        self.assertEqual(all_res["summary"]["samples"], 2)
        self.assertAlmostEqual(all_res["summary"]["mean_loss"], 5.5, places=6)

        self.assertEqual(excl_res["reg_mode"], "exclude")
        self.assertEqual(excl_res["summary"]["samples"], 1)
        self.assertAlmostEqual(excl_res["summary"]["mean_loss"], 1.0, places=6)

        self.assertEqual(only_res["reg_mode"], "only")
        self.assertEqual(only_res["summary"]["samples"], 1)
        self.assertAlmostEqual(only_res["summary"]["mean_loss"], 10.0, places=6)

    def test_windows_jsonl_last_write_wins_with_mixed_case_aliases(self):
        img = self.root / "data" / "sub" / "A.png"
        img.parent.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(img)

        raw_upper = str(img).replace("/", "\\")
        raw_lower = str(img.parent / "a.png").replace("/", "\\")
        meta_jsonl = self.root / "meta.jsonl"
        meta_jsonl.write_text(
            "\n".join([
                json.dumps({"image_path": raw_upper, "caption": "v1_old", "tags": ""}),
                json.dumps({"image_path": raw_lower, "caption": "v2_mid", "tags": ""}),
                json.dumps({"image_path": raw_upper, "caption": "v3_latest", "tags": ""}),
            ]) + "\n",
            encoding="utf-8",
        )
        ds_toml = f'[[datasets]]\n[[datasets.subsets]]\nmetadata_file = "{meta_jsonl.as_posix()}"\n'
        manifest = {
            "run_id": "jsonl_lww",
            "metadata": {"ss_datasets": [{"subsets": [{"metadata_file": "meta.jsonl", "is_reg": False, "img_count": 1}]}]},
        }
        lines = [
            json.dumps({"run_id": "jsonl_lww", "ts": 1.0}),
            json.dumps({"step": 1, "epoch": 1, "image": raw_upper, "dataset": 0, "subset": 0, "timestep": 0.5, "loss": 0.25, "width": 512, "height": 512, "batch_size": 1}),
        ]
        run = self._create_run("jsonl_lww_run", manifest=manifest, loss_lines=lines)
        (run / "dataset.toml").write_text(ds_toml, encoding="utf-8")
        rec = run_registry.load_run_record(run)

        ov = dataset_diagnostics.analyze_dataset_diagnostics(rec, min_count=1)
        det = dataset_diagnostics.read_dataset_diagnostic_image(rec, image_id=ov["by_image"][0]["image_id"], min_count=1)
        self.assertTrue(det["caption"]["exists"])
        self.assertEqual(det["caption"]["text"], "v3_latest")

    def test_external_dataset_config_edit_invalidates_metadata_revision(self):
        ext_json = self.root / "external_dataset.json"
        ext_json.write_text(json.dumps({
            "datasets": [{
                "subsets": [
                    {"image_dir": str(self.root / "sub0"), "is_reg": False},
                    {"image_dir": str(self.root / "sub1"), "is_reg": True},
                ]
            }]
        }), encoding="utf-8")
        lines = [
            json.dumps({"run_id": "ext1", "ts": 1.0}),
            json.dumps({"step": 1, "epoch": 1, "image": str(self.root / "sub0" / "a.png"), "dataset": 0, "subset": 0, "timestep": 0.5, "loss": 1.0, "width": 512, "height": 512, "batch_size": 1}),
            json.dumps({"step": 2, "epoch": 1, "image": str(self.root / "sub1" / "b.png"), "dataset": 0, "subset": 1, "timestep": 0.5, "loss": 2.0, "width": 512, "height": 512, "batch_size": 1}),
        ]
        run = self._create_run("ext_cfg_run", loss_lines=lines)
        (run / "config.toml").write_text(f'dataset_config = "{ext_json.as_posix()}"\n', encoding="utf-8")
        rec = run_registry.load_run_record(run)

        res1 = dataset_diagnostics.analyze_dataset_diagnostics(rec, min_count=1, reg_mode="only")
        self.assertAlmostEqual(res1["summary"]["mean_loss"], 2.0, places=6)

        # Swap is_reg in the external JSON file (ensuring size or mtime changes)
        ext_json.write_text(json.dumps({
            "datasets": [{
                "subsets": [
                    {"image_dir": str(self.root / "sub0"), "is_reg": True},
                    {"image_dir": str(self.root / "sub1"), "is_reg": False},
                ]
            }]
        }, indent=2), encoding="utf-8")
        res2 = dataset_diagnostics.analyze_dataset_diagnostics(rec, min_count=1, reg_mode="only", refresh_local=True)
        self.assertNotEqual(res2["revision"], res1["revision"])
        self.assertAlmostEqual(res2["summary"]["mean_loss"], 1.0, places=6)

    def test_older_run_detail_does_not_leak_latest_run_caption(self):
        img = self.root / "shared" / "sample.png"
        img.parent.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(img)
        img.with_suffix(".txt").write_text("latest_run_caption", encoding="utf-8")

        manifest = {
            "run_id": "r2",
            "metadata": {"ss_datasets": [{"subsets": [{"image_dir": str(img.parent), "is_reg": False, "img_count": 1}]}]},
        }
        lines = [
            json.dumps({"run_id": "r1", "ts": 1.0}),
            json.dumps({"step": 1, "epoch": 1, "image": str(img), "dataset": 0, "subset": 0, "timestep": 0.5, "loss": 0.3, "width": 512, "height": 512, "batch_size": 1}),
            json.dumps({"run_id": "r2", "ts": 2.0}),
            json.dumps({"step": 1, "epoch": 1, "image": str(img), "dataset": 0, "subset": 0, "timestep": 0.5, "loss": 0.2, "width": 512, "height": 512, "batch_size": 1}),
        ]
        run = self._create_run("two_runs_cap", manifest=manifest, loss_lines=lines)
        (run / "config.toml").write_text('caption_extension = ".txt"\n', encoding="utf-8")
        rec = run_registry.load_run_record(run)

        ov1 = dataset_diagnostics.analyze_dataset_diagnostics(rec, run_id="r1", min_count=1)
        det1 = dataset_diagnostics.read_dataset_diagnostic_image(
            rec, image_id=ov1["by_image"][0]["image_id"], run_id="r1", min_count=1,
        )
        self.assertFalse(det1["caption"]["exists"])
        self.assertEqual(det1["caption"]["source"], "unknown")

        det2 = dataset_diagnostics.read_dataset_diagnostic_image(
            rec, image_id=ov1["by_image"][0]["image_id"], run_id="r2", min_count=1,
        )
        self.assertTrue(det2["caption"]["exists"])
        self.assertEqual(det2["caption"]["text"], "latest_run_caption")

    def test_imported_run_relative_dataset_config_uses_manifest_cwd(self):
        ext_cwd = self.root / "imported_workdir"
        ext_cwd.mkdir(parents=True)
        (ext_cwd / "ds_rel.toml").write_text(
            '[[datasets]]\n'
            '[[datasets.subsets]]\n'
            'image_dir = "train/1_sub"\n'
            'is_reg = false\n'
            '[datasets.subsets.custom_attributes.timestep_sampling]\n'
            'offset = 1.25\n',
            encoding="utf-8",
        )
        manifest = {
            "run_id": "imp1",
            "cwd": str(ext_cwd),
            "args": {"timestep_sampling": "flux_shift"},
            "metadata": {
                "ss_datasets": [{
                    "subsets": [{"image_dir": "1_sub", "is_reg": False, "img_count": 1}]
                }]
            },
        }
        lines = [
            json.dumps({"run_id": "imp1", "ts": 1.0}),
            json.dumps({"step": 1, "epoch": 1, "image": "train/1_sub/a.png", "dataset": 0, "subset": 0, "timestep": 0.5, "loss": 0.25, "width": 512, "height": 512, "batch_size": 1}),
        ]
        run = self._create_run("imp_cwd_run", manifest=manifest, loss_lines=lines)
        (run / "config.toml").write_text('dataset_config = "ds_rel.toml"\n', encoding="utf-8")
        rec = run_registry.load_run_record(run)

        ov = dataset_diagnostics.analyze_dataset_diagnostics(rec, min_count=1)
        self.assertAlmostEqual(ov["by_subset"][0]["timestep_offset"], 1.25, places=6)
        self.assertEqual(ov["timestep_profile"]["resolution_offsets"], [{"resolution": "512,512", "offset": 1.25, "count": 1}])

    def test_compact_overview_delta_hover_detail_and_preview_fast_path(self):
        ds_dir = self.root / "compact_ds"
        ds_dir.mkdir(parents=True)
        img_a = ds_dir / "a.png"
        img_b = ds_dir / "b.png"
        for p in (img_a, img_b):
            Image.new("RGB", (32, 32), (80, 120, 160)).save(p)

        lines = [json.dumps({"run_id": "r1", "ts": 1.0})]
        step = 0
        for epoch in range(1, 5):
            step += 1
            lines.append(json.dumps({
                "step": step, "epoch": epoch, "image": str(img_a), "dataset": 0, "subset": 0,
                "timestep": 0.5, "loss": 0.40, "width": 512, "height": 512, "batch_size": 2,
            }))
            lines.append(json.dumps({
                "step": step, "epoch": epoch, "image": str(img_b), "dataset": 0, "subset": 0,
                "timestep": 0.5, "loss": 0.20, "width": 512, "height": 512, "batch_size": 2,
            }))
        run = self._create_run("compact_run", loss_lines=lines)
        rec = run_registry.load_run_record(run)

        full_ov = dataset_diagnostics.analyze_dataset_diagnostics(rec, min_count=1)
        compact_ov = dataset_diagnostics.analyze_dataset_diagnostics(rec, min_count=1, compact=True)
        self.assertTrue(compact_ov["compact"])
        self.assertFalse(compact_ov["image_meta_unchanged"])
        self.assertIn("image_tables", compact_ov)
        self.assertEqual(len(compact_ov["image_meta"]), 2)
        self.assertEqual(len(compact_ov["by_image"]), 2)
        meta_token = compact_ov["meta_token"]
        self.assertTrue(meta_token)

        # Append a step sampling only img_a -> img_b's residual still changes because global baseline shifted,
        # while static metadata stays unchanged and is omitted when known_meta_token matches.
        loss_path = run / "log" / ".run-control" / "loss.jsonl"
        with loss_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "step": step + 1, "epoch": 5, "image": str(img_a), "dataset": 0, "subset": 0,
                "timestep": 0.5, "loss": 0.90, "width": 512, "height": 512, "batch_size": 2,
            }) + "\n")

        delta_ov = dataset_diagnostics.analyze_dataset_diagnostics(
            rec, min_count=1, compact=True, known_meta_token=meta_token,
        )
        self.assertTrue(delta_ov["compact"])
        self.assertTrue(delta_ov["image_meta_unchanged"])
        self.assertNotIn("image_tables", delta_ov)
        self.assertNotIn("image_meta", delta_ov)
        by_id_delta = {row[0]: row for row in delta_ov["by_image"]}
        img_b_id = next(item["image_id"] for item in full_ov["by_image"] if item["name"] == "b.png")
        img_b_prev_res = next(item["mean_residual"] for item in full_ov["by_image"] if item["name"] == "b.png")
        self.assertLess(by_id_delta[img_b_id][4], img_b_prev_res)

        # Hover detail mode strips modal-only sections and returns compact sample tuples + trajectory.
        img_a_id = next(item["image_id"] for item in full_ov["by_image"] if item["name"] == "a.png")
        hover_detail = dataset_diagnostics.read_dataset_diagnostic_image(
            rec, image_id=img_a_id, min_count=1, include_local=False, include_profile=False, detail_mode="hover",
        )
        self.assertTrue(hover_detail["compact_hover"])
        self.assertTrue(len(hover_detail["trajectory"]) >= 2)
        self.assertEqual(len(hover_detail["samples"]), 5)
        self.assertIsInstance(hover_detail["samples"][0], list)
        for omitted in ("image", "epoch_series", "subset_meta", "caption", "file_info", "sampling_config", "thresholds"):
            self.assertNotIn(omitted, hover_detail)

        # resolve_loss_sample_image skips state.sync() when image_id is already cached and file is untouched.
        state = dataset_diagnostics._get_loss_state(loss_path)
        with patch.object(state, "sync", wraps=state.sync) as sync_spy:
            resolved = dataset_diagnostics.resolve_loss_sample_image(rec["run_dir"], img_a_id)
            self.assertEqual(resolved, img_a.resolve())
            self.assertEqual(sync_spy.call_count, 0)

        # Truncating loss.jsonl to remove img_b forces sync and rejects img_b.
        loss_path.write_text(
            json.dumps({"run_id": "r2", "ts": 2.0}) + "\n"
            + json.dumps({"step": 1, "epoch": 1, "image": str(img_a), "timestep": 0.5, "loss": 0.3}) + "\n",
            encoding="utf-8",
        )
        self.assertIsNone(dataset_diagnostics.resolve_loss_sample_image(rec["run_dir"], img_b_id))
