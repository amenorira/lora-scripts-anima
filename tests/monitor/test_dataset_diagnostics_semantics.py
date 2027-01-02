"""Regression coverage for diagnostic comparisons and caption provenance."""
import json
import math
from pathlib import Path

from backend.monitor import dataset_diagnostics as diagnostics
from tests.monitor.test_cross_drive_outputs import CrossDriveSandbox


def _row(image, timestep, loss, *, epoch=1, dataset=0, subset=0, width=512, height=512):
    return {
        "image": str(image), "image_id": diagnostics._image_id_for_key(str(image)),
        "dataset": dataset, "subset": subset, "timestep": timestep, "loss": loss,
        "step": epoch, "epoch": epoch, "width": width, "height": height,
        "batch_size": 1, "loss_weight": 1.0,
    }


class DatasetDiagnosticsSemanticsTests(CrossDriveSandbox):
    def _record(self, **config):
        run = self.output / "diagnostic-semantics"
        run.mkdir(exist_ok=True)
        lines = [f"{key} = {json.dumps(str(value))}" for key, value in config.items()]
        (run / "config.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"run_path": str(run), "run_dir": "output/diagnostic-semantics"}

    def test_classification_applies_inclusive_thresholds_after_sample_and_reference_gates(self):
        eligible = dict(count=3, comparable_count=3, non_finite_count=0, mean_residual=0.20, slope=-0.02, min_count=3)
        cases = [
            ({}, "learning"),
            ({"slope": math.nextafter(-0.02, 0.0)}, "attention"),
            ({"slope": None}, "attention"),
            ({"mean_residual": math.nextafter(0.20, 0.0)}, "normal"),
            ({"mean_residual": -0.20}, "easy"),
            ({"mean_residual": math.nextafter(-0.20, 0.0)}, "normal"),
            ({"count": 2, "comparable_count": 2}, "insufficient"),
            ({"comparable_count": 2}, "insufficient_reference"),
            ({"count": 2, "comparable_count": 2, "non_finite_count": 1}, "non_finite"),
        ]
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                self.assertEqual(diagnostics._classify_image(**(eligible | overrides)), expected)
        self.assertEqual(diagnostics._converging_slope_threshold(1, 6), -0.02)
        self.assertEqual(diagnostics._converging_slope_threshold(1, 21), -0.005)
        self.assertEqual(diagnostics._converging_slope_threshold(1, 51), -0.004)
        self.assertEqual(
            diagnostics._classify_image(**(eligible | {"slope": -0.008, "converging_slope": -0.005})),
            "learning",
        )
        record = self._record()
        record["extra"] = {"trainer_file": "anima_train_network.py"}
        self.assertEqual(diagnostics._detect_profile(record), "anima-lora")

    def test_repeated_samples_of_one_image_are_not_a_peer_reference(self):
        rows = [_row("a.png", 0.5, 1.0, epoch=i) for i in range(1, 4)]
        record = self._record(model_train_type="anima-lora")
        record["extra"] = {"profile_id": "anima-lora"}
        control = Path(record["run_path"]) / "log" / ".run-control"
        control.mkdir(parents=True)
        (control / "loss.jsonl").write_text(
            "\n".join([json.dumps({"run_id": "run1"}), *(json.dumps(row) for row in rows)]) + "\n",
            encoding="utf-8",
        )
        try:
            result = diagnostics.analyze_dataset_diagnostics(record, min_count=3)
            image = result["by_image"][0]
            self.assertEqual((image["count"], image["comparable_count"], image["epochs"]), (3, 0, 3))
            self.assertEqual(image["status"], "insufficient_reference")
            self.assertIsNone(image["mean_residual"])
            self.assertIsNone(image["slope"])
            self.assertEqual(result["by_timestep"][0]["count"], 3)
            self.assertEqual(result["by_timestep"][0]["comparable_count"], 0)
        finally:
            diagnostics.clear_dataset_diagnostics_cache()

    def test_caption_uses_configured_extension_and_rejects_conflicting_editor_target(self):
        folder = self.root / "train" / "1_person"
        folder.mkdir(parents=True)
        image = folder / "person.png"
        image.touch()
        image.with_suffix(".txt").write_text("old text", encoding="utf-8")
        image.with_suffix(".caption").write_text("training text", encoding="utf-8")
        record = self._record(caption_extension=".caption")
        result = diagnostics._read_caption_preview(image, record=record, rows=[_row(image, 1, 1)])
        self.assertEqual((result["text"], result["path"]), ("training text", str(image.with_suffix(".caption"))))
        self.assertFalse(result["editor_safe"])
        image.with_suffix(".txt").unlink()
        result = diagnostics._read_caption_preview(image, record=record, rows=[_row(image, 1, 1)])
        self.assertTrue(result["editor_safe"])

    def test_face_crop_fallback_and_metadata_are_not_editable_as_sidecars(self):
        folder = self.root / "train" / "1_person"
        folder.mkdir(parents=True)
        image = folder / "person_1_2_3_4.png"
        image.touch()
        shared = folder / "person.caption"
        shared.write_text("shared", encoding="utf-8")
        record = self._record(caption_extension=".caption")
        result = diagnostics._read_caption_preview(image, record=record, rows=[_row(image, 1, 1)])
        self.assertEqual((result["path"], result["text"]), (str(shared), "shared"))
        self.assertFalse(result["editor_safe"])

        metadata = self.root / "dataset.json"
        metadata.write_text(json.dumps({str(image): {"caption": "portrait", "tags": "solo"}}), encoding="utf-8")
        record = self._record(in_json=metadata)
        result = diagnostics._read_caption_preview(image, record=record, rows=[_row(image, 1, 1)])
        self.assertEqual((result["source"], result["text"]), ("metadata", "portrait,solo"))
        self.assertEqual(result["path"], str(metadata))
        self.assertFalse(result["editor_safe"])

    def test_reused_directory_selects_subset_extension_and_marks_conflicting_sources_ambiguous(self):
        folder = self.root / "train" / "1_person"
        folder.mkdir(parents=True)
        image = folder / "person.png"
        image.touch()
        image.with_suffix(".txt").write_text("first", encoding="utf-8")
        image.with_suffix(".caption").write_text("second", encoding="utf-8")
        record = self._record(caption_extension=".txt")

        # Reused directory across subsets within one dataset: selects by subset index, ambiguous when mixed.
        (Path(record["run_path"]) / "dataset.toml").write_text(
            f'[[datasets]]\n[[datasets.subsets]]\nimage_dir = {json.dumps(folder.as_posix())}\ncaption_extension = "txt"\n'
            f'[[datasets.subsets]]\nimage_dir = {json.dumps(folder.as_posix())}\ncaption_extension = ".caption"\n',
            encoding="utf-8",
        )
        first = diagnostics._read_caption_preview(image, record=record, rows=[_row(image, 1, 1, subset=0)])
        second = diagnostics._read_caption_preview(image, record=record, rows=[_row(image, 1, 1, subset=1)])
        both_subsets = diagnostics._read_caption_preview(
            image, record=record, rows=[_row(image, 1, 1, subset=0), _row(image, 1, 1, subset=1)]
        )
        self.assertEqual((first["text"], second["text"]), ("first", "second"))
        self.assertEqual(both_subsets["source"], "ambiguous")
        self.assertFalse(both_subsets["editor_safe"])

        # Reused directory across separate datasets with different caption extensions is also ambiguous.
        (Path(record["run_path"]) / "dataset.toml").write_text(
            f'[[datasets]]\n[[datasets.subsets]]\nimage_dir = {json.dumps(folder.as_posix())}\ncaption_extension = ".txt"\n'
            f'[[datasets]]\n[[datasets.subsets]]\nimage_dir = {json.dumps(folder.as_posix())}\ncaption_extension = ".caption"\n',
            encoding="utf-8",
        )
        both_datasets = diagnostics._read_caption_preview(
            image, record=record, rows=[_row(image, 1, 1, dataset=0), _row(image, 1, 1, dataset=1)]
        )
        self.assertEqual(both_datasets["source"], "ambiguous")
        self.assertFalse(both_datasets["editor_safe"])

    def test_manifest_alignment_accounts_for_skipped_subsets(self):
        folder = self.root / "train" / "1_person"
        folder.mkdir(parents=True)
        image = folder / "person.png"
        image.touch()
        image.with_suffix(".txt").write_text("actual", encoding="utf-8")
        image.with_suffix(".caption").write_text("duplicate", encoding="utf-8")
        record = self._record(caption_extension=".caption")
        (Path(record["run_path"]) / "dataset.toml").write_text(
            f'[[datasets]]\n[[datasets.subsets]]\nimage_dir = {json.dumps((self.root / "empty").as_posix())}\n'
            f'[[datasets.subsets]]\nimage_dir = {json.dumps(folder.as_posix())}\ncaption_extension = ".txt"\n'
            f'[[datasets.subsets]]\nimage_dir = {json.dumps(folder.as_posix())}\ncaption_extension = ".caption"\n',
            encoding="utf-8",
        )
        manifest = {"metadata": {"ss_datasets": [{"subsets": [{"image_dir": "1_person", "is_reg": False}]}]}}
        lookup, _ = diagnostics._build_subset_lookup(manifest, record)
        result = diagnostics._read_caption_preview(image, record=record, rows=[_row(image, 1, 1)], subset_lookup=lookup)
        self.assertEqual((result["text"], result["path"]), ("actual", str(image.with_suffix(".txt"))))

    def test_summary_and_detail_preserve_uncomparable_samples(self):
        folder = self.root / "train" / "1_person"
        folder.mkdir(parents=True)
        image = folder / "a.png"
        peer = folder / "b.png"
        other = folder / "c.png"
        missing = folder / "d.png"
        for path in (image, peer, other, missing):
            path.touch()
        image.with_suffix(".caption").write_text("actual", encoding="utf-8")
        image.with_suffix(".txt").write_text("old", encoding="utf-8")
        record = self._record(caption_extension=".caption", model_train_type="sdxl-lora")
        record["extra"] = {"profile_id": "sdxl-lora"}
        control = Path(record["run_path"]) / "log" / ".run-control"
        control.mkdir(parents=True)
        rows = [_row(image, 1.0, 1.0, epoch=1, width=512, subset=0),
                _row(image, 1.0, 1.0, epoch=2, width=768, subset=1),
                _row(image, 1.0, 1.0, epoch=3, width=768, subset=1),
                _row(peer, 1.0, 3.0), _row(other, 500.0, 2.0), _row(missing, None, 999.0)]
        with (control / "loss.jsonl").open("w", encoding="utf-8") as stream:
            stream.write(json.dumps({"run_id": "run1"}) + "\n")
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        try:
            result = diagnostics.analyze_dataset_diagnostics(record, min_count=1)
            images = {entry["name"]: entry for entry in result["by_image"]}
            self.assertEqual(result["timestep_scale"], "thousand")
            self.assertEqual(result["summary"]["samples"], 6)
            self.assertEqual(result["summary"]["comparable_count"], 4)
            self.assertEqual(images["a.png"]["comparable_count"], 3)
            self.assertEqual(set(images["a.png"]["resolutions"]), {"512x512", "768x512"})
            self.assertEqual(set(images["a.png"]["subsets"]), {"0-0", "0-1"})
            self.assertEqual(images["c.png"]["status"], "insufficient_reference")
            self.assertEqual(images["d.png"]["status"], "insufficient_reference")
            self.assertIsNone(images["d.png"]["mean_residual"])
            self.assertEqual(sum(bucket["count"] for bucket in result["by_timestep"]), 5)
            detail = diagnostics.read_dataset_diagnostic_image(record, image_id=images["a.png"]["image_id"], min_count=1)
            self.assertEqual(detail["caption"]["text"], "actual")
            self.assertFalse(detail["caption"]["editor_safe"])
            self.assertEqual(detail["image"]["mean_residual"], images["a.png"]["mean_residual"])
            missing_detail = diagnostics.read_dataset_diagnostic_image(record, image_id=images["d.png"]["image_id"], min_count=1)
            self.assertIsNone(missing_detail["samples"][0]["residual"])
        finally:
            diagnostics.clear_dataset_diagnostics_cache()

    def test_late_appearing_image_matches_overview_and_trajectory_endpoint_in_long_run(self):
        record = self._record(model_train_type="anima-lora")
        record["extra"] = {"profile_id": "anima-lora"}
        control = Path(record["run_path"]) / "log" / ".run-control"
        control.mkdir(parents=True)
        rows = []
        # 20 epochs (run span = 19 -> overview reference converging_slope = -0.005263):
        # late.png only appears in epochs 18..20 (local comparable span = 2 -> per-image converging_slope = -0.02)
        # with ~+45% residual and -1.0%/epoch slope (-2% cumulative drop), so it stays "attention".
        for ep in range(1, 21):
            rows.append(_row("peer1.png", 0.5, 0.20, epoch=ep))
            rows.append(_row("peer2.png", 0.5, 0.20, epoch=ep))
            if ep >= 18:
                late_loss = {18: 0.292, 19: 0.290, 20: 0.288}[ep]
                rows.append(_row("late.png", 0.5, late_loss, epoch=ep))
        with (control / "loss.jsonl").open("w", encoding="utf-8") as stream:
            stream.write(json.dumps({"run_id": "run_late"}) + "\n")
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        try:
            result = diagnostics.analyze_dataset_diagnostics(record, min_count=3)
            self.assertAlmostEqual(result["thresholds"]["converging_slope"], -0.005263, places=6)
            images = {entry["name"]: entry for entry in result["by_image"]}
            late = images["late.png"]
            self.assertGreaterEqual(late["mean_residual"], 0.20)
            self.assertAlmostEqual(late["slope"], -0.01, places=4)
            self.assertEqual(late["status"], "attention")
            self.assertAlmostEqual(late["converging_slope"], -0.02)
            detail = diagnostics.read_dataset_diagnostic_image(record, image_id=late["image_id"], min_count=3)
            self.assertAlmostEqual(detail["thresholds"]["converging_slope"], -0.02, places=6)
            self.assertEqual(detail["image"]["status"], "attention")
            self.assertEqual(detail["trajectory"][-1]["status"], "attention")
        finally:
            diagnostics.clear_dataset_diagnostics_cache()
