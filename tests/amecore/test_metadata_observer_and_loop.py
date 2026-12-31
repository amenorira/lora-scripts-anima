"""元数据契约、英中双语观测/TensorBoard 对齐、RunController 命令与端到端训练主循环测试。"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
from typing import Optional
import unittest

from PIL import Image
import safetensors
import safetensors.torch
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from amecore.config import TrainConfig
from amecore.data.protocol import Batch, DataProvider, StrategyBundle
from amecore.loop import run_training
from amecore.models.krea2.mmdit import SingleMMDiTConfig, SingleStreamDiT
from amecore.models.krea2.plugin import Krea2ModelPlugin
from amecore.network.lora import LoRANetwork
from amecore.network.metadata import build_training_metadata
from amecore.observer import TrainingObserver
from backend.monitor.run_control import TrainingControl, reported_progress
from backend.monitor.training import (
    _RE_BATCHES_PER_EPOCH,
    _RE_GRAD_ACCUM,
    _RE_PROGRESS,
    parse_activity_update,
    parse_sampling_update,
    read_tensorboard_loss,
)
from backend.training.checkpoint_state import resumable_state, state_resume_status

_JAPANESE_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")


class _FakeSubset:
    def __init__(self, image_dir: str, *, img_count: int = 4, num_repeats: int = 2, is_reg: bool = False) -> None:
        self.image_dir = image_dir
        self.img_count = img_count
        self.num_repeats = num_repeats
        self.is_reg = is_reg
        self.class_tokens = "girl"
        self.color_aug = False
        self.flip_aug = True
        self.random_crop = False
        self.shuffle_caption = False
        self.keep_tokens = 1
        self.keep_tokens_separator = "|||"
        self.secondary_separator = None
        self.enable_wildcard = False
        self.enable_multiline_caption = True
        self.multiline_caption_separator = "---===---"
        self.caption_prefix = None
        self.caption_suffix = None
        self.resize_interpolation = None


class _FakeDataset:
    def __init__(self) -> None:
        self.batch_size = 2
        self.num_train_images = 8
        self.num_reg_images = 2
        self.width = 1024
        self.height = 1024
        self.enable_bucket = True
        self.bucket_no_upscale = True
        self.min_bucket_reso = 256
        self.max_bucket_reso = 2048
        self.skip_image_resolution = None
        self.resize_interpolation = None
        self.tag_frequency = {"2_style": {"anime": 4, "1girl": 3}}
        self.bucket_info = {"buckets": {"0": {"resolution": [1024, 1024], "count": 4}}}
        self.subsets = [
            _FakeSubset("data/2_style", img_count=4, num_repeats=2, is_reg=False),
            _FakeSubset("reg/1_reg", img_count=2, num_repeats=1, is_reg=True),
        ]


class _FakeDatasetGroup:
    def __init__(self) -> None:
        self.datasets = [_FakeDataset()]
        self.num_train_images = 8
        self.num_reg_images = 2


class _TinyTorchDataset(Dataset):
    """返回最小结构化样本供端到端 run_training 测试。"""

    def __init__(self, num_items: int = 4) -> None:
        self.num_items = num_items
        self.datasets = [_FakeDataset()]
        self.num_train_images = num_items
        self.num_reg_images = 0
        self.cached_latents_called = False
        self.cached_te_called = False
        torch.manual_seed(321)
        self._latents = torch.randn(num_items, 4, 2, 2)
        self._embeds = torch.randn(num_items, 3, 2, 32)
        self._masks = torch.ones(num_items, 3, dtype=torch.bool)

    def __len__(self) -> int:
        return self.num_items

    def __getitem__(self, idx: int) -> dict:
        return {
            "latents": self._latents[idx : idx + 1],
            "text_encoder_outputs_list": [self._embeds[idx : idx + 1], self._masks[idx : idx + 1]],
            "captions": [f"caption {idx}"],
            "image_keys": [f"img_{idx:03d}.png"],
            "loss_weights": torch.ones(1, dtype=torch.float32),
            "subset_indices": [(0, 0)],
        }

    def new_cache_latents(self, vae, accelerator) -> None:
        self.cached_latents_called = True

    def new_cache_text_encoder_outputs(self, models, accelerator) -> None:
        self.cached_te_called = True


class _TinyDataProvider(DataProvider):
    def __init__(self, *, with_val: bool = True) -> None:
        self.train_dataset = _TinyTorchDataset(num_items=4)
        self.val_dataset = _TinyTorchDataset(num_items=2) if with_val else None

    def build_dataloader(
        self,
        *,
        is_validation: bool = False,
        num_workers: int = 0,
        persistent_workers: bool = False,
        shared_epoch=None,
        shared_step=None,
    ):
        ds = self.val_dataset if is_validation else self.train_dataset
        if ds is None:
            return None
        return DataLoader(ds, batch_size=1, shuffle=False, collate_fn=lambda items: items[0])

    def to_batch(self, raw_batch: dict, *, subset_timestep_offsets=None) -> Batch:
        te = raw_batch["text_encoder_outputs_list"]
        return Batch(
            latents=raw_batch["latents"],
            text_embeds=te[0],
            text_mask=te[1],
            captions=list(raw_batch.get("captions") or []),
            loss_weights=raw_batch.get("loss_weights"),
            subset_id=raw_batch.get("subset_indices"),
            image_keys=list(raw_batch.get("image_keys") or []),
            raw_batch=raw_batch,
        )


class _TinyFakeVAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    @property
    def device(self) -> torch.device:
        return self.dummy.device

    @property
    def dtype(self) -> torch.dtype:
        return self.dummy.dtype

    def encode_pixels_to_latents(self, images: torch.Tensor) -> torch.Tensor:
        return torch.zeros((images.shape[0], 4, 2, 2), device=images.device, dtype=images.dtype)

    def decode_to_pixels(self, latents: torch.Tensor) -> torch.Tensor:
        b, _, h, w = latents.shape
        return torch.zeros((b, 3, h * 8, w * 8), device=latents.device, dtype=torch.float32)


class _TinyFakeTE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)


class _TinyTokenizeStrategy:
    def tokenize(self, text):
        return [str(text)]


class _TinyTextEncodingStrategy:
    def encode_tokens(self, tok_strategy, models, tokens):
        return [torch.randn(1, 3, 2, 32), torch.ones(1, 3, dtype=torch.int32)]


class _TinyKrea2Plugin(Krea2ModelPlugin):
    """复用真实 Krea2ModelPlugin.forward_loss / sample_latents / lora_target_spec，仅替换重型磁盘模型加载。"""

    def __init__(self) -> None:
        super().__init__()
        self.vae_load_count = 0
        self.te_load_count = 0

    def load_vae(self, cfg: TrainConfig, device: torch.device) -> nn.Module:
        self.vae_load_count += 1
        return _TinyFakeVAE().to(device)

    def load_text_encoder(self, cfg: TrainConfig, device: torch.device) -> nn.Module:
        self.te_load_count += 1
        return _TinyFakeTE().to(device)


def _make_tiny_dit() -> SingleStreamDiT:
    cfg = SingleMMDiTConfig(
        features=32,
        tdim=16,
        txtdim=32,
        heads=2,
        multiplier=1,
        layers=2,
        patch=1,
        channels=4,
        kvheads=1,
        txtlayers=2,
        txtheads=2,
        txtkvheads=1,
    )
    torch.manual_seed(777)
    return SingleStreamDiT(cfg, attn_mode="torch", seq_align=0)


class TestSafetensorsMetadataContract(unittest.TestCase):
    """验证导出 .safetensors 文件头包含全量 ss_* 与 modelspec.*（兼容 lora-metadata-viewer & ComfyUI）。"""

    def test_full_metadata_minimum_and_no_metadata_on_safetensors_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dit_file = root / "krea2_base.safetensors"
            vae_file = root / "qwen_vae.safetensors"
            te_file = root / "qwen3_vl_4b.safetensors"
            safetensors.torch.save_file({"w": torch.zeros(2, 2)}, str(dit_file))
            safetensors.torch.save_file({"v": torch.ones(2, 2)}, str(vae_file))
            te_file.write_bytes(b"fake_te")

            cfg = TrainConfig(
                arch="krea2",
                pretrained_model_name_or_path=str(dit_file),
                vae=str(vae_file),
                text_encoder=str(te_file),
                output_name="krea2_meta_check",
                resolution="1024,1024",
                network_module="lycoris.kohya",
                network_dim=16,
                network_alpha=8.0,
                network_args=["algo=lokr", "factor=8", "bypass_mode=true"],
                optimizer_type="AdamW",
                optimizer_args=["weight_decay=0.01"],
                lr_scheduler="cosine_with_min_lr",
                lr_scheduler_args=["min_lr=1e-6"],
                timestep_sampling="krea2_shift",
                weighting_scheme="uniform",
                min_timestep=100,
                max_timestep=900,
                fp8_scaled=True,
                krea_target_mode="blocks",
                training_comment="ameCORE metadata audit",
            )
            plugin = Krea2ModelPlugin()
            train_group = _FakeDatasetGroup()
            bundle = build_training_metadata(
                cfg,
                plugin,
                train_dataset_group=train_group,
                val_dataset_group=None,
                num_batches_per_epoch=4,
                num_train_epochs=2,
                max_train_steps=8,
                total_batch_size=2,
                optimizer_name="torch.optim.adamw.AdamW",
                optimizer_args_str="weight_decay=0.01",
                network_args={"algo": "lokr", "factor": 8, "bypass_mode": True},
            )

            # 实际通过 LoRANetwork.save_weights 写入 .safetensors 并读取文件头
            model = nn.Sequential(nn.Linear(8, 8))
            net = LoRANetwork(model, lora_dim=2, alpha=2.0)
            net.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
            ckpt = root / "out.safetensors"
            net.save_weights(ckpt, torch.float32, bundle.for_checkpoint(steps=8, epoch=2))

            with safetensors.safe_open(str(ckpt), framework="pt") as f:
                header = f.metadata() or {}

            required_ss_keys = [
                "ss_session_id",
                "ss_training_started_at",
                "ss_training_finished_at",
                "ss_steps",
                "ss_epoch",
                "ss_num_epochs",
                "ss_max_train_steps",
                "ss_num_batches_per_epoch",
                "ss_output_name",
                "ss_learning_rate",
                "ss_unet_lr",
                "ss_lr_scheduler",
                "ss_lr_scheduler_args",
                "ss_network_module",
                "ss_network_dim",
                "ss_network_alpha",
                "ss_network_args",
                "ss_optimizer",
                "ss_mixed_precision",
                "ss_gradient_checkpointing",
                "ss_gradient_accumulation_steps",
                "ss_seed",
                "ss_max_grad_norm",
                "ss_cache_latents",
                "ss_loss_type",
                "ss_huber_schedule",
                "ss_timestep_sampling",
                "ss_weighting_scheme",
                "ss_fp8_scaled",
                "ss_krea_target_mode",
                "ss_datasets",
                "ss_tag_frequency",
                "ss_dataset_dirs",
                "ss_reg_dataset_dirs",
                "ss_bucket_info",
                "ss_num_train_images",
                "ss_num_reg_images",
                "ss_sd_model_name",
                "ss_sd_model_hash",
                "ss_new_sd_model_hash",
                "ss_vae_name",
                "ss_vae_hash",
                "ss_new_vae_hash",
                "ss_text_encoder_name",
                "sshs_model_hash",
                "sshs_legacy_hash",
            ]
            missing = [k for k in required_ss_keys if k not in header]
            self.assertEqual(missing, [], f"缺失必要 ss_* 键: {missing}")

            # 校验结构化 JSON 与格式
            self.assertEqual(header["ss_optimizer"], "torch.optim.adamw.AdamW(weight_decay=0.01)")
            self.assertEqual(json.loads(header["ss_network_args"])["algo"], "lokr")
            self.assertIn("2_style", json.loads(header["ss_tag_frequency"]))
            self.assertIn("buckets", json.loads(header["ss_bucket_info"]))
            self.assertEqual(len(json.loads(header["ss_datasets"])), 1)
            self.assertEqual(header["ss_text_encoder_name"], "qwen3_vl_4b.safetensors")

            # 校验 SAI modelspec.*（含独立跟随版本号与空版本号安全回退）
            import amecore
            from unittest.mock import patch

            expected_ver = (Path(__file__).resolve().parents[2] / "amecore" / "VERSION").read_text(encoding="utf-8").strip()
            self.assertTrue(expected_ver)
            self.assertEqual(amecore.__version__, expected_ver)
            self.assertEqual(header.get("modelspec.sai_model_spec"), "1.0.1")
            self.assertEqual(header.get("modelspec.architecture"), "Krea-2/lora")
            self.assertEqual(header.get("modelspec.implementation"), "https://github.com/krea-ai/krea-2")
            self.assertEqual(header.get("modelspec.implementation_version"), f"ameCORE v{expected_ver}")
            self.assertEqual(header.get("modelspec.resolution"), "1024x1024")
            self.assertEqual(header.get("modelspec.prediction_type"), "flow_matching")
            self.assertEqual(header.get("modelspec.timestep_range"), "100,900")

            with patch.object(amecore, "__version__", ""):
                fallback_meta = build_training_metadata(cfg, plugin).for_checkpoint(steps=1, epoch=1)
            self.assertIsNotNone(fallback_meta)
            self.assertEqual(fallback_meta.get("modelspec.implementation_version"), "ameCORE")

            # minimum_metadata 与 no_metadata 模式
            cfg_min = TrainConfig(arch="krea2", minimum_metadata=True)
            min_meta = build_training_metadata(cfg_min, plugin).for_checkpoint(steps=1, epoch=1)
            self.assertIsNotNone(min_meta)
            self.assertNotIn("ss_steps", min_meta)
            self.assertIn("modelspec.architecture", min_meta)

            cfg_none = TrainConfig(arch="krea2", no_metadata=True)
            self.assertIsNone(build_training_metadata(cfg_none, plugin).for_checkpoint(steps=1, epoch=1))


class TestObserverBilingualLogsAndTensorBoard(unittest.TestCase):
    """验证英中双语阶段日志命中 monitor 正则且 TensorBoard 标量可被 monitor 完整读回。"""

    def test_bilingual_logs_match_monitor_regexes_and_tb_readable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            cfg = TrainConfig(
                arch="krea2",
                output_dir=str(run_dir),
                logging_dir=str(run_dir / "log"),
                log_with="tensorboard",
                log_grad_norm=True,
                log_grad_clipped=True,
                log_timestep_loss=True,
                log_timestep_count=True,
                run_control=False,
            )

            records: list[str] = []

            class _Capture(logging.Handler):
                def emit(self, record: logging.LogRecord) -> None:
                    records.append(record.getMessage())

            logger_name = "amecore.test.observer"
            test_logger = logging.getLogger(logger_name)
            test_logger.setLevel(logging.INFO)
            cap = _Capture()
            test_logger.addHandler(cap)
            try:
                obs = TrainingObserver(cfg, logger_name=logger_name)
                phase_expectations = [
                    (lambda: obs.log_loading_vae("Krea 2"), "loading_vae"),
                    (lambda: obs.log_loading_text_encoder("Krea 2"), "loading_text_encoder"),
                    (lambda: obs.log_loading_dit("Krea 2"), "loading_model"),
                    (lambda: obs.log_make_buckets(), "building_buckets"),
                    (lambda: obs.log_caching_latents(), "caching_latents"),
                    (lambda: obs.log_caching_text_outputs(), "caching_text"),
                    (lambda: obs.log_encoding_sample_prompts("prompts.txt"), "encoding_prompts"),
                    (
                        lambda: obs.log_prepare_optimizer(
                            num_batches_per_epoch=4, grad_accum=2, max_train_steps=10, num_epochs=5
                        ),
                        "preparing_optimizer",
                    ),
                    (lambda: obs.log_resume_state("state_dir"), "resuming_state"),
                    (lambda: obs.log_running_training(), "warming_up"),
                    (lambda: obs.log_saving_checkpoint("out.safetensors"), "saving_checkpoint"),
                    (lambda: obs.log_saving_state("state_dir", 5), "saving_state"),
                ]
                for emit_fn, expected_phase in phase_expectations:
                    start_idx = len(records)
                    emit_fn()
                    new_lines = records[start_idx:]
                    self.assertTrue(new_lines)
                    for line in new_lines:
                        self.assertIn("/", line, f"阶段日志应为英中双语: {line}")
                        self.assertIsNone(_JAPANESE_KANA_RE.search(line), f"严禁出现日文假名: {line}")
                    act = parse_activity_update(new_lines)
                    self.assertIsNotNone(act, f"未命中监控阶段正则: {new_lines}")
                    self.assertEqual(act["phase"], expected_phase)

                # 验证批次与梯度累积正则、进度条正则与采样状态机
                joined = "\n".join(records)
                self.assertIsNotNone(_RE_BATCHES_PER_EPOCH.search(joined))
                self.assertIsNotNone(_RE_GRAD_ACCUM.search(joined))
                self.assertIsNotNone(_RE_PROGRESS.match("steps:  50%|#####     | 5/10 [00:05<00:05, 1.00s/it, avr_loss=0.1234]"))

                sample_start_idx = len(records)
                obs.log_sample_start(step=5)
                obs.log_sample_prompt("a scenic lake", "blurry")
                obs.log_sample_finished()
                sample_lines = records[sample_start_idx:]
                s_state, starts = parse_sampling_update(sample_lines)
                self.assertEqual(starts, 1)
                self.assertEqual(s_state["phase"], "decoding")

                # 写入 TensorBoard 标量与 1000-bin 时间步分布
                param = nn.Parameter(torch.ones(2, 2))
                opt = torch.optim.AdamW([param], lr=1e-4)
                sched = torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0)
                obs.log_epoch_start(1, 2)
                obs.observe_microbatch(torch.tensor([0.2, 0.4, 0.6]), torch.tensor([100.0, 500.0, 900.0]), {})
                obs.on_step_end(
                    global_step=1,
                    epoch_zero_based=0,
                    step_in_epoch=0,
                    loss_value=0.4,
                    optimizer=opt,
                    lr_scheduler=sched,
                    grad_norm=1.5,
                    max_grad_norm=1.0,
                    lr_descriptions=["unet"],
                )
                obs.on_epoch_end(epoch=1, global_step=1)
                obs.log_training_finished()
                obs.close(state="finished")

                # 用 backend/monitor/training.py 的 read_tensorboard_loss 实际读回
                series = read_tensorboard_loss(run_dir=str(run_dir))
                tags = {item["tag"] for item in series}
                for expected_tag in (
                    "loss/current",
                    "loss/average",
                    "loss/epoch_average",
                    "loss/timestep/epoch/low",
                    "loss/timestep/epoch/mid",
                    "loss/timestep/epoch/high",
                    "lr/unet",
                ):
                    self.assertIn(expected_tag, tags, f"TensorBoard 缺少监控标签 {expected_tag}, 实际={tags}")
            finally:
                test_logger.removeHandler(cap)


class TestEndToEndRunTraining(unittest.TestCase):
    """端到端运行 run_training：原生 LoRA、LyCORIS LoKr、验证集、预览、RunController 命令与断点续训。"""

    def test_native_lora_full_loop_run_control_commands_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_native"
            run_dir.mkdir(parents=True, exist_ok=True)
            prompts_file = run_dir / "prompts.txt"
            prompts_file.write_text("a cat --w 16 --h 16 --s 2 --l 1.0 --d 11\na dog --w 16 --h 16 --s 2 --l 1.0 --d 22\n", encoding="utf-8")

            plugin = _TinyKrea2Plugin()
            provider = _TinyDataProvider(with_val=True)
            strategies = StrategyBundle(
                tokenize_strategy=_TinyTokenizeStrategy(),
                text_encoding_strategy=_TinyTextEncodingStrategy(),
            )
            dit = _make_tiny_dit()
            cfg = TrainConfig(
                arch="krea2",
                output_dir=str(run_dir),
                output_name="tiny_krea2",
                logging_dir=str(run_dir / "log"),
                mixed_precision="no",
                train_batch_size=1,
                max_train_steps=3,
                learning_rate=1e-3,
                optimizer_type="AdamW",
                lr_scheduler="constant",
                network_module="amecore.lora_krea2",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="blocks",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                validate_every_n_steps=2,
                max_validation_steps=1,
                validation_timesteps=[500],
                sample_prompts=str(prompts_file),
                sample_at_first=True,
                sample_steps=2,
                sample_width=16,
                sample_height=16,
                sample_cfg=1.0,
                save_every_n_steps=1,
                save_state=True,
                save_state_on_train_end=True,
                run_control=True,
                log_grad_norm=True,
                log_timestep_loss=True,
                log_timestep_count=True,
                max_data_loader_n_workers=0,
            )

            # 顺便测试非数字 ANIMA_SAMPLE_SESSION 兼容
            prev_session = os.environ.get("ANIMA_SAMPLE_SESSION")
            os.environ["ANIMA_SAMPLE_SESSION"] = "non-numeric-session"
            try:
                res = run_training(cfg, plugin=plugin, data_provider=provider, strategies=strategies, dit=dit)
            finally:
                if prev_session is None:
                    os.environ.pop("ANIMA_SAMPLE_SESSION", None)
                else:
                    os.environ["ANIMA_SAMPLE_SESSION"] = prev_session

            self.assertEqual(res.global_step, 3)
            self.assertFalse(res.stopped_early)
            self.assertTrue(provider.train_dataset.cached_latents_called)
            self.assertTrue(provider.train_dataset.cached_te_called)
            self.assertIsNotNone(res.final_checkpoint)
            self.assertTrue(Path(res.final_checkpoint).is_file())

            # 校验预览 PNG、parameters chunk 与 sample sidecar
            sample_pngs = sorted((run_dir / "sample").glob("*.png"))
            self.assertEqual(len(sample_pngs), 2)
            with Image.open(sample_pngs[0]) as im:
                self.assertIn("parameters", im.info)
                params = json.loads(im.info["parameters"])
                self.assertEqual(params["architecture"], "krea2")

            # 校验 RunController 四文件产物（<output_dir>/<output_name>_run）与 TrainingControl 解析兼容
            rc_dir = run_dir / "tiny_krea2_run"
            for name in ("manifest.json", "status.json", "events.jsonl", "loss.jsonl"):
                self.assertTrue((rc_dir / name).is_file(), f"缺少 RunController 产物: {name}")
            manifest = json.loads((rc_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest.get("engine"), "amecore")
            self.assertEqual(manifest.get("arch"), "krea2")
            self.assertEqual(len(manifest.get("preview_prompts") or []), 2)
            status = json.loads((rc_dir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(status.get("state"), "finished")
            prog = reported_progress(status)
            self.assertEqual(prog.get("step"), 3)
            self.assertEqual(prog.get("total_steps"), 3)
            tc = TrainingControl(rc_dir, multi_process=False)
            self.assertEqual(tc.view()["state"], "finished")

            # 校验 step 1 断点状态防损清单与步级续训 (step 1 -> 3)
            state_step1 = run_dir / "tiny_krea2-step00000001-state"
            self.assertTrue((state_step1 / "anima-state-files.json").is_file())
            self.assertEqual(state_resume_status(state_step1, run_dir), "ready")
            self.assertTrue(resumable_state(state_step1, run_dir))

            resumed_dir = Path(tmp) / "run_resumed"
            cfg_resume = TrainConfig(
                arch="krea2",
                output_dir=str(resumed_dir),
                output_name="tiny_krea2",
                mixed_precision="no",
                train_batch_size=1,
                max_train_steps=3,
                learning_rate=1e-3,
                optimizer_type="AdamW",
                network_module="amecore.lora_krea2",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="blocks",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                resume=str(state_step1),
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )
            res_resume = run_training(
                cfg_resume,
                plugin=_TinyKrea2Plugin(),
                data_provider=_TinyDataProvider(with_val=False),
                strategies=strategies,
                dit=_make_tiny_dit(),
            )
            self.assertEqual(res_resume.global_step, 3)

    def test_run_control_external_commands_save_state_sample_and_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_cmd"
            rc_dir = run_dir / "cmd_test_run"
            cmd_dir = rc_dir / "commands"
            run_dir.mkdir(parents=True, exist_ok=True)
            prompts_file = run_dir / "prompts.txt"
            prompts_file.write_text("first prompt --w 16 --h 16 --s 2 --l 1.0\nsecond prompt --w 16 --h 16 --s 2 --l 1.0\n", encoding="utf-8")

            # RunController.start() 会自动过期启动前残留命令；在 step 1 前向期间写入命令真实模拟运行期外部下发
            class _CommandInjectPlugin(_TinyKrea2Plugin):
                def __init__(self) -> None:
                    super().__init__()
                    self._injected = False

                def forward_loss(self, dit, batch, noise, noisy_latents, timesteps_1000, dtype):
                    if not self._injected:
                        self._injected = True
                        cmd_dir.mkdir(parents=True, exist_ok=True)
                        (cmd_dir / "001_save_state.json").write_text(json.dumps({"command": "save_state"}), encoding="utf-8")
                        (cmd_dir / "002_sample.json").write_text(
                            json.dumps({"command": "sample", "indices": [1], "overrides": {"seed": 99, "sample_steps": 2}}),
                            encoding="utf-8",
                        )
                        (cmd_dir / "003_stop.json").write_text(
                            json.dumps({"command": "stop", "save": True, "save_state": True}),
                            encoding="utf-8",
                        )
                    return super().forward_loss(dit, batch, noise, noisy_latents, timesteps_1000, dtype)

            cfg = TrainConfig(
                arch="krea2",
                output_dir=str(run_dir),
                output_name="cmd_test",
                mixed_precision="no",
                train_batch_size=1,
                max_train_steps=4,
                learning_rate=1e-3,
                optimizer_type="AdamW",
                network_module="amecore.lora_krea2",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                sample_prompts=str(prompts_file),
                sample_width=16,
                sample_height=16,
                sample_steps=2,
                sample_cfg=1.0,
                run_control=True,
                log_with="",
                max_data_loader_n_workers=0,
            )
            strategies = StrategyBundle(
                tokenize_strategy=_TinyTokenizeStrategy(),
                text_encoding_strategy=_TinyTextEncodingStrategy(),
            )
            res = run_training(
                cfg,
                plugin=_CommandInjectPlugin(),
                data_provider=_TinyDataProvider(with_val=False),
                strategies=strategies,
                dit=_make_tiny_dit(),
            )
            self.assertEqual(res.global_step, 1)
            self.assertTrue(res.stopped_early)
            # 确认 stop(save=True, save_state=True) 落盘了权重与状态
            self.assertTrue((run_dir / "cmd_test-step00000001.safetensors").is_file())
            self.assertTrue(resumable_state(run_dir / "cmd_test-step00000001-state", run_dir))

            done_dir = rc_dir / "commands" / "done"
            for name in ("001_save_state.json", "002_sample.json", "003_stop.json"):
                receipt = json.loads((done_dir / name).read_text(encoding="utf-8"))
                self.assertEqual(receipt["status"], "ok", f"{name} 执行异常: {receipt}")

            # 验证 002_sample.json 仅渲染了 indices=[1] 且应用了 seed=99 覆写
            sample_receipt = json.loads((done_dir / "002_sample.json").read_text(encoding="utf-8"))
            self.assertEqual(len(sample_receipt["result"]["files"]), 1)
            with Image.open(sample_receipt["result"]["files"][0]) as im:
                p = json.loads(im.info["parameters"])
                self.assertEqual(p["prompt"], "second prompt")
                self.assertEqual(p["seed"], 99)

            # 确认 ANIMA_RUN_CONTROL_DIR 优先级与外部 te_outputs 加载 + 清理
            with tempfile.TemporaryDirectory() as tmp2:
                custom_run = Path(tmp2) / "run_env_rc"
                custom_rc = Path(tmp2) / "custom_control_dir"
                custom_cmd = custom_rc / "commands"
                te_file = custom_cmd / "manual_te.safetensors"
                prompts2 = custom_run / "prompts.txt"
                custom_run.mkdir(parents=True, exist_ok=True)
                prompts2.write_text("base prompt --w 16 --h 16 --s 2 --l 1.0\n", encoding="utf-8")

                from library.sampling import save_prompt_te_outputs

                class _TeInjectPlugin(_TinyKrea2Plugin):
                    def __init__(self) -> None:
                        super().__init__()
                        self._injected = False

                    def forward_loss(self, dit, batch, noise, noisy_latents, timesteps_1000, dtype):
                        if not self._injected:
                            self._injected = True
                            custom_cmd.mkdir(parents=True, exist_ok=True)
                            save_prompt_te_outputs(
                                str(te_file),
                                {
                                    "external prompt": [
                                        torch.zeros(1, 3, 2, 32, dtype=torch.float32),
                                        torch.ones(1, 3, dtype=torch.int32),
                                    ]
                                },
                            )
                            (custom_cmd / "001_ext_sample.json").write_text(
                                json.dumps({
                                    "command": "sample",
                                    "prompts": ["external prompt --w 16 --h 16 --s 2 --l 1.0"],
                                    "te_outputs": "manual_te.safetensors",
                                }),
                                encoding="utf-8",
                            )
                        return super().forward_loss(dit, batch, noise, noisy_latents, timesteps_1000, dtype)

                cfg_env = TrainConfig(
                    arch="krea2",
                    output_dir=str(custom_run),
                    output_name="env_rc",
                    mixed_precision="no",
                    train_batch_size=1,
                    max_train_steps=1,
                    learning_rate=1e-3,
                    optimizer_type="AdamW",
                    network_module="amecore.lora_krea2",
                    network_dim=2,
                    network_alpha=2.0,
                    krea_target_mode="attention",
                    cache_latents=True,
                    cache_latents_to_disk=False,
                    cache_text_encoder_outputs=True,
                    cache_text_encoder_outputs_to_disk=False,
                    sample_prompts=str(prompts2),
                    sample_width=16,
                    sample_height=16,
                    sample_steps=2,
                    sample_cfg=1.0,
                    run_control=True,
                    log_with="",
                    max_data_loader_n_workers=0,
                )
                prev_rc = os.environ.get("ANIMA_RUN_CONTROL_DIR")
                os.environ["ANIMA_RUN_CONTROL_DIR"] = str(custom_rc)
                try:
                    run_training(
                        cfg_env,
                        plugin=_TeInjectPlugin(),
                        data_provider=_TinyDataProvider(with_val=False),
                        strategies=strategies,
                        dit=_make_tiny_dit(),
                    )
                finally:
                    if prev_rc is None:
                        os.environ.pop("ANIMA_RUN_CONTROL_DIR", None)
                    else:
                        os.environ["ANIMA_RUN_CONTROL_DIR"] = prev_rc

                self.assertTrue((custom_rc / "manifest.json").is_file())
                self.assertFalse((custom_run / "env_rc_run").exists())
                self.assertFalse(te_file.exists(), "加载外部 te_outputs 后应自动清理临时文件")
                ext_receipt = json.loads((custom_cmd / "done" / "001_ext_sample.json").read_text(encoding="utf-8"))
                self.assertEqual(ext_receipt["status"], "ok", ext_receipt)
                self.assertEqual(len(ext_receipt["result"]["files"]), 1)

    def test_lycoris_lokr_end_to_end_run_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_lokr"
            cfg = TrainConfig(
                arch="krea2",
                output_dir=str(run_dir),
                output_name="tiny_lokr",
                mixed_precision="no",
                train_batch_size=1,
                max_train_steps=2,
                learning_rate=1e-3,
                optimizer_type="AdamW",
                network_module="lycoris.kohya",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="blocks",
                network_args=["algo=lokr", "factor=4"],
                lycoris_kernel_backend="torch",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )
            strategies = StrategyBundle(
                tokenize_strategy=_TinyTokenizeStrategy(),
                text_encoding_strategy=_TinyTextEncodingStrategy(),
            )
            res = run_training(
                cfg,
                plugin=_TinyKrea2Plugin(),
                data_provider=_TinyDataProvider(with_val=False),
                strategies=strategies,
                dit=_make_tiny_dit(),
            )
            self.assertEqual(res.global_step, 2)
            self.assertIsNotNone(res.final_checkpoint)
            ckpt = Path(res.final_checkpoint)
            self.assertTrue(ckpt.is_file())
            with safetensors.safe_open(str(ckpt), framework="pt") as f:
                meta = f.metadata() or {}
                keys = list(f.keys())
            self.assertTrue(any("lokr_" in k for k in keys))
            self.assertEqual(meta.get("modelspec.architecture"), "Krea-2/lora")
            self.assertEqual(json.loads(meta["ss_network_args"])["algo"], "lokr")

    def test_disk_cache_hit_skips_loaders_grad_norm_base_weights_and_manual_metadata(self) -> None:
        from amecore.data.cache import cache_latents_if_needed, cache_text_outputs_if_needed
        from amecore.loop import _compute_grad_norm, _is_manual_preview_placeholder

        # 1) _compute_grad_norm 与向量拼接 L2 范数严格等价
        p1 = nn.Parameter(torch.zeros(3, 4))
        p2 = nn.Parameter(torch.zeros(2, 5))
        p1.grad = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        p2.grad = torch.arange(10, dtype=torch.float32).reshape(2, 5) * 0.5
        expected_norm = float(torch.linalg.vector_norm(torch.cat([p1.grad.flatten(), p2.grad.flatten()])).item())
        self.assertAlmostEqual(_compute_grad_norm([p1, p2]), expected_norm, places=5)
        self.assertIsNone(_compute_grad_norm([nn.Parameter(torch.zeros(2))]))

        # 2) 磁盘缓存全命中时跳过加载 VAE / Text Encoder，冷缓存时正常加载；manual-preview.json 占位同样跳过 TE
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "a.png"
            img_path.write_bytes(b"img")
            lat_npz = root / "a_64x64_krea2.npz"
            te_npz = root / "a_krea2_te.npz"

            class _FakeLatentsStrategy:
                cache_to_disk = True

                def get_latents_npz_path(self, absolute_path, image_size):
                    return str(lat_npz)

                def is_disk_cached_latents_expected(self, bucket_reso, npz_path, flip_aug, alpha_mask):
                    return Path(npz_path).is_file()

            class _FakeTeCacheStrategy:
                cache_to_disk = True
                supports_multiple_caption_candidates = False

                def get_outputs_npz_path(self, absolute_path):
                    return str(te_npz)

                def is_disk_cached_outputs_expected(self, npz_path):
                    return Path(npz_path).is_file()

            class _CountPlugin(_TinyKrea2Plugin):
                def __init__(self) -> None:
                    super().__init__()
                    self.vae_loads = 0
                    self.te_loads = 0

                def load_vae(self, cfg, device):
                    self.vae_loads += 1
                    return super().load_vae(cfg, device)

                def load_text_encoder(self, cfg, device):
                    self.te_loads += 1
                    return nn.Linear(4, 4)

            def _make_disk_provider():
                info = SimpleNamespace(
                    image_key="a.png",
                    absolute_path=str(img_path),
                    image_size=(64, 64),
                    bucket_reso=(64, 64),
                    latents_npz=None,
                    text_encoder_outputs_npz=None,
                    caption="a portrait",
                )
                subset = SimpleNamespace(flip_aug=False, alpha_mask=False)
                ds = SimpleNamespace(image_data={"a.png": info}, image_to_subset={"a.png": subset})
                group = SimpleNamespace(
                    datasets=[ds],
                    new_cache_latents=lambda vae, acc: lat_npz.write_bytes(b"lat"),
                    new_cache_text_encoder_outputs=lambda tes, acc: te_npz.write_bytes(b"te"),
                )
                return SimpleNamespace(train_dataset=group, val_dataset=None), info

            acc = SimpleNamespace(device=torch.device("cpu"), wait_for_everyone=lambda: None)
            cfg_disk = TrainConfig(
                arch="krea2",
                output_dir=str(root / "out"),
                cache_latents=True,
                cache_latents_to_disk=True,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=True,
                run_control=False,
                log_with="",
            )
            obs = TrainingObserver(cfg_disk)
            strat = StrategyBundle(
                tokenize_strategy=_TinyTokenizeStrategy(),
                text_encoding_strategy=_TinyTextEncodingStrategy(),
                latents_caching_strategy=_FakeLatentsStrategy(),
                text_encoder_outputs_caching_strategy=_FakeTeCacheStrategy(),
            )

            # 冷缓存：加载 VAE 与 TE 并落盘
            plugin_cold = _CountPlugin()
            prov_cold, _ = _make_disk_provider()
            cache_latents_if_needed(cfg_disk, plugin_cold, prov_cold, acc, obs, strategies=strat)
            cache_text_outputs_if_needed(cfg_disk, plugin_cold, prov_cold, strat, acc, obs, sample_prompts=[])
            self.assertEqual((plugin_cold.vae_loads, plugin_cold.te_loads), (1, 1))

            # 热缓存（无 sample_prompts）：严格跳过加载 VAE 与 TE，且绑定 npz 路径
            plugin_warm = _CountPlugin()
            prov_warm, info_warm = _make_disk_provider()
            cache_latents_if_needed(cfg_disk, plugin_warm, prov_warm, acc, obs, strategies=strat)
            cache_text_outputs_if_needed(cfg_disk, plugin_warm, prov_warm, strat, acc, obs, sample_prompts=[])
            self.assertEqual((plugin_warm.vae_loads, plugin_warm.te_loads), (0, 0))
            self.assertEqual(info_warm.latents_npz, str(lat_npz))
            self.assertEqual(info_warm.text_encoder_outputs_npz, str(te_npz))

            # manual-preview.json 占位文件检测
            rc_dir = root / "rc"
            rc_dir.mkdir()
            placeholder = rc_dir / "manual-preview.json"
            placeholder.write_text(json.dumps([{"prompt": "", "sample_steps": 0}]), encoding="utf-8")
            self.assertTrue(_is_manual_preview_placeholder(TrainConfig(sample_prompts=str(placeholder)), str(rc_dir)))
            self.assertFalse(_is_manual_preview_placeholder(TrainConfig(sample_prompts=str(root / "real.json")), str(rc_dir)))

        # 3) run_training 预合并 base_weights + 手动预览元数据 flow_shift 与 _anima_preset_index
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_base_merge"
            rc_dir = run_dir / "merge_test_run"
            cmd_dir = rc_dir / "commands"
            run_dir.mkdir(parents=True, exist_ok=True)
            prompts_file = run_dir / "prompts.json"
            prompts_file.write_text(
                json.dumps([
                    {"prompt": "prompt zero", "width": 16, "height": 16, "sample_steps": 2, "scale": 1.0, "flow_shift": 3.16},
                    {"prompt": "prompt one", "width": 16, "height": 16, "sample_steps": 0, "scale": 1.0, "flow_shift": 2.75},
                ]),
                encoding="utf-8",
            )

            dit = _make_tiny_dit()
            w_before = dit.blocks[0].attn.wq.weight.detach().clone()
            dim_out, dim_in = w_before.shape
            down = torch.full((2, dim_in), 0.25)
            up = torch.full((dim_out, 2), 0.5)
            base_lora = Path(tmp) / "base_style.safetensors"
            safetensors.torch.save_file(
                {
                    "lora_unet_blocks_0_attn_wq.lora_down.weight": down,
                    "lora_unet_blocks_0_attn_wq.lora_up.weight": up,
                    "lora_unet_blocks_0_attn_wq.alpha": torch.tensor(2.0),
                },
                str(base_lora),
            )

            class _ManualPresetPlugin(_TinyKrea2Plugin):
                def __init__(self) -> None:
                    super().__init__()
                    self._injected = False

                def forward_loss(self, dit_m, batch, noise, noisy_latents, timesteps_1000, dtype):
                    if not self._injected:
                        self._injected = True
                        cmd_dir.mkdir(parents=True, exist_ok=True)
                        (cmd_dir / "001_preset_sample.json").write_text(
                            json.dumps({"command": "sample", "indices": [1], "overrides": {"sample_steps": 2, "seed": 77}}),
                            encoding="utf-8",
                        )
                    return super().forward_loss(dit_m, batch, noise, noisy_latents, timesteps_1000, dtype)

            cfg_merge = TrainConfig(
                arch="krea2",
                output_dir=str(run_dir),
                output_name="merge_test",
                mixed_precision="no",
                train_batch_size=1,
                max_train_steps=1,
                learning_rate=1e-3,
                optimizer_type="AdamW",
                network_module="amecore.lora_krea2",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                base_weights=[str(base_lora)],
                base_weights_multiplier=[0.5],
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                sample_prompts=str(prompts_file),
                sample_width=16,
                sample_height=16,
                sample_steps=2,
                sample_cfg=1.0,
                run_control=True,
                log_with="",
                max_data_loader_n_workers=0,
            )
            strategies = StrategyBundle(
                tokenize_strategy=_TinyTokenizeStrategy(),
                text_encoding_strategy=_TinyTextEncodingStrategy(),
            )
            run_training(
                cfg_merge,
                plugin=_ManualPresetPlugin(),
                data_provider=_TinyDataProvider(with_val=False),
                strategies=strategies,
                dit=dit,
            )

            # 验证 base_weights 原地合入底模（注意冻结底模在训练步中自身不更新）
            torch.testing.assert_close(dit.blocks[0].attn.wq.weight.cpu(), w_before + (up @ down) * 0.5)

            # 验证手动预设索引采样记录了 entry.flow_shift=2.75 以及 prompt_index/source_prompt_index=1
            receipt = json.loads((cmd_dir / "done" / "001_preset_sample.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt["status"], "ok", receipt)
            sample_file = Path(receipt["result"]["files"][0])
            with Image.open(sample_file) as im:
                params = json.loads(im.info["parameters"])
                self.assertAlmostEqual(params["flow_shift"], 2.75)
                self.assertEqual(params["prompt"], "prompt one")
                self.assertEqual(params["seed"], 77)
            from backend.monitor.artifacts import newest_previews

            previews = newest_previews(str(run_dir), force_refresh=True)
            self.assertEqual(len(previews), 1)
            rec = previews[0]["sample"]
            self.assertEqual(rec["sample_origin"], "manual")
            self.assertEqual(rec["prompt_index"], 1)
            self.assertEqual(rec["source_prompt_index"], 1)
            self.assertAlmostEqual(rec["params"]["flow_shift"], 2.75)

            # 量化底模搭配 base_weights 必须在启动前抛清晰错误
            cfg_bad_merge = TrainConfig(
                arch="krea2",
                output_dir=str(run_dir / "bad"),
                mixed_precision="no",
                fp8_scaled=True,
                base_weights=[str(base_lora)],
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=False,
                log_with="",
            )
            with self.assertRaisesRegex(ValueError, "base_weights"):
                run_training(
                    cfg_bad_merge,
                    plugin=_TinyKrea2Plugin(),
                    data_provider=_TinyDataProvider(with_val=False),
                    strategies=strategies,
                    dit=_make_tiny_dit(),
                )

    def test_default_save_every_n_epochs_none_ddp_steps_and_fp16_grad_norm_unscale(self) -> None:
        from unittest.mock import patch
        from accelerate import Accelerator
        from amecore.loop import _compute_grad_norm

        # 1) _compute_grad_norm 正确按 GradScaler 反缩放（含 scale=64 与 scaler=None 对照）
        p1 = nn.Parameter(torch.zeros(4))
        p2 = nn.Parameter(torch.zeros(4))
        g1 = torch.tensor([3.0, 4.0, 0.0, 0.0])
        g2 = torch.tensor([0.0, 0.0, 12.0, 0.0])
        p1.grad = g1 * 64.0
        p2.grad = g2 * 64.0

        class _FakeScaler:
            def __init__(self, scale: float) -> None:
                self._scale = scale

            def get_scale(self) -> float:
                return self._scale

            def scale(self, outputs):
                return outputs * self._scale

            def unscale_(self, optimizer) -> None:
                for grp in optimizer.param_groups:
                    for p in grp["params"]:
                        if p.grad is not None:
                            p.grad.div_(self._scale)

            def step(self, optimizer, *args, **kwargs):
                self.unscale_(optimizer)
                return optimizer.step(*args, **kwargs)

            def update(self) -> None:
                pass

        expected_norm = float(torch.nn.utils.get_total_norm([g1, g2]).item())
        self.assertAlmostEqual(_compute_grad_norm([p1, p2], scaler=_FakeScaler(64.0)), expected_norm, places=5)
        self.assertAlmostEqual(_compute_grad_norm([p1, p2], scaler=None), expected_norm * 64.0, places=4)

        strategies = StrategyBundle(
            tokenize_strategy=_TinyTokenizeStrategy(),
            text_encoding_strategy=_TinyTextEncodingStrategy(),
        )

        # 2) save_every_n_epochs 默认 None：跑完 2 个 epoch 只落最终权重，不生成中途 epoch 检查点
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "no_mid_save"
            cfg_default = TrainConfig(
                arch="krea2",
                output_dir=str(out_dir),
                output_name="no_mid",
                max_train_epochs=2,
                mixed_precision="no",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )
            self.assertIsNone(cfg_default.save_every_n_epochs)
            res = run_training(
                cfg_default,
                plugin=_TinyKrea2Plugin(),
                data_provider=_TinyDataProvider(with_val=False),
                strategies=strategies,
                dit=_make_tiny_dit(),
            )
            self.assertEqual(res.epochs_completed, 2)
            saved_files = sorted(p.name for p in out_dir.glob("*.safetensors"))
            self.assertEqual(saved_files, ["no_mid.safetensors"])

        # 3) 多卡 DDP (num_processes=2) 步数/轮数计算与 prepare 后分片校正 + fp16 max_grad_norm=0 除 scaler 缩放
        class _ShardedDataProvider(_TinyDataProvider):
            def __init__(self, num_items: int) -> None:
                self.train_dataset = _TinyTorchDataset(num_items=num_items)
                self.val_dataset = None

        class _FakeDDPAccelerator(Accelerator):
            def __init__(self, *args, shard_len: int, fake_scale: Optional[float] = None, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self._shard_len = shard_len
                if fake_scale is not None:
                    self.scaler = _FakeScaler(fake_scale)

            @property
            def num_processes(self) -> int:  # type: ignore[override]
                return 2

            def prepare(self, *args, **kwargs):
                prepared = list(super().prepare(*args, **kwargs))
                for idx, item in enumerate(prepared):
                    if isinstance(item, DataLoader) or hasattr(item, "dataset"):
                        items = list(item)[: self._shard_len]
                        prepared[idx] = items
                return tuple(prepared) if len(prepared) > 1 else prepared[0]

        with tempfile.TemporaryDirectory() as tmp:
            # 3a) num_items=10, num_processes=2, shard=5, max_train_epochs=2 -> max_train_steps=10, ss_num_batches_per_epoch=5
            out_even = Path(tmp) / "ddp_even"
            cfg_even = TrainConfig(
                arch="krea2",
                output_dir=str(out_even),
                output_name="ddp_even",
                max_train_epochs=2,
                mixed_precision="no",
                max_grad_norm=0.0,
                log_grad_norm=True,
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )
            recorded_grad_norms: list[float] = []
            orig_on_step_end = TrainingObserver.on_step_end

            def _spy_on_step_end(obs_self, **kw):
                if kw.get("grad_norm") is not None:
                    recorded_grad_norms.append(float(kw["grad_norm"]))
                return orig_on_step_end(obs_self, **kw)

            with (
                patch(
                    "amecore.loop.Accelerator",
                    side_effect=lambda *a, **kw: _FakeDDPAccelerator(*a, shard_len=5, fake_scale=64.0, **kw),
                ),
                patch.object(TrainingObserver, "on_step_end", _spy_on_step_end),
            ):
                res_even = run_training(
                    cfg_even,
                    plugin=_TinyKrea2Plugin(),
                    data_provider=_ShardedDataProvider(num_items=10),
                    strategies=strategies,
                    dit=_make_tiny_dit(),
                )
            self.assertEqual(res_even.global_step, 10)
            self.assertEqual(res_even.epochs_completed, 2)
            self.assertEqual(len(recorded_grad_norms), 10)
            self.assertTrue(all(g > 0.0 and math.isfinite(g) for g in recorded_grad_norms))
            with safetensors.safe_open(str(out_even / "ddp_even.safetensors"), framework="pt") as f:
                meta = f.metadata()
            self.assertEqual(meta["ss_max_train_steps"], "10")
            self.assertEqual(meta["ss_num_batches_per_epoch"], "5")
            self.assertEqual(meta["ss_epoch"], "2")

            # 同 seed 下 fake_scale=1.0 对照验证 run_training 真实把 accelerator.scaler 传入 _compute_grad_norm 做了反缩放
            unscaled_norms: list[float] = []
            cfg_ref = TrainConfig(
                arch="krea2",
                output_dir=str(Path(tmp) / "ddp_ref"),
                output_name="ddp_ref",
                max_train_steps=1,
                mixed_precision="no",
                max_grad_norm=0.0,
                log_grad_norm=True,
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )

            def _spy_ref(obs_self, **kw):
                if kw.get("grad_norm") is not None:
                    unscaled_norms.append(float(kw["grad_norm"]))
                return orig_on_step_end(obs_self, **kw)

            with (
                patch(
                    "amecore.loop.Accelerator",
                    side_effect=lambda *a, **kw: _FakeDDPAccelerator(*a, shard_len=5, fake_scale=1.0, **kw),
                ),
                patch.object(TrainingObserver, "on_step_end", _spy_ref),
            ):
                run_training(
                    cfg_ref,
                    plugin=_TinyKrea2Plugin(),
                    data_provider=_ShardedDataProvider(num_items=10),
                    strategies=strategies,
                    dit=_make_tiny_dit(),
                )
            self.assertEqual(len(unscaled_norms), 1)
            self.assertAlmostEqual(recorded_grad_norms[0], unscaled_norms[0], places=4)

            # 3b) 不均分分片（prepare 前 10 -> prepare 后每卡 4）+ 显式 max_train_steps=13 -> num_train_epochs=ceil(13/4)=4
            out_uneven = Path(tmp) / "ddp_uneven"
            cfg_uneven = TrainConfig(
                arch="krea2",
                output_dir=str(out_uneven),
                output_name="ddp_uneven",
                max_train_steps=13,
                mixed_precision="no",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )
            with patch(
                "amecore.loop.Accelerator",
                side_effect=lambda *a, **kw: _FakeDDPAccelerator(*a, shard_len=4, **kw),
            ):
                res_uneven = run_training(
                    cfg_uneven,
                    plugin=_TinyKrea2Plugin(),
                    data_provider=_ShardedDataProvider(num_items=10),
                    strategies=strategies,
                    dit=_make_tiny_dit(),
                )
            self.assertEqual(res_uneven.global_step, 13)
            with safetensors.safe_open(str(out_uneven / "ddp_uneven.safetensors"), framework="pt") as f:
                meta_u = f.metadata()
            self.assertEqual(meta_u["ss_max_train_steps"], "13")
            self.assertEqual(meta_u["ss_num_batches_per_epoch"], "4")
            self.assertEqual(meta_u["ss_num_epochs"], "4")

    def test_ddp_non_main_process_skips_state_pruning_and_syncs_scheduled_sampling(self) -> None:
        from unittest.mock import patch
        from accelerate import Accelerator
        import amecore.loop as loop_mod

        class _RoleAccelerator(Accelerator):
            def __init__(self, *args, is_main: bool, events: list[str], num_procs: int = 2, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self._is_main = is_main
                self._events = events
                self._num_procs = num_procs

            @property
            def num_processes(self) -> int:  # type: ignore[override]
                return self._num_procs

            @property
            def is_main_process(self) -> bool:  # type: ignore[override]
                return self._is_main

            @property
            def is_local_main_process(self) -> bool:  # type: ignore[override]
                return self._is_main

            def wait_for_everyone(self) -> None:
                self._events.append("barrier")

            def save_state(self, output_dir=None, **kwargs) -> None:
                self._events.append("save_state")
                if self._is_main and output_dir:
                    Path(output_dir).mkdir(parents=True, exist_ok=True)
                    (Path(output_dir) / "marker.bin").write_bytes(b"ok")

        class _SmallSamplePlugin(_TinyKrea2Plugin):
            def sample_latents(self, ctx, prompt_entry):
                return torch.zeros((1, 4, 2, 2), device=ctx.device, dtype=torch.float32)

        class _TwoItemProvider(_TinyDataProvider):
            def __init__(self) -> None:
                self.train_dataset = _TinyTorchDataset(num_items=2)
                self.val_dataset = None

        strategies = StrategyBundle(
            tokenize_strategy=_TinyTokenizeStrategy(),
            text_encoding_strategy=_TinyTextEncodingStrategy(),
        )

        # 1) 直接验证 _RunContext.save_state() 与 rc.sample(sync=True / sync=False / 空 prompts) 的屏障契约
        with tempfile.TemporaryDirectory() as tmp_rc:
            root_rc = Path(tmp_rc)
            prompt_entry = [{"prompt": "direct prompt", "width": 16, "height": 16, "sample_steps": 2, "seed": 7}]
            for is_main in (True, False):
                with self.subTest(direct_rc_is_main=is_main):
                    ev: list[str] = []
                    acc = _RoleAccelerator(mixed_precision="no", is_main=is_main, events=ev)
                    out_dir = root_rc / ("rc_main" if is_main else "rc_worker")
                    cfg_rc = TrainConfig(
                        arch="krea2",
                        output_dir=str(out_dir),
                        output_name="rc_barrier",
                        mixed_precision="no",
                        run_control=False,
                        log_with="",
                    )
                    obs = TrainingObserver(cfg_rc, is_main_process=is_main, is_local_main_process=is_main)
                    dit_rc = _make_tiny_dit()
                    net_rc = LoRANetwork(dit_rc, lora_dim=2, alpha=2.0)
                    net_rc.apply_to(None, dit_rc, apply_text_encoder=False, apply_unet=True)
                    plugin_rc = _SmallSamplePlugin()
                    meta_rc = build_training_metadata(cfg_rc, plugin_rc)
                    rc = loop_mod._RunContext(
                        cfg=cfg_rc,
                        plugin=plugin_rc,
                        strategies=strategies,
                        data_provider=_TwoItemProvider(),
                        accelerator=acc,
                        observer=obs,
                        dit=dit_rc,
                        network=net_rc,
                        vae=_TinyFakeVAE(),
                        text_encoder=None,
                        cached_prompt_embeds={
                            "direct prompt": [torch.zeros(1, 3, 2, 32), torch.ones(1, 3, dtype=torch.int32)]
                        },
                        assistant=None,
                        metadata_bundle=meta_rc,
                        eval_fn=lambda: None,
                        train_fn=lambda: None,
                        weight_dtype=torch.float32,
                    )

                    # save_state：保存前与落盘 train_state.json 后各执行一次 wait_for_everyone()
                    rc.save_state(step=1, epoch=1, step_in_epoch=1, epoch_completed=False, step_tag=1)
                    self.assertEqual(ev, ["barrier", "save_state", "barrier"])
                    ev.clear()

                    # 自动采样 sync=True：主进程采样后执行屏障，非主进程跳过采样但进入屏障
                    files_sync = rc.sample(prompt_entry, step=1, epoch=None, current_epoch=1, sync=True)
                    self.assertEqual(ev, ["barrier"])
                    self.assertEqual(len(files_sync), 1 if is_main else 0)
                    ev.clear()

                    # 手动采样 sync=False：主/从进程均不进入 wait_for_everyone()（不阻塞）
                    files_nosync = rc.sample(prompt_entry, step=2, epoch=None, current_epoch=1, sync=False)
                    self.assertEqual(ev, [])
                    self.assertEqual(len(files_nosync), 1 if is_main else 0)
                    ev.clear()

                    # 空 prompts：即使 sync=True 也不触发屏障
                    self.assertEqual(rc.sample([], step=3, epoch=None, current_epoch=1, sync=True), [])
                    self.assertEqual(ev, [])

        # 2) 端到端 run_training：覆盖 step + epoch 两处 state 清理与自动采样同步，
        #    同时验证主进程触发 _cmd_sample 时向 rc.sample 传入 sync=False 不阻塞
        def run_role(root: Path, *, is_main: bool):
            events: list[str] = []
            prune_calls: list[bool] = []
            sample_sync_flags: list[bool] = []
            orig_prune = loop_mod._prune_old
            orig_sample = loop_mod._RunContext.sample

            def _spy_prune(history, keep_last, *, is_dir=False):
                prune_calls.append(is_dir)
                return orig_prune(history, keep_last, is_dir=is_dir)

            def _spy_sample(rc_self, prompts, **kwargs):
                sample_sync_flags.append(bool(kwargs.get("sync", True)))
                return orig_sample(rc_self, prompts, **kwargs)

            prompt_file = root / "prompts.txt"
            prompt_file.write_text("ddp sample prompt --w 16 --h 16 --s 2 --d 11\n", encoding="utf-8")
            out_dir = root / ("main_out" if is_main else "worker_out")
            cfg = TrainConfig(
                arch="krea2",
                output_dir=str(out_dir),
                output_name="ddp_sync",
                max_train_steps=4,
                mixed_precision="no",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                save_every_n_steps=1,
                save_every_n_epochs=1,
                save_state=True,
                save_last_n_steps_state=1,
                save_last_n_epochs_state=1,
                sample_prompts=str(prompt_file),
                sample_every_n_steps=1,
                sample_every_n_epochs=1,
                sample_at_first=True,
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )
            with (
                patch(
                    "amecore.loop.Accelerator",
                    side_effect=lambda *a, **kw: _RoleAccelerator(*a, is_main=is_main, events=events, **kw),
                ),
                patch("amecore.loop._prune_old", side_effect=_spy_prune),
                patch.object(loop_mod._RunContext, "sample", _spy_sample),
            ):
                run_training(
                    cfg,
                    plugin=_SmallSamplePlugin(),
                    data_provider=_TwoItemProvider(),
                    strategies=strategies,
                    dit=_make_tiny_dit(),
                )
            return events, prune_calls, sample_sync_flags, out_dir

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ev_main, prune_main, sync_main, main_dir = run_role(root, is_main=True)
            ev_worker, prune_worker, sync_worker, worker_dir = run_role(root, is_main=False)

            # 主/从进程全部同步屏障与 save_state 事件序列必须 100% 一致
            self.assertEqual(ev_main, ev_worker)
            self.assertTrue(sync_main and all(sync_main))
            self.assertEqual(sync_main, sync_worker)
            # 2 样本经 num_processes=2 分片为 1 batch/epoch -> 4 epoch：
            # 3 次 step + 3 次 epoch + 1 次 final = 7 次 save_state；自动采样(1+4+4=9) + 7*2 save_state 屏障 >= 23
            self.assertEqual(ev_worker.count("save_state"), 7)
            self.assertGreaterEqual(ev_worker.count("barrier"), 23)
            # 非主进程绝不触发 _prune_old（无论 step 级还是 epoch 级 state 目录），也不落盘采样图片
            self.assertEqual(prune_worker, [])
            self.assertEqual(prune_main.count(True), 6)  # 3 次 step state + 3 次 epoch state
            step_state_dirs = sorted(p.name for p in main_dir.glob("*-step*-state"))
            epoch_state_dirs = sorted(p.name for p in main_dir.glob("*-0*-state"))
            self.assertEqual(step_state_dirs, ["ddp_sync-step00000003-state"])
            self.assertEqual(epoch_state_dirs, ["ddp_sync-000003-state"])
            self.assertTrue(list((main_dir / "sample").glob("*.png")))
            self.assertFalse((worker_dir / "sample").exists())

            # 3) 验证单卡下 RunController _cmd_sample 传 sync=False（手动采样不触发 wait_for_everyone）
            cmd_run = root / "cmd_nosync_out"
            cmd_dir = cmd_run / "cmd_nosync_run" / "commands"
            cmd_events: list[str] = []
            cmd_sample_sync: list[bool] = []
            orig_sample = loop_mod._RunContext.sample

            def _spy_cmd_sample(rc_self, prompts, **kwargs):
                cmd_sample_sync.append(bool(kwargs.get("sync", True)))
                before = len(cmd_events)
                res = orig_sample(rc_self, prompts, **kwargs)
                self.assertEqual(len(cmd_events), before, "_cmd_sample 期间不应调用 wait_for_everyone()")
                return res

            class _CmdSampleInjectPlugin(_SmallSamplePlugin):
                def __init__(self) -> None:
                    super().__init__()
                    self._injected = False

                def forward_loss(self, dit, batch, noise, noisy_latents, timesteps_1000, dtype):
                    if not self._injected:
                        self._injected = True
                        cmd_dir.mkdir(parents=True, exist_ok=True)
                        (cmd_dir / "001_sample.json").write_text(
                            json.dumps({"command": "sample", "indices": [0]}),
                            encoding="utf-8",
                        )
                    return super().forward_loss(dit, batch, noise, noisy_latents, timesteps_1000, dtype)

            cfg_cmd = TrainConfig(
                arch="krea2",
                output_dir=str(cmd_run),
                output_name="cmd_nosync",
                max_train_steps=1,
                mixed_precision="no",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                sample_prompts=str(root / "prompts.txt"),
                run_control=True,
                log_with="",
                max_data_loader_n_workers=0,
            )
            with (
                patch(
                    "amecore.loop.Accelerator",
                    side_effect=lambda *a, **kw: _RoleAccelerator(
                        *a, is_main=True, events=cmd_events, num_procs=1, **kw
                    ),
                ),
                patch.object(loop_mod._RunContext, "sample", _spy_cmd_sample),
            ):
                run_training(
                    cfg_cmd,
                    plugin=_CmdSampleInjectPlugin(),
                    data_provider=_TwoItemProvider(),
                    strategies=strategies,
                    dit=_make_tiny_dit(),
                )
            self.assertEqual(cmd_sample_sync, [False])

    def test_ddp_disables_run_control_commands_to_prevent_deadlock(self) -> None:
        from unittest.mock import patch
        from accelerate import Accelerator
        from amecore.bridge.sd_run_control import RunControlBridge
        import amecore.loop as loop_mod

        class _MultiProcAccelerator(Accelerator):
            def __init__(self, *args, num_procs: int, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self._num_procs = num_procs

            @property
            def num_processes(self) -> int:  # type: ignore[override]
                return self._num_procs

        strategies = StrategyBundle(
            tokenize_strategy=_TinyTokenizeStrategy(),
            text_encoding_strategy=_TinyTextEncodingStrategy(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompts_file = root / "prompts.txt"
            prompts_file.write_text("ddp cmd prompt --w 16 --h 16 --s 2 --d 11\n", encoding="utf-8")

            # 1) num_processes > 1：自动调用 RunControlBridge.disable_commands，拒绝外部命令且不触发 rank 0 集体操作
            ddp_run = root / "ddp_cmd_disabled"
            ddp_cmd_dir = ddp_run / "ddp_cmd_run" / "commands"
            disable_reasons: list[str] = []
            handler_calls: list[str] = []
            orig_disable = RunControlBridge.disable_commands
            orig_save_state = loop_mod._RunContext.save_state
            orig_sample = loop_mod._RunContext.sample

            def _spy_disable(bridge_self, reason: str) -> None:
                disable_reasons.append(reason)
                return orig_disable(bridge_self, reason)

            def _spy_save_state(rc_self, *args, **kwargs):
                handler_calls.append("save_state")
                return orig_save_state(rc_self, *args, **kwargs)

            def _spy_sample(rc_self, *args, **kwargs):
                handler_calls.append("sample")
                return orig_sample(rc_self, *args, **kwargs)

            class _DDPCommandInjectPlugin(_TinyKrea2Plugin):
                def __init__(self) -> None:
                    super().__init__()
                    self._injected = False

                def forward_loss(self, dit, batch, noise, noisy_latents, timesteps_1000, dtype):
                    if not self._injected:
                        self._injected = True
                        ddp_cmd_dir.mkdir(parents=True, exist_ok=True)
                        (ddp_cmd_dir / "001_save_state.json").write_text(
                            json.dumps({"command": "save_state"}), encoding="utf-8"
                        )
                        (ddp_cmd_dir / "002_sample.json").write_text(
                            json.dumps({"command": "sample", "indices": [0]}), encoding="utf-8"
                        )
                        (ddp_cmd_dir / "003_stop.json").write_text(
                            json.dumps({"command": "stop", "save": True, "save_state": True}), encoding="utf-8"
                        )
                    return super().forward_loss(dit, batch, noise, noisy_latents, timesteps_1000, dtype)

            cfg_ddp = TrainConfig(
                arch="krea2",
                output_dir=str(ddp_run),
                output_name="ddp_cmd",
                max_train_steps=2,
                mixed_precision="no",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                sample_prompts=str(prompts_file),
                run_control=True,
                log_with="",
                max_data_loader_n_workers=0,
            )
            with (
                patch(
                    "amecore.loop.Accelerator",
                    side_effect=lambda *a, **kw: _MultiProcAccelerator(*a, num_procs=2, **kw),
                ),
                patch.object(RunControlBridge, "disable_commands", _spy_disable),
                patch.object(loop_mod._RunContext, "save_state", _spy_save_state),
                patch.object(loop_mod._RunContext, "sample", _spy_sample),
            ):
                res_ddp = run_training(
                    cfg_ddp,
                    plugin=_DDPCommandInjectPlugin(),
                    data_provider=_TinyDataProvider(with_val=False),
                    strategies=strategies,
                    dit=_make_tiny_dit(),
                )

            self.assertEqual(len(disable_reasons), 1)
            self.assertIn("multi-process", disable_reasons[0])
            # 外部命令全部被拒绝：不提前停止、不触发 save_state 或 sample 处理器
            self.assertEqual(res_ddp.global_step, 2)
            self.assertFalse(res_ddp.stopped_early)
            self.assertEqual(handler_calls, [])

            done_dir = ddp_cmd_dir / "done"
            for name in ("001_save_state.json", "002_sample.json", "003_stop.json"):
                receipt = json.loads((done_dir / name).read_text(encoding="utf-8"))
                self.assertEqual(receipt["status"], "error", receipt)
                self.assertIn("multi-process", str(receipt.get("error", "")))

            # 2) 对照：num_processes == 1 时不调用 disable_commands
            single_reasons: list[str] = []
            cfg_single = TrainConfig(
                arch="krea2",
                output_dir=str(root / "single_cmd_enabled"),
                output_name="single_cmd",
                max_train_steps=1,
                mixed_precision="no",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=True,
                log_with="",
                max_data_loader_n_workers=0,
            )
            with (
                patch(
                    "amecore.loop.Accelerator",
                    side_effect=lambda *a, **kw: _MultiProcAccelerator(*a, num_procs=1, **kw),
                ),
                patch.object(RunControlBridge, "disable_commands", lambda _s, reason: single_reasons.append(reason)),
            ):
                run_training(
                    cfg_single,
                    plugin=_TinyKrea2Plugin(),
                    data_provider=_TinyDataProvider(with_val=False),
                    strategies=strategies,
                    dit=_make_tiny_dit(),
                )
            self.assertEqual(single_reasons, [])

    def test_setup_training_logging_preserves_cli_level_and_shows_source_path(self) -> None:
        from rich.logging import RichHandler
        from amecore.observer import setup_training_logging

        root = logging.getLogger()
        orig_handlers = list(root.handlers)
        orig_level = root.level
        try:
            root.handlers = []
            setup_training_logging(level=logging.DEBUG, install_state_tracker=False)
            self.assertEqual(root.level, logging.DEBUG)
            rich_handlers = [h for h in root.handlers if isinstance(h, RichHandler)]
            self.assertEqual(len(rich_handlers), 1)
            self.assertTrue(rich_handlers[0]._log_render.show_path)
            # 无参重入（如 run_training 开头）不应覆盖 CLI 设定的日志级别
            setup_training_logging(install_state_tracker=False)
            self.assertEqual(root.level, logging.DEBUG)
        finally:
            root.handlers = orig_handlers
            root.setLevel(orig_level)

    def test_resume_deterministic_seed_epoch_boundary_grad_norm_and_wandb_fallback(self) -> None:
        from unittest.mock import patch
        from torch.utils.data import DataLoader, Dataset
        from amecore.observer import TrainingObserver

        # 1) 旧配置 log_with="wandb"/"all" 告警并平滑回退 TensorBoard，而非报 unsupported
        for legacy in ("wandb", "all"):
            with tempfile.TemporaryDirectory() as tmp:
                cfg_tb = TrainConfig(
                    arch="krea2",
                    output_dir=tmp,
                    logging_dir=str(Path(tmp) / "logs"),
                    log_with=legacy,
                )
                with self.assertLogs("amecore", level="WARNING") as cm:
                    obs = TrainingObserver(cfg_tb, is_main_process=True)
                self.assertTrue(any("WandB" in msg for msg in cm.output), cm.output)
                self.assertIsNotNone(obs.writer)
                obs.close()

        # 2) 无梯度（模拟 Automagic fused 在 backward 期间原地清空 .grad）时，不写入虚假 train/grad_norm = 0.0
        for max_gn in (0.0, 1.0):
            with tempfile.TemporaryDirectory() as tmp:
                recorded_grad_norms: list[Optional[float]] = []
                orig_on_step_end = TrainingObserver.on_step_end

                def _spy_on_step_end(self_obs, *args, **kwargs):
                    recorded_grad_norms.append(kwargs.get("grad_norm"))
                    return orig_on_step_end(self_obs, *args, **kwargs)

                def _clear_grads_backward(orig_backward):
                    def _wrapped(self_acc, loss, *args, **kwargs):
                        orig_backward(self_acc, loss, *args, **kwargs)
                        for m in self_acc._models:
                            for p in m.parameters():
                                p.grad = None
                    return _wrapped

                from accelerate import Accelerator as _RealAcc
                cfg_gn = TrainConfig(
                    arch="krea2",
                    output_dir=tmp,
                    output_name="gn_test",
                    mixed_precision="no",
                    max_train_steps=1,
                    max_grad_norm=max_gn,
                    log_grad_norm=True,
                    network_dim=2,
                    network_alpha=2.0,
                    krea_target_mode="attention",
                    cache_latents=True,
                    cache_latents_to_disk=False,
                    cache_text_encoder_outputs=True,
                    cache_text_encoder_outputs_to_disk=False,
                    run_control=False,
                    log_with="",
                    max_data_loader_n_workers=0,
                )
                strategies = StrategyBundle(
                    tokenize_strategy=_TinyTokenizeStrategy(),
                    text_encoding_strategy=_TinyTextEncodingStrategy(),
                )
                with (
                    patch.object(TrainingObserver, "on_step_end", _spy_on_step_end),
                    patch.object(_RealAcc, "backward", _clear_grads_backward(_RealAcc.backward)),
                ):
                    run_training(
                        cfg_gn,
                        plugin=_TinyKrea2Plugin(),
                        data_provider=_TinyDataProvider(with_val=False),
                        strategies=strategies,
                        dit=_make_tiny_dit(),
                    )
                self.assertEqual(recorded_grad_norms, [None], f"max_grad_norm={max_gn} 下无梯度应记 None")

        # 3) 确定性 data_seed 续训与轮末步边界：不重复触发 on_epoch_end，样本顺序严格一致
        class _IndexedDataset(Dataset):
            def __init__(self, n: int = 5) -> None:
                self.n = n
                self.seed = 0
                self.num_train_images = n
                self.num_reg_images = 0
                self.batch_size = 1
                self.subsets = []

            def set_seed(self, seed: int) -> None:
                self.seed = int(seed)

            def new_cache_latents(self, vae, accelerator) -> None:
                pass

            def new_cache_text_encoder_outputs(self, text_encoders, accelerator) -> None:
                pass

            def __len__(self) -> int:
                return self.n

            def __getitem__(self, idx: int) -> dict[str, Any]:
                return {
                    "latents": torch.full((1, 4, 2, 2), float(idx + 1)),
                    "text_encoder_outputs_list": [torch.ones((1, 3, 2, 32)), torch.ones((1, 3), dtype=torch.bool)],
                    "image_keys": [f"img_{idx}"],
                    "captions": [f"cap_{idx}"],
                }

        class _SeededDataProvider(DataProvider):
            def __init__(self, n: int = 5) -> None:
                self.train_dataset = _IndexedDataset(n)
                self.train_dataset.datasets = [self.train_dataset]
                self.val_dataset = None

            def build_dataloader(
                self,
                *,
                is_validation: bool = False,
                num_workers: int = 0,
                persistent_workers: bool = False,
                shared_epoch: Any = None,
                shared_step: Any = None,
                seed: Optional[int] = None,
            ):
                if is_validation:
                    return None
                if seed is not None:
                    self.train_dataset.set_seed(seed)
                return DataLoader(self.train_dataset, batch_size=1, shuffle=True, collate_fn=lambda xs: xs[0])

            def to_batch(self, raw_batch: dict[str, Any], *, subset_timestep_offsets=None) -> Batch:
                te = raw_batch["text_encoder_outputs_list"]
                return Batch(
                    latents=raw_batch["latents"],
                    text_embeds=te[0],
                    text_mask=te[1],
                    image_keys=raw_batch["image_keys"],
                    captions=raw_batch["captions"],
                    raw_batch=raw_batch,
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            strategies = StrategyBundle(
                tokenize_strategy=_TinyTokenizeStrategy(),
                text_encoding_strategy=_TinyTextEncodingStrategy(),
            )

            # 3a) 完整运行 2 轮（每轮 5 批，grad_accum=2 -> 每轮 3 步，共 6 步）记录样本顺序
            full_order: list[str] = []
            orig_fetch = TrainingObserver.on_batch_fetched

            def _record_fetch(target_list):
                def _fn(self_obs, raw_batch, *, global_step):
                    target_list.extend(raw_batch["image_keys"])
                    return orig_fetch(self_obs, raw_batch, global_step=global_step)
                return _fn

            cfg_full = TrainConfig(
                arch="krea2",
                output_dir=str(root / "full"),
                output_name="res_test",
                seed=1234,
                mixed_precision="no",
                max_train_epochs=2,
                gradient_accumulation_steps=2,
                save_every_n_steps=2,
                save_state=True,
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )
            with patch.object(TrainingObserver, "on_batch_fetched", _record_fetch(full_order)):
                run_training(
                    cfg_full,
                    plugin=_TinyKrea2Plugin(),
                    data_provider=_SeededDataProvider(5),
                    strategies=strategies,
                    dit=_make_tiny_dit(),
                )
            self.assertEqual(len(full_order), 10)
            step2_state = root / "full" / "res_test-step00000002-state"
            st2 = json.loads((step2_state / "train_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st2["data_seed"], 1234)
            self.assertEqual(st2["batches_in_epoch"], 4)
            self.assertFalse(st2["epoch_completed"])

            # 3b) 故意用不同 cfg.seed=9999 从 step2_state 续训：应复用 data_seed=1234，剩余 6 批样本顺序与完整运行后 6 批完全一致
            resumed_order: list[str] = []
            cfg_resume_mid = TrainConfig(
                arch="krea2",
                output_dir=str(root / "resume_mid"),
                output_name="res_mid",
                seed=9999,
                resume=str(step2_state),
                mixed_precision="no",
                max_train_epochs=2,
                gradient_accumulation_steps=2,
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )
            with patch.object(TrainingObserver, "on_batch_fetched", _record_fetch(resumed_order)):
                res_mid = run_training(
                    cfg_resume_mid,
                    plugin=_TinyKrea2Plugin(),
                    data_provider=_SeededDataProvider(5),
                    strategies=strategies,
                    dit=_make_tiny_dit(),
                )
            self.assertEqual(res_mid.global_step, 6)
            self.assertEqual(resumed_order, full_order[4:])

            # 3c) 轮末步断点（save_every_n_steps == steps_per_epoch == 3）：
            # 确认 train_state.json 标记 epoch_completed=True，且模拟旧断点（epoch_completed=False, step_in_epoch=3, 无 data_seed）
            # 恢复时也不会空跑 epoch 1 或重复触发 on_epoch_end(epoch=1)
            cfg_boundary = TrainConfig(
                arch="krea2",
                output_dir=str(root / "boundary"),
                output_name="bnd",
                seed=1234,
                mixed_precision="no",
                max_train_epochs=2,
                gradient_accumulation_steps=2,
                save_every_n_steps=3,
                save_state=True,
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )
            run_training(
                cfg_boundary,
                plugin=_TinyKrea2Plugin(),
                data_provider=_SeededDataProvider(5),
                strategies=strategies,
                dit=_make_tiny_dit(),
            )
            step3_state = root / "boundary" / "bnd-step00000003-state"
            st3 = json.loads((step3_state / "train_state.json").read_text(encoding="utf-8"))
            self.assertTrue(st3["epoch_completed"])
            self.assertEqual(st3["batches_in_epoch"], 5)

            # 篡改为旧格式断点（epoch_completed=False, step_in_epoch=3，缺少 data_seed 与 batches_in_epoch）
            legacy_payload = {"global_step": 3, "epoch": 1, "step_in_epoch": 3, "epoch_completed": False}
            (step3_state / "train_state.json").write_text(json.dumps(legacy_payload), encoding="utf-8")

            epoch_end_calls: list[int] = []
            orig_epoch_end = TrainingObserver.on_epoch_end

            def _spy_epoch_end(self_obs, *, epoch, global_step):
                epoch_end_calls.append(epoch)
                return orig_epoch_end(self_obs, epoch=epoch, global_step=global_step)

            cfg_legacy_resume = TrainConfig(
                arch="krea2",
                output_dir=str(root / "resume_legacy"),
                output_name="res_leg",
                seed=1234,
                resume=str(step3_state),
                mixed_precision="no",
                max_train_epochs=2,
                gradient_accumulation_steps=2,
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )
            with (
                patch.object(TrainingObserver, "on_epoch_end", _spy_epoch_end),
                self.assertLogs("amecore.loop", level="WARNING") as warn_cm,
            ):
                res_leg = run_training(
                    cfg_legacy_resume,
                    plugin=_TinyKrea2Plugin(),
                    data_provider=_SeededDataProvider(5),
                    strategies=strategies,
                    dit=_make_tiny_dit(),
                )
            self.assertTrue(any("sampling seed" in m for m in warn_cm.output), warn_cm.output)
            self.assertEqual(res_leg.global_step, 6)
            self.assertEqual(epoch_end_calls, [2], "轮末步恢复后只应运行并结束第 2 轮，不得重复触发第 1 轮 on_epoch_end")

            # 3d) 按 max_train_steps 在轮中结束（4 步 = 第 1 轮 5 批 + 第 2 轮 2 批）：最终 state 应标 epoch_completed=False，
            # 调大 max_train_steps=6 续训时应精确补齐第 2 轮剩余 3 批
            cfg_mid_end = TrainConfig(
                arch="krea2",
                output_dir=str(root / "mid_end"),
                output_name="mid_end",
                seed=1234,
                mixed_precision="no",
                max_train_steps=4,
                gradient_accumulation_steps=2,
                save_state_on_train_end=True,
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )
            run_training(
                cfg_mid_end,
                plugin=_TinyKrea2Plugin(),
                data_provider=_SeededDataProvider(5),
                strategies=strategies,
                dit=_make_tiny_dit(),
            )
            end_state = root / "mid_end" / "mid_end-state"
            st_end = json.loads((end_state / "train_state.json").read_text(encoding="utf-8"))
            self.assertFalse(st_end["epoch_completed"])
            self.assertEqual(st_end["batches_in_epoch"], 2)

            extended_order: list[str] = []
            cfg_extend = TrainConfig(
                arch="krea2",
                output_dir=str(root / "mid_extend"),
                output_name="mid_ext",
                seed=1234,
                resume=str(end_state),
                mixed_precision="no",
                max_train_steps=6,
                gradient_accumulation_steps=2,
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
                cache_latents=True,
                cache_latents_to_disk=False,
                cache_text_encoder_outputs=True,
                cache_text_encoder_outputs_to_disk=False,
                run_control=False,
                log_with="",
                max_data_loader_n_workers=0,
            )
            with patch.object(TrainingObserver, "on_batch_fetched", _record_fetch(extended_order)):
                res_ext = run_training(
                    cfg_extend,
                    plugin=_TinyKrea2Plugin(),
                    data_provider=_SeededDataProvider(5),
                    strategies=strategies,
                    dit=_make_tiny_dit(),
                )
            self.assertEqual(res_ext.global_step, 6)
            self.assertEqual(extended_order, full_order[7:])


if __name__ == "__main__":
    unittest.main()
