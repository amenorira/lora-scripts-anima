"""原生 LoRA（含 live.py 预览契约）、LyCORIS、AssistantAdapter 与优化器/调度器测试。"""
from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import safetensors
import torch
import torch.nn as nn

from amecore.config import TrainConfig
from amecore.models.krea2.mmdit import SingleMMDiTConfig, SingleStreamDiT
from amecore.models.krea2.plugin import Krea2ModelPlugin
from amecore.network.assistant import AssistantAdapter
from amecore.network.loader import create_network
from amecore.network.lora import LoRANetwork
from amecore.network.optimizers import (
    DummyScheduler,
    build_lr_scheduler,
    build_optimizer_and_scheduler,
    is_paired_optimizer,
    prepare_paired_lora_params,
)
from backend.training.preview.live import LiveTrainingWeight, training_owner
from backend.training.preview.lora import parse_training_adapter


def _make_tiny_dit(layers: int = 2) -> SingleStreamDiT:
    cfg = SingleMMDiTConfig(
        features=32,
        tdim=16,
        txtdim=32,
        heads=2,
        multiplier=1,
        layers=layers,
        patch=1,
        channels=4,
        kvheads=1,
        txtlayers=2,
        txtheads=2,
        txtkvheads=1,
    )
    torch.manual_seed(101)
    return SingleStreamDiT(cfg, attn_mode="torch", split_attn=False, seq_align=0)


def _tiny_dit_inputs(batch: int = 1, device: torch.device = torch.device("cpu"), dtype: torch.dtype = torch.float32):
    torch.manual_seed(202)
    return (
        torch.randn(batch, 4, 4, device=device, dtype=dtype),
        torch.randn(batch, 3, 2, 32, device=device, dtype=dtype),
        torch.full((batch,), 0.5, device=device, dtype=torch.float32),
        torch.zeros(batch, 7, 3, device=device, dtype=torch.float32),
        torch.ones(batch, 7, device=device, dtype=torch.bool),
    )


class TestNativeLoRAAndLivePreview(unittest.TestCase):
    """验证原生 LoRA 过滤、live.py 无合并实时预览契约、dim_from_weights 与双哈希落盘。"""

    def test_org_forward_and_live_preview_contract(self) -> None:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 12))
        model.requires_grad_(False)
        net = LoRANetwork(model, lora_dim=4, alpha=2.0, multiplier=0.75)
        net.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
        # 给 lora_up 非零权重以验证实际等效合并数值
        with torch.no_grad():
            for lora in net.unet_loras:
                lora.lora_up.weight.uniform_(-0.2, 0.2)
        net.eval()

        x = torch.randn(3, 16)
        for linear in (model[0], model[2]):
            owner = training_owner(linear)
            self.assertIsNotNone(owner)
            self.assertTrue(callable(owner.org_forward))
            # state_dict 严格只含 lora_down.weight / lora_up.weight / alpha
            self.assertEqual(set(owner.state_dict().keys()), {"lora_down.weight", "lora_up.weight", "alpha"})

            live = LiveTrainingWeight(linear, owner, torch.device("cpu"), parse_training_adapter)
            self.assertTrue(live.enabled)
            merged_w, merged_b = live.merged(linear.weight.detach().float(), linear.bias.detach().float())
            inp = x if linear is model[0] else torch.randn(3, 24)
            actual = linear(inp)
            expected = torch.nn.functional.linear(inp, merged_w, merged_b)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

        net.restore()
        self.assertIsNone(training_owner(model[0]))

    def test_include_and_exclude_patterns_semantics(self) -> None:
        dit = _make_tiny_dit(layers=2)
        net = LoRANetwork(
            dit,
            lora_dim=2,
            alpha=2.0,
            include_patterns=[r"blocks\..*"],
            exclude_patterns=[r".*\.mlp\..*"],
        )
        names = {m.lora_name for m in net.unet_loras}
        self.assertTrue(names)
        self.assertTrue(all("blocks_" in n for n in names))
        self.assertFalse(any("_mlp_" in n for n in names))

    def test_save_reload_hashes_and_dim_from_weights_forwarding(self) -> None:
        dit = _make_tiny_dit(layers=2)
        dit.requires_grad_(False)
        plugin = Krea2ModelPlugin()
        cfg = TrainConfig(
            arch="krea2",
            network_module="amecore.lora_krea2",
            network_dim=4,
            network_alpha=2.0,
            krea_target_mode="attention",
        )
        net, _ = create_network(cfg, plugin, dit)
        with torch.no_grad():
            for lora in net.unet_loras:
                lora.lora_up.weight.normal_(0.0, 0.05)

        net.eval()
        inputs = _tiny_dit_inputs()
        with torch.no_grad():
            expected = dit(*inputs)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "native.safetensors"
            net.save_weights(ckpt, dtype=torch.float32, metadata={"ss_output_name": "native_test"})
            with safetensors.safe_open(str(ckpt), framework="pt") as f:
                meta = f.metadata() or {}
            self.assertIn("sshs_model_hash", meta)
            self.assertIn("sshs_legacy_hash", meta)
            self.assertEqual(len(meta["sshs_model_hash"]), 64)
            self.assertEqual(len(meta["sshs_legacy_hash"]), 8)

            # dim_from_weights=True 透传 dropout / rank_dropout / module_dropout / loraplus
            dit2 = _make_tiny_dit(layers=2)
            dit2.requires_grad_(False)
            cfg2 = TrainConfig(
                arch="krea2",
                network_module="amecore.lora_krea2",
                network_weights=str(ckpt),
                dim_from_weights=True,
                network_dropout=0.15,
                network_args=["rank_dropout=0.1", "module_dropout=0.05", "loraplus_lr_ratio=3.0"],
            )
            net2, _ = create_network(cfg2, plugin, dit2)
            self.assertEqual(len(net2.unet_loras), len(net.unet_loras))
            self.assertAlmostEqual(net2.unet_loras[0].dropout, 0.15)
            self.assertAlmostEqual(net2.unet_loras[0].rank_dropout, 0.1)
            self.assertAlmostEqual(net2.unet_loras[0].module_dropout, 0.05)
            groups, _ = net2.prepare_optimizer_params(unet_lr=1e-4)
            self.assertEqual(len(groups), 2)
            self.assertAlmostEqual(groups[0]["lr"], 1e-4, places=10)
            self.assertAlmostEqual(groups[1]["lr"], 3e-4, places=10)

            net2.eval()
            with torch.no_grad():
                actual = dit2(*inputs)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_load_weights_syncs_scale_when_alpha_differs_from_config(self) -> None:
        torch.manual_seed(303)
        base_ref = nn.Sequential(nn.Linear(16, 24))
        base_ref.requires_grad_(False)
        ref_net = LoRANetwork(base_ref, lora_dim=4, alpha=8.0)
        ref_net.apply_to(None, base_ref, apply_text_encoder=False, apply_unet=True)
        with torch.no_grad():
            ref_net.unet_loras[0].lora_up.weight.normal_(0.0, 0.1)
        ref_net.eval()

        x = torch.randn(2, 16)
        with torch.no_grad():
            expected = base_ref(x)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "alpha8.safetensors"
            resaved = Path(tmp) / "resaved.safetensors"
            ref_net.save_weights(ckpt, dtype=torch.float32)

            # 配置使用不同 network_alpha=1.0 (scale=0.25)，通过 load_weights 加载 alpha=8.0 权重
            base_loaded = nn.Sequential(nn.Linear(16, 24))
            base_loaded.load_state_dict(base_ref.state_dict())
            base_loaded.requires_grad_(False)
            loaded_net = LoRANetwork(base_loaded, lora_dim=4, alpha=1.0)
            loaded_net.apply_to(None, base_loaded, apply_text_encoder=False, apply_unet=True)
            self.assertAlmostEqual(loaded_net.unet_loras[0].scale, 0.25)

            loaded_net.load_weights(ckpt)
            self.assertAlmostEqual(float(loaded_net.unet_loras[0].alpha.item()), 8.0)
            self.assertAlmostEqual(loaded_net.unet_loras[0].scale, 2.0)
            loaded_net.eval()
            with torch.no_grad():
                torch.testing.assert_close(base_loaded(x), expected, atol=1e-5, rtol=1e-5)

            loaded_net.save_weights(resaved, dtype=torch.float32)
            resaved_sd = safetensors.torch.load_file(str(resaved))
            self.assertAlmostEqual(float(resaved_sd[f"{loaded_net.unet_loras[0].lora_name}.alpha"].item()), 8.0)

            # 直接 load_state_dict（如断点恢复）同样自动同步 lora.scale
            base_sd = nn.Sequential(nn.Linear(16, 24))
            base_sd.load_state_dict(base_ref.state_dict())
            base_sd.requires_grad_(False)
            sd_net = LoRANetwork(base_sd, lora_dim=4, alpha=1.0)
            sd_net.apply_to(None, base_sd, apply_text_encoder=False, apply_unet=True)
            sd_net.load_state_dict(resaved_sd, strict=True)
            self.assertAlmostEqual(sd_net.unet_loras[0].scale, 2.0)
            sd_net.eval()
            with torch.no_grad():
                torch.testing.assert_close(base_sd(x), expected, atol=1e-5, rtol=1e-5)


class TestLycorisAndAssistant(unittest.TestCase):
    """验证 lycoris.kohya（LoCon/LoHa/LoKr + bypass_mode + dim_from_weights）与 AssistantAdapter。"""

    def test_lycoris_locon_loha_lokr_forward_backward_and_reload(self) -> None:
        plugin = Krea2ModelPlugin()
        inputs = _tiny_dit_inputs()
        cases = [
            ("lora", ["algo=lora", "loraplus_lr_ratio=2.0"], False),
            ("loha", ["algo=loha", "rs_lora=true"], False),
            ("lokr", ["algo=lokr", "factor=4", "bypass_mode=true"], True),
        ]
        for algo, net_args, quantized in cases:
            with self.subTest(algo=algo):
                dit = _make_tiny_dit(layers=2)
                dit.requires_grad_(False)
                cfg = TrainConfig(
                    arch="krea2",
                    network_module="lycoris.kohya",
                    network_dim=2,
                    network_alpha=2.0,
                    krea_target_mode="blocks",
                    network_args=net_args,
                    lycoris_kernel_backend="torch",
                )
                net, recorded = create_network(cfg, plugin, dit, is_quantized=quantized)
                self.assertEqual(recorded["algo"], algo)
                self.assertEqual(len(net.unet_loras), 16)  # 2 layers * 8 projections
                if quantized:
                    self.assertTrue(all(m.bypass_mode for m in net.unet_loras))

                params, _ = net.prepare_optimizer_params(unet_lr=1e-3)
                if algo == "lora":
                    self.assertEqual([g["lr"] for g in params], [1e-3, 2e-3])
                opt = torch.optim.AdamW(params, lr=1e-3)
                opt.zero_grad(set_to_none=True)
                out = dit(*inputs)
                loss = out.float().square().mean()
                loss.backward()
                grads = [p.grad for p in net.parameters() if p.grad is not None]
                self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
                opt.step()

                net.eval()
                with torch.no_grad():
                    expected = dit(*inputs)
                with tempfile.TemporaryDirectory() as tmp:
                    ckpt = Path(tmp) / f"{algo}.safetensors"
                    net.save_weights(str(ckpt), torch.float32, {"ss_output_name": algo})
                    dit_r = _make_tiny_dit(layers=2)
                    dit_r.requires_grad_(False)
                    cfg_r = TrainConfig(
                        arch="krea2",
                        network_module="lycoris.kohya",
                        network_weights=str(ckpt),
                        dim_from_weights=True,
                        network_args=net_args,
                        lycoris_kernel_backend="torch",
                    )
                    net_r, _ = create_network(cfg_r, plugin, dit_r, is_quantized=quantized)
                    if quantized:
                        self.assertTrue(all(m.bypass_mode for m in net_r.unet_loras))
                    net_r.eval()
                    with torch.no_grad():
                        actual = dit_r(*inputs)
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_assistant_adapter_sample_only_and_train_only_invert(self) -> None:
        torch.manual_seed(7)
        base = nn.Sequential(nn.Linear(8, 8))
        base.requires_grad_(False)
        x = torch.randn(2, 8)
        with torch.no_grad():
            y_base = base(x)

        # 生成一个有明显偏移的辅助 LoRA 权重文件
        donor = nn.Sequential(nn.Linear(8, 8))
        donor.load_state_dict(base.state_dict())
        src_net = LoRANetwork(donor, lora_dim=2, alpha=2.0)
        src_net.apply_to(None, donor, apply_text_encoder=False, apply_unet=True)
        with torch.no_grad():
            src_net.unet_loras[0].lora_down.weight.fill_(0.5)
            src_net.unet_loras[0].lora_up.weight.fill_(0.5)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "assist.safetensors"
            src_net.save_weights(path, dtype=torch.float32)

            # sample_only：训练态关闭，采样态开启
            assist = AssistantAdapter(base, path, mode="sample_only", multiplier=1.0)
            self.assertFalse(assist.enabled)
            with torch.no_grad():
                torch.testing.assert_close(base(x), y_base)
            with assist.for_sampling():
                self.assertTrue(assist.enabled)
                with torch.no_grad():
                    y_sample = base(x)
                delta = y_sample - y_base
                self.assertGreater(delta.abs().mean().item(), 0.1)
            self.assertFalse(assist.enabled)
            assist.detach()

            # train_only + invert=True：训练态符号取反，采样态关闭
            assist_inv = AssistantAdapter(base, path, mode="train_only", multiplier=1.0, invert=True)
            self.assertTrue(assist_inv.enabled)
            with torch.no_grad():
                y_train_inv = base(x)
            torch.testing.assert_close(y_train_inv - y_base, -delta, atol=1e-5, rtol=1e-5)
            with assist_inv.for_sampling():
                self.assertFalse(assist_inv.enabled)
                with torch.no_grad():
                    torch.testing.assert_close(base(x), y_base)
            assist_inv.detach()
            with torch.no_grad():
                torch.testing.assert_close(base(x), y_base)


class TestOptimizersAndSchedulers(unittest.TestCase):
    """验证成对优化器分组、Automagic fused 冲突校验、ScheduleFree 识别与全套 LR 调度器。"""

    def test_paired_optimizer_grouping_and_rejections(self) -> None:
        self.assertTrue(is_paired_optimizer("vendor.lora_muon.lora_muon.LoRA_Muon"))
        self.assertTrue(is_paired_optimizer("pytorch_optimizer.LoRARite"))

        model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 16))
        net = LoRANetwork(model, lora_dim=4, alpha=4.0)
        net.apply_to(None, model, apply_text_encoder=False, apply_unet=True)
        groups, descs = net.prepare_optimizer_params(unet_lr=1e-4)

        paired_groups, paired_descs = prepare_paired_lora_params(
            net, groups, descs, optimizer_type="vendor.lora_muon.lora_muon.LoRA_Muon"
        )
        self.assertEqual(len(paired_groups), 1)
        params = paired_groups[0]["params"]
        self.assertEqual(len(params), 4)
        # 严格交错 [down_0, up_0, down_1, up_1]
        self.assertEqual(params[0].shape, (4, 16))
        self.assertEqual(params[1].shape, (16, 4))

        # LoRA+ 拆组必须被拒绝
        net.set_loraplus_lr_ratio(2.0)
        split_groups, split_descs = net.prepare_optimizer_params(unet_lr=1e-4)
        with self.assertRaises(ValueError):
            prepare_paired_lora_params(net, split_groups, split_descs, optimizer_type="pytorch_optimizer.LoRARite")

    def test_automagic_fused_conflict_and_schedulers(self) -> None:
        model = nn.Sequential(nn.Linear(8, 8))
        net = LoRANetwork(model, lora_dim=2, alpha=2.0)
        net.apply_to(None, model, apply_text_encoder=False, apply_unet=True)

        # Automagic fused + gradient_accumulation_steps > 1 冲突必须抛出 ValueError
        bad_cfg = TrainConfig(
            optimizer_type="vendor.automagic_optimizer.integration.Automagic5",
            optimizer_args=["fused=true"],
            gradient_accumulation_steps=2,
            max_grad_norm=0.0,
        )
        with self.assertRaises(ValueError):
            build_optimizer_and_scheduler(bad_cfg, net, total_steps=10)

        # 合法 Automagic5（非 fused）自动启用 DummyScheduler
        ok_auto = TrainConfig(
            optimizer_type="vendor.automagic_optimizer.integration.Automagic5",
            learning_rate=1e-4,
        )
        auto_bundle = build_optimizer_and_scheduler(ok_auto, net, total_steps=10)
        self.assertTrue(auto_bundle.uses_internal_scheduler)
        self.assertIsInstance(auto_bundle.lr_scheduler, DummyScheduler)

        # 各种外部 LR 调度器（含 warmup_stable_decay / rex / cosine_with_min_lr）
        for sched_name, extra in (
            ("constant", {}),
            ("cosine", {"lr_warmup_steps": 2}),
            ("cosine_with_min_lr", {"lr_warmup_steps": 2, "lr_scheduler_min_lr_ratio": 0.1}),
            ("warmup_stable_decay", {"lr_warmup_steps": 2, "lr_decay_steps": 4, "lr_scheduler_min_lr_ratio": 0.1}),
            ("rex", {"lr_warmup_steps": 2, "lr_scheduler_min_lr_ratio": 0.1}),
        ):
            with self.subTest(scheduler=sched_name):
                cfg = TrainConfig(optimizer_type="AdamW", learning_rate=1e-3, lr_scheduler=sched_name, **extra)
                bundle = build_optimizer_and_scheduler(cfg, net, total_steps=10)
                self.assertFalse(bundle.uses_internal_scheduler)
                lrs = []
                for _ in range(10):
                    bundle.optimizer.step()
                    bundle.lr_scheduler.step()
                    lrs.append(bundle.lr_scheduler.get_last_lr()[0])
                self.assertTrue(all(lr >= 0.0 for lr in lrs))
                if sched_name in ("cosine_with_min_lr", "warmup_stable_decay", "rex"):
                    self.assertLessEqual(lrs[-1], 1e-3 + 1e-8)

        # ScheduleFree 识别
        try:
            import schedulefree  # noqa: F401
        except ImportError:
            return
        sf_cfg = TrainConfig(optimizer_type="AdamWScheduleFree", learning_rate=1e-3)
        sf_bundle = build_optimizer_and_scheduler(sf_cfg, net, total_steps=10)
        self.assertTrue(sf_bundle.uses_internal_scheduler)
        self.assertIsInstance(sf_bundle.lr_scheduler, DummyScheduler)
        sf_bundle.eval_fn()
        sf_bundle.train_fn()

    def test_rex_lr_warmup_first_step_and_multigroup_loraplus(self) -> None:
        from amecore.network.optimizers import RexLR

        p_down = nn.Parameter(torch.zeros(2, 2))
        p_up = nn.Parameter(torch.zeros(2, 2))
        opt = torch.optim.SGD([{"params": [p_down], "lr": 1e-4}, {"params": [p_up], "lr": 4e-4}])
        sched = RexLR(opt, max_lr=4e-4, min_lr=4e-5, num_steps=12, num_warmup_steps=4)

        # last_epoch=0 首步必须从各自 min_lr 比例起跳，不触发负取模跳高
        history = [list(sched.get_last_lr())]
        for _ in range(12):
            opt.step()
            sched.step()
            history.append(list(sched.get_last_lr()))

        # Warmup 阶段（epoch 0..4）：按各组自身 base_lr 线性单调递增到 [1e-4, 4e-4]，down 组绝不超调
        expected_warmup = [
            (1e-5, 4e-5),
            (3.25e-5, 1.3e-4),
            (5.5e-5, 2.2e-4),
            (7.75e-5, 3.1e-4),
            (1e-4, 4e-4),
        ]
        for step, (exp_d, exp_u) in enumerate(expected_warmup):
            self.assertAlmostEqual(history[step][0], exp_d, places=10)
            self.assertAlmostEqual(history[step][1], exp_u, places=10)

        # 全程保持 1:4 参数组比例，warmup 单调上升、decay 单调下降并收敛到各自 min_lr
        for d_lr, u_lr in history:
            self.assertLessEqual(d_lr, 1e-4 + 1e-12)
            self.assertAlmostEqual(u_lr / d_lr, 4.0, places=7)
        for i in range(4):
            self.assertLess(history[i][0], history[i + 1][0])
        for i in range(4, 12):
            self.assertGreater(history[i][0], history[i + 1][0])
        self.assertAlmostEqual(history[12][0], 1e-5, places=10)
        self.assertAlmostEqual(history[12][1], 4e-5, places=10)

        # 边界：num_warmup_steps=1
        opt1 = torch.optim.SGD([{"params": [p_down], "lr": 1e-4}, {"params": [p_up], "lr": 4e-4}])
        sched1 = RexLR(opt1, max_lr=4e-4, min_lr=4e-5, num_steps=6, num_warmup_steps=1)
        self.assertAlmostEqual(sched1.get_last_lr()[0], 1e-5, places=10)
        self.assertAlmostEqual(sched1.get_last_lr()[1], 4e-5, places=10)
        opt1.step()
        sched1.step()
        self.assertAlmostEqual(sched1.get_last_lr()[0], 1e-4, places=10)
        self.assertAlmostEqual(sched1.get_last_lr()[1], 4e-4, places=10)

    def test_ddp_scheduler_scales_int_steps_and_preserves_ratio_steps(self) -> None:
        from amecore.network.optimizers import RexLR, _resolve_step_count

        # 单元测试 _resolve_step_count：整数步乘以 num_processes，(0, 1) 比例仅基于已缩放 total_steps
        self.assertEqual(_resolve_step_count(10, 200, num_processes=2), 20)
        self.assertEqual(_resolve_step_count(0.1, 200, num_processes=2), 20)
        self.assertEqual(_resolve_step_count(20, 200, num_processes=2), 40)
        self.assertEqual(_resolve_step_count(0.2, 200, num_processes=2), 40)

        p = nn.Parameter(torch.zeros(2, 2))

        # RexLR 直观暴露 num_steps / num_warmup_steps
        opt_int = torch.optim.SGD([p], lr=1e-3)
        sched_int = build_lr_scheduler(
            TrainConfig(lr_scheduler="rex", lr_warmup_steps=10),
            opt_int,
            total_steps=100,
            num_processes=2,
        )
        self.assertIsInstance(sched_int, RexLR)
        self.assertEqual(sched_int.num_steps, 200)
        self.assertEqual(sched_int.num_warmup_steps, 20)

        opt_ratio = torch.optim.SGD([p], lr=1e-3)
        sched_ratio = build_lr_scheduler(
            TrainConfig(lr_scheduler="rex", lr_warmup_steps=0.1),
            opt_ratio,
            total_steps=100,
            num_processes=2,
        )
        self.assertEqual(sched_ratio.num_steps, 200)
        self.assertEqual(sched_ratio.num_warmup_steps, 20)

        # warmup_stable_decay：整数与比例在 num_processes=2 下应产生完全相同的全周期曲线
        def collect_wsd(warmup, decay):
            opt_w = torch.optim.SGD([p], lr=1e-3)
            sched_w = build_lr_scheduler(
                TrainConfig(
                    lr_scheduler="warmup_stable_decay",
                    lr_warmup_steps=warmup,
                    lr_decay_steps=decay,
                    lr_scheduler_min_lr_ratio=0.1,
                ),
                opt_w,
                total_steps=20,
                num_processes=2,
            )
            vals = [sched_w.get_last_lr()[0]]
            for _ in range(40):
                opt_w.step()
                sched_w.step()
                vals.append(sched_w.get_last_lr()[0])
            return vals

        int_curve = collect_wsd(4, 6)  # scaled: warmup=8, decay=12, total=40
        ratio_curve = collect_wsd(0.2, 0.3)  # 0.2*40=8, 0.3*40=12
        for a, b in zip(int_curve, ratio_curve):
            self.assertAlmostEqual(a, b, places=10)
        # 确认第 8 步到达峰值，第 28 步（warmup 8 + stable 20）后才开始下降
        self.assertAlmostEqual(int_curve[8], 1e-3, places=10)
        self.assertAlmostEqual(int_curve[28], 1e-3, places=10)
        self.assertLess(int_curve[29], 1e-3)

    def test_merge_base_weights_aliases_multipliers_and_quant_guard(self) -> None:
        from amecore.network.loader import merge_base_weights

        base_dit = _make_tiny_dit(layers=1)
        w_wq_before = base_dit.blocks[0].attn.wq.weight.detach().clone()
        w_wk_before = base_dit.blocks[0].attn.wk.weight.detach().clone()
        dim_out, dim_in = w_wq_before.shape
        wk_out, wk_in = w_wk_before.shape
        down1 = torch.full((2, dim_in), 0.25)
        up1 = torch.full((dim_out, 2), 0.5)
        down2 = torch.full((4, wk_in), 0.1)
        up2 = torch.full((wk_out, 4), 0.2)

        with tempfile.TemporaryDirectory() as tmp:
            lora_std = Path(tmp) / "std.safetensors"
            lora_diffusers = Path(tmp) / "diffusers.safetensors"
            lora_bad = Path(tmp) / "bad.safetensors"
            safetensors.torch.save_file(
                {
                    "lora_unet_blocks_0_attn_wq.lora_down.weight": down1,
                    "lora_unet_blocks_0_attn_wq.lora_up.weight": up1,
                    "lora_unet_blocks_0_attn_wq.alpha": torch.tensor(4.0),  # scale = 4 / 2 = 2.0
                },
                str(lora_std),
            )
            safetensors.torch.save_file(
                {
                    "diffusion_model.blocks.0.attn.wk.lora_A.weight": down2,
                    "diffusion_model.blocks.0.attn.wk.lora_B.weight": up2,  # no alpha -> scale = 1.0
                },
                str(lora_diffusers),
            )
            safetensors.torch.save_file(
                {
                    "lora_unet_nonexistent_layer.lora_down.weight": down1,
                    "lora_unet_nonexistent_layer.lora_up.weight": up1,
                },
                str(lora_bad),
            )

            # multiplier=0.0 跳过不合并
            self.assertEqual(merge_base_weights(base_dit, [lora_std], [0.0]), 0)
            torch.testing.assert_close(base_dit.blocks[0].attn.wq.weight, w_wq_before)

            merged = merge_base_weights(base_dit, [lora_std, lora_diffusers], [0.5, 2.0])
            self.assertEqual(merged, 2)
            torch.testing.assert_close(
                base_dit.blocks[0].attn.wq.weight,
                w_wq_before + (up1 @ down1) * (0.5 * 2.0),
            )
            torch.testing.assert_close(
                base_dit.blocks[0].attn.wk.weight,
                w_wk_before + (up2 @ down2) * (2.0 * 1.0),
            )

            # 零匹配文件应抛 ValueError
            with self.assertRaises(ValueError):
                merge_base_weights(base_dit, [lora_bad])

            # 量化基座应拒绝合并
            base_dit.is_fp8_scaled = True
            with self.assertRaisesRegex(ValueError, "quantized|量化"):
                merge_base_weights(base_dit, [lora_std])

    def test_module_dropout_uses_cpu_rng_without_gpu_sync(self) -> None:
        from unittest.mock import patch
        from amecore.network.lora import LoRAModule

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        org = nn.Linear(8, 8).to(device)
        mod = LoRAModule("lora_unet_test", org, lora_dim=2, alpha=2.0, module_dropout=0.5).to(device)
        mod.apply_to()
        mod.train()

        rand_calls: list[dict[str, object]] = []
        real_rand = torch.rand

        def spy_rand(*args, **kwargs):
            rand_calls.append(dict(kwargs))
            out = real_rand(*args, **kwargs)
            self.assertEqual(out.device.type, "cpu")
            return out

        x = torch.randn(2, 8, device=device)
        with patch("amecore.network.lora.torch.rand", side_effect=spy_rand):
            _ = org(x)

        self.assertEqual(len(rand_calls), 1)
        self.assertNotIn("device", rand_calls[0])

    def test_adafactor_relative_step_default_and_scheduler_state_roundtrip(self) -> None:
        from accelerate import Accelerator
        from accelerate.state import AcceleratorState, GradientState, PartialState
        import transformers

        def _reset_accel_state() -> None:
            AcceleratorState._reset_state(reset_partial_state=True)
            GradientState._reset_state()
            PartialState._reset_state()

        _reset_accel_state()
        self.addCleanup(_reset_accel_state)

        dit = _make_tiny_dit(layers=1)
        cfg_net = TrainConfig(
            arch="krea2",
            network_module="amecore.lora_krea2",
            network_dim=2,
            network_alpha=2.0,
            krea_target_mode="attention",
        )
        net, _ = create_network(cfg_net, Krea2ModelPlugin(), dit)

        # 1) 缺省 optimizer_args 时默认 relative_step=True，构造不崩溃，
        #    生成 AdafactorSchedule 且 uses_internal_scheduler=False
        cfg_default = TrainConfig(optimizer_type="AdaFactor", learning_rate=1e-3, lr_scheduler="constant")
        bundle = build_optimizer_and_scheduler(cfg_default, net, total_steps=10)
        self.assertIsInstance(bundle.lr_scheduler, transformers.optimization.AdafactorSchedule)
        self.assertFalse(bundle.uses_internal_scheduler)
        self.assertTrue(bundle.optimizer.defaults.get("relative_step"))
        self.assertIsNone(bundle.optimizer.defaults.get("lr"))

        # 经 Accelerator().prepare 包装后，save_state 必须落盘 scheduler.bin 并可恢复状态
        acc = Accelerator(mixed_precision="no")
        p_net, p_opt, p_sched = acc.prepare(net, bundle.optimizer, bundle.lr_scheduler)
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "adafactor-state"
            p_opt.step()
            p_sched.step()
            p_opt.step()
            p_sched.step()
            saved_last_epoch = p_sched.scheduler.last_epoch
            self.assertGreater(saved_last_epoch, 0)
            acc.save_state(str(state_dir))
            self.assertTrue((state_dir / "scheduler.bin").is_file(), list(state_dir.iterdir()))

            # 用全新 Accelerator + scheduler 实例恢复，校验 scheduler.bin 生效
            bundle_restore = build_optimizer_and_scheduler(cfg_default, net, total_steps=10)
            acc_restore = Accelerator(mixed_precision="no")
            _, _, r_sched = acc_restore.prepare(net, bundle_restore.optimizer, bundle_restore.lr_scheduler)
            self.assertEqual(r_sched.scheduler.last_epoch, 0)
            acc_restore.load_state(str(state_dir))
            self.assertEqual(r_sched.scheduler.last_epoch, saved_last_epoch)
        del p_net, p_opt, p_sched

        # 2) warmup_init=True（无论是否显式传 relative_step=False）强制 relative_step=True，不崩溃
        for opt_args in (["warmup_init=True"], ["relative_step=False", "warmup_init=True"]):
            with self.subTest(optimizer_args=opt_args):
                cfg_warmup = TrainConfig(
                    optimizer_type="AdaFactor",
                    learning_rate=1e-3,
                    optimizer_args=opt_args,
                )
                bundle_w = build_optimizer_and_scheduler(cfg_warmup, net, total_steps=10)
                self.assertTrue(bundle_w.optimizer.defaults.get("relative_step"))
                self.assertTrue(bundle_w.optimizer.defaults.get("warmup_init"))
                self.assertIsNone(bundle_w.optimizer.defaults.get("lr"))
                self.assertIsInstance(bundle_w.lr_scheduler, transformers.optimization.AdafactorSchedule)
                self.assertFalse(bundle_w.uses_internal_scheduler)

        # 3) 显式 relative_step=False（无 warmup_init）走手动 LR 与外部 cosine 调度
        cfg_manual = TrainConfig(
            optimizer_type="AdaFactor",
            learning_rate=1e-4,
            lr_scheduler="cosine",
            optimizer_args=["relative_step=False", "scale_parameter=False"],
        )
        bundle_m = build_optimizer_and_scheduler(cfg_manual, net, total_steps=10)
        self.assertNotIsInstance(bundle_m.lr_scheduler, transformers.optimization.AdafactorSchedule)
        self.assertFalse(bundle_m.uses_internal_scheduler)
        self.assertFalse(bundle_m.optimizer.defaults.get("relative_step"))
        self.assertAlmostEqual(bundle_m.optimizer.param_groups[0]["lr"], 1e-4)


if __name__ == "__main__":
    unittest.main()
