"""时间步采样数学公式、Flow Matching 损失、注意力分档 padding 与 Offload 校验测试。"""
from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

import torch

from amecore.objectives.losses import (
    add_flow_matching_noise,
    apply_alpha_mask,
    compute_huber_threshold,
    compute_loss_weighting,
    compute_training_loss,
    elementwise_loss,
    flow_matching_target,
)
from amecore.objectives.timesteps import (
    SUPPORTED_TIMESTEP_SAMPLING,
    describe_timestep_sampling,
    krea2_mu,
    sample_timesteps,
    sample_timesteps_from_config,
    time_shift,
)
from amecore.runtime.attention import AttentionParams, attention
from amecore.runtime.compile import align_sequence_batch, aligned_seq_len, compile_transformer
from amecore.runtime.offload import checkpointed_forward, validate_offload_config


class TestTimesteps(unittest.TestCase):
    """验证统一 0~1000 边界、krea2_shift、logsnr、offset 与 preserve_distribution_shape。"""

    def test_krea2_mu_linear_interpolation_exact(self) -> None:
        # 256px -> latent 32x32 -> packed 16x16=256 tokens -> mu = 0.5
        self.assertAlmostEqual(krea2_mu(32, 32, patch=2), 0.5, places=7)
        # 1280px -> latent 160x160 -> packed 80x80=6400 tokens -> mu = 1.15
        self.assertAlmostEqual(krea2_mu(160, 160, patch=2), 1.15, places=7)
        # 1024px -> latent 128x128 -> packed 64x64=4096 tokens
        expected_1024 = 0.5 + (1.15 - 0.5) * (4096.0 - 256.0) / (6400.0 - 256.0)
        self.assertAlmostEqual(krea2_mu(128, 128, patch=2), expected_1024, places=7)

    def test_time_shift_matches_exponential_formula(self) -> None:
        t = torch.tensor([0.1, 0.25, 0.5, 0.8, 0.95], dtype=torch.float32)
        mu = 1.15
        actual = time_shift(mu, t)
        expected = math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0))
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_all_sampling_modes_respect_0_to_1000_contract(self) -> None:
        torch.manual_seed(42)
        device = torch.device("cpu")
        for mode in sorted(SUPPORTED_TIMESTEP_SAMPLING):
            sample = sample_timesteps(
                64,
                device=device,
                latent_hw=(128, 128),
                timestep_sampling=mode,
                discrete_flow_shift=2.5,
                weighting_scheme="logit_normal" if mode == "sigma" else "uniform",
                logit_mean=-0.5,
                logit_std=1.0,
                timestep_cutoff=0.95,
                timestep_uniform_ratio=0.05,
            )
            self.assertEqual(sample.timesteps.shape, (64,))
            self.assertEqual(sample.sigmas.shape, (64,))
            self.assertTrue(torch.isfinite(sample.timesteps).all(), mode)
            self.assertGreaterEqual(float(sample.timesteps.min()), 0.0)
            self.assertLessEqual(float(sample.timesteps.max()), 1000.0)
            torch.testing.assert_close(sample.timesteps, sample.sigmas * 1000.0, atol=1e-4, rtol=1e-5)

    def test_logsnr_direction_and_symmetry(self) -> None:
        torch.manual_seed(123)
        sym = sample_timesteps(4000, device=torch.device("cpu"), timestep_sampling="logsnr", logit_mean=0.0, logit_std=1.0)
        self.assertAlmostEqual(float(sym.sigmas.mean()), 0.5, delta=0.02)

        # logsnr = N(mean, std), t = sigmoid(-logsnr / 2) => 正 mean 偏低噪声（小 sigma）
        high_snr = sample_timesteps(4000, device=torch.device("cpu"), timestep_sampling="logsnr", logit_mean=2.0, logit_std=1.0)
        self.assertLess(float(high_snr.sigmas.mean()), 0.35)

    def test_subset_timestep_offsets_shift_toward_higher_noise(self) -> None:
        torch.manual_seed(7)
        for mode in ("sigmoid", "shift", "flux_shift", "krea2_shift", "truncated_logit_normal", "logsnr"):
            base = sample_timesteps(
                3000, device=torch.device("cpu"), timestep_sampling=mode, timestep_cutoff=0.95
            )
            pos = sample_timesteps(
                3000,
                device=torch.device("cpu"),
                timestep_sampling=mode,
                timestep_cutoff=0.95,
                timestep_offset=torch.full((3000,), 1.5),
            )
            self.assertGreater(float(pos.sigmas.mean()), float(base.sigmas.mean()) + 0.05, f"mode={mode}")

    def test_preserve_distribution_shape_vs_linear_rescale(self) -> None:
        # krea2_shift 在 1024px 处密度偏向高噪声；截取 [0, 500] 时：
        # - linear rescale 会把整体分布压进 [0, 500]（均值 > 250）
        # - preserve_distribution_shape 仅保留原分布在 [0, 500] 的左尾条件密度（递增，均值更高但分布形态不同）
        # 用强偏态 sigmoid(mean=0, scale=0.5) 截在 [600, 1000] 验证：
        # 线性缩放均值应约 800（对称于 0.5 -> 0.8），而条件右尾应集中在靠近 600 处（均值显著低于 750）
        torch.manual_seed(2026)
        rescaled = sample_timesteps(
            4000,
            device=torch.device("cpu"),
            timestep_sampling="sigmoid",
            sigmoid_scale=0.5,
            min_timestep=600,
            max_timestep=1000,
            preserve_distribution_shape=False,
        )
        preserved = sample_timesteps(
            4000,
            device=torch.device("cpu"),
            timestep_sampling="sigmoid",
            sigmoid_scale=0.5,
            min_timestep=600,
            max_timestep=1000,
            preserve_distribution_shape=True,
        )
        for sample in (rescaled, preserved):
            self.assertGreaterEqual(float(sample.timesteps.min()), 600.0 - 1e-4)
            self.assertLessEqual(float(sample.timesteps.max()), 1000.0 + 1e-4)
        self.assertAlmostEqual(float(rescaled.timesteps.mean()), 800.0, delta=10.0)
        self.assertLess(float(preserved.timesteps.mean()), 720.0)

    def test_sample_timesteps_from_config_and_description(self) -> None:
        cfg = SimpleNamespace(
            timestep_sampling="krea2_shift",
            sigmoid_scale=1.0,
            discrete_flow_shift=1.0,
            weighting_scheme="uniform",
            logit_mean=0.0,
            logit_std=1.0,
            mode_scale=1.29,
            timestep_cutoff=0.95,
            timestep_uniform_ratio=0.01,
            min_timestep=100,
            max_timestep=900,
            preserve_distribution_shape=True,
        )
        latents = torch.zeros(4, 16, 64, 64)
        ts = sample_timesteps_from_config(cfg, latents)
        self.assertEqual(ts.timesteps.shape, (4,))
        self.assertTrue(((ts.timesteps >= 100.0) & (ts.timesteps <= 900.0)).all())
        desc = describe_timestep_sampling(cfg)
        self.assertIn("krea2_shift", desc)
        self.assertIn("preserve_shape=True", desc)


class TestLosses(unittest.TestCase):
    """验证 Flow Matching 损失、加权方案、Huber 调度、Alpha Mask 与 per-sample loss。"""

    def test_flow_matching_noise_and_target(self) -> None:
        latents = torch.ones(2, 4, 8, 8)
        noise = torch.full((2, 4, 8, 8), 3.0)
        sigmas = torch.tensor([0.25, 0.75])
        torch.testing.assert_close(flow_matching_target(latents, noise), torch.full_like(latents, 2.0))
        noisy = add_flow_matching_noise(latents, noise, sigmas)
        torch.testing.assert_close(noisy[0], torch.full((4, 8, 8), 1.5))
        torch.testing.assert_close(noisy[1], torch.full((4, 8, 8), 2.5))

        torch.manual_seed(0)
        noisy_ip = add_flow_matching_noise(latents, noise, sigmas, ip_noise_gamma=0.2)
        self.assertGreater((noisy_ip - noisy).abs().mean().item(), 0.01)

    def test_loss_types_huber_schedules_and_weightings(self) -> None:
        pred = torch.tensor([[[[1.0, 2.0]]], [[[3.0, 4.0]]]], dtype=torch.float32)
        target = torch.zeros_like(pred)
        sigmas = torch.tensor([0.2, 0.8])
        t_1000 = sigmas * 1000.0

        for lt in ("l2", "l1"):
            res = compute_training_loss(pred, target, t_1000, sigmas, loss_type=lt)
            self.assertEqual(res.per_sample_loss.shape, (2,))
            self.assertAlmostEqual(res.loss.item(), res.per_sample_loss.mean().item(), places=6)

        for sched in ("constant", "exponential", "snr"):
            c = compute_huber_threshold("huber", t_1000, sigmas, huber_schedule=sched, huber_c=0.1, huber_scale=1.0)
            self.assertIsNotNone(c)
            self.assertEqual(c.shape, (2,))
            self.assertTrue((c > 0).all())
            el_huber = elementwise_loss(pred, target, loss_type="huber", huber_c=c)
            el_sl1 = elementwise_loss(pred, target, loss_type="smooth_l1", huber_c=c)
            torch.testing.assert_close(el_huber, el_sl1 * c.view(-1, 1, 1, 1), atol=1e-6, rtol=1e-6)

        self.assertIsNone(compute_loss_weighting("uniform", sigmas))
        w_sqrt = compute_loss_weighting("sigma_sqrt", sigmas)
        torch.testing.assert_close(w_sqrt, sigmas.pow(-2.0))
        w_cos = compute_loss_weighting("cosmap", sigmas)
        self.assertTrue(torch.isfinite(w_cos).all() and (w_cos > 0).all())

    def test_alpha_mask_and_prior_loss_weight_separation(self) -> None:
        pred = torch.ones(2, 4, 8, 8)
        target = torch.zeros(2, 4, 8, 8)
        sigmas = torch.tensor([0.5, 0.5])
        t_1000 = sigmas * 1000.0

        # 上半区 mask=1、下半区 mask=0，经 area 插值到 8x8 后均值应为 0.5
        mask = torch.zeros(2, 1, 16, 16)
        mask[:, :, :8, :] = 1.0
        masked = apply_alpha_mask(torch.ones(2, 4, 8, 8), mask)
        self.assertAlmostEqual(masked.mean().item(), 0.5, places=6)

        # raw_per_sample_loss 不含样本权重，per_sample_loss 含 loss_weights / prior_loss_weight
        res = compute_training_loss(
            pred, target, t_1000, sigmas, alpha_mask=mask, loss_weights=torch.tensor([1.0, 0.25])
        )
        torch.testing.assert_close(res.raw_per_sample_loss, torch.tensor([0.5, 0.5]))
        torch.testing.assert_close(res.per_sample_loss, torch.tensor([0.5, 0.125]))
        self.assertAlmostEqual(res.loss.item(), 0.3125, places=6)

        res_reg = compute_training_loss(
            pred, target, t_1000, sigmas, is_reg=torch.tensor([False, True]), prior_loss_weight=0.5
        )
        torch.testing.assert_close(res_reg.raw_per_sample_loss, torch.tensor([1.0, 1.0]))
        torch.testing.assert_close(res_reg.per_sample_loss, torch.tensor([1.0, 0.5]))


class TestAttentionAndSequenceAlignment(unittest.TestCase):
    """验证序列分档对齐 padding 对注意力数值零泄露、GQA 与空行安全。"""

    def test_aligned_seq_len_and_batch_padding(self) -> None:
        self.assertEqual(aligned_seq_len(0, 128), 0)
        self.assertEqual(aligned_seq_len(128, 128), 128)
        self.assertEqual(aligned_seq_len(129, 128), 256)
        self.assertEqual(aligned_seq_len(100, 256, buckets=[64, 128, 256]), 128)

        h = torch.randn(2, 19, 8)
        pos = torch.randn(2, 19, 3)
        mask = torch.ones(2, 19, dtype=torch.bool)
        hp, pp, mp, pad_len = align_sequence_batch(h, pos, mask, multiple=32)
        self.assertEqual(pad_len, 13)
        self.assertEqual(hp.shape, (2, 32, 8))
        self.assertEqual(pp.shape, (2, 32, 3))
        self.assertEqual(mp.shape, (2, 32))
        self.assertTrue(mp[:, :19].all())
        self.assertFalse(mp[:, 19:].any())

    def test_bucket_padding_has_zero_effect_on_valid_attention_outputs(self) -> None:
        torch.manual_seed(99)
        batch, img_len, max_txt, h_q, h_kv, dim = 2, 10, 7, 8, 2, 16
        valid_txt_lens = [5, 2]

        q_base = torch.randn(batch, img_len + max_txt, h_q, dim)
        k_base = torch.randn(batch, img_len + max_txt, h_kv, dim)
        v_base = torch.randn(batch, img_len + max_txt, h_kv, dim)
        txt_mask = torch.zeros(batch, max_txt, dtype=torch.bool)
        for i, n in enumerate(valid_txt_lens):
            txt_mask[i, :n] = True

        # 逐样本无任何 padding 的精确参考输出
        refs = []
        for i, n in enumerate(valid_txt_lens):
            valid = img_len + n
            ref_i = attention(
                q_base[i : i + 1, :valid],
                k_base[i : i + 1, :valid],
                v_base[i : i + 1, :valid],
                AttentionParams.create_attention_params("torch", False),
            )
            refs.append(ref_i)

        # 对齐到 64 倍数，并向 padding 尾部注入极端扰动值 1e4
        q_pad, _, txt_mask_pad, pad_len = align_sequence_batch(q_base, mask=txt_mask, multiple=64)
        k_pad, _, _, _ = align_sequence_batch(k_base, multiple=64)
        v_pad, _, _, _ = align_sequence_batch(v_base, multiple=64)
        self.assertGreater(pad_len, 0)
        q_pad = q_pad.clone()
        k_pad = k_pad.clone()
        v_pad = v_pad.clone()
        for i, n in enumerate(valid_txt_lens):
            valid = img_len + n
            q_pad[i, valid:] = 1e4
            k_pad[i, valid:] = -1e4
            v_pad[i, valid:] = 1e4

        for split_attn in (False, True):
            params = AttentionParams.create_attention_params_from_mask(
                "torch", split_attn, img_len, txt_mask_pad, preserve_padded_length=True
            )
            out = attention(q_pad, k_pad, v_pad, params)
            self.assertEqual(out.shape, (batch, 64, h_q * dim))
            for i, n in enumerate(valid_txt_lens):
                valid = img_len + n
                torch.testing.assert_close(out[i : i + 1, :valid], refs[i], atol=1e-5, rtol=1e-5)

    def test_empty_mask_rows_do_not_produce_nan(self) -> None:
        torch.manual_seed(11)
        q = torch.randn(2, 6, 4, 8)
        k = torch.randn(2, 6, 2, 8)
        v = torch.randn(2, 6, 2, 8)

        # 混合：样本 0 有效 3 个 token，样本 1 全 False；以及全部为全 False
        for mask in (
            torch.tensor([[True, True, True, False, False, False], [False] * 6]),
            torch.zeros(2, 6, dtype=torch.bool),
        ):
            for split_attn in (False, True):
                params = AttentionParams.create_attention_params_from_mask("torch", split_attn, 0, mask)
                out = attention(q, k, v, params)
                self.assertTrue(torch.isfinite(out).all())
                for row_idx in range(2):
                    if not mask[row_idx].any():
                        torch.testing.assert_close(out[row_idx], torch.zeros_like(out[row_idx]))


class TestOffloadValidation(unittest.TestCase):
    """验证 Offload 与梯度检查点互斥规则。"""

    def test_mutually_exclusive_offload_combinations(self) -> None:
        base = dict(
            blocks_to_swap=0,
            block_swap_h2d_only=False,
            block_swap_ring_size=2,
            gradient_checkpointing=True,
            cpu_offload_checkpointing=False,
            unsloth_offload_checkpointing=False,
            gradient_checkpointing_skip_blocks=0,
        )
        validate_offload_config(SimpleNamespace(**base), num_blocks=28)

        bad_cases = [
            {**base, "cpu_offload_checkpointing": True, "unsloth_offload_checkpointing": True},
            {**base, "blocks_to_swap": 4, "cpu_offload_checkpointing": True},
            {**base, "blocks_to_swap": 4, "unsloth_offload_checkpointing": True},
            {**base, "blocks_to_swap": 4, "block_swap_h2d_only": True, "gradient_checkpointing": False},
            {
                **base,
                "blocks_to_swap": 5,
                "block_swap_h2d_only": True,
                "block_swap_ring_size": 2,
                "gradient_checkpointing": True,
                "gradient_checkpointing_skip_blocks": 4,
            },
            {**base, "blocks_to_swap": 27},
            {**base, "gradient_checkpointing_skip_blocks": 29},
        ]
        for case in bad_cases:
            with self.assertRaises(ValueError, msg=f"应拦截非法组合: {case}"):
                validate_offload_config(SimpleNamespace(**case), num_blocks=28)

        # H2D-only 下跳过块数或换出块数至少一项不超过环形缓冲槽数时允许通过
        for ok_case in (
            {
                **base,
                "blocks_to_swap": 2,
                "block_swap_h2d_only": True,
                "block_swap_ring_size": 2,
                "gradient_checkpointing": True,
                "gradient_checkpointing_skip_blocks": 4,
            },
            {
                **base,
                "blocks_to_swap": 5,
                "block_swap_h2d_only": True,
                "block_swap_ring_size": 2,
                "gradient_checkpointing": True,
                "gradient_checkpointing_skip_blocks": 2,
            },
        ):
            validate_offload_config(SimpleNamespace(**ok_case), num_blocks=28)

    def test_compile_transformer_falls_back_fullgraph_when_module_dropout_positive(self) -> None:
        from unittest.mock import patch
        from amecore.config import TrainConfig

        class _DropMod(torch.nn.Module):
            def __init__(self, drop: float) -> None:
                super().__init__()
                self.module_dropout = drop

        recorded_calls: list[tuple[bool, bool]] = []

        def _fake_compile_blocks(*_args, **kwargs):
            recorded_calls.append((bool(kwargs.get("fullgraph")), bool(kwargs.get("disable_linear"))))

        model = torch.nn.Sequential(torch.nn.Linear(4, 4))
        blocks = [torch.nn.ModuleList([torch.nn.Linear(4, 4)])]

        # 1) 挂载模块存在 module_dropout > 0（覆盖原生 LoRA 与 LyCORIS）时自动降级并跳过 Linear 编译，且不篡改 cfg
        cfg1 = TrainConfig(arch="krea2", compile=True, compile_fullgraph=True)
        with (
            patch("amecore.runtime.compile.apply_cuda_optimizations"),
            patch("amecore.runtime.compile.compile_blocks", side_effect=_fake_compile_blocks),
            self.assertLogs("amecore.runtime.compile", level="WARNING") as logs,
        ):
            compile_transformer(cfg1, model, blocks, network=_DropMod(0.1))
        self.assertEqual(recorded_calls[-1], (False, True))
        self.assertTrue(cfg1.compile_fullgraph)
        self.assertTrue(any("fullgraph=False" in line for line in logs.output))

        # 2) 未传 network 但 cfg.network_args 含 module_dropout > 0 时同样降级（含 fullgraph=False 场景保护 Inductor）
        cfg2 = TrainConfig(
            arch="krea2",
            compile=True,
            compile_fullgraph=False,
            network_args=["module_dropout=0.25"],
        )
        with (
            patch("amecore.runtime.compile.apply_cuda_optimizations"),
            patch("amecore.runtime.compile.compile_blocks", side_effect=_fake_compile_blocks),
            self.assertLogs("amecore.runtime.compile", level="WARNING"),
        ):
            compile_transformer(cfg2, model, blocks)
        self.assertEqual(recorded_calls[-1], (False, True))

        # 3) module_dropout 为 0 或未启用时保持 fullgraph=True 与 disable_linear=False
        cfg3 = TrainConfig(
            arch="krea2",
            compile=True,
            compile_fullgraph=True,
            network_args=["module_dropout=0"],
        )
        with (
            patch("amecore.runtime.compile.apply_cuda_optimizations"),
            patch("amecore.runtime.compile.compile_blocks", side_effect=_fake_compile_blocks),
        ):
            compile_transformer(cfg3, model, blocks, network=_DropMod(0.0))
        self.assertEqual(recorded_calls[-1], (True, False))

    def test_checkpointed_forward_infers_non_cpu_compute_device(self) -> None:
        from unittest.mock import patch

        seen_devices: list[torch.device] = []
        target_dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

        def spy_wrapper(func, device):
            seen_devices.append(torch.device(device))
            return func

        # 显式传入 compute_device 时优先采用
        layer_cpu = torch.nn.Linear(4, 4)
        x_cpu = torch.randn(1, 4, requires_grad=True)
        with patch("amecore.runtime.offload.sd_runtime.create_cpu_offloading_wrapper", side_effect=spy_wrapper):
            _ = checkpointed_forward(
                layer_cpu,
                x_cpu,
                enabled=True,
                training=True,
                cpu_offload=True,
                compute_device=target_dev,
            )
        self.assertEqual(seen_devices[-1], target_dev)

        # 未传 compute_device 且首输入在 CPU（上一块已卸载）时，从模块参数或非 CPU 附带张量推导设备
        if torch.cuda.is_available():
            layer_gpu = torch.nn.Linear(4, 4, device="cuda")
            x_offloaded = torch.randn(1, 4, device="cpu", requires_grad=True)
            out = checkpointed_forward(
                layer_gpu,
                x_offloaded,
                enabled=True,
                training=True,
                cpu_offload=True,
            )
            self.assertEqual(out.device.type, "cpu")
            out.square().mean().backward()
            self.assertIsNotNone(x_offloaded.grad)
            self.assertIsNotNone(layer_gpu.weight.grad)

            # 无参数可调用对象：从后续非 CPU 张量推导计算设备
            bias_gpu = torch.ones(1, 4, device="cuda")
            out2 = checkpointed_forward(
                lambda a, b: a + b,
                x_offloaded.detach().clone().requires_grad_(True),
                bias_gpu,
                enabled=True,
                training=True,
                cpu_offload=True,
            )
            self.assertEqual(out2.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
