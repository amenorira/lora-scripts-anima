"""Krea 2 模型插件测试：264 层几何、序列分档 padding、Qwen3-VL 视觉塔丢弃、采样、量化与 BlockSwap。"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import safetensors.torch
import torch
import torch.nn as nn

from amecore.config import TrainConfig
from amecore.models.krea2.encoder import (
    Qwen3VLConditioner,
    build_monotonic_position_ids,
    convert_comfyui_qwen3vl_state_dict,
    drop_vision_tower,
    gather_valid_text,
    load_qwen3_vl_model,
)
from amecore.models.krea2.mmdit import SingleMMDiTConfig, SingleStreamDiT, single_mmdit_large_wide
from amecore.models.krea2.plugin import (
    KREA2_QUANT_SCOPE,
    Krea2ModelPlugin,
    krea2_linear_target_names,
    select_krea2_targets,
)
from amecore.models.krea2.sampling import (
    KREA2_TURBO_FLOW_SHIFT,
    build_krea2_sigmas,
    compute_krea2_mu,
    prepare_dit_inputs,
    resolve_krea2_flow_shift,
    sample_krea2_latents,
)
from amecore.models.krea2.strategy import (
    Krea2TextEncoderOutputsCachingStrategy,
    Krea2TextEncodingStrategy,
    bf16_to_uint16,
    uint16_to_float32,
)
from amecore.network.loader import create_network
from amecore.runtime.offload import apply_offload_and_checkpointing
from amecore.runtime.quantize import is_convrot_int8, is_fp8_scaled


def _tiny_mmdit_config(
    *,
    layers: int = 2,
    features: int = 32,
    txtdim: int = 32,
    heads: int = 2,
    kvheads: int = 1,
) -> SingleMMDiTConfig:
    return SingleMMDiTConfig(
        features=features,
        tdim=16,
        txtdim=txtdim,
        heads=heads,
        multiplier=1,
        layers=layers,
        patch=1,
        channels=4,
        kvheads=kvheads,
        txtlayers=2,
        txtheads=2,
        txtkvheads=1,
    )


def _tiny_qwen3_vl_config_dict() -> dict:
    return {
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "image_token_id": 15,
        "model_type": "qwen3_vl",
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 1,
            "dtype": "float32",
            "eos_token_id": 2,
            "head_dim": 16,
            "hidden_act": "silu",
            "hidden_size": 32,
            "initializer_range": 0.02,
            "intermediate_size": 64,
            "max_position_embeddings": 128,
            "model_type": "qwen3_vl_text",
            "num_attention_heads": 2,
            "num_hidden_layers": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-06,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [4, 2, 2], "rope_type": "default"},
            "rope_theta": 10000,
            "tie_word_embeddings": True,
            "use_cache": False,
            "vocab_size": 64,
        },
        "tie_word_embeddings": True,
        "video_token_id": 16,
        "vision_config": {
            "deepstack_visual_indexes": [0],
            "depth": 1,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 16,
            "in_channels": 3,
            "initializer_range": 0.02,
            "intermediate_size": 32,
            "model_type": "qwen3_vl",
            "num_heads": 2,
            "num_position_embeddings": 16,
            "out_hidden_size": 32,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        "vision_end_token_id": 14,
        "vision_start_token_id": 13,
    }


class TestKrea2GeometryAndTargets(unittest.TestCase):
    """验证 Krea 2 全模 264 Linear 几何、4 档目标层与 QuantScope 声明。"""

    def test_full_meta_model_exact_264_targets_and_4_modes(self) -> None:
        with torch.device("meta"):
            full_dit = SingleStreamDiT(single_mmdit_large_wide, attn_mode="torch")
        actual_linears = {name for name, m in full_dit.named_modules() if isinstance(m, nn.Linear)}
        expected = set(krea2_linear_target_names(28))
        self.assertEqual(len(expected), 264)
        self.assertEqual(actual_linears, expected)

        self.assertEqual(len(select_krea2_targets("all")), 264)
        self.assertEqual(len(select_krea2_targets("blocks")), 224)
        self.assertEqual(len(select_krea2_targets("attention")), 140)
        custom = select_krea2_targets(
            "custom",
            include="first\nlast\\.linear\nblocks\\..*",
            exclude=".*\\.mlp\\..*",
        )
        self.assertEqual(len(custom), 140 + 2)
        self.assertIn("first", custom)
        self.assertIn("last.linear", custom)
        self.assertFalse(any(".mlp." in n for n in custom))

        plugin = Krea2ModelPlugin()
        scope = plugin.quantize_scope()
        self.assertEqual(scope, KREA2_QUANT_SCOPE)
        self.assertEqual(scope.target_keys, ("blocks.",))
        for protected in ("first", "last.linear", "tmlp", "tproj", "txtmlp", "txtfusion", "mod.", "norm"):
            self.assertIn(protected, scope.exclude_keys)


class TestKrea2MMDiTAndCheckpointing(unittest.TestCase):
    """验证 SingleStreamDiT 序列分档对齐零数值泄露与 4 种检查点模式梯度一致。"""

    def test_seq_align_padding_does_not_alter_output(self) -> None:
        cfg = _tiny_mmdit_config(layers=2)
        torch.manual_seed(10)
        dit_0 = SingleStreamDiT(cfg, attn_mode="torch", seq_align=0).eval()
        dit_64 = SingleStreamDiT(cfg, attn_mode="torch", seq_align=64).eval()
        dit_128 = SingleStreamDiT(cfg, attn_mode="torch", seq_align=128).eval()
        dit_64.load_state_dict(dit_0.state_dict())
        dit_128.load_state_dict(dit_0.state_dict())

        torch.manual_seed(20)
        img = torch.randn(2, 9, 4)
        ctx = torch.randn(2, 5, 2, 32)
        t = torch.tensor([0.3, 0.7])
        pos = torch.zeros(2, 14, 3)
        mask = torch.tensor([[True] * 9 + [True, True, True, False, False], [True] * 9 + [True, False, False, False, False]])

        with torch.no_grad():
            y0 = dit_0(img, ctx, t, pos, mask)
            y64 = dit_64(img, ctx, t, pos, mask)
            y128 = dit_128(img, ctx, t, pos, mask)

        torch.testing.assert_close(y64, y0, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y128, y0, atol=1e-5, rtol=1e-5)

    def test_gradient_checkpointing_modes_match_reference_gradients(self) -> None:
        cfg = _tiny_mmdit_config(layers=3)
        torch.manual_seed(33)
        base_sd = SingleStreamDiT(cfg, seq_align=16).state_dict()

        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        for device in devices:
            torch.manual_seed(44)
            img = torch.randn(1, 4, 4, device=device)
            ctx = torch.randn(1, 3, 2, 32, device=device)
            t = torch.tensor([0.5], device=device)
            pos = torch.zeros(1, 7, 3, device=device)
            mask = torch.ones(1, 7, device=device, dtype=torch.bool)

            def run_mode(setup_fn):
                dit = SingleStreamDiT(cfg, seq_align=16).to(device).train()
                dit.load_state_dict(base_sd)
                setup_fn(dit)
                out = dit(
                    img.detach().clone().requires_grad_(True),
                    ctx.detach().clone().requires_grad_(True),
                    t,
                    pos,
                    mask,
                )
                self.assertEqual(out.device.type, device.type)
                out.square().mean().backward()
                return [p.grad.detach().clone() for p in dit.parameters() if p.grad is not None]

            ref_grads = run_mode(lambda m: None)
            for label, setup in (
                ("standard", lambda m: m.enable_gradient_checkpointing()),
                ("cpu_offload_skip_0", lambda m: m.enable_gradient_checkpointing(cpu_offload=True, skip_blocks=0)),
                ("cpu_offload_skip_1", lambda m: m.enable_gradient_checkpointing(cpu_offload=True, skip_blocks=1)),
                ("skip_blocks_1", lambda m: m.enable_gradient_checkpointing(skip_blocks=1)),
            ):
                with self.subTest(device=device.type, mode=label):
                    grads = run_mode(setup)
                    self.assertEqual(len(grads), len(ref_grads))
                    for g, r in zip(grads, ref_grads):
                        torch.testing.assert_close(g, r, atol=1e-5, rtol=1e-5)

    def test_split_attn_keeps_layerwise_text_fusion_unsplit(self) -> None:
        from unittest.mock import patch

        cfg = _tiny_mmdit_config(layers=1)
        torch.manual_seed(51)
        dit_nosplit = SingleStreamDiT(cfg, attn_mode="torch", split_attn=False, seq_align=0).eval()
        dit_split = SingleStreamDiT(cfg, attn_mode="torch", split_attn=True, seq_align=0).eval()
        dit_split.load_state_dict(dit_nosplit.state_dict())

        img = torch.randn(2, 4, 4)
        ctx = torch.randn(2, 5, 2, 32)
        t = torch.tensor([0.3, 0.7])
        pos = torch.zeros(2, 9, 3)
        mask = torch.tensor(
            [[True] * 4 + [True, True, True, False, False], [True] * 4 + [True, True, False, False, False]]
        )

        seen_nomask_split: list[bool] = []
        orig_txtfusion_fwd = dit_split.txtfusion.forward

        def spy_txtfusion(x, attn_params_nomask=None, attn_params=None, **kwargs):
            seen_nomask_split.append(bool(attn_params_nomask.split_attn))
            self.assertTrue(bool(attn_params.split_attn))
            return orig_txtfusion_fwd(x, attn_params_nomask, attn_params, **kwargs)

        with patch.object(dit_split.txtfusion, "forward", side_effect=spy_txtfusion), torch.no_grad():
            y_split = dit_split(img, ctx, t, pos, mask)
            y_nosplit = dit_nosplit(img, ctx, t, pos, mask)

        self.assertEqual(seen_nomask_split, [False])
        torch.testing.assert_close(y_split, y_nosplit, atol=1e-5, rtol=1e-5)


class TestQwen3VLEncoderAndStrategy(unittest.TestCase):
    """验证 Qwen3-VL drop_vision_tower() 无损文本前向、ComfyUI 键名兼容与 varlen 文本缓存策略。"""

    def test_drop_vision_tower_preserves_exact_text_forward_and_comfy_keys(self) -> None:
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        cfg_dict = _tiny_qwen3_vl_config_dict()
        torch.manual_seed(77)
        full_model = Qwen3VLForConditionalGeneration(Qwen3VLConfig.from_dict(cfg_dict)).eval()
        self.assertIsNotNone(full_model.model.visual)

        # 构造含中间 padding + suffix 的测试序列
        input_ids = torch.tensor([[3, 4, 5, 0, 0, 6, 7], [3, 8, 9, 10, 0, 6, 7]], dtype=torch.long)
        attn_mask = torch.tensor([[1, 1, 1, 0, 0, 1, 1], [1, 1, 1, 1, 0, 1, 1]], dtype=torch.bool)
        pos_ids = build_monotonic_position_ids(attn_mask)
        # 样本 0 的有效位置必须单调：0,1,2,(2,2),3,4
        self.assertEqual(pos_ids[0].tolist(), [0, 1, 2, 2, 2, 3, 4])

        # 保存 ComfyUI 扁平键名格式（model.* / visual.*）safetensors（省略 tied lm_head.weight）
        comfy_sd = {}
        for k, v in full_model.state_dict().items():
            if k == "lm_head.weight":
                continue
            if k.startswith("model.language_model."):
                ck = "model." + k[len("model.language_model.") :]
            elif k.startswith("model.visual."):
                ck = "visual." + k[len("model.visual.") :]
            else:
                ck = k
            comfy_sd[ck] = v.detach().cpu().contiguous()

        # 验证键名转换可跳过视觉塔
        converted = convert_comfyui_qwen3vl_state_dict(comfy_sd, skip_vision=True)
        self.assertFalse(any("visual." in k for k in converted))
        self.assertTrue(any(k.startswith("model.language_model.") for k in converted))

        # 完整模型（未丢视觉塔）前向作为基准
        cond_full = Qwen3VLConditioner(
            full_model,
            tokenizer=None,
            select_layers=(1, 3),
            prefix_drop_tokens=1,
            suffix_token_len=2,
        )
        with torch.no_grad():
            ref_hiddens, ref_mask = cond_full.encode_tokens(input_ids, attn_mask, compact=True)
        self.assertEqual(ref_hiddens.shape[:3], (2, 5, 2))  # 样本 1 去掉 1 个前缀后剩 5 个有效 token
        self.assertEqual(ref_mask[0].tolist(), [True, True, True, True, False])
        self.assertEqual(ref_mask[1].tolist(), [True, True, True, True, True])

        # 1) 原地 drop_vision_tower() 后前向完全一致
        drop_vision_tower(cond_full)
        self.assertIsNone(full_model.model.visual)
        with torch.no_grad():
            dropped_hiddens, dropped_mask = cond_full.encode_tokens(input_ids, attn_mask, compact=True)
        torch.testing.assert_close(dropped_hiddens, ref_hiddens, atol=0.0, rtol=0.0)
        self.assertTrue(torch.equal(dropped_mask, ref_mask))

        # 2) 从 ComfyUI 扁平 safetensors 流式加载（自动跳过视觉塔）后前向完全一致
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "qwen3_vl_comfy.safetensors"
            safetensors.torch.save_file(comfy_sd, str(ckpt))
            loaded = load_qwen3_vl_model(
                ckpt,
                dtype=torch.float32,
                device="cpu",
                drop_vision=True,
                config_dict=cfg_dict,
            )
            self.assertIsNone(loaded.model.visual)
            cond_loaded = Qwen3VLConditioner(
                loaded,
                tokenizer=None,
                select_layers=(1, 3),
                prefix_drop_tokens=1,
                suffix_token_len=2,
            )
            with torch.no_grad():
                loaded_hiddens, loaded_mask = cond_loaded.encode_tokens(input_ids, attn_mask, compact=True)
            torch.testing.assert_close(loaded_hiddens, ref_hiddens, atol=1e-6, rtol=1e-6)
            self.assertTrue(torch.equal(loaded_mask, ref_mask))

    def test_load_qwen3_vl_bf16_preserves_fp32_rope_inv_freq(self) -> None:
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        cfg_dict = _tiny_qwen3_vl_config_dict()
        cfg_dict["text_config"]["rope_theta"] = 5_000_000
        cfg_dict["text_config"]["max_position_embeddings"] = 8192
        torch.manual_seed(19)
        ref_model = Qwen3VLForConditionalGeneration(Qwen3VLConfig.from_dict(cfg_dict)).eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        sd = {k: v.detach().cpu().contiguous() for k, v in ref_model.state_dict().items() if k != "lm_head.weight"}
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "qwen3_vl_bf16.safetensors"
            safetensors.torch.save_file(sd, str(ckpt))
            loaded = load_qwen3_vl_model(
                ckpt,
                dtype=torch.bfloat16,
                device=device,
                drop_vision=True,
                config_dict=cfg_dict,
            )

        self.assertEqual(loaded.model.language_model.embed_tokens.weight.dtype, torch.bfloat16)
        self.assertEqual(loaded.model.language_model.embed_tokens.weight.device.type, device.type)

        rotary = loaded.model.language_model.rotary_emb
        ref_rotary = ref_model.model.language_model.rotary_emb.to(device=device)
        self.assertEqual(rotary.inv_freq.dtype, torch.float32)
        self.assertEqual(rotary.inv_freq.device.type, device.type)
        if hasattr(rotary, "original_inv_freq"):
            self.assertEqual(rotary.original_inv_freq.dtype, torch.float32)
        torch.testing.assert_close(rotary.inv_freq, ref_rotary.inv_freq, atol=0.0, rtol=0.0)

        # 大位置坐标下，FP32 inv_freq 产生的 cos/sin 必须与参考完全一致（若误转 BF16 偏差可达 ~0.45）
        pos_ids = torch.tensor([0, 1000, 2000, 4000], device=device, dtype=torch.long).view(1, 1, 4).expand(3, 1, 4)
        dummy_x = torch.zeros(1, 4, 16, device=device, dtype=torch.float32)
        with torch.no_grad():
            cos, sin = rotary(dummy_x, pos_ids)
            ref_cos, ref_sin = ref_rotary(dummy_x, pos_ids)
        torch.testing.assert_close(cos, ref_cos, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sin, ref_sin, atol=1e-6, rtol=1e-6)

    def test_varlen_text_cache_roundtrip_and_caption_dropout(self) -> None:
        # bf16-in-uint16 无损往返
        src = torch.randn(4, 2, 16, dtype=torch.bfloat16)
        u16 = bf16_to_uint16(src)
        restored = torch.from_numpy(uint16_to_float32(u16)).to(torch.bfloat16)
        torch.testing.assert_close(restored, src, atol=0.0, rtol=0.0)

        # gather_valid_text 连续前缀压缩
        txt = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4)
        mask = torch.tensor([[True, False, True, False, True], [True, True, False, False, False]])
        compact, compact_mask = gather_valid_text(txt, mask)
        self.assertEqual(compact.shape, (2, 3, 4))
        self.assertEqual(compact_mask[0].tolist(), [True, True, True])
        self.assertEqual(compact_mask[1].tolist(), [True, True, False])
        torch.testing.assert_close(compact[0, 1], txt[0, 2])

        # 多行候选描述磁盘缓存 + caption dropout
        class _FakeTok:
            def tokenize(self, text):
                items = [text] if isinstance(text, str) else list(text)
                lens = [max(2, len(s.split()) + 1) for s in items]
                max_l = max(lens)
                ids = torch.zeros((len(items), max_l), dtype=torch.long)
                m = torch.zeros((len(items), max_l), dtype=torch.long)
                for i, l in enumerate(lens):
                    ids[i, :l] = torch.arange(1, l + 1)
                    m[i, :l] = 1
                return [ids, m]

        class _FakeEnc:
            def encode_tokens(self, input_ids, attention_mask, compact=True):
                b, l = input_ids.shape
                h = input_ids.float().unsqueeze(-1).unsqueeze(-1).expand(b, l, 2, 8).clone()
                return h, attention_mask.bool()

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = str(Path(tmp) / "img_krea2_te.npz")
            info = SimpleNamespace(text_encoder_outputs_npz=npz_path, caption_dropout_rate=1.0)
            cache_strat = Krea2TextEncoderOutputsCachingStrategy(
                cache_to_disk=True, batch_size=2, skip_disk_cache_validity_check=False
            )
            te_strat = Krea2TextEncodingStrategy(num_select_layers=2)
            tok_strat = _FakeTok()
            captions = ["cat on mat", "blue sky over green mountain"]
            cache_strat.cache_batch_outputs_multi(tok_strat, [_FakeEnc()], te_strat, [info], [captions])

            self.assertTrue(cache_strat.is_disk_cached_outputs_expected(npz_path, captions))
            self.assertFalse(cache_strat.is_disk_cached_outputs_expected(npz_path, ["changed caption"]))
            pe, am, ue, um, rate = cache_strat.load_outputs_npz(npz_path, candidate_index=1)
            self.assertEqual(pe.shape[1], 16)  # 2 * 8展平
            self.assertAlmostEqual(float(rate), 1.0)

            dropped_e, dropped_m = te_strat.drop_cached_text_encoder_outputs(
                torch.from_numpy(pe).unsqueeze(0),
                torch.from_numpy(am).unsqueeze(0),
                torch.from_numpy(ue).unsqueeze(0),
                torch.from_numpy(um).unsqueeze(0),
                torch.tensor([1.0]),
            )
            torch.testing.assert_close(dropped_e[0], torch.from_numpy(ue))
            self.assertEqual(dropped_m[0].tolist(), um.tolist())


class TestKrea2Sampling(unittest.TestCase):
    """验证 Krea 2 采样动态 mu / Turbo flow_shift 数学等价性与多采样器/调度器。"""

    def test_flow_shift_math_and_samplers(self) -> None:
        # RAW 动态 mu 在 256px / 1280px 精准命中端点
        self.assertAlmostEqual(resolve_krea2_flow_shift(256, 256, None), math.exp(0.5), places=6)
        self.assertAlmostEqual(resolve_krea2_flow_shift(1280, 1280, None), math.exp(1.15), places=6)
        self.assertAlmostEqual(resolve_krea2_flow_shift(1024, 1024, KREA2_TURBO_FLOW_SHIFT), math.exp(1.15), places=6)

        # native 调度器 sigmas 严格等于官方公式 exp(mu) / (exp(mu) + (1/t - 1))
        steps = 8
        sigmas, shift = build_krea2_sigmas(steps, 1024, 1024, scheduler="native", sampler="euler", flow_shift=None)
        mu = compute_krea2_mu((1024 // 16) * (1024 // 16))
        self.assertAlmostEqual(shift, math.exp(mu), places=6)
        t_lin = torch.linspace(1.0, 0.0, steps + 1)
        expected = torch.where(
            t_lin > 0,
            math.exp(mu) / (math.exp(mu) + (1.0 / t_lin.clamp(min=1e-7) - 1.0)),
            torch.zeros_like(t_lin),
        )
        expected[0] = 1.0
        torch.testing.assert_close(sigmas, expected, atol=1e-5, rtol=1e-5)

        # 小 SingleStreamDiT 跑通多组合 sampler x scheduler
        dit = SingleStreamDiT(_tiny_mmdit_config(layers=1), attn_mode="torch", seq_align=0).eval()
        txt = torch.randn(1, 3, 2, 32)
        uncond = torch.randn(1, 2, 2, 32)
        for sampler, scheduler in (("euler", "native"), ("heun", "simple"), ("dpmpp_2m", "beta")):
            with self.subTest(sampler=sampler, scheduler=scheduler):
                seen_progress = []
                out = sample_krea2_latents(
                    dit,
                    txt,
                    uncond_embeds=uncond,
                    device="cpu",
                    dtype=torch.float32,
                    width=16,
                    height=16,
                    steps=3,
                    cfg_scale=2.0,
                    seed=42,
                    sampler=sampler,
                    scheduler=scheduler,
                    progress=lambda cur, tot: seen_progress.append((cur, tot)),
                )
                self.assertEqual(out.shape, (1, 4, 2, 2))
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(seen_progress)

    def test_preview_sampling_keeps_fp32_timesteps_under_bf16_er_sde(self) -> None:
        seen_t: list[tuple[torch.dtype, float]] = []

        class _SpyDiT(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = _tiny_mmdit_config()
                self.seq_align = 0

            def forward(self, img, context, t, pos, mask):
                seen_t.append((t.dtype, float(t[0].item())))
                return torch.zeros_like(img)

        device = torch.device("cpu")
        txt = torch.zeros(1, 3, 2, 32, dtype=torch.bfloat16)
        txt_mask = torch.ones(1, 3, dtype=torch.bool)
        uncond = torch.zeros(1, 2, 2, 32, dtype=torch.bfloat16)

        for cfg_scale, uncond_in in ((1.0, None), (2.0, uncond)):
            with self.subTest(cfg_scale=cfg_scale):
                seen_t.clear()
                out = sample_krea2_latents(
                    _SpyDiT(),
                    txt,
                    txt_mask=txt_mask,
                    uncond_embeds=uncond_in,
                    width=16,
                    height=16,
                    steps=4,
                    cfg_scale=cfg_scale,
                    seed=42,
                    device=device,
                    dtype=torch.bfloat16,
                    sampler="er_sde",
                    scheduler="native",
                    flow_shift=3.16,
                    show_progress=False,
                )
                self.assertTrue(seen_t)
                self.assertTrue(all(dt == torch.float32 for dt, _ in seen_t), seen_t)
                # er_sde 首步避奇异点值在 FP32 下严格 < 1.0，而转成 BF16 会被舍入成 1.0
                first_t = seen_t[0][1]
                self.assertLess(first_t, 1.0)
                self.assertEqual(float(torch.tensor(first_t, dtype=torch.bfloat16).item()), 1.0)
                self.assertTrue(torch.isfinite(out).all())


class TestKrea2QuantAndBlockSwap(unittest.TestCase):
    """验证 Krea 2 量化探测/dtype 对齐、Scaled FP8、动态/预量化 ConvRot INT8、H2D-only BlockSwap 与缓存态实时 dropout。"""

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA 不可用，跳过 GPU 量化与 BlockSwap 实测")
    def test_prefixed_comfy_prequant_convrot_fp8_and_blockswap(self) -> None:
        device = torch.device("cuda")
        dtype = torch.bfloat16
        plugin = Krea2ModelPlugin()

        # features=256、txtdim=256、mlpdim=256 让 blocks.* Linear 的 in_features 可测试混合 256/64 groupsize
        mmdit_cfg = _tiny_mmdit_config(layers=4, features=256, txtdim=256, heads=4, kvheads=2)
        torch.manual_seed(55)
        raw_dit = SingleStreamDiT(mmdit_cfg, attn_mode="torch", seq_align=64).to(dtype=dtype)

        with tempfile.TemporaryDirectory() as tmp:
            raw_path = Path(tmp) / "tiny_krea2.safetensors"
            safetensors.torch.save_file(raw_dit.state_dict(), str(raw_path))

            # 1) Scaled FP8 加载 + QuantScope 验证 + LyCORIS 自动 bypass_mode=True 前反向
            cfg_fp8 = TrainConfig(
                arch="krea2",
                pretrained_model_name_or_path=str(raw_path),
                fp8_scaled=True,
                network_module="lycoris.kohya",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="blocks",
                network_args=["algo=lokr", "factor=4"],
                lycoris_kernel_backend="torch",
            )
            dit_fp8 = plugin.load_dit(cfg_fp8, device, dtype, calc_device=device, model_config=mmdit_cfg)
            self.assertTrue(is_fp8_scaled(dit_fp8))
            self.assertEqual(dit_fp8.first.weight.dtype, dtype)  # 保护层未量化
            self.assertEqual(dit_fp8.blocks[0].attn.wq.weight.dtype, torch.float8_e4m3fn)
            net_fp8, _ = create_network(cfg_fp8, plugin, dit_fp8)
            net_fp8.to(device=device, dtype=dtype)
            self.assertTrue(all(m.bypass_mode for m in net_fp8.unet_loras))
            self._run_step(dit_fp8, net_fp8, device, dtype, txtdim=256)
            del net_fp8, dit_fp8

            # 2) 动态 ConvRot INT8 加载 + 原生 LoRA 前反向
            cfg_int8 = TrainConfig(
                arch="krea2",
                pretrained_model_name_or_path=str(raw_path),
                convrot_int8=True,
                convrot_int8_bwd="bf16",
                network_module="amecore.lora_krea2",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="attention",
            )
            dit_int8 = plugin.load_dit(cfg_int8, device, dtype, calc_device=device, model_config=mmdit_cfg)
            self.assertTrue(is_convrot_int8(dit_int8))
            self.assertEqual(dit_int8.first.weight.dtype, dtype)
            self.assertEqual(dit_int8.blocks[0].attn.wq.weight.dtype, torch.int8)
            net_int8, _ = create_network(cfg_int8, plugin, dit_int8)
            net_int8.to(device=device, dtype=dtype)
            self._run_step(dit_int8, net_int8, device, dtype, txtdim=256)
            del net_int8, dit_int8

            # 3) 模拟带 `model.diffusion_model.` 前缀的 ComfyUI 预量化 ConvRot INT8（混合 256/64 groupsize）
            #    在 cfg.convrot_int8=False 时应自动检测并正确剥离 state_dict + convrot_groupsizes 前缀
            prequant_sd: dict[str, torch.Tensor] = {}
            for key, tensor in raw_dit.state_dict().items():
                prefixed = "model.diffusion_model." + key
                if key.startswith("blocks.") and key.endswith(".weight") and tensor.ndim == 2:
                    gs = 64 if ".mlp." in key else 256
                    spec_bytes = json.dumps(
                        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": gs}
                    ).encode("utf-8")
                    prequant_sd[prefixed] = torch.randint(-64, 64, tensor.shape, dtype=torch.int8)
                    prequant_sd[prefixed.replace(".weight", ".weight_scale")] = torch.full(
                        (tensor.shape[0], 1), 0.01, dtype=torch.float32
                    )
                    prequant_sd[prefixed.replace(".weight", ".comfy_quant")] = torch.tensor(
                        list(spec_bytes), dtype=torch.uint8
                    )
                else:
                    prequant_sd[prefixed] = tensor.detach().cpu()

            prequant_path = Path(tmp) / "krea2_raw_int8_convrot.safetensors"
            safetensors.torch.save_file(prequant_sd, str(prequant_path))
            cfg_prequant = TrainConfig(
                arch="krea2",
                pretrained_model_name_or_path=str(prequant_path),
                convrot_int8=False,
                network_module="amecore.lora_krea2",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="blocks",
            )
            dit_pq = plugin.load_dit(cfg_prequant, device, dtype, calc_device=device, model_config=mmdit_cfg)
            self.assertTrue(is_convrot_int8(dit_pq))
            self.assertTrue(plugin._dit_prequant_convrot)
            # 确认混合 groupsize 精准落到对应子模块而非回退到默认值
            self.assertEqual(getattr(dit_pq.blocks[0].mlp.gate, "_convrot_groupsize", None), 64)
            self.assertEqual(getattr(dit_pq.blocks[0].attn.wq, "_convrot_groupsize", None), 256)
            net_pq, _ = create_network(cfg_prequant, plugin, dit_pq)
            net_pq.to(device=device, dtype=dtype)
            self._run_step(dit_pq, net_pq, device, dtype, txtdim=256)
            del net_pq, dit_pq

            # 4) H2D-only + ring + pinned BlockSwap + gradient_checkpointing + skip_blocks=1
            cfg_swap = TrainConfig(
                arch="krea2",
                pretrained_model_name_or_path=str(raw_path),
                blocks_to_swap=2,
                block_swap_h2d_only=True,
                block_swap_ring_size=2,
                use_pinned_memory_for_block_swap=True,
                gradient_checkpointing=True,
                gradient_checkpointing_skip_blocks=1,
                network_module="amecore.lora_krea2",
                network_dim=2,
                network_alpha=2.0,
                krea_target_mode="blocks",
            )
            dit_swap = plugin.load_dit(cfg_swap, torch.device("cpu"), dtype, calc_device=device, model_config=mmdit_cfg)
            swapping = apply_offload_and_checkpointing(dit_swap, cfg_swap, device, supports_backward=True)
            self.assertTrue(swapping)
            net_swap, _ = create_network(cfg_swap, plugin, dit_swap)
            net_swap.to(device=device, dtype=dtype)
            for _ in range(2):
                dit_swap.prepare_block_swap_before_forward()
                self._run_step(dit_swap, net_swap, device, dtype, txtdim=256)
            # 切换推理模式再切回训练模式
            dit_swap.switch_block_swap_for_inference()
            with torch.no_grad():
                img, ctx, t, pos, mask = self._make_inputs(device, dtype, txtdim=256)
                out = dit_swap(img, ctx, t, pos, mask)
                self.assertTrue(torch.isfinite(out).all())
            dit_swap.switch_block_swap_for_training()
            self._run_step(dit_swap, net_swap, device, dtype, txtdim=256)
            del net_swap, dit_swap
            torch.cuda.empty_cache()

    @staticmethod
    def _make_inputs(device: torch.device, dtype: torch.dtype, *, txtdim: int):
        img = torch.randn(1, 4, 4, device=device, dtype=dtype)
        ctx = torch.randn(1, 3, 2, txtdim, device=device, dtype=dtype)
        t = torch.tensor([0.5], device=device, dtype=torch.float32)
        pos = torch.zeros(1, 7, 3, device=device, dtype=torch.float32)
        mask = torch.ones(1, 7, device=device, dtype=torch.bool)
        return img, ctx, t, pos, mask

    def _run_step(self, dit: SingleStreamDiT, net: nn.Module, device: torch.device, dtype: torch.dtype, *, txtdim: int):
        dit.train()
        net.train()
        params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=1e-3)
        opt.zero_grad(set_to_none=True)
        img, ctx, t, pos, mask = self._make_inputs(device, dtype, txtdim=txtdim)
        if getattr(dit, "gradient_checkpointing", False):
            img = img.requires_grad_(True)
            ctx = ctx.requires_grad_(True)
        out = dit(img, ctx, t, pos, mask)
        loss = out.float().square().mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grads = [p.grad for p in params if p.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
        opt.step()

    def test_sharded_dit_quant_detection_and_uncompiled_seq_align_zero(self) -> None:
        from amecore.runtime.quantize import detect_quant_mode, load_quantized_state_dict, resolve_safetensors_files

        mmdit_cfg = _tiny_mmdit_config()
        plugin = Krea2ModelPlugin()
        raw_dit = SingleStreamDiT(mmdit_cfg)
        sd = {k: v.detach().cpu() for k, v in raw_dit.state_dict().items()}
        keys = list(sd.keys())
        mid = len(keys) // 2

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard1 = root / "krea2-00001-of-00002.safetensors"
            shard2 = root / "krea2-00002-of-00002.safetensors"
            safetensors.torch.save_file({k: sd[k] for k in keys[:mid]}, str(shard1))
            safetensors.torch.save_file({k: sd[k] for k in keys[mid:]}, str(shard2))

            self.assertEqual(resolve_safetensors_files(shard1), [str(shard1), str(shard2)])
            loaded = load_quantized_state_dict(shard1, plugin.quantize_scope(), mode="none", calc_device="cpu")
            self.assertEqual(set(loaded.state_dict.keys()), set(sd.keys()))

            # 未开启 compile 时 seq_align 应为 0（避免无用 padding 破坏无掩码 FA2）；开启 compile 时生效
            cfg_no_compile = TrainConfig(arch="krea2", pretrained_model_name_or_path=str(shard1), compile=False)
            dit_no_compile = plugin.load_dit(cfg_no_compile, "cpu", torch.float32, calc_device="cpu", model_config=mmdit_cfg)
            self.assertEqual(dit_no_compile.seq_align, 0)

            cfg_compile = TrainConfig(
                arch="krea2",
                pretrained_model_name_or_path=str(shard1),
                compile=True,
                compile_seq_align=128,
            )
            dit_compile = plugin.load_dit(cfg_compile, "cpu", torch.float32, calc_device="cpu", model_config=mmdit_cfg)
            self.assertEqual(dit_compile.seq_align, 128)

            # 第 2 分片含 comfy_quant 时应被自动识别为 convrot_int8
            q_shard1 = root / "quant-00001-of-00002.safetensors"
            q_shard2 = root / "quant-00002-of-00002.safetensors"
            safetensors.torch.save_file({"first.weight": torch.zeros(4, 4)}, str(q_shard1))
            spec_bytes = json.dumps({"format": "int8_tensorwise", "convrot": True}).encode("utf-8")
            safetensors.torch.save_file(
                {"blocks.0.attn.wq.comfy_quant": torch.tensor(list(spec_bytes), dtype=torch.uint8)},
                str(q_shard2),
            )
            self.assertEqual(detect_quant_mode(TrainConfig(arch="krea2"), q_shard1), "convrot_int8")

    def test_quantized_dit_casts_unquantized_layers_for_fp16_and_fp32_forward(self) -> None:
        from amecore.runtime.quantize import cast_unquantized_tensors

        # 1) 纯函数契约：1-byte 量化权重始终保留；convrot_int8 保持 .scale_weight 为 FP32；fp8_scaled 对齐 .scale_weight
        fp8_sd = {
            "blocks.0.attn.wq.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn),
            "blocks.0.attn.wq.scale_weight": torch.ones(1, dtype=torch.bfloat16),
            "first.weight": torch.ones(4, 4, dtype=torch.bfloat16),
            "meta_tag": torch.tensor([1, 2], dtype=torch.uint8),
        }
        cast_unquantized_tensors(fp8_sd, torch.float16, mode="fp8_scaled")
        self.assertEqual(fp8_sd["blocks.0.attn.wq.weight"].dtype, torch.float8_e4m3fn)
        self.assertEqual(fp8_sd["blocks.0.attn.wq.scale_weight"].dtype, torch.float16)
        self.assertEqual(fp8_sd["first.weight"].dtype, torch.float16)
        self.assertEqual(fp8_sd["meta_tag"].dtype, torch.uint8)

        int8_sd = {
            "blocks.0.attn.wq.weight": torch.zeros(4, 4, dtype=torch.int8),
            "blocks.0.attn.wq.scale_weight": torch.ones(4, 1, dtype=torch.float32),
            "first.weight": torch.ones(4, 4, dtype=torch.bfloat16),
        }
        cast_unquantized_tensors(int8_sd, torch.float16, mode="convrot_int8")
        self.assertEqual(int8_sd["blocks.0.attn.wq.weight"].dtype, torch.int8)
        self.assertEqual(int8_sd["blocks.0.attn.wq.scale_weight"].dtype, torch.float32)
        self.assertEqual(int8_sd["first.weight"].dtype, torch.float16)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA 不可用，跳过 GPU 量化 FP16/FP32 前向实测")
    def test_cuda_quantized_dit_casts_unquantized_layers_for_fp16_and_fp32_forward(self) -> None:
        # BF16 checkpoint 在 fp8_scaled / convrot_int8 模式下以 fp16 与 fp32 加载并真实前向，无 dtype mismatch
        device = torch.device("cuda")
        plugin = Krea2ModelPlugin()
        mmdit_cfg = _tiny_mmdit_config(layers=2, features=256, txtdim=256, heads=4, kvheads=2)
        torch.manual_seed(23)
        bf16_dit = SingleStreamDiT(mmdit_cfg, attn_mode="torch", seq_align=0).to(dtype=torch.bfloat16)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "bf16_krea2.safetensors"
            safetensors.torch.save_file(bf16_dit.state_dict(), str(ckpt))

            for mode_flag in ("fp8_scaled", "convrot_int8"):
                for target_dtype in (torch.float16, torch.float32):
                    with self.subTest(mode=mode_flag, dtype=target_dtype):
                        cfg = TrainConfig(
                            arch="krea2",
                            pretrained_model_name_or_path=str(ckpt),
                            fp8_scaled=(mode_flag == "fp8_scaled"),
                            convrot_int8=(mode_flag == "convrot_int8"),
                        )
                        dit = plugin.load_dit(
                            cfg,
                            device,
                            target_dtype,
                            calc_device=device,
                            model_config=mmdit_cfg,
                        ).eval()
                        self.assertEqual(dit.first.weight.dtype, target_dtype)
                        self.assertTrue(all(p.dtype == target_dtype for p in dit.last.parameters()))
                        if mode_flag == "fp8_scaled":
                            self.assertEqual(dit.blocks[0].attn.wq.weight.dtype, torch.float8_e4m3fn)
                            self.assertEqual(dit.blocks[0].attn.wq.scale_weight.dtype, target_dtype)
                        else:
                            self.assertEqual(dit.blocks[0].attn.wq.weight.dtype, torch.int8)
                            self.assertEqual(dit.blocks[0].attn.wq.scale_weight.dtype, torch.float32)

                        img, ctx, t, pos, mask = self._make_inputs(device, target_dtype, txtdim=256)
                        with torch.no_grad():
                            out = dit(img, ctx, t, pos, mask)
                        self.assertEqual(out.dtype, target_dtype)
                        self.assertTrue(torch.isfinite(out).all())
                        del dit
                        torch.cuda.empty_cache()

    def test_disk_cached_te_uses_live_caption_dropout_rate(self) -> None:
        from types import SimpleNamespace
        from amecore.bridge.sd_dataset import SDDatasetProvider

        plugin = Krea2ModelPlugin()
        mmdit_cfg = _tiny_mmdit_config(layers=1, features=32, txtdim=8, heads=2, kvheads=2)
        dit = SingleStreamDiT(mmdit_cfg, attn_mode="torch", seq_align=0).train()

        cond_embeds = torch.full((1, 2, int(mmdit_cfg.txtlayers) * int(mmdit_cfg.txtdim)), 3.0)
        cond_mask = torch.ones((1, 2), dtype=torch.int32)
        uncond_embeds = torch.full((1, 2, int(mmdit_cfg.txtlayers) * int(mmdit_cfg.txtdim)), -7.0)
        uncond_mask = torch.ones((1, 2), dtype=torch.int32)

        def _make_provider(live_dropout: float) -> SDDatasetProvider:
            subset = SimpleNamespace(image_dir="10_subj", caption_dropout_rate=live_dropout, custom_attributes={})
            ds_group = SimpleNamespace(datasets=[SimpleNamespace(subsets=[subset])])
            return SDDatasetProvider(
                ds_group,
                None,
                cfg=TrainConfig(arch="krea2", caption_dropout_rate=live_dropout),
                use_user_config=False,
            )

        # 场景 1：旧磁盘缓存写入了 0.0，但当前训练改为 1.0 -> 必须实时生效并替换为 uncond_embeds
        raw_cached_zero = {
            "text_encoder_outputs_list": [
                cond_embeds,
                cond_mask,
                uncond_embeds,
                uncond_mask,
                torch.tensor([0.0], dtype=torch.float32),
            ],
            "subset_indices": [(0, 0)],
        }
        batch_drop = _make_provider(1.0).to_batch(raw_cached_zero)
        ctx_drop, _ = plugin._resolve_batch_text(dit, batch_drop, torch.device("cpu"), torch.float32)
        self.assertTrue(torch.allclose(ctx_drop, torch.full_like(ctx_drop, -7.0)))

        # 场景 2：旧磁盘缓存写入了 1.0，但当前训练改为 0.0 -> 必须实时关闭 dropout 并保留 cond_embeds
        raw_cached_one = {
            "text_encoder_outputs_list": [
                cond_embeds,
                cond_mask,
                uncond_embeds,
                uncond_mask,
                torch.tensor([1.0], dtype=torch.float32),
            ],
            "subset_indices": [(0, 0)],
        }
        batch_keep = _make_provider(0.0).to_batch(raw_cached_one)
        ctx_keep, _ = plugin._resolve_batch_text(dit, batch_keep, torch.device("cpu"), torch.float32)
        self.assertTrue(torch.allclose(ctx_keep, torch.full_like(ctx_keep, 3.0)))


if __name__ == "__main__":
    unittest.main()
