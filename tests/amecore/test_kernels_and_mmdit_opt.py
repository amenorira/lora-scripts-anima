"""纯算子层（amecore/kernels）、原生 LoRA 融合与 Krea 2 MMDiT 去转置/融合算子测试。"""
from __future__ import annotations

import ast
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from amecore.kernels import (
    HAS_TRITON,
    fused_gate_residual_add,
    fused_lora_linear,
    fused_mul_sigmoid,
    fused_rms_norm,
    fused_rms_norm_modulate,
    fused_rope_apply,
    fused_swiglu,
)
import amecore.kernels._common as kernels_common
from amecore.models.krea2.mmdit import (
    PositionalEncoding,
    SingleMMDiTConfig,
    SingleStreamDiT,
    rope,
    ropeapply,
)
from amecore.network.lora import LoRAModule, LoRANetwork


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _tiny_cfg(layers: int = 2) -> SingleMMDiTConfig:
    return SingleMMDiTConfig(
        features=64,
        tdim=16,
        txtdim=32,
        heads=4,
        multiplier=2,
        layers=layers,
        patch=1,
        channels=4,
        kvheads=2,
        txtlayers=2,
        txtheads=2,
        txtkvheads=1,
    )


class TestKernelLayerIsolation(unittest.TestCase):
    """验证 amecore/kernels/ 零业务耦合与跨平台（无 NVIDIA 专属 PTX/inline_asm）。"""

    def test_zero_coupling_and_portable_triton_ops(self) -> None:
        kernels_dir = Path(__file__).resolve().parents[2] / "amecore" / "kernels"
        py_files = sorted(kernels_dir.glob("*.py"))
        self.assertTrue(py_files)

        forbidden_prefixes = (
            "amecore.config",
            "amecore.models",
            "amecore.bridge",
            "amecore.runtime",
            "amecore.network",
            "backend",
        )
        for path in py_files:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(
                        node.attr,
                        ("inline_asm", "inline_asm_elementwise"),
                        f"Forbidden inline asm attribute in {path.name}",
                    )
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in forbidden_prefixes:
                            self.assertFalse(
                                alias.name == bad or alias.name.startswith(bad + "."),
                                f"{path.name} imports forbidden module {alias.name}",
                            )
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    for bad in forbidden_prefixes:
                        self.assertFalse(
                            node.module == bad or node.module.startswith(bad + "."),
                            f"{path.name} imports forbidden module {node.module}",
                        )


class TestFusedOpsEquivalence(unittest.TestCase):
    """验证所有融合算子在 CPU 回退、CUDA HAS_TRITON=False 回退与 CUDA Triton 路径的前反向数值等价。"""

    def _modes(self) -> list[tuple[str, torch.device, torch.dtype, bool]]:
        modes: list[tuple[str, torch.device, torch.dtype, bool]] = [
            ("cpu_fp32_fallback", torch.device("cpu"), torch.float32, False),
        ]
        if torch.cuda.is_available():
            modes.append(("cuda_bf16_fallback", torch.device("cuda"), torch.bfloat16, False))
            if HAS_TRITON:
                modes.append(("cuda_bf16_triton", torch.device("cuda"), torch.bfloat16, True))
                modes.append(("cuda_fp32_triton", torch.device("cuda"), torch.float32, True))
        return modes

    def test_swiglu_and_mul_sigmoid(self) -> None:
        for label, device, dtype, use_triton in self._modes():
            with self.subTest(mode=label), patch.object(kernels_common, "HAS_TRITON", use_triton):
                torch.manual_seed(11)
                a = torch.randn(2, 37, 256, device=device, dtype=dtype)
                b = torch.randn(2, 37, 256, device=device, dtype=dtype)
                go = torch.randn_like(a)

                # SwiGLU
                a1, b1 = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
                y1 = F.silu(a1) * b1
                y1.backward(go)

                a2, b2 = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
                y2 = fused_swiglu(a2, b2)
                y2.backward(go)

                min_cos = 0.99999 if dtype == torch.bfloat16 else 0.999999
                self.assertGreaterEqual(_cos_sim(y1, y2), min_cos)
                self.assertGreaterEqual(_cos_sim(a1.grad, a2.grad), min_cos)
                self.assertGreaterEqual(_cos_sim(b1.grad, b2.grad), min_cos)

                # Mul-Sigmoid
                x1, g1 = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
                m1 = x1 * F.sigmoid(g1)
                m1.backward(go)

                x2, g2 = a.clone().requires_grad_(True), b.clone().requires_grad_(True)
                m2 = fused_mul_sigmoid(x2, g2)
                m2.backward(go)

                self.assertGreaterEqual(_cos_sim(m1, m2), min_cos)
                self.assertGreaterEqual(_cos_sim(x1.grad, x2.grad), min_cos)
                self.assertGreaterEqual(_cos_sim(g1.grad, g2.grad), min_cos)

    def test_rms_norm_and_modulate_and_gate_res_add(self) -> None:
        for label, device, dtype, use_triton in self._modes():
            with self.subTest(mode=label), patch.object(kernels_common, "HAS_TRITON", use_triton):
                torch.manual_seed(22)
                min_cos = 0.99999 if dtype == torch.bfloat16 else 0.999999

                # 4D QKNorm (frozen weight & trainable weight)
                q = torch.randn(2, 19, 8, 128, device=device, dtype=dtype)
                w_q = torch.randn(128, device=device, dtype=torch.float32) * 0.1
                gq = torch.randn_like(q)
                for w_grad in (False, True):
                    q1 = q.clone().requires_grad_(True)
                    w1 = w_q.clone().requires_grad_(w_grad)
                    y1 = F.rms_norm(q1.float(), (128,), weight=(w1.float() + 1.0), eps=1e-5).to(dtype)
                    y1.backward(gq)

                    q2 = q.clone().requires_grad_(True)
                    w2 = w_q.clone().requires_grad_(w_grad)
                    y2 = fused_rms_norm(q2, w2, 1e-5)
                    y2.backward(gq)

                    self.assertGreaterEqual(_cos_sim(y1, y2), min_cos)
                    self.assertGreaterEqual(_cos_sim(q1.grad, q2.grad), min_cos)
                    if w_grad:
                        self.assertGreaterEqual(_cos_sim(w1.grad, w2.grad), min_cos)

                # 3D RMSNorm + AdaLN (B=2, non-power-of-two D=192)
                x = torch.randn(2, 41, 192, device=device, dtype=dtype)
                w = torch.randn(192, device=device, dtype=dtype) * 0.1
                ms = torch.randn(2, 1, 192, device=device, dtype=dtype) * 0.1
                msh = torch.randn(2, 1, 192, device=device, dtype=dtype) * 0.1
                gx = torch.randn_like(x)
                for w_grad, mod_grad in ((False, True), (True, True), (False, False)):
                    x1 = x.clone().requires_grad_(True)
                    w1 = w.clone().requires_grad_(w_grad)
                    ms1 = ms.clone().requires_grad_(mod_grad)
                    msh1 = msh.clone().requires_grad_(mod_grad)
                    norm1 = F.rms_norm(x1.float(), (192,), weight=(w1.float() + 1.0), eps=1e-5).to(dtype)
                    y1 = (1.0 + ms1) * norm1 + msh1
                    y1.backward(gx)

                    x2 = x.clone().requires_grad_(True)
                    w2 = w.clone().requires_grad_(w_grad)
                    ms2 = ms.clone().requires_grad_(mod_grad)
                    msh2 = msh.clone().requires_grad_(mod_grad)
                    y2 = fused_rms_norm_modulate(x2, w2, 1e-5, ms2, msh2)
                    y2.backward(gx)

                    self.assertGreaterEqual(_cos_sim(y1, y2), min_cos)
                    self.assertGreaterEqual(_cos_sim(x1.grad, x2.grad), min_cos)
                    if w_grad:
                        self.assertGreaterEqual(_cos_sim(w1.grad, w2.grad), min_cos)
                    if mod_grad:
                        self.assertGreaterEqual(_cos_sim(ms1.grad, ms2.grad), min_cos)
                        self.assertGreaterEqual(_cos_sim(msh1.grad, msh2.grad), min_cos)

                # Gate Residual Add
                y_res = torch.randn_like(x)
                gate = torch.randn(2, 1, 192, device=device, dtype=dtype) * 0.2
                for g_grad in (False, True):
                    x1, yr1 = x.clone().requires_grad_(True), y_res.clone().requires_grad_(True)
                    g1 = gate.clone().requires_grad_(g_grad)
                    o1 = x1 + g1 * yr1
                    o1.backward(gx)

                    x2, yr2 = x.clone().requires_grad_(True), y_res.clone().requires_grad_(True)
                    g2 = gate.clone().requires_grad_(g_grad)
                    o2 = fused_gate_residual_add(x2, yr2, g2)
                    o2.backward(gx)

                    self.assertGreaterEqual(_cos_sim(o1, o2), min_cos)
                    self.assertGreaterEqual(_cos_sim(x1.grad, x2.grad), min_cos)
                    self.assertGreaterEqual(_cos_sim(yr1.grad, yr2.grad), min_cos)
                    if g_grad:
                        self.assertGreaterEqual(_cos_sim(g1.grad, g2.grad), min_cos)

    def test_gate_res_add_mixed_dtype_preserves_x_dtype(self) -> None:
        mixed_modes: list[tuple[str, torch.device, bool]] = [
            ("cpu_fallback", torch.device("cpu"), False),
        ]
        if torch.cuda.is_available():
            mixed_modes.append(("cuda_fallback", torch.device("cuda"), False))
            if HAS_TRITON:
                mixed_modes.append(("cuda_triton", torch.device("cuda"), True))

        for label, device, use_triton in mixed_modes:
            with self.subTest(mode=label), patch.object(kernels_common, "HAS_TRITON", use_triton):
                torch.manual_seed(29)
                x = torch.randn(2, 17, 128, device=device, dtype=torch.bfloat16)
                y = torch.randn(2, 17, 128, device=device, dtype=torch.bfloat16)
                gate = torch.randn(2, 1, 128, device=device, dtype=torch.float32) * 0.25
                go = torch.randn_like(x)

                x1 = x.clone().requires_grad_(True)
                y1 = y.clone().requires_grad_(True)
                g1 = gate.clone().requires_grad_(True)
                ref = (x1.float() + g1.float() * y1.float()).to(x1.dtype)
                ref.backward(go)

                x2 = x.clone().requires_grad_(True)
                y2 = y.clone().requires_grad_(True)
                g2 = gate.clone().requires_grad_(True)
                out = fused_gate_residual_add(x2, y2, g2)
                self.assertEqual(out.dtype, torch.bfloat16)
                out.backward(go)

                self.assertEqual(x2.grad.dtype, torch.bfloat16)
                self.assertEqual(y2.grad.dtype, torch.bfloat16)
                self.assertEqual(g2.grad.dtype, torch.float32)
                self.assertGreaterEqual(_cos_sim(ref, out), 0.99999)
                self.assertGreaterEqual(_cos_sim(x1.grad, x2.grad), 0.99999)
                self.assertGreaterEqual(_cos_sim(y1.grad, y2.grad), 0.99999)
                self.assertGreaterEqual(_cos_sim(g1.grad, g2.grad), 0.99999)

    def test_rope_matches_legacy_2x2_matrix_exact(self) -> None:
        for label, device, dtype, use_triton in self._modes():
            with self.subTest(mode=label), patch.object(kernels_common, "HAS_TRITON", use_triton):
                torch.manual_seed(33)
                B, L, Hq, Hk, D = 2, 29, 8, 2, 128
                axes = [D - 12 * (D // 16), 6 * (D // 16), 6 * (D // 16)]
                pos = torch.randint(0, 64, (B, L, 3), device=device).float()
                q = torch.randn(B, L, Hq, D, device=device, dtype=dtype)
                k = torch.randn(B, L, Hk, D, device=device, dtype=dtype)
                gq = torch.randn_like(q)
                gk = torch.randn_like(k)

                # 旧 2x2 矩阵 + [B, H, L, D] 转置参考
                freqs_legacy = torch.cat([rope(pos[..., i], d, theta=1e3) for i, d in enumerate(axes)], dim=-3)
                q1 = q.clone().requires_grad_(True)
                k1 = k.clone().requires_grad_(True)
                rq1, rk1 = ropeapply(q1.transpose(1, 2), k1.transpose(1, 2), freqs_legacy)
                rq1, rk1 = rq1.transpose(1, 2), rk1.transpose(1, 2)
                (rq1 * gq).sum().add((rk1 * gk).sum()).backward()

                # 新 (cos, sin) + [B, L, H, D] 零转置路径
                pe = PositionalEncoding(D * Hq, axes, theta=1e3)
                cos, sin = pe(pos)
                self.assertEqual(cos.shape, (B, L, D // 2))
                self.assertEqual(sin.shape, (B, L, D // 2))
                q2 = q.clone().requires_grad_(True)
                k2 = k.clone().requires_grad_(True)
                rq2, rk2 = fused_rope_apply(q2, k2, cos, sin)
                (rq2 * gq).sum().add((rk2 * gk).sum()).backward()

                min_cos = 0.99999 if dtype == torch.bfloat16 else 0.999999
                self.assertGreaterEqual(_cos_sim(rq1, rq2), min_cos)
                self.assertGreaterEqual(_cos_sim(rk1, rk2), min_cos)
                self.assertGreaterEqual(_cos_sim(q1.grad, q2.grad), min_cos)
                self.assertGreaterEqual(_cos_sim(k1.grad, k2.grad), min_cos)


class TestFusedNativeLoRA(unittest.TestCase):
    """验证原生 LoRA 融合路径与 dropout/autocast/Conv2d/live.py 契约。"""

    def test_fused_lora_forward_backward_and_autocast(self) -> None:
        devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
        for device in devices:
            dtypes = [torch.float32] if device.type == "cpu" else [torch.bfloat16, torch.float32]
            for dtype in dtypes:
                for scale in (1.0, 0.5):
                    with self.subTest(device=device.type, dtype=dtype, scale=scale):
                        torch.manual_seed(44)
                        x = torch.randn(2, 17, 64, device=device, dtype=dtype)
                        org_out = torch.randn(2, 17, 96, device=device, dtype=dtype)
                        down_w = torch.randn(8, 64, device=device, dtype=dtype) * 0.05
                        up_w = torch.randn(96, 8, device=device, dtype=dtype) * 0.05
                        go = torch.randn_like(org_out)

                        x1, o1 = x.clone().requires_grad_(True), org_out.clone().requires_grad_(True)
                        dw1, uw1 = down_w.clone().requires_grad_(True), up_w.clone().requires_grad_(True)
                        y1 = o1 + F.linear(F.linear(x1, dw1), uw1) * scale
                        y1.backward(go)

                        x2, o2 = x.clone().requires_grad_(True), org_out.clone().requires_grad_(True)
                        dw2, uw2 = down_w.clone().requires_grad_(True), up_w.clone().requires_grad_(True)
                        y2 = fused_lora_linear(o2, x2, dw2, uw2, scale)
                        y2.backward(go)

                        min_cos = 0.99999 if dtype == torch.bfloat16 else 0.999999
                        self.assertGreaterEqual(_cos_sim(y1, y2), min_cos)
                        self.assertGreaterEqual(_cos_sim(o1.grad, o2.grad), min_cos)
                        self.assertGreaterEqual(_cos_sim(x1.grad, x2.grad), min_cos)
                        self.assertGreaterEqual(_cos_sim(dw1.grad, dw2.grad), min_cos)
                        self.assertGreaterEqual(_cos_sim(uw1.grad, uw2.grad), min_cos)

    def test_lora_module_contracts_dropouts_conv_and_autocast(self) -> None:
        torch.manual_seed(55)
        linear = nn.Linear(32, 48)
        linear.requires_grad_(False)
        lora = LoRAModule("lora_unet_lin", linear, multiplier=0.75, lora_dim=4, alpha=2.0)
        with torch.no_grad():
            lora.lora_up.weight.normal_(0.0, 0.05)
        lora.apply_to()

        # 外部契约：state_dict / org_forward / _org_module_ref
        self.assertEqual(set(lora.state_dict().keys()), {"lora_down.weight", "lora_up.weight", "alpha"})
        self.assertTrue(callable(lora.org_forward))
        self.assertIs(lora._org_module_ref[0], linear)

        x = torch.randn(2, 9, 32, requires_grad=True)
        out = linear(x)
        expected = lora.org_forward(x) + lora.lora_up(lora.lora_down(x)) * (0.75 * 0.5)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)

        # dropout / rank_dropout 路径正常工作
        linear_d = nn.Linear(32, 48)
        lora_d = LoRAModule(
            "lora_unet_drop",
            linear_d,
            multiplier=1.0,
            lora_dim=4,
            alpha=2.0,
            dropout=0.2,
            rank_dropout=0.25,
        )
        with torch.no_grad():
            lora_d.lora_up.weight.normal_(0.0, 0.05)
        lora_d.apply_to()
        lora_d.train()
        y_d = linear_d(torch.randn(2, 9, 32, requires_grad=True))
        y_d.square().mean().backward()
        self.assertIsNotNone(lora_d.lora_down.weight.grad)
        self.assertIsNotNone(lora_d.lora_up.weight.grad)

        # Conv2d 路径正常工作
        conv = nn.Conv2d(8, 12, 3, padding=1)
        lora_c = LoRAModule("lora_unet_conv", conv, multiplier=0.5, lora_dim=2, alpha=2.0)
        with torch.no_grad():
            lora_c.lora_up.weight.normal_(0.0, 0.05)
        lora_c.apply_to()
        yc = conv(torch.randn(1, 8, 6, 6, requires_grad=True))
        yc.square().mean().backward()
        self.assertIsNotNone(lora_c.lora_up.weight.grad)

        # CUDA autocast(bf16) + FP32 LoRA 权重兼容性
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            lin_ac = nn.Linear(32, 48, device=dev, dtype=torch.bfloat16)
            lin_ac.requires_grad_(False)
            lora_ac = LoRAModule("lora_unet_ac", lin_ac, multiplier=0.8, lora_dim=4, alpha=2.0).to(
                device=dev, dtype=torch.float32
            )
            with torch.no_grad():
                lora_ac.lora_up.weight.normal_(0.0, 0.05)
            lora_ac.apply_to()
            x_ac = torch.randn(2, 11, 32, device=dev, dtype=torch.bfloat16, requires_grad=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y_ac = lin_ac(x_ac)
            self.assertEqual(y_ac.dtype, torch.bfloat16)
            y_ac.float().square().mean().backward()
            self.assertIsNotNone(lora_ac.lora_down.weight.grad)
            self.assertIsNotNone(lora_ac.lora_up.weight.grad)
            self.assertTrue(torch.isfinite(lora_ac.lora_up.weight.grad).all())


class TestKrea2MMDiTIntegration(unittest.TestCase):
    """验证 SingleStreamDiT 整网在 Triton/回退路径一致、检查点模式兼容与 torch.compile 零 graph break。"""

    @unittest.skipUnless(torch.cuda.is_available() and HAS_TRITON, "需要 CUDA + Triton")
    def test_mmdit_triton_vs_fallback_exact_equivalence_and_lora(self) -> None:
        device = torch.device("cuda")
        cfg = _tiny_cfg(layers=2)
        for dtype, out_thr, grad_thr in (
            (torch.float32, 0.999999, 0.999999),
            (torch.bfloat16, 0.99999, 0.9995),
        ):
            with self.subTest(dtype=dtype):
                torch.manual_seed(66)
                base_sd = (
                    SingleStreamDiT(cfg, attn_mode="torch", seq_align=0).to(device=device, dtype=dtype).state_dict()
                )
                img = torch.randn(2, 9, 4, device=device, dtype=dtype)
                ctx = torch.randn(2, 5, 2, 32, device=device, dtype=dtype)
                t = torch.tensor([0.25, 0.75], device=device, dtype=torch.float32)
                pos = torch.randint(0, 16, (2, 14, 3), device=device).float()
                mask = torch.ones(2, 14, device=device, dtype=torch.bool)
                mask[0, -2:] = False

                def run(use_triton: bool):
                    with patch.object(kernels_common, "HAS_TRITON", use_triton):
                        dit = SingleStreamDiT(cfg, attn_mode="torch", seq_align=0).to(device=device, dtype=dtype).train()
                        dit.load_state_dict(base_sd)
                        net = LoRANetwork(dit, lora_dim=4, alpha=2.0, multiplier=0.75)
                        net.apply_to(None, dit, apply_text_encoder=False, apply_unet=True)
                        net.to(device=device, dtype=dtype)
                        torch.manual_seed(77)
                        with torch.no_grad():
                            for m in net.unet_loras:
                                m.lora_down.weight.normal_(0.0, 0.05)
                                m.lora_up.weight.normal_(0.0, 0.05)
                        out = dit(img.clone().requires_grad_(True), ctx.clone().requires_grad_(True), t, pos, mask)
                        out.float().square().mean().backward()
                        grads = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}
                        return out.detach(), grads

                out_fb, grads_fb = run(False)
                out_tr, grads_tr = run(True)

                self.assertGreaterEqual(_cos_sim(out_fb, out_tr), out_thr)
                self.assertEqual(set(grads_fb.keys()), set(grads_tr.keys()))
                for name in grads_fb:
                    self.assertGreaterEqual(
                        _cos_sim(grads_fb[name], grads_tr[name]),
                        grad_thr,
                        f"LoRA grad mismatch on {name}",
                    )

    @unittest.skipUnless(torch.cuda.is_available() and HAS_TRITON, "需要 CUDA + Triton")
    def test_checkpointing_unsloth_and_compile_fullgraph(self) -> None:
        device = torch.device("cuda")
        dtype = torch.bfloat16
        cfg = _tiny_cfg(layers=2)
        torch.manual_seed(88)
        dit = SingleStreamDiT(cfg, attn_mode="torch", seq_align=16).to(device=device, dtype=dtype).train()
        dit.enable_gradient_checkpointing(unsloth_offload=True)

        img = torch.randn(1, 4, 4, device=device, dtype=dtype, requires_grad=True)
        ctx = torch.randn(1, 3, 2, 32, device=device, dtype=dtype, requires_grad=True)
        t = torch.tensor([0.5], device=device, dtype=torch.float32)
        pos = torch.randint(0, 8, (1, 7, 3), device=device).float()
        mask = torch.ones(1, 7, device=device, dtype=torch.bool)
        out = dit(img, ctx, t, pos, mask)
        out.float().square().mean().backward()
        self.assertTrue(torch.isfinite(out).all())
        self.assertIsNotNone(img.grad)
        self.assertTrue(torch.isfinite(img.grad).all())

        # torch.compile(fullgraph=True) 验证所有自定义核串联零 graph break
        def fused_pipeline(x, g, u, w, ms, msh, rg, q, k, cos, sin, org, dw, uw):
            h = fused_rms_norm_modulate(x, w, 1e-5, ms, msh)
            q2, k2 = fused_rope_apply(q, k, cos, sin)
            s = fused_swiglu(g, u)
            m = fused_mul_sigmoid(h, h)
            r = fused_gate_residual_add(x, m, rg)
            lo = fused_lora_linear(org, r, dw, uw, 0.5)
            return lo.sum() + q2.sum() + k2.sum() + s.sum()

        compiled = torch.compile(fused_pipeline, fullgraph=True)
        x_c = torch.randn(1, 16, 64, device=device, dtype=dtype, requires_grad=True)
        g_c = torch.randn(1, 16, 128, device=device, dtype=dtype, requires_grad=True)
        u_c = torch.randn(1, 16, 128, device=device, dtype=dtype, requires_grad=True)
        w_c = torch.randn(64, device=device, dtype=dtype, requires_grad=True)
        ms_c = torch.randn(1, 1, 64, device=device, dtype=dtype, requires_grad=True)
        msh_c = torch.randn(1, 1, 64, device=device, dtype=dtype, requires_grad=True)
        rg_c = torch.randn(1, 1, 64, device=device, dtype=dtype, requires_grad=True)
        q_c = torch.randn(1, 16, 4, 32, device=device, dtype=dtype, requires_grad=True)
        k_c = torch.randn(1, 16, 2, 32, device=device, dtype=dtype, requires_grad=True)
        cos_c = torch.ones(1, 16, 16, device=device, dtype=torch.float32)
        sin_c = torch.zeros(1, 16, 16, device=device, dtype=torch.float32)
        org_c = torch.randn(1, 16, 64, device=device, dtype=dtype, requires_grad=True)
        dw_c = torch.randn(4, 64, device=device, dtype=dtype, requires_grad=True)
        uw_c = torch.randn(64, 4, device=device, dtype=dtype, requires_grad=True)

        loss = compiled(x_c, g_c, u_c, w_c, ms_c, msh_c, rg_c, q_c, k_c, cos_c, sin_c, org_c, dw_c, uw_c)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(x_c.grad).all())
        self.assertTrue(torch.isfinite(dw_c.grad).all())


if __name__ == "__main__":
    unittest.main()
