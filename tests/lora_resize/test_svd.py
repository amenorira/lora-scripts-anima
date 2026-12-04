from __future__ import annotations

import unittest

import torch

from backend.lora_resize import layers, svd


class TestLoraResizeSVD(unittest.TestCase):

    def test_qr_vs_merged_svd_equivalence_and_rank_up_cap_alignment(self) -> None:
        torch.manual_seed(7)
        down = torch.randn(16, 64, dtype=torch.float32)
        up = torch.randn(48, 16, dtype=torch.float32)

        res_qr = svd.extract_linear(down, up, 8, None, None, "cpu", scale=1.0, svd_method="qr")
        res_mg = svd.extract_linear(down, up, 8, None, None, "cpu", scale=1.0, svd_method="merged")
        w_qr = res_qr["lora_up"] @ res_qr["lora_down"]
        w_mg = res_mg["lora_up"] @ res_mg["lora_down"]
        self.assertTrue(torch.allclose(w_qr, w_mg, atol=1e-4, rtol=1e-4))
        self.assertAlmostEqual(res_qr["fro_retained"], res_mg["fro_retained"], places=5)

        # Conv2d equivalence
        c_down = torch.randn(12, 16, 3, 3, dtype=torch.float32)
        c_up = torch.randn(24, 12, 1, 1, dtype=torch.float32)
        c_qr = svd.extract_conv(c_down, c_up, 6, None, None, "cpu", scale=1.0, svd_method="qr")
        c_mg = svd.extract_conv(c_down, c_up, 6, None, None, "cpu", scale=1.0, svd_method="merged")
        cw_qr = c_qr["lora_up"].reshape(24, 6) @ c_qr["lora_down"].reshape(6, -1)
        cw_mg = c_mg["lora_up"].reshape(24, 6) @ c_mg["lora_down"].reshape(6, -1)
        self.assertTrue(torch.allclose(cw_qr, cw_mg, atol=1e-4, rtol=1e-4))

        # Rank padding when new_rank > old_rank within min(out_dim, in_dim)
        pad_qr = svd.extract_linear(down, up, 24, None, None, "cpu", scale=1.0, svd_method="qr")
        self.assertEqual(pad_qr["lora_down"].shape, (24, 64))
        self.assertEqual(pad_qr["lora_up"].shape, (48, 24))
        self.assertTrue(torch.allclose(pad_qr["lora_up"] @ pad_qr["lora_down"], up @ down, atol=1e-4))
        self.assertGreater(float(pad_qr["lora_down"][16:].norm()), 1.0)

        # Rank-up cap alignment when out_dim < new_rank <= in_dim (both QR and merged cap at min(out_dim, in_dim)=12)
        narrow_down = torch.randn(8, 64, dtype=torch.float32)
        narrow_up = torch.randn(12, 8, dtype=torch.float32)
        cap_qr = svd.extract_linear(narrow_down, narrow_up, 24, None, None, "cpu", scale=1.0, svd_method="qr")
        cap_mg = svd.extract_linear(narrow_down, narrow_up, 24, None, None, "cpu", scale=1.0, svd_method="merged")
        self.assertEqual(cap_qr["new_rank"], 12)
        self.assertEqual(cap_mg["new_rank"], 12)
        self.assertEqual(cap_qr["lora_down"].shape, (12, 64))
        self.assertEqual(cap_qr["lora_up"].shape, (12, 12))

    def test_dynamic_methods_and_zero_fallback(self) -> None:
        S = torch.tensor([10.0, 5.0, 2.0, 1.0, 0.5, 0.1], dtype=torch.float32)

        r_fro = svd.rank_resize(S, rank=6, dynamic_method="sv_fro", dynamic_param=0.95, scale=0.5)
        self.assertGreaterEqual(r_fro["fro_retained"], 0.95)
        self.assertEqual(r_fro["new_alpha"], 0.5 * r_fro["new_rank"])

        r_cum = svd.rank_resize(S, rank=6, dynamic_method="sv_cumulative", dynamic_param=0.90, scale=1.0)
        self.assertGreaterEqual(r_cum["sum_retained"], 0.90)

        r_rat = svd.rank_resize(S, rank=6, dynamic_method="sv_ratio", dynamic_param=5.0, scale=1.0)
        self.assertEqual(r_rat["new_rank"], 2)

        r_cap = svd.rank_resize(S, rank=2, dynamic_method="sv_fro", dynamic_param=0.9999, scale=1.0)
        self.assertEqual(r_cap["new_rank"], 2)

        S_zero = torch.zeros(8, dtype=torch.float32)
        r_zero = svd.rank_resize(S_zero, rank=8, dynamic_method="sv_fro", dynamic_param=0.95, scale=1.0)
        self.assertEqual(r_zero["new_rank"], 1)
        self.assertTrue(r_zero["zero_fallback"])

    def test_merged_svd_lowrank_preserves_full_spectrum_and_uses_thin_exact_svd(self) -> None:
        torch.manual_seed(123)
        # Reproduces the report scenario: source rank 64 on >2048x>2048 matrix, target cap 8, sv_fro=0.5.
        dim = 2050
        src_rank = 64
        q_u, _ = torch.linalg.qr(torch.randn(dim, src_rank, dtype=torch.float32))
        q_v, _ = torch.linalg.qr(torch.randn(dim, src_rank, dtype=torch.float32))
        down = q_v.T.contiguous()
        up = q_u.contiguous()  # 64 identical singular values == 1.0 -> ||W||_F = sqrt(64) = 8

        res = svd.extract_linear(
            down,
            up,
            lora_rank=8,
            dynamic_method="sv_fro",
            dynamic_param=0.5,
            device="cpu",
            scale=1.0,
            svd_method="merged",
            svd_lowrank_niter=2,
        )
        expected_fro = (8.0 / 64.0) ** 0.5  # 0.353553...
        self.assertEqual(res["new_rank"], 8)
        self.assertAlmostEqual(res["fro_retained"], expected_fro, places=3)
        recon_norm = float(torch.linalg.norm(res["lora_up"] @ res["lora_down"]).item())
        self.assertAlmostEqual(recon_norm / 8.0, expected_fro, places=3)

        # Thin exact SVD (full_matrices=False) avoids materializing square Vh for non-square matrices
        small_down = torch.randn(8, 512, dtype=torch.float32)
        small_up = torch.randn(64, 8, dtype=torch.float32)
        u_m, s_m, vh_m = svd.svd_merged(small_down, small_up, lora_rank=8, device="cpu", svd_lowrank_niter=0)
        self.assertEqual(u_m.shape, (64, 64))
        self.assertEqual(s_m.shape, (64,))
        self.assertEqual(vh_m.shape, (64, 512))

    def test_conv_non_1x1_up_kernel_zero_dims_and_empty_sv_guards(self) -> None:
        # Non-standard conv with 3x3 lora_up kernel should be rejected by extract_conv and skipped by matcher
        down = torch.randn(4, 8, 3, 3)
        bad_up = torch.randn(16, 4, 3, 3)
        with self.assertRaises(ValueError):
            svd.extract_conv(down, bad_up, 2, None, None, "cpu")

        sd = {
            "bad_conv.lora_down.weight": down,
            "bad_conv.lora_up.weight": bad_up,
            "zero_rank.lora_down.weight": torch.zeros(0, 8),
            "zero_rank.lora_up.weight": torch.zeros(8, 0),
        }
        pairs, _ = layers._collect_lora_pairs(sd)
        self.assertEqual(pairs, [])

        # Empty singular values vector should degrade safely instead of IndexError
        r_empty = svd.rank_resize(torch.empty(0), rank=4, dynamic_method="sv_fro", dynamic_param=0.95)
        self.assertEqual(r_empty["new_rank"], 1)
        self.assertTrue(r_empty["zero_fallback"])

        # Dynamic param bounds enforced consistently in core
        S = torch.tensor([4.0, 2.0, 1.0])
        with self.assertRaises(ValueError):
            svd.rank_resize(S, rank=3, dynamic_method="sv_fro", dynamic_param=1.5)
        with self.assertRaises(ValueError):
            svd.rank_resize(S, rank=3, dynamic_method="sv_ratio", dynamic_param=0.5)

    def test_svd_merged_zeros_numerical_tail_beyond_source_rank(self) -> None:
        torch.manual_seed(9)
        down = torch.randn(4, 32, dtype=torch.float32)
        up = torch.randn(24, 4, dtype=torch.float32)
        _, s_m, _ = svd.svd_merged(down, up, lora_rank=4, device="cpu", svd_lowrank_niter=0)
        self.assertEqual(s_m.shape, (24,))
        self.assertTrue(torch.all(s_m[4:] == 0.0))

    def test_dynamic_threshold_one_never_expands_into_zero_padded_tail(self) -> None:
        for method in ("qr", "merged"):
            for mode in ("sv_fro", "sv_cumulative"):
                for seed in range(25):
                    torch.manual_seed(seed)
                    down = torch.randn(4, 32, dtype=torch.float32)
                    up = torch.randn(32, 4, dtype=torch.float32)
                    _, s, _ = svd.svd_lora(down, up, lora_rank=16, device="cpu", svd_method=method, svd_lowrank_niter=0)
                    res = svd.rank_resize(s, 16, mode, 1.0)
                    self.assertLessEqual(res["new_rank"], 4, f"method={method} mode={mode} seed={seed} rank={res['new_rank']}")
        # Fixed rank-up must still expand to target rank
        torch.manual_seed(0)
        _, s_qr, _ = svd.svd_qr(torch.randn(4, 32), torch.randn(32, 4), lora_rank=16, device="cpu")
        self.assertEqual(svd.rank_resize(s_qr, 16, None, None)["new_rank"], 16)

    def test_rebalance_only_overflowing_components_including_asymmetric_peaks(self) -> None:
        # Two overflowing columns, one normal component and one rank-up padding row.
        u = torch.eye(4)
        s = torch.tensor([90000.0, 80000.0, 2.0, 0.0])
        vh = torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.5, -0.5, 0.5, -0.5],
                           [0.5, 0.5, -0.5, -0.5], [0.5, -0.5, -0.5, 0.5]])
        up, down = svd._rebalance_svd_factors(u, s, vh, torch.float16)
        torch.testing.assert_close(up[:, :2].abs().amax(0), down[:2].abs().amax(1))
        self.assertTrue(torch.equal(up[:, 2:], (u * s)[:, 2:]))
        self.assertTrue(torch.equal(down[2:], vh[2:]))
        torch.testing.assert_close(up.half().float() @ down.half().float(), (u * s) @ vh, rtol=1e-3, atol=0)
