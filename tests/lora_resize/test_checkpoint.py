from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, safe_open, save_file

from backend import lora_resize
from backend.lora_resize import checkpoint, service, svd

from .helpers import _make_synthetic_lora


class _UnsafePayload:
    """Custom class that triggers weights_only=True rejection during torch.load."""

    def __reduce__(self):
        return (dict, ())


class TestLoraResizeCheckpoint(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_mixed_precision_tie_agrees_across_inspect_analyze_and_save(self) -> None:
        src = self.tmp / "mixed.safetensors"
        weights = {}
        for name, dtype in (("a", torch.float16), ("b", torch.bfloat16)):
            weights[f"{name}.lora_down.weight"] = torch.eye(4, dtype=dtype)
            weights[f"{name}.lora_up.weight"] = torch.eye(4, dtype=dtype)
        save_file(weights, str(src))

        info = lora_resize.inspect_lora_file(src)
        analysis = lora_resize.analyze_lora_spectrum(src, device="cpu")
        result = lora_resize.resize_lora_file(model_path=src, save_to=self.tmp / "out.safetensors", device="cpu")
        self.assertEqual(info["dtypes"], ["bf16", "fp16"])
        self.assertEqual(info["resolved_preserve_precision"], "bf16")
        self.assertEqual(analysis["resolved_preserve_precision"], "bf16")
        self.assertEqual(result["save_precision"], "bf16")

    def test_tucker_locon_and_dora_layers_preserved_verbatim(self) -> None:
        src = _make_synthetic_lora(
            self.tmp / "mixed_locon_dora.safetensors",
            rank=16,
            dtype=torch.float32,
            include_conv=False,
            include_zero=False,
            include_unsupported=True,
            include_tucker_locon=True,
        )
        src_sd = load_file(str(src))
        dst = self.tmp / "mixed_out_r8.safetensors"
        res = lora_resize.resize_lora_file(
            model_path=src,
            save_to=dst,
            new_rank=8,
            save_precision="float",
            device="cpu",
            svd_method="qr",
        )
        self.assertEqual(res["total_layers"], 2)
        out_sd = load_file(str(dst))

        # Standard layer was resized to rank 8
        self.assertEqual(out_sd["lora_unet_blocks_0_self_attn_q_proj.lora_down.weight"].shape, (8, 64))

        # Tucker LoCon layer kept original rank 16 across down, mid, up, and alpha
        self.assertEqual(out_sd["lora_unet_tucker_conv.lora_down.weight"].shape, (16, 16, 1, 1))
        self.assertEqual(out_sd["lora_unet_tucker_conv.lora_mid.weight"].shape, (16, 16, 3, 3))
        self.assertEqual(out_sd["lora_unet_tucker_conv.lora_up.weight"].shape, (32, 16, 1, 1))
        self.assertTrue(torch.equal(out_sd["lora_unet_tucker_conv.lora_down.weight"], src_sd["lora_unet_tucker_conv.lora_down.weight"]))
        self.assertTrue(torch.equal(out_sd["lora_unet_tucker_conv.lora_mid.weight"], src_sd["lora_unet_tucker_conv.lora_mid.weight"]))
        self.assertTrue(torch.equal(out_sd["lora_unet_tucker_conv.lora_up.weight"], src_sd["lora_unet_tucker_conv.lora_up.weight"]))

        # DoRA layer kept original rank 16 across down, up, and dora_scale
        self.assertEqual(out_sd["lora_unet_blocks_9_dora_proj.lora_down.weight"].shape, (16, 64))
        self.assertEqual(out_sd["lora_unet_blocks_9_dora_proj.lora_up.weight"].shape, (64, 16))
        self.assertTrue(torch.equal(out_sd["lora_unet_blocks_9_dora_proj.lora_down.weight"], src_sd["lora_unet_blocks_9_dora_proj.lora_down.weight"]))
        self.assertTrue(torch.equal(out_sd["lora_unet_blocks_9_dora_proj.dora_scale"], src_sd["lora_unet_blocks_9_dora_proj.dora_scale"]))

    def test_integer_tensors_and_non_standard_layers_preserved_verbatim(self) -> None:
        src = _make_synthetic_lora(
            self.tmp / "with_ints.safetensors",
            rank=12,
            dtype=torch.float32,
            include_conv=False,
            include_zero=False,
            include_unsupported=True,
            include_int_tensors=True,
        )
        src_sd = load_file(str(src))
        analysis = lora_resize.analyze_lora_spectrum(src, device="cpu")
        self.assertEqual(analysis["other_float_elems"], 0)
        self.assertGreater(analysis["other_fixed_bytes"], 0)

        dst = self.tmp / "with_ints_bf16.safetensors"
        lora_resize.resize_lora_file(model_path=src, save_to=dst, new_rank=6, save_precision="bf16", device="cpu")
        out_sd = load_file(str(dst))
        self.assertEqual(out_sd["aux_step_counter"].dtype, torch.int64)
        self.assertEqual(out_sd["aux_step_counter"].tolist(), [12345])
        self.assertEqual(out_sd["aux_flags"].dtype, torch.uint8)
        self.assertEqual(out_sd["aux_flags"].tolist(), [1, 0, 255])
        self.assertEqual(out_sd["lora_unet_blocks_0_self_attn_q_proj.lora_down.weight"].dtype, torch.bfloat16)
        # DoRA & non-standard float tensors must stay untouched at their original float32 dtype
        for key in (
            "lora_unet_blocks_9_dora_proj.dora_scale",
            "lora_unet_blocks_9_dora_proj.lora_down.weight",
            "lora_unet_blocks_9_dora_proj.lora_up.weight",
            "lycoris_block_0.hada_w1_a",
            "lycoris_block_1.lokr_w1",
        ):
            self.assertEqual(out_sd[key].dtype, torch.float32)
            self.assertTrue(torch.equal(out_sd[key], src_sd[key]))

    def test_unsafe_pickle_rejected(self) -> None:
        bad_pt = self.tmp / "unsafe.pt"
        with bad_pt.open("wb") as f:
            pickle.dump({"payload": _UnsafePayload()}, f)
        with self.assertRaises(lora_resize.UnsafeCheckpointError):
            lora_resize.inspect_lora_file(bad_pt)
        with self.assertRaises(service.LoraResizeError) as ctx:
            service.inspect_model(str(bad_pt))
        self.assertEqual(ctx.exception.error_code, "loraResizeUnsafePickle")
        self.assertEqual(ctx.exception.status_code, 400)

    def test_resize_file_precision_metadata_and_hashes(self) -> None:
        src = _make_synthetic_lora(
            self.tmp / "src.safetensors",
            rank=16,
            dtype=torch.float32,
            include_conv=True,
            include_zero=True,
            include_unsupported=True,
        )
        dst_fixed = self.tmp / "dst_fixed.safetensors"
        res = lora_resize.resize_lora_file(
            model_path=src,
            save_to=dst_fixed,
            new_rank=8,
            new_conv_rank=4,
            save_precision="bf16",
            device="cpu",
            verbose=True,
            svd_method="qr",
        )
        self.assertTrue(dst_fixed.is_file())
        self.assertEqual(res["total_layers"], 4)

        out_sd = load_file(str(dst_fixed))
        src_sd = load_file(str(src))
        self.assertEqual(out_sd["lora_unet_blocks_0_self_attn_q_proj.lora_down.weight"].shape, (8, 64))
        self.assertEqual(out_sd["lora_unet_conv_in.lora_down.weight"].shape, (4, 16, 3, 3))
        self.assertEqual(out_sd["lora_te_layers_0_zero.lora_down.weight"].shape, (1, 32))
        untouched_keys = {
            "lora_unet_blocks_9_dora_proj.lora_down.weight",
            "lora_unet_blocks_9_dora_proj.lora_up.weight",
            "lora_unet_blocks_9_dora_proj.alpha",
            "lora_unet_blocks_9_dora_proj.dora_scale",
            "lycoris_block_0.hada_w1_a",
            "lycoris_block_1.lokr_w1",
        }
        for k, v in out_sd.items():
            if not v.dtype.is_floating_point:
                continue
            if k in untouched_keys:
                self.assertEqual(v.dtype, torch.float32)
                self.assertTrue(torch.equal(v, src_sd[k]))
            else:
                self.assertEqual(v.dtype, torch.bfloat16)

        with safe_open(str(dst_fixed), framework="pt", device="cpu") as f:
            meta = f.metadata()
        self.assertEqual(meta["ss_network_dim"], "8")
        # Must ignore the zero_fallback layer (which sorts first alphabetically as lora_te_... with alpha=1.0)
        # and pick the first valid linear layer (lora_unet_blocks_0_mlp_fc1: scale=0.5, new_rank=8 -> alpha=4.0)
        self.assertEqual(meta["ss_network_alpha"], "4.0")
        self.assertIn("dimension is resized from 16 to 8 (conv: 4); initial comment", meta["ss_training_comment"])
        self.assertEqual(len(meta["sshs_model_hash"]), 64)
        self.assertEqual(len(meta["sshs_legacy_hash"]), 8)

        expected_hash, expected_legacy = checkpoint.precalculate_safetensors_hashes(out_sd, meta)
        self.assertEqual(meta["sshs_model_hash"], expected_hash)
        self.assertEqual(meta["sshs_legacy_hash"], expected_legacy)

        dst_dyn = self.tmp / "dst_dyn.safetensors"
        lora_resize.resize_lora_file(
            model_path=src,
            save_to=dst_dyn,
            new_rank=12,
            save_precision="fp16",
            device="cpu",
            dynamic_method="sv_fro",
            dynamic_param=0.95,
            svd_method="qr",
        )
        with safe_open(str(dst_dyn), framework="pt", device="cpu") as f:
            dyn_meta = f.metadata()
        self.assertEqual(dyn_meta["ss_network_dim"], "Dynamic")
        self.assertEqual(dyn_meta["ss_network_alpha"], "Dynamic")
        self.assertIn("Dynamic resize with sv_fro: 0.95 from 16; initial comment", dyn_meta["ss_training_comment"])

    def test_fp64_and_fp8_source_dtype_metadata_and_preserve_fallback(self) -> None:
        src_fp64 = _make_synthetic_lora(self.tmp / "src_fp64.safetensors", rank=8, dtype=torch.float64, include_conv=False)
        info64 = lora_resize.inspect_lora_file(src_fp64)
        self.assertEqual(info64["source_dtype"], "fp64")
        self.assertEqual(info64["source_dtype_bytes"], 8)
        self.assertIsNone(info64["primary_dtype"])
        self.assertEqual(info64["resolved_preserve_precision"], "float")

        ana64 = lora_resize.analyze_lora_spectrum(src_fp64, device="cpu")
        self.assertEqual(ana64["source_dtype"], "fp64")
        self.assertEqual(ana64["source_dtype_bytes"], 8)
        self.assertEqual(ana64["resolved_preserve_precision"], "float")

        dst64 = self.tmp / "dst_from_fp64.safetensors"
        res64 = lora_resize.resize_lora_file(model_path=src_fp64, save_to=dst64, new_rank=4, save_precision=None, device="cpu")
        self.assertEqual(res64["save_precision"], "float")
        self.assertEqual(res64["resolved_dtype"], "fp32")
        for v in load_file(str(dst64)).values():
            if v.dtype.is_floating_point:
                self.assertEqual(v.dtype, torch.float32)

        fp8_dtype = getattr(torch, "float8_e4m3fn", None)
        if fp8_dtype is not None:
            src_fp8 = self.tmp / "src_fp8.safetensors"
            save_file(
                {
                    "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight": torch.randn(8, 32).to(fp8_dtype),
                    "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight": torch.randn(32, 8).to(fp8_dtype),
                },
                str(src_fp8),
            )
            info8 = lora_resize.inspect_lora_file(src_fp8)
            self.assertEqual(info8["source_dtype"], "fp8_e4m3")
            self.assertEqual(info8["source_dtype_bytes"], 1)
            self.assertIsNone(info8["primary_dtype"])
            self.assertEqual(info8["resolved_preserve_precision"], "float")
            dst8 = self.tmp / "dst_from_fp8.safetensors"
            res8 = lora_resize.resize_lora_file(model_path=src_fp8, save_to=dst8, new_rank=4, save_precision=None, device="cpu")
            self.assertEqual(res8["resolved_dtype"], "fp32")

    def test_pt_with_non_tensor_non_contiguous_and_shared_storage_exports_to_safetensors(self) -> None:
        src = self.tmp / "messy.pt"
        base_aux = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        non_contig = base_aux.t()  # non-contiguous view
        shared_alias = base_aux[:]  # aliased storage
        sd = {
            "lora_unet_blocks_0_mlp_fc1.lora_down.weight": torch.randn(8, 16),
            "lora_unet_blocks_0_mlp_fc1.lora_up.weight": torch.randn(16, 8),
            "lora_unet_blocks_0_mlp_fc1.alpha": torch.tensor(8.0),
            "aux_non_contiguous": non_contig,
            "aux_shared_alias": shared_alias,
            "aux_base": base_aux,
            "meta_epoch": 5,  # non-Tensor entry commonly found in .pt checkpoints
        }
        torch.save(sd, str(src))
        dst = self.tmp / "cleaned.safetensors"
        res = lora_resize.resize_lora_file(model_path=src, save_to=dst, new_rank=4, save_precision="fp16", device="cpu")
        self.assertTrue(dst.is_file())
        self.assertEqual(res["total_layers"], 1)
        out_sd = load_file(str(dst))
        self.assertNotIn("meta_epoch", out_sd)
        self.assertTrue(torch.equal(out_sd["aux_non_contiguous"], non_contig.contiguous()))
        self.assertTrue(torch.equal(out_sd["aux_shared_alias"], base_aux))

        # Exporting to .pt should not fabricate persisted metadata in return payload
        dst_pt = self.tmp / "out.pt"
        res_pt = lora_resize.resize_lora_file(model_path=src, save_to=dst_pt, new_rank=4, save_precision="fp16", device="cpu")
        self.assertEqual(res_pt["metadata"], {})

    def test_fp16_large_singular_value_rebalanced_and_unrepresentable_rejected_safely(self) -> None:
        src = self.tmp / "large_sv_fp16.safetensors"
        mat = torch.tensor([[300.0, 0.0], [0.0, 1.0]], dtype=torch.float16)
        save_file(
            {
                "lora_unet_block_0.lora_down.weight": mat,
                "lora_unet_block_0.lora_up.weight": mat.clone(),
                "lora_unet_block_0.alpha": torch.tensor(2.0, dtype=torch.float16),
            },
            str(src),
        )
        expected = torch.tensor([[90000.0, 0.0], [0.0, 0.0]], dtype=torch.float32)
        for method in ("qr", "merged"):
            dst = self.tmp / f"large_sv_out_{method}.safetensors"
            res = lora_resize.resize_lora_file(
                model_path=src,
                save_to=dst,
                new_rank=1,
                save_precision="fp16",
                device="cpu",
                svd_method=method,
            )
            self.assertEqual(res["total_layers"], 1)
            out_sd = load_file(str(dst))
            down = out_sd["lora_unet_block_0.lora_down.weight"]
            up = out_sd["lora_unet_block_0.lora_up.weight"]
            self.assertEqual(down.dtype, torch.float16)
            self.assertEqual(up.dtype, torch.float16)
            self.assertTrue(torch.isfinite(down).all())
            self.assertTrue(torch.isfinite(up).all())
            recon = up.to(torch.float32) @ down.to(torch.float32)
            self.assertTrue(torch.allclose(recon, expected, rtol=1e-3, atol=1.0))

        # Rank-up with save_dtype=fp16 must still keep zero-padded lora_down non-zero for further training
        torch.manual_seed(11)
        pad_res = svd.extract_linear(
            torch.randn(4, 32, dtype=torch.float32),
            torch.randn(32, 4, dtype=torch.float32),
            lora_rank=8,
            dynamic_method=None,
            dynamic_param=None,
            device="cpu",
            scale=1.0,
            svd_method="qr",
            save_dtype=torch.float16,
        )
        self.assertGreater(float(pad_res["lora_down"][4:].norm().item()), 1.0)

        # Unrepresentable FP16 overflow must raise before touching an existing target file
        huge_src = self.tmp / "huge_fp32.safetensors"
        huge = torch.tensor([[1e6, 0.0], [0.0, 1.0]], dtype=torch.float32)
        save_file(
            {
                "lora_unet_huge.lora_down.weight": huge,
                "lora_unet_huge.lora_up.weight": huge.clone(),
                "lora_unet_huge.alpha": torch.tensor(2.0, dtype=torch.float32),
            },
            str(huge_src),
        )
        existing_dst = self.tmp / "existing.safetensors"
        existing_dst.write_bytes(b"KEEP_EXISTING_CONTENT")
        with self.assertRaises(ValueError):
            lora_resize.resize_lora_file(
                model_path=huge_src,
                save_to=existing_dst,
                new_rank=1,
                save_precision="fp16",
                device="cpu",
                overwrite=True,
            )
        self.assertEqual(existing_dst.read_bytes(), b"KEEP_EXISTING_CONTENT")

    def test_fixed_rank_metadata_matches_actual_ranks(self) -> None:
        torch.manual_seed(19)
        # 1. All layers capped by matrix dimension (4x4 requested rank 8 -> actual rank 4, alpha 4.0)
        src_capped = self.tmp / "capped_4x4.safetensors"
        save_file(
            {
                "lora_unet_small.lora_down.weight": torch.randn(4, 4, dtype=torch.float32),
                "lora_unet_small.lora_up.weight": torch.randn(4, 4, dtype=torch.float32),
                "lora_unet_small.alpha": torch.tensor(4.0, dtype=torch.float32),
            },
            str(src_capped),
        )
        dst_capped = self.tmp / "capped_out.safetensors"
        lora_resize.resize_lora_file(model_path=src_capped, save_to=dst_capped, new_rank=8, save_precision="float", device="cpu")
        with safe_open(str(dst_capped), framework="pt", device="cpu") as f:
            meta = f.metadata()
        self.assertEqual(meta["ss_network_dim"], "4")
        self.assertEqual(meta["ss_network_alpha"], "4.0")
        self.assertIn("dimension is resized from 4 to 4;", meta["ss_training_comment"])

        # 2. Only some linear layers capped (64x64 -> 8, 4x4 -> 4) -> Dynamic metadata
        src_partial = self.tmp / "partial_cap.safetensors"
        save_file(
            {
                "lora_unet_big.lora_down.weight": torch.randn(8, 64, dtype=torch.float32),
                "lora_unet_big.lora_up.weight": torch.randn(64, 8, dtype=torch.float32),
                "lora_unet_big.alpha": torch.tensor(8.0, dtype=torch.float32),
                "lora_unet_small.lora_down.weight": torch.randn(4, 4, dtype=torch.float32),
                "lora_unet_small.lora_up.weight": torch.randn(4, 4, dtype=torch.float32),
                "lora_unet_small.alpha": torch.tensor(4.0, dtype=torch.float32),
            },
            str(src_partial),
        )
        dst_partial = self.tmp / "partial_out.safetensors"
        lora_resize.resize_lora_file(model_path=src_partial, save_to=dst_partial, new_rank=8, save_precision="float", device="cpu")
        with safe_open(str(dst_partial), framework="pt", device="cpu") as f:
            meta_partial = f.metadata()
        self.assertEqual(meta_partial["ss_network_dim"], "Dynamic")
        self.assertEqual(meta_partial["ss_network_alpha"], "Dynamic")
        self.assertIn("actual: 4-8", meta_partial["ss_training_comment"])

        # 3. All-zero layers trigger rank 1 fallback -> dim 1, alpha matching rank 1
        src_zero = self.tmp / "all_zero.safetensors"
        save_file(
            {
                "lora_unet_zero.lora_down.weight": torch.zeros(8, 16, dtype=torch.float32),
                "lora_unet_zero.lora_up.weight": torch.zeros(16, 8, dtype=torch.float32),
                "lora_unet_zero.alpha": torch.tensor(8.0, dtype=torch.float32),
            },
            str(src_zero),
        )
        dst_zero = self.tmp / "all_zero_out.safetensors"
        lora_resize.resize_lora_file(model_path=src_zero, save_to=dst_zero, new_rank=8, save_precision="float", device="cpu")
        with safe_open(str(dst_zero), framework="pt", device="cpu") as f:
            meta_zero = f.metadata()
        self.assertEqual(meta_zero["ss_network_dim"], "1")
        self.assertEqual(meta_zero["ss_network_alpha"], "1.0")
        self.assertIn("dimension is resized from 8 to 1;", meta_zero["ss_training_comment"])

        # 4. Conv-only model with new_conv_rank != new_rank reflects actual conv rank
        src_conv = self.tmp / "conv_only.safetensors"
        save_file(
            {
                "lora_unet_conv.lora_down.weight": torch.randn(8, 16, 3, 3, dtype=torch.float32),
                "lora_unet_conv.lora_up.weight": torch.randn(32, 8, 1, 1, dtype=torch.float32),
                "lora_unet_conv.alpha": torch.tensor(8.0, dtype=torch.float32),
            },
            str(src_conv),
        )
        dst_conv = self.tmp / "conv_only_out.safetensors"
        lora_resize.resize_lora_file(
            model_path=src_conv, save_to=dst_conv, new_rank=8, new_conv_rank=4, save_precision="float", device="cpu"
        )
        with safe_open(str(dst_conv), framework="pt", device="cpu") as f:
            meta_conv = f.metadata()
        self.assertEqual(meta_conv["ss_network_dim"], "4")
        self.assertEqual(meta_conv["ss_network_alpha"], "4.0")
        self.assertIn("dimension is resized from 8 to 4;", meta_conv["ss_training_comment"])
