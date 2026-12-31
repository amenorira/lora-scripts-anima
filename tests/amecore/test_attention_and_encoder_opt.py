"""ameCORE Attention 原生 GQA/高效 SDPA 与 Qwen3-VL 动态 Padding 优化单测。"""
from __future__ import annotations

import importlib
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from amecore.models.krea2.encoder import (
    PROMPT_TEMPLATE_PREFIX,
    PROMPT_TEMPLATE_SUFFIX,
    Qwen3VLConditioner,
    _compact_token_batch,
    build_monotonic_position_ids,
    gather_valid_text,
)
from amecore.models.krea2.strategy import Krea2TextEncodingStrategy, Krea2TokenizeStrategy
from amecore.runtime.attention import AttentionParams, attention

attn_mod = importlib.import_module("amecore.runtime.attention")


def _eager_gqa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    full_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP32 精确参考 GQA 注意力（[B, L, H, D] -> [B, L, H_q * D]）。"""
    qf = q.float().transpose(1, 2)
    kf = k.float().transpose(1, 2).repeat_interleave(q.shape[2] // k.shape[2], dim=1)
    vf = v.float().transpose(1, 2).repeat_interleave(q.shape[2] // k.shape[2], dim=1)
    attn_mask = full_mask[:, None, None, :].to(torch.bool) if full_mask is not None else None
    out = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=attn_mask)
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1).to(q.dtype)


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
            "max_position_embeddings": 512,
            "model_type": "qwen3_vl_text",
            "num_attention_heads": 4,
            "num_hidden_layers": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-06,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [4, 2, 2], "rope_type": "default"},
            "rope_theta": 5_000_000,
            "tie_word_embeddings": True,
            "use_cache": False,
            "vocab_size": 256,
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


class _WhitespaceTokenizer:
    """确定性轻量分词器，完整模拟 HF tokenizer 的 truncation / padding / max_length 语义。"""

    pad_token_id = 0

    def _encode_one(self, text: str) -> list[int]:
        if text == PROMPT_TEMPLATE_SUFFIX:
            return [201, 202, 203]
        body = text[len(PROMPT_TEMPLATE_PREFIX) :] if text.startswith(PROMPT_TEMPLATE_PREFIX) else text
        prefix_ids = [10, 11, 12, 13]
        words = [w for w in body.split() if w]
        word_ids = [20 + (sum(ord(ch) for ch in w) % 150) for w in words]
        return prefix_ids + word_ids

    def __call__(
        self,
        texts: list[str],
        *,
        truncation: bool = False,
        padding: bool | str = False,
        max_length: int | None = None,
        return_tensors: str = "pt",
        add_special_tokens: bool = True,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        del return_tensors, add_special_tokens, kwargs
        seqs = [self._encode_one(t) for t in texts]
        if truncation and max_length is not None:
            seqs = [s[:max_length] for s in seqs]

        if padding == "max_length" and max_length is not None:
            target_len = max_length
        elif padding in (True, "longest"):
            target_len = max((len(s) for s in seqs), default=1)
        else:
            target_len = max((len(s) for s in seqs), default=1)

        ids = torch.full((len(seqs), target_len), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), target_len), dtype=torch.long)
        for i, seq in enumerate(seqs):
            n = len(seq)
            if n > 0:
                ids[i, :n] = torch.tensor(seq, dtype=torch.long)
                mask[i, :n] = 1
        return {"input_ids": ids, "attention_mask": mask}


class TestAttentionOptimization(unittest.TestCase):
    """验证原生 GQA、冗余 mask 剥离、安全回退与 torch.compile 零 graph break。"""

    def test_cpu_gqa_forward_backward_matches_reference(self) -> None:
        torch.manual_seed(7)
        q = torch.randn(2, 12, 8, 16, requires_grad=True)
        k = torch.randn(2, 12, 2, 16, requires_grad=True)
        v = torch.randn(2, 12, 2, 16, requires_grad=True)
        grad_out = torch.randn(2, 12, 8 * 16)

        # 无 mask
        out = attention([q, k, v], attn_params=AttentionParams.create_attention_params("torch", False))
        out.backward(grad_out)
        dq, dk, dv = q.grad.clone(), k.grad.clone(), v.grad.clone()

        q_ref = q.detach().clone().requires_grad_(True)
        k_ref = k.detach().clone().requires_grad_(True)
        v_ref = v.detach().clone().requires_grad_(True)
        out_ref = _eager_gqa_reference(q_ref, k_ref, v_ref)
        out_ref.backward(grad_out)

        torch.testing.assert_close(out.detach(), out_ref.detach(), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(dq, q_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(dk, k_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(dv, v_ref.grad, atol=1e-5, rtol=1e-5)

        # 非法 GQA 头数仍抛出 ValueError
        with self.assertRaises(ValueError):
            attention(torch.randn(1, 4, 5, 8), torch.randn(1, 4, 2, 8), torch.randn(1, 4, 2, 8))

    def test_redundant_all_true_mask_is_dropped_before_sdpa(self) -> None:
        torch.manual_seed(13)
        q = torch.randn(2, 8, 4, 16)
        k = torch.randn(2, 8, 2, 16)
        v = torch.randn(2, 8, 2, 16)
        manual_params = AttentionParams(
            attn_mode="torch",
            split_attn=False,
            attention_mask=torch.ones(2, 1, 1, 8, dtype=torch.bool),
            max_seqlen=8,
            uniform_seqlen=8,
            preserve_padded_length=True,
        )
        seen_masks: list[object] = []
        orig_sdpa = F.scaled_dot_product_attention

        def _spy_sdpa(*args, **kwargs):
            seen_masks.append(kwargs.get("attn_mask"))
            return orig_sdpa(*args, **kwargs)

        with patch.object(F, "scaled_dot_product_attention", side_effect=_spy_sdpa):
            out = attention(q, k, v, manual_params)
        self.assertEqual(seen_masks, [None])
        torch.testing.assert_close(out, _eager_gqa_reference(q, k, v), atol=1e-5, rtol=1e-5)

    def test_uniform_trim_and_split_attn_with_gqa(self) -> None:
        torch.manual_seed(21)
        q = torch.randn(2, 16, 8, 16)
        k = torch.randn(2, 16, 2, 16)
        v = torch.randn(2, 16, 2, 16)
        txt_mask = torch.zeros(2, 10, dtype=torch.bool)
        txt_mask[:, :6] = True  # uniform valid len = 6 + 6 = 12 < 16
        full_mask = F.pad(txt_mask, (6, 0), value=True)
        ref = _eager_gqa_reference(q, k, v, full_mask)

        for split_attn in (False, True):
            for preserve in (False, True):
                params = AttentionParams.create_attention_params_from_mask(
                    "torch", split_attn, 6, txt_mask, preserve_padded_length=preserve
                )
                out = attention(q, k, v, params)
                self.assertEqual(out.shape, (2, 16, 8 * 16))
                torch.testing.assert_close(out[:, :12], ref[:, :12], atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA 不可用，跳过 GPU SDPA / Flash / compile 实测")
    def test_cuda_native_gqa_fallback_flash_and_compile_fullgraph(self) -> None:
        device = torch.device("cuda")
        torch.manual_seed(42)

        # 1) BF16 无 mask / 有 mask 数值与反向梯度对齐（并核查探测缓存与安全回退）
        for use_mask in (False, True):
            q = torch.randn(2, 64, 16, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(2, 64, 4, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(2, 64, 4, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
            grad_out = torch.randn(2, 64, 16 * 128, device=device, dtype=torch.bfloat16)

            if use_mask:
                txt_mask = torch.zeros(2, 32, device=device, dtype=torch.bool)
                txt_mask[0, :12] = True
                txt_mask[1, :32] = True
                full_mask = F.pad(txt_mask, (32, 0), value=True)
                grad_out = grad_out * full_mask.unsqueeze(-1).to(torch.bfloat16)
                params = AttentionParams.create_attention_params_from_mask("torch", False, 32, txt_mask)
            else:
                full_mask = None
                params = AttentionParams.create_attention_params("torch", False)

            out = attention(q, k, v, params)
            out.backward(grad_out)

            q_ref = q.detach().clone().requires_grad_(True)
            k_ref = k.detach().clone().requires_grad_(True)
            v_ref = v.detach().clone().requires_grad_(True)
            out_ref = _eager_gqa_reference(q_ref, k_ref, v_ref, full_mask)
            out_ref.backward(grad_out)

            if full_mask is not None:
                torch.testing.assert_close(out.detach()[full_mask], out_ref.detach()[full_mask], atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(q.grad[full_mask], q_ref.grad[full_mask], atol=5e-2, rtol=5e-2)
                torch.testing.assert_close(k.grad[full_mask], k_ref.grad[full_mask], atol=5e-2, rtol=5e-2)
                torch.testing.assert_close(v.grad[full_mask], v_ref.grad[full_mask], atol=5e-2, rtol=5e-2)
            else:
                torch.testing.assert_close(out.detach(), out_ref.detach(), atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(q.grad, q_ref.grad, atol=5e-2, rtol=5e-2)
                torch.testing.assert_close(k.grad, k_ref.grad, atol=5e-2, rtol=5e-2)
                torch.testing.assert_close(v.grad, v_ref.grad, atol=5e-2, rtol=5e-2)

        # 2) FP32 与 drop_rate > 0 不会误落慢速 MATH：探测函数返回 False 并安全回退 repeat_interleave
        self.assertFalse(attn_mod._probe_cuda_fused_gqa(device, torch.float32, False, False, 128, 4))
        self.assertFalse(attn_mod._probe_cuda_fused_gqa(device, torch.bfloat16, False, True, 128, 4))
        q_fp32 = torch.randn(1, 32, 8, 64, device=device, dtype=torch.float32)
        k_fp32 = torch.randn(1, 32, 2, 64, device=device, dtype=torch.float32)
        v_fp32 = torch.randn(1, 32, 2, 64, device=device, dtype=torch.float32)
        out_fp32 = attention(q_fp32, k_fp32, v_fp32, AttentionParams.create_attention_params("torch", False))
        torch.testing.assert_close(out_fp32, _eager_gqa_reference(q_fp32, k_fp32, v_fp32), atol=1e-5, rtol=1e-5)

        # 3) 若安装了 flash_attn，验证无 mask、varlen 与 uniform trim 与参考严格一致
        if attn_mod.flash_attn_func is not None:
            q_fa = torch.randn(2, 64, 16, 128, device=device, dtype=torch.bfloat16)
            k_fa = torch.randn(2, 64, 4, 128, device=device, dtype=torch.bfloat16)
            v_fa = torch.randn(2, 64, 4, 128, device=device, dtype=torch.bfloat16)
            # uniform trim (valid=48 < 64)
            u_mask = torch.zeros(2, 32, device=device, dtype=torch.bool)
            u_mask[:, :16] = True
            p_fa = AttentionParams.create_attention_params_from_mask("flash", False, 32, u_mask, preserve_padded_length=False)
            out_fa = attention(q_fa, k_fa, v_fa, p_fa)
            ref_fa = _eager_gqa_reference(q_fa, k_fa, v_fa, F.pad(u_mask, (32, 0), value=True))
            torch.testing.assert_close(out_fa[:, :48], ref_fa[:, :48], atol=2e-2, rtol=2e-2)

        # 4) torch.compile(fullgraph=True) 零 graph break（先由 create_attention_params_from_mask 预热）
        txt_mask_c = torch.ones(1, 32, device=device, dtype=torch.bool)
        params_c = AttentionParams.create_attention_params_from_mask("torch", False, 32, txt_mask_c)

        def _compiled_step(q_in, k_in, v_in):
            return attention(q_in, k_in, v_in, params_c)

        compiled = torch.compile(_compiled_step, fullgraph=True)
        qc = torch.randn(1, 64, 16, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        kc = torch.randn(1, 64, 4, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        vc = torch.randn(1, 64, 4, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        oc = compiled(qc, kc, vc)
        oc.sum().backward()
        self.assertEqual(oc.shape, (1, 64, 16 * 128))
        self.assertTrue(torch.isfinite(qc.grad).all() and torch.isfinite(kc.grad).all())


class TestQwen3VLDynamicPadding(unittest.TestCase):
    """验证 Qwen3-VL 动态分词与 encode_tokens 中间 padding 紧缩与定长 546 pad 严格等价。"""

    def _build_conditioner(self) -> tuple[Qwen3VLConditioner, _WhitespaceTokenizer]:
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        torch.manual_seed(123)
        model = Qwen3VLForConditionalGeneration(Qwen3VLConfig.from_dict(_tiny_qwen3_vl_config_dict())).eval()
        tok = _WhitespaceTokenizer()
        cond = Qwen3VLConditioner(
            model,
            tok,
            max_length=64,
            select_layers=(1, 3),
            prefix_drop_tokens=4,
            suffix_token_len=3,
        )
        return cond, tok

    def _reference_fixed_encode(
        self,
        cond: Qwen3VLConditioner,
        fixed_ids: torch.Tensor,
        fixed_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """未经动态压缩的原始定长参考编码路径。"""
        with torch.no_grad():
            ids = fixed_ids.to(device=cond.device, dtype=torch.long)
            m = fixed_mask.to(device=cond.device, dtype=torch.bool)
            pos = build_monotonic_position_ids(m)
            out = cond.qwen.model.language_model(
                input_ids=ids,
                attention_mask=m,
                position_ids=pos,
                use_cache=False,
                output_hidden_states=True,
            ).hidden_states
            h = torch.stack([out[i] for i in cond.select_layers], dim=2)
            p = cond.prompt_template_encode_start_idx
            h = h[:, p:]
            m = m[:, p:]
            return gather_valid_text(h, m)

    def test_tokenize_prompts_uses_dynamic_longest_padding_and_truncates(self) -> None:
        cond, _ = self._build_conditioner()
        # 单条空串：仅 4 prefix + 0 prompt + 3 suffix = 7（远小于 64 + 4 = 68）
        ids_empty, mask_empty = cond.tokenize_prompts("")
        self.assertEqual(ids_empty.shape, (1, 7))
        self.assertTrue(mask_empty.all())

        # 混合 batch：最长 prompt 含 5 词 -> prefix+prompt = 9，+ 3 suffix = 12
        ids_batch, mask_batch = cond.tokenize_prompts(["", "red cat", "blue sky over green hill"])
        self.assertEqual(ids_batch.shape, (3, 12))
        self.assertEqual(mask_batch.sum(dim=1).tolist(), [7, 9, 12])

        # 超长 prompt 截断至 prefix_max_len (64 + 4 - 3 = 65)，再拼 3 suffix -> 68
        long_prompt = " ".join(f"w{i}" for i in range(200))
        ids_long, mask_long = cond.tokenize_prompts(long_prompt)
        self.assertEqual(ids_long.shape, (1, 68))
        self.assertTrue(mask_long.all())

    def test_dynamic_padding_and_strategy_compaction_match_fixed_padding_exactly(self) -> None:
        cond, tok = self._build_conditioner()
        tok_strat = Krea2TokenizeStrategy(max_length=64, tokenizer=tok)
        # 与测试 conditioner 保持一致的模板长度便于对比
        te_strat = Krea2TextEncodingStrategy(num_select_layers=2)
        prompts = ["", "a small cat", "sunlight on calm ocean waves at dusk", " ".join(f"tok{i}" for i in range(25))]

        # 用固定 max_length=68 分词构造“旧路径”定长输入
        fixed_ids, fixed_mask = tok_strat.tokenize(prompts)
        self.assertGreater(fixed_ids.shape[1], 60)

        # 1) 参考：直接把定长序列喂给 language_model（无压缩）
        ref_h, ref_m = self._reference_fixed_encode(cond, fixed_ids, fixed_mask)

        # 2) 新路径 A：Krea2TextEncodingStrategy -> encode_tokens(fixed_ids, fixed_mask, compact=True)
        #    拦截 language_model 确认实际前向长度被压缩至 batch 最大有效长度（4 + 25 + 3 = 32 << 68）
        seen_seq_lens: list[int] = []
        orig_lm_fwd = cond.qwen.model.language_model.forward

        def _spy_lm(*args, **kwargs):
            seen_seq_lens.append(int(kwargs["input_ids"].shape[1]))
            return orig_lm_fwd(*args, **kwargs)

        with patch.object(cond.qwen.model.language_model, "forward", side_effect=_spy_lm):
            strat_h, strat_m = te_strat.encode_tokens(tok_strat, [cond], [fixed_ids, fixed_mask])

        self.assertEqual(seen_seq_lens, [32])
        self.assertTrue(torch.equal(strat_m.bool(), ref_m))
        torch.testing.assert_close(strat_h, ref_h, atol=1e-6, rtol=1e-6)

        # 3) 新路径 B：cond.forward(prompts)（tokenize_prompts 动态 padding + encode_tokens）
        fwd_h, fwd_m = cond(prompts, compact=True)
        self.assertTrue(torch.equal(fwd_m, ref_m))
        torch.testing.assert_close(fwd_h, ref_h, atol=1e-6, rtol=1e-6)

        # 4) 单条逐个编码也与定长参考严格一致，且每条仅算各自真实长度
        for idx, p in enumerate(prompts):
            f_ids_1, f_mask_1 = tok_strat.tokenize(p)
            ref_h1, ref_m1 = self._reference_fixed_encode(cond, f_ids_1, f_mask_1)
            seen_seq_lens.clear()
            with patch.object(cond.qwen.model.language_model, "forward", side_effect=_spy_lm):
                opt_h1, opt_m1 = cond.encode_tokens(f_ids_1, f_mask_1, compact=True)
            expected_len = int(f_mask_1.sum().item())
            self.assertEqual(seen_seq_lens, [expected_len])
            self.assertTrue(torch.equal(opt_m1, ref_m1))
            torch.testing.assert_close(opt_h1, ref_h1, atol=1e-6, rtol=1e-6)

            fwd_h1, fwd_m1 = cond(p, compact=True)
            self.assertTrue(torch.equal(fwd_m1, ref_m1))
            torch.testing.assert_close(fwd_h1, ref_h1, atol=1e-6, rtol=1e-6)

    def test_encode_tokens_non_compact_and_edge_cases_preserved(self) -> None:
        cond, _ = self._build_conditioner()
        ids = torch.tensor([[10, 11, 12, 13, 21, 0, 0, 201, 202, 203]], dtype=torch.long)
        mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 1, 1, 1]], dtype=torch.bool)

        # compact=False 保持原输出序列长度（10 - 4 = 6）
        h_raw, m_raw = cond.encode_tokens(ids, mask, compact=False)
        self.assertEqual(h_raw.shape[:3], (1, 6, 2))
        self.assertEqual(m_raw[0].tolist(), [True, False, False, True, True, True])

        # 边界：prefix 内含 False 时 _compact_token_batch 安全退回原张量，不破坏前缀切片语义
        bad_prefix_mask = torch.tensor([[1, 0, 1, 1, 1, 0, 0, 1, 1, 1]], dtype=torch.bool)
        c_ids, c_mask = _compact_token_batch(ids, bad_prefix_mask, prefix_drop=4)
        self.assertEqual(c_ids.shape, ids.shape)
        self.assertTrue(torch.equal(c_mask, bad_prefix_mask))


if __name__ == "__main__":
    unittest.main()
