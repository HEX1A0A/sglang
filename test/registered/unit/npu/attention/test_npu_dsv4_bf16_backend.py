"""Ascend V4 rollout dispatch, cache contracts and unquantized writes."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")
maybe_stub_npu()

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.hardware_backend.npu.attention import ascend_dsv4_backend as base
from sglang.srt.hardware_backend.npu.attention.dsv4_bf16_backend import (
    BF16AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.dsv4.bf16_pool import BF16TokenToKVPool
from sglang.srt.hardware_backend.npu.dsv4.bf16_weights import (
    checked_bf16_weights,
    configure_bf16,
    init_npu_weight_filter,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    NPUDSV4KVLayout as Layout,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
    DSV4NPUTokenToKVPool,
    get_dsv4_pool_cls,
)
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


class TestBF16Backend(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.args = self.enterContext(
            get_context().override_server_args(
                c128_page_size=16,
                enable_encoder_swa_bounded_replay=False,
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(), prefill=PhaseConfig()
                ),
            )
        )
        self.enterContext(get_parallel().override(attn_tp_size=1, attn_dcp_rank=0))
        self.hf = SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"],
            model_type="deepseek_v4",
            compress_ratios=[0, 128, 4],
            num_attention_heads=1,
            o_groups=1,
            index_topk=2,
            index_n_heads=1,
            index_head_dim=128,
        )
        self.cfg = SimpleNamespace(
            hf_config=self.hf,
            dtype=torch.bfloat16,
            quantization=None,
            num_attention_heads=1,
            head_dim=512,
            sliding_window_size=2,
            attention_arch=AttentionArch.MLA,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            qk_nope_head_dim=448,
        )

    def test_default_paths(self):
        model = torch.nn.Module()
        with patch(
            "sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool.is_npu_arch35",
            return_value=True,
        ):
            self.assertIs(get_dsv4_pool_cls(self.cfg), DSV4NPUTokenToKVPool)
            runner = SimpleNamespace(model_config=self.cfg)
            with patch.object(base, "DeepseekV4AscendAttnBackend") as default:
                self.assertIs(
                    base.create_npu_dsv4_backend(runner), default.return_value
                )
                default.assert_called_once_with(runner)
            self.assertIsNone(init_npu_weight_filter(model, self.hf))
            self.assertFalse(hasattr(model, "_direct_weight_update_error"))
            configure_bf16(self.cfg)
            self.assertIs(get_dsv4_pool_cls(self.cfg), BF16TokenToKVPool)
            other = SimpleNamespace(
                hf_config=SimpleNamespace(model_type="deepseek_v41")
            )
            self.assertIs(get_dsv4_pool_cls(other), DSV4NPUTokenToKVPool)
            self.assertIsNone(init_npu_weight_filter(model, other.hf_config))
        with (
            patch(
                "sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool.is_npu_arch35",
                return_value=False,
            ),
            self.assertRaisesRegex(ValueError, "Ascend 950"),
        ):
            get_dsv4_pool_cls(self.cfg)

    def test_worker_checks_before_loading(self):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _direct_weight_update_error,
        )

        model = torch.nn.Module()
        configure_bf16(self.cfg)
        with (
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ),
            self.assertRaisesRegex(ValueError, "Ascend 950"),
        ):
            init_npu_weight_filter(model, self.hf)
        with patch(
            "sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=True
        ):
            with (
                get_parallel().override(tp_size=2, attn_tp_size=2, moe_tp_size=2),
                self.assertRaisesRegex(ValueError, "Attention TP"),
            ):
                init_npu_weight_filter(model, self.hf)
            with (
                get_context().override_server_args(cuda_graph_config=CudaGraphConfig()),
                self.assertRaisesRegex(ValueError, "disable-decode"),
            ):
                init_npu_weight_filter(model, self.hf)
            self.assertIsNone(_direct_weight_update_error(model))
            self.assertIs(init_npu_weight_filter(model, self.hf), checked_bf16_weights)
            self.assertIn("default load_format", _direct_weight_update_error(model))

    def _pool(self):
        configure_bf16(self.cfg)
        return BF16TokenToKVPool(
            max_num_reqs=1,
            swa_size=256,
            c4_size=64,
            c128_size=16,
            c4_state_pool_size=256,
            c128_state_pool_size=256,
            page_size=128,
            swa_page_size=128,
            dtype=torch.bfloat16,
            c4_state_dtype=torch.float32,
            c128_state_dtype=torch.float32,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            indexer_head_dim=128,
            layer_num=3,
            device="cpu",
            enable_memory_saver=False,
            compression_ratios=self.hf.compress_ratios,
        )

    def test_storage(self):
        pool = self._pool()
        for kv, page in [
            (pool.swa_kv_pool, 128),
            (pool.kv_pools[4], 32),
            (pool.kv_pools[128], 16),
        ]:
            self.assertIs(kv.layout, Layout.V4_FULL_BF16)
            self.assertEqual(kv.kv_buffer[0].shape[1:], (page, 1, 512))
            self.assertEqual(kv.kv_buffer[0].dtype, torch.bfloat16)
            self.assertEqual(kv.get_bytes_per_token(), 1024)
        index = pool.index_pools[4]
        self.assertEqual(index.get_bytes_per_token(), 256)
        self.assertEqual(index.get_index_k(0).dtype, torch.bfloat16)
        self.assertEqual(index.get_index_scale(0).numel(), 0)

    def _backend(self):
        runner = SimpleNamespace(
            server_args=self.args,
            device="cpu",
            is_draft_worker=False,
            page_size=128,
            model_config=self.cfg,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_configurator=SimpleNamespace(modelslim_cache_layout=None),
            req_to_token_pool=SimpleNamespace(req_to_token=None, row_width=128),
            token_to_kv_pool=self._pool(),
            use_mla_backend=False,
            is_hybrid_swa=False,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            decode_num_tokens_per_req=lambda: 1,
        )
        # The generic backend creates an NPU step scalar and device masks.
        # This test runs only the eager CPU tensor path.
        from sglang.srt.hardware_backend.npu.attention import ascend_backend

        with (
            patch.object(ascend_backend, "AscendAttnMaskBuilder"),
            patch.object(ascend_backend, "torch", wraps=torch) as device_ops,
        ):
            device_ops.tensor.return_value = torch.tensor(1)
            backend = base.create_npu_dsv4_backend(runner)
        self.assertIsInstance(backend, BF16AscendAttnBackend)
        return backend

    def test_attention_and_capture(self):
        b = self._backend()
        b.forward_metadata = SimpleNamespace(
            swa_page_table=torch.tensor([[0]]),
            c4_page_table=torch.tensor([[0]]),
            c128_page_table=torch.tensor([[0]]),
            actual_seq_lengths_q_pa=torch.tensor([0, 1], dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([128], dtype=torch.int32),
        )
        pool = b.token_to_kv_pool
        pool.get_swa_buffer(1).fill_(1)
        pool.get_swa_buffer(2).fill_(1)
        pool.get_compress_buffer(2, False).fill_(6)
        pool.get_compress_buffer(1, False).fill_(6)
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=1)
        layer = SimpleNamespace(layer_id=2, scaling=0.5)
        q = torch.zeros(1, 2, 512, dtype=torch.bfloat16)
        q[:, 1] = torch.nan
        with (
            patch.object(base, "_sparse_attn_ops", side_effect=AssertionError),
            patch.object(base, "maybe_capture_indexer_topk") as capture,
            patch.object(
                b, "_forward_prepare", return_value=(q[:, :1, :128], torch.ones(1, 1))
            ),
        ):
            self.assertEqual(b._compute_kernel_metadata(fb), {})
            indexer = SimpleNamespace(
                layer_id=2, compressor=SimpleNamespace(), hadamard_matrix=torch.eye(4)
            )
            b.forward_c4_indexer(x=q, q_lora=q, forward_batch=fb, c4_indexer=indexer)
            capture.assert_called_once_with(0, b.forward_metadata.c4_topk_indices)
            self.assertEqual(indexer.compressor.li_kv_dtype, "bf16")
            for ratio, value in ((0, 1), (4, 3.5), (128, 8 / 3)):
                layer.layer_id = 1 if ratio == 128 else 2
                y = b.forward(
                    q, None, None, layer, fb, compress_ratio=ratio, save_kv_cache=False
                )
                torch.testing.assert_close(
                    y, torch.full((1, 1, 512), value, dtype=torch.bfloat16)
                )

    def test_dense_compressor_output_and_incomplete_groups(self):
        b = self._backend()
        for ratio, index in ((4, True), (4, False), (128, False)):
            layer = 2 if ratio == 4 else 1
            buf = b.token_to_kv_pool.get_compress_buffer(layer, index)
            buf.zero_()
            b.forward_metadata = SimpleNamespace(
                start_pos=torch.tensor([0, ratio - 1, ratio, 2 * ratio - 1]),
                seqused=torch.ones(4, dtype=torch.int32),
                c4_loc=torch.tensor([0, 3, 0, 0]),
                c128_loc=torch.tensor([0, 3, -1, -1]),
            )
            kv = torch.arange(1, 5).bfloat16()[:, None].expand(-1, buf.shape[-1])
            compressor = SimpleNamespace(
                ratio=ratio, is_in_indexer=index, layer_id=layer
            )
            b._compressor_epilog_npu(compressor, kv, None)
            self.assertEqual(buf[0, :8, 0, 0].tolist(), [1, 0, 0, 2, 0, 0, 0, 0])
            buf.zero_()


if __name__ == "__main__":
    unittest.main()
