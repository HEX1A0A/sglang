"""Ascend V4 rollout dispatch, cache contracts and unquantized writes."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sglang.srt.hf_transformers  # noqa: F401
import torch
from sglang.srt.environ import envs
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")
maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import ascend_dsv4_backend as base
from sglang.srt.hardware_backend.npu.attention.dsv4_bf16_backend import (
    BF16AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.dsv4.bf16_pool import BF16TokenToKVPool
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    NPUDSV4KVLayout as Layout,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import DSV4NPUTokenToKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode


class TestBF16Backend(CustomTestCase):
    def test_default_paths(self):
        pool = object.__new__(DSV4NPUTokenToKVPool)
        pool._npu_window_generation = "v4"
        with (
            envs.SGLANG_DSV4_NPU_BF16.override(False),
            patch(
                "sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool.is_npu_arch35",
                return_value=True,
            ),
        ):
            self.assertIs(pool._window_kv_layout(), Layout.V4_FP8)
            self.assertIs(pool.compressed_kv_layout(4), Layout.V4_FP8)
            self.assertIs(pool.compressed_kv_layout(128), Layout.V4_FP8)
            pool._npu_window_generation = "v41"
            self.assertIs(pool._window_kv_layout(), Layout.V41_SWA_FP8)
            self.assertIs(pool.compressed_kv_layout(2), Layout.V41_CMP_FP4)

    def test_storage(self):
        pool = object.__new__(BF16TokenToKVPool)
        pool._npu_window_generation = "v4"
        pool.c128_page_size = 16
        pool.qk_nope_head_dim = 448
        pool.qk_rope_head_dim = 64
        common = {
            "size": 128,
            "layer_num": 1,
            "dtype": torch.bfloat16,
            "device": "cpu",
            "global_page_size": 128,
            "enable_memory_saver": False,
        }
        for ratio, page in [(0, 128), (4, 32), (128, 16)]:
            layout = (
                pool.compressed_kv_layout(ratio) if ratio else pool._window_kv_layout()
            )
            kv = pool._make_kv_pool(
                page_size=128 // (ratio or 1), kv_layout=layout, **common
            )
            self.assertEqual(kv.kv_buffer[0].shape[1:], (page, 1, 512))
            self.assertEqual(kv.kv_buffer[0].dtype, torch.bfloat16)
            self.assertEqual(kv.get_bytes_per_token(), 1024)
        index = pool._make_indexer_pool(page_size=32, index_head_dim=128, **common)
        self.assertEqual(index.get_bytes_per_token(), 256)
        self.assertEqual(index.get_index_k(0).dtype, torch.bfloat16)
        self.assertEqual(index.get_index_scale(0).numel(), 0)

    def test_attention_and_capture(self):
        b = object.__new__(BF16AscendAttnBackend)
        b._dsv4_has_low_ratio = False
        b._dsv4_q_head_num = 1
        b._dsv4_sliding_window_size = 2
        b._dsv4_index_topk = 2
        b.forward_metadata = SimpleNamespace(
            swa_page_table=torch.tensor([[0]]),
            c4_page_table=torch.tensor([[0]]),
            c128_page_table=torch.tensor([[0]]),
            actual_seq_lengths_q_pa=torch.tensor([0, 1], dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([128], dtype=torch.int32),
        )
        b.token_to_kv_pool = SimpleNamespace(
            get_swa_buffer=lambda _: torch.ones(1, 128, 1, 4, dtype=torch.bfloat16),
            get_compress_buffer=lambda _, index: torch.full(
                (1, 32, 1, 4), 6, dtype=torch.bfloat16
            ),
            layer_mapping={2: SimpleNamespace(compress_layer_id=0)},
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=1)
        layer = SimpleNamespace(layer_id=2, scaling=0.5)
        q = torch.zeros(1, 2, 4, dtype=torch.bfloat16)
        q[:, 1] = torch.nan
        with (
            patch.object(base, "_sparse_attn_ops", side_effect=AssertionError),
            patch.object(base, "maybe_capture_indexer_topk") as capture,
            patch.object(
                b, "_forward_prepare", return_value=(q[:, :1], torch.ones(1, 1))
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
                y = b.forward(
                    q, None, None, layer, fb, compress_ratio=ratio, save_kv_cache=False
                )
                torch.testing.assert_close(
                    y, torch.full((1, 1, 4), value, dtype=torch.bfloat16)
                )

    def test_dense_compressor_output_and_incomplete_groups(self):
        b = object.__new__(BF16AscendAttnBackend)
        pool = object.__new__(BF16TokenToKVPool)
        b.token_to_kv_pool = pool
        buf = torch.zeros(1, 8, 1, 4, dtype=torch.bfloat16)
        pool.get_compress_buffer = lambda *_: buf
        for ratio, index in ((4, True), (4, False), (128, False)):
            b.forward_metadata = SimpleNamespace(
                start_pos=torch.tensor([0, ratio - 1, ratio, 2 * ratio - 1]),
                seqused=torch.ones(4, dtype=torch.int32),
                c4_loc=torch.tensor([0, 3, 0, 0]),
                c128_loc=torch.tensor([0, 3, -1, -1]),
            )
            kv = torch.arange(1, 5).bfloat16()[:, None].expand(-1, 4)
            compressor = SimpleNamespace(ratio=ratio, is_in_indexer=index, layer_id=2)
            b._compressor_epilog_npu(compressor, kv, None)
            self.assertEqual(buf[0, :, 0, 0].tolist(), [1, 0, 0, 2, 0, 0, 0, 0])
            buf.zero_()


if __name__ == "__main__":
    unittest.main()
