"""Ascend 950: run directly, or use torchrun --standalone --nproc-per-node=8
on this file to exercise the real HCCL reduce-scatter as well.
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist


class TestEngramMXFP8Prefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch_npu  # noqa: F401
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        if not is_npu_arch35():
            raise unittest.SkipTest("native MXFP8 WKV requires Ascend 950")

    def test_lookup_and_exchange(self):
        from sglang.srt.hardware_backend.npu.dsv4.engram_lookup import (
            gather_engram_rows,
            unpack_engram_rows,
        )

        world = int(os.environ.get("WORLD_SIZE", "1"))
        shards = max(2, world)
        start, dim, heads, per_shard = 13, 256, 3, 5
        rows = shards * per_shard
        # Test bytes, not float comparisons: includes signed zero and NaN codes.
        codes = (torch.arange(dim) + torch.arange(rows)[:, None]).byte()
        scales = (193 + torch.arange(rows * (dim // 32))).reshape(rows, -1).byte()
        edge_ids = torch.tensor(
            [-1, start, start, start + per_shard, start + rows - 1, start + rows]
        )
        ids = torch.stack([edge_ids.roll(i) for i in range(shards)]).reshape(-1, heads)
        ids_dev = ids.t().contiguous().npu().t()  # intentionally strided
        valid = (ids >= start) & (ids < start + rows)
        local = (ids - start).clamp(0, rows - 1)
        expected = torch.cat(
            [
                table[local].masked_fill(~valid.unsqueeze(-1), 0).flatten(1)
                for table in (codes, scales)
            ],
            dim=1,
        )

        def gather(rank):
            lo, hi = rank * per_shard, (rank + 1) * per_shard
            return gather_engram_rows(
                codes[lo:hi].npu().view(torch.float8_e4m3fn),
                scales[lo:hi].npu(),
                ids_dev,
                row_start=start + lo,
            ).view(torch.int32)

        if world > 1:
            dist.init_process_group("hccl")
            try:
                rank = dist.get_rank()
                part = gather(rank)
                merged = torch.empty_like(part.chunk(world)[rank])
                dist.reduce_scatter_tensor(merged, part)
                expected = expected.chunk(world)[rank]
            finally:
                dist.destroy_process_group()
        else:
            merged = gather(0) + gather(1)
        torch.testing.assert_close(merged.view(torch.uint8).cpu(), expected)
        values, sf = unpack_engram_rows(merged.view(torch.uint8), heads * dim)
        self.assertEqual(values.dtype, torch.float8_e4m3fn)
        self.assertEqual(sf.dtype, torch.float8_e8m0fnu)
        self.assertEqual(sf.shape, (len(expected), heads * dim // 64, 2))
        planes = expected.split([heads * dim, heads * dim // 32], 1)
        for plane, ref in zip((values, sf), planes):
            torch.testing.assert_close(plane.view(torch.uint8).cpu().flatten(1), ref)

        empty = codes[:0].npu().view(torch.float8_e4m3fn)
        absent = gather_engram_rows(empty, scales[:0].npu(), ids_dev, row_start=start)
        self.assertEqual(torch.count_nonzero(absent.cpu()).item(), 0)
        idle = gather_engram_rows(empty, scales[:0].npu(), ids_dev[:0], row_start=start)
        self.assertEqual(idle.shape, (0, expected.shape[1]))

    def test_packed_wkv(self):
        from sglang.srt.hardware_backend.npu.dsv4.engram_prefill import try_packed_wkv
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            NPUMXFP8LinearMethod,
            npu_w8a8_mxfp8_linear,
        )
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.model_executor.forward_mode import ForwardMode

        # Use canonical MXFP8 produced by the original quantizer. These integers
        # have exact grouped MXFP8 representations, so even bitwise WKV output
        # should match the BF16 lookup -> dynamic activation quantization path.
        torch.manual_seed(43)
        dim, heads = 256, 3
        table = torch.randint(-8, 9, (17, dim)).bfloat16()
        ids = torch.randint(0, len(table), (32, heads))
        weight = torch.randint(-8, 9, (128, dim * heads)).bfloat16()
        q = torch.ops.npu.npu_dynamic_mx_quant
        codes, scales = q(table.npu(), dst_type=torch.float8_e4m3fn)
        wkv = ReplicatedLinear(
            dim * heads,
            weight.shape[0],
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=SimpleNamespace(
                get_quant_method=lambda layer, prefix: NPUMXFP8LinearMethod()
            ),
        )
        wkv.weight.data.copy_(weight)
        wkv.quant_method.process_weights_after_loading(wkv)
        embed = SimpleNamespace(
            tp_size=1,
            row_start=0,
            dim=dim,
            weight=codes,
            scale=scales.reshape(len(table), dim // 32),
            host_table=None,
            _offload_backend=None,
            peer=None,
        )
        layer = SimpleNamespace(embed=embed, wkv=wkv)
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        for n in (1, len(ids)):
            actual = try_packed_wkv(layer, ids[:n].npu(), batch)
            reference, _ = wkv(table[ids[:n]].flatten(1).npu())
            self.assertIsNotNone(actual)
            torch.testing.assert_close(actual.cpu(), reference.cpu(), rtol=0, atol=0)
        # Block-FP8 checkpoints relaid out into MXFP8 use a different method.
        # Check that this backend consumes E8M0 directly, not the codes alone.
        xq, xs = q(table[ids].flatten(1).npu(), dst_type=torch.float8_e4m3fn)
        out = npu_w8a8_mxfp8_linear(
            xq, wkv.weight, [128, 128], wkv.weight_scale_inv, input_scale=xs
        )
        torch.testing.assert_close(out.cpu(), reference.cpu(), rtol=0, atol=0)
        self.assertEqual(try_packed_wkv(layer, ids[:0].npu(), batch).shape, (0, 128))
        batch.forward_mode = ForwardMode.DECODE
        self.assertIsNone(try_packed_wkv(layer, ids.npu(), batch))

    def test_uniform_dispatch_on_idle_rank(self):
        from sglang.srt.arg_groups.engram_config import EngramLookup
        from sglang.srt.hardware_backend.npu.dsv4 import engram_prefill
        from sglang.srt.layers.dp_attention import DpPaddingMode
        from sglang.srt.model_executor.forward_mode import ForwardMode

        table = SimpleNamespace(
            tp_size=8, lookup=EngramLookup.ALL_REDUCE, _column_exchange_phase=None
        )
        parallel = SimpleNamespace(attn_dp_size=8, attn_cp_size=1)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.IDLE,
            global_forward_mode=ForwardMode.EXTEND,
            dp_padding_mode=DpPaddingMode.MAX_LEN,
            is_extend_in_batch=False,
        )
        with (
            patch.object(engram_prefill, "get_parallel", return_value=parallel),
            patch.object(engram_prefill, "world_dp_gather_enabled", return_value=False),
            patch.dict(os.environ, SGLANG_SCHEDULER_SKIP_ALL_GATHER="0"),
        ):
            self.assertTrue(engram_prefill._is_packed_prefill(table, batch))
            for mode in (
                ForwardMode.IDLE,
                ForwardMode.DECODE,
                ForwardMode.TARGET_VERIFY,
            ):
                batch.global_forward_mode = mode
                self.assertFalse(engram_prefill._is_packed_prefill(table, batch))


if __name__ == "__main__":
    unittest.main()
