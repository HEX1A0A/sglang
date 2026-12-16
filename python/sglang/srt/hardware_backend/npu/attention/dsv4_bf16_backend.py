"""Eager DeepSeek-V4 rollouts on Ascend 950 with no packed KV or index K."""

import torch
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    DeepseekV4AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.attention.dsv4_bf16 import bf16_sparse_attention
from sglang.srt.hardware_backend.npu.attention.dsv4_bf16_indexer import bf16_c4_topk
from sglang.srt.hardware_backend.npu.dsv4.bf16_pool import BF16TokenToKVPool
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
from sglang.srt.runtime_context import get_parallel


class BF16AscendAttnBackend(DeepseekV4AscendAttnBackend):
    """Reuse NPU RoPE, compression, capture of logical Top-K and page tables.

    Only this subclass replaces the quantizing epilogue, QLI and mixed MLA.
    The normal backend does not branch on a BF16 flag per layer or token.
    """

    def __init__(self, model_runner):
        if not is_npu_arch35():
            raise ValueError("DeepSeek-V4 NPU BF16 requires Ascend 950")
        hf = model_runner.model_config.hf_config
        tp = get_parallel().attn_tp_size
        if hf.num_attention_heads % tp or hf.o_groups % tp:
            raise ValueError(
                "Attention TP must divide both the head and output group counts"
            )
        if not cuda_graph_fully_disabled():
            raise ValueError(
                "Use --disable-decode-cuda-graph --disable-prefill-cuda-graph for BF16 rollouts"
            )
        super().__init__(model_runner)
        if not isinstance(self.token_to_kv_pool, BF16TokenToKVPool):
            raise TypeError("DeepSeek-V4 BF16 requires unquantized KV pools")

    def _kernel_metadata_from_parts(self, **kwargs):
        # The paged PyTorch operations read live sequence metadata directly.
        return {}

    def _ensure_npu_c4_indexer(self, c4_indexer, device):
        self._ensure_compressor_hadamard(c4_indexer, device)
        c4_indexer.compressor.li_kv_dtype = "bf16"

    def _compressor_epilog_npu(self, compressor, kv, forward_batch, override_loc=None):
        if not kv.shape[0]:
            return
        fm = self.forward_metadata
        loc = override_loc
        if loc is None:
            ratio = compressor.ratio
            loc = getattr(fm, f"c{ratio}_loc")
            if loc is None:
                raise ValueError(f"Missing C{ratio} slot mapping")
            # The fused compressor emits complete groups densely in batch
            # order. C4 can pad the tail with zero, a live slot on arch35.
            completed = (fm.start_pos + fm.seqused) // ratio - fm.start_pos // ratio
            rows = torch.arange(loc.numel(), device=loc.device)
            loc = loc.masked_fill(rows >= completed.sum(), -1)
        self.token_to_kv_pool.set_compress_buffer(
            compressor.layer_id, loc, kv, None, compressor.is_in_indexer
        )

    def _forward_indexer(self, c4_indexer, x, q, weights, forward_batch):
        fm = self.forward_metadata
        return bf16_c4_topk(
            q,
            self.token_to_kv_pool.get_compress_buffer(c4_indexer.layer_id, True),
            weights,
            fm.actual_seq_lengths_q_pa,
            fm.actual_seq_lengths_kv,
            fm.c4_page_table,
            self._dsv4_index_topk,
            tp_group=get_parallel().attn_tp_group
            if getattr(c4_indexer, "enable_indexer_tp", False)
            else None,
        )

    def _forward_swa(self, q, layer, forward_batch, attn_sink):
        return self._attention(q, layer, attn_sink, 0)

    def _forward_compressed(self, q, layer, forward_batch, attn_sink, compress_ratio):
        return self._attention(q, layer, attn_sink, compress_ratio)

    def _attention(self, q, layer, attn_sink, ratio):
        fm = self.forward_metadata
        pool = self.token_to_kv_pool
        swa = pool.get_swa_buffer(layer.layer_id)
        compressed = table = None
        if ratio:
            compressed = pool.get_compress_buffer(layer.layer_id, False)
            table = getattr(fm, f"c{ratio}_page_table")
            if ratio == 128:
                # The sidecar may reserve more columns than the live batch.
                capacity = fm.swa_page_table.shape[1] * swa.shape[1]
                span = ratio * compressed.shape[1]
                table = table[:, : (capacity + span - 1) // span]
        # Shared MQALayer pads TP ranks for FlashMLA, then slices the output
        # back to the local head count. Ignore uninitialized padding here.
        heads = self._dsv4_q_head_num
        return bf16_sparse_attention(
            q[:, :heads],
            swa,
            fm.swa_page_table,
            fm.actual_seq_lengths_q_pa,
            fm.actual_seq_lengths_kv,
            scale=layer.scaling,
            window=self._dsv4_sliding_window_size,
            sinks=attn_sink[:heads] if attn_sink is not None else None,
            ratio=ratio,
            compressed=compressed,
            compressed_table=table,
            topk=fm.c4_topk_indices if ratio == 4 else None,
        )
