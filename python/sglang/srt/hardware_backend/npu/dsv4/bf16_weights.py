"""Checks for a native, unquantized DeepSeek-V4 checkpoint on Ascend 950."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch


def configure_rollout(cfg) -> None:
    """Validate the standalone rollout before workers allocate their pools."""
    from sglang.srt.environ import envs

    if cfg.kv_cache_dtype not in ("auto", "bf16", "bfloat16"):
        raise ValueError("Use --kv-cache-dtype bfloat16 with DeepSeek-V4 BF16")
    if cfg.moe_a2a_backend not in (None, "none", "ascend_ops"):
        raise ValueError("Use BF16 dispatch via --moe-a2a-backend none or ascend_ops")
    if cfg.moe_a2a_backend == "ascend_ops":
        from sglang.srt.layers.moe.utils import AscendOpsConfig

        if AscendOpsConfig.from_json_str(cfg.moe_ascend_ops_config).uses_fused_op:
            raise ValueError("The A5 fused_op transport requires quantized experts")
    if (
        cfg.enable_deepseek_v4_fp4_indexer
        or envs.SGLANG_DSV4_FP4_DEQUANT.get()
        or (
            envs.SGLANG_DSV4_FP4_EXPERTS.is_set() and envs.SGLANG_DSV4_FP4_EXPERTS.get()
        )
    ):
        raise ValueError("Disable FP4 experts, dequantization and indexer for BF16")
    if (
        envs.SGLANG_OPT_USE_ONLINE_COMPRESS.get()
        or envs.SGLANG_DSV4_COMPRESS_STATE_DTYPE.get().lower()
        not in ("float32", "fp32")
    ):
        raise ValueError("The NPU compressor requires FP32 state buffers")
    if (
        cfg.speculative_algorithm
        or cfg.disaggregation_mode != "null"
        or cfg.enable_hierarchical_cache
    ):
        raise ValueError(
            "Use a standalone BF16 rollout without speculation, PD or HiCache"
        )
    if (
        cfg.enable_dsa_cache_layer_split
        or cfg.enable_prefill_cp
        or cfg.attn_cp_size > 1
        or cfg.dcp_size > 1
    ):
        raise ValueError(
            "DeepSeek-V4 BF16 requires local attention page tables without CP or layer splitting"
        )
    # Rollout workers must accept new trainer tensors in-place in ND layout.
    envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.set(True)
    # CUDA-only fast paths must stay off even for callers using Engine directly.
    envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.set(False)
    envs.SGLANG_OPT_FUSE_WQA_WKV.set(False)
    envs.SGLANG_OPT_FP8_WO_A_GEMM.set(False)
    envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.set("torch")
    envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.set(False)
    envs.SGLANG_OPT_USE_TILELANG_MHC_POST.set(False)
    envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.set(False)


def configure_bf16(model_config) -> None:
    """Run after SGLang resolves both CLI and checkpoint quantization."""
    hf = model_config.hf_config
    if hf.model_type != "deepseek_v4" or any(
        r not in (0, 4, 128) for r in getattr(hf, "compress_ratios", ())
    ):
        raise ValueError("SGLANG_DSV4_NPU_BF16 requires a DeepSeek-V4 checkpoint")
    if (
        model_config.quantization is not None
        or getattr(hf, "quantization_config", None)
        or str(getattr(hf, "expert_dtype", "")).lower() in ("fp4", "mxfp4", "fp8")
    ):
        raise ValueError(
            "SGLANG_DSV4_NPU_BF16 needs unquantized weights, including routed "
            "experts. Check the export and omit --quantization. Changing "
            "--dtype does not dequantize a packed checkpoint."
        )
    if model_config.dtype != torch.bfloat16:
        raise ValueError("SGLANG_DSV4_NPU_BF16 requires --dtype bfloat16")
    # The normal layout probe defaults to FP4 if the shard header is not
    # locally available. The BF16 loader validates the actual tensor stream.
    model_config.is_fp4_experts = False
    # Match the reference gate's FP32 matmul before sqrt(softplus) / TopK.
    hf.router_fp32 = True


def checked_bf16_weights(
    weights: Iterable[tuple[str, torch.Tensor]], *, is_nextn: bool
) -> Iterator[tuple[str, torch.Tensor]]:
    """Validate actual tensors before any implicit copy or conversion.

    Retain FP32 auxiliary parameters (mHC, norm, sink, gate, APE) and
    the integer hash map. A target-only load can ignore a separate draft.
    """
    for name, tensor in weights:
        if not is_nextn and name.startswith("mtp."):
            continue
        if name.endswith(
            (
                ".scale",
                ".scales",
                ".weight_scale_inv",
                ".weight_scale",
                ".input_scale",
                ".input_scale_inv",
                ".weight_offset",
                ".weight_packed",
                ".qweight",
                ".qzeros",
                ".zero_point",
            )
        ) or (
            tensor.dtype not in (torch.int32, torch.int64)
            if name.endswith(".tid2eid")
            else tensor.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError(
                f"Unexpected tensor in DeepSeek-V4 BF16 checkpoint: {name} ({tensor.dtype})"
            )
        if (
            name.endswith(".weight")
            and tensor.ndim >= 2
            and not name.endswith(".gate.weight")
            and tensor.dtype != torch.bfloat16
        ):
            raise ValueError(f"Expected BF16 matrix for {name}, got {tensor.dtype}")
        yield name, tensor
