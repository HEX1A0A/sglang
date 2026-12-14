"""Checks for a native, unquantized DeepSeek-V4 checkpoint on Ascend 950."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch


def configure_bf16(model_config) -> None:
    """Run after SGLang resolves both CLI and checkpoint quantization."""
    hf = model_config.hf_config
    if hf.model_type != "deepseek_v4":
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
