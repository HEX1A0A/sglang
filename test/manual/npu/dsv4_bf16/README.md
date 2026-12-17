# DeepSeek-V4-Flash BF16 on Ascend 950

This is an opt-in path for single-node post-training rollouts on A5.
SGLang generates samples, returns log probabilities and accepts refreshed
weights. An external trainer owns gradients and optimizer steps. The
launcher sets `SGLANG_ENABLE_DSV4_NPU_BF16=1`. The default A5 KV layout stays
packed when the flag is off. The previous name `SGLANG_DSV4_NPU_BF16`
is a deprecated alias. The new name takes precedence.

Run the launcher with `bash` so its kernel settings stay in that process.
For a custom Engine, apply the exports in `launch.sh` before importing
SGLang in a dedicated worker process. Initialization reports incompatible
settings without rewriting the caller's kernel switches. The worker checks
the device, graph mode and attention TP before constructing the layers.

The target loads unquantized BF16 projections and experts. SWA, C4, C128
and the C4 index keys use BF16 rows without quantization scales. Attention
and index selection use tiled PyTorch operations on the selected device.
The router, softmax, compressor state and other stability-sensitive
reductions retain FP32. Token IDs, slots and page tables remain integer.
This path needs validation on A5 hardware before use in production.

## Requirements

- Use an initialized Ascend 950 SGLang environment with the CANN,
  torch-npu and sgl-kernel-npu versions from the
  [NPU Dockerfile](../../../../docker/npu.Dockerfile). Run the commands
  from the root of this checkout, including when using an existing image.
- Supply a local DeepSeek-V4-Flash BF16 safetensors export with its
  tokenizer and config. Expert projections must be separate
  `w1/w2/w3` or `gate_proj/down_proj/up_proj` tensors. Packed FP4/FP8
  checkpoints require a separate export. Changing the config alone
  cannot convert their weights.
- The baseline uses TP8, EP1, eager execution, context length 8192,
  chunk size 2048, page size 128 and no radix caching or speculation.
  Allow room for the model, runtime workspaces and KV pools on every
  device. Attention TP must divide both 64 heads and 8 output groups.
  This mode does not support CP, layer splitting, PD or HiCache. The
  launcher selects ND weights so that trainer updates can write in place.

## Verify on the target host

```bash
export MODEL_PATH=/path/to/DeepSeek-V4-Flash-BF16
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python3 test/manual/npu/dsv4_bf16/check_ops.py --device npu
bash test/manual/npu/dsv4_bf16/launch.sh
```

The operator check compares C4 Top-K and all three attention ratios
against a CPU reference. The launcher first checks the config, shard
headers, offsets and shapes of 33,368 required matrices. To run that
check independently, use `python3 test/manual/npu/dsv4_bf16/check_checkpoint.py "$MODEL_PATH"`.
It skips `mtp.*` and does not verify tensor contents or completeness of
auxiliary parameters. Confirm that the worker logs show `dtype=torch.bfloat16`
for `DSV4 BF16 SWA`, `C4`, `C128` and `C4.index_K`. For Flash, the last
dimension should be 512 for KV and 128 for the index. Startup checks
the allocated tensors and requires an empty index scale buffer.

Once the server is ready, run this in another terminal.

```bash
python3 test/manual/npu/dsv4_bf16/smoke.py --chunked-prefill-size 2048
```

Expect `PASS 7 prompts, 8 tokens each`. The test crosses page and
compression boundaries, exercises a chunked prefill and a variable-length
batch, and checks token counts and finite output log probabilities.
The default endpoint is `http://127.0.0.1:30000`. Set `PORT` for the
launcher and `--base-url` for the client if needed.

For an accuracy comparison, save results from a known-good BF16 server
running the same checkpoint and chunk size, then compare on the A5 host.
The comparison requires identical greedy IDs and checks the absolute
log-probability error for each token. The example tolerance is adjustable.

```bash
python3 test/manual/npu/dsv4_bf16/smoke.py --base-url "$REFERENCE_URL" \
  --chunked-prefill-size 2048 --write-reference ref.json
python3 test/manual/npu/dsv4_bf16/smoke.py --chunked-prefill-size 2048 \
  --reference ref.json --atol 0.05
```

## Post-training checks

Stop the previous server before starting another run on the same devices.
To check a weight update, start an isolated Engine with the same launcher.

```bash
REFIT_TEST=1 bash test/manual/npu/dsv4_bf16/launch.sh
```

Use `Engine.update_weights_from_tensor` with its default `load_format=None`
and `flush_cache=True` inside a weight-update session. BF16 rollout rejects
`load_format="direct"` because it skips dtype checks and the refresh of
the per-rank attention sink.

The test independently changes and restores layer 2 WKV, the attention sink
and one routed expert's down projection. It uses the layer 2 hash table
(`tid2eid`) to select an expert for the final prompt token. Each update
must change at least one generated ID or log probability. Each restore
must recover the original greedy IDs and log probabilities (absolute
tolerance 0.01). The private Engine flushes its cache on all six updates.
The on-disk checkpoint stays unchanged.

For replay, start a new server with attention DP equal to TP. This gives
the mainline indexer capturer one attention TP rank per group.

```bash
REPLAY=1 bash test/manual/npu/dsv4_bf16/launch.sh
```

In a second terminal, set `MODEL_PATH` to the same checkpoint and run

```bash
python3 test/manual/npu/dsv4_bf16/smoke.py --chunked-prefill-size 2048 \
  --replay-config "$MODEL_PATH/config.json" --timeout 1800
```

This adds a request that validates the causal C4 index set and the range
and uniqueness of routed expert IDs. Fixed hash layers are excluded from
the expert ID check because mainline HashTopK does not capture them.

## Existing A5 model regression checks

Use a fresh shell with both `SGLANG_ENABLE_DSV4_NPU_BF16` and its old alias unset. Run the existing
weight's normal production command separately on the base commit and on
this branch, using the same device set, graph settings, image and load.
Do not use the BF16 launcher for this comparison. Compare greedy IDs and
log probabilities on fixed prompts. For throughput and latency, run the
same client against each server after warm-up, repeating at least three
times. For example, with the server on port 30000, run

```bash
python3 -m sglang.benchmark.server_traffic --backend sglang \
  --host 127.0.0.1 --port 30000 --dataset-name random \
  --random-input-len 2048 --random-output-len 128 --random-range-ratio 1 \
  --max-concurrency 8 --num-prompts 128 --output-file "${RUN_ID:-trial}.jsonl"
```

Compare output throughput, TTFT, inter-token latency and peak device memory
against baseline variation. Check that the default V4 kernels still use
`mixed_quant_sparse_flash_mla` and `quant_lightning_indexer`.

## CPU checks without a checkpoint

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python3 -m unittest test/registered/unit/npu/attention/test_dsv4_bf16_{attention,indexer}.py
python3 test/manual/npu/dsv4_bf16/check_ops.py --device cpu
```

These checks exercise the reference math and input validation. They do
not exercise the Ascend compressor, HCCL collectives or full model loading.
