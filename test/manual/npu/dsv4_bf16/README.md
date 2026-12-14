# DeepSeek-V4-Flash BF16 on Ascend 950

This is an opt-in correctness path for a single-node A5 deployment. The
launcher sets `SGLANG_DSV4_NPU_BF16=1`. The default A5 KV layout stays
packed when the flag is off.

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
  device. `TP_SIZE` must divide both 64 heads and 8 output groups.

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
auxiliary parameters. Confirm that the worker logs contain
`DeepSeek-V4 A5 BF16: unquantized SWA, C4, C128 and index K`.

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

## CPU checks without a checkpoint

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python3 -m unittest test/registered/unit/npu/attention/test_dsv4_bf16_{attention,indexer}.py
python3 test/manual/npu/dsv4_bf16/check_ops.py --device cpu
```

These checks exercise the reference math and input validation. They do
not exercise the Ascend compressor, HCCL collectives or full model loading.
