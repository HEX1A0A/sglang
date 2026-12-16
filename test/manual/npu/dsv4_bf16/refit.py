"""Start a private Engine and verify a trainer update, cache flush and restore."""

import random
import sys
from pathlib import Path

from check_checkpoint import canonical_name
from safetensors import safe_open
from smoke import OUTPUT_TOKENS, check_output, compare


def read_projection(root):
    target = "layers.2.attn.wkv.weight"
    for shard in sorted(root.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118 - safe_open is not iterable
                if canonical_name(key) == target:
                    return key, f.get_tensor(key)
    raise ValueError(f"Missing {target}")


def update(engine, name, tensor):
    def require_success(result):
        success, message = result
        if not success:
            raise RuntimeError(message)

    require_success(engine.begin_weight_update())
    try:
        require_success(
            engine.update_weights_from_tensor([(name, tensor)], flush_cache=True)
        )
    finally:
        require_success(engine.end_weight_update())


def check(engine, name, original):
    prompt = random.Random(950).choices(range(1024, 50000), k=129)

    def sample():
        out = engine.generate(
            input_ids=prompt,
            sampling_params={
                "temperature": 0,
                "max_new_tokens": OUTPUT_TOKENS,
                "ignore_eos": True,
            },
            return_logprob=True,
            logprob_start_len=-1,
        )
        return {"refit": check_output("refit", prompt, out)}

    before = sample()
    try:
        update(engine, name, original.new_zeros(original.shape))
        changed = sample()
    finally:
        update(engine, name, original)
    compare(sample(), before, atol=0.01)
    if changed == before:
        raise ValueError(
            "Zeroing the KV projection did not change any token or log probability"
        )
    print(f"PASS BF16 refit and restore of {name}")


if __name__ == "__main__":
    import os

    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    args = prepare_server_args(sys.argv[1:])
    name, weight = read_projection(Path(os.environ["MODEL_PATH"]))
    engine = Engine(server_args=args)
    try:
        check(engine, name, weight)
    finally:
        engine.shutdown()
