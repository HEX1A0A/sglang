"""Start a private Engine and verify a trainer update, cache flush and restore."""

import random
import sys
from pathlib import Path

from check_checkpoint import canonical_name
from safetensors import safe_open
from smoke import OUTPUT_TOKENS, check_output, compare


def read_tensor(root, target):
    for shard in sorted(root.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118 - safe_open is not iterable
                name = canonical_name(key).replace(".topk.tid2eid", ".gate.tid2eid")
                if name == target:
                    return key, f.get_tensor(key)
    raise ValueError(f"Missing {target}")


def refit_cases(root, last_token):
    # The third hash layer routes the last prompt token deterministically.
    # Select a live expert so the first output logprob exercises its down projection.
    _, mapping = read_tensor(root, "layers.2.ffn.gate.tid2eid")
    expert = mapping[last_token, 0].item()
    for target in (
        "layers.2.attn.wkv.weight",
        "layers.2.attn.attn_sink",
        f"layers.2.ffn.experts.{expert}.w2.weight",
    ):
        name, original = read_tensor(root, target)
        # Suppress attention with a large positive sink. Zero may already
        # be the learned value on some heads.
        replacement = original.new_full(
            original.shape, 100 if target.endswith("attn_sink") else 0
        )
        yield name, original, replacement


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


def check(engine, root):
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
    for name, original, replacement in refit_cases(root, prompt[-1]):
        try:
            update(engine, name, replacement)
            changed = sample()
        finally:
            update(engine, name, original)
        compare(sample(), before, atol=0.01)
        if changed == before:
            raise ValueError(
                f"Updating {name} did not change any token or log probability"
            )
        print(f"PASS BF16 refit and restore of {name}")


if __name__ == "__main__":
    import os

    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    args = prepare_server_args(sys.argv[1:])
    engine = Engine(server_args=args)
    try:
        check(engine, Path(os.environ["MODEL_PATH"]))
    finally:
        engine.shutdown()
