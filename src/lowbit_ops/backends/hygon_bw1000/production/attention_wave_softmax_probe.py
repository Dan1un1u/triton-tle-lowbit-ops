"""Compare Softmax scheduling and K-scale placement on the same model input."""

import argparse
import json
from pathlib import Path

import torch
import triton

from lowbit_ops.backends.hygon_bw1000.production import attention_wave_schedule_probe as schedule

from lowbit_ops.backends.hygon_bw1000.production.attention_wave_steady_probe import compile_library, load_library


CONFIGS = {
    84: "recompiled",
    85: "early-peak-per-row",
    86: "joint-peak-vote",
    87: "max-three",
    88: "lane-local-pair-sum",
    89: "lds-k-scale",
    90: "early-register-k-scale",
    91: "combined-reverse",
    92: "lds-k-scale-reverse",
    93: "lane-local-mass",
}
VECTOR_CONFIGS = {
    94: "vector-kv",
    95: "vector-k",
    96: "vector-v",
    97: "vector-kv-register-scale",
    98: "vector-kv-forward-query",
    99: "recompiled-combined-reverse",
}
COMPRESSED_CONFIGS = {
    100: "cta-restore-v-4wave",
    101: "lds-int8-v-plus-wave-restore",
    102: "direct-int8-v-plus-wave-restore",
    103: "cta-restore-v-2wave",
}
KEY_ORDER_CONFIGS = {
    104: "ascending-keys",
    105: "descending-keys",
    106: "ascending-keys-count-peak",
    107: "descending-keys-count-peak",
}
CENTER_CACHE_CONFIGS = {
    108: "recompiled-center-control",
    109: "cached-center",
    110: "cached-center-vector-v",
    111: "cached-center-vector-kv",
    112: "cached-center-k64-vector-kv",
    113: "cached-center-k16",
    114: "cached-center-q128-2wave",
    115: "cached-center-k64-vector-v",
    116: "cached-center-q64-4wave",
    117: "cached-center-q64-2wave",
}
FRAGMENT_PAIR_CONFIGS = {
    118: "paired-lds-k",
    119: "paired-lds-v",
    120: "paired-lds-kv",
    121: "reverse-keys",
    122: "paired-lds-kv-reverse-keys",
    123: "paired-lds-v-reverse-keys",
}
TOKEN_QUERY_CONFIGS = {
    123: FRAGMENT_PAIR_CONFIGS[123],
    124: "token-major-query",
    125: "token-major-query-paired-v-reverse",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--keys", type=int, nargs="+", default=(32768, 8192))
    parser.add_argument("--variants", type=int, nargs="+")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--missing-page", action="store_true")
    parser.add_argument("--reload", action="store_true")
    family = parser.add_mutually_exclusive_group()
    family.add_argument("--vector-stage", action="store_true")
    family.add_argument("--compress-value", action="store_true")
    family.add_argument("--key-order", action="store_true")
    family.add_argument("--center-cache", action="store_true")
    family.add_argument("--fragment-pairs", action="store_true")
    family.add_argument("--token-query", action="store_true")
    parser.add_argument("--fp16-vendor", action="store_true")
    args = parser.parse_args()
    if args.compress_value:
        configs, source = COMPRESSED_CONFIGS, "attention_wave_compressed_value"
    elif args.key_order:
        configs, source = KEY_ORDER_CONFIGS, "attention_wave_key_order"
    elif args.center_cache:
        configs, source = CENTER_CACHE_CONFIGS, "attention_wave_cached_center"
    elif args.fragment_pairs:
        configs, source = FRAGMENT_PAIR_CONFIGS, "attention_wave_fragment_pairs"
    elif args.token_query:
        configs, source = TOKEN_QUERY_CONFIGS, "attention_wave_token_query"
    elif args.vector_stage:
        configs, source = VECTOR_CONFIGS, "attention_wave_vector_stage"
    else:
        configs, source = CONFIGS, "attention_wave_softmax"
    if args.variants and set(args.variants) - configs.keys():
        parser.error("invalid variant for the selected kernel family")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    if args.reload:
        library, entry = load_library(Path("/work") / ("libbw1000-" + source.replace("_", "-") + ".so"))
    else:
        library, entry = compile_library(Path("/work") / (source + ".hip"))
    control_name = (
        "libbw1000-attention-wave-softmax.so" if args.compress_value or args.key_order or args.center_cache
        else "libbw1000-attention-wave-steady.so"
    )
    if args.fragment_pairs or args.token_query:
        control_name = "libbw1000-attention-wave-cached-center.so"
    control, control_entry = load_library(Path("/work") / control_name)
    schedule.SCHEDULES = configs
    replay = torch.load(args.replay, map_location="cpu", weights_only=True)["qkv"]
    result = {}
    for length in args.keys:
        row = result[str(length)] = {}
        schedule.measure(entry, control_entry, replay, length, args, row)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
