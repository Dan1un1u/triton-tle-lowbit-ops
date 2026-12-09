"""Test HCU scheduling choices without changing the shared Attention arithmetic."""

import argparse
from importlib import import_module
import json
from pathlib import Path

import torch
import triton

from lowbit_ops.backends.hygon_bw1000.production import sweep

attention_module = import_module("lowbit_ops.ops.attention.kernels")
original_attention = attention_module._attention
launch_attention = sweep.low_bit_paged_attention


class HcuLaunch:
    def __init__(self, compiler_options):
        self.compiler_options = compiler_options

    def __getitem__(self, grid):
        original = original_attention[grid]

        def launch(*args, **kwargs):
            return original(*args, **kwargs, **self.compiler_options)

        return launch


def apply_compiler_options(*args, compiler=None, **kwargs):
    if not compiler:
        return launch_attention(*args, **kwargs)
    attention_module._attention = HcuLaunch(compiler)
    try:
        return launch_attention(*args, **kwargs)
    finally:
        attention_module._attention = original_attention


def configs():
    yield "common_q32k64", {}
    base = dict(prefill_layout="staged", block_queries=128, block_keys=64,
                query_head_group=8, num_stages=1, num_warps=4)
    yield "staged_q128k64", base
    for name, options in (
        ("schedule-attention", dict(schedule_hint="attention")),
        ("schedule-memory", dict(schedule_hint="memory-bound-attention")),
        ("schedule-combined", dict(schedule_hint="attention,memory-bound-attention")),
        ("waves2", dict(waves_per_eu=2)),
        ("waves3", dict(waves_per_eu=3)),
        ("waves4", dict(waves_per_eu=4)),
        ("mmac16", dict(matrix_instr_nonkdim=16)),
        ("kpack2", dict(kpack=2)),
    ):
        yield f"q128k64-{name}", dict(base, compiler=options)
    yield "q64k64-stages2-waves3", dict(base, block_queries=64, num_stages=2, compiler=dict(waves_per_eu=3))
    yield "q128k64-wave2-schedule", dict(base, compiler=dict(waves_per_eu=2, schedule_hint="attention"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    assert torch.cuda.device_count()==1
    assert triton.runtime.driver.active.get_current_target().arch=="gfx936"
    sweep.attention_configs = configs
    sweep.low_bit_paged_attention = apply_compiler_options
    result = sweep.attention(args.replay)
    args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
