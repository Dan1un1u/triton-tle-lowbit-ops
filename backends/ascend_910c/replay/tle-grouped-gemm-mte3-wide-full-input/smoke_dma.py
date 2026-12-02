"""Exercise active tails and conflicting routes before timing the full kernel."""
from functools import partial
import json
from pathlib import Path

import torch
import torch_npu

import bench_gemm_profile as bench
from bench_tle_n_reuse import pack
from dma_runtime import BINARIES, LAYOUTS, launch, link_atomic, schedule
from live_route_kernels import BK

WIDTH = 2048
TOKENS = 8192


def cpu_reference(codes, weights, counts, row_scale, col_scale, ids):
    value = torch.zeros((TOKENS, WIDTH), dtype=torch.float32)
    start = 0
    for expert, count in enumerate(counts.tolist()):
        if not count:
            continue
        stop = start + count
        mm = codes[start:stop].int() @ weights[expert].int().T
        row_value = mm.float() * row_scale[start:stop, None] * col_scale[expert].float()
        value.index_add_(0, ids[start:stop].long(), row_value)
        start = stop
    return value


@torch.inference_mode()
def main():
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(20261130)
    counts = torch.zeros(128, dtype=torch.int32)
    counts[[0, 3, 127]] = torch.tensor([23, 137, 109], dtype=torch.int32)
    rows = int(counts.sum())
    a_cpu = torch.randint(-7, 8, (rows, 384), dtype=torch.int8, generator=rng)
    w_cpu = torch.randint(-7, 8, (128, WIDTH, 384), dtype=torch.int8, generator=rng)
    scale_cpu = torch.rand(rows, generator=rng) * 0.04
    col_cpu = torch.rand(128, WIDTH, generator=rng).bfloat16()
    base_map = (torch.arange(rows) * 3 % 73).int()
    tail = (-torch.ones((-rows) % 8, dtype=torch.int32))
    ids = torch.cat((base_map, tail)).npu()
    a, row_scale, col_scale = a_cpu.npu(), scale_cpu.npu(), col_cpu.npu()
    weight = {arm: pack(w_cpu, bn, BK).npu() for arm, (_, bn) in LAYOUTS.items()}
    counts_npu = counts.npu()
    scratch = torch.full((TOKENS + 2, WIDTH), -58.0, dtype=torch.float32, device="npu")
    active = scratch[1:-1]
    kernels = {
        arm: link_atomic(Path("/result/link"), a, weight[arm], row_scale, col_scale,
                         schedule(counts_npu, rows, arm), ids, active, arm=arm)
        for arm in BINARIES
    }
    arms = {}

    def call(name):
        active.zero_()
        plan = schedule(counts_npu, rows, name)
        launch(kernels, name, a, weight[name], row_scale, col_scale, plan, ids, active)
        return active

    bench.CALLS_PER_GRAPH = 1
    for arm in BINARIES:
        print("FLAGOS_ATOMIC_SMOKE_CAPTURE", arm, flush=True)
        arms[arm] = bench.capture(partial(call, arm))[0]
    two_groups = torch.zeros_like(counts)
    two_groups[[1, 127]] = torch.tensor([23, rows - 23], dtype=torch.int32)
    cases = [
        ("shifted_identity", counts, torch.arange(rows, dtype=torch.int32) + 301, scale_cpu),
        ("tail_and_collisions", counts, base_map, scale_cpu),
        ("reverse_and_repeated", counts, base_map.flip(0), scale_cpu * 0.75),
        ("two_active_experts", two_groups, torch.arange(rows).int() * 2, scale_cpu * 1.25),
        ("restore_first", counts, base_map, scale_cpu),
    ]
    checks = {}
    for case, group_counts, mapping, scale in cases:
        counts_npu.copy_(group_counts)
        ids[:rows].copy_(mapping)
        row_scale.copy_(scale)
        ref = cpu_reference(a_cpu, w_cpu, group_counts, scale, col_cpu, mapping)
        total = ref.norm().item()
        row = {}
        # Each replay includes clearing the whole result.
        for arm, graph in arms.items():
            for _ in range(2):
                graph.replay()
                torch.npu.synchronize()
                actual = active.cpu()
                assert torch.isfinite(actual).all()
                error = (actual - ref).norm().item() / total
                outside = bool((scratch[0] == -58).all()) and bool((scratch[-1] == -58).all())
                active_rows = actual.abs().amax(1).nonzero().flatten()
                total_error = (actual.sum(0) - ref.sum(0)).norm().item() / ref.sum(0).norm().item()
                row[arm] = {"relative_l2": error, "guard_rows": outside,
                            "nonzero_rows": int(active_rows.numel()), "first_nonzero": active_rows[:8].tolist(),
                            "row_collapsed_relative_l2": total_error, "passes": outside and error < 2e-6}
                print("FLAGOS_ATOMIC_SMOKE_CASE", case, arm, error, outside, row[arm]["first_nonzero"], flush=True)
                assert outside, (case, arm)
        checks[case] = row
    Path("/result/smoke-report.json").write_text(json.dumps({
        "completed": True, "prepared_rows": rows, "shape": [TOKENS, WIDTH],
        "tested_binaries": BINARIES, "checks": checks,
        "passed_arms": [name for name in BINARIES if all(case[name]["passes"] for case in checks.values())],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
