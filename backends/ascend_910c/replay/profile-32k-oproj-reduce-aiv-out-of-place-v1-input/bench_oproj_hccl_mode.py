"""Compare TP2 reduction modes at the fixed model's projection boundaries."""

import argparse
import csv
from datetime import timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu

from bench_oproj_reduce_32k import graph_bench, reference, source, weights


def relative_l2(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def profile(graph, directory):
    api = torch_npu.profiler
    options = api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level1, data_simplification=False)
    with api.profile(activities=[api.ProfilerActivity.NPU, api.ProfilerActivity.CPU],
                     experimental_config=options,
                     on_trace_ready=api.tensorboard_trace_handler(str(directory))) as record:
        graph.replay()
        torch.npu.synchronize()
        record.step()
    result = []
    for file in sorted(directory.rglob("op_summary*.csv")):
        with file.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        names = sorted({row.get("Type", "") + " " + row.get("Name", "") for row in rows})
        result.append({"source": str(file.relative_to(directory)),
                       "sha256": sha256(file.read_bytes()).hexdigest(), "operators": names})
    return result


def compare(m, rank, host_weight, host_scale, weight, scale, out):
    host_x = source(m, rank)
    x = host_x.npu()
    rows = torch.unique(torch.tensor([0, m // 3, m * 2 // 3, m - 1]))
    expected = reference(m, rows, host_weight, host_scale)

    def matmul():
        codes, row_scale = torch_npu.npu_dynamic_quant(x)
        return torch_npu.npu_quant_matmul(codes, weight, scale, pertoken_scale=row_scale,
                                         output_dtype=torch.bfloat16)

    def matmul_reduce():
        partial = matmul()
        dist.all_reduce(partial)
        return partial

    graph_bench.CALLS_PER_GRAPH = 16 if m == 1 else 4
    graph_bench.ROUNDS = 32
    graphs = {}
    for label, call in (("projection", matmul), ("projection_all_reduce", matmul_reduce)):
        dist.barrier()
        graphs[label] = graph_bench.capture(call)

    graph, output = graphs["projection_all_reduce"]
    graph.replay()
    torch.npu.synchronize()
    result = output.cpu()
    error = relative_l2(result.index_select(0, rows), expected)
    assert torch.isfinite(result).all().item() and error < 0.01, (rank, m, error)
    dist.barrier()
    samples = graph_bench.interleaved(graphs)
    measured = {label: median(times) for label, times in samples.items()}
    print("FLAGOS_HCCL_OPROJ", os.environ.get("HCCL_OP_EXPANSION_MODE", "default"), rank, m,
          measured, error, flush=True)
    profiles = profile(graph, out / f"rank{rank}-m{m}")
    return {"mode": os.environ.get("HCCL_OP_EXPANSION_MODE", "default"),
            "relative_l2": error, "output_sha256": sha256(result.view(torch.int16).numpy().tobytes()).hexdigest(),
            "median_us": measured, "samples_us": samples, "profiles": profiles}


@torch.inference_mode()
def worker(rank, out, checkpoint):
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    assert torch.npu.device_count() == 2
    dist.init_process_group("hccl", init_method="tcp://127.0.0.1:29608", rank=rank, world_size=2,
                            timeout=timedelta(seconds=100))
    try:
        host_weight, host_scale = weights(checkpoint)
        width = host_weight.shape[1] // 2
        shard = host_weight[:, rank * width:(rank + 1) * width].T.contiguous().npu()
        torch.npu.config.allow_internal_format = True
        weight = torch_npu.npu_format_cast(shard, 29)
        assert torch_npu.get_npu_format(weight) == 29
        torch.npu.config.allow_internal_format = False
        scale = host_scale.npu()
        results = {m: compare(m, rank, host_weight, host_scale, weight, scale, out) for m in (1, 8192)}
        (out / f"rank{rank}.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    finally:
        dist.destroy_process_group()


def main(output, checkpoint):
    output.parent.mkdir(parents=True, exist_ok=True)
    mp.spawn(worker, args=(output.parent, checkpoint), nprocs=2, join=True)
    ranks = [json.loads((output.parent / f"rank{rank}.json").read_text()) for rank in range(2)]
    for shape in ("1", "8192"):
        assert ranks[0][shape]["output_sha256"] == ranks[1][shape]["output_sha256"]
    output.write_text(json.dumps({"completed": True, "physical_devices": [2, 3], "ranks": ranks}, indent=2)
                      + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    options = parser.parse_args()
    main(options.output, options.checkpoint)
