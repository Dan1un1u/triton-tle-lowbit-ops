"""Compare a dedicated AIV AllReduce group with the current TP2 reduction."""
import argparse
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu

from bench_oproj_hccl_mode import profile, relative_l2
from bench_oproj_reduce_32k import graph_bench, source, weights


from hccl_aiv_out_of_place import DirectAivSum


WIDTH = 2048
ARMS = ("aiv_group_reduce", "direct_aiv_sum")


def cpu_projection(weight, column_scale, factor):
    partials = []
    for rank in (0, 1):
        values = (source(1, rank) * factor[rank]).bfloat16().float()
        row_scale = values.abs().amax() / 127.0
        codes = (values / row_scale).round().clamp(-127, 127).int()
        sliced = weight[:, rank * WIDTH:(rank + 1) * WIDTH].T.contiguous().int()
        partials.append(((codes @ sliced).float() * row_scale * column_scale.float()).bfloat16())
    return (partials[0].float() + partials[1].float()).bfloat16()


@torch.inference_mode()
def worker(rank, directory, checkpoint):
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    assert torch.npu.device_count() == 2
    dist.init_process_group("hccl", init_method="tcp://127.0.0.1:29608", rank=rank, world_size=2,
                            timeout=timedelta(seconds=55))
    native = None
    try:
        w_cpu, sc_cpu = weights(checkpoint)
        shard = w_cpu[:, rank * WIDTH:(rank + 1) * WIDTH].T.contiguous().npu()
        torch.npu.config.allow_internal_format = True
        weight = torch_npu.npu_format_cast(shard, 29)
        torch.npu.config.allow_internal_format = False
        cs = sc_cpu.npu()
        actual = source(1, rank).npu()
        options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
        options.hccl_config = {"hccl_op_expansion_mode": 3}
        aiv = dist.new_group([0, 1], timeout=timedelta(seconds=55), backend="hccl", pg_options=options)
        warm = torch.ones(1, device="npu", dtype=torch.bfloat16)
        dist.all_reduce(warm, group=aiv)
        assert warm.item() == 2
        native = DirectAivSum(rank)
        one = torch.full((1, WIDTH), rank + 1, device=f"npu:{rank}", dtype=torch.bfloat16)
        assert native(one).eq(3).all().item() and one.eq(rank + 1).all().item()
        dist.barrier()
        graph_bench.CALLS_PER_GRAPH = 24
        graph_bench.ROUNDS = 40

        def run(arm):
            q, row_scale = torch_npu.npu_dynamic_quant(actual)
            partial = torch_npu.npu_quant_matmul(q, weight, cs, pertoken_scale=row_scale,
                                                 output_dtype=torch.bfloat16)
            if arm == "direct_aiv_sum":
                return native(partial)
            out = partial.clone()
            dist.all_reduce(out, group=aiv)
            return out

        graphs, tests = {}, {}
        factors = ((1.0, 1.0), (0.5, -0.25), (1.0, 1.0))
        expected = [cpu_projection(w_cpu, sc_cpu, x) for x in factors]
        for arm in ARMS:
            dist.barrier()
            row = {}
            try:
                graph, value = graph_bench.capture(lambda: run(arm))
                hashes, errors = [], []
                for factor, ref in zip(factors, expected, strict=True):
                    actual.copy_((source(1, rank) * factor[rank]).npu())
                    graph.replay()
                    torch.npu.synchronize()
                    observed = value.cpu()
                    assert observed.dtype == torch.bfloat16 and observed.shape == ref.shape
                    e = relative_l2(observed, ref)
                    assert torch.isfinite(observed).all().item() and e < 0.01, (rank, arm, e)
                    hashes.append(sha256(observed.view(torch.int16).numpy().tobytes()).hexdigest())
                    errors.append(e)
                assert hashes[0] == hashes[2] and hashes[0] != hashes[1]
                row.update(relative_l2=errors, output_hashes=hashes)
                if arm != "aiv_group_reduce":
                    assert hashes == tests["aiv_group_reduce"]["output_hashes"], (rank, arm, hashes)
                graphs[arm] = graph, value
            except (AssertionError, RuntimeError, ValueError, TypeError) as exc:
                if arm == "aiv_group_reduce":
                    raise
                graphs.pop(arm, None)
                row["failure"] = str(exc)[-3400:]
            support = torch.tensor([int(arm in graphs)], device="npu")
            dist.all_reduce(support, op=dist.ReduceOp.MIN)
            if not support.item():
                graphs.pop(arm, None)
            tests[arm] = row
            print("FLAGOS_TP2_AIV_GROUP_CHECK", rank, arm, row, flush=True)

        dist.barrier()
        samples = graph_bench.interleaved(graphs)
        medians = {name: median(values) for name, values in samples.items()}
        print("FLAGOS_TP2_AIV_GROUP_TIMES", rank, medians, flush=True)
        report = dict(rank=rank, checks=tests, samples_us=samples, median_us=medians, profiles={})
        local = directory / f"rank{rank}.json"
        local.write_text(json.dumps(report, indent=2) + "\n")
        for name, (graph, _) in graphs.items():
            dist.barrier()
            report["profiles"][name] = profile(graph, directory / f"rank{rank}-{name}")
        local.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        if native is not None:
            torch.npu.synchronize()
            native.close()
        dist.destroy_process_group()


def main(output, checkpoint):
    output.parent.mkdir(parents=True, exist_ok=True)
    mp.spawn(worker, args=(output.parent, checkpoint), nprocs=2, join=True)
    ranks = [json.loads((output.parent / f"rank{r}.json").read_bytes()) for r in (0, 1)]
    assert ranks[0]["median_us"].keys() == ranks[1]["median_us"].keys()
    for name in ranks[0]["median_us"]:
        assert ranks[0]["checks"][name]["output_hashes"] == ranks[1]["checks"][name]["output_hashes"]
    output.write_text(json.dumps(dict(completed=True, shape=[1, WIDTH], physical_devices=[2, 3],
                                     ranks=ranks, graph_iterations=40,
                                     boundary="dynamic W8A8 O projection followed by graph-captured AIV TP2 sum", aiv_hccl_option=3),
                                indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    main(**vars(parser.parse_args()))
