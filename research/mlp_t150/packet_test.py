"""TP=2 Decode microbench, identical inputs for the unfused and fused operations."""

from datetime import timedelta
from pathlib import Path
from statistics import median
import json
import torch
import torch.distributed as dist
import micro as m
from decode_test import data, merge
from seg_tp import allreduce
from peer_combine import Pair
from decode_packet import Endpoint, local


def check(x, y):
    return int((x != y).sum())


def barrier():
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()


def capture(f, x, n):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        outs = [f(t) for _ in range(n) for t in x]
    return g, outs


def bench(f, cases, expect, repeats, inner):
    for t in cases:
        f(t)
    barrier()
    graph, ys = capture(f, cases, inner)
    barrier()
    graph.replay()
    barrier()
    diff = sum(check(v, expect[j % len(cases)]) for j, v in enumerate(ys))
    events = []
    barrier()
    for _ in range(repeats):
        a, b = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        a.record()
        graph.replay()
        b.record()
        events.append((a, b))
    barrier()
    diff += sum(check(v, expect[j % len(cases)]) for j, v in enumerate(ys))
    ts = [a.elapsed_time(b) * 1000 / (len(cases) * inner) for a, b in events]
    return dict(median_us=median(ts), us=ts, mismatch=diff)


def worker(rank, args):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/pair.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=130),
    )
    result = {}
    try:
        cases = data(rank, False)
        truth = [allreduce(x.y.clone()) for x in cases]
        pair = Pair()

        def emit(label, status):
            result[label] = status
            print(
                "RESULT",
                rank,
                label,
                {k: v for k, v in status.items() if k != "us"},
                flush=True,
            )
            Path(f"/reports/rows{rank}.json").write_text(json.dumps(result))

        import ctypes as C

        attr = C.c_int(-1)
        if hasattr(pair.lib, "cudaDeviceGetP2PAttribute"):
            status = pair.lib.cudaDeviceGetP2PAttribute(
                C.byref(attr), 3, rank, 1 - rank
            )
            print("CHECK", rank, "atomics", status, attr.value, flush=True)
        if "atomic" in args.mode:
            assert attr.value == 1 and status == 0, "no validated peer atomics"
        for mode, b, w in [
            (mode, b, w)
            for mode in args.mode.split(",")
            for b, w in [(64, 1), (128, 1), (256, 1), (256, 2), (512, 2)]
        ]:
            if args.just and str(b) != args.just:
                continue
            # The very first launch on both ranks can wait on JIT. Clear
            # every private buffer before a measured run.
            t = cases[0]
            temp = Endpoint(pair, b, w, args.limit, mode)
            temp.run(t.down, t.weights)
            barrier()
            endpoint = Endpoint(pair, b, w, args.limit, mode)
            barrier()
            r = bench(
                lambda d: endpoint.run(d.down, d.weights),
                cases,
                truth,
                args.repeats,
                args.inner,
            )
            r.update(endpoint.report())
            emit(f"packet_{mode}_{b}_{w}", r)
            barrier()
        pair.close()
        ref = [x.y for x in cases]
        emit(
            "vendor_local",
            bench(lambda d: merge(d, d.down), cases, ref, args.repeats, args.inner),
        )
        for b in (32, 64, 128, 256):
            emit(
                f"custom_local_{b}",
                bench(
                    lambda d: local(d.down, d.weights, b),
                    cases,
                    ref,
                    args.repeats,
                    args.inner,
                ),
            )
        emit(
            "vendor_tp",
            bench(
                lambda d: allreduce(merge(d, d.down)),
                cases,
                truth,
                args.repeats,
                args.inner,
            ),
        )
        emit(
            "custom_tp",
            bench(
                lambda d: allreduce(local(d.down, d.weights)),
                cases,
                truth,
                args.repeats,
                args.inner,
            ),
        )
        assert not any(
            v.get("timeouts", 0) or v["mismatch"] for v in result.values()
        ), "Invalid result, reject candidate"
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = m.arguments()
    p.add_argument("--just", default="")
    p.add_argument("--mode", default="push")
    p.add_argument("--limit", default=8192, type=int)
    torch.multiprocessing.spawn(worker, args=(p.parse_args(),), nprocs=2, join=True)
