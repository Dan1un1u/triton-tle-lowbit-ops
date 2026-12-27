"""Two-rank prefill diagnostic. BF16 sums use the platform's NCCL-compatible process group."""

from datetime import timedelta
import json
import os
from contextlib import nullcontext
from pathlib import Path
from statistics import median
import torch
import torch.distributed as dist
from micro import arguments, load, prepare, setup, describe, ixf
from segments import pipeline, local, mk


def allreduce(y):
    dist.all_reduce(y)
    return y


def async_reduce(c, partitions):
    width = 2048 // partitions
    meta = mk.metadata(c.counts)
    works = []
    blocks = []
    for j in range(partitions):
        y = local(c, c.q, c.s, c.routes, meta, c.weights, ixf, j * width, width)
        works.append(dist.all_reduce(y, async_op=True))
        blocks.append(y)
    for work in works:
        work.wait()
    return torch.cat(blocks, dim=1) if partitions > 1 else blocks[0]


def diagnose(rank, fn, name):
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        fn()
        torch.cuda.synchronize()
    file = Path(f"/reports/trace-{rank}-{name}.json")
    prof.export_chrome_trace(str(file))
    trace = json.loads(file.read_text())["traceEvents"]
    events = sorted(
        (
            r["ts"],
            r["dur"],
            r.get("args", {}).get("stream", r.get("tid")),
            r["name"].split("(")[0][:38],
        )
        for r in trace
        if r.get("ph") == "X" and r.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    )
    assert events
    return [
        [round(t - events[0][0], 2), round(length, 2), s, k]
        for t, length, s, k in events
    ]


def measure(fns, n):
    for _ in range(3):
        for f in fns.values():
            f()
    samples = {k: [] for k in fns}
    names = list(fns)
    dist.barrier()
    torch.cuda.synchronize()
    events = []
    for i in range(n):
        shift = i % len(names)
        for key in names[shift:] + names[:shift]:
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            _ = fns[key]()
            b.record()
            events.append((key, a, b))
    torch.cuda.synchronize()
    for key, a, b in events:
        samples[key].append(a.elapsed_time(b))
    return {k: dict(ms=median(v), times=v) for k, v in samples.items()}


def worker(rank, args):
    if args.connections:
        os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = str(args.connections)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method="file:///reports/tp.init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=150),
    )
    aux = torch.cuda.Stream(priority=-1 if args.priority else 0)
    candidate = torch.cuda.Stream() if args.nondefault else None
    rows = []
    try:
        with torch.no_grad(), torch.cuda.stream(
            candidate
        ) if candidate else nullcontext():
            for ci in args.chunks.split(","):
                c = setup(prepare(load(rank, int(ci))))
                outcome = allreduce(c.out.clone())
                fns = {}
                for p in [1, 2, 4, 8]:
                    for overlap in [False, True] if p > 1 else [False]:
                        name = ("pipe" if overlap else "seq") + str(p)
                        fns[name] = lambda p=p, ov=overlap, c=c: pipeline(
                            c,
                            c.q,
                            c.s,
                            c.routes,
                            c.counts,
                            c.weights,
                            ixf,
                            allreduce,
                            p,
                            aux if ov else None,
                        )
                for p in (2, 4, 8):
                    fns[f"async{p}"] = lambda p=p, c=c: async_reduce(c, p)
                for k, fn in fns.items():
                    assert torch.equal(fn(), outcome), (rank, c.layer, k)
                result = measure(fns, args.repeats)
                for k, fn in fns.items():
                    assert torch.equal(fn(), outcome), (rank, c.layer, k, "post")
                print(
                    "RESULT",
                    rank,
                    c.layer,
                    {k: round(v["ms"], 4) for k, v in result.items()},
                    flush=True,
                )
                diagnosis = (
                    {
                        key: diagnose(rank, fns[key], key)
                        for key in ("seq2", "pipe2", "async2")
                    }
                    if args.trace
                    else None
                )
                rows.append(
                    dict(
                        **describe(c),
                        measurements=result,
                        bitwise=True,
                        diagnosis=diagnosis,
                    )
                )
                Path(f"/reports/rows{rank}.json").write_text(json.dumps(rows, indent=1))
                del c, fns, outcome
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--trace", action="store_true")
    p.add_argument("--connections", type=int)
    p.add_argument("--nondefault", action="store_true")
    p.add_argument("--priority", action="store_true")
    options = p.parse_args()
    assert torch.cuda.device_count() == 2
    torch.multiprocessing.spawn(worker, args=(options,), nprocs=2, join=True)
