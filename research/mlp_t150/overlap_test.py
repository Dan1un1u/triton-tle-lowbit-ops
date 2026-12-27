"""Optimistic independence test before splitting the on-line MoE schedule.

Down consumes an independently prepared immutable, bit-identical activation.
This measures the available concurrency, never a valid production dataflow.
"""

from pathlib import Path
from functools import partial
import faulthandler
import statistics
import json
import torch
import micro as m

from down_store import split
from candidate import activation, project_down
import tp_float as fp


def timed(fns, n):
    # Prefill is dispatched outside captured graphs in FULL_DECODE_ONLY.
    # Stream events measure the whole join. There is no dependency between paths.
    keys = list(fns)
    stats = {k: [] for k in keys}
    for k in keys:
        fns[k]()
    torch.cuda.synchronize()
    for i in range(n):
        events = []
        for k in keys[i % len(keys) :] + keys[: i % len(keys)]:
            start, end = [torch.cuda.Event(enable_timing=True) for _ in (1, 2)]
            start.record()
            result = fns[k]()
            end.record()
            events.append((k, start, end))
            del result
        torch.cuda.synchronize()
        for k, start, end in events:
            stats[k].append(start.elapsed_time(end))
    return {k: dict(ms=statistics.median(v), sample_ms=v) for k, v in stats.items()}


def bench(c, args):
    plan = split(c.counts, 256)

    def gate():
        return activation(
            c, c.ec, c.es, c.counts, torch.bfloat16, "dual_square", plan, 2
        )

    print("preparing", c.layer, flush=True)
    q, s = gate()

    def down():
        return project_down(
            c, q, s, c.routes, c.counts, torch.bfloat16, "dual_square", plan
        )

    y = down()

    def merge():
        return fp.send(y, c.weights, 2, 32)

    baseline = {"gate": gate, "down": down, "merge": merge}
    reference = {
        n: (q, s) if n == "gate" else ((y,) if n == "down" else (merge(),))
        for n in baseline
    }
    lane = torch.cuda.Stream()

    def serial(a, b):
        return a(), b()

    def parallel(a, b):
        current = torch.cuda.current_stream()
        lane.wait_stream(current)
        with torch.cuda.stream(lane):
            aa = a()
        bb = b()
        current.wait_stream(lane)
        return aa, bb

    def diagnose(a, b):
        current = torch.cuda.current_stream()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        for e in events:
            e.record()
        torch.cuda.synchronize()
        events[0].record()
        lane.wait_stream(current)
        with torch.cuda.stream(lane):
            events[1].record()
            t = a()
            events[2].record()
        events[3].record()
        u = b()
        events[4].record()
        current.wait_stream(lane)
        torch.cuda.synchronize()
        assert t is not None and u is not None
        lo, h, x, y = [events[0].elapsed_time(e) for e in events[1:]]
        return dict(
            side=[lo, h], main=[x, y], intersection=max(0, min(h, y) - max(lo, x))
        )

    fns = dict(baseline)
    traces = {}
    for i, j in [("gate", "down"), ("gate", "merge"), ("down", "merge")]:
        for mode in ["serial", "parallel", "reverse"]:
            a, b = (i, j) if mode != "reverse" else (j, i)
            name = i + "_" + j + "_" + mode
            fns[name] = partial(
                serial if mode == "serial" else parallel, baseline[a], baseline[b]
            )
            print("diagnose", name, flush=True)
            vals = fns[name]()
            torch.cuda.synchronize()
            for k, v in zip((a, b), vals):
                items = (v,) if isinstance(v, torch.Tensor) else v
                assert len(items) == len(reference[k]) and all(
                    torch.equal(o, t) for o, t in zip(items, reference[k])
                )
            if mode != "serial":
                traces[name] = [diagnose(baseline[a], baseline[b]) for _ in range(5)]
            del vals
    perf = timed(fns, args.repeats)
    values = {k: round(x["ms"], 5) for k, x in perf.items()}
    print("RESULT", c.layer, values, flush=True)
    return dict(
        layer=c.layer, rank=c.rank, diagnostic_uncaptured=traces, ms=values, bench=perf
    )


def main():
    faulthandler.enable()
    a = m.arguments().parse_args()
    rows = []
    for chunk in a.chunks.split(","):
        rows.append(bench(m.prepare(m.load(a.rank, int(chunk))), a))
        Path("/reports/rows.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
