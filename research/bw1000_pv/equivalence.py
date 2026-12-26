"""Exact cross-schedule tests on an already compiled PV family, outside latency runs."""

import argparse
import json
from pathlib import Path

import torch
from bench_five import capture
from operator_base import Fixture
from pv_op import Candidate
from pv_stage import Native


@torch.no_grad()
def compare(api, args, n, dtype):
    # Each capture is retained and receives the same *changing* data. Reusing
    # the frozen 32K tensor alone cannot expose a stale graph input or a race.
    f = Fixture(args.layer, n, dtype, vendor=False)
    states = {}
    for v in args.variants:
        c = Candidate(f, api, args.tail, v)
        g, y = capture(c)
        states[v] = c, g, y
    anchor = args.variants[0]
    results = {
        str(v): dict(replays=0, different=0, max_differences=0, retry_disagreements=0, nondeterministic=0)
        for v in args.variants
    }
    rng = torch.Generator(device=f.q.device).manual_seed(701311 + n)
    changes = 0
    previous = None
    for j in range(args.inputs):
        if j:
            # Cover both dense and peaked attention, all KV heads, and a
            # different subset of modified value rows on each repetition.
            f.q.normal_(mean=0.0, std=(0.33, 1.0, 3.5, 0.7)[j % 4], generator=rng)
            f.k[-8192:].normal_(mean=0.0, std=(0.1, 1.0, 0.7)[j % 3], generator=rng)
            f.v[-8192:].normal_(mean=0.0, std=(0.015, 0.03, 0.06)[j % 3], generator=rng)
        keys = args.variants if j % 2 == 0 else args.variants[::-1]
        first = {}
        for cycle in range(args.burst):
            for v in keys:
                c, g, y = states[v]
                g.replay()
                if v not in first:
                    first[v] = y.clone(), c.flags.clone()
                else:
                    if not torch.equal(
                        first[v][0].view(torch.int16), y.view(torch.int16)
                    ) or not torch.equal(first[v][1], c.flags):
                        results[str(v)]["nondeterministic"] += 1
                results[str(v)]["replays"] += 1
        target, mask = first[anchor]
        if previous is not None:
            changes += int(not torch.equal(previous, target))
        previous = target
        for v in keys:
            y, flags = first[v]
            row = results[str(v)]
            assert torch.isfinite(y).all()
            diff = int(torch.count_nonzero(y.view(torch.int16) != target.view(torch.int16)))
            row["different"] += int(diff > 0)
            row["max_differences"] = max(row["max_differences"], diff)
            row["retry_disagreements"] += int(not torch.equal(mask, flags))
    assert changes == args.inputs - 1
    return dict(
        dtype=str(dtype),
        keys=n,
        layer=args.layer,
        elements=previous.numel(),
        input_changes=changes,
        reference=anchor,
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", type=int, nargs="+", required=True)
    parser.add_argument("--tail", type=int, default=256)
    parser.add_argument("--inputs", type=int, default=8)
    parser.add_argument("--burst", type=int, default=3)
    parser.add_argument("--keys", type=int, nargs="+", default=[32768])
    parser.add_argument("--layer", type=int, default=47)
    a = parser.parse_args()
    assert len(a.variants) == len(set(a.variants)) and a.inputs >= 2 and a.burst >= 2
    torch.set_num_threads(4)
    api = Native()
    info = dict(binary=api.digest, stage=api.source, args=vars(a), complete=False, tests=[])
    out = Path("equivalence.json")
    for n in a.keys:
        for dt in (torch.float16, torch.bfloat16):
            group = compare(api, a, n, dt)
            info["tests"].append(group)
            print(dt, n, group["results"], flush=True)
            out.write_text(json.dumps(info, indent=2) + "\n")
    info["complete"] = True
    out.write_text(json.dumps(info, indent=2) + "\n")
