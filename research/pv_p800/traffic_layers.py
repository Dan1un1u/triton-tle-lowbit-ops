"""Matched traffic captures with known V-read width and a no-change control.

The prepacked arm is a bound only. Its conversion happens before the marked
history region. Timings under XProfiler are never formal performance results.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median

import torch
import release_test as core


def measure(arms, index, repeat):
    names = ["pinned", "packed"]
    assert set(names) == set(arms)
    graphs = {}
    samples = {name: {} for name in names}
    for name, launch in arms.items():
        launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch()
        graphs[name] = graph
        graph.replay()
        torch.cuda.synchronize()
    for block in range(4):
        for name in names if block in (0, 3) else names[::-1]:
            tag = f"PV_K640_BW_{index}_{block}_{name}"
            graph = graphs[name]
            graph.replay()
            torch.cuda.synchronize()
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            with torch.cuda.nvtx.range(tag):
                a.record()
                for _ in range(repeat):
                    graph.replay()
                b.record()
                b.synchronize()
            samples[name][tag] = a.elapsed_time(b)
            print("BW_HISTORY", tag, samples[name][tag], flush=True)
    return {name: dict(ms=median(by_tag.values()) / repeat, marked_ms=by_tag)
            for name, by_tag in samples.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--indices", nargs="+", type=int, default=[99, 147, 166])
    p.add_argument("--out", type=Path, default=Path("traffic_layers.json"))
    p.add_argument("--repeat", type=int, default=12)
    args = p.parse_args()
    core.setup()
    core.full.DIRECT_NORMALIZE_MODE = "direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"] = "1"
    kernels = {n: core.SdnnKernel(core.STEM, Path("arms", n+".xpubin"))
               for n in ("pinned", "packed")}
    assert len({op.function.value for op in kernels.values()}) == 2
    result = dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                  binaries={k: sha256(op.blob).hexdigest() for k, op in kernels.items()},
                  repeat=args.repeat, rows={})
    assert len(set(result["binaries"].values())) == 2
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.indices:
            core.measure = lambda arms: measure(arms, i, args.repeat)
            row = core.check(i, args.input/f"tail-layer-{i}.pt", kernels)
            result["rows"][i] = row
            args.out.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
