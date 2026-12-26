"""Capture engine overlap on actual paired and single K640 tasks, separate from graph timing."""

import json
from pathlib import Path
from statistics import median
import sys
import hashlib
import os
from launch_sdnn import SdnnKernel

import torch
import vllm_xpu._C

import cohort_plan_position64 as calibration
import compact_full as full
from check_mixed_stripes_k512 import _task_order, SYMBOL, NATIVE

from probe_history import setup
from pv_features import recent_layer

setup()
layer = int(sys.argv[1])
matched = sys.argv[2:] == ["--replay"]
assert matched or not sys.argv[2:]
source = Path("/states" if matched else "/input") / f"tail-layer-{layer}.pt"
frame = torch.load(source, map_location="cpu", weights_only=True)
if matched:
    import pv_features as cfg
    calibration.HEAD_ROWS = cfg.direct_heads(layer % 48)
    assert frame["layer"] == layer % 48
q, k, v, qs, ks = (frame[key].cuda() for key in ("q", "k", "v", "qs", "ks"))
context = k.shape[1]
order = _task_order(q.device, context, 224).cpu()
raw_loader = full._native_kernel
stem = "p800_history_640_depth3"
launch = SdnnKernel(stem, Path("long_variant") / (stem + ".xpubin"))
results = {"context": context, "layer": layer, "waves": {}, "uuid": os.environ["P800_EXPECTED_UUID"],
           "sha256": hashlib.sha256(launch.blob).hexdigest()}
if matched:
    results["replay_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
for name, items in (("paired", order[order < 0]), ("single", order[order >= 0])):
    offset = (items.numel() - 12) // 2
    jobs = items[offset:offset + 12].contiguous()
    block_ids = jobs.cuda()
    out = torch.empty((8192, 32, 128), dtype=torch.bfloat16, device=q.device)
    guard = torch.empty((16, 32), dtype=torch.int32, device=q.device)
    def wrapped(symbol, device):
        if symbol != NATIVE:
            return raw_loader(symbol, device)
        def wave(*args, clusters, cores):
            if args[14] == 0:
                argv = (*args[:11], block_ids, args[12], 12, *args[14:])
                launch(*argv, clusters=12, cores=cores)
        return wave
    full._native_kernel = wrapped
    try:
        runner = full.build_compact(q, k, v, qs, ks, out, guard, SYMBOL,certified_v_gain=True,layer=layer%48,refine_peak=recent_layer(layer%48,context))
    finally:
        full._native_kernel = raw_loader
    ready, matrix, *_ = runner.stages
    prepared = ready(prepare=True)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        matrix(prepared)
    graph.replay()
    torch.cuda.synchronize()
    print("P800_K640_WAVE", name, jobs.tolist(), flush=True)
    with torch.cuda.nvtx.range(f"P800_K640_WAVE_{name.upper()}"):
        for _ in range(12):
            graph.replay()
        torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    results["waves"][name] = dict(jobs=jobs.tolist(), samples_ms=samples, median_ms=median(samples))
    Path(f"k640-waves-{layer}.json").write_text(json.dumps(results, indent=2) + "\n")
    print("P800_K640_WAVE_FINISHED", name, median(samples), flush=True)
