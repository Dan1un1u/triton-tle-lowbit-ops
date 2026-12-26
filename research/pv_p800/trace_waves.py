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

torch.set_num_threads(6)
layer = int(sys.argv[1])
calibration.USE_VISIBLE_PREFIX = True
calibration.USE_VECTOR_BUCKETS = True
calibration.PREFIX_SAMPLE_KEYS = 64
calibration.HISTORY_SAMPLE_KEYS = 192
calibration.PEAK_ONLY_SAMPLE_BY_CONTEXT = {16384: 64}
calibration.PEAK_MASS_MULTIPLIER = 4.
full.USE_DENSE_DENOMINATOR = True
full.USE_CONTIGUOUS_GUARD = True
full.SHORT_LONG_FIRST = True
full.LONG_EXP_PRESET = True
full.LONG_TAIL_COST_ORDER = True
full.PV_NORMALIZE_CONTEXTS = (24576, 32768)
full.LONG_KEY_TILE_CONTEXTS = frozenset((24576, 32768))
full.COMPACT_PREFILL_K_SCALE = True
frame = torch.load(Path("/input") / f"tail-layer-{layer}.pt", map_location="cpu", weights_only=True)
q, k, v, qs, ks = (frame[key].cuda() for key in ("q", "k", "v", "qs", "ks"))
context = k.shape[1]
order = _task_order(q.device, context, 224).cpu()
raw_loader = full._native_kernel
stem = "p800_history_640_depth3"
launch = SdnnKernel(stem, Path("long_variant") / (stem + ".xpubin"))
results = {"context": context, "layer": layer, "waves": {}, "uuid": os.environ["P800_EXPECTED_UUID"],
           "sha256": hashlib.sha256(launch.blob).hexdigest()}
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
        runner = full.build_compact(q, k, v, qs, ks, out, guard, SYMBOL,layer=layer%48)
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
