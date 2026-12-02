"""Collect device counters for the retained mixed Attention and CANN FP16."""

from collections import defaultdict
import csv
from hashlib import sha256
from statistics import median

import torch
import torch_npu


def summarize_trace(source):
    with source.open(newline="", encoding="utf-8-sig") as stream:
        kernels = defaultdict(list)
        for row in csv.DictReader(stream):
            kernels[row["Name"]].append(row)
    report = {}
    for name, rows in kernels.items():
        measures = {}
        for key in rows[0]:
            if key != "Duration(us)" and not key.startswith(("aic_", "aiv_")):
                continue
            try:
                values = [float(row[key]) for row in rows]
            except (TypeError, ValueError):
                continue
            if any(values):
                measures[key] = median(values)
        report[name] = {"count": len(rows), "median_counters": measures}
    return report


def profile_graph(graph, path, metric):
    api = torch_npu.profiler
    options = api._ExperimentalConfig(
        profiler_level=api.ProfilerLevel.Level2, aic_metrics=getattr(api.AiCMetrics, metric),
        data_simplification=False,
    )
    with api.profile(
        activities=[api.ProfilerActivity.NPU, api.ProfilerActivity.CPU], experimental_config=options,
        on_trace_ready=api.tensorboard_trace_handler(str(path)),
    ) as recorder:
        for _ in range(3):
            graph()
            torch.npu.synchronize()
            recorder.step()
    traces = []
    for source in path.rglob("kernel_details.csv"):
        traces.append({"csv": str(source.relative_to(path.parent.parent)),
                       "sha256": sha256(source.read_bytes()).hexdigest(),
                       "kernels": summarize_trace(source)})
    if not traces:
        raise RuntimeError(f"No kernel_details.csv for {metric} in {path}")
    return traces


def profile_prepared_graphs(graphs, root):
    report = {}
    for name in ("s8_core", "cann_fp16_ready", "s8_update_8k"):
        report[name] = {}
        for metric in ("PipeUtilization", "MemoryAccess"):
            try:
                report[name][metric] = profile_graph(graphs[name], root / name / metric, metric)
            except (AttributeError, RuntimeError, ValueError) as error:
                report[name][metric] = {"error": str(error)}
            print("FLAGOS_SHARED_CORE_PROFILE", name, metric, flush=True)
    return report
