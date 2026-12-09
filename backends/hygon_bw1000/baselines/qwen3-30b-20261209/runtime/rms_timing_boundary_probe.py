"""Pair RMSNorm device kernel durations with graph timing on the same buffers."""

import argparse
import ctypes
import json
from pathlib import Path
import statistics

import torch
import triton
from vllm import _custom_ops

from bench_five import DEVICE, capture, paired, rms_reference, validate
from native_row_probe import checked_launch


ROWS, WIDTH, EPS = 8192, 2048, 1.0e-6


def entries(folder):
    native_library = ctypes.CDLL(str(folder / "libbw1000-rms-one-barrier.so"))
    vector_library = ctypes.CDLL(str(folder / "libbw1000-rms-grouped-vector.so"))
    native = native_library.bw1000_rms_one_barrier
    grouped = vector_library.bw1000_rms_grouped_vector
    args = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_int]
    native.argtypes = args
    grouped.argtypes = args + [ctypes.c_void_p]
    native.restype = grouped.restype = ctypes.c_int
    return native, grouped


def data(generator):
    src = torch.randn((ROWS, WIDTH), dtype=torch.float16, generator=generator)
    src[0].zero_()
    src[1].mul_(2048)
    src[2].mul_(2**-14)
    gain = (torch.rand((WIDTH,), generator=generator) * .6 + .7).half()
    return src.to(DEVICE), gain.to(DEVICE), torch.empty_like(src, device=DEVICE), rms_reference(src, gain)


def arms(inputs, entry):
    x, gain, y, _ = inputs
    native, grouped = entry

    def fp16():
        _custom_ops.rms_norm(y, x, gain, EPS)
        return y

    def experiment(config):
        stream = torch.cuda.current_stream(x.device).cuda_stream
        status = grouped(x.data_ptr(), gain.data_ptr(), y.data_ptr(), ROWS, EPS, stream, config, None)
        if status:
            raise RuntimeError(f"Grouped RMSNorm returned HIP status {status}")
        return y

    def reference_native():
        return checked_launch(native, (x, gain, y), ROWS, EPS, 0)

    return dict(fp16=fp16, one_barrier=reference_native, vector=lambda: experiment(0),
                copy=lambda: experiment(11))


def repeated(launch, count):
    def calls():
        output = None
        for _ in range(count):
            output = launch()
        return output

    return calls


def profile_paired(results, node_count):
    keys = ("fp16", "one_barrier", "vector", "copy")
    graphs = {key: capture(repeated(results[key], node_count))[0] for key in keys}
    for graph in graphs.values():
        graph.replay()
    torch.cuda.synchronize()
    device_events = {key: [] for key in keys}
    wall_events = {key: [] for key in keys}
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    rounds = 7
    with torch.profiler.profile(activities=activities) as profile:
        for repeat in range(rounds):
            for key in keys if repeat % 2 == 0 else reversed(keys):
                start.record()
                graphs[key].replay()
                stop.record()
                stop.synchronize()
                wall_events[key].append(start.elapsed_time(stop) * 1000.0 / node_count)
    for event in profile.events():
        if not str(event.device_type).endswith("CUDA"):
            continue
        name = event.name
        if "rms_norm_kernel" in name:
            key = "fp16"
        elif "rms_one_barrier<" in name:
            key = "one_barrier"
        elif "grouped_rows<4, 1, 16, false, false, false>" in name:
            key = "vector"
        elif "grouped_rows<4, 1, 16, false, true, false>" in name:
            key = "copy"
        else:
            continue
        device_events[key].append(event.self_device_time_total)
    if not all(len(x) == rounds * node_count for x in device_events.values()):
        raise RuntimeError(f"Unexpected per-operator trace coverage: {[len(x) for x in device_events.values()]}")
    device = {key: statistics.median(values) for key, values in device_events.items()}
    wall = {key: statistics.median(values) for key, values in wall_events.items()}
    return dict(device_medians_us=device, event_medians_us=wall, device_samples_us=device_events,
                event_samples_us=wall_events, median_ratios={k: device["fp16"] / device[k] for k in keys})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    generator = torch.Generator().manual_seed(66012)
    result = {}
    native = entries(args.out.parent)
    for idx in range(3):
        fixture = data(generator)
        x, _, y, expected = fixture
        launches = arms(fixture, native)
        rec = dict(timings={}, profile={})
        for count in (1, 4, 16):
            measures, _ = paired({k: repeated(a, count) for k, a in launches.items()},
                                 burst=16 // count, rounds=19)
            fw = {k: v / count for k, v in measures["median_us"].items()}
            rec["timings"][str(count)] = dict(per_operator_us=fw,
                                              ratios={k: fw["fp16"] / fw[k] for k in fw},
                                              graph_samples_us=measures["samples_us"])
        rec["relative_l2"] = {k: validate(k, launches[k](), expected) for k in ("one_barrier", "vector")}
        if not torch.equal(launches["copy"](), x):
            raise RuntimeError("Copy does not match input")
        for count in (1, 16):
            rec["profile"][str(count)] = profile_paired(launches, count)
        result[str(idx)] = rec
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print("RMS_BOUNDARY", idx, {k: dict(t=v["per_operator_us"], x=v["ratios"])
                                    for k,v in rec["timings"].items()},
              {k: dict(g=v["device_medians_us"], x=v["median_ratios"])
               for k,v in rec["profile"].items()}, flush=True)


if __name__ == "__main__":
    main()
