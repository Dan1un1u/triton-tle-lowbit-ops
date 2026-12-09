
"""Build and compare two alternative LDS slot schedules on real model inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics as stats
import subprocess

import torch
import triton

from bench_five import capture, rms_reference, validate
from native_row_probe import checked_launch
from rms_balanced import native_entry
from rms_timing_boundary_probe import EPS, ROWS, WIDTH, arms, entries


def build(root, binary, variant):
    flags = ["/opt/dtk/bin/hipcc", "--offload-arch=gfx936", "-std=c++17", "-O3",
             "-DBW_RMS_DPP_BROADCAST", "-ffp-contract=off"]
    source = str(root / f"rms_lds_{variant}.hip")
    jobs = (
        (["-shared", "-fPIC", "-Rpass-analysis=kernel-resource-usage", "-o", str(binary)], "build"),
        (["--cuda-device-only", "-S", "-o", str(root / f"rms-lds-{variant}.s")], "asm"),
    )
    for options, name in jobs:
        result = subprocess.run([*flags, *options, source], capture_output=True, text=True, timeout=120)
        (root / f"rms-lds-{variant}.{name}.log").write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(result.stderr[-6000:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--tensors", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=101)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--variant", choices=("slots", "ctas"), default="slots")
    parser.add_argument("--mode")
    args = parser.parse_args()

    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    root = args.out.parent
    source = json.loads(args.capture.read_text())
    assert source["complete"] and source["graph_mode"] == "FULL_DECODE_ONLY"
    specs = source["fixtures"]
    keys = {(d["layer"], d["chunk"]) for d in specs}
    assert len(specs) == 12 and keys == {(a,b) for a in (0,23,47) for b in (1,2,3,4)}

    fixed_lib = root / "libbw1000-rms-lds-join.so"
    slots_lib = root / f"libbw1000-rms-lds-{args.variant}.so"
    if args.build:
        build(root, slots_lib, args.variant)
    fixed = native_entry(fixed_lib, "bw1000_rms_lds_join")
    slots = native_entry(slots_lib, f"bw1000_rms_lds_{args.variant}")
    choices = {
        "slots": {"scheduled_slot": 0, "transposed_slot": 1},
        "ctas": {"slot_single_row": 0, "slot_paired_rows": 1, "single_row_full_mask": 2},
    }[args.variant]
    if args.mode:
        if args.mode not in choices:
            parser.error(f"{args.mode} is not part of {args.variant}")
        choices = {args.mode: choices[args.mode]}
    functions = {"fixed_leader": (fixed, 2)}
    functions.update({name: (slots, mode) for name, mode in choices.items()})
    labels = ["fp16", *functions]

    burst = 16
    report = dict(
        shape=[ROWS, WIDTH], dtype="FP16", seed=args.seed, graph_batch=burst,
        rounds=args.rounds, input_hash=source["input_sha256"], fixtures={},
        binary_sha256={x.name: hashlib.sha256(x.read_bytes()).hexdigest() for x in (fixed_lib, slots_lib)},
    )
    if report["binary_sha256"][fixed_lib.name] != json.loads(
        (root / "rms-join-holdout-a.json").read_text()
    )["binary_sha256"]["candidate"]:
        raise RuntimeError("The fixed control binary has changed")

    vendor = entries(root)
    graphs, buffers = {}, {}
    for spec in specs:
        key = f"{spec['layer']:02d}-{spec['chunk']}"
        stored = torch.load(args.tensors / spec["filename"], map_location="cpu", weights_only=True)
        cpu_x, cpu_g = stored["activation"], stored["gain"]
        assert stored["record"] == spec and spec["epsilon"] == EPS
        assert cpu_x.shape == (ROWS, WIDTH) and cpu_g.shape == (WIDTH,)
        assert cpu_x.dtype == cpu_g.dtype == torch.float16
        ref = rms_reference(cpu_x, cpu_g)
        x, g = cpu_x.to("cuda"), cpu_g.to("cuda")
        params = (x, g, torch.empty_like(x))
        buffers[key] = params
        launches = {"fp16": arms((*params, ref), vendor)["fp16"]}
        expected = checked_launch(fixed, params, ROWS, EPS, 2).clone()
        errors = {}
        for name, (entry, mode) in functions.items():
            def launch(e=entry, m=mode, b=params):
                return checked_launch(e, b, ROWS, EPS, m)

            params[2].fill_(float("nan"))
            result = launch()
            if not torch.equal(expected, result):
                raise RuntimeError(f"LDS scheduling changed any output at {key} for {name}")
            errors[name] = validate(name, result, ref)
            launches[name] = launch
        report["fixtures"][key] = dict(relative_l2=errors, output_values=x.numel(),
                                      bitwise_same=True, samples_us={k: [] for k in labels})
        graphs[key] = {name: capture(fn)[0] for name, fn in launches.items()}
        print("RMS_SLOTS_INPUT", key, errors, flush=True)

    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    order = list(graphs)
    rng = random.Random(args.seed)
    for turn in range(args.rounds):
        rng.shuffle(order)
        for i, key in enumerate(order):
            shift = (turn + i) % len(labels)
            order_in_fixture = labels[shift:] + labels[:shift]
            if turn // len(labels) % 2:
                order_in_fixture.reverse()
            for label in order_in_fixture:
                graph = graphs[key][label]
                a.record()
                for _ in range(burst):
                    graph.replay()
                b.record()
                b.synchronize()
                report["fixtures"][key]["samples_us"][label].append(a.elapsed_time(b) * 1000 / burst)

    output = report["fixtures"]
    for key, row in output.items():
        latency = {name: stats.median(series) for name, series in row["samples_us"].items()}
        row["median_us"] = latency
        row["speedup"] = {name: latency["fp16"] / latency[name] for name in functions}
        print("RMS_SLOTS_SAMPLE", key, latency, row["speedup"], flush=True)
    report["summary"] = {}
    for name in functions:
        ratios = [row["speedup"][name] for row in output.values()]
        gains = [row["median_us"]["fixed_leader"] - row["median_us"][name] for row in output.values()]
        report["summary"][name] = dict(pass_count=sum(x >= 1.2 for x in ratios),
                                       min_speedup=min(ratios), median_speedup=stats.median(ratios),
                                       max_speedup=max(ratios), min_gain_us=min(gains),
                                       median_gain_us=stats.median(gains))
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("RMS_SLOTS_COMPLETE", report["summary"], flush=True)


if __name__ == "__main__":
    main()
