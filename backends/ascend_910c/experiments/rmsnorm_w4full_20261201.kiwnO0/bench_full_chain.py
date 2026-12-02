"""Time the entire integer RMSNorm to W4A8 projection on Ascend 910C."""

import argparse
import hashlib
import json
import math
import statistics
from importlib.metadata import version
from pathlib import Path

from bench import _int_expectations, _mismatches, validate_device
from bench_layout import checked_replay, expected_scratch
from prefill_data import repeat_case_rows
from projection_data import add_projection_weight_arguments, load_fixtures, load_site_weights, prepare_projection


CONFIGS = {
    "unfused": (False, "staged"),
    "rms_fused": (True, "staged"),
    "w4_fused": (False, "inline"),
    "both_fused": (True, "inline"),
    "rms_fused_matched": (True, "staged_matched"),
}


def pipeline_class():
    from device_opt import ProjectionVariant
    from kernels import projection_tiles, w4_projection_tiles
    from split_front import launch_unfused_input
    from tiled_scratch import launch_cube_tiled, launch_decode_u8_tiled, scratch_shape

    class FullChain(ProjectionVariant):
        def __init__(self, case, rms_fused, w4_mode, device):
            rows = case.fixture.residual.shape[0]
            columns, width = case.weight_i8.shape
            base = w4_projection_tiles(rows)
            group = 1 if rows == 1 else 8
            if w4_mode == "inline":
                super().__init__(case, "w4_u8", device=device, cube_tile=base, m_group=group)
            else:
                if w4_mode == "staged_matched":
                    bm, bn, bk = base
                    cube_tile = (bm * group, bn, bk)
                    pack_tile = base
                else:
                    cube_tile = projection_tiles(rows, columns)
                    pack_tile = base if rows == 1 else (64, 128, 64)
                super().__init__(case, "w4_stage_u8", device=device, cube_tile=cube_tile, pack_tile=pack_tile)
                self.decoded_scratch = self.decoded_scratch.view(scratch_shape(columns, width, self.cube_tile))
            self.rms_fused = rms_fused
            self.w4_mode = w4_mode
            self.tiled_scratch = self.staged

        def _launch_input(self, buffers, rows):
            if self.rms_fused:
                return super()._launch_input(buffers, rows)
            return launch_unfused_input(
                buffers["x"], buffers["signed_input"], buffers["square_sum"], buffers["rho_q16"],
                self.lut, self.sx, self.zx, self.eps_q8, rows,
            )

        def _launch_dot(self, buffers, rows):
            if not self.staged:
                return super()._launch_dot(buffers, rows)
            launch_decode_u8_tiled(
                self.weight_packed, self.decoded_scratch, self.columns, self.pack_tile, self.cube_tile,
            )
            return launch_cube_tiled(
                buffers["signed_input"], self.decoded_scratch, buffers["raw_dot"],
                rows, self.columns, self.cube_tile,
            )

    return FullChain


def measure(calls, outputs, npu, args):
    names = tuple(calls)
    results = {}
    for call in calls.values():
        for _ in range(args.warmup):
            call()
        npu.synchronize()
    for mode in args.timing:
        print(f"  Timing entire path, {mode}", flush=True)
        graphs, checks = {}, {}
        if mode == "graph":
            for name, call in calls.items():
                graphs[name], checks[name] = checked_replay(call, outputs[name], npu, args.calls)
        samples = {name: [] for name in names}
        for repeat in range(args.samples):
            offset = repeat % len(names)
            for name in names[offset:] + names[:offset]:
                start, end = npu.Event(enable_timing=True), npu.Event(enable_timing=True)
                npu.synchronize()
                start.record()
                if mode == "graph":
                    graphs[name].replay()
                else:
                    for _ in range(args.calls):
                        calls[name]()
                end.record()
                end.synchronize()
                latency = float(start.elapsed_time(end)) * 1000 / args.calls
                if not math.isfinite(latency) or latency <= 0:
                    raise RuntimeError(f"Invalid full-path latency for {name}")
                samples[name].append(latency)
        results[mode] = {}
        for name, values in samples.items():
            timing = {"median_us": statistics.median(values), "min_us": min(values), "samples_us": values}
            if name in checks:
                timing["graph_replay_mismatches"] = checks[name]
            results[mode][name] = timing
            print(f"    {name} {timing['median_us']:.3f} us", flush=True)
    return results


def run_case(case, device, npu, args, projection_type):
    rows = case.fixture.residual.shape[0]
    expected = {**_int_expectations(case, "irq"), "u8": case.fixed_expected_u8}
    report = {
        "site": case.fixture.site, "rows": rows,
        "phase": "decode" if rows == 1 else "prefill",
        "fixture_source_rows": 1 if rows == 1 else 64,
        "projection_width": case.weight_i8.shape[0],
        "fixture_sha256": hashlib.sha256(case.fixture.path.read_bytes()).hexdigest(),
        "reference_sha256": {key: hashlib.sha256(expected[key]).hexdigest() for key in ("raw_dot", "u8")},
        "variants": {},
    }
    print(f"{report['site']} {report['phase']} M{rows} N{report['projection_width']}", flush=True)
    calls, outputs = {}, {}
    for name, (rms_fused, w4_mode) in CONFIGS.items():
        if name == "rms_fused_matched" and not args.matched_control:
            continue
        try:
            projection = projection_type(case, rms_fused, w4_mode, device)
            projection.call()
            actual = projection.result("irq")
            correctness = validate_device({"irq": actual}, case)["irq"]
            if not correctness["passed"]:
                raise RuntimeError(f"{name} differs from reference: {correctness}")
            fields = {field: (projection.buffers["irq"][field], value) for field, value in expected.items()}
            if projection.staged:
                scratch = expected_scratch(case, projection)
                if _mismatches(projection.decoded_scratch.cpu().numpy(), scratch, "decoded W4 scratch"):
                    raise RuntimeError(f"{name} decoded weights differ from reference")
                fields["decoded_scratch"] = projection.decoded_scratch, scratch
            report["variants"][name] = {
                "rms_frontend_fused": rms_fused, "w4_projection": w4_mode,
                "kernel_launches_per_call": (1 if rms_fused else 2) + (2 if projection.staged else 1) + 1,
                "weight": projection.weight_metadata(), "correctness": correctness,
                "output_sha256": {key: hashlib.sha256(actual[key]).hexdigest() for key in ("raw_dot", "u8")},
            }
            calls[name], outputs[name] = projection.call, fields
            print(f"  {name} bitwise PASS", flush=True)
        except Exception as error:
            if name != "rms_fused_matched" or not args.allow_matched_failure:
                raise
            report["variants"][name] = {"passed": False, "error": str(error)[-4500:]}
            print(f"  Optional matched tile: {str(error)[-350:]}", flush=True)
    report["full_path_timing"] = measure(calls, outputs, npu, args)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, nargs="+", required=True)
    add_projection_weight_arguments(parser)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--samples", type=int, default=15)
    parser.add_argument("--calls", type=int, default=96)
    parser.add_argument("--timing", choices=("stream", "graph"), nargs="+", default=("graph", "stream"))
    parser.add_argument("--matched-control", action="store_true")
    parser.add_argument("--allow-matched-failure", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.calls) < 1:
        parser.error("Warmup, samples and calls must be positive")

    import torch
    import torch_npu
    import triton

    npu = torch.npu
    npu.set_device(f"npu:{args.device}")
    projection_type = pipeline_class()
    fixtures = load_fixtures(args.fixtures)
    references = prepare_projection(fixtures, load_site_weights(args), weight_bits=4)
    report = {
        "passed": True,
        "environment": {"device_name": npu.get_device_name(args.device), "device": args.device,
                        "torch_npu": str(torch_npu.__version__), "triton": str(triton.__version__),
                        "flagtree": version("flagtree")},
        "settings": {"warmup": args.warmup, "samples": args.samples, "calls_per_sample": args.calls,
                     "timing_scope": "device-resident FP32 residual to device-written U8",
                     "unit": "microseconds per complete path"},
        "cases": [],
    }
    for source_rows in (64, 1):
        for site in ("input", "post_attention"):
            case = references[site, source_rows]
            if source_rows == 64:
                case = repeat_case_rows(case, 1024)
            report["cases"].append(run_case(case, f"npu:{args.device}", npu, args, projection_type))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"PASS | {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
