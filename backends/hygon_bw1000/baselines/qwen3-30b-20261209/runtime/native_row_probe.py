"""Measure aligned FP16 row kernels on the same BW1000 as the formal baselines."""

import argparse
import ctypes
import json
from pathlib import Path
import subprocess

import torch
import triton

from bench_five import DEVICE, paired, rms_reference, validate
from row_bandwidth_probe import _stream_rms
from wave_rows_probe import _swiglu_chunks


def build(root):
    source = root / "native_row_ops.hip"
    binary = root / "libbw1000-native-rows.so"
    command = ["/opt/dtk/bin/hipcc", "--offload-arch=gfx936", "-std=c++17", "-O3",
               "-ffp-contract=off", "-shared", "-fPIC", "-Rpass-analysis=kernel-resource-usage",
               str(source), "-o", str(binary)]
    process = subprocess.run(command + ["-DBW1000_RMS_DOT2=1"], capture_output=True, text=True, timeout=160)
    diagnostics = process.stdout + process.stderr
    if process.returncode:
        process = subprocess.run(command, capture_output=True, text=True, timeout=160)
        diagnostics += "\nNon-dot2 build\n" + process.stdout + process.stderr
    (root / "native-row-ops.build.log").write_text(diagnostics)
    if process.returncode:
        raise RuntimeError(process.stderr[-4500:])
    library = ctypes.CDLL(str(binary))
    library.bw1000_rms_wave.argtypes = [ctypes.c_void_p] * 3 + [
        ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_int,
    ]
    library.bw1000_swiglu_wave.argtypes = [ctypes.c_void_p] * 2 + [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
    ]
    return library


def checked_launch(entry, tensors, *parameters):
    current = torch.cuda.current_stream(tensors[-1].device).cuda_stream
    # Keep the HIP stream as a pointer and leave the variant as an integer.
    if entry(*(tensor.data_ptr() for tensor in tensors), *parameters[:-1], current, parameters[-1]):
        raise RuntimeError(f"{entry.__name__} dispatch returned a HIP error")
    return tensors[-1]


def compare(name, functions, expected):
    result, output = paired(functions, burst=5, rounds=7)
    result["l2"] = validate(name, output["candidate"], expected)
    result["elements"] = output["candidate"].numel()
    result["speedup"] = result["median_us"]["fp16"] / result["median_us"]["candidate"]
    return result


def rms_cases(library):
    from vllm import _custom_ops

    rows, width, eps = 8192, 2048, 1.0e-6
    x = torch.randn(rows, width, generator=torch.Generator().manual_seed(7042), dtype=torch.float16)
    x[0].zero_()
    gamma = torch.linspace(.7, 1.3, width).half()
    expected = rms_reference(x, gamma)
    x, gamma = x.to(DEVICE), gamma.to(DEVICE)
    fp_out, old_out, new_out = (torch.empty_like(x) for _ in range(3))

    def fp16():
        _custom_ops.rms_norm(fp_out, x, gamma, eps)
        return fp_out

    def control():
        _stream_rms[(rows,)](x, gamma, old_out, rows, 1, "", "", False,
                            num_warps=4, enable_fp_fusion=False)
        return old_out

    configs = {3: "w2-vector8", 4: "w1-vector8", 5: "w1-vector4"}
    if library.bw1000_rms_dot2_supported():
        configs.update({6: "w2-vector8-dot2", 7: "w1-vector8-dot2", 8: "w2-vector4-dot2"})
    for variant, name in configs.items():
        def candidate():
            return checked_launch(library.bw1000_rms_wave, (x, gamma, new_out), rows, eps, variant)

        yield name, compare(name, {"fp16": fp16, "triton": control, "candidate": candidate}, expected)


def swiglu_cases(library, replay):
    from aiter import silu_and_mul

    rows, width = 65536, 768
    if replay is not None:
        replay_data = torch.load(replay, map_location="cpu", weights_only=True)
        gate_up = replay_data if torch.is_tensor(replay_data) else replay_data["gate_up"]
        x = gate_up.to(DEVICE, dtype=torch.float16).contiguous()
    else:
        gen = torch.Generator(device=DEVICE).manual_seed(6695)
        x = torch.randn((rows, 2 * width), generator=gen, device=DEVICE, dtype=torch.float16)
    assert x.shape == (rows, 2 * width)
    x[0].zero_()
    gate, up = x.float().chunk(2, dim=-1)
    expected = (gate * torch.sigmoid(gate) * up).half()
    del gate, up
    fp_out, old_out, new_out = (torch.empty((rows, width), dtype=x.dtype, device=DEVICE) for _ in range(3))

    def fp16():
        silu_and_mul(fp_out, x)
        return fp_out

    def control():
        _swiglu_chunks[(rows // 8 * 6, 1)](x, old_out, 8, 128, 6, False,
                                          num_warps=2, enable_fp_fusion=False)
        return old_out

    names = ("t256-vector8", "t256-vector8-stream2", "t256-vector8-stream4",
             "t256-vector4-stream2", "t128-vector8-stream2", "t256-stream2-rcp",
             "t128-stream2-rcp", "t128-vector4-stream4-rcp")
    for variant, name in enumerate(names):
        def candidate():
            return checked_launch(library.bw1000_swiglu_wave, (x, new_out), rows, variant)

        yield name, compare(name, {"fp16": fp16, "triton": control, "candidate": candidate}, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--swiglu-replay", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    library = build(Path(__file__).resolve().parent)
    result = {"swiglu_input": str(args.swiglu_replay) if args.swiglu_replay else "seed 6695",
              "dot2_built": bool(library.bw1000_rms_dot2_supported())}
    experiments = (("rmsnorm", rms_cases(library)), ("swiglu", swiglu_cases(library, args.swiglu_replay)))
    for op, rows in experiments:
        result[op] = {}
        for name, timing in rows:
            result[op][name] = timing
            args.out.write_text(json.dumps(result, indent=2) + "\n")
            print("NATIVE_ROW", op, name, json.dumps({k:v for k,v in timing.items() if k!="samples_us"}), flush=True)


if __name__ == "__main__":
    main()
