"""Compare the shared INT8 GEMM against the device vendor's FP16 GEMM."""

import argparse
import importlib.metadata
import json
import statistics
from pathlib import Path

import torch


PROJECTION = "model.layers.0.mlp.experts.0.down_proj"
N, K = 2048, 768


def checkpoint_tensor(root, key):
    from safetensors import safe_open

    index = json.loads((root / "model.safetensors.index.json").read_text())
    shard = root / index["weight_map"][key]
    with safe_open(shard, framework="pt", device="cpu") as file:
        return file.get_tensor(key)


def projection_weights(args, generator):
    if args.int8_checkpoint:
        weight = checkpoint_tensor(args.int8_checkpoint, PROJECTION + ".weight")
        weight_scale = checkpoint_tensor(args.int8_checkpoint, PROJECTION + ".weight_scale").float()
        vendor_weight = checkpoint_tensor(args.float_checkpoint, PROJECTION + ".weight").half()
    else:
        weight = torch.randint(-127, 128, (N, K), generator=generator, dtype=torch.int8)
        weight_scale = torch.rand((N, 1), generator=generator) * 0.01 + 0.0001
        vendor_weight = (weight.float() * weight_scale).half()
    if weight.shape != (N, K) or vendor_weight.shape != (N, K) or weight_scale.numel() != N:
        raise ValueError("unexpected expert down projection shape")
    local_k = K // args.tp_size
    start = args.tp_rank * local_k
    columns = slice(start, start + local_k)
    return weight[:, columns].contiguous(), weight_scale.reshape(N, 1), vendor_weight[:, columns].contiguous()


def latency_samples(fn, accelerator, warmup, repeats):
    for _ in range(warmup):
        fn()
    accelerator.synchronize()
    event_pairs = [(accelerator.Event(enable_timing=True), accelerator.Event(enable_timing=True)) for _ in range(repeats)]
    for start, end in event_pairs:
        start.record()
        fn()
        end.record()
    accelerator.synchronize()
    return [start.elapsed_time(end) * 1000 for start, end in event_pairs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cuda", "musa", "npu"))
    parser.add_argument("--int8-checkpoint", type=Path)
    parser.add_argument("--float-checkpoint", type=Path)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--tp-rank", type=int, default=0)
    parser.add_argument("--rows", nargs="+", type=int, default=(1, 8, 64, 128))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--graph", action="store_true", help="time device graph replays")
    args = parser.parse_args()
    if bool(args.float_checkpoint) != bool(args.int8_checkpoint):
        parser.error("supply both checkpoint paths to measure published weights")
    if min(args.warmup, args.repeats, *args.rows) < 1:
        parser.error("row counts, warmup and repeats must be positive")
    if args.tp_size < 1 or K % args.tp_size or not 0 <= args.tp_rank < args.tp_size:
        parser.error(f"tp-size must divide {K} and tp-rank must be in [0, tp-size)")

    if args.device == "npu":
        import torch_npu

        accelerator = torch_npu.npu
        vendor_linear = torch_npu.npu_linear
        vendor_name = "CANN via torch_npu.npu_linear"

        def quantize(value):
            return torch_npu.npu_dynamic_quant(value)
    elif args.device == "musa":
        import torch_musa

        from quant_attention.tensors import quantize_rows

        accelerator = torch.musa
        vendor_linear = torch.nn.functional.linear
        vendor_name = "PyTorch/MUSA FP16 linear"

        def quantize(value):
            rows = quantize_rows(value)
            return rows.codes, rows.scales
    else:
        from vllm import _custom_ops

        accelerator = torch.cuda
        torch.backends.cuda.preferred_blas_library("cublas")
        vendor_linear = torch.nn.functional.linear
        vendor_name = "cuBLAS via torch.nn.functional.linear"

        def quantize(value):
            quant, scale, _ = _custom_ops.scaled_int8_quant(value)
            return quant, scale

    import triton
    if __package__:
        from .int8_gemm import scaled_int8_gemm
    else:
        from int8_gemm import scaled_int8_gemm

    accelerator.set_device(0)
    device = torch.device(f"{args.device}:0")
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(20261127)
    host_weight, host_weight_scale, host_vendor_weight = projection_weights(args, generator)
    local_k = host_weight.shape[1]
    weight = host_weight.to(device)
    weight_scale = host_weight_scale.to(device)
    vendor_weight = host_vendor_weight.to(device)
    print("GEMM_RUNTIME " + json.dumps({
        "device": accelerator.get_device_name(0),
        "torch": torch.__version__,
        "flagtree": importlib.metadata.version("flagtree"),
        "triton_target": str(triton.runtime.driver.active.get_current_target()),
    }), flush=True)

    for rows in args.rows:
        activation = torch.randn((rows, local_k), generator=generator).half().to(device)
        quant, scale = quantize(activation)
        out = torch.empty((rows, N), device=device, dtype=torch.float16)

        def lowbit():
            return scaled_int8_gemm(quant, weight, scale, weight_scale, out=out)

        def lowbit_with_quantization():
            current_quant, current_scale = quantize(activation)
            return scaled_int8_gemm(current_quant, weight, current_scale, weight_scale, out=out)

        def vendor():
            return vendor_linear(activation, vendor_weight)

        accum = quant.cpu().int() @ host_weight.T.int()
        reference = (accum.float() * scale.cpu().float().reshape(rows, 1) * host_weight_scale.T).half().float()
        actual = lowbit().cpu().float()
        error = ((actual - reference).norm() / reference.norm()).item()
        if not error < 0.01:
            raise AssertionError(f"same-quantization relative L2 for M={rows}: {error:.8g}")
        operations = (vendor, lowbit, lowbit_with_quantization)
        graphs = []
        calls_per_graph = 1
        if args.graph:
            from quant_attention.benchmark import capture_graph

            # Capture independent calls together to amortize graph submission
            # and event overhead on short GEMMs.
            calls_per_graph = 32
            for operation in operations:
                expected = operation().clone()
                accelerator.synchronize()

                def repeated_operation():
                    for _ in range(calls_per_graph):
                        result = operation()
                    return result

                graph, result = capture_graph(accelerator, repeated_operation)
                graph.replay()
                accelerator.synchronize()
                torch.testing.assert_close(result, expected, atol=0, rtol=0)
                graphs.append(graph)
            operations = tuple(graph.replay for graph in graphs)
        before, kernel, with_quant = (
            statistics.median(latency_samples(operation, accelerator, args.warmup, args.repeats)) / calls_per_graph
            for operation in operations
        )
        print("INT8_GEMM_BENCH " + json.dumps({
            "vendor_fp16": vendor_name,
            "projection": PROJECTION,
            "weights": "public 2507 checkpoints" if args.int8_checkpoint else "synthetic",
            "activations": "seeded synthetic FP16",
            "m": rows,
            "n": N,
            "k": local_k,
            "tp_size": args.tp_size,
            "tp_rank": args.tp_rank,
            "samples_per_arm": args.repeats,
            "timing": "device_graph" if args.graph else "device_event",
            "calls_per_graph": calls_per_graph,
            "relative_l2": error,
            "vendor_fp16_us": before,
            "int8_gemm_us": kernel,
            "int8_quant_plus_gemm_us": with_quant,
            "gemm_speedup": before / kernel,
            "quant_plus_gemm_speedup": before / with_quant,
        }), flush=True)


if __name__ == "__main__":
    main()
