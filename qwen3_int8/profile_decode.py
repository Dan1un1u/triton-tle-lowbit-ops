"""Profile the previous 1K/256, concurrency-eight vLLM workload."""

import argparse
import importlib.metadata
import json
import socket
from pathlib import Path

from bench_e2e import WORKLOADS, run_workload, serve_command, serving, validate_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("float", "int8"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path, default=Path("/models"))
    parser.add_argument("--cuda-only", action="store_true")
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    args.model = args.models / args.mode
    args.tokenizer = args.models / "float"
    args.dtype, args.tp = "bfloat16", 1
    args.gpu_memory_utilization = 0.9
    args.bench_timeout = 600
    args.output.mkdir(parents=True, exist_ok=False)
    trace_dir = args.output / "trace"
    trace_dir.mkdir()

    method = validate_model(args.model, args.mode)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    context = max(sum(workload[:2]) for workload in WORKLOADS.values())
    profile = {
        "profiler": "torch",
        "torch_profiler_dir": str(trace_dir),
        "torch_profiler_activities": ["CUDA"] if args.cuda_only else ["CPU", "CUDA"],
        "torch_profiler_record_shapes": False,
        "torch_profiler_with_memory": False,
        "torch_profiler_with_stack": False,
        "torch_profiler_dump_cuda_time_total": False,
        "torch_profiler_use_gzip": True,
        "ignore_frontend": True,
        "delay_iterations": 32,
        "max_iterations": 20,
    }
    command = serve_command(args, port, context, method)
    command += ["--async-scheduling", "--profiler-config", json.dumps(profile)]
    if args.cuda_only:
        command += ["--worker-cls", "decode_profile_worker.DecodeProfileWorker"]
    else:
        command += ["--scheduler-cls", "decode_profile_scheduler.DecodeProfileScheduler"]
    metadata = {
        "mode": args.mode,
        "quantization": method,
        "vllm": importlib.metadata.version("vllm"),
        "server_argv": command,
        "workload": WORKLOADS["decode"],
        "profiler": profile,
    }
    (args.output / "profile.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with serving(command, port, 240, args.output / "server.log"):
        reference = None
        if not args.cuda_only:
            reference = run_workload(args, "decode", port, filename="reference.json")
        captured = run_workload(args, "decode", port, filename="profiled.json", extra_args=("--profile",))
        if reference and reference["total_input_tokens"] != captured["total_input_tokens"]:
            raise RuntimeError("profiled and reference requests have different input token counts")
    traces = sorted(trace_dir.glob("*.pt.trace.json*"))
    if not traces:
        raise RuntimeError(f"no worker trace was written for {args.mode}")
    for trace in traces:
        print(f"QWEN_DECODE_TRACE {args.mode} {trace} {trace.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()
