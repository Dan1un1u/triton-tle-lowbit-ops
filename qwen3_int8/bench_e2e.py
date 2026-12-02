"""Measure the published Qwen3 2507 float and INT8 models with vLLM."""

import argparse
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path


SIGNATURE = {
    "model_type": "qwen3_moe",
    "hidden_size": 2048,
    "moe_intermediate_size": 768,
    "num_hidden_layers": 48,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "max_position_embeddings": 262144,
}
WORKLOADS = {
    "long": (32768, 128, 1, 5),
    "decode": (1024, 256, 8, 24),
}
MODEL_ALIAS = "qwen3-30b-a3b-2507"
MAX_NUM_SEQS = 8


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def int8_scheme(scheme):
    return isinstance(scheme, dict) and scheme.get("num_bits") == 8 and scheme.get("type") == "int"


def validate_model(path, mode):
    config = read_json(path / "config.json")
    mismatches = [key for key, expected in SIGNATURE.items() if config.get(key) != expected]
    if mismatches:
        raise ValueError(f"unexpected 2507 configuration in {path}: {', '.join(mismatches)}")

    quant = config.get("quantization_config") or {}
    quant_method = quant.get("quant_method")
    desc_path = path / "quant_model_description.json"
    if mode == "float" and (quant or desc_path.exists()):
        raise ValueError(f"expected original floating-point weights in {path}")
    if mode == "int8":
        if quant_method == "compressed-tensors":
            if not any(
                int8_scheme(group.get("weights")) and int8_scheme(group.get("input_activations"))
                for group in quant.get("config_groups", {}).values()
            ):
                raise ValueError(f"checkpoint has no INT8 weight and activation scheme: {path}")
        elif desc_path.exists():
            description = read_json(desc_path)
            if not any(isinstance(value, str) and value.startswith("W8A8") for value in description.values()):
                raise ValueError(f"Ascend checkpoint description has no W8A8 tensors: {path}")
            quant_method = "ascend"
        else:
            raise ValueError(f"expected integer W8A8 metadata in {path}")

    indices = sorted(path.glob("*.safetensors.index.json"))
    if len(indices) != 1:
        raise ValueError(f"expected one sharded safetensors index in {path}")
    shard_names = set(read_json(indices[0])["weight_map"].values())
    if not shard_names:
        raise ValueError(f"empty safetensors index in {path}")
    for name in shard_names:
        if Path(name).name != name or (path / name).stat().st_size < 9:
            raise ValueError(f"invalid model shard: {name}")
    return quant_method


def wait_ready(process, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited before serving, status {process.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(2)
    raise TimeoutError(f"vLLM did not become healthy after {timeout} seconds")


def run_workload(args, name, port, *, filename=None, extra_args=()):
    input_tokens, output_tokens, concurrency, prompts = WORKLOADS[name]
    filename = filename or f"{name}.json"
    command = [
        "vllm", "bench", "serve", "--backend", "openai", "--endpoint", "/v1/completions",
        "--host", "127.0.0.1", "--port", str(port), "--model", MODEL_ALIAS,
        "--tokenizer", str(args.tokenizer), "--dataset-name", "random",
        "--random-input-len", str(input_tokens), "--random-output-len", str(output_tokens),
        "--random-range-ratio", "0.0", "--num-prompts", str(prompts), "--seed", "20261127",
        "--request-rate", "inf", "--max-concurrency", str(concurrency), "--ignore-eos",
        "--percentile-metrics", "ttft,tpot,e2el", "--save-result", "--result-dir", str(args.output),
        "--result-filename", filename, *extra_args,
    ]
    print("QWEN_BENCH_START " + json.dumps({"profile": name, "argv": command}), flush=True)
    subprocess.run(command, check=True, timeout=args.bench_timeout)
    result = read_json(args.output / filename)
    if result["completed"] != prompts or result["total_output_tokens"] != prompts * output_tokens:
        raise RuntimeError(f"{name} returned incomplete requests or output tokens")
    print("QWEN_BENCH_DONE " + json.dumps({"profile": name, "result": filename}), flush=True)
    return result


def serve_command(args, port, context, quant_method):
    command = [
        "vllm", "serve", str(args.model), "--served-model-name", MODEL_ALIAS,
        "--tokenizer", str(args.tokenizer), "--dtype", args.dtype, "--tensor-parallel-size", str(args.tp),
        "--max-model-len", str(context), "--max-num-batched-tokens", "8192", "--max-num-seqs", str(MAX_NUM_SEQS),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization), "--no-enable-prefix-caching",
        "--enable-chunked-prefill", "--host", "127.0.0.1", "--port", str(port),
    ]
    if args.graph:
        graph_config = {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": list(range(1, MAX_NUM_SEQS + 1)),
        }
        command += ["--compilation-config", json.dumps(graph_config), "--cudagraph-metrics"]
    else:
        command.append("--enforce-eager")
    if quant_method == "ascend":
        command += ["--quantization", "ascend"]
    return command


@contextmanager
def serving(command, port, timeout, logfile):
    with logfile.open("w", encoding="utf-8") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_ready(server, port, timeout)
            print("QWEN_SERVER_READY", flush=True)
            yield
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--mode", choices=("float", "int8"), required=True)
    parser.add_argument("--gemm-provider", choices=("stock", "tle"), default="stock")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tp", type=int, required=True)
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--profile", action="append", choices=WORKLOADS)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--start-timeout", type=int, default=1200)
    parser.add_argument("--bench-timeout", type=int, default=900)
    args = parser.parse_args()
    if args.gemm_provider == "tle" and (args.mode != "int8" or args.graph):
        parser.error("the TLE plugin requires INT8 weights and eager execution")
    args.model = args.model.resolve(strict=True)
    args.tokenizer = args.tokenizer.resolve(strict=True)
    args.output = args.output.resolve()
    profiles = args.profile or list(WORKLOADS)
    quant_method = validate_model(args.model, args.mode)
    args.output.mkdir(parents=True, exist_ok=False)

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    context = max(sum(WORKLOADS[profile][:2]) for profile in profiles)
    command = serve_command(args, port, context, quant_method)
    metadata = {
        "mode": args.mode, "quantization": quant_method, "dtype": args.dtype, "tp": args.tp,
        "gemm_provider": args.gemm_provider,
        "vllm": importlib.metadata.version("vllm"), "server_argv": command,
        "workloads": {profile: WORKLOADS[profile] for profile in profiles},
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("QWEN_RUN " + json.dumps(metadata), flush=True)
    logfile = args.output / "server.log"
    with serving(command, port, args.start_timeout, logfile):
        for profile in profiles:
            if args.graph:
                run_workload(args, profile, port, filename=f"warmup-{profile}.json")
            run_workload(args, profile, port)
        if args.gemm_provider == "tle":
            calls = logfile.read_text(encoding="utf-8")
            for phase in ("prefill", "decode"):
                if f"FLAGOS_INT8_GEMM_VERIFIED phase={phase} " not in calls:
                    raise RuntimeError(f"the TLE GEMM did not record a verified {phase}-sized call")


if __name__ == "__main__":
    main()
