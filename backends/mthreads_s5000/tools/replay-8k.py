#!/usr/bin/env python3
"""Verify or replay the frozen 8,192-token Prefill configuration."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parents[1]
BASELINE = BACKEND / "baselines/qwen3-30b-20261206"
LOCK = json.loads((BASELINE / "runtime-lock.json").read_text())
WORKLOAD = LOCK["workload"]
METRICS = ("prefill_s", "decode_s", "wall_s")


def check(condition, description):
    if not condition:
        raise ValueError(description)


def check_hash(path, expected):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    check(hasher.hexdigest() == expected, f"SHA-256 mismatch: {path}")


def check_manifest(root, manifest):
    for row in manifest.read_text().splitlines():
        expected, _, filename = row.partition("  ")
        check(len(expected) == 64 and filename, f"Invalid file manifest: {manifest}")
        check_hash(root / filename, expected)


def verify_runtime(project, overlay, full=False):
    image_id = LOCK["image"]["id"]
    actual = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image_id], text=True
    ).strip()
    check(actual == image_id, "Unexpected vLLM-MUSA image ID")
    trajectory = (REPO / WORKLOAD["trajectory"]).read_bytes().replace(b"\r\n", b"\n")
    check(hashlib.sha256(trajectory).hexdigest() == WORKLOAD["trajectory_sha256"], "Unexpected fixed token trajectory")
    for name, model in LOCK["checkpoints"].items():
        directory = project / "models" / name
        checkpoint = json.loads((directory / ".checkpoint.json").read_text())
        check(checkpoint.get("model") == model["model"], f"Unexpected {name} checkpoint")
        for filename, expected in model["metadata"].items():
            check_hash(directory / filename, expected)
    check((overlay / "triton/experimental/tle/__init__.py").is_file(), f"Missing TLE overlay: {overlay}")
    if full:
        manifest = BASELINE / "overlay.sha256"
        check_hash(manifest, LOCK["server"]["overlay_manifest_sha256"])
        check_manifest(overlay, manifest)
        check_manifest(REPO, BASELINE / "source.sha256")


def load_result(path, name):
    result = json.loads(path.read_text())
    spec = LOCK["runs"][name]
    for key, expected in {
        "completed": True, "official_release_image": True,
        "arm": spec["arm"], "effective_graph": WORKLOAD["graph_mode"],
        "effective_kv_blocks": WORKLOAD["kv_blocks"], "effective_async_scheduling": True,
        "vllm": LOCK["image"]["vllm"], "torch": LOCK["image"]["torch"],
        "triton": spec["triton"], "input_tokens": WORKLOAD["input_tokens"],
        "output_tokens": WORKLOAD["output_tokens"],
        "input_token_sha256": WORKLOAD["input_token_sha256"],
        "output_token_sha256": WORKLOAD["output_token_sha256"],
    }.items():
        check(result.get(key) == expected, f"{path}: unexpected {key}")
    options = result["options"]
    for key in ("tensor_parallel_size", "max_num_seqs", "max_num_batched_tokens", "block_size"):
        check(options[key] == WORKLOAD[key], f"{path}: unexpected {key}")
    check(options["attention_config"]["backend"] == spec["attention"], f"{path}: unexpected Attention backend")
    check(
        options["enable_chunked_prefill"] and not options["enforce_eager"]
        and not options["enable_prefix_caching"] and options["dtype"] == "bfloat16"
        and options["compilation_config"]["cudagraph_capture_sizes"] == [1],
        f"{path}: unexpected scheduler, graph or dtype settings",
    )
    samples = result["samples"]
    check(len(result["warmup"]) == spec["warmup"] and len(samples) == spec["repeats"], f"{path}: sample counts differ")
    for sample in samples:
        worker = sample["worker"]
        check(worker["graph_replays"] == WORKLOAD["graph_replays"], f"{path}: Decode was not replayed")
        check(sample["output_token_sha256"] == WORKLOAD["output_token_sha256"], f"{path}: trajectory differs")
        if name == "w8a8":
            coverage = worker["portable_coverage"]["prefill"]
            expected = 48 * (WORKLOAD["input_tokens"] // WORKLOAD["max_num_batched_tokens"])
            for key in ("qkv", "native_head_major_key_write", "attention_softmax", "kv_write", "o_proj", "gate_up", "swiglu", "down"):
                check(coverage.get(key) == expected, f"{path}: incomplete W8A8 Prefill {key}")
            check(coverage.get("rmsnorm_int8") == 2 * expected, f"{path}: incomplete RMSNorm coverage")
            decode = worker["portable_coverage"]["decode_capture"]
            for key in ("decode_head_major_key", "fused_decode_down", "fused_decode_gate_swiglu"):
                check(decode.get(key, 0) >= 48, f"{path}: missing W8A8 Decode {key}")
        else:
            check(not worker.get("portable_coverage"), f"{path}: custom kernels were used in BF16")
    for key in METRICS:
        check(
            math.isclose(result["median"][key], statistics.median(row[key] for row in samples), rel_tol=1e-10),
            f"{path}: median does not match samples for {key}",
        )
    return result


def compare(bf16, w8a8):
    check(bf16["physical_device"] == w8a8["physical_device"], "Run both arms on the same S5000")
    for name, key in zip(("Prefill", "Decode", "Request"), METRICS):
        base = bf16["median"][key]
        candidate = w8a8["median"][key]
        print(f"{name:8} {base:.6f} s -> {candidate:.6f} s  {base / candidate:.3f}x")
    target = bf16["median"]["wall_s"] / 1.5
    print(f"Target {target:.6f} s, candidate minus target {(w8a8['median']['wall_s'] - target) * 1000:+.2f} ms")


def run(project, overlay, name, label, gpu, profile, release_timeout=0):
    spec = LOCK["runs"][name]
    env = {key: value for key, value in os.environ.items() if not key.startswith("FLAGOS_S5000_")}
    env.pop("FLAGOS_TLE_PAGED_TUNING", None)
    env.update(
        FLAGOS_S5000_ROOT=str(project), FLAGOS_S5000_IMAGE=LOCK["image"]["id"],
        FLAGOS_S5000_OFFICIAL_IMAGE="1", FLAGOS_S5000_OVERLAY=str(overlay),
    )
    env.update(spec.get("env", {}))
    if name == "w8a8":
        history = BACKEND / "w8a8-prefill-history-cached-anchor.so"
        tail = BACKEND / "w8a8-prefill-tail-shared-boundary.so"
        if os.environ.get("S5000_ATTENTION_FROM"):
            from history_build import validated_library
            history = validated_library(Path(os.environ["S5000_ATTENTION_FROM"]).resolve(), history, tail)
            env["FLAGOS_S5000_TESTED_LIBRARY"] = str(history)
        expected = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (history, tail)]
    command = [
        "bash", str(BACKEND / "run-32k.sh"), spec["arm"], label, gpu,
        "--block-size", str(WORKLOAD["block_size"]), "--warmup", str(spec["warmup"]),
        "--repeats", str(spec["repeats"]),
    ]
    if profile:
        command += ["--trace", "/results/request-trace.json"]
    path = project / "reports" / label / "requests.json"
    deadline = time.monotonic() + release_timeout
    waiting = False
    while True:
        launch = subprocess.run(command, env=env)
        # The launcher checks the card before creating the result directory.
        if launch.returncode != 75 or path.parent.exists() or time.monotonic() >= deadline:
            launch.check_returncode()
            break
        if not waiting:
            print(f"Waiting up to {release_timeout}s for S5000 {gpu} to release memory", flush=True)
            waiting = True
        time.sleep(2)
    result = load_result(path, name)
    if name == "w8a8":
        for sample in result["samples"]:
            worker = sample["worker"]
            for context in ("8192", "16384", "24576", "32768"):
                check(worker["attention_calls"].get(context) == 48, f"Missing native calls at {context}")
                check(worker["attention_sha256"].get(context) == expected, f"Wrong history/tail at {context}")
    print(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("verify", help="Check the image, checkpoints, overlay and frozen code")
    archived = sub.add_parser("compare", help="Validate and compare two existing 8K reports")
    archived.add_argument("bf16", type=Path, nargs="?", default=BASELINE / "runs/bf16-8k.json")
    archived.add_argument("w8a8", type=Path, nargs="?", default=BASELINE / "runs/w8a8-8k.json")
    for name in ("pair", "bf16", "w8a8"):
        job = sub.add_parser(name, help=f"Run the {name} configuration")
        job.add_argument("run", help="New run name, e.g. member-8k-01")
        job.add_argument("gpu", choices=list("01234567"), help="Idle physical S5000 ID")
        job.add_argument("--profile", action="store_true", help="Collect a trace after timing")
    args = parser.parse_args()
    if args.action == "compare":
        compare(load_result(args.bf16, "bf16"), load_result(args.w8a8, "w8a8"))
        return

    project = Path(os.environ.get("FLAGOS_S5000_ROOT", LOCK["server"]["root"])).resolve()
    overlay = project / LOCK["server"]["frozen_runtime"] / "overlay"
    verify_runtime(project, overlay, full=args.action == "verify")
    if args.action == "verify":
        print("Verified frozen S5000 8K runtime and source")
        return
    check(re.fullmatch(r"[a-z0-9][a-z0-9-]{1,39}", args.run) is not None, "Use a unique lowercase run name")
    if args.action == "pair":
        bf16 = run(project, overlay, "bf16", f"{args.run}-bf16", args.gpu, args.profile)
        w8a8 = run(project, overlay, "w8a8", f"{args.run}-w8a8", args.gpu, args.profile, release_timeout=30)
        compare(bf16, w8a8)
    else:
        run(project, overlay, args.action, args.run, args.gpu, args.profile, release_timeout=30)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"S5000 replay: {exc}") from exc

