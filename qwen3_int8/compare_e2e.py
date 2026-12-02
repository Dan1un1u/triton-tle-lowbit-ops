"""Compare complete vLLM benchmark runs made with matching settings."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def settings(run):
    command = run["server_argv"]
    flags = (
        "--tokenizer", "--max-model-len", "--max-num-batched-tokens", "--max-num-seqs",
        "--gpu-memory-utilization",
    )
    return {
        **{key: run[key] for key in ("dtype", "tp", "vllm", "workloads")},
        **{flag: command[command.index(flag) + 1] for flag in flags},
        "compilation_config": (
            json.loads(command[command.index("--compilation-config") + 1])
            if "--compilation-config" in command else None
        ),
        **{flag: flag in command for flag in ("--enforce-eager", "--no-enable-prefix-caching", "--enable-chunked-prefill")},
    }


def compare(baseline_path, candidate_path):
    baseline = read(baseline_path / "run.json")
    candidate = read(candidate_path / "run.json")
    left, right = settings(baseline), settings(candidate)
    differences = [key for key, value in left.items() if right.get(key) != value]
    if differences:
        raise ValueError(f"vLLM benchmark settings differ: {', '.join(differences)}")
    if baseline["mode"] == candidate["mode"] and baseline["quantization"] != candidate["quantization"]:
        raise ValueError("same-mode comparison requires the same quantization method")
    profiles = {}
    for profile, (_, output_tokens, _, prompts) in baseline["workloads"].items():
        before = read(baseline_path / f"{profile}.json")
        after = read(candidate_path / f"{profile}.json")
        for result in (before, after):
            if result["completed"] != prompts or result["total_output_tokens"] != prompts * output_tokens:
                raise ValueError(f"{profile} did not complete all output tokens")
        if before["total_input_tokens"] != after["total_input_tokens"]:
            raise ValueError(f"{profile} compared different input token counts")
        profiles[profile] = {
            "latency_speedup": before["mean_e2el_ms"] / after["mean_e2el_ms"],
            "output_throughput_speedup": after["output_throughput"] / before["output_throughput"],
            "baseline": {key: before[key] for key in ("mean_ttft_ms", "mean_tpot_ms", "mean_e2el_ms", "output_throughput")},
            "candidate": {key: after[key] for key in ("mean_ttft_ms", "mean_tpot_ms", "mean_e2el_ms", "output_throughput")},
        }
    return {
        "settings": left,
        "baseline_mode": baseline["mode"],
        "candidate_mode": candidate["mode"],
        "baseline_gemm_provider": baseline.get("gemm_provider", "stock"),
        "candidate_gemm_provider": candidate.get("gemm_provider", "stock"),
        "profiles": profiles,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.baseline, args.candidate), indent=2))
