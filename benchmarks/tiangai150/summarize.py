"""Summarize four completed sessions of the pinned Qwen3 SwiGLU A/B."""
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path


def check_model_coverage(workers, path):
    if sorted(w["rank"] for w in workers) != [0, 1]:
        raise ValueError(f"missing warmup rank in {path}")
    for worker in workers:
        coverage = worker["portable_coverage"]
        for phase, calls in (("prefill", 192), ("decode_capture", 48)):
            expected = dict.fromkeys(("qkv", "kv_write", "attention_softmax", "o_proj", "gate_up", "swiglu", "down"), calls)
            expected["rmsnorm_int8"] = 2 * calls
            for name, count in expected.items():
                if coverage[phase].get(name) != count:
                    raise ValueError(f"{path}, rank {worker['rank']}, {phase}: expected {count} calls to {name}")
    return {str(w["rank"]): w["portable_coverage"] for w in workers}


def summarize(out, devices, scope="swiglu"):
    keys = ("prefill_s", "decode_s", "wall_s")
    samples = {"frozen": [], "candidate": []}
    runs = []
    signature = None
    for number, arm in enumerate(("frozen", "candidate", "candidate", "frozen"), start=1):
        path = out / f"{number}-{arm}"
        data = json.loads((path / "requests.json").read_text())
        opts = data["options"]
        config = (data["input_tokens"], data["output_tokens"], opts["max_num_batched_tokens"],
                  data["effective_graph"], opts["tensor_parallel_size"])
        if config != (32768, 128, 8192, "FULL_DECODE_ONLY", 2) or not data["completed"]:
            raise ValueError(f"unexpected configuration in {path}")
        current = (opts, data["input_token_sha256"], data["output_token_sha256"], data["effective_kv_blocks"])
        if signature is not None and signature != current:
            raise ValueError(f"request or runtime configuration changed in {path}")
        signature = current
        if len(data["warmup"]) != 1 or len(data["samples"]) != 4:
            raise ValueError(f"incomplete session {path}")
        hits = [json.loads((path / f"swiglu-rank{rank}.json").read_text()) for rank in (0, 1)]
        for rank, evidence in enumerate(hits):
            phases = {(hit["rank"], hit["phase"]) for hit in evidence["actual"]}
            if (evidence["arm"] != arm or evidence["rank"] != rank or
                    phases != {(rank, "prefill_request"), (rank, "decode_capture")}):
                raise ValueError(f"incomplete SwiGLU dispatch evidence in {path} for rank {rank}")
        replays = [[(w["rank"], w["graph_replays"]) for w in row["workers"]] for row in data["samples"]]
        if any(sorted(row) != [(0, 127), (1, 127)] for row in replays):
            raise ValueError(f"wrong replay count in {path}")
        rows = [{k: r[k] for k in keys} for r in data["samples"]]
        samples[arm].extend(rows)
        run = dict(run=path.name, samples=rows, launches=hits, replays=replays)
        if scope == "full-layout":
            run["model_coverage"] = check_model_coverage(data["warmup"][0]["workers"], path)
        runs.append(run)
    median = {arm: {k: statistics.median(s[k] for s in rows) for k in keys} for arm, rows in samples.items()}
    wheel, = (out / "package").glob("*.whl")
    frozen = subprocess.check_output(["git", "-C", str(out / "worker"), "rev-parse", "HEAD"], text=True).strip()
    result = dict(scope=scope, devices=devices, frozen_commit=frozen, candidate_wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
                  input_tokens=config[0], output_tokens=config[1], chunk=config[2], graph=config[3], tp=config[4],
                  input_sha256=signature[1], fixed_output_sha256=signature[2], effective_kv_blocks=signature[3],
                  runs=runs, median_s=median,
                  saved_ms={k: 1000 * (median["frozen"][k] - median["candidate"][k]) for k in keys},
                  old_over_new={k: median["frozen"][k] / median["candidate"][k] for k in keys})
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(median))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), *sys.argv[2:])
