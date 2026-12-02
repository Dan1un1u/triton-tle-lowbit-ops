"""Measure the same baseline and combined 32K prompt before profiling decode steps."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

from bench_combined import one_request
from e2e_bench_common import OUTPUT_TOKENS, medians, request, setup, write


def summarize_steps(workers):
    return [{
        "rank": item["rank"], "steps": len(item["steps"]),
        "median_device_step_ms": median(row["device_step_ms"] for row in item["steps"]),
        "median_device_inter_step_ms": median(row["device_inter_step_ms"]
                                             for row in item["steps"] if row["device_inter_step_ms"] is not None),
        "median_worker_execute_us": median(row["worker_execute_us"] for row in item["steps"]),
        "median_worker_sample_us": median(row["worker_sample_us"] for row in item["steps"]),
    } for item in workers]


def run(output, arm, rounds):
    assert os.environ["FLAGOS_DECODE_ARM"] == arm
    combined = arm == "combined"
    engine, ids, sampler, config = setup(
        "w8a8" if combined else "bf16",
        worker_cls="decode_telemetry.TelemetryWorker",
        worker_extension="tle_moe_runtime.CombinedBenchmarkWorker" if combined else None,
        scheduler_cls="decode_telemetry.TimedAsyncScheduler",
    )
    assert engine.llm_engine.vllm_config.scheduler_config.async_scheduling
    assert config["decode_prefix"] == combined

    def call(round_id):
        if combined:
            return one_request(engine, ids, sampler, arm, "physical_v", "tle", round_id)[0]
        return request(engine, ids, sampler, arm, round_id)[0]

    report = {"mode": arm, "setup": config, "samples": [], "rounds": rounds}
    report["warmup"] = call("warmup")
    for trial in range(1, rounds + 1):
        report["samples"].append(call(trial))
        write(output.with_suffix(".partial.json"), report)
    report["medians"] = medians(report["samples"])
    report["timing_completed"] = True
    write(output.with_suffix(".partial.json"), report)
    for name, traces in (("stream_events", False), ("device_trace", True)):
        keys = engine.collective_rpc("flagos_start_decode_telemetry", timeout=60, args=(traces,))
        assert sorted(keys) == [0, 1]
        row = call(name)
        workers = engine.collective_rpc("flagos_finish_decode_telemetry", timeout=90)
        assert sorted(item["rank"] for item in workers) == [0, 1]
        assert all(len(item["steps"]) == OUTPUT_TOKENS - 1 for item in workers), [
            len(item["steps"]) for item in workers]
        report[name] = {"request": row, "workers": workers, "summary": summarize_steps(workers)}
        write(output.with_suffix(".partial.json"), report)
    scheduler = output.parent / f"{arm}-scheduler.jsonl"
    measures = [json.loads(line) for line in scheduler.read_text().splitlines()]
    assert len(measures) == rounds + 3, len(measures)
    for item in measures:
        assert all(sum(n == 1 for n, _, _ in item[key]) == OUTPUT_TOKENS - 1 for key in ("schedule", "update"))
    report["scheduler"] = {
        "trace": scheduler.name,
        "median_us": {key: median((end - start) / 1000
                                  for item in measures[1:rounds+1] for n, start, end in item[key] if n == 1)
                      for key in ("schedule", "update")},
    }
    report["completed"] = True
    write(output, report)
    print("FLAGOS_DECODE_PROFILE_COMPLETE", arm, report["medians"], report["stream_events"]["summary"],
          report["scheduler"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=("bf16", "combined"), required=True)
    parser.add_argument("--rounds", type=int, default=3)
    opts = parser.parse_args()
    run(opts.output, opts.arm, opts.rounds)
