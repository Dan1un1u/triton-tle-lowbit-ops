"""Replay the unchanged 32K W8A8 combination with one-token expert dispatch."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

from bench_combined import one_request
from e2e_bench_common import OUTPUT_TOKENS, medians, setup, write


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
    optimized = arm == "optimized"
    assert os.environ["FLAGOS_DECODE_GATE_UP"] == "1"
    assert os.environ["FLAGOS_DOWN_MODE"] == "route_ids256"
    assert os.environ["FLAGOS_ROUTE_MODE"] == ("parallel4" if optimized else "stock")
    engine, ids, sampler, config = setup(
        "w8a8",
        worker_cls="single_route_worker.SingleRouteWorker",
        worker_extension="tle_moe_runtime.CombinedBenchmarkWorker",
        scheduler_cls="decode_telemetry.TimedAsyncScheduler",
    )
    assert engine.llm_engine.vllm_config.scheduler_config.async_scheduling and config["decode_prefix"]

    def call(round_id):
        return one_request(engine, ids, sampler, arm, "physical_v", "tle", round_id)[0]

    state = engine.collective_rpc("flagos_decode_down_state", timeout=60)
    assert sorted(entry["rank"] for entry in state) == [0, 1]
    assert all(entry["gate_up_enabled"] and entry["gate_up_before_replay"] >= 48 for entry in state)
    assert all(entry["down_enabled"] and entry["down_before_replay"] >= 48 for entry in state), state
    report = {"mode": arm, "setup": config, "samples": [], "rounds": rounds, "operator_build": state,
              "physical_devices": [2, 3]}
    report["warmups"] = [call("warmup_1"), call("warmup_2")]
    routing = engine.collective_rpc("flagos_single_route_state", timeout=60)
    assert sorted(entry["rank"] for entry in routing) == [0, 1]
    assert all(entry["fast_route"] == optimized for entry in routing), routing
    assert all((entry["captured_routes"] >= 48) == optimized for entry in routing), routing
    report["routing_build"] = routing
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
    assert len(measures) == rounds + 4, len(measures)
    for item in measures:
        assert all(sum(n == 1 for n, _, _ in item[key]) == OUTPUT_TOKENS - 1 for key in ("schedule", "update"))
    report["scheduler"] = {
        "trace": scheduler.name,
        "median_us": {key: median((end - start) / 1000
                                  for item in measures[2:rounds+2] for n, start, end in item[key] if n == 1)
                      for key in ("schedule", "update")},
    }
    report["completed"] = True
    write(output, report)
    print("FLAGOS_DECODE_PROFILE_COMPLETE", arm, report["medians"], report["stream_events"]["summary"],
          report["scheduler"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=("control", "optimized"), required=True)
    parser.add_argument("--rounds", type=int, default=3)
    opts = parser.parse_args()
    run(opts.output, opts.arm, opts.rounds)
