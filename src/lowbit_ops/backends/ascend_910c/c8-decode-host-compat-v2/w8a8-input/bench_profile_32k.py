"""Profile both optimization tracks on the deployed 32K request."""
import json
from pathlib import Path
from statistics import mean
import sys

from bench_lengths import compact_profile
from e2e_bench_common import CHUNK, INPUT_TOKENS, OUTPUT_TOKENS, METRICS, medians, setup, write
from mid_prefix_worker import MidPrefixWorker
from mid_request import one_request, summarize_profile
from prefill_profile_worker import PrefillProfileWorker


class Profile32KWorker(MidPrefixWorker, PrefillProfileWorker):
    pass


CONTEXTS = (16384, 24576, 32768)
WARMUPS = 2
ROUNDS = 6


def enable(engine, method, *args):
    ranks = engine.collective_rpc(method, timeout=90, args=args)
    assert sorted(ranks) == [0, 1], (method, ranks)


def get_workers(engine, method):
    workers = engine.collective_rpc(method, timeout=180)
    assert sorted(worker["rank"] for worker in workers) == [0, 1], (method, workers)
    return workers


def collect(engine, request, raw):
    enable(engine, "flagos_start_prefill_profile", raw)
    enable(engine, "flagos_start_decode_telemetry", raw)
    row = request("device-trace" if raw else "device-events", instrument_lanes=not raw)
    prefill = get_workers(engine, "flagos_finish_prefill_profile")
    decode = get_workers(engine, "flagos_finish_decode_telemetry")
    assert all(len(worker["chunks"]) == INPUT_TOKENS // CHUNK for worker in prefill)
    assert all(len(worker["steps"]) == OUTPUT_TOKENS - 1 for worker in decode)
    return dict(request={key: row[key] for key in (*METRICS, "output_token_sha256")},
                prefill=prefill, decode=decode,
                attention_lanes=[compact_profile(state) for state in row["attention_workers"]] if not raw else [],
                moe_lanes=summarize_profile(row)["moe"] if not raw else [],
                decode_device_ms_per_step={str(worker["rank"]): mean(
                    step["device_step_ms"] for step in worker["steps"]) for worker in decode})


def main(output):
    engine, ids, sampler, config = setup(
        "w8a8", worker_cls="bench_profile_32k.Profile32KWorker",
        worker_extension="tle_moe_runtime.CombinedBenchmarkWorker",
        scheduler_cls="decode_telemetry.TimedAsyncScheduler")
    expected = json.loads(Path("/mid-ab/expected.json").read_bytes())
    compared = dict(config, config=dict(config["config"], worker_cls=expected["config"]["worker_cls"]))
    assert compared == expected, (compared, expected)
    assert len(ids) == INPUT_TOKENS and CONTEXTS[-1] == INPUT_TOKENS
    assert engine.llm_engine.vllm_config.scheduler_config.async_scheduling

    engine.collective_rpc("flagos_hybrid_select", timeout=90, args=("native",))
    enable(engine, "flagos_mid_select", CONTEXTS, CONTEXTS[:-1])
    gate = get_workers(engine, "flagos_decode_down_state")
    routes = get_workers(engine, "flagos_single_route_state")
    assert all(row["down_enabled"] and row["gate_up_enabled"] and row["down_before_replay"] >= 48 for row in gate)
    assert all(row["fast_route"] and row["captured_routes"] >= 48 for row in routes)

    def request(label, instrument_lanes=False, verify=False):
        if verify:
            attention = "verify_physical_v"
        else:
            attention = "profile_physical_v" if instrument_lanes else "physical_v"
        moe = "profile_tle" if instrument_lanes else "tle"
        row, _ = one_request(engine, ids, sampler, "current-32k", attention, moe, label)
        assert all(state["query_cast_launches"] == state["kv_cast_launches"] == 96
                   for state in row["attention_workers"])
        return row

    report = dict(completed=False, config=config, physical_devices=[2, 3], measured_rounds=ROUNDS,
                  warmups=WARMUPS, decode_paths=gate, routes=routes, samples=[])
    write(output, report)
    for i in range(WARMUPS):
        request(f"warmup-{i + 1}")
    for i in range(ROUNDS):
        row = request(i + 1)
        report["samples"].append({key: row[key] for key in (*METRICS, "output_token_sha256")})
        write(output, report)
    report["medians"] = medians(report["samples"])
    print("FLAGOS_32K_HOT", report["medians"], flush=True)
    report["events"] = collect(engine, request, False)
    write(output, report)
    report["device_trace"] = collect(engine, request, True)
    write(output, report)
    row = request("pytorch-reference", verify=True)
    report["attention_correctness"] = {str(state["rank"]): state["checks"]
                                       for state in row["attention_workers"]}
    report["completed"] = True
    write(output, report)
    print("FLAGOS_32K_PROFILE_COMPLETE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
