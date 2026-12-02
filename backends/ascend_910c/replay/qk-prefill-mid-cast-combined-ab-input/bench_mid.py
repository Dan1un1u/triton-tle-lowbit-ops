"""Interleave 32K requests with and without the shorter Attention paths."""
import argparse
import json
from pathlib import Path
from statistics import median

from e2e_bench_common import METRICS, medians, setup, write
from mid_request import one_request, summarize_profile


ROUNDS = 8


def main(output, accepted):
    verified = json.loads(Path("/mid-replay/report.json").read_bytes())
    assert verified["completed"]
    for context in accepted:
        cases = [case for case in verified["cases"] if case["fixture"]["context"] == context]
        assert len(cases) == 4 and all(
            case["padding_bitwise"] and case["independent"]["max_tile_l2"] < 0.01
            and max(case["ratios"]["bf16"].values()) < 1.0 for case in cases)
    sizes = {arm: (*accepted, 32768) for arm in ("control","candidate")}
    quant_contexts = {"control": (), "candidate": accepted}
    engine, ids, sampler, conf = setup(
        "w8a8", worker_cls="mid_prefix_worker.MidPrefixWorker",
        worker_extension="tle_moe_runtime.CombinedBenchmarkWorker",
        scheduler_cls="decode_telemetry.TimedAsyncScheduler",
    )
    assert conf["input_tokens"] == 32768 and conf["output_tokens"] == 128
    assert conf["prefill_chunk"] == 8192 and conf["graph"] == "FULL_DECODE_ONLY"
    assert engine.llm_engine.vllm_config.scheduler_config.async_scheduling
    state = engine.collective_rpc("flagos_decode_down_state", timeout=60)
    assert all(row["down_enabled"] and row["gate_up_enabled"] and row["down_before_replay"] >= 48 for row in state)
    routing = engine.collective_rpc("flagos_single_route_state", timeout=60)
    assert all(row["fast_route"] and row["captured_routes"] >= 48 for row in routing)

    def call(arm, ordinal, mode="physical_v", moe="tle"):
        keys = engine.collective_rpc("flagos_mid_select", timeout=40, args=(sizes[arm], quant_contexts[arm]))
        assert sorted(keys) == [0, 1]
        row, output_tokens = one_request(engine, ids, sampler, arm, mode, moe, ordinal)
        assert all(tuple(x["selected_contexts"]) == sizes[arm] for x in row["attention_workers"])
        for state in row["attention_workers"]:
            assert tuple(state["query_cast_contexts"]) == quant_contexts[arm]
            assert state["query_cast_launches"] == len(quant_contexts[arm]) * 48, state
            assert state["kv_cast_launches"] == len(quant_contexts[arm]) * 48, state
            if mode == "verify_physical_v":
                assert state["q_bitwise_checks"] == {str(n): 48 for n in quant_contexts[arm]}
            if mode == "profile_physical_v":
                assert set(state["q_event_us"]) == {str(x) for x in sizes[arm]}
                assert all(len(x) == 48 for x in state["q_event_us"].values())
                assert set(state["kv_event_us"]) == set(state["q_event_us"])
                assert all(len(x) == 48 for x in state["kv_event_us"].values())
        return row, output_tokens

    engine.collective_rpc("flagos_hybrid_select", timeout=90, args=("physical_v",))
    warm, _ = call("control", "initial")
    result = dict(completed=False, config=conf, physical_devices=[2,3], sizes=sizes, initial=warm, decode=state,
                  routing=routing, quant_contexts=quant_contexts, warmups={}, samples={"control": [], "candidate": []}, profiles={})
    for arm in sizes:
        result["warmups"][arm] = call(arm, "paired_warmup")[0]
    exact = []
    first_different_positions = []
    for round in range(1, ROUNDS+1):
        order = ("control", "candidate") if round%2 else ("candidate", "control")
        token_ids = {}
        for arm in order:
            row, tokens = call(arm, round)
            result["samples"][arm].append({k: row[k] for k in (*METRICS, "output_token_sha256")})
            token_ids[arm] = tokens
        exact.append(token_ids["control"] == token_ids["candidate"])
        first_different_positions.append(next((i for i,(x,y) in enumerate(zip(
            token_ids["control"],token_ids["candidate"])) if x!=y),None))
        write(output, result)
    result["medians"] = {k: medians(v) for k,v in result["samples"].items()}
    result["paired_ms"] = {k: [(a[k]-b[k])*1000 for a,b in zip(*result["samples"].values())]
                           for k in ("prefill_s","decode_s","wall_s")}
    result["same_generated_ids"] = exact
    result["first_different_positions"] = first_different_positions
    result["timing_completed"] = True
    write(output, result)
    for arm in sizes:
        row, _ = call(arm, "profile", "profile_physical_v", "profile_tle")
        result["profiles"][arm] = summarize_profile(row)
        result["profiles"][arm]["calls"] = {str(x["rank"]):x["context_calls"] for x in row["attention_workers"]}
        result["profiles"][arm]["q_quant"] = {str(x["rank"]): {
            k: {"total_us":sum(t),"median_us":median(t)} for k,t in x["q_event_us"].items()}
            for x in row["attention_workers"]}
        result["profiles"][arm]["kv_quant"] = {str(x["rank"]): {
            k: {"total_us":sum(t),"median_us":median(t)} for k,t in x["kv_event_us"].items()}
            for x in row["attention_workers"]}
        result["profiles"][arm]["kv_cast_launches"] = {str(x["rank"]):x["kv_cast_launches"]
                                                      for x in row["attention_workers"]}
        result["profiles"][arm]["cast_launches"] = {str(x["rank"]):x["query_cast_launches"]
                                                   for x in row["attention_workers"]}
        write(output, result)
    row, _ = call("candidate", "reference", "verify_physical_v")
    result["verification"] = {str(x["rank"]): x["checks"] for x in row["attention_workers"]}
    result["q_bitwise_checks"] = {str(x["rank"]):x["q_bitwise_checks"] for x in row["attention_workers"]}
    result["completed"] = True
    write(output, result)
    print("FLAGOS_MID_AB", result["medians"], exact, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--contexts", type=int, choices=(16384,24576), nargs="+", required=True)
    args = parser.parse_args()
    main(args.output, tuple(args.contexts))
