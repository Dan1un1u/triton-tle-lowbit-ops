"""A/B request-latency comparisons for the actual supported prefill lengths."""
from collections import Counter
from pathlib import Path
from statistics import median
import sys

from e2e_bench_common import CHUNK, INPUT_TOKENS, LAYERS, METRICS, medians, setup, token_hash, write
from mid_request import one_request


ROUNDS = 6
POLICIES = {
    2 * CHUNK: {"native": (), "both": (2 * CHUNK,)},
    3 * CHUNK: {"native": (), "16K": (2 * CHUNK,), "both": (2 * CHUNK, 3 * CHUNK)},
    4 * CHUNK: {"native": (), "32K": (4 * CHUNK,), "16K+32K": (2 * CHUNK, 4 * CHUNK),
                "24K+32K": (3 * CHUNK, 4 * CHUNK), "both": (2 * CHUNK, 3 * CHUNK, 4 * CHUNK)},
}
PAIRS = {
    size: ([("native","both"), ("16K","both")] if size == 3 * CHUNK else
           [("native","both"), ("native","32K"), ("32K","both"),
            ("32K","16K+32K"), ("32K","24K+32K"),
            ("24K+32K","both"), ("16K+32K","both")] if size == 4 * CHUNK else
           [("native","both")])
    for size in POLICIES
}


def paired(left, right, verdict):
    result = {}
    for key in ("prefill_s", "decode_s", "wall_s", "ttft_s"):
        samples = [(a[key] - b[key]) * 1000 for a,b in zip(left,right,strict=True)]
        result[key] = dict(median_ms=median(samples), min_ms=min(samples), max_ms=max(samples),
                           faster_rounds=sum(x > 0 for x in samples), samples_ms=samples)
    result["same_generated_ids"] = verdict
    return result


def compact_profile(state):
    return {"rank": state["rank"], "calls": state["context_calls"],
            "shadow_calls": state["shadow_early"],
            "sidecar_bytes": state["sidecar_bytes"] + state["physical_value_bytes"],
            "context_attention_ms": {k: sum(events)/1000 for k,events in state["event_us"].items()},
            "context_q_ms": {k: sum(events)/1000 for k,events in state["q_event_us"].items()},
            "context_kv_ms": {k: sum(events)/1000 for k,events in state["kv_event_us"].items()}}


def main(path):
    engine, all_ids, sampler, config = setup(
        "w8a8", worker_cls="mid_prefix_worker.MidPrefixWorker",
        worker_extension="tle_moe_runtime.CombinedBenchmarkWorker",
        scheduler_cls="decode_telemetry.TimedAsyncScheduler")
    assert config["graph"] == "FULL_DECODE_ONLY" and config["prefill_chunk"] == CHUNK
    assert engine.llm_engine.vllm_config.scheduler_config.async_scheduling
    engine.collective_rpc("flagos_hybrid_select", timeout=90, args=("native",))
    decode = engine.collective_rpc("flagos_decode_down_state", timeout=60)
    routing = engine.collective_rpc("flagos_single_route_state", timeout=60)
    assert all(row["down_enabled"] and row["gate_up_enabled"] and row["down_before_replay"] >= LAYERS
               for row in decode)
    assert all(row["fast_route"] and row["captured_routes"] >= LAYERS for row in routing)

    def call(size, label, ctx, ordinal, profile=False, verify=False):
        assert all(k <= size for k in ctx)
        fast = tuple(n for n in ctx if n < INPUT_TOKENS)
        ranks = engine.collective_rpc("flagos_mid_select", timeout=60, args=(ctx,fast))
        assert sorted(ranks) == [0,1]
        mode = "verify_physical_v" if verify else "profile_" + ("physical_v" if ctx else "native") if profile else "physical_v" if ctx else "native"
        row, generated = one_request(engine, all_ids[:size], sampler, f"{size}/{label}", mode, "tle", ordinal)
        states = row["attention_workers"]
        for state in states:
            assert tuple(state["selected_contexts"]) == ctx
            assert state["query_cast_launches"] == state["kv_cast_launches"] == len(fast) * LAYERS
            if verify:
                assert state["q_bitwise_checks"] == {str(n):LAYERS for n in fast}
            if profile:
                assert set(state["event_us"]) == {str(x) for x in range(CHUNK,size+1,CHUNK)}
        return row, generated

    # 8K is dispatched directly to the native route before any shadow pool is allocated.
    short, _ = call(CHUNK, "auto", (), "initial")
    for state in short["attention_workers"]:
        assert state["shadow_early"] == state["sidecar_layers"] == state["physical_value_layers"] == 0
    result = dict(completed=False, config=config, physical_devices=[2,3], rounds=ROUNDS,
                  short_route={k:short[k] for k in (*METRICS,"attention_workers")}, cases={},
                  decode=decode, routing=routing)
    write(path,result)

    for size, arms in POLICIES.items():
        report = dict(input_tokens=size, input_token_sha256=token_hash(all_ids[:size]),
                      policies={a:list(c) for a,c in arms.items()}, samples={a:[] for a in arms})
        result["cases"][str(size)] = report
        for arm, ctx in arms.items():
            call(size, arm, ctx, "warmup")
        names = list(arms)
        output = {a:[] for a in arms}
        for i in range(ROUNDS):
            index = i % len(names)
            order = names[index:] + names[:index]
            if i % 2 and len(names) > 2:
                order.reverse()
            for arm in order:
                row,tokens = call(size,arm,arms[arm],i+1)
                report["samples"][arm].append({k:row[k] for k in (*METRICS,"output_token_sha256")})
                output[arm].append(tokens)
            write(path,result)
        report["medians"] = {k:medians(rows) for k,rows in report["samples"].items()}
        report["comparisons"] = {}
        for left,right in PAIRS[size]:
            same = [a==b for a,b in zip(output[left],output[right],strict=True)]
            report["comparisons"][f"{left}->{right}"] = paired(
                report["samples"][left],report["samples"][right],same)
        report["output_sha_counts"] = {arm:dict(Counter(
            row["output_token_sha256"] for row in rows)) for arm,rows in report["samples"].items()}
        report["profiles"] = {}
        for arm in ("native","both"):
            row,_ = call(size,arm,arms[arm],"profile",profile=True)
            report["profiles"][arm] = [compact_profile(state) for state in row["attention_workers"]]
        row,_ = call(size,"both",arms["both"],"reference",verify=True)
        report["verification"] = {str(s["rank"]):s["checks"] for s in row["attention_workers"]}
        report["q_bitwise_checks"] = {str(s["rank"]):s["q_bitwise_checks"] for s in row["attention_workers"]}
        print("FLAGOS_LENGTH_RESULT",size, {k:v["wall_s"]["median_ms"]
              for k,v in report["comparisons"].items()}, flush=True)
        write(path,result)
    result["completed"]=True
    write(path,result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
