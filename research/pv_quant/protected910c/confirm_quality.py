"""Score the actual four-arm objects timed in the final 910C prefill test."""

import audit
import guard_policy
import phase_pages
import prompt_latency
import recall
import recall_audit

# The four-way engine now loads BOTH the floating and mixed scheduled binaries
# directly. Compare their identifiers with uninstrumented model timing.
RUNS = {
    "qa": ("longbench_v2_32k", 387, "qa_bf"),
    "text": ("lbv2-document-32768-128-v1", 344, "text_bf16"),
    "recall": ("retrieval", 216, "recall_bf"),
    "reserve_recall": ("retrieval", 216, "reserve_bf"),
}

SAME = (
    "config",
    "physical_devices",
    "physical_board",
    "host_modes",
    "prefill_swiglu_arms",
    "attention_binaries",
    "physical_attention_sha256",
    "qkv_binary_sha256",
    "prefill_down_binary",
    "page_size",
    "decode_graph_for_both_arms",
)


def check_objects(data, speed, task):
    benchmark, count, _ = RUNS[task]
    # Only a timed run sets completed. Natural generation sets its own flag.
    assert not data["completed"] and data["retrieval_completed"] and speed["completed"]
    assert all(data[k] == speed[k] for k in SAME)
    assert len(data["retrieval"]) == count
    cfg = data["pv"]
    ref = speed["pv"]
    assert ref["thresholds"] == "orbit" and ref["no_expand"] and ref["outer_eight"]
    assert not ref.get("vector_trial") and not ref.get("guard_grid")
    assert ref["recall"] is None and ref["benchmark"] is None and not ref["natural"]
    expected = ref | {"recall": [0, count], "natural": True, "benchmark": benchmark}
    if task == "reserve_recall":
        expected["reserve_table"] = True
    assert cfg == expected
    return {k: cfg[k] for k in ("sha", "mid_sha", "inner_sha", "inner_mid_sha")}


def segmented_replay(measured, plain, mid, tail, check_model):
    """Only the device-event flag may differ from uninstrumented timing."""
    import segment_probe

    assert measured["completed"] and plain["completed"]
    assert all(measured[k] == plain[k] for k in SAME)
    assert measured["trajectory_sha256"] == plain["trajectory_sha256"]
    assert measured["samples"] != plain["samples"]
    assert not plain["pv"].get("observe_segments")
    assert measured["pv"] == plain["pv"] | {"observe_segments": True}
    check_model(measured, mid, tail)
    model = audit.model(measured, tail, mid)
    assert model["repeats_of_each_order"] == 1
    return {"instrumented_model": model, "events": segment_probe.report(measured)}


def collect(inputs, check_model, *, group="peer", prefix="confirm"):
    timed = group + "_model_repeat"
    speed = inputs[timed]
    report = {}
    allowed = set()
    for task, (_, _, ref) in RUNS.items():
        name = prefix + "_" + task
        if name not in inputs:
            continue
        allowed.add(name)
        d = inputs[name]
        check_model(d, inputs[group + "_16384"], inputs[group + "_32768"])
        phase_pages.validate(d["pv"])
        assert guard_policy.checked(d["pv"]) == list(guard_policy.OUTER_EIGHT)
        objects = check_objects(d, speed, task)
        entry = {"matches": timed, "objects": objects}
        if task == "qa":
            scores = audit.qa_results(inputs[ref], [d], inputs["manifest"])
        elif task == "text":
            scores = audit.text_results(inputs[ref], d, inputs["text_manifest"])
        else:
            scores = audit.retrieval(inputs[ref], [d])
            seed = recall.RESERVE if task == "reserve_recall" else recall.PRIMARY
            assert all(
                v[k]["table_seed"] == seed
                for v in d["retrieval"]
                for k in prompt_latency.CANDIDATES
            )
            entry["format"] = recall_audit.breakdown(d, "guard", "frozen")
        if task != "text":
            allowed.add(name + "_events")
            entry["request_latency"] = prompt_latency.summarize(
                inputs[ref], d, inputs[ref + "_events"], inputs[name + "_events"]
            )
        report[task] = entry | {"scores": scores}
    assert allowed == {k for k in inputs if k.startswith(prefix + "_")}
    return report
