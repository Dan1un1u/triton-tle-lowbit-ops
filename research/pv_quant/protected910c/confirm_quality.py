"""Score the actual four-arm objects timed in the final 910C prefill test."""

from statistics import fmean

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
RETRIEVAL_SETS = ("recall", "reserve_recall")
REPETITIONS = ("actual", "recheck2", "recheck3")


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


def prompt_scores(groups, *, first_only=False):
    """One pair per distinct prompt. Also retain the original single run."""
    pairs = {}
    for batch in groups:
        assert len(batch) == len(REPETITIONS)
        assert len({len(run) for run in batch}) == 1
        for rows in zip(*batch):
            prompt = rows[0]["input_token_sha256"]
            assert prompt not in pairs
            assert all(r["input_token_sha256"] == prompt for r in rows)
            pairs[prompt] = rows[:1] if first_only else rows
    out = {}
    for metric, budget in (("correct", 8), ("exact", 1)):
        rates = {}
        for arm in ("guard", "frozen", "inner16"):
            rates[arm] = [
                100 * sum(r[arm][metric] for r in rows) / (budget * len(rows))
                for rows in pairs.values()
            ]
        out[metric + "_pp"] = audit.paired(rates["guard"], rates["frozen"], stat=fmean)
        for a, b in (("guard", "inner16"), ("inner16", "frozen")):
            out[f"{a}_minus_{b}_{metric}_pp"] = audit.paired(
                rates[a], rates[b], stat=fmean
            )
    return out


def repeat_retrieval(inputs, check_model):
    """Retain all three runs per seed and tie every binary to the same timing."""
    report = {}
    for prefix in REPETITIONS[1:]:
        if any(k.startswith(prefix + "_") for k in inputs):
            report[prefix] = collect(inputs, check_model, group="boost", prefix=prefix)
            assert report[prefix].keys() <= set(RETRIEVAL_SETS)
    batches = []
    for task in RETRIEVAL_SETS:
        names = [p + "_" + task for p in REPETITIONS]
        if any(k not in inputs for k in names):
            continue
        batch = [inputs[k]["retrieval"] for k in names]
        assert all(len(rows) == recall.REQUESTS for rows in batch)
        report[task] = {
            "runs": names,
            "paired": prompt_scores([batch]),
            "drift": recall_audit.changes(inputs, names),
        }
        batches.append(batch)
    if len(batches) == len(RETRIEVAL_SETS):
        report["first"] = prompt_scores(batches, first_only=True)
        report["combined"] = prompt_scores(batches)
    return report
