"""Descriptive request times from natural generation, separate from the fixed-trajectory A/B."""

import ast
import math
import re
from statistics import median

import audit

PHASES = ("prefill_s", "decode_s", "wall_s")
CANDIDATES = ("frozen", "inner16", "int8", "guard")
ORDER = ("bf16", *CANDIDATES)
EVENT = re.compile(
    rb"^FLAGOS_E2E_(REQUEST|SAMPLE) (bf16-after|c8_combined) "
    rb"((?:pv-[a-z0-9]+-)?recall-[0-9]+)(?: (.+))?$"
)


def parse(raw):
    """Require adjacent matching request/sample records. Ignore setup and unrelated logs."""
    events = []
    records = []
    pending = None
    for line in raw.splitlines():
        if not line.startswith((b"FLAGOS_E2E_SAMPLE ", b"FLAGOS_E2E_REQUEST ")):
            continue
        if b"recall-" not in line:
            continue
        matched = EVENT.fullmatch(line)
        assert matched, line[:75]
        events.append(line)
        kind, engine, label, detail = matched.groups()
        if kind == b"REQUEST":
            assert pending is None and detail is None
            pending = engine, label
            continue
        assert pending == (engine, label) and detail
        pending = None
        sample = ast.literal_eval(detail.decode("ascii"))
        assert set(PHASES) <= sample.keys()
        seconds = [sample[name] for name in PHASES]
        assert min(seconds) > 0 and all(map(math.isfinite, seconds))
        assert seconds[2] >= sum(seconds[:2]) - 2e-6
        assert abs(sample["tpot_ms"] * 127 - seconds[1] * 1000) < 0.002
        assert abs(sample["generation_tokens_per_s"] * seconds[2] - 128) < 0.001
        records.append((engine.decode(), label.decode(), [1000 * x for x in seconds]))
    assert records and pending is None
    return records, b"\n".join(events) + b"\n"


def align(bf, run, bf_log, run_log):
    """Bind every sample to the run, input, arm dispatch and case order before pairing."""
    assert bf["physical_devices"] == run["physical_devices"] == [6, 7]
    assert bf["completed"] and run["retrieval_completed"]
    import guard_policy

    layers = guard_policy.checked(run["pv"])
    rows = run["retrieval"]
    n = len(rows)
    assert len(bf["retrieval"]) == len(bf_log) == n
    assert len(run_log) == 4 * n
    grid = audit.scoring_grid([run])
    modes = guard_policy.GRID if grid else audit.trial_arms([run]) or CANDIDATES
    values = {arm: [] for arm in ("bf16", *modes)}
    first = []
    for i, row in enumerate(rows):
        base = bf["retrieval"][i]
        assert base["case"] == row["case"] == i
        assert base["input_token_sha256"] == row["input_token_sha256"]
        assert bf_log[i][:2] == ("bf16-after", f"recall-{i}")
        values["bf16"].append(bf_log[i][2])
        order = row["order"]
        assert sorted(order) == sorted(modes)
        first.append(order.index("guard") < order.index("frozen"))
        for pos, name in enumerate(order):
            entry = run_log[i * 4 + pos]
            assert entry[:2] == ("c8_combined", f"pv-{name}-recall-{i}")
            assert row[name]["graph_replays"] == 127
            assert row[name]["calls"] == ([0, 0] if name == "frozen" else [144, 144])
            audit.check_protection(row[name], name, layers, grid)
            values[name].append(entry[2])
    assert 0 < sum(first) < n
    return values, first


def summarize(bf, run, bf_log, run_log):
    """Only contrast prompts, never pool the previous and new builds."""
    values, first = align(bf, run, bf_log, run_log)
    phases = {}
    for j, phase in enumerate(PHASES):
        times = {k: [item[j] for item in v] for k, v in values.items()}
        base, candidate = times["frozen"], times["guard"]
        rel = audit.latency(base, candidate)
        deltas = sorted(x - y for x, y in zip(base, candidate))
        n = len(deltas)
        phases[phase] = {
            "n": n,
            "median_ms": {k: median(v) for k, v in times.items()},
            "guard_vs_c8": rel,
            "guard_vs_bf16": median(times["bf16"]) / median(candidate),
            "c8_minus_guard_deciles_ms": [deltas[(n - 1) * p // 10] for p in (1, 9)],
            "guard_first_ms": median(
                base[i] - candidate[i] for i in range(n) if first[i]
            ),
            "c8_first_ms": median(
                base[i] - candidate[i] for i in range(n) if not first[i]
            ),
        }
        if "trial" in times:
            trial = times["trial"]
            phases[phase].update(
                trial_vs_c8=audit.latency(base, trial),
                guard_vs_trial_ms=audit.latency(candidate, trial),
                trial_vs_inner_ms=audit.latency(times["inner16"], trial),
            )
        if "inner16" in times:
            phases[phase]["inner16_minus_guard_ms"] = median(
                x - y for x, y in zip(times["inner16"], candidate)
            )
        else:
            phases[phase].update(
                keep2_vs_c8=audit.latency(base, times["keep2"]),
                keep2_cost=audit.paired(times["keep2"], candidate),
                guard_cost=audit.paired(candidate, times["guard4"]),
            )
    return {
        "guard_first": sum(first),
        "c8_first": len(first) - sum(first),
        "phases": phases,
    }


def collect(inputs):
    out = {}
    for control, trial in (
        *(
            (
                (
                    "qa_bf"
                    if k.endswith("_qa_events")
                    else "reserve_bf"
                    if k.startswith("trial_reserve_")
                    else "recall_bf"
                ),
                k.removesuffix("_events"),
            )
            for k in inputs
            if k.startswith("trial_") and k.endswith(("_qa_events", "_recall_events"))
        ),
        ("qa_bf", "diagnostic_qa"),
        ("qa_bf", "advance_qa"),
        ("recall_bf", "advance_recall"),
        ("qa_bf", "outer_qa"),
        ("recall_bf", "outer_recall"),
        ("qa_bf", "outer_layer_qa"),
        ("recall_bf", "outer_layer_recall"),
        *(
            (control, name + "_" + task)
            for name in ("orbit", "rotate", "roll", "mirror", "xor")
            for control, task in (
                ("qa_bf", "qa"),
                ("recall_bf", "recall"),
                ("qa_bf", "layer_qa"),
                ("recall_bf", "layer_recall"),
            )
        ),
    ):
        if trial + "_events" in inputs:
            out[trial] = summarize(
                inputs[control],
                inputs[trial],
                inputs[control + "_events"],
                inputs[trial + "_events"],
            )
    return out
