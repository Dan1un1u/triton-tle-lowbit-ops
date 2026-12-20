"""Read measured graph times after validating the complete kernel dispatch."""

import audit


def complete(run):
    """Include the eight protected layers. Condition on the same ordering."""
    result = {}
    base = "f16" if run["config"]["mid"] else "s8"
    for rank, sample in run["ranks"].items():
        seq = sample["layer_order"]["sequence_ms"]
        per_layer = {k: [v / 48 for v in values] for k, values in seq.items()}
        result[rank] = {
            sched: {
                control: audit.latency(per_layer[control], times)
                for control in (base, "cann", "inner16", "guard")
                if control != sched
            }
            for sched, times in per_layer.items()
            if sched.startswith("guard_")
        }
    return result


def screen(run):
    """Measure each single modification of fast3 against its actual anchor."""
    names = run["config"]["vector_study"]
    if "fast3" not in names or len(names) < 2:
        return None
    return {
        rank: {
            name: {
                boundary: audit.latency(
                    sample[boundary]["fast3"], sample[boundary][name]
                )
                for boundary in ("times", "ready")
            }
            for name in names
            if name != "fast3"
        }
        for rank, sample in run["ranks"].items()
    }


def repeat(inputs, result, check_bf):
    """Join a fresh BF16 process to the matched, uninstrumented rerun."""
    import compare_speed

    name = "trial_best_repeat"
    chosen = result["scheduling"][name]
    d = inputs[name]
    bf = inputs["scheduled_bf16"]
    assert chosen["model"]["repeats_of_each_order"] == 1
    assert all(
        bf["fixed"] != inputs[k]["fixed"]
        for k in ("bf16_time", "outer_base", "orbit_base")
        if k in inputs
    )
    aligned = check_bf(bf, d, chosen["model"])
    for stage, values in aligned.items():
        timings = [row[stage] * 1000 for row in bf["fixed"]]
        values["range_ms"] = [min(timings), max(timings)]
        values["trial_x"] = values.pop("pv8_x")
    sources = []
    for length in ("16384", "24576", "32768"):
        candidates = [
            k
            for k in chosen["sources"][length]
            if inputs[k]["config"].get("layer_order")
        ]
        assert candidates
        preferred = [k for k in candidates if k.endswith("_order")]
        (key,) = preferred or candidates
        sources.append(key)
    numbers = compare_speed.checked(d, [inputs[k] for k in sources])
    assert numbers["target"] == "trial" and numbers["object"] == chosen["schedule"]
    same = []
    for key, item in result["scheduling"].items():
        if key.startswith("trial_best_"):
            assert item["schedule"] == chosen["schedule"]
        if item["schedule"] == chosen["schedule"]:
            same.append(key)
    return {
        "ordered_sources": sources,
        "same_objects": sorted(same),
        "bf16": aligned,
        "intervals": numbers,
    }
