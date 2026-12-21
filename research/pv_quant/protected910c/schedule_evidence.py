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


def task_boundaries(run):
    """Pair every boundary probe only with a base measured in that same run.

    Include complete operator time and the real ordered sequence of eight
    protected and forty mixed launches. Keep raw rank comparisons separate.
    """
    cfg = run["config"]
    plans = {}
    for key in ("edge_dma", "carry_tasks", "waves"):
        if not cfg.get(key):
            continue
        for name, detail in cfg[key]["plans"].items():
            if detail[0] in cfg["vector_study"]:
                plans[name] = detail[0]
    if not plans:
        return None
    measurements = {}
    for rank, d in run["ranks"].items():
        measures = {"times": d["times"], "ready": d["ready"]}
        if cfg.get("layer_order"):
            measures["ordered"] = {
                k.removeprefix("guard_"): [v / 48 for v in rows]
                for k, rows in d["layer_order"]["sequence_ms"].items()
                if k.startswith("guard_")
            }
        measurements[rank] = {
            name: {
                label: audit.latency(data[base], data[name])
                for label, data in measures.items()
            }
            for name, base in plans.items()
        }
    return {"anchor": plans, "paired_ms": measurements}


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


def repeat(inputs, result, check_bf, *, study="trial_best", suffix="_order"):
    """Join a fresh BF16 process to the matched, uninstrumented rerun."""
    import compare_speed

    name = study + "_repeat"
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
        preferred = [k for k in candidates if k.endswith(suffix)]
        (key,) = preferred or candidates
        sources.append(key)
    numbers = compare_speed.checked(d, [inputs[k] for k in sources])
    assert numbers["target"] == "trial" and numbers["object"] == chosen["schedule"]
    same = []
    for key, item in result["scheduling"].items():
        if key.startswith(study + "_"):
            assert item["schedule"] == chosen["schedule"]
        if item["schedule"] == chosen["schedule"]:
            same.append(key)
    return {
        "ordered_sources": sources,
        "same_objects": sorted(same),
        "bf16": aligned,
        "intervals": numbers,
    }


STUDIES = {
    "documents": ("trial_best_documents", 387),
    "source_documents": ("trial_best_source_documents", 344),
    "format_documents": ("trial_best_format_documents", 96),
    "retrieval_documents": ("trial_best_retrieval_documents", 216),
    "reserve_retrieval_documents": ("trial_reserve_retrieval_documents", 216),
}


def coverage(inputs, result, *, study="trial_best", studies=None):
    """Pool unique C8-fed prompts, keeping the extra retrieval set identifiable.

    The candidate is compared to the page implementation bit for bit, on
    each mixed layer. The eight protected layers share the same FP16 object.
    Repeats of a prompt, including candidate-fed trajectories, are excluded.
    """
    import phase_audit

    data = result["scheduling"]
    selected = data[study + "_repeat"]["schedule"]
    if studies is None:
        studies = STUDIES
    sources, subsets = {}, {}
    total = protected = 0
    for name, (key, count) in studies.items():
        if key not in inputs:
            continue
        d, metrics = inputs[key], data[key]
        assert metrics["schedule"] == selected == d["pv"]["vector_trial"]
        assert metrics["accuracy"]["prompts"] == count
        assert metrics["bit_exact_vector_calls"] == count * 240
        if d["pv"].get("peer_control"):
            assert metrics["bit_exact_protected_calls"] == count * 48
            assert all(
                r["bit_exact_protected_calls"] == 48 for r in d["document_checks"]
            )
            protected += metrics["bit_exact_protected_calls"]
        assert len(d["document_checks"]) == count
        assert all(r["bit_exact_vector_calls"] == 240 for r in d["document_checks"])
        assert all(
            metrics["accuracy"][str(ctx)]["n"] == count * 96
            for ctx in (16384, 24576, 32768)
        )
        subset = phase_audit.pool({name: d})
        assert subset["cases"] == subset["distinct_inputs"] == count
        assert subset["tensors"] == count * 288
        subsets[name] = subset
        total += count
        sources[name] = d
    if not sources:
        return None
    merged = phase_audit.pool(sources)
    assert merged["cases"] == merged["distinct_inputs"] == total
    assert merged["tensors"] == total * 288
    return {
        "covered_all_five": set(sources) == set(studies),
        "same_model": study + "_repeat",
        "bit_exact_mixed_calls": total * 240,
        "shared_fp16_calls": total * 48,
        "extra_bit_exact_protected_calls": protected,
        "all_checked_with_new_fp16": protected == total * 48,
        "sets": subsets,
        "unique": merged,
    }


def matched(
    inputs,
    result,
    check_bf,
    *,
    study="trial_best",
    group="peer",
    match="matched_schedule",
    validation="scheduled_validation",
):
    """Two separate process pairs. Compare each arm only with its own C8."""
    import compare_speed

    selected = result["scheduling"][study]["schedule"]
    reference = inputs[study]["pv"]
    modes = (study, study + "_repeat", group + "_model", group + "_model_repeat")
    assert inputs[modes[0]]["samples"] != inputs[modes[1]]["samples"]
    assert inputs[modes[2]]["samples"] != inputs[modes[3]]["samples"]
    operators = [inputs[f"{group}_{ctx}"] for ctx in (16384, 24576, 32768)]
    report = {}
    for key in modes:
        data = inputs[key]
        cfg = data["pv"]
        for field in (
            "float_layers",
            "threshold_sha256",
            "center_sha256",
            "page_source",
            "threshold_source",
            "contexts",
            "layers",
        ):
            assert cfg[field] == reference[field]
        if key.startswith(group + "_"):
            assert cfg["sha"] == selected["phase"]["sha"]
            assert cfg["mid_sha"] == selected["phase16"]["sha"]
            assert all(cfg[k] != reference[k] for k in ("inner_sha", "inner_mid_sha"))
            engine = result[match][key]
            summary = compare_speed.checked(data, operators)
            bf = check_bf(inputs["scheduled_bf16"], data, engine, protection=True)
            assert summary["target"] == "guard"
        else:
            assert cfg["vector_trial"] == selected
            assert all(cfg[k] == reference[k] for k in ("inner_sha", "inner_mid_sha"))
            engine = result["scheduling"][key]["model"]
            ops = [inputs[k] for k in result[validation]["ordered_sources"]]
            summary = compare_speed.checked(data, ops)
            bf = check_bf(inputs["scheduled_bf16"], data, engine)
            assert summary["target"] == "trial"
            for value in bf.values():
                value["trial_x"] = value.pop("pv8_x")
        assert engine["repeats_of_each_order"] == 1
        report[key] = {"bf16": bf, "intervals": summary}
        if key.startswith(group + "_"):
            report[key]["prefill_breakdown"] = split_prefill(summary)
    return report


def adjacent_bf16(inputs, result, check_bf):
    """Recheck the complete configuration against a fresh FP model process."""
    baseline = inputs["adjacent_base"]
    assert baseline["fixed"] != inputs["scheduled_bf16"]["fixed"]
    measured = {}
    for key in ("boost_model", "boost_model_repeat"):
        aligned = check_bf(
            baseline, inputs[key], result["edge_schedule"][key], protection=True
        )
        for k, stats in aligned.items():
            original = result["edge_comparison"][key]["bf16"][k]
            for field in ("guard_x", "frozen_x"):
                # The two normalizations must refer to the identical candidate.
                ref_ms = original["bf16_ms"] / original[field]
                assert abs(stats["bf16_ms"] / stats[field] - ref_ms) < 1e-7
            samples = [1000 * row[k] for row in baseline["fixed"]]
            stats["bf16_range_ms"] = [min(samples), max(samples)]
            stats["reference_change_pct"] = 100 * (
                stats["bf16_ms"] / original["bf16_ms"] - 1
            )
        measured[key] = aligned
    return measured


def split_prefill(summary):
    """An accounting identity between three medians; no overlapping pipes."""
    base, control = (summary[k]["prefill_s"] for k in ("frozen", "inner16"))
    assert base["candidate_ms"] == control["candidate_ms"]
    combined = base["left_ms"] - base["candidate_ms"]
    switch = control["left_ms"] - control["candidate_ms"]
    return {
        "other_changes_ms": base["left_ms"] - control["left_ms"],
        "pv_switch_ms": switch,
        "combined_ms": combined,
        "pv_fraction": (switch / combined) if combined > 0 else None,
    }
