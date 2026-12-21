"""Hold the task schedule fixed across integer and floating-point PV arms.

A separate comparison from a scheduling trial: here even the protected
layers use the rescheduled floating-point binary. The paired model check
uses the original four-arm driver, never a precomputed timing ratio.
"""

import affine_issue
import audit
import carry_study
import edge_study
import layer_order
import mass_issue
import page_pipeline
import phase_pages
import schedule_mix
import schedule_variants
import tile_order
import vector_interactions
import vector_issue
import vector_lanes
import vector_study
import wave_study


def describe(names, ctx):
    candidates = wave_study.register()
    assert names and set(names) <= set(candidates) and len(set(names)) == len(names)
    cfg = {"vector_probe": vector_study.signature(), "vector_study": list(names)}
    probe = cfg | {"standalone_context": ctx}
    items = {
        "interactions": vector_interactions.definitions(names),
        "lane_sweep": vector_lanes.definitions(names),
        "schedule_mix": schedule_mix.definitions(probe),
        "affine_issue": affine_issue.definitions(probe),
        "affine_stride": schedule_variants.definitions(probe),
        "mass_strategy": mass_issue.definitions(probe),
        "carry_tasks": carry_study.definitions(probe),
        "edge_dma": edge_study.definitions(probe),
        "waves": wave_study.definitions(probe),
        "page_pipeline": page_pipeline.definitions(probe),
        "vector_issue": vector_issue.definitions(probe),
        "tile_order": tile_order.definitions(probe),
    }
    return cfg | {k: v for k, v in items.items() if v}


def validate(cfg, ctx):
    assert cfg["standalone_context"] == ctx and not cfg.get("vector_study")
    assert cfg["names"] == ["pv8", "inner16", "prior8", "prior16"]
    assert cfg["advance_tiles"] and cfg["vendor"] and cfg["guard_test"] and cfg["ready"]
    assert cfg["thresholds"] == "orbit" and not cfg.get("phase_controls")
    assert cfg["order_source"] == layer_order.signature()
    phase_pages.validate(cfg)
    descriptor = cfg["peer_schedule"]
    (name,) = descriptor["vector_study"]
    assert descriptor == describe([name], ctx)
    wave_study.verify(descriptor | {"standalone_context": ctx})
    return name


def fixed_pair(run, base, old):
    """Require the real archived object and the exact timed scheduled pair."""
    validate(base["config"], 32768)
    cfg = run["config"]
    assert cfg["peer_schedule"] == base["config"]["peer_schedule"]
    for key in (
        "thresholds",
        "page_source",
        "threshold_source",
        "threshold_sha256",
        "private",
        "board",
    ):
        assert cfg[key] == base["config"][key] == old["config"][key]
    assert not cfg.get("vector_study") and not cfg.get("layer_order")
    assert run["sha256"] == (base["sha256"] | {"deep": old["sha256"]["deep"]})
    for key in ("deep", "s8", "prior8", "prior16"):
        assert run["sha256"][key] == old["sha256"][key]
    assert cfg["contexts"] == old["config"]["contexts"] == [32768]
    assert run["completed"] and old["completed"]
    if cfg.get("panel"):
        assert cfg["panel"] == old["config"]["panel"]

        def points(record):
            assert len(record["records"]) == 96
            return {
                (row["rank"], row["layer"], row["context"]): (
                    row["metrics"]["deep"]["l2"],
                    row["metrics"]["deep"]["flag_diff"],
                )
                for row in record["records"]
            }

        assert points(run) == points(old)
    else:
        assert cfg["ready"] and cfg["vendor"] and cfg["guard_test"]
        for rank in ("0", "1"):
            assert (
                run["ranks"][rank]["sha256"]
                == base["ranks"][rank]["sha256"]
                == old["ranks"][rank]["sha256"]
            )


def measure(record, ref, trials, ctx):
    cfg = record["config"]
    name = validate(cfg, ctx)
    assert record["completed"] and set(record["ranks"]) == {"0", "1"}
    for field in (
        "board",
        "mid",
        "wide",
        "overlap",
        "private",
        "center_sha256",
        "threshold_sha256",
        "threshold_source",
        "page_source",
    ):
        assert cfg[field] == ref["config"][field]
    base = "f16" if ctx == 16384 else "s8"
    for op in (base, "prior8", "prior16"):
        assert record["sha256"][op] == ref["sha256"][op]
    target = record["sha256"]["pv8"]
    assert target != record["sha256"]["inner16"] and target != ref["sha256"]["pv8"]
    # Trial reports have already passed the full output and fallback checks.
    sources = sorted(
        k
        for k, v in trials.items()
        if k.startswith(f"vector_study_{ctx}_")
        and name in v["variants"]
        and v["binaries"][name] == target
    )
    assert sources
    out = {
        "name": name,
        "scheduling": cfg["peer_schedule"],
        "sources": sources,
        "hashes": record["sha256"],
        "rounds": cfg["layer_order"],
    }
    for rank, run in record["ranks"].items():
        assert run["sha256"] == ref["ranks"][rank]["sha256"]
        assert all(
            row["repeat"] and row["rejects"] == 0 for row in run["stats"].values()
        )
        for mode in ("pv8", "inner16"):
            row = run["stats"][mode]
            assert row["same_v2"] and row["l2"] < 0.01
            for case in ("normal", "stress", "boundary"):
                ab = run[case][mode]
                assert ab["same_v2"] and ab["rejection_exact"] and ab["flag_diff"] == 0
                assert ab["error"]["l2"] < 0.01
                assert ab["rejects"] == ref["ranks"][rank][case][mode]["rejects"]
        raw = run["layer_order"]
        layer_order.check(raw, layer_order.policies(base, []), cfg["layer_order"])
        times = {k: [v / 48 for v in seq] for k, seq in raw["sequence_ms"].items()}
        out[rank] = {
            k: audit.latency(times[k], times["guard"])
            for k in (base, "cann", "inner16", "pv8")
        }
        for boundary in ("ready", "times"):
            batches = run[boundary]
            assert len(batches["pv8"]) == len(batches["inner16"]) == cfg["rounds"]
            out[rank][boundary] = audit.latency(batches["inner16"], batches["pv8"])
    return out


def traffic(profiles, ctx):
    """Test the predicted change in AIC GM-to-L1 with an unchanged tiling.

    For each interior page, the Cube reads the two byte matrices instead
    of half matrices. Initialization additionally reads one INT32 bias
    per output column. Q, K and the two protected pages cancel by design.
    """
    if ctx not in (16384, 24576, 32768):
        raise ValueError("unmeasured prefill shape")
    pairs = 16 // 2
    blocks = 8192 // 64
    inner = sum(
        pairs * (((ctx - 8192 + 64 * (i + 1)) + 511) // 512 - 2) for i in range(blocks)
    )
    saved_p = inner * 128 * 512
    saved_v = inner * 512 * 128
    bias = inner * 128 * 4
    expected = saved_p + saved_v - bias
    reads = [
        profiles[mode]["graph"]["aic_GM_to_L1_datas(KB)"] for mode in ("inner16", "pv8")
    ]
    observed = (reads[0] - reads[1]) * 1024
    assert observed == expected
    return {
        "inner_pages_with_repeats": inner,
        "p_bytes_saved": saved_p,
        "v_bytes_saved": saved_v,
        "bias_bytes_added": bias,
        "expected_bytes_saved": expected,
        "observed_bytes_saved": int(observed),
        "observed_reduction_pct": 100 * observed / (reads[0] * 1024),
    }


def collect(inputs, result, counters, check_model, *, group="peer"):
    report = {}
    for ctx in (16384, 24576, 32768):
        key = f"{group}_{ctx}"
        if key not in inputs:
            continue
        op = inputs[key]
        item = measure(op, inputs[f"orbit_{ctx}"], result, ctx)
        if op["config"]["profile"]:
            item["profiles"] = counters(op)
            assert set(item["profiles"]) == set(op["config"]["profile"])
            item["traffic"] = traffic(item["profiles"], ctx)
        report[key] = item
    if {f"{group}_24576", f"{group}_32768"} <= report.keys():
        assert report[f"{group}_24576"]["hashes"] == report[f"{group}_32768"]["hashes"]
        assert report[f"{group}_24576"]["name"] == report[f"{group}_32768"]["name"]
    for key in inputs:
        if not key.startswith(f"{group}_model"):
            continue
        assert all(f"{group}_{n}" in report for n in (16384, 24576, 32768))
        d = inputs[key]
        mid, tail = inputs[f"{group}_16384"], inputs[f"{group}_32768"]
        check_model(d, mid, tail)
        cfg = d["pv"]
        assert (
            cfg["outer_eight"]
            and not cfg.get("guard_grid")
            and not cfg.get("vector_trial")
        )
        assert cfg["thresholds"] == "orbit" and not cfg.get("observe_segments")
        assert not cfg.get("observe_decode")
        phase_pages.validate(cfg)
        for field in ("threshold_sha256", "page_source", "threshold_source"):
            assert cfg[field] == tail["config"][field]
        assert d["trajectory_sha256"] == inputs["four_way"]["trajectory_sha256"]
        assert (
            d["config"]["input_token_sha256"]
            == inputs["four_way"]["config"]["input_token_sha256"]
        )
        model = audit.model(d, tail, mid)
        for field in ("qkv", "gate_impl_and_candidate"):
            assert model[field] == result["engine"][field]
        assert model["repeats_of_each_order"] >= 1
        report[key] = model
    assert report.keys() == {k for k in inputs if k.startswith(group + "_")}
    return report
