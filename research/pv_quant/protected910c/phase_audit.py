"""Evidence checks for P threshold assignment. CPU-side, no accelerator imports."""

import math

import audit
import document_proof
import guard_policy
import phase_bias
import phase_pages
import phase_policy
import phase_stress


def split_templates(d):
    """Equal counts of three token layouts. Never average away a violation."""
    assert d["pv"]["audit_set"] == "retrieval"
    return _split(d, ("en16", "zh16", "xml18"), 72)


def split_widths(d):
    import format_stress

    assert d["pv"]["audit_set"] == "format"
    return _split(d, tuple(map(str, format_stress.WIDTHS)), len(format_stress.OFFSETS))


def _split(d, labels, n):
    rows = d["document_checks"]
    assert len(rows) == n * len(labels) and all(
        x["case"] == i for i, x in enumerate(rows)
    )
    result = {}
    for i, label in enumerate(labels):
        groups = [v for x in rows[i :: len(labels)] for v in x["groups"].values()]
        assert len(groups) == 3 * n
        largest = max(groups, key=lambda x: x["max_l2"])
        head = max(groups, key=lambda x: x["max_head"])
        result[label] = {
            "n": sum(g["n"] for g in groups),
            "requests_with_violation": len({a[0] for g in groups for a in g["over"]}),
            "over_budget": sum(len(g["over"]) for g in groups),
            "heads_over_budget": sum(g["heads_over"] for g in groups),
            "global_pct": 100
            * math.sqrt(
                math.fsum(g["sq_error"] for g in groups)
                / math.fsum(g["sq_norm"] for g in groups)
            ),
            "worst_pct": 100 * largest["max_l2"],
            "worst": largest["worst"],
            "worst_head_pct": 100 * head["max_head"],
            "worst_head": head["worst_head"],
        }
    return result


def numerical_stress(inputs):
    data = inputs["phase_periods"]
    assert data["input"] == inputs["real_capture"]["pv"]["panel_prompt"]
    report = phase_stress.aggregate(data["rows"])
    for p in report:
        for name, x in report[p].items():
            for k, v in x.items():
                assert math.isclose(data["summary"][p][name][k], v, rel_tol=1e-10)
    return {
        "fractional_code": phase_bias.report(),
        "repeated_KV": report,
        "samples": data["rows"][0]["indices"],
    }


def grids(inputs, case):
    import evidence

    d = inputs[f"phase_grid_{case}"]
    cfg = d["pv"]
    assert d["shadow_only"] and not d["samples"] and cfg["capture"] and cfg["raw"]
    assert d["config"]["input_kind"] == "retrieval-32k-panel"
    assert cfg["no_expand"] and cfg["all_q"] and cfg["float_qk"]
    assert cfg["thresholds"] == "legacy" and cfg["retrieval_case"] == case
    assert d["physical_devices"] == inputs["outer_validation"]["physical_devices"]
    assert cfg["sha"] == inputs["advance_32768"]["sha256"]["pv8"]
    assert cfg["mid_sha"] == inputs["advance_16384"]["sha256"]["pv8"]
    assert (
        cfg["panel_prompt"]
        == d["config"]["input_token_sha256"]
        == inputs["recall_bf"]["retrieval"][case]["input_token_sha256"]
    )
    assert cfg["row_width"] == (16, 16, 18)[case % 3]
    assert cfg["phase_grid"] == {
        k: phase_policy.fingerprint(k) for k in phase_policy.NAMES
    }
    # The original table is deliberately measured at its failing sites.
    # Keep the failures in this summary and the source run, without treating it
    # as an accepted production run.
    evidence.verify_shadow_workers(d["pv_shadow"], cfg, check_target=False)
    summary = {
        "row_width": cfg["row_width"],
        "row_offset": cfg["row_offset"],
        "input": cfg["panel_prompt"],
        "layers": {},
    }
    for mode in phase_policy.NAMES:
        vals = []
        for w in d["pv_shadow"]:
            for x in w["checks"]:
                assert set(x["phase_grid"]) == set(phase_policy.NAMES[1:])
                idx = (w["rank"], x["layer"], x["context"])
                y = x if mode == "legacy" else x["phase_grid"][mode]
                if mode != "legacy":
                    assert y["threshold_sha256"] == cfg["phase_grid"][mode]
                    assert y["layer"] == x["layer"] and y["context"] == x["context"]
                    assert (
                        y["sha256"]
                        == cfg["mid_sha" if x["context"] == 16384 else "sha"]
                    )
                    assert math.isclose(y["sq_norm"], x["sq_norm"], rel_tol=2e-6)
                    document_proof.check_routes(y)
                assert y["rejection_exact"] and len(y["heads"]) == 16
                if x["layer"] not in guard_policy.OUTER_EIGHT:
                    vals.append((idx, y))
        assert len(vals) == 240
        out = audit.aggregate(vals)
        out["max_head_pct"] = 100 * max(max(y["heads"]) for _, y in vals)
        out["heads_over_budget"] = sum(t >= 0.01 for _, y in vals for t in y["heads"])
        out["flag_diff"] = sum(y["flag_diff"] for _, y in vals)
        out["by_length"] = {
            str(c): audit.aggregate([(i, y) for i, y in vals if i[-1] == c])
            for c in document_proof.CONTEXTS
        }
        summary["layers"][mode] = out
    return summary


def op(data, original, mode, ctx):
    """Same graph boundary for the 8K queries, no overlapping counter sums."""
    import evidence

    cfg, old = data["config"], original["config"]
    phase_pages.validate(cfg)
    assert cfg["thresholds"] == mode and cfg["advance_tiles"] and cfg["vendor"]
    assert cfg["standalone_context"] == ctx and not cfg.get("panel")
    assert cfg["rounds"] == 48 and data["completed"]
    for k in ("board", "center_sha256", "wide", "mid", "overlap", "ranks", "contexts"):
        assert cfg[k] == old[k]
    base = "f16" if cfg["mid"] else "s8"
    refs = {"c8": base, "vendor_fp16": "cann", "inner16": "inner16"}
    for k in (base, "inner16", "prior16"):
        assert data["sha256"][k] == original["sha256"][k]
    if cfg.get("phase_controls"):
        assert (
            data["sha256"]["rotate"]
            == data["sha256"]["legacy"]
            == original["sha256"]["pv8"]
        )
        assert len({data["sha256"][k] for k in ("pv8", "roll", "legacy")}) == 3
        refs.update({k: k for k in cfg["phase_controls"]})
    elif mode in phase_policy.NAMES:
        assert data["sha256"]["pv8"] == original["sha256"]["pv8"]
    out = {
        "profiles": evidence.counters(data) if cfg["profile"] else {},
        "binaries": data["sha256"],
        "rank_inputs": {},
    }
    for r in ("0", "1"):
        run = data["ranks"][r]
        assert run["sha256"] == original["ranks"][r]["sha256"]
        entry = out["rank_inputs"][r] = {"l2_pct": {}}
        for k in (base, *cfg["names"]):
            assert run["stats"][k]["repeat"]
            entry["l2_pct"][k] = 100 * run["stats"][k]["l2"]
            for case in ("normal", "stress", "boundary"):
                status = run[case][k]
                assert status["reference"] == base
                assert status["rejection_exact"] and not status["flag_diff"]
                assert status["rejects"] == run[case][base]["rejects"]
                if k in ("pv8", "inner16"):
                    assert status["same_v2"] and run["stats"][k]["same_v2"]
        if cfg.get("phase_controls"):
            assert math.isclose(
                run["stats"]["legacy"]["l2"],
                original["ranks"][r]["stats"]["pv8"]["l2"],
                abs_tol=1e-6,
            )
        for boundary in ("times", "ready"):
            t = run[boundary]
            assert set(t) == set(cfg["names"]) | {base, "cann"}
            assert all(len(v) == cfg["rounds"] for v in t.values())
            entry[boundary] = {
                k: audit.latency(t[n], t["pv8"]) for k, n in refs.items()
            }
    return out


def proof_panel(inputs, key, mode, kind, fixture):
    import evidence

    cap = inputs[key + "_panel"]
    cfg = cap["config"]
    phase_pages.validate(cfg)
    assert cfg["thresholds"] == mode and cfg["advance_tiles"]
    control = inputs[mode + ("_16384" if kind == "mid" else "_32768")]
    for k, v in cap["sha256"].items():
        assert control["sha256"][k] == v
    assert cfg["contexts"] == ([16384] if kind == "mid" else [24576, 32768])
    assert cfg["panel"].endswith("/paired")
    assert inputs[fixture]["pv"]["all_q"]
    old = {
        (w["rank"], row["layer"], row["context"]): row
        for w in inputs[fixture]["pv_shadow"]
        for row in w["checks"]
    }
    result = {"all_layers": audit.panel(cap)}
    observed = {}
    for r in cap["records"]:
        i = r["rank"], r["layer"], r["context"]
        assert i not in observed and r["bitwise"]
        observed[i] = r
        assert math.isclose(
            r["metrics"]["pv8"]["sq_norm"], old[i]["sq_norm"], rel_tol=2e-5
        )
        for k in ("pv8", "inner16"):
            assert r["metrics"][k]["same_v2"]
        if cfg.get("phase_controls"):
            assert math.isclose(
                r["metrics"]["legacy"]["l2"], old[i]["l2"], abs_tol=1e-6
            )
            if fixture.startswith("phase_grid"):
                assert math.isclose(
                    r["metrics"]["rotate"]["l2"],
                    old[i]["phase_grid"]["rotate"]["l2"],
                    abs_tol=1e-6,
                )
    labels = ["pv8", "inner16", *cfg.get("phase_controls", {})]
    for k in labels:
        result[k] = audit.aggregate(
            [
                (i, x["metrics"][k])
                for i, x in observed.items()
                if i[1] not in guard_policy.OUTER_EIGHT
            ]
        )
    result["guard"] = audit.aggregate(
        [
            (i, x["metrics"]["inner16" if i[1] in guard_policy.OUTER_EIGHT else "pv8"])
            for i, x in observed.items()
        ]
    )
    if key + "_torch" in inputs:
        refs = inputs[key + "_torch"]
        assert cfg["export_all"] and all(
            r["thresholds"] == mode and r["threshold_sha256"] == cfg["threshold_sha256"]
            for r in refs
        )
        result["pytorch"] = evidence.summarize_selected(
            refs, observed, cap, guard_policy.OUTER_EIGHT
        )
    return result
