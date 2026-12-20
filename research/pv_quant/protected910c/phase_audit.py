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


def matched(before, after):
    """Use a fixed set of sites, including the worst original site."""
    assert before and before.keys() == after.keys()
    assert all(math.isfinite(z) and z >= 0 for v in (before, after) for z in v.values())
    peak = max(before, key=before.get)
    bad = [i for i in before if before[i] >= 0.01]
    return {
        "n": len(before),
        "improved": sum(after[i] < v for i, v in before.items()),
        "old_over": len(bad),
        "recovered": sum(after[i] < 0.01 for i in bad),
        "new_over": sum(after[i] >= 0.01 and v < 0.01 for i, v in before.items()),
        "old_worst": list(peak),
        "before_pct": 100 * before[peak],
        "after_pct": 100 * after[peak],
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
        points = {i: v["l2"] for i, v in vals}
        by_head = {(*i, h): z for i, v in vals for h, z in enumerate(v["heads"])}
        if mode == "legacy":
            initial, initial_heads = points, by_head
        else:
            out["same_outputs"] = matched(initial, points)
            out["same_heads"] = matched(initial_heads, by_head)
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


def original_errors(references):
    """Compare whole outputs for layers that actually use INT8 interior PV.

    '20%' is a description of the old error, never a dispatch threshold.
    Protected layers have their own accounting in summarize_selected.
    """
    result = {}
    for ctx in sorted({r["context"] for r in references}):
        samples = [r for r in references if r["context"] == ctx and r["arm"] == "pv8"]
        assert len(samples) == 80
        assert {(r["rank"], r["layer"]) for r in samples} == {
            (rank, layer)
            for rank in (0, 1)
            for layer in range(48)
            if layer not in guard_policy.OUTER_EIGHT
        }
        large = [r for r in samples if r["row255_vs_c8"]["l2"] >= 0.2]
        result[str(ctx)] = {
            "mixed": len(samples),
            "reduced": sum(r["vs_c8"]["l2"] < r["row255_vs_c8"]["l2"] for r in samples),
            "old_ge_twenty_pct": len(large),
            "new_lt_one_in_large": sum(r["vs_c8"]["l2"] < 0.01 for r in large),
            "max_new_in_large_pct": max(
                (100 * r["vs_c8"]["l2"] for r in large), default=None
            ),
            "sites": [
                [
                    r["rank"],
                    r["layer"],
                    100 * r["row255_vs_c8"]["l2"],
                    100 * r["vs_c8"]["l2"],
                    100 * r["contract"]["l2"],
                ]
                for r in sorted(large, key=lambda x: (x["rank"], x["layer"]))
            ],
        }
    return result


def jointly_verified(inputs, name, mixed_by_context=None):
    """Pool the independent PyTorch proof only after validating each full panel.

    Old/new comparisons include only layers where mixed PV really ran. Per-row
    diagnostics and whole-output criteria are kept separate.
    """
    prefixes = [name + "_" + tag for tag in ("real", "grid0", "grid1", "grid2")]
    keys = {
        prefix + "_" + span + "_torch": lengths
        for prefix in prefixes
        for span, lengths in (("mid", (16384,)), ("tail", (24576, 32768)))
    }
    if not keys.keys() <= inputs.keys():
        return None
    combined = []
    for key, lengths in keys.items():
        data = inputs[key]
        assert len(data) == 96 * len(lengths)
        assert {(r["rank"], r["layer"], r["context"]) for r in data} == {
            (i, j, c) for i in range(2) for j in range(48) for c in lengths
        }
        for r in data:
            assert r["arm"] == (
                "inner16"
                if r["layer"] in guard_policy.OUTER_EIGHT
                else (mixed_by_context[r["context"]] if mixed_by_context else "pv8")
            )
            assert r["rows"] == 8192 and r["heads"] == 16 and not r["route_diff"]
            assert r["vs_c8"]["sq_norm"] == r["row255_vs_c8"]["sq_norm"] > 0
            for metric in ("contract", "vs_c8", "row255_vs_c8"):
                stat = r[metric]
                assert math.isclose(
                    stat["l2"],
                    math.sqrt(stat["sq_error"] / stat["sq_norm"]),
                    rel_tol=2e-5,
                    abs_tol=1e-7,
                )
            combined.append((key, r))
    assert len(combined) == 1152

    def describe(group):
        mixed = [item for item in group if item[1]["arm"] != "inner16"]
        high = [item for item in mixed if item[1]["row255_vs_c8"]["l2"] >= 0.2]

        def peak(items, metric):
            if not items:
                return None
            file, r = max(items, key=lambda pair: pair[1][metric]["l2"])
            return {
                "source": file,
                "rank": r["rank"],
                "layer": r["layer"],
                "context": r["context"],
                **{
                    k + "_pct": 100 * r[k]["l2"]
                    for k in ("row255_vs_c8", "vs_c8", "contract")
                },
            }

        def stats(items, metric):
            rows = [row[metric] for _, row in items]
            return {
                "global_pct": 100
                * math.sqrt(
                    math.fsum(v["sq_error"] for v in rows)
                    / math.fsum(v["sq_norm"] for v in rows)
                ),
                "max_row_pct": 100 * max(v["max_row"] for v in rows),
                "over_budget": sum(v["l2"] >= 0.01 for v in rows),
                "peak": peak(items, metric),
            }

        direct = [(k, r) for k, r in mixed if not r["fallback_rows"]]
        return {
            "outputs": len(group),
            "mixed": len(mixed),
            "old_ge_twenty_with_fallback": sum(
                bool(r["fallback_rows"]) for _, r in high
            ),
            "direct_only": {
                "n": len(direct),
                "previous": stats(direct, "row255_vs_c8") if direct else None,
                "current": stats(direct, "vs_c8") if direct else None,
            },
            "old_ge_twenty_pct": len(high),
            "new_lt_one_in_large": sum(r["vs_c8"]["l2"] < 0.01 for _, r in high),
            "worst_after_in_large": peak(high, "vs_c8"),
            "reduced": sum(
                r["vs_c8"]["l2"] < r["row255_vs_c8"]["l2"] for _, r in mixed
            ),
            "old_mixed": stats(mixed, "row255_vs_c8"),
            "new_mixed": stats(mixed, "vs_c8"),
            "same_contract": stats(group, "contract"),
            "vs_c8": stats(group, "vs_c8"),
            "fallback_rows": sum(r["fallback_rows"] for _, r in group),
        }

    return {
        "all": describe(combined),
        **{
            k: describe([(f, r) for f, r in combined if f.startswith(k + "_")])
            for k in prefixes
        },
    }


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
    if cfg.get("phase_controls"):
        ins = [i for i in observed if i[1] not in guard_policy.OUTER_EIGHT]
        base = {i: observed[i]["metrics"]["legacy"]["l2"] for i in ins}
        result["paired_mixed"] = {
            n: matched(base, {i: observed[i]["metrics"][n]["l2"] for i in ins})
            for n in ("rotate", "roll", "pv8", "inner16")
        }
        if cfg.get("panel_rounds"):
            # These are independent graphs with a full V staging per call.
            # Take one median per layer before comparing across both ranks.
            from statistics import median

            result["isolated_ms"] = {}
            for c in cfg["contexts"]:
                base_name = "f16" if c == 16384 else "s8"
                sites = [i for i in ins if i[-1] == c]
                x = {
                    n: [observed[i]["panel_ms"][n] for i in sites]
                    for n in [base_name, *labels]
                }
                assert all(
                    len(s) == cfg["panel_rounds"] for group in x.values() for s in group
                )
                y = {k: list(map(median, u)) for k, u in x.items()}
                result["isolated_ms"][str(c)] = {
                    k: audit.latency(v, y["pv8"]) for k, v in y.items() if k != "pv8"
                }
    if key + "_torch" in inputs:
        refs = inputs[key + "_torch"]
        assert cfg["export_all"] and all(
            r["thresholds"] == mode and r["threshold_sha256"] == cfg["threshold_sha256"]
            for r in refs
        )
        result["against_row255"] = original_errors(refs)
        result["pytorch"] = evidence.summarize_selected(
            refs, observed, cap, guard_policy.OUTER_EIGHT
        )
    return result


CORPORA = ("documents", "source_documents", "retrieval_documents", "format_documents")


def pool(sources):
    """Combine only C8-fed captures. Candidate-fed captures are separate checks."""
    groups, prompts = [], []
    for label, report in sources.items():
        cfg = report["pv"]
        if cfg.get("reserve_table"):
            assert label == "reserve_retrieval_documents"
        else:
            assert label in CORPORA
        assert cfg["shadow_guard"] and cfg["outer_eight"]
        assert not cfg.get("candidate_states") and not cfg.get("pair_protection")
        for record in report["document_checks"]:
            prompts.append(record["input_token_sha256"])
            assert set(record["groups"]) == {"16384", "24576", "32768"}
            for ctx, g in record["groups"].items():
                assert g["n"] == 96
                groups.append((label, int(ctx), g))
    n = len(prompts) * 288
    assert n == sum(g["n"] for _, _, g in groups) and n > 0

    def worst(field, pos):
        name, ctx, g = max(groups, key=lambda x: x[2][field])
        return {"pct": 100 * g[field], "dataset": name, "length": ctx, "index": g[pos]}

    return {
        "cases": len(prompts),
        "distinct_inputs": len(set(prompts)),
        "tensors": n,
        "heads": 16 * n,
        "global_pct": 100
        * math.sqrt(
            math.fsum(g["sq_error"] for _, _, g in groups)
            / math.fsum(g["sq_norm"] for _, _, g in groups)
        ),
        "worst": worst("max_l2", "worst"),
        "worst_head": worst("max_head", "worst_head"),
        "rows_max_pct": 100 * max(g["max_row"] for _, _, g in groups),
        "over_budget": sum(len(g["over"]) for _, _, g in groups),
        "heads_over_budget": sum(g["heads_over"] for _, _, g in groups),
        "prompts_over_budget": len(
            {(name, item[0]) for name, _, g in groups for item in g["over"]}
        ),
        "flag_diff": sum(g["flag_differences"] for _, _, g in groups),
        "fallback_tiles": sum(g["fallback_tiles"] for _, _, g in groups),
    }


def compare_campaigns(inputs, variant):
    """Match prompts and sites across engines. Identical activations are not assumed."""
    old, new, changes = {}, {}, {}
    for tag in CORPORA:
        if variant + "_" + tag not in inputs or "outer_" + tag not in inputs:
            continue
        a = old[tag] = inputs["outer_" + tag]
        b = new[tag] = inputs[variant + "_" + tag]
        for key in (
            "board",
            "center_sha256",
            "float_layers",
            "inner_sha",
            "inner_mid_sha",
        ):
            assert a["pv"][key] == b["pv"][key]
        assert "thresholds" not in a["pv"] and b["pv"]["thresholds"] == variant
        x, y = a["document_checks"], b["document_checks"]
        assert len(x) == len(y) > 0
        before, after = set(), set()
        same, lower = 0, 0
        for i, (lft, rgt) in enumerate(zip(x, y)):
            assert lft["case"] == rgt["case"] == i
            assert lft["input_token_sha256"] == rgt["input_token_sha256"]
            same += lft["output_token_sha256"] == rgt["output_token_sha256"]
            for ctx, group in lft["groups"].items():
                other = rgt["groups"][ctx]
                lower += other["max_l2"] < group["max_l2"]
                before.update((int(ctx), *p) for p in group["over"])
                after.update((int(ctx), *p) for p in other["over"])
        changes[tag] = {
            "requests": len(x),
            "same_token_trajectory": same,
            "contexts": len(x) * 3,
            "lower_context_peak": lower,
            "recovered": len(before - after),
            "still_over": len(before & after),
            "new_over": len(after - before),
        }
    if not changes:
        return {}
    return {"paired": changes, "legacy": pool(old), "candidate": pool(new)}
