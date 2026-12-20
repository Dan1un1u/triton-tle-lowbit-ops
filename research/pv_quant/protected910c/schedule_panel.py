"""Join real-layer, CPU reference and same-process timing by object hash."""

import math

import audit
import guard_policy
import phase_audit
import phase_pages
import schedule_variants
import vector_study


def at(r):
    return r["rank"], r["layer"], r["context"]


def compare_calls(doc, archived):
    # Both documents captured the same QKV. The unmodified orbit executable
    # also runs inside the new replay, so bit comparisons are simultaneous.
    stats = audit.panel(doc)
    arm = doc["config"]["panel_trial"]
    earlier = {at(v): v for v in archived["records"]}
    current = {at(v): v for v in doc["records"]}
    assert current.keys() == earlier.keys()
    for k, r in current.items():
        assert r["bitwise"] and earlier[k]["bitwise"]
        metrics = r["metrics"]
        assert metrics[arm]["same_orbit"]
        for name in (arm, "pv8", "inner16"):
            m = metrics[name]
            assert m["common_fallback_exact"] and m["matched_exact"]
            assert not m["flag_diff"] and not m["route_diff"]
            old = earlier[k]["metrics"]["pv8" if name == arm else name]
            for item in ("l2", "sq_error", "sq_norm", "rejects"):
                assert old[item] == m[item]
    return current, stats


def collect(inputs, result):
    from evidence import summarize_selected

    out = {}
    active = {}
    prefix = "scheduled_panel"
    valid_keys = set()
    for fixture in ("real", "grid0", "grid1", "grid2"):
        for tag, contexts in (("mid", [16384]), ("tail", [24576, 32768])):
            key = f"{prefix}_{fixture}_{tag}"
            valid_keys.update([key, key + "_torch"])
            if key not in inputs:
                assert key + "_torch" not in inputs
                continue
            doc = inputs[key]
            original = inputs[f"orbit_{fixture}_{tag}_panel"]
            cfg = doc["config"]
            trial = cfg["panel_trial"]
            assert cfg["contexts"] == contexts and cfg["standalone_context"] is None
            assert (
                cfg["vector_study"] == [trial]
                and cfg["vector_probe"] == vector_study.signature()
            )
            assert cfg["thresholds"] == "orbit" and cfg["export"] and cfg["export_all"]
            assert not cfg.get("phase_controls") and not cfg["extra_panels"]
            assert not cfg["diagnose"] and cfg["advance_tiles"]
            schedule_variants.verify(cfg | {"standalone_context": max(contexts)})
            phase_pages.validate(cfg)
            for prop in (
                "board",
                "private",
                "panel",
                "center_sha256",
                "threshold_sha256",
                "threshold_source",
                "page_source",
                "wide",
                "mid",
                "overlap",
                "ranks",
            ):
                assert cfg[prop] == original["config"][prop]
            hashes = doc["sha256"]
            keys = {
                "pv8",
                "inner16",
                "prior8",
                "prior16",
                "f16" if tag == "mid" else "s8",
            }
            assert set(hashes) == keys | {trial}
            assert all(hashes[n] == original["sha256"][n] for n in keys)
            assert hashes[trial] not in original["sha256"].values()
            for ctx in contexts:
                assert active.setdefault(ctx, trial) == trial
                assert any(
                    k.startswith(f"vector_study_{ctx}")
                    and v["binaries"].get(trial) == hashes[trial]
                    for k, v in result.items()
                )
            expected = {"name": trial, "sha": hashes[trial]}
            match = [
                k
                for k, v in result.get("scheduling", {}).items()
                if v["schedule"]["phase16" if tag == "mid" else "phase"] == expected
                and "model" in v
            ]
            assert match
            records, same = compare_calls(doc, original)
            out[key] = {
                "object": expected,
                "same_process_timing": sorted(match),
                "same_orbit_count": len(records),
                "pv8": same,
            }
            if key + "_torch" not in inputs:
                continue
            rows = inputs[key + "_torch"]
            old = {at(x): x for x in inputs[f"orbit_{fixture}_{tag}_torch"]}
            for r in rows:
                assert (
                    r["thresholds"] == "orbit"
                    and r["threshold_sha256"] == cfg["threshold_sha256"]
                )
                ref = old[at(r)]
                for metric in ("vs_c8", "contract", "row255_vs_c8"):
                    assert math.isclose(
                        r[metric]["l2"], ref[metric]["l2"], rel_tol=2e-5, abs_tol=1e-7
                    )
            out[key]["pytorch"] = summarize_selected(
                rows, records, doc, guard_policy.OUTER_EIGHT, mixed=trial
            )
    assert all(k in valid_keys for k in inputs if k.startswith(prefix + "_"))
    if valid_keys <= inputs.keys():
        out["combined"] = phase_audit.jointly_verified(inputs, prefix, active)
        assert out["combined"]["all"]["outputs"] == 1152
        # A single timed configuration must contain both selected objects.
        match = set.intersection(
            *(set(x["same_process_timing"]) for k, x in out.items() if k != "combined")
        )
        assert match
        out["joint_timing"] = sorted(match)
    return out
