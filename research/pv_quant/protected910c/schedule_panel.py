"""Join real-layer, CPU reference and same-process timing by object hash."""

import math

import audit
import guard_policy
import phase_audit
import phase_pages
import vector_study
import wave_study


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


def exact_pair(inputs, result):
    """Read back both actual production objects, including the FP16 protection arm."""
    import schedule_peer
    from evidence import summarize_selected

    prefix = "edge_panel"
    checks = {}
    legal = set()
    for fixture in ("real", "grid0", "grid1", "grid2"):
        for tag, contexts in (("mid", [16384]), ("tail", [24576, 32768])):
            key = f"{prefix}_{fixture}_{tag}"
            refkey = f"orbit_{fixture}_{tag}"
            legal.update([key, key + "_torch"])
            if key not in inputs:
                assert key + "_torch" not in inputs
                continue
            doc = inputs[key]
            cfg = doc["config"]
            base = inputs[refkey + "_panel"]
            assert cfg["standalone_context"] is None and cfg["contexts"] == contexts
            assert cfg["advance_tiles"] and cfg["export"] and cfg["export_all"]
            assert not cfg.get("panel_trial") and not cfg["extra_panels"]
            assert not cfg.get("fixed_control") and not cfg.get("phase_controls")
            phase_pages.validate(cfg)
            hashes = doc["sha256"]
            for ctx in contexts:
                source = f"boost_{ctx}"
                authenticated = result["edge_schedule"][source]
                op = inputs[source]
                assert (
                    schedule_peer.validate(op["config"], ctx) == authenticated["name"]
                )
                assert hashes == authenticated["hashes"] == op["sha256"]
                for field in (
                    "peer_schedule",
                    "names",
                    "thresholds",
                    "threshold_sha256",
                    "threshold_source",
                    "center_sha256",
                    "page_source",
                    "overlap",
                    "wide",
                    "board",
                    "ranks",
                    "private",
                ):
                    assert cfg[field] == op["config"][field]
            assert cfg["panel"] == base["config"]["panel"]
            assert doc["completed"] and set(audit.panel(doc)) == set(contexts)
            earlier = {at(row): row for row in base["records"]}
            records = {at(row): row for row in doc["records"]}
            assert records.keys() == earlier.keys() and len(records) == 96 * len(
                contexts
            )
            for pos, row in records.items():
                assert row["bitwise"] and earlier[pos]["bitwise"]
                for k, prior in (("pv8", "prior8"), ("inner16", "prior16")):
                    assert hashes[prior] == base["sha256"][prior]
                    m = row["metrics"][k]
                    prev = earlier[pos]["metrics"][k]
                    assert m["same_v2"] and prev["same_v2"]
                    assert m["matched_exact"] and m["common_fallback_exact"]
                    assert m["flag_diff"] == m["route_diff"] == 0
                    for field in ("l2", "sq_norm", "sq_error", "rejects"):
                        assert m[field] == prev[field]
            checks[key] = {"objects": hashes, "positions": len(records)}
            if key + "_torch" in inputs:
                rows = inputs[key + "_torch"]
                old = {at(row): row for row in inputs[refkey + "_torch"]}
                for row in rows:
                    assert (
                        row["thresholds"] == "orbit"
                        and row["threshold_sha256"] == cfg["threshold_sha256"]
                    )
                    for metric in ("contract", "vs_c8", "row255_vs_c8"):
                        assert math.isclose(
                            row[metric]["l2"],
                            old[at(row)][metric]["l2"],
                            rel_tol=2e-5,
                            abs_tol=1e-7,
                        )
                checks[key]["pytorch"] = summarize_selected(
                    rows, records, doc, guard_policy.OUTER_EIGHT
                )
    assert all(k in legal for k in inputs if k.startswith(prefix + "_"))
    if legal <= inputs.keys():
        checks["combined"] = phase_audit.jointly_verified(inputs, prefix)
        assert checks["combined"]["all"]["outputs"] == 1152
        checks["model_runs"] = [
            key for key in result["edge_schedule"] if key.startswith("boost_model")
        ]
    return checks


def collect(inputs, result, *, prefix="scheduled_panel"):
    from evidence import summarize_selected

    out = {}
    active = {}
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
            wave_study.verify(cfg | {"standalone_context": max(contexts)})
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
