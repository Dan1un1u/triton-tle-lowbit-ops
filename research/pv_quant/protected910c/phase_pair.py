"""Untimed, within-forward audit of P rounding on the same C8 attention inputs."""

import math
import shutil
from pathlib import Path

import phase_pages
import phase_policy

LABELS = ("legacy", "rotate")


def stage_controls(m, stage, cfg, source, second):
    """Use the legacy and rotate binary already measured in each single-op run."""
    assert cfg["thresholds"] == "orbit" and cfg["shadow_guard"]
    assert cfg["outer_eight"] and cfg["all_documents"] and cfg["route_audit"]
    assert cfg["audit_set"] in ("format", "retrieval")
    assert not cfg.get("candidate_states") and not cfg.get("pair_protection")
    file = Path(__file__)
    shutil.copyfile(file, stage / file.name)
    spec = {"source": m.digest(file), "tables": {}}
    for policy in LABELS:
        spec["tables"][policy] = phase_policy.fingerprint(policy)
    for path, tag, ref in ((source, "phase", "sha"), (second, "phase16", "mid_sha")):
        op = m.read(path.parent / "report.json")
        phase_pages.validate(op["config"])
        assert op["completed"] and op["config"]["phase_controls"]
        assert op["sha256"]["pv8"] == cfg[ref]
        obj = path / "legacy.o"
        spec[tag] = m.digest(obj)
        assert spec[tag] == op["sha256"]["legacy"] == op["sha256"]["rotate"]
        assert spec[tag] != cfg[ref]
        shutil.copyfile(obj, stage / (tag + ".o"))
    cfg["paired_phases"] = spec


def dispatch_config(m, dispatcher):
    old = '        binaries["control16"] = Path("/mid-ab/control16.o")'
    m.replace_once(
        dispatcher,
        old,
        old + '\n        binaries["phase"] = Path("/mid-ab/phase.o")'
        '\n        binaries["phase16"] = Path("/mid-ab/phase16.o")',
    )


def compare(cfg, shared, call, buf, ref, flags, layer, context):
    """The main orbit dispatch comes last. Restore all of its table bytes first."""
    from document_proof import paired_mixed

    assert layer not in cfg["float_layers"] and cfg["shadow_guard"]
    base = "phase16" if context == 16384 else "phase"
    spec = cfg["paired_phases"]
    assert shared.binary_ids[base] == spec[base]
    center = shared.pv_center
    link = shared.links[base]
    rows = {}
    try:
        for name in LABELS:
            assert spec["tables"][name] == phase_policy.fingerprint(name)
            phase_policy.apply(center, name)
            start = link.launches
            call(base, buf, True)
            assert link.launches == start + 1
            flag = shared.reject_flags.cpu().bool()
            row = paired_mixed(ref, buf, flags, flag, spec[base], layer, context)
            row["threshold_sha256"] = spec["tables"][name]
            rows[name] = row
    finally:
        phase_pages.deploy(cfg, "pv", center)
    return rows


def extract(items, cfg, case, ctx):
    """Only mixed layers. A site is exactly one TP rank, layer and context."""
    import document_proof

    spec = cfg["paired_phases"]
    ref = spec["phase16" if ctx == 16384 else "phase"]
    records = []
    for item in items:
        layer = item["layer"]
        if layer in cfg["float_layers"]:
            assert "phase_pair" not in item
            continue
        controls = item["phase_pair"]
        assert set(controls) == set(LABELS)
        for k, row in controls.items():
            assert row["context"] == ctx and row["layer"] == layer
            assert row["sha256"] == ref
            assert row["threshold_sha256"] == spec["tables"][k]
            assert math.isclose(row["sq_norm"], item["sq_norm"], rel_tol=2e-6)
            assert math.isclose(
                row["l2"],
                math.sqrt(row["sq_error"] / row["sq_norm"]),
                rel_tol=2e-5,
                abs_tol=1e-7,
            )
            assert len(row["heads"]) == 16 and all(
                math.isfinite(x) for x in row["heads"]
            )
            assert row["rejection_exact"]
            if row["l2"] >= 0.008001 or max(row["heads"]) >= 0.009001:
                assert row["cpu_l2_delta"] is not None
            document_proof.check_routes(row)
        records.append(([case, item["rank"], layer, ctx], {**controls, "orbit": item}))
    assert len(records) == 80
    result = {}
    for label in (*LABELS, "orbit"):
        pairs = [(idx, m[label], m["orbit"]) for idx, m in records]
        worst = max(pairs, key=lambda t: t[1]["l2"])
        head = max(pairs, key=lambda t: max(t[1]["heads"]))
        h = head[1]["heads"].index(max(head[1]["heads"]))
        result[label] = {
            "n": len(pairs),
            "sq_error": math.fsum(a["sq_error"] for _, a, b in pairs),
            "sq_norm": math.fsum(a["sq_norm"] for _, a, b in pairs),
            "max_l2": worst[1]["l2"],
            "at": worst[0],
            "orbit_here": worst[2]["l2"],
            "max_head": head[1]["heads"][h],
            "head_at": [*head[0], h],
            "orbit_head_here": head[2]["heads"][h],
            "flag_diff": sum(a["flag_diff"] for _, a, b in pairs),
            "lower": sum(b["l2"] < a["l2"] for _, a, b in pairs),
        }
        for typ in ("tensor", "head"):
            values = (
                [(a["l2"], b["l2"]) for _, a, b in pairs]
                if typ == "tensor"
                else [
                    (v, w) for _, a, b in pairs for v, w in zip(a["heads"], b["heads"])
                ]
            )
            result[label][typ] = {
                "over": sum(v >= 0.01 for v, w in values),
                "recovered": sum(w < 0.01 <= v for v, w in values),
                "new_over": sum(v < 0.01 <= w for v, w in values),
            }
    return result


def combine(rows):
    """Report both the maximum on each arm and the same original worst site."""
    out = {}
    for label in (*LABELS, "orbit"):
        z = [g["phase_comparison"][label] for r in rows for g in r["groups"].values()]
        assert len(z) == len(rows) * 3 and all(a["n"] == 80 for a in z)
        w = max(z, key=lambda a: a["max_l2"])
        h = max(z, key=lambda a: a["max_head"])
        m = out[label] = {
            "n": sum(a["n"] for a in z),
            "global_pct": 100
            * math.sqrt(
                math.fsum(a["sq_error"] for a in z) / math.fsum(a["sq_norm"] for a in z)
            ),
            "worst_pct": 100 * w["max_l2"],
            "worst": w["at"],
            "orbit_same_pct": 100 * w["orbit_here"],
            "max_head_pct": 100 * h["max_head"],
            "head": h["head_at"],
            "orbit_same_head_pct": 100 * h["orbit_head_here"],
            "flag_diff": sum(a["flag_diff"] for a in z),
            "lower": sum(a["lower"] for a in z),
        }
        for typ in ("tensor", "head"):
            vals = m[typ] = {
                k: sum(a[typ][k] for a in z) for k in ("over", "recovered", "new_over")
            }
            assert vals["over"] - vals["recovered"] + vals["new_over"] == sum(
                g["phase_comparison"]["orbit"][typ]["over"]
                for r in rows
                for g in r["groups"].values()
            )
    return out
