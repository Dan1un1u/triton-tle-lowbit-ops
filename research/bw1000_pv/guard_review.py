"""Audit guard comparisons and distinguish the timed and instrumented requests."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

E = Path(__file__).resolve().parent / "evidence"
KEYS = (8192, 16384, 24576, 32768)
CHECKS = {(0, 20, 32768, 0), (2, 24, 16384, 25), (2, 24, 24576, 25), (2, 24, 32768, 25), (3, 57, 8192, 33)}


def get(name):
    return json.loads((E / f"{name}.json").read_bytes())


def call(rec):
    assert rec["calls"] == 192 and rec["graphs"] == 127 and rec["forced"] == 0
    assert len(rec["heads"]) == 4 and all(0 <= x <= 192 for x in rec["heads"])
    assert 0 <= rec["tiles"] <= 64 * sum(rec["heads"]) and rec["waves"] >= 0


def paired_guards():
    """Same exported kernel with different runtime cutoffs, collected in separate counter runs."""
    import math

    import events
    from audit_bundle import cross
    from sensitive_check import eligible

    data = get("b82-ab")
    proof = get("b82h-receipt")["proof"]
    arms = (1099, 1119, 1122)
    assert data["args"]["variants"] == list(arms) and data["args"]["rounds"] == 21
    assert data["verified"] and data["args"]["verify"]
    assert [t["dtype"] for t in data["tests"]] == ["fp16", "bf16"]
    report = {}
    for t in data["tests"]:
        times = t["time"]
        assert (
            times["graph_replay_verified"] and t["keys"] == 32768 and (t["layer"], t["tail"]) == (47, 256)
        )
        assert all(pair == [0, 0] for pair in t["cache"].values())
        for k, samples in times["samples_us"].items():
            assert len(samples) == 21 and all(math.isfinite(x) and x > 0 for x in samples)
            assert statistics.median(samples) == times["median_us"][k]
        rows = {}
        for v in arms:
            m = t["accuracy"][str(v)]
            assert m["elements"] == 33554432 and m["full_matches_ready"] and m["same_l2"] < 0.01
            assert m["rescued_waves"] == 0 and m["missing_l2"] < 0.01
            cuts = m["shift_position"]
            assert len(cuts) == 4 and all(c == 65536 or (24576 <= c < 32512 and c % 32 == 0) for c in cuts)
            numerator = sum(eligible(32768, c // 128 * 128) for c in cuts)
            den = 4 * (24576 * 8192 + 8192 * 8193 // 2)
            values = {}
            for metric in ("main", "pack_fit", "ready", "full"):
                vec = times["samples_us"][f"pv{v}_{metric}"]
                values[metric] = [z / 1e3 for z in (min(vec), statistics.median(vec), max(vec))]
            rows[str(v)] = dict(cuts=cuts, share=numerator / den, times_ms=values)
        report[t["dtype"]] = rows

    a, b = get("b82-control-events"), get("b82h-events")
    for obj, raw, v in ((a, "b82-control-counts", "1099"), (b, "b82h-counters", "1119")):
        cross(events.summarize(get(raw)), obj)
        assert set(obj["metrics"]) == {"123", v}
        assert obj["metrics"][v]["SQ_WAVES"]["median"] == 8192
        for k in ("binary", "stage"):
            assert obj[k] == data[k] == proof[k]
    assert a["symbols"]["1099"] == b["symbols"]["1119"]
    assert a["symbols"]["123"] == b["symbols"]["123"]
    report["delta"] = {
        k: b["metrics"]["1119"][k]["median"] / m["median"] - 1
        for k, m in a["metrics"]["1099"].items()
        if m["median"] > 0
    }
    return report


def pilot():
    terms = get("terms-pilot")
    owner = get("own99-receipt")
    assert (
        terms["op"]
        == owner["proof"]["sha256"]
        == hashlib.sha256((E / "own99-replay.json").read_bytes()).hexdigest()
    )
    assert terms["binary"] == owner["proof"]["binary"] and terms["stage"] == owner["proof"]["stage"]
    assert terms["source"] == get("b80h-release")["source"] and terms["image"] == owner["image"]
    old = get("natural-1099-pairs")
    assert terms["case_set"] == old["receipts"][0]["cases"]
    panel = {(x["meta"]["shard"], x["meta"]["index"]): x for x in old["rows"]}
    out = {}
    for s in terms["samples"]:
        key = s["shard"], s["index"]
        assert s["input_hash"] == panel[key]["meta"]["input_hash"]
        assert s["output_hash"] == panel[key]["values"]["pv"]["output_hash"]
        assert s["calls"] == 192 and s["graphs"] == 127 and not s["forced"]
        for a in s["checked"]:
            pos = key + (a["keys"], a["layer"])
            z = a["verification"]
            assert pos not in out and a["elements"] == z["elements"] == 33554432
            assert abs(a["incremental_l2"]["all"] - z["pv_only_l2"]) < 1e-5
            assert abs(sum(a["projection"].values()) - 1) < 1e-5 and z["same_l2"] < 0.01
            out[pos] = z
    assert set(out) == CHECKS | {(2, 24, 8192, 25)}
    return out


def verify(family):
    assert family in (81, 82)
    tag = f"b{family}"
    design = get(tag + "-design")
    screen = get(tag + "-screen")
    run = get(tag + "-thresholds")
    arms = design["arms"]
    assert run["complete"] and run["arms"] == screen["args"]["variants"] == arms
    assert run["binary"] == screen["binary"] == design["binary"] and run["source"] == design["source"]
    assert run["op"] == hashlib.sha256((E / f"{tag}-screen.json").read_bytes()).hexdigest()
    assert run["stage"] == screen["stage"] and run["graph"] == "FULL_DECODE_ONLY"
    assert run["capture"] == [48] * 3 and run["sampling"] == [0, 0, 128, True]
    assert run["image"] == get("b80h-receipt")["image"]
    original = get("natural-1099-pairs")
    assert run["case_set"] == original["receipts"][0]["cases"]
    # This diagnostic follows the independent owner replay. The two speed
    # panels ran separately. Use their scores only to verify the trajectory.
    assert run["board"] == int(get("own99-receipt")["pci"][5:7], 16)
    panel = {(p["meta"]["shard"], p["meta"]["index"]): p for p in original["rows"]}
    paths = {p["meta"]["input_hash"] for p in original["rows"]}
    assert len(paths) == len(panel) == 384
    assert len(screen["tests"]) == 8 and screen["verified"] and screen["args"]["verify"]
    tests = {(t["dtype"], t["keys"]): t for t in screen["tests"]}
    assert set(tests) == {(k, n) for n in KEYS for k in ["fp16", "bf16"]}
    for t in tests.values():
        assert t["layer"] == 47 and t["time"]["graph_replay_verified"]
        for v in arms:
            q = t["accuracy"][str(v)]
            assert q["elements"] == 33554432 and q["same_l2"] < 0.01 and q["full_matches_ready"]

    slots = {}
    assert len(run["timed"]) == 6
    for i, item in enumerate(run["timed"]):
        prompt = item["prompt"]
        assert prompt in ("base", "squad96", "lookup277")
        slots.setdefault(prompt, [])
        rows = item["results"]
        assert [r["variant"] for r in rows] == (arms[::-1] if i % 2 else arms)
        for r in rows:
            call(r)
            assert r["input_hash"] == rows[0]["input_hash"] and r["input_hash"] not in paths
            assert all(0 < r[k] < r["wall_s"] for k in ("prefill_s", "decode_s"))
            assert "checked" not in r
        slots[prompt].append({r["variant"]: r for r in rows})
    assert len(slots) == 3 and len({x[0][1099]["input_hash"] for x in slots.values()}) == 3
    for x in slots.values():
        assert len(x) == 2
        for v in arms:
            assert all(
                x[0][v][k] == x[1][v][k] for k in ("heads", "tiles", "waves", "input_hash", "output_hash")
            )

    audited = {v: {} for v in arms}
    for item in run["diagnostics"]:
        key = (item["shard"], item["index"])
        evidence = panel[key]
        assert [r["variant"] for r in item["results"]] == arms
        for r in item["results"]:
            call(r)
            v = r["variant"]
            assert (
                "prefill_s" not in r
                and "wall_s" not in r
                and r["input_hash"] == evidence["meta"]["input_hash"]
            )
            if v == 1099:
                assert r["output_hash"] == evidence["values"]["pv"]["output_hash"]
            for m in r["checked"]:
                pos = key + (m["keys"], m["layer"])
                assert pos not in audited[v] and m["elements"] == 33554432 and m["same_l2"] < 0.01
                audited[v][pos] = m
    assert all(set(a) == CHECKS for a in audited.values())

    diagnosed = pilot()
    for pos, item in audited[1099].items():
        assert all(
            abs(item[k] - diagnosed[pos][k]) < 1.0e-8
            for k in ("same_l2", "pv_only_l2", "algorithm_l2", "actual_l2")
        )
    result = {}
    for v in arms:
        m = audited[v]
        full = tests["fp16", 32768]["time"]["median_us"]
        p = m[2, 24, 24576, 25]
        result[str(v)] = dict(
            full_ms=full[f"pv{v}_full"] / 1.0e3,
            speedup=full["vendor_full"] / full[f"pv{v}_full"],
            prefill_extra_ms=1000
            * statistics.mean(
                x[v]["prefill_s"] - x[1099]["prefill_s"] for seq in slots.values() for x in seq
            ),
            elapsed_extra_ms=1000
            * statistics.mean(x[v]["wall_s"] - x[1099]["wall_s"] for seq in slots.values() for x in seq),
            late_heads=sum(sum(seq[0][v]["heads"][1:]) for seq in slots.values()),
            early_heads=sum(seq[0][v]["heads"][0] for seq in slots.values()),
            tail_l2=m[0, 20, 32768, 0]["pv_only_l2"],
            early_l2=m[3, 57, 8192, 33]["pv_only_l2"],
            late_l2=p["pv_only_l2"],
            late_cuts=p["cuts"],
            worst_observed_pv=max(q["pv_only_l2"] for q in m.values()),
            worst_implementation=max(q["same_l2"] for q in m.values()),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", type=int, choices=(81, 82))
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print(json.dumps(verify(p.parse_args().family), indent=2, allow_nan=False))
