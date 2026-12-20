"""Time real graph launches in model layer order, holding the input fixed.

Intended for cross-device comparisons that include the protected layers.
End-to-end measurements and per-layer real-input replays remain separate.
"""

from collections import Counter
from hashlib import sha256
from pathlib import Path

import guard_policy


def signature():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def policies(base, probes):
    assert base in ("s8", "f16")
    arms = {n: [n] * 48 for n in (base, "cann", "inner16", "pv8")}
    for name in ["pv8", *probes]:
        plan = ["inner16" if i in guard_policy.OUTER_EIGHT else name for i in range(48)]
        assert plan.count("inner16") == 8 and plan.count(name) == 40
        arms["guard" if name == "pv8" else "guard_" + name] = plan
    return arms


def check(result, plans, rounds):
    assert rounds >= len(plans) and rounds % len(plans) == 0
    names = list(plans)
    expected = []
    for i in range(rounds):
        j = i % len(names)
        expected.extend(names[j:] + names[:j])
    assert result["order"] == expected and result["plans"] == plans
    assert set(result["sequence_ms"]) == set(plans)
    for mode, seq in result["sequence_ms"].items():
        assert len(seq) == rounds and all(v > 0 for v in seq)
    assert result["calls"] == dict(Counter(n for k in expected for n in plans[k]))


def measure(base, cfg, graphs, graph_samples):
    rounds = cfg["layer_order"]
    assert signature() == cfg["order_source"]
    plans = policies(base, cfg.get("vector_study", []))
    # Capture is complete already. Only the complete-operation graphs are
    # invoked below, never a graph that starts with prequantized Q/K/V.
    order, calls = [], []

    def bind(name):
        steps = tuple((key, graphs[key]) for key in plans[name])

        def issue():
            order.append(name)
            for op, replay in steps:
                replay()
                calls.append(op)

        return issue

    funcs = {name: bind(name) for name in plans}
    samples = graph_samples(funcs, rounds)
    assert calls == [n for k in order for n in plans[k]]
    result = {
        "sequence_ms": samples,
        "plans": plans,
        "order": order,
        "calls": dict(Counter(calls)),
    }
    check(result, plans, rounds)
    return result


def validate(inputs, key, ctx):
    import audit
    import phase_pages

    report, control = inputs[key], inputs["orbit_" + str(ctx)]
    cfg = report["config"]
    phase_pages.validate(cfg)
    assert report["completed"] and cfg["order_source"] == signature()
    assert cfg["standalone_context"] == ctx and cfg["vendor"] and cfg["ready"]
    assert cfg["thresholds"] == "orbit" and cfg["advance_tiles"]
    for name in (
        "board",
        "mid",
        "wide",
        "overlap",
        "center_sha256",
        "threshold_source",
        "threshold_sha256",
        "page_source",
    ):
        assert cfg[name] == control["config"][name]
    base = "f16" if ctx == 16384 else "s8"
    plans = policies(base, cfg.get("vector_study", []))
    for name in (base, "pv8", "inner16", "prior8", "prior16"):
        assert report["sha256"][name] == control["sha256"][name]
    assert cfg["names"] == [
        "pv8",
        "inner16",
        "prior8",
        "prior16",
        *cfg.get("vector_study", []),
    ]
    assert set(report["ranks"]) == {"0", "1"}
    result = {"rounds": cfg["layer_order"], "floating": list(guard_policy.OUTER_EIGHT)}
    for rank, run in report["ranks"].items():
        assert run["sha256"] == control["ranks"][rank]["sha256"]
        assert all(v["repeat"] and not v["rejects"] for v in run["stats"].values())
        for op in ("inner16", "pv8"):
            assert run["stats"][op]["same_v2"] and run["stats"][op]["l2"] < 0.01
        for op in cfg.get("vector_study", []):
            assert run["stats"][op]["same_orbit"]
        raw = run["layer_order"]
        check(raw, plans, cfg["layer_order"])
        times = {
            name: [v / 48 for v in batch] for name, batch in raw["sequence_ms"].items()
        }
        result[rank] = {
            name: audit.latency(a, times["guard"])
            for name, a in times.items()
            if name != "guard"
        }
    return result
