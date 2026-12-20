"""Optional per-layer stream intervals for the four-way fixed replay.

This is a diagnostic overlay. Use the unmodified fixed run for official times.
Events are recorded on the execution stream. No waits inside the model.
"""

import math
import shutil
from pathlib import Path
from statistics import median

MARKS = ("entry", "s8", "e8", "s16", "value", "e16", "s24", "e24", "s32", "e32")
COLUMNS = (
    "front",
    "cann8",
    "gap16",
    "value",
    "main16",
    "gap24",
    "kv24",
    "gap32",
    "kv32",
)
N = 48
_POOL = []
_ACTIVE = False
_STREAM = None
_POS = 0


def record(layer, name):
    global _POS, _STREAM
    if not _ACTIVE:
        return
    import torch

    stream = torch.npu.current_stream()
    if not _POS:
        _STREAM = stream.npu_stream
    assert _STREAM == stream.npu_stream
    i, j = divmod(_POS, len(MARKS))
    assert i == layer and name == MARKS[j], (_POS, i, layer, name, MARKS[j])
    _POOL[_POS].record(stream)
    _POS += 1


def trace(rank, start):
    global _POS, _ACTIVE, _STREAM
    import torch

    if start:
        assert not _ACTIVE
        if not _POOL:
            # First use may initialize an event handle. Prime them before the request.
            _POOL.extend(
                torch.npu.Event(enable_timing=True) for _ in range(len(MARKS) * N)
            )
            for ev in _POOL:
                ev.record()
            torch.npu.synchronize()
        _POS = 0
        _STREAM = None
        _ACTIVE = True
        return rank
    assert _ACTIVE and _POS == len(_POOL) and _STREAM is not None
    _ACTIVE = False
    torch.npu.synchronize()
    # The fixed request has finished before this collective RPC.
    rows = []
    for i in range(N):
        seq = _POOL[i * len(MARKS) : (i + 1) * len(MARKS)]
        rows.append(
            [seq[j].elapsed_time(seq[j + 1]) for j in range(len(COLUMNS))]
            + [seq[0].elapsed_time(seq[-1])]
        )
    return {"rank": rank, "marks": list(MARKS), "layer_ms": rows}


def patch(m, stage, bench):
    shutil.copyfile(__file__, stage / "segment_probe.py")
    module = stage / "live_probe.py"
    if not module.exists():
        # In CPU-only overlay construction tests the helper has not been staged.
        shutil.copyfile(Path(__file__).parent / "live_probe.py", module)
    joint = stage / "c8_live_joint.py"
    rope = stage / "live_fused_rope.py"
    m.replace_once(
        bench,
        "    def flagos_get_pv(self):",
        """    def flagos_segment_trace(self, start):
        import segment_probe
        return segment_probe.trace(self.rank, start)

    def flagos_get_pv(self):""",
    )
    m.replace_once(
        bench,
        '        enable(engine, "flagos_begin_fixed_decode")',
        """        ranks=engine.collective_rpc("flagos_segment_trace",timeout=60,args=(True,))
        assert sorted(ranks)==[0,1]
        enable(engine, "flagos_begin_fixed_decode")""",
    )
    m.replace_once(
        bench,
        '        replaced = get_workers(engine, "flagos_finish_fixed_decode")',
        """        segments=engine.collective_rpc("flagos_segment_trace",timeout=60,args=(False,))
        assert sorted(x["rank"] for x in segments)==[0,1]
        replaced = get_workers(engine, "flagos_finish_fixed_decode")""",
    )
    m.replace_once(
        bench,
        'return metrics(row) | {"pv_workers":proofs,',
        'return metrics(row) | {"segment_trace":segments,"pv_workers":proofs,',
    )
    m.replace_once(
        rope,
        "            state = self.overlay.states[self.next_layer]",
        """            import segment_probe
            segment_probe.record(self.next_layer, 'entry')
            state = self.overlay.states[self.next_layer]""",
    )
    m.replace_once(
        joint,
        "    if context == QUERY:\n        result = native()",
        """    import segment_probe
    segment_probe.record(layer_id, f"s{context//1024}")
    if context == QUERY:
        result = native()
        segment_probe.record(layer_id, "e8")""",
    )
    m.replace_once(
        joint,
        "            shared.prepare_value(state.packed[1], state.scales[1])",
        """            shared.prepare_value(state.packed[1], state.scales[1])
            segment_probe.record(layer_id, 'value')""",
    )
    m.replace_once(
        module,
        "        _prepare(shared, state)\n        shared.pv_layer = layer",
        """        _prepare(shared, state)
        import segment_probe
        segment_probe.record(layer, "value")
        shared.pv_layer = layer""",
    )
    m.replace_once(
        joint,
        '        runtime.shared_counts["q_from_rope"] += 1',
        """        segment_probe.record(layer_id, f"e{context//1024}")
        runtime.shared_counts["q_from_rope"] += 1""",
    )
    for path in (joint, module, rope):
        compile(path.read_text(), str(path), "exec")


def summarize(worker, protected):
    assert worker["marks"] == list(MARKS) and len(worker["layer_ms"]) == N
    totals = dict.fromkeys((*COLUMNS, "span", "mixed_layers", "protected_layers"), 0.0)
    for layer, row in enumerate(worker["layer_ms"]):
        assert len(row) == len(MARKS) and all(math.isfinite(v) and v >= 0 for v in row)
        assert row[-1] > 0 and abs(sum(row[:-1]) - row[-1]) < 0.015
        for k, x in zip((*COLUMNS, "span"), row):
            totals[k] += x
        group = "protected_layers" if layer in protected else "mixed_layers"
        # Same set of layer indices for every mode, including frozen C8.
        totals[group] += sum(row[j] for j in (3, 4, 6, 8))
    totals["kv16"] = totals["main16"] + totals["value"]
    totals["long"] = totals["kv16"] + totals["kv24"] + totals["kv32"]
    totals["gaps"] = sum(totals[f"gap{j}"] for j in (16, 24, 32))
    assert math.isclose(
        totals["protected_layers"] + totals["mixed_layers"], totals["long"]
    )
    return totals


def report(d):
    import audit
    import guard_policy

    assert d["pv"]["observe_segments"] and not d["pv"].get("observe_decode")
    protected = guard_policy.checked(d["pv"])
    assert len(protected) == 8 and len(d["samples"]) == 24
    modes = audit.trial_arms([d]) or ("frozen", "inner16", "int8", "guard")
    out = {}
    for rank in (0, 1):
        series = {m: [] for m in modes}
        for row in d["samples"]:
            for m in modes:
                detail = sorted(
                    row[m]["segment_trace"], key=lambda worker: worker["rank"]
                )
                assert [w["rank"] for w in detail] == [0, 1]
                values = summarize(detail[rank], protected)
                values["prefill"] = row[m]["prefill_s"] * 1000
                assert 0 < values["span"] < values["prefill"]
                values["outside"] = values["prefill"] - values["span"]
                series[m].append(values)
        metrics = {}
        for k in series["frozen"][0]:
            xs = {m: [x[k] for x in series[m]] for m in modes}
            metrics[k] = {
                "median_ms": {m: median(t) for m, t in xs.items()},
                "saved_ms": audit.paired(xs["frozen"], xs["guard"]),
                "pv_only_ms": audit.paired(xs["inner16"], xs["guard"]),
            }
            if "trial" in modes:
                metrics[k].update(
                    trial_vs_c8_ms=audit.paired(xs["frozen"], xs["trial"]),
                    trial_vs_inner_ms=audit.paired(xs["inner16"], xs["trial"]),
                    trial_vs_guard_ms=audit.paired(xs["guard"], xs["trial"]),
                )
        out[str(rank)] = metrics
    return out
