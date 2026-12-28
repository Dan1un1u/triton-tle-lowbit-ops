"""Time attribution for the sequence-parallel transport series, M60 onward."""

from collections import Counter
import argparse
import json
from pathlib import Path
from statistics import mean
from analysis import load
from paired_stats import deltas
from seq_audit import symbols, DECODE
from panel_report import analyze
from tp_modes import COLUMNS
from tp_modes import STAGING, control, ROUTE, OWNER, expected, PLAIN


def counters(ops, tag):
    ks = Counter()
    for k in ops:
        ks[k["name"]] += k[tag]
    return {k: v for k, v in ks.items() if v}


def paired(folder, name):
    meta = load(folder / (name + "_info.json"))
    values = load(folder / (name + ".json"))
    binary = load(folder / (name + "_dispatch.json"))
    a, b = values
    assert a == control(b) and b == meta["tp_codec"]
    assert meta["decode_packet"] and not any(
        meta[k] for k in ("panel", "profile", "capture")
    )
    assert meta["samples"] == len(values[a])
    ranks = {}
    for i in (0, 1):
        kernels = binary[str(i)]["jit"]
        for phase, key in (("first_warmup", b), ("reference_warmup", a)):
            assert counters(kernels, phase) == expected(key, symbols(key))
        assert counters(kernels, "graph_capture") == dict.fromkeys(DECODE, 48)
        ranks[str(i)] = [
            o["name"] for o in kernels if o["first_warmup"] and o["int8_mma"]
        ]
        if b in COLUMNS:
            assert {"_twin_gate", "_tp_first", "_tp_step"} <= set(ranks[str(i)])
        else:
            assert ("_owner_gate" if b in OWNER else "_two_halves") in ranks[str(i)]
    assert all(t["reruns"] == 0 for rows in values.values() for t in rows)
    stats = deltas(values[a], values[b])
    if (a in PLAIN) == (b in PLAIN) and b not in STAGING:
        assert stats["n"] == stats["same_tokens"]
    return dict(
        head=meta["head"], pair=meta["devices"], base=a, trial=b, matrix=ranks, **stats
    )


def panel(folder, name, control, mode):
    rows = []
    for i in range(2):
        r = load(folder / (name + str(i) + ".json"))
        v = load(folder / (control + str(i) + ".json"))
        assert r["decode"] == v["decode"] and len(r["pre"]) == len(v["pre"]) == 192
        for a, b in zip(r["pre"], v["pre"]):
            assert {k: w for k, w in a.items() if k != "routing"} == {
                k: w for k, w in b.items() if k != "routing"
            }
            if mode in ROUTE:
                assert a["routing"]["local_tokens"] == 4096
                assert a["routing"]["full_projection_diff_bytes"] == 0
        rows.append(r)
    data = analyze(rows)
    return dict(
        same_nonrouting_metrics=True,
        rows=2 * 192 * (4096 if mode in ROUTE else 8192),
        route=data["routing"],
        token_limit=data["tp"]["frozen"]["worst_token_chunk_layer_row"],
        l2=data["tp"]["torch_chain"]["max_layer_l2"],
        frozen=data["tp"]["frozen"]["max_layer_l2"],
    )


def device_tests(folder, name):
    sides = [load(folder / (name + str(i) + ".json")) for i in (0, 1)]
    events = {}
    for a, b in zip(*sides):
        assert a["bitwise"] and b["bitwise"] and (a["rank"], b["rank"]) == (0, 1)
        assert (
            a["chunk"] == b["chunk"]
            and a["layer"] == b["layer"]
            and a["scenario"] == b["scenario"]
        )
        assert set(a["bench"]) == set(b["bench"])
        bucket = events.setdefault(a["scenario"], {})
        for k in a["bench"]:
            bucket.setdefault(k, []).append(
                max(a["bench"][k]["ms"], b["bench"][k]["ms"])
            )
    return {
        case: {k: mean(v) for k, v in series.items()} for case, series in events.items()
    }


def hops(folder):
    d = [x for i in (0, 1) for x in load(folder / f"hop{i}.json")]
    assert [(x["rank"], x["chunk"]) for x in d] == [
        (i, j) for i in range(2) for j in range(4)
    ]
    assert all(x["bitwise"] for x in d)
    avg = {k: mean(r["ms"][k] for r in d) * 1000 for k in d[0]["ms"]}
    wire = {
        k: avg["peer_" + k] - avg["same_" + k]
        for k in ("tx", "serial", "overlap", "all", "send")
    }
    binary = load(folder / "hopcbin.json")[0]["binary"]
    ctr = load(folder / "hopc.json")
    assert [x["kernel"] for x in ctr] == [
        "_piece",
        "_drain",
        "_drain",
        "_weave",
        "_weave",
        "_send",
        "_send",
    ]
    for i in (1, 3, 5):
        assert binary[i] == binary[i + 1]
    return dict(
        eight_inputs_us=avg,
        peer_increment_us=wire,
        memory_throttle=[k["Warp Stalled by Memory Throttle"][0] for k in ctr],
        same_binary=True,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    cli = argparse.ArgumentParser()
    cli.add_argument("--dir", type=Path, default=Path(__file__).parent / "evidence")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--pipe", action="store_true")
    cli.add_argument(
        "--trial", nargs=3, action="append", metavar=("JOB", "PANEL", "MODE")
    )
    cli.add_argument("--micro", nargs="+", default=[])
    ns = cli.parse_args()
    root = ns.dir
    trials = [
        ("pPushAB", "pushP", "seq48push"),
        ("routePair", None, "seq48route"),
        ("directAB", "dirP", "seq48direct"),
    ]
    if ns.pipe:
        trials.append(("pipeAB24", "pipeP", "seq48pipe"))
    trials.extend(ns.trial or [])
    pairs = {}
    for job, proof, mode in trials:
        stats = paired(root, job)
        assert stats["trial"] == mode
        if proof and proof != "-":
            stats["proof"] = panel(
                root, proof, "epA" if mode in COLUMNS else "lateP", mode
            )
        pairs[mode] = stats
        print(
            mode,
            stats["n"],
            "prefill ms saved",
            stats["prefill_s"]["saved_ms"],
            flush=True,
        )
    device = {
        k: device_tests(root, k)
        for k in ("weaveA", "weaveB", "weaveC", "weaveD", *ns.micro)
    }
    result = dict(paired=pairs, micro=device, transfer=hops(root))
    ns.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
