"""Regenerate fixed-request measurements in forward and reverse order.

Run on an idle project board after all other study jobs have stopped. No
profiling or CPU reference work in parallel with any measured request.
For separate statistical analysis use stage_results for natural generation.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import monotonic

from evidence import METRICS, read
from fixed_report import record, check_trajectory
from replay_case import PLANS

FORWARD = ("bf16", "w8a8", "frozen", "drain", "early-flags", "early-flags0")
ORDER = FORWARD + FORWARD[::-1]
STEPS = (("drain", "early-flags"), ("early-flags0", "early-flags"),
         ("frozen", "early-flags"), ("w8a8", "early-flags"))


def execute(root):
    assert __debug__ and sys.platform == "linux"
    root.mkdir(mode=0o700)
    start = monotonic()
    origin = None
    for i, label in enumerate(ORDER):
        data = {"index": i, "label": label, "load_1m_start": os.getloadavg()[0],
                "started_s": monotonic() - start}
        print("SWEEP_START", i, label, flush=True)
        case = root / f"{i:02d}"
        for action in ("prepare", "fixed"):
            subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("replay_case.py")),
                            label, str(case), action, "--official-repeats", "9"], check=True)
        measured = record(case)
        if origin is None:
            origin = measured["formal"]
        m = check_trajectory(label, measured, origin)
        data.update(finished_s=monotonic()-start, load_1m_end=os.getloadavg()[0], source=m["source"])
        print("SWEEP_END", i, label, m["medians"], flush=True)
        (case/"position.json").write_text(json.dumps(data, allow_nan=False)+"\n")


def positions(rows):
    assert len(rows) == len(ORDER)
    seen = set()
    end = -1.
    for i, (meta,label) in enumerate(zip(rows, ORDER)):
        assert meta["label"] == label and meta["index"] == i
        assert 0 <= meta["started_s"] < meta["finished_s"]
        assert end <= meta["started_s"]
        assert len(meta["source"]) == 64 and meta["source"] not in seen
        end = meta["finished_s"]
        seen.add(meta["source"])


def check_dispatch(label, dispatch):
    assert label in FORWARD[3:]
    assert dispatch["policy"] == (24 if label.endswith("0") else 29)
    # Pinned drain predates guard_overlap. No new recipe may omit it.
    if label == "drain":
        assert dispatch.get("guard_overlap", 0) == 0
    else:
        assert dispatch["guard_overlap"] == 1
    assert len(dispatch["per_layer"]) == 48 and all(len(t)==4 for t in dispatch["per_layer"])
    assert bool(any(any(t) for t in dispatch["per_layer"])) == (not label.endswith("0"))


def compare(rows, baseline=None):
    assert len(rows) == len(ORDER)
    ref = rows[0]["fixed"]["formal"]
    assert ref["mode"] == "FULL_DECODE_ONLY"
    positions([row["position"] for row in rows])
    # Do not take a minimum over processes. Balance positions with equal
    # weight on two process medians, keeping the two nine-pair runs intact.
    groups = defaultdict(list)
    for item, label in zip(rows, ORDER):
        meta = item["position"]
        data = item["fixed"]
        m = check_trajectory(label, data, ref)
        assert meta["source"] == m["source"]
        cfg = data["recipe"]
        assert cfg["case"] == label and cfg["board"] == ref["board"]
        assert PLANS[label] == (cfg["commit"], cfg["options"])
        if baseline is not None:
            orig = baseline["evidence"][label]
            assert orig["recipe"] == cfg and m["source"] != orig["formal"]["source"]
            for k in ("board", "request", "mode", "version", "k640", "pv_dispatch", "early_sha"):
                assert m.get(k) == orig["formal"].get(k)
        if label in FORWARD[3:]:
            check_dispatch(label, m["pv_dispatch"])
        groups[label].append(m)
    assert all(len(v)==2 for v in groups.values())
    candidates = [m for arm in FORWARD[3:] for m in groups[arm]]
    assert len({m["k640"] for m in candidates}) == 1
    assert len({m["early_sha"] for m in candidates}) == 1
    for m in candidates:
        a = m["layout_proof"]
        assert len(a["stock"]) == len(a["candidate"]) == 4
        for i, (x, y) in enumerate(zip(a["stock"], a["candidate"])):
            assert x["slot"] == y["slot"] == i and x["pages"] == y["pages"] == 257
            assert x["page_order_sha256"] == y["page_order_sha256"]
            assert len(x["logits"]["full_logits_sha256"]) == 64
            assert x["logits"]["rows"] == y["logits"]["rows"] == 128
            assert y["logits"] == dict(rows=128, max_relative_l2=0,
                                       different_logit_rows=0, different_argmax_rows=[])
            assert y["routes"]["checks"] == y["routes"]["calls"] == 192
    out = {}
    for arm, pair in groups.items():
        series = [x["medians"] for x in pair]
        mids = {t: mean(x[t] for x in series) for t in METRICS}
        out[arm] = dict(positions=[j for j, x in enumerate(ORDER) if x==arm],
                        forward=series[0], reverse=series[1], midpoint=mids,
                        same_layout_proof=pair[0].get("layout_proof")==pair[1].get("layout_proof")
                        if arm in FORWARD[3:] else None)
        out[arm]["vs_bf16"] = {t: out["bf16"]["midpoint"][t]/mids[t] for t in METRICS}
    effects = {}
    for before, after in STEPS:
        effects[before+"_to_"+after] = {
            direction: {t: 1000*(out[before][direction][t]-out[after][direction][t]) for t in METRICS}
            for direction in ("forward", "reverse", "midpoint")}
    same = sum(x["layout_proof"] == y["layout_proof"]
               for x,y in zip(groups["drain"], groups["early-flags"]))
    return dict(arms=out, saved_ms=effects, readback_matched_layout_proofs=same)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "score"))
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path)
    opt = p.parse_args()
    assert __debug__
    if opt.action == "run":
        assert opt.output is None
        execute(opt.root.resolve())
    else:
        assert opt.output is not None
        rows = []
        for i in range(len(ORDER)):
            run = opt.root / f"{i:02d}"
            rows.append({"position":read(run/"position.json"), "fixed":record(run)})
        summary = compare(rows)
        for arm, d in summary["arms"].items():
            print(arm, d["midpoint"], d["vs_bf16"])
        data = dict(records=rows, comparison=summary)
        opt.output.write_bytes((json.dumps(data, separators=(",", ":"), allow_nan=False)+"\n").encode())


if __name__ == "__main__":
    main()
