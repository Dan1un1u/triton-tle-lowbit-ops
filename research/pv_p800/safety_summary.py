"""Aggregate non-benchmark stress replays with optional all-element CPU checks.

The older calibration and challenge requests are replayed on fixed operands.
citations, catalog and nested are distinct natural trajectories, generated
independently of the T150 benchmark by domain_capture.py, using policy 29.
The main path comparison reuses the same inputs and the same K640 binary
within each pair. The CPU check runs on the captured live trajectory only.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
from math import isfinite
from window_summary import load

UNSEEN = ("citations", "catalog", "nested")
REPLAY = ("matched", "bilingual", "dialogue", "columns", "tables", "logbook")
POLICIES = ("fp", "26", "29")


def checked(path, domain, binary):
    raw = path.read_bytes()
    proof = json.loads(raw)
    assert proof["series"] == domain and proof["k640"] == binary
    assert (proof["first"], proof["last"]) == (96, 192)
    rows = proof["rows"]
    assert set(map(int, rows)) == set(range(96, 192))
    keys = ("l2", "max_head_l2", "algorithm_l2", "repairs", "source")
    points = {}
    for idx, row in rows.items():
        assert row["checked_values"] == 32 * 8192 * 128
        assert 0 <= row["l2"] <= row["max_head_l2"] < .01
        assert isfinite(row["algorithm_l2"]) and row["algorithm_l2"] >= 0
        assert len(row["algorithm_head_l2"]) == 32
        points[idx] = {k:row[k] for k in keys}
        points[idx]["max_head_pv"] = max(row["algorithm_head_l2"])
    for ctx in ("24576", "32768"):
        block = proof["blocks"][ctx]
        subset = [row for i,row in points.items() if int(i)//48 == int(ctx)//8192-1]
        assert len(subset) == block["layers"] == 48
        assert block["max_impl"] == max(r["l2"] for r in subset)
        assert block["max_pv"] == max(r["algorithm_l2"] for r in subset)
        assert block["repaired_tiles"] == sum(r["repairs"] for r in subset)
    return dict(raw=sha256(raw).hexdigest(),blocks=proof["blocks"],points=points,
                plan=proof["plan"],early=proof["early"],k640=proof["k640"])


def summarize(root, with_cpu):
    cases = {k:load(root/(k+".json"), k=="matched") for k in REPLAY+UNSEEN}
    binaries = {entry["binary"] for entry in cases.values()}
    assert len(binaries) == 1
    binary = binaries.pop()
    fingerprints = set()
    for name,item in cases.items():
        assert set(POLICIES) <= set(item["controls"])
        assert item["raw"] not in fingerprints
        fingerprints.add(item["raw"])
        for key in POLICIES:
            p = item["routes"][key]
            print(name,key,"max_L2_pct",round(max(m["worst_l2"] for m in p.values())*100,4),
                  "over1",sum(len(m["layers_failing"]) for m in p.values()))
        if name == "matched":
            for k,span in item["routes"].items():
                print(k,"matched_saved_ms",*[round(sum(r[x]["net_ms"] for r in span.values()),5)
                      for x in ("core","repaired")])
    cpu = {}
    if with_cpu:
        cpu = {k:checked(root/("checked-"+k+".json"),k,binary) for k in UNSEEN}
        assert len({entry["plan"] for entry in cpu.values()}) == 1
        for k,c in cpu.items():
            for ctx,m in c["blocks"].items():
                print(k,ctx,"impl_pct",100*m["max_impl"],"pv_pct",100*m["max_pv"])
    return dict(binary=binary,controls=list(POLICIES),
                observed_only_in_replay=list(REPLAY),new_trajectories=list(UNSEEN),
                live_cpu=cpu,fixed_operands=cases)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--skip-cpu",action="store_true")
    args=parser.parse_args()
    report=summarize(args.root,not args.skip_cpu)
    args.out.write_bytes((json.dumps(report,separators=(",",":"),allow_nan=False)+"\n").encode())
