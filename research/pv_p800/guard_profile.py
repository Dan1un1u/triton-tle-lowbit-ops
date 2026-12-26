"""Verify when the host sees guard flags. Never add nested or concurrent ranges."""
from argparse import ArgumentParser
import json
from pathlib import Path

from crossover_score import stamp
from evidence import read, dispatch_sample
from trace_summary import extract


SCOPES=("COMPACT_COMPUTE_SUBMIT","RANGE_FLAGS_READ","REPAIR_PLAN")
ARMS=("drain","early-flags")


def one(base):
    run=base/"run"
    row=extract(run)
    raw=read(run/"results/split-decode-route-scope-profile.json")["samples"][0]
    options=dispatch_sample(raw).copy()
    row["async"]=int(options.pop("guard_overlap",0))
    assert options["bind_rows"]==1
    row["table"]=stamp(options["per_layer"])
    row["dispatch_sha"]=stamp(sorted(options.items()))
    row["hooks"]=read(base/"profile-instrumentation.json")
    row["worker"]=read(base/"case.json")["commit"]
    assert read(run/"k640-build.json")["binary"]==row["binary"]
    row["per_chunk"]={chunk:g["hosts"] for chunk,g in read(run/"scope-phases.json")["prefill"].items()}
    return row


def verify(arms):
    assert set(arms)==set(ARMS)
    base=arms[ARMS[0]]
    for index,label in enumerate(ARMS):
        row=arms[label]
        assert row["async"]==index and row["policy"]==29
        assert all(row[k]==base[k] for k in ("board","binary","dispatch_sha","request_sha","table"))
        assert row["hooks"]["driver"]==base["hooks"]["driver"]
        assert row["graph_replays"]==127 and not row["natural"]
        assert set(row["per_chunk"])=={"P1","P2","P3","P4"}
        for ctx,count in zip(("P1","P2","P3","P4","D"),(48,48,96,96,0)):
            group=row["phases"][ctx]
            assert group["main"]["n"]==count
            assert 0<=group["main"]["ms"]<=group["summed_kernel_ms"]+.01
            assert 0<group["busy_ms"]<=group["marked_ms"]+.05
        for scope in (*SCOPES,"FLAG_EARLY_ISSUE"):
            if index==0 and scope=="FLAG_EARLY_ISSUE":
                assert scope not in row["scope"]
                assert all(scope not in z for z in row["per_chunk"].values())
                continue
            entry=row["scope"][scope]
            pieces=[z[scope] for z in row["per_chunk"].values()]
            assert entry["n"]==192 and all(v["n"]==48 for v in pieces)
            for k in ("host_scope_ms","device_uncovered_ms","recorded_device_overlap_ms"):
                assert min(v[k] for v in pieces)>=-1.e-5
                assert abs(sum(v[k] for v in pieces)-entry[k])<1.e-5
            assert abs(entry["host_scope_ms"]-entry["recorded_device_overlap_ms"]
                       -entry["device_uncovered_ms"])<1.e-5
        if index:
            assert row["scope"]["FLAG_EARLY_ISSUE"]["host_scope_ms"]<=row["scope"][SCOPES[0]]["host_scope_ms"]


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("drain",type=Path)
    p.add_argument("early",type=Path)
    args=p.parse_args()
    runs={k:one(t) for k,t in zip(ARMS,(args.drain,args.early))}
    verify(runs)
    args.out.write_bytes((json.dumps(runs,indent=2,allow_nan=False)+"\n").encode())
