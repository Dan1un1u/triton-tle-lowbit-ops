"""Validate fresh hardware probe logs, retaining the archived inputs and plans.

Use --base from THIS replay. Its selected device applies to all comparisons
in the run. The card used to produce the paper figures is not a prerequisite.
New timings do not rewrite the evidence or select a new deployment policy.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from check_streams import control_stream
from fit_clock import validate_item,decode
from region_bank import read

C=Path(__file__).resolve().parent


def runs(folder,expected,rounds,fixed):
    path=C/(expected+"_inputs.json")
    ref=read(path)
    digest=sha256(path.read_bytes()).hexdigest()
    files=sorted(folder.glob("slot-*.json"))
    slots=list(range(96,192)) if folder.name!="pilot" else [96,97,144,191]
    assert {p.name for p in files}=={f"slot-{n}.json" for n in slots}
    raw=[]
    for n in slots:
        doc=read(folder/f"slot-{n}.json")
        assert doc["index"]==n
        events=validate_item(doc,ref,digest,fixed,rounds,pilot=folder.name=="pilot")
        if folder.name!="pilot":
            words=ref["bank"][n-96]
            wall=decode(n,len(words),events,rounds)
            delta=np.median(wall[:,0])-np.median(wall,axis=0)
            assert delta[0]==0. and np.isfinite(delta).all()
            raw.append((len(words),len(events),np.median(wall[:,0]),max(delta)))
    if not raw:
        return dict(count=len(slots))
    count,events,base,upper=np.sum(raw,axis=0)
    return dict(rows=len(slots),options=int(count),replays=int(events),
                baseline_ms=float(base),free_ms=float(upper),
                per_layer_ms=[float(row[3]) for row in raw])


def inspect(a):
    _,trial=control_stream(a.base)
    fixed=trial["formal"]
    out=dict(board=fixed["board"],k640=fixed["k640"])
    folder=a.probe
    assert any((a.clocks,a.confirmation,a.held,a.waves))
    if a.clocks:
        out["pilot"]=runs(folder/"pilot","region",9,fixed)
        out["strict"]=runs(folder/"strict","region",9,fixed)
        out["loose"]=runs(folder/"loose","relax",5,fixed)
        out["best_ms"]=sum(map(max,zip(out["strict"]["per_layer_ms"],out["loose"]["per_layer_ms"])))
    if a.confirmation:
        from confirmation import inspect as confirm,selection,cleared
        plans=selection()
        assert plans==read(C/"plans.json")
        report=confirm(plans,read(folder/"confirmation.json"),fixed=fixed)
        assert cleared(report)==read(C/"common_plans.json")
        out["confirmation"]=report
    if a.held:
        from held_score import audit,combine
        out["held"]=audit(combine(a.held),fixed=fixed)
    if a.waves:
        from wave_score import summary
        raw=[read(folder/"waves"/f"wave-{i}.json") for i in range(96,192)]
        out["waves"]=summary(raw,cfg=fixed)
    return out


if __name__=="__main__":
    p=ArgumentParser()
    for key in ("base","probe","out"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("clocks","confirmation","waves"):
        p.add_argument("--"+key,action="store_true")
    p.add_argument("--held",nargs="+",type=Path,help="one or more folders with the 288 held-out layers")
    args=p.parse_args()
    assert __debug__ and not args.out.is_symlink() and not args.out.exists()
    assert C.parents[2] not in args.out.resolve().parents and args.out.resolve()!=C.parents[2]
    data=inspect(args)
    text=json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2)
    with args.out.open("x",encoding="utf-8") as handle:
        handle.write(text+"\n")
    print("Verified",list(data))
    if args.clocks:
        print("Observed within-table savings (ms)",data["strict"]["free_ms"],data["best_ms"])
