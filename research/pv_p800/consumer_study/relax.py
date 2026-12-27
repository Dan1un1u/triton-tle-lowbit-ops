"""Sensitivity to removing the head-level gates and 0.4% safety margin.

All seven layer constraints remain. Generate exactly one representative
per feasible width vector. Timings are separate from the deployment bank.
"""
import json
from pathlib import Path
from argparse import ArgumentParser
from region_bank import E,CRITERIA,audit,read,bag,compute,packet

C=Path(__file__).resolve().parent
LIMIT=(.01,None,0)


def build():
    old=read(E/"consumer_bank.json")
    raw=read(E/"consumer_costs.json")
    audit(raw,read(E/"peak_envelope.json")["source"]["127"])
    assert tuple(old["criteria"])==CRITERIA
    report=read(E/"oracle.json")["thresholds"]["0.01"]["joint"]
    # The previous independent coverage-only solver used a different
    # summation order. Check the optima after the new integer-dot pass.
    target=report["24576"]["per_layer"]+report["32768"]["per_layer"]
    rows=[]
    sets=[]
    for slot in range(96):
        r=compute((bag(raw,slot),),"lone",LIMIT)
        rows.append({k:r[k] for k in ("feasible","best","panels")})
        assert r["panels"]==target[slot],(slot,r["panels"],target[slot])
        codes=sorted(tuple(t[0]) for t in r["witnesses"])
        refs={tuple(x) for x in old["bank"][slot]}
        missing=[t for t in codes if t not in refs]
        # Zero is used in every new experiment for a local time origin.
        assert codes[0]==(0,)*4
        sets.append([codes[0],*missing])
        rows[-1]["count"]=len(codes)
        if slot%12==11:
            print(slot,sum(map(len,sets)),flush=True)
    extra=packet(old)
    extra["bank"]=sets
    return dict(criteria=LIMIT,rows=rows),extra


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--build",action="store_true")
    args=p.parse_args()
    assert __debug__
    summary,extra=build()
    for path,obj in ((E/"consumer_relax.json",summary),(C/"relax_inputs.json",extra)):
        text=json.dumps(obj,separators=(",",":"),allow_nan=False)+"\n"
        if args.build:
            path.write_bytes(text.encode())
        else:
            assert path.read_text()==text
    print("All admissible width patterns",sum(r["count"] for r in summary["rows"]))
