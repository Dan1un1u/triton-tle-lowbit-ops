"""Stationary K scales. Link input domains to the independent pre-cache evidence."""
from argparse import ArgumentParser
from hashlib import sha256
from math import sqrt
import json
from pathlib import Path
from statistics import median


def aggregate(base,inlet):
    opts=(("original","pinned"),("folded","pinned"),("folded","stationary"))
    inputs={}
    panel={}
    mapping=None
    for name,case in inlet["cases"].items():
        raw=(base/("fold-"+name+".json")).read_bytes()
        x=json.loads(raw)
        assert x["table"]==inlet["tables"]["key"]
        assert x["domain"]==name and x["board"]==inlet["board"]
        if mapping is None:
            mapping=x["binaries"]
        assert mapping==x["binaries"] and len(set(mapping.values()))==2
        assert x["binaries"]["pinned"]==inlet["k640"]
        inputs[name]=sha256(raw).hexdigest()
        assert set(x["rows"])==set(map(str,range(48)))
        arms={}
        for basis,kern in opts:
            traces=[row[basis] for row in x["rows"].values()]
            assert all(row["exact"] for row in traces)
            for policy in ("pv","fp"):
                key=kern+"_"+policy
                stats=arms[basis+"_"+key]={}
                for target in ("core","repaired"):
                    timers=[r["timing"][key+"_"+target] for r in traces]
                    assert all(len(t["samples_ms"])==9 and t["ms"]==median(t["samples_ms"]) for t in timers)
                    stats[target+"_ms"]=sum(t["ms"] for t in timers)
                record=[r["errors"][key] for r in traces]
                stats["windows"]=sum(z["repairs"] for z in record)
                for field in ("vs_fp","vs_dynamic"):
                    pairs=[z[field] for z in record]
                    assert all(v>=0 and d>0 for v,d in pairs)
                    stats[field]=dict(worst=max(sqrt(v/d) for v,d in pairs),
                                      energy=sqrt(sum(v for v,d in pairs)/sum(d for v,d in pairs)))
        for mode in ("pv","fp"):
            a=arms["folded_stationary_"+mode]
            b=arms["folded_pinned_"+mode]
            for field in ("windows","vs_fp","vs_dynamic"):
                assert a[field]==b[field]
        panel[name]=dict(arms=arms,prompt=case["prompt_digest"])
    return dict(board=inlet["board"],binaries=mapping,source=inputs,table=inlet["tables"]["key"],
                contexts=[32768],diagnostic=True,data=panel)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("inlet",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    data=aggregate(args.root,json.loads(args.inlet.read_bytes()))
    args.output.write_bytes((json.dumps(data,allow_nan=False,indent=2)+"\n").encode())
    for name,d in data["data"].items():
        for lab,a in d["arms"].items():
            if lab.endswith("_pv"):
                print(name,lab,round(a["core_ms"],4),round(a["repaired_ms"],4),a["windows"])
