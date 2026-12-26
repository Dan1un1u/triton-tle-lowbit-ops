"""Re-test the change in P multiplier and the change of interval on a single board."""
from argparse import ArgumentParser
from pathlib import Path

from evidence import read
from stage_results import ledger, summarize, write
from write_repeat import EVD

TAGS=("bound","sat192","refit192")


def check(d, prior, shadow):
    data=d["sources"]
    assert tuple(data)==TAGS
    assert len({s["board"] for s in data.values()})==1
    assert len({s["version"] for s in data.values()})==1
    assert len({s["source"] for s in data.values()})==3
    a,b,c=data.values()
    assert a["k640"]!=b["k640"]==c["k640"]
    assert a["pv_dispatch"]==b["pv_dispatch"]
    x,y=(dict(s["pv_dispatch"]) for s in (b,c))
    assert x.pop("policy")==29 and y.pop("policy")==32
    assert x.pop("per_layer")!=y.pop("per_layer") and x==y
    assert shadow["policy"]==32 and shadow["untimed"]
    assert shadow["requests"]==len(shadow["per_request"])==384
    assert shadow["all"]["rows"]==384*96
    assert shadow["board"]==c["board"] and shadow["binary"]==c["k640"]
    assert shadow["timed_source"]==c["source"]
    assert sum(row["above"] for row in shadow["per_request"])==shadow["all"]["over_budget"]
    assert max(row["max_l2"] for row in shadow["per_request"])==shadow["all"]["max_l2"]
    assert sum(row["above"]>0 for row in shadow["per_request"])==shadow["all"]["requests_above"]
    assert [r["meta"] for r in prior["observations"]]==[r["meta"] for r in d["observations"]]
    result=summarize(d,primary=TAGS[:2])
    # Check reproducibility across boards, never compare latencies across them.
    repeat={}
    for label in TAGS[:2]:
        probe=prior["sources"][label]
        now=data[label]
        assert probe["board"]!=now["board"] and probe["version"]==now["version"]
        assert probe["k640"]==now["k640"] and probe["pv_dispatch"]==now["pv_dispatch"]
        uv=[(u["measurements"][label],v["measurements"][label])
            for u,v in zip(prior["observations"],d["observations"])]
        repeat[label]={key:sum(x[key]==y[key] for x,y in uv)
                       for key in ("digest","repairs","correct")}
    result["repeat"]=repeat
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("bound",type=Path)
    p.add_argument("sat192",type=Path)
    p.add_argument("refit192",type=Path)
    p.add_argument("--folder",type=Path,default=EVD)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    from shadow_report import evaluate
    folder=args.folder
    d=ledger((t,getattr(args,t)/"natural.json") for t in TAGS)
    witness=evaluate(args.refit192/"shadow.json",args.refit192/"natural.json")
    comparison=check(d,read(folder/"p192_dev.json")["ledger"],witness)
    write(folder/"refit_compare.json",dict(ledger=d,shadow=witness,summary=comparison))
    print(comparison["repeat"])
    print(comparison["paired"]["refit192_vs_sat192"]["macro"])
    print(witness["all"])
