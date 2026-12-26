"""Does reducing a local PV error change the paired downstream result?

The shadow reference runs on the path taken by the corresponding quantizer,
so these are two trajectory-dependent errors. They are not two approximations
to the same tensor at later layers.
"""
import argparse
import math
from pathlib import Path

from dev_pair import PRIMARY
from stage_results import write
from evidence import read, DOMAINS
from prepare_cases import ORDERED_INPUTS


def compute(table, witnesses):
    assert tuple(witnesses) == tuple(table["sources"]) == PRIMARY
    values = table["observations"]
    assert len(values) == 384
    for name, stats in witnesses.items():
        src = table["sources"][name]
        assert src["source"] == stats["timed_source"]
        assert src["board"] == stats["board"] and src["k640"] == stats["binary"]
        assert stats["ordered_inputs"] == ORDERED_INPUTS and stats["untimed"]
        assert stats["requests"] == len(stats["per_request"]) == len(values)
        assert all(x["power"]>0 and x["sse"]>=0 and 96<=x["slot"]<=191 for x in stats["per_request"])
        assert stats["all"]["rows"]==384*96
        assert sum(x["above"] for x in stats["per_request"]) == stats["all"]["over_budget"]
    def subset(ids):
        groups={k: {"won":0, "lost":0, "stable":0} for k in ("smaller","equal","larger")}
        norms={}
        for key in PRIMARY:
            subset_rows=[witnesses[key]["per_request"][i] for i in ids]
            norms[key]=dict(pooled=math.sqrt(sum(x["sse"] for x in subset_rows)/sum(x["power"] for x in subset_rows)),
                            worst=max(x["max_l2"] for x in subset_rows),
                            exceeded=sum(x["above"] for x in subset_rows))
        for i in ids:
            a,b=[witnesses[k]["per_request"][i] for k in PRIMARY]
            delta=b["sse"]*a["power"] - a["sse"]*b["power"]
            band="smaller" if delta<0 else "larger" if delta>0 else "equal"
            ha,hb=[values[i]["measurements"][k]["correct"] for k in PRIMARY]
            groups[band]["won" if hb>ha else "lost" if hb<ha else "stable"]+=1
        return dict(n=len(ids),energy=norms,cases=groups)
    answer={k:subset([i for i,r in enumerate(values) if r["meta"]["domain"]==k]) for k in DOMAINS}
    answer["all"]=subset(range(384))
    for name in PRIMARY:
        x=witnesses[name]["all"]
        rec=answer["all"]["energy"][name]
        assert rec["worst"]==x["max_l2"]
        assert math.isclose(rec["pooled"],x["pooled_l2"],rel_tol=1.e-8)
    return answer


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("base",type=Path,help="pinned P127 run/results")
    p.add_argument("variant",type=Path,help="pinned P192 run/results")
    args=p.parse_args()
    from shadow_report import evaluate
    witnesses={k:evaluate(f/"shadow.json",f/"natural.json") for k,f in zip(PRIMARY,[args.base,args.variant])}
    paired=read(args.folder/"p192_dev.json")
    summary=compute(paired["ledger"],witnesses)
    write(args.folder/"p192_shadow.json",dict(witnesses=witnesses,summary=summary))
    print(summary["all"])
