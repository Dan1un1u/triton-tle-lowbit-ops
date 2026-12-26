"""Compare dispatch variants on a private board without borrowing an official baseline from elsewhere."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from fixed_report import METRICS, check_record, record
from replay_case import PLANS
from stage_results import write
from window_pressure import BINARY


def compute(items):
    assert tuple(items) in (("pinned","event"),("pinned","event","head"))
    ref=items["pinned"]["formal"]
    assert ref["k640"]==BINARY and ref["mode"]=="FULL_DECODE_ONLY"
    assert len({r["formal"]["source"] for r in items.values()})==len(items)
    proof={}
    for name,d in items.items():
        s=check_record(name,d,ref)
        recipe=d["recipe"]
        plan="early-flags" if name=="event" else "drain"
        assert recipe["case"]==plan and recipe["options"]==PLANS[plan][1]
        if name!="head":
            assert recipe["commit"]==PLANS[plan][0]
        else:
            assert recipe["commit"]!=PLANS["drain"][0]
        assert recipe["board"]==s["board"]
        assert s["k640"]==ref["k640"] and s["early_sha"]==ref["early_sha"]
        pv=dict(s["pv_dispatch"])
        assert bool(pv.pop("guard_overlap",False))==(name=="event")
        assert pv==ref["pv_dispatch"] and pv["policy"]==29
        layouts=s["layout_proof"]
        assert len(layouts["stock"])==len(layouts["candidate"])==4
        for a,b in zip(layouts["stock"],layouts["candidate"]):
            assert a["slot"]==b["slot"] and a["page_order_sha256"]==b["page_order_sha256"]
            assert b["logits"]["rows"]==128 and not b["logits"]["different_argmax_rows"]
            assert b["routes"]==dict(calls=192,checks=192)
        for slot in ("144","191"):
            a,b=items["pinned"]["tail"][slot],d["tail"][slot]
            assert a["candidate_fallback_tiles"]==b["candidate_fallback_tiles"]
            assert a["pytorch"]["l2"]==b["pytorch"]["l2"]
        # Resample independent nine-pair sessions. There is no pairing of
        # round indices across the two different attention recipes.
        rng=np.random.default_rng(261226)
        a,b=[np.array(z["seconds"])*1000 for z in (ref,s)]
        sample=np.median(a[rng.integers(0,9,size=(20000,9))],axis=1)-np.median(
               b[rng.integers(0,9,size=(20000,9))],axis=1)
        proof[name]=dict(seconds=s["medians"],
            saved_ms={key:1000*(ref["medians"][key]-s["medians"][key]) for key in METRICS},
            ci95_ms={key:np.percentile(sample[:,j],[2.5,97.5]).tolist()
                      for j,key in enumerate(METRICS)} if name!="pinned" else {},
            same_page_logits=sum(a["logits"]==b["logits"]
                for a,b in zip(ref["layout_proof"]["stock"],layouts["stock"])
                if a["page_order_sha256"]==b["page_order_sha256"]),
            repairs=s["repairs_median"],recipe=recipe["commit"])
    return proof


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("pinned",type=Path)
    p.add_argument("event",type=Path)
    p.add_argument("head",type=Path,nargs="?")
    args=p.parse_args()
    raw={key:record(getattr(args,key)) for key in ("pinned","event","head") if getattr(args,key)}
    proof=compute(raw)
    write(args.out,dict(records=raw,summary=proof))
    print(proof["event"])
