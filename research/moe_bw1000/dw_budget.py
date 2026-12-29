"""Weight sharing diagnostics. Scale two isolated paths to a 48-layer request.

Use for screening only. No mixing timing from different revisions of an arm,
and no assumption that a replay speedup is a measurement of vLLM latency.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean


def screen(pre,dec):
    assert pre["bus"]==dec["bus"] and pre["study"]==dec["study"]
    assert pre["diagnostic"] and dec["diagnostic"]
    assert len(pre["site_checks"])==4 and dec["sites"]==508
    assert dec["checks"]["18"]==[0]*4
    def ptime(stage,key):
        u=pre["timing"][stage]["entries"][key]["median_us"]
        assert len(u)==4 and all(math.isfinite(x) and x>0 for x in u)
        return u
    def delta(stage,key):
        return [a-b for a,b in zip(ptime(stage,"tier61"),ptime(stage,key),strict=True)]
    def decode_us(key,mode):
        times=dec["us_per_layer"][key]
        v=times["18"]-times[mode]
        assert math.isfinite(v)
        return v
    rows={}
    for mode in map(str,range(60,80)):
        slot=str(60+(int(mode)-60)%4)
        assert str(dec["mode"][mode])==slot
        p,k=pre["layouts"][slot]
        assert k==64 and [p,k]==dec["layouts"][slot]
        for site in pre["site_checks"].values():
            for name in ("tier61",slot):
                c=site["checks"][name]
                assert c["ok"] and c["exact"] and c["output_l2"]<.01
        assert dec["checks"][mode]==[0]*4
        if "full_chain" in dec:
            assert dec["full_chain"][mode]==0
        down=delta("down",slot)
        after=delta("from_topk",slot)
        tail=decode_us("tail",mode)
        chain=decode_us("chain",mode)
        def project(us,decode): return (fmean(us)*4+decode*127)*48/1000
        rows[mode]=dict(mode=mode,columns=p,down_us=down,from_topk_us=after,
                        tail_us=tail,chain_us=chain,prefill_ms=project(after,0),
                        decode_ms=project([0],chain),
                        projected_ms=project(after,chain),
                        isolated_ms=project(down,tail),
                        pessimistic_ms=project([min(min(down),min(after))],min(tail,chain)))
    return dict(diagnostic=True,control=["tier61","18"],samples=[pre["sha256"],dec["sha256"]],
                full_chain_checked="full_chain" in dec,study=pre["study"],sites=dec["sites"],
                rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("prefill","decode","output"): p.add_argument(k,type=Path)
    args=p.parse_args()
    result=screen(*(json.loads(k.read_bytes()) for k in (args.prefill,args.decode)))
    with args.output.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=1,allow_nan=False)
        f.write("\n")
    for p in (16,32,128,2048):
        group=[z for z in result["rows"].values() if z["columns"]==p]
        best=max(group,key=lambda r:r["pessimistic_ms"])
        print(p,best["mode"],*[round(best[i],3) for i in
              ("prefill_ms","decode_ms","projected_ms","isolated_ms","pessimistic_ms")])
