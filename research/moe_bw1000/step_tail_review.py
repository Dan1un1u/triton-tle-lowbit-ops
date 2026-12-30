"""Evaluate the M225 Decode arithmetic and its cost at the consumer boundary."""
from pathlib import Path
import json
from statistics import median

import collect_report
from summary import extract


def compare(job,control):
    def read(path):return json.loads(path.read_bytes())
    source=job/"ffn-step-tail.json"
    d=read(source)
    p=read(job/"ffn-plan.json")
    base=read(control/"ffn-handoff.json")
    assert d["verified"] and d["diagnostic"] and d["sites"]==508
    assert base["verified"] and base["sites"]==508
    assert d["study"]==p["study"]["source"] and d["contracts"]==p["overlay"]
    assert all(base[k]==d[k] for k in ("ref","bus","index","comparison","product_layout"))
    assert d["scale_proof"]["rows"]==4064 and d["scale_proof"]["unsupported"]==0
    assert d["scale_proof"]["bounds_only"]==[188,192]
    assert d["stored_step"]["integer"]==(255-9)*128
    assert d["stored_step"]["domain_checked"] and d["stored_step"]["fma"]>0
    assert {k:t for k,(m,t) in d["producer_modes"].items() if m==13}=={
           "forward":160,"forward_p":164,"forward_w":168,"bits":172,"residual":176,
           "bits_wait":180,"residual_wait":184,"bits_bound":188,"residual_bound":192}
    assert set(d["checks"])==set(d["producer_modes"])
    assert all(v==[0]*8 for v in d["checks"].values())
    assert all(0<=d["reference"][k][-1]<.01 for k in ("out","encoded"))
    blob=collect_report.decode_elf(job,"step-tail")
    old=collect_report.decode_elf(control)
    def code(a,lib,k):return a["binary"][lib]["entries"][str(k)]["code_sha256"]
    for lib,k in (("ffn_tail",164),("ffn_tail",168),("ffn_product",13)):
        assert code(old,lib,k)==code(blob,lib,k)
    assert code(blob,"ffn_tail",164)==code(blob,"ffn_step_tail",164)
    for x in blob["binary"]["ffn_step_tail"]["entries"].values():
        assert x["resources"]["private_segment_fixed_size"]==0
        assert x["spans"]["v_dot4"]["count"]==48
    out=extract(source)
    out.update(elf=blob,comparison=d["comparison"],mode=d["producer_modes"],scale=d["scale_proof"],
               arithmetic=d["stored_step"],matches_control_isa=True,attribution={})
    for window in ("tail","chain"):
        stats=d["times"][window]
        assert stats["graph_replay_verified"] and stats["graph_batch"]==4
        by=out["attribution"][window]={}
        for key,(_,mode) in d["producer_modes"].items():
            if mode<172:continue
            baseline="forward_w" if mode in (180,184) else "forward_p"
            x=stats["samples_us"][baseline]
            y=stats["samples_us"][key]
            assert len(x)==len(y)==d["rounds"]>=57
            assert abs(median(x)/16-stats["us_per_layer"][baseline])<1.e-6
            diff=[(i-j)/16 for i,j in zip(x,y)]
            by[key]=dict(reference=baseline,wins=sum(t>0 for t in diff),
                         med_saved_us=median(diff),range_by_order=[median(diff[i::2]) for i in (0,1)])
    return out


if __name__=="__main__":
    import sys
    a,b,c=map(Path,sys.argv[1:])
    result=compare(a,b)
    collect_report.clean_write(c,result)
    for k,v in result["timing"].items():
        print(k,{n:round(t["mean_of_medians_us"],3) for n,t in v["entries"].items()})
