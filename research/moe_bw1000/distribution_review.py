"""M250. Count per-wave instructions and verify all scheduled weight words."""
from pathlib import Path
import json
from statistics import median

import collect_report
from summary import extract


def compare(job,control):
    def read(path):return json.loads(path.read_bytes())
    source=job/"ffn-distribution.json"
    d=read(source)
    p=read(job/"ffn-plan.json")
    base=read(control/"ffn-handoff.json")
    assert d["verified"] and d["diagnostic"] and d["sites"]==508
    assert base["verified"] and base["sites"]==508
    assert d["study"]==p["study"]["source"] and d["contracts"]==p["overlay"]
    assert all(base[k]==d[k] for k in ("ref","bus","index","comparison","product_layout"))
    assert d["wave_test"]
    assert {k:t for k,(m,t) in d["producer_modes"].items() if m==13}=={
           "forward":160,"forward_p":164,"narrow":200,"sibling":204,
           "split":208,"stride":212,"distant":216,"routefirst":220}
    assert set(d["checks"])==set(d["producer_modes"])
    assert all(v==[0]*8 for v in d["checks"].values())
    assert all(0<=d["reference"][k][-1]<.01 for k in ("out","encoded"))
    blob=collect_report.decode_elf(job,"distribution")
    old=collect_report.decode_elf(control)
    def code(a,lib,k):return a["binary"][lib]["entries"][str(k)]["code_sha256"]
    for lib,k in (("ffn_tail",164),("ffn_tail",160),("ffn_product",13)):
        assert code(old,lib,k)==code(blob,lib,k)
    for label,k in d["producer_modes"].items():
        mode=k[1]
        parts=d["distribution"][label]
        waves=parts["groups"]*parts["waves"]
        section="ffn_distribution" if mode>=200 else "ffn_tail"
        op=blob["binary"][section]["entries"][str(mode)]
        assert op["resources"]["private_segment_fixed_size"]==0
        count=op["spans"]["v_dot4"]["count"]
        assert count==(24 if mode>=200 else 48)
        assert count*waves*64*4==2048*768*8
    out=extract(source)
    out.update(elf=blob,comparison=d["comparison"],mode=d["producer_modes"],geometry=d["distribution"],
               control_isa=True,attribution={})
    for window in ("tail","chain"):
        stats=d["times"][window]
        assert stats["graph_replay_verified"] and stats["graph_batch"]==4
        by=out["attribution"][window]={}
        for key,(_,mode) in d["producer_modes"].items():
            if mode<200:continue
            baseline="forward_p"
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
