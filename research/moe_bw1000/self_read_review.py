"""Export paired projection and MoE deltas with the corresponding image checks."""
import json
import statistics as st
from pathlib import Path
from ffn_self_read_check import CASES,PANELS,emitted
from ffn_issue_live import validate
from summary import extract


def assess(path,control):
    lane=(path/"ffn-lane-store.json").exists()
    stem="ffn_lane_store" if lane else "ffn_self_read"
    family=PANELS if lane else CASES
    src=path/(stem.replace("_","-")+".json")
    x=json.loads(src.read_bytes())
    base=json.loads((control/"ffn-lab.json").read_bytes())
    assert x["verified"] and x["diagnostic"] and x["stage"]==("M213" if lane else "M212")
    assert base["verified"] and all(x[k]==base[k] for k in ("index","bus","ref"))
    validate(x["gate_issue"],x["binaries"])
    for tag in ("p_issue","p_top8"):
        for k in ("gate","encode","down"):
            assert x["binaries"][tag][k]==base["binaries"][tag][k]
    assert [r["site"] for r in x["tests"]]==[0,60,120,191]
    assert x["rounds"]>=21
    out=extract(src)
    from hashlib import sha256
    assert x["build"]["source"]==sha256((path/(stem+".hip")).read_bytes()).hexdigest()
    assert x["build"]["isa"]==sha256((path/(stem+".s")).read_bytes()).hexdigest()
    assert x["library"]==sha256((path/(stem+".so")).read_bytes()).hexdigest()
    for name in ("ffn_mmac.hip","ffn_self_read.hip",stem+".hip"):
        assert sha256((path/name).read_bytes()).hexdigest()==x["contracts"][name]
    out["isa"]=emitted((path/(stem+".s")).read_text(),lane)
    out["stage"]=x["stage"]
    for key,rec in out["isa"].items():
        cap=x["isa"][key]["blocks_per_cu"]
        assert cap>0 and dict(rec,blocks_per_cu=cap)==x["isa"][key]
        rec["blocks_per_cu"]=cap
    out["build"]=x["build"]
    out["compared_to"]=base["study"]
    experiments=[("plain","x_load"),("x_load","x_keep"),("plain","w_load"),
                 ("w_load","w_keep"),("plain","both_load"),("both_load","both_x"),
                 ("both_load","both_w"),("both_load","both_keep"),("plain","both_keep"),
                 ("p_issue","both_keep"),("p_issue","plain")]
    if lane:
        assert len(x["packing"])==4 and all(t["verified"] and t["extra_bytes"]==384*2**20
                                             for t in x["packing"])
        out["packing"]=x["packing"]
        experiments=[("l%d_read"%i,"l%d_keep"%i)for i in range(4)]
        experiments+=[(f"l{i}_{tag}",f"l{j}_{tag}") for i,j in ((0,1),(0,2),(2,3),(1,3))
                      for tag in ("read","keep")]
        experiments.extend(("p_issue",k) for k in PANELS)
    out["effects"]={}
    for group in x["paired_windows"]:
        stats=out["effects"][group]={}
        for prior,new in experiments:
            rows=[]
            for r in x["tests"]:
                assert r["timed_output_exact"] and set(r["checks"])=={"p_top8","p_issue",*family}
                assert all(c["exact"] and c["ok"] and c["gate_bits"]==65536*768 for c in r["checks"].values())
                g=r[group]
                assert g["graph_replay_verified"] and g["graph_batch"]==3
                a,b=(g["samples_us"][k] for k in (prior,new))
                assert len(a)==len(b)==x["rounds"]
                rows.append([u-v for u,v in zip(a,b,strict=True)])
            flat=sum(rows,[])
            stats[prior+"-"+new]=dict(by_site_us=list(map(st.median,rows)),
                    mean_of_paired_medians_us=st.mean(map(st.median,rows)),wins=sum(t>0 for t in flat),
                    comparisons=len(flat),by_order_us=[st.mean(st.median(r[i::2])for r in rows)for i in (0,1)])
    return out


if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser()
    for k in ("path","control","out"):a.add_argument(k,type=Path)
    p=a.parse_args()
    assert __debug__
    obj=assess(p.path,p.control)
    with p.out.open("x") as f:json.dump(obj,f,allow_nan=False)
    for k,r in obj["timing"].items():
        print(k,{n:round(m["mean_of_medians_us"],2)for n,m in r["entries"].items()})
