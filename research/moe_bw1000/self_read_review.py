"""Export paired projection and MoE deltas with the corresponding image checks."""
import json
import statistics as st
from pathlib import Path
from ffn_self_read_check import CASES,emitted
from ffn_issue_live import validate
from summary import extract


def assess(path,control):
    src=path/"ffn-self-read.json"
    x=json.loads(src.read_bytes())
    base=json.loads((control/"ffn-lab.json").read_bytes())
    assert x["verified"] and x["diagnostic"] and x["stage"]=="M212"
    assert base["verified"] and all(x[k]==base[k] for k in ("index","bus","ref"))
    validate(x["gate_issue"],x["binaries"])
    for tag in ("p_issue","p_top8"):
        for k in ("gate","encode","down"):
            assert x["binaries"][tag][k]==base["binaries"][tag][k]
    assert [r["site"] for r in x["tests"]]==[0,60,120,191]
    assert x["rounds"]>=21
    out=extract(src)
    from hashlib import sha256
    assert x["build"]["source"]==sha256((path/"ffn_self_read.hip").read_bytes()).hexdigest()
    assert x["build"]["isa"]==sha256((path/"ffn_self_read.s").read_bytes()).hexdigest()
    assert x["library"]==sha256((path/"ffn_self_read.so").read_bytes()).hexdigest()
    out["isa"]=emitted((path/"ffn_self_read.s").read_text())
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
    out["effects"]={}
    for group in x["paired_windows"]:
        stats=out["effects"][group]={}
        for prior,new in experiments:
            rows=[]
            for r in x["tests"]:
                assert r["timed_output_exact"] and set(r["checks"])=={"p_top8","p_issue",*CASES}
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
