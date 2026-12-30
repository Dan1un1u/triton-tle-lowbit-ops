"""Verify the two peak-publication experiments without recording model data."""
import argparse
import json
from pathlib import Path
from summary import extract
from ffn_issue_live import CONTROL,TWO_SLOT


def summarize(folder,op):
    src=folder/"ffn-peak-carry.json"
    d=json.loads(src.read_bytes())
    plan=json.loads((folder/"ffn-plan.json").read_bytes())
    orig=json.loads((op/"ffn-lab.json").read_bytes())
    assert plan["task"]=="lab" and plan["study"]["verified"]
    assert plan["study"]["source"]==d["study"] and plan["overlay"]==d["contracts"]
    assert plan["ref"]["source"]==d["ref"]==orig["ref"]
    assert d["verified"] and d["diagnostic"] and d["stage"] in ("M217","M218","M221")
    assert all(d[k]==orig[k] for k in ("bus","index"))
    assert d["text"]["base"]==CONTROL and d["text"]["issue"]==TWO_SLOT
    for part,control in (("base","gate"),("down","down"),("encode","encode")):
        assert d["binaries"][part]==orig["binaries"]["p_top8"][control]
    assert d["binaries"]["issue"]==orig["binaries"]["p_issue"]["gate"]
    assert d["possible_panel_rows"]==65536*6
    assert [r["site"] for r in d["tests"]]==[0,60,120,191]
    real=d["stage"]=="M218"
    owner=d["stage"]=="M221"
    assert (real or owner)==bool(not d["oracle_only"])
    if owner:
        assert list(d["spec"])==["base","issue","all128","one","local","joint"]
        for k in ("all128","one","local","joint"):
            assert d["binaries"][k]["spills"]==0
            assert d["isa"][k]["static"]["v_mmac_i32_16x16x32_i8"]==(128 if k=="all128" else 768)
    fields=("kept","replay_kept","memory_bytes")
    out=extract(src)
    out.update({k:d[k] for k in ("text","stage","spec","isa","oracle_only","possible_panel_rows")})
    out["control_checked"]=True
    for r in d["tests"]:
        assert r["timed_output_exact"]
        assert r["checks"].keys()==d["spec"].keys()
        assert all(c["ok"] and c["exact"] and c["output_l2"]<.01 for c in r["checks"].values())
        for k in d["paired_windows"]:
            v=r[k]
            assert v["graph_replay_verified"] and v["graph_batch"]==3
            assert v["samples_us"].keys()==d["spec"].keys()
        for k,(kind,channel,width) in d["spec"].items():
            if real:assert kind in ("base","issue","repair","try","now","late")
            vals=r["kept"][k]
            repeat=(real and channel) or (owner and k not in ("base","issue"))
            assert len(vals)==(7 if repeat else 1)
            b=r["replay_kept"].get(k,[])
            assert len(b)==(5 if repeat else 0)
            assert all(0<=a<=65536*6 for a in vals+b)
            if owner and kind in ("local","joint"):
                assert all(v==65536*6 for v in vals+b)
                assert r["memory_bytes"][k]==65536*(768+4)
            elif not real or kind in ("base","issue","repair"):assert not sum(vals+b)
        out["site_checks"][str(r["site"])].update({k:r[k] for k in fields})
    return out


if __name__=="__main__":
    a=argparse.ArgumentParser()
    for name in ("folder","op","out"): a.add_argument(name,type=Path)
    opts=a.parse_args()
    x=summarize(opts.folder,opts.op)
    with opts.out.open("x") as f: json.dump(x,f,allow_nan=False)
    for k,v in x["timing"].items():
        print(k,{n:round(t["mean_of_medians_us"],2) for n,t in v["entries"].items()})
