"""Verify the two peak-publication experiments without recording model data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from summary import extract
from ffn_issue_live import CONTROL,TWO_SLOT


def panels(folder,info,expected):
    """Count hot-loop and drain separately on the actual loaded object."""
    from ffn_compiler_ab import code_hash
    elf=folder/"isa"/(info["sha256"]+".hsaco")
    raw=elf.read_bytes()
    assert sha256(raw).hexdigest()==info["sha256"]
    prog=elf.with_suffix(".s").read_bytes()
    lines=[r.strip() for r in prog.decode().splitlines()]
    loops=[]
    for i,s in enumerate(lines):
        if "Inner Loop Header" not in s: continue
        label=s.split(":")[0]
        stop=lines.index("s_cbranch_scc1 "+label,i+1)
        ops=lines[i:stop]
        count=sum(x.startswith("v_mmac_i32_16x16x32_i8 ") for x in ops)
        assert count==32
        reg,=[m[1] for x in ops if (m:=re.fullmatch(r"s_cmpk_lt_u32 (s\d+), 0x780",x))]
        assert f"s_add_i32 {reg}, {reg}, 64" in ops and f"s_movk_i32 {reg}, 0xffc0" in lines[:i]
        loops.append(count)
    static=info["static"]["v_mmac_i32_16x16x32_i8"]
    assert loops==[32]*expected and static==2*sum(loops)
    assert sum(s.startswith("v_mmac_i32_16x16x32_i8 ") for s in lines)==static
    return dict(code=code_hash(raw),assembly=sha256(prog).hexdigest(),loop=loops,
                drain=static-sum(loops),static=static,dynamic_per_active_wave=31*sum(loops)+static-sum(loops))


def summarize(folder,op):
    src=folder/"ffn-peak-carry.json"
    d=json.loads(src.read_bytes())
    plan=json.loads((folder/"ffn-plan.json").read_bytes())
    orig=json.loads((op/"ffn-lab.json").read_bytes())
    assert plan["task"]=="lab" and plan["study"]["verified"]
    assert plan["study"]["source"]==d["study"] and plan["overlay"]==d["contracts"]
    assert plan["ref"]["source"]==d["ref"]==orig["ref"]
    assert d["verified"] and d["diagnostic"] and d["stage"] in ("M217","M218","M221","M234")
    assert all(d[k]==orig[k] for k in ("bus","index"))
    assert d["text"]["base"]==CONTROL and d["text"]["issue"]==TWO_SLOT
    for part,control in (("base","gate"),("down","down"),("encode","encode")):
        assert d["binaries"][part]==orig["binaries"]["p_top8"][control]
    assert d["binaries"]["issue"]==orig["binaries"]["p_issue"]["gate"]
    assert d["possible_panel_rows"]==65536*6
    assert [r["site"] for r in d["tests"]]==[0,60,120,191]
    real=d["stage"] in ("M218","M234")
    owner=d["stage"]=="M221"
    assert (real or owner)==bool(not d["oracle_only"])
    objects={}
    if owner:
        assert list(d["spec"])==["base","issue","all128","one","local","joint"]
        for k in ("all128","one","local","joint"):
            assert d["binaries"][k]["spills"]==0
            objects[k]=panels(folder,d["isa"][k],1 if k=="all128" else 6)
            assert objects[k]["code"]==d["text"][k]
    fields=("kept","replay_kept","memory_bytes")
    out=extract(src)
    out.update({k:d[k] for k in ("text","stage","spec","isa","oracle_only","possible_panel_rows")})
    out["control_checked"]=True
    if owner: out["owner_assembly"]=objects
    if d["stage"]=="M234":
        out["active_limits"]=d["active_limits"]
        assert set(d["active_limits"])=={"repair2","try2","try3"}
        for name,t in d["active_limits"].items():
            first=d["isa"][name]["limit"]["blocks_per_cu"]
            assert first==t["32768"]["blocks"]==(1 if name=="try2" else 2)
            assert t["36864"]==dict(blocks=1,waves=8)
        for name in ("repair","try","try_atomic"):
            assert d["spec"][name+"_32"][:2]==d["spec"][name+"_36"][:2]
            assert [d["spec"][name+"_"+s][-1] for s in ("32","36")]==[-32,-36]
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
