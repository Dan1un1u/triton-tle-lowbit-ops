"""BW1000 traffic model. Never sum cache requests, HBM transfers and LDS instructions."""
import argparse
import json
from pathlib import Path
import statistics as st

R,D,H,E,M=65536,2048,768,128,8192
MIB=1024**2


def tensor(node,empty=0):
    """One logical pass on payloads. No indices duplicated per hidden feature."""
    active=E-empty
    return {
      "router": (M*D*2+D*E*2,M*E*2),
      "topk": (M*E*2,R*(4+4)),
      "sort_keys": (R*4,R*8),
      "gather_keys": (R*12,R*4),
      "inverse": (R*8,R*4),
      "gate": (M*D+active*D*2*H+M*4+active*2*H*4+R*8,R*H*2),
      "encode": (R*H*2,R*H+R*4),
      "down": (R*H+active*H*D+R*4+active*D*4,R*D*2),
      "mix": (R*D*2+R*8,M*D*2),
    }[node]


def site(rec):
    """Useful work, not peak utilization. TOPS counts two operations per MAC."""
    load=rec["load"]["128"]
    tile=load["rows"]//128
    r=dict(site=rec["site"],active_row_tiles=tile,util=load["util"],work={})
    if "tensors" in rec:
        shapes=rec["tensors"]
        r["router_bytes"]={k:shapes[k]["logical_bytes"] for k in ("gate_input","router_w","logits","weights","ids")}
    if "alloc_bytes" in rec:
        r["incremental_allocations"]=rec["alloc_bytes"]
    for name,part,ops in (("gate","gate_swiglu",4*R*D*H),("down","down",2*R*D*H),
                          ("encode","encode",0),("mix","mix",0)):
        t=rec["parts"]["median_us"][part]
        x,y=tensor(name,load["empty"])
        row=r["work"][name]=dict(median_us=t,logical_read_MiB=x/MIB,
                    logical_write_MiB=y/MIB,logical_GBs=(x+y)/t/1000)
        if ops:
            n=2*H if name=="gate" else D
            k=D if name=="gate" else H
            row.update(GOP=ops/1e9,useful_TOPs=ops/t/1e6,
                       padded_TOPs=ops/t/1e6/load["util"],blocks=tile*(n//128),
                       tile_int8_operand_MiB=2*tile*n*k/MIB)
    return r


def machine(profile):
    assert profile["complete"]
    data={}
    for group,items in profile["metrics"].items():
        for key,rows in items.items():
            v=data.setdefault(key,{})
            for f in rows[0]:
                x=st.median(r[f] for r in rows)
                if f=="SQ_WAVES" and f in v: assert v[f]==x
                v[f]=x
    ref=data["copy128"]
    factor={k:ref[k]/128 for k in ("FetchSize","WriteSize")}
    out=dict(copy_128MiB=ref,raw_per_MiB=factor,kernels={})
    # FetchSize/WriteSize from the pinned DTK metric file are normally KiB.
    # The copy diagnoses the scale, it is not used to renormalize counters.
    for row in profile["kernels"]:
        k=row["name"]
        z=data[k]
        obs=out["kernels"][k]=dict(reported=row["reported"],waves=z["SQ_WAVES"])
        assert obs["waves"]==row["grid"]*row["threads"]//64
        for f,g in (("FetchSize","read"),("WriteSize","write")):
            obs[g+"_raw"]=z[f]
            if 0.85*1024<factor[f]<1.15*1024:
                obs[g+"_MiB"]=z[f]/1024
        obs["tcc_hit_fraction"]=z["TCC_HIT_sum"]/max(z["TCC_HIT_sum"]+z["TCC_MISS_sum"],1)
        obs["per_wave"]={f:v/z["SQ_WAVES"] for f,v in z.items() if f.startswith("SQ_") and f!="SQ_WAVES"}
    return out


def facts(lab,profile=None,trace=None):
    assert lab["verified"] and lab["arms"][0]=="s296" and len(lab["tests"])==4
    out=dict(study=lab["study"],index=lab["index"],bus=lab["bus"],device=lab["device"],
             reference=lab["reference"],model_load=lab["model_load"],sites=[site(v) for v in lab["tests"]])
    for k,v in lab["reference"].items():
        entry=lab["isa"][v["sha256"]]
        out.setdefault("resources",{})[k]=dict(vgpr=v["vgprs"],spills=v["spills"],waves=entry["waves"],
                    lds=entry["lds"],limit=entry["limit"],scratch=entry["scratch"],
                    mmac={op:n for op,n in entry["static"].items() if "mmac" in op or "mfma" in op})
    if profile:
        assert (lab["bus"],lab["index"])==(profile["bus"],profile["index"])
        assert all(i["code"]==lab["reference"][i["name"]] for i in profile["kernels"]
                   if i["name"] in lab["reference"])
        obs=out["counters"]=machine(profile)
        row,=[x for x in out["sites"] if x["site"]==profile["case"]]
        for k,j in row["work"].items():
            metric=obs["kernels"][k]
            if all(g+"_MiB" in metric for g in ("read","write")):
                metric["estimated_GBs"]=sum(metric[g+"_MiB"] for g in ("read","write"))*MIB/j["median_us"]/1000
    if trace:
        assert trace["gate"]==lab["reference"]["gate"]
        out["prefill_ms"]={k:v["ms"] for k,v in trace["prefill"].items()}
        out["decode"]={k:dict(v) for k,v in trace["decode"].items()}
        for k,sz in (("topk_gate",8*D*2*H),("tail",8*H*D)):
            d=out["decode"][k]
            d.update(matrix_GOP=2*sz/1e9,weight_MiB=sz/MIB,
                     useful_TOPs=2*sz/d["us_per_call"]/1e6,min_weight_GBs=sz/d["us_per_call"]/1000)
    return out


def ceiling(info,row):
    """Bound concurrent waves by the installed code and by this launch's size.

    The driver limit is per CU. A partly filled grid gives a smaller device
    average bound. Neither number is an achieved, time-weighted occupancy.
    """
    assert info["threads"]==row["threads"] and info["threads"]%64==0
    assert info["groups"]==row["grid"] and info["groups"]>0
    assert info["lds"]==row.get("lds",0)   # only dynamic bytes for occupancy
    assert info["waves_per_cu"]==info["blocks_per_cu"]*(info["threads"]//64)>0
    assert info["symbol"] and len(info["program"])==64
    grid=info["groups"]*(info["threads"]//64)
    return dict(info,grid_waves=grid)


def bind_hip(projection,elf):
    """Reconcile profiler shapes, dynamic LDS and the exact linked HIP images."""
    if not any("ceiling" in x for x in projection.values()):return
    for key,lib,num in (("productgate","ffn_product","13"),("producttail","ffn_tail","164")):
        node=projection[key]
        cap=node["ceiling"]
        binary=elf["binary"][lib]
        item=binary["entries"][num]
        assert cap["program"]==binary["device_elf"] and cap["symbol"]==item["symbol"]
        assert cap["lds"]==0 and node["waves"]==cap["grid_waves"]
        assert node["reported"]["lds"]==item["resources"]["group_segment_fixed_size"]


def candidates(lab,profile):
    """Counter replay for exact projection variants. Use separate uninstrumented times."""
    assert lab["verified"] and profile["complete"]
    assert all(lab[k]==profile[k] for k in ("study","index","bus"))
    case,=[row for row in lab["tests"] if row["site"]==profile["case"]]
    obs=machine(profile)
    obs.update(case=case["site"],study=lab["study"],index=lab["index"])
    for row in profile["kernels"]:
        name=row["name"]
        if name=="copy128": continue
        op,_,arm=name.partition("_")
        assert lab["binaries"][arm or "s296"][op]==row["code"]
        j=obs["kernels"][name]
        if name in profile.get("ceilings",{}):
            cap=ceiling(profile["ceilings"][name],row)
            assert cap["program"]==row["code"]["sha256"] and cap["symbol"]==row["symbol"]
            assert cap["grid_waves"]==j["waves"]
            j["ceiling"]=cap
        us=case["parts"]["median_us"]["gate_swiglu" if name=="gate" else name]
        j.update(us=us,GBs=(j["read_MiB"]+j["write_MiB"])*MIB/us/1000,
                 sha256=row["code"]["sha256"])
        if op in ("gate","down"):
            j.update(useful_TOPs=R*H*D*(4 if op=="gate" else 2)/us/1e6)
    return obs


def projection_launches(op,profile):
    """Match the actual payload and allocation, not just the compiled bytes.

    A HIP function can be submitted with several dynamic LDS limits. The
    ELF digest, symbol, and even unmodified grid are insufficient to tell
    them apart. This audit binds the raw PMC replay to the uninstrumented
    operator proof without using the instrumented duration as a speed.
    """
    from ffn_budget import expected
    assert profile["study"]==op["study"] and profile["index"]==op["fixture"]
    assert str(profile["case"]) in op["site_checks"]
    policy=op.get("wave_budget",expected("stock"))
    assert policy==expected(policy["policy"])
    req=policy["roles"]["encode"]
    assert req["program"]==op["binaries"]["p_duet"]["encode"]
    sizes={"gate":(639*12,256,16384),"encode":(4096,256,64),"down":(639*16,512,32768),
           "gate_p_duet":(639*6,512,op["gate_issue"]["lds"]),
           "encode_p_duet":(4096,256,req["dynamic_lds"]),
           "down_p_duet":(639*8,512,op["down_issue"]["lds"])}
    result={}
    for name,(grid,threads,shared) in sizes.items():
        stage,_,suffix=name.partition("_")
        image=op["binaries"][suffix or "s296"][stage]
        k=profile["kernels"][name]
        cap=k["ceiling"]
        assert k["sha256"]==cap["program"]==image["sha256"]
        assert (cap["groups"],cap["threads"],cap["lds"])==(grid,threads,shared)
        assert k["waves"]==cap["grid_waves"]==grid*(threads//64)
        assert cap["waves_per_cu"]==cap["blocks_per_cu"]*(threads//64)>0
        if name=="encode_p_duet":
            assert all(cap[t]==req[t] for t in ("blocks_per_cu","waves_per_cu"))
        result[name]=(shared,cap["waves_per_cu"])
    return result


def decode_shapes(rows):
    """Each timed arm must match the actual payload replayed through DTK."""
    packed=rows.get("packed_mode")
    modes={"gate":7,"tail":31,"newgate":10,"newtail":18}
    if packed:
        assert 60<=packed<80 and 60+(packed-60)%4==rows["layout"]
        modes["packedtail"]=packed
    if rows.get("product_mode"):
        assert packed==64 and rows["product_gate"]==13 and rows["product_mode"]==164
        assert rows["poison_checks"]==12
        modes.update(productgate=13,producttail=164)
    assert set(rows["timing"]["us_per_layer"])==set(modes)
    cover={(key,k,layer) for key,k in modes.items() for layer in (0,12,24,47)}
    assert len(rows["kernels"])==len(cover)
    assert {(a["part"],a["mode"],a["layer"]) for a in rows["kernels"]}==cover


def decode_metrics(rows,cal):
    """Four disjoint real expert sets per pass. Keep graph timing separate."""
    assert rows["complete"] and rows["bus"]==cal["bus"] and rows["index"]==cal["index"]
    packed=rows.get("packed_mode")
    decode_shapes(rows)
    assert rows["repeats"]>=4
    baseline=machine(cal)
    assert all(0.85*1024<f<1.15*1024 for f in baseline["raw_per_MiB"].values())
    blend={}
    for k,counters in rows["metrics"].items():
        assert "copy128" not in counters
        blend[k]=dict(counters,copy128=cal["metrics"][k]["copy128"])
    q=machine(dict(rows,metrics=blend))
    report=dict(study=rows["study"],bus=rows["bus"],index=rows["index"],step=rows["step"],
                compiled=rows["binaries"],runs=rows["repeats"],calibration=cal["study"],
                per_layer=q["kernels"],projection={})
    if packed: report.update(packed_mode=packed,layout=rows["layout"])
    if rows.get("product_mode"):
        report.update({k:rows[k] for k in ("product_mode","product_gate","poison_checks")})
    for key,t in rows["timing"]["us_per_layer"].items():
        body=[i for i in rows["kernels"] if i["part"]==key]
        assert len(body)==4 and {item["layer"] for item in body}=={0,12,24,47}
        assert all(row["reported"]==body[0]["reported"] for row in body)
        points=[q["kernels"][row["name"]] for row in body]
        rd,wr=[st.fmean(p[k+"_MiB"] for p in points) for k in ("read","write")]
        mat=8*D*H*(2 if key.endswith("gate") else 1)
        report["projection"][key]=dict(
            us=t,weight_MiB=mat/MIB,reported=body[0]["reported"],read_MiB=rd,write_MiB=wr,
            effective_GBs=(rd+wr)*MIB/t/1000,useful_TOPs=mat*2/t/1e6,
            waves=points[0]["waves"],
            per_wave={n:st.fmean(a["per_wave"][n] for a in points) for n in points[0]["per_wave"]})
        if key in rows.get("ceilings",{}):
            cap=ceiling(rows["ceilings"][key],body[0])
            for row in body:
                assert row["symbol"] in cap["symbol"] and cap==ceiling(rows["ceilings"][key],row)
            report["projection"][key]["ceiling"]=cap
    return report


def read(path):
    return json.loads(path.read_bytes()) if path else None


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("lab",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--profile",type=Path)
    parser.add_argument("--trace",type=Path)
    kind=parser.add_mutually_exclusive_group()
    kind.add_argument("--candidates",action="store_true")
    kind.add_argument("--decode",action="store_true")
    a=parser.parse_args()
    if a.decode:
        assert a.profile and not a.trace
        data=decode_metrics(read(a.lab),read(a.profile))
    elif a.candidates:
        assert a.profile and not a.trace
        data=candidates(read(a.lab),read(a.profile))
    else:
        data=facts(read(a.lab),read(a.profile),read(a.trace))
    with a.out.open("x") as f: f.write(json.dumps(data,allow_nan=False)+"\n")
