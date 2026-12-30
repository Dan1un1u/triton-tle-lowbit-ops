"""Reduce private runs on the host. Keep the raw combined report and its digest intact."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"bw1000_pv"))
import next_stage as stage
from promotion import recipe, REVS
from ffn_recipe import arm_proof,routing,packet,descriptor

T=stage.TIMES


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixed_receipt(raw,src):
    """All the production paths still present in a fixed-input S296 run."""
    assert raw["complete"] and not raw["natural"]
    assert raw["binary"]=="741bee7b8affb4a624b9a06182369ccb2fe346d814175fac6506693b58572236"
    assert raw["graph_mode"]==stage.GRAPH and raw["dispatch"]["visible_devices"]==1
    assert (raw["input_tokens"],raw["output_tokens"],raw["chunk"])==(32768,128,8192)
    assert all(raw["options"][k]==v for k,v in stage.CHECKS.items())
    for row in raw["warmup"]+raw["samples"]:
        a=row["audit"]
        assert a["graph_replays"]==127 and a["frozen_output_steps"]==128
        assert [n for n in a["scheduled_items"] if n]==[8192]*4+[1]*127
        assert a["pv"]["effective"]==raw["refinement"]["counts"]
        assert a["pv"]["calls"]==192 and a["expert_next"]["calls"]=={"pack4_kn":192}
        recipe(dict(raw,**a),"s296")
    rows=raw["samples"]
    a=rows[0]["audit"]
    return dict(source=sha(src),PV=raw["binary"],mix=a["mixer"]["code"],
                gate=a["expert_next"]["code"],refinement=raw["refinement"]["counts"],
                bus=raw["dispatch"]["pci_bus_id"],replays=127,
                runtime={k:a[k] for k in ("producer","decode_pages","decode_mv",
                                         "hidden_qkv","norm_router","wave_tail")},
                trials=len(rows),median={k:st.median(x[k] for x in rows) for k in T})


def check_graphs(raw,plan):
    """Validate both full captures before accepting any replay selection."""
    mode=plan.get("decode_pair")
    solo=plan.get("standalone",False)
    count=plan.get("pool_pairs",1)
    assert count in (1,4)
    if count!=1:
        assert not solo and len(raw["arms"])==2 and mode
        assert plan["task"]=="fixed" and not plan.get("candidate_first")
    if not mode:
        assert "ffn_graphs" not in raw and not solo
        return
    x=raw["ffn_graphs"]
    from ffn_recipe import physical
    packed=plan.get("packed_decode")
    layout=physical(raw["arms"],packed)
    if layout:
        bank=x["packing"]
        assert bank["layers"]==48 and bank["mode"]==layout and bank["bytes"]==9*1024**3
        assert bank["panel"]==[(16,32,128,2048)[layout-60],64] and bank["repack_and_check_s"]>0
    else:
        assert "packing" not in x
    if packed:
        q=plan["decode_checked"]["compact"]
        assert q["sha256"]==x["shared_dw"] and q["mode"]==packed
        assert q["layers_steps"]==508 and q["checks"]==[0]*4 and q["chain_mismatch"]==0
    else:
        assert "shared_dw" not in x
    if plan.get("release_row_control"):
        assert solo and packed
        if plan["task"]=="fixed":
            assert plan["verify_projection"] and not raw["natural"]
        else:
            assert plan["task"]=="natural" and raw["natural"] and plan["audit_dev"]
            assert not plan.get("panel")
            if plan.get("primary_replica"):
                assert plan["pack_per_layer"] and len(raw["samples"])==plan["primary_replica"]["count"]==384
            else:
                assert 3<=len(raw["samples"])<384
        single=raw["single_copy"]
        assert single["copies"]==1 and single["mode"]==layout
        if plan.get("pack_per_layer"):
            assert single["per_layer"] and bank["per_layer"] and bank["pointers_unchanged"]
            assert single["bytes_released"]==bank["extra_allocated"]==0
            assert single["allow_recover_in_timing"] is False
            assert single["untimed_controls"]["prefill"]==single["per_layer_reads"]*48>=192
            assert bank["largest_live_scratch"]==384*1024**2
        else:
            assert single["bytes_released"]==9*1024**3 and not bank.get("per_layer")
            assert single["allocated_before"]-single["allocated_after"]==single["bytes_released"]
    else:
        assert "single_copy" not in raw
    body={k:v for k,v in x.items() if k!="id"}
    assert x["id"]==hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
    assert x["mode"]==mode and x.get("standalone",False)==solo
    if plan.get("mirror_product"):
        assert not solo and count==1 and mode=="rgt" and x["distinct_pool"]
        from ffn_product_link import capture_slots
        order=capture_slots(plan.get("prior_first",False))
        assert x["capture_slots"]==order and [u["slot"] for u in x["replicas"]]==order[1:]
        assert x["prior_control"]==plan["mirror_product"]["report"]
    elif count>1:
        assert x["capture_slots"]==[0,1,3,2,4,5,7,6]
        assert x["distinct_pool"] and x["pairs"]==count
        assert [r["slot"] for r in x["replicas"]]==x["capture_slots"][1:]
        for r in x["replicas"]:
            assert r["counters"]==x["counters"]
            if mode!="duplicate" and r["slot"]%2:
                assert r["counts"]==x["counts"] and r["overrides"]==x["overrides"]
            else:
                assert set(r)=={"counters","slot"}
    elif solo:
        assert not plan.get("candidate_first") and mode!="duplicate"
        assert x["capture_slots"]==[1] and not x["distinct_pool"] and "second_counters" not in x
        assert x["extra_reserved"]==x["extra_capture_seconds"]==0
        assert len(raw["arms"])==1 and "s296" not in raw["arms"]
    else:
        # Earlier receipts always captured slot zero first.
        want=[1,0] if plan.get("candidate_first") else [0,1]
        assert x["distinct_pool"] and x.get("capture_slots",[0,1])==want
        assert x["counters"]==x["second_counters"]
    for k in ("rank.count","tail.calls","pages.count","route.count","qkv.graph","o.captured","panel.captures"):
        assert x["counters"][k]==48
    if mode!="duplicate":
        d=plan["decode_checked"]
        assert d["checks"][mode]==[0]*12 and d["sha256"]==x["decode_validation"]
        assert x["counts"]==dict.fromkeys(mode,48)
        expected={}
        if "r" in mode:
            expected["norm_router"]=dict(symbol="_route_norm_m28",binary=d["routers"]["early_finite"])
        if "g" in mode:
            if packed in (160,164,168):
                from ffn_product_link import gate_record
                assert x["product_links"]==48 and d["compact"]["library"]==plan["proof"]["libraries"]["ffn_product"]
                expected["gate"]=gate_record(d["compact"])
            else:
                expected["gate"]=dict(symbol="selected_mv",layout=87,kernel_mode=10,
                                      library=d["libraries"]["ffn_rank"])
        if "t" in mode:
            expected["tail"]=dict(symbol="tail16",mode=packed or 18,tree=2,library=d["libraries"]["ffn_tail"])
        assert x["overrides"]==raw["decode_graph_override"]==expected
        if plan.get("mirror_product"):
            lib=plan["mirror_product"]["libraries"]
            prior=dict(expected,gate=dict(symbol="selected_mv",layout=87,kernel_mode=10,library=lib["ffn_rank"]),
                        tail=dict(symbol="tail16",mode=64,tree=2,library=lib["ffn_tail"]))
            for u in x["replicas"]:
                original=u["slot"] in (2,3)
                assert u["counters"]==x["counters"] and u["counts"]==x["counts"]
                assert u["overrides"]==(prior if original else expected)
                assert u["product_links"]==(0 if original else 48)
    for r in raw["warmup"]+raw["samples"]:
        i=1 if solo else r["pair"]%2 if len(raw["arms"])==1 else int(r["arm"]!="s296")
        i+=2*((r["pair"]//2)%count)
        assert r["audit"]["ffn_graph"]==dict(slot=i,mode=mode,proof=x["id"])


def split(src):
    """Check the paired design before separating requests for the S296 validators."""
    parent=src.parent
    raw=read(src)
    assert raw["complete"] and raw["arm"]=="ffn"
    plan=read(parent/"ffn-plan.json")
    assert not (raw.get("timing_ineligible") or plan.get("value_audit") or plan.get("device_crossover"))
    if plan.get("issue_serving"):
        from issue_receipt import verify_loaded
        verify_loaded(parent,plan)
    check_graphs(raw,plan)
    if "ffn_driver.py" in plan["overlay"]:
        assert read(parent/"ffn-receipt.json")==dict(sha256=sha(src),complete=True)
    arms=raw["arms"]
    assert ("projection_audit" in raw)==plan.get("verify_projection",False)
    if plan.get("verify_projection"):
        x=raw["projection_audit"]
        assert x["arm"]==arms[-1] and x["calls"]==192
        assert x["binaries"]==plan["proof"]["binaries"][x["arm"]]
        ref=plan["proof"]["binaries"]["s296"]
        from ffn_encoder_live import require_audit
        require_audit(x,ref)
        from ffn_budget import require
        require(plan["proof"],x)
    cross=any(k.endswith("+cross") for k in arms)
    if cross:
        norm=plan["proof"]["norm"]["rowparity"]
        assert raw["ffn_norm_proof"]==dict(mode="shadow",verified=True,calls=188,final=4,
                                           code=norm,changes=[0,0,0])
    else:
        assert "ffn_norm_proof" not in raw
    assert plan["ref"]["source"]==REVS["s296"] and plan["arms"]==arms
    if plan.get("standalone"):
        assert not plan.get("panel") and len(arms)==1 and arms[0]!="s296"
    elif len(arms)==3:
        assert not raw["natural"] and plan["task"]=="fixed" and arms[0]=="s296"
        assert len(set(arms))==3 and all(k.endswith("+cross") for k in arms[1:])
        assert plan["rounds"]>=4 and plan["rounds"]%2==0 and len(raw["samples"])==3*plan["rounds"]
    else: assert [*arms][:1]==["s296"] and len(arms)<=2
    assert raw["ffn_proof"]==plan.get("proof")
    assert ("development_projections" in raw)==bool(plan.get("audit_dev"))
    if plan.get("audit_dev"):
        assert raw["natural"] and not plan.get("panel")
        refs=raw["development_projections"]
        assert set(refs)=={"squad","lookup","hotpot"}
        candidate=arms[-1]
        for domain,case in refs.items():
            checked=case["proof"]
            assert checked["arm"]==candidate and checked["calls"]==192 and case["replays"]==127
            assert checked["binaries"]==raw["ffn_proof"]["binaries"][candidate]
            assert checked["verified"]["launches"]==192 and checked["verified"]["untimed"]
            assert checked["verified"]["bit_differences"]==0 and checked["load"]["overall"]["sites"]==192
            row,=[q for q in raw["samples"] if q["arm"]==candidate and q["input_hash"]==case["input_hash"]]
            assert row["output_hash"]==case["output_hash"] and row["domain"]==domain
    assert all(sha(parent/name)==value for name,value in plan["overlay"].items())
    if "proof" in plan:
        for name,h in plan["proof"]["libraries"].items():
            assert sha(parent/(name+".so"))==h
    assert raw["order"]==("standalone" if plan.get("standalone") else "alternating")
    assert len(raw["samples"])%len(arms)==0
    size=len(raw["samples"])//len(arms)
    pools=plan.get("pool_pairs",1)
    if pools>1: assert size==plan["rounds"] and size>=4*pools and size%(2*pools)==0
    assert len(raw["warmup"])==len(arms)*2*pools and size>0
    pairs=raw["warmup"]+raw["samples"]
    assert all(raw["options"][k]==v for k,v in stage.CHECKS.items())
    assert raw["binary"]=="741bee7b8affb4a624b9a06182369ccb2fe346d814175fac6506693b58572236"
    fields=["input_hash","shard","index","domain"] if raw["natural"] else []
    for i in range(-2*pools,size):
        j=(i+2*pools)*len(arms)
        group=pairs[j:j+len(arms)]
        assert [r["arm"] for r in group]==(arms[::-1] if i%2 else arms)
        if i>=0: assert all(len({r[k] for r in group})==1 for k in fields)
        for row in group:
            a=row["audit"]
            verify=dict(raw,**a)
            if cross:
                active=row["arm"].endswith("+cross")
                assert verify.pop("mix_norm")==dict(mode="rowparity" if active else "split",
                        calls=188 if active else 0,final=4 if active else 0,code=norm,verified=True)
                assert a["mixer"]["calls"]==(4 if active else 192)
            recipe(verify,"s296")
            if "ffn_driver.py" in plan["overlay"] and "proof" in plan:
                from system_study import hit_proof
                bound=arm_proof(row["arm"],raw["expert_proof"],plan)
                hit_proof(a,raw["dataflow"],bound)
            assert row["pair"]==i and a["graph_replays"]==127
            assert [v for v in a["scheduled_items"] if v]==[8192]*4+[1]*127
            assert a["pv"]["calls"]==192 and a["pv"]["effective"]==raw["refinement"]["counts"]
            assert a["frozen_output_steps"]==(0 if raw["natural"] else 128)
            if row["arm"]=="s296":
                assert "ffn" not in row
                continue
            h=row["ffn"]
            if "proof" in plan:
                from ffn_budget import require
                require(plan["proof"],h)
            assert h["calls"]==192 and h["arm"]==row["arm"]
            from ffn_recipe import PITCH,DW
            key=row["arm"].removesuffix("+cross")
            if key in ("p_top8","p_issue","p_duet"):
                assert h["selection"]==dict(variant=8,calls=192,checked=0,
                                          sha256=plan["proof"]["libraries"]["ffn_top8"])
            else: assert "selection" not in h
            if key in DW: assert h["down_panel"]==dict(calls=192,mode=DW[key])
            else: assert "down_panel" not in h
            assert h.get("single_copy",False)==plan.get("release_row_control",False)
            if key in PITCH:
                assert h["pitch"]=={"calls":192,"stride":PITCH[key]} and "rms" in h["binaries"]
            assert h["binaries"]==plan["proof"]["binaries"][row["arm"]]
            assert ("descriptor" in h)==packet(row["arm"].removesuffix("+cross"))
            if "descriptor" in h: assert h["descriptor"]==descriptor(row["arm"].removesuffix("+cross"))
            if routing(row["arm"].removesuffix("+cross")) in ("bucket","bucket_maps"):
                assert h["route_sha256"]==plan["proof"]["libraries"]["ffn_route"]
            if "route_sha256" in h: assert h["route_sha256"]==plan["proof"]["libraries"]["ffn_route"]
    result={}
    for name in arms:
        # The arm field below refers to the PV algorithm in next_stage. Its FFN
        # choice is always stored separately, along with the original source SHA.
        r=dict(raw,arm="pv",moe=name,median=raw["median"][name])
        if "ffn_driver.py" in plan["overlay"] and "proof" in plan:
            r["expert_proof"]=arm_proof(name,raw["expert_proof"],plan)
        if name.endswith("+cross"):
            r["mix_reference"]=raw["ffn_norm_proof"]
        for k in ("samples","warmup"):
            r[k]=[i for i in raw[k] if i["arm"]==name]
            if cross and not name.endswith("+cross"):
                # The observer's split-mode receipt was checked above. Its mere
                # presence would imply active fusion to the archived PV verifier.
                for item in r[k]:
                    assert item["audit"].pop("mix_norm")["mode"]=="split"
        assert all(r["median"][t]==st.median(v[t] for v in r["samples"]) for t in T)
        result[name]=r
    return result,plan


def screen(src):
    runs,plan=split(src)
    base=next(iter(runs.values())) if plan.get("standalone") else runs["s296"]
    out=dict(source=sha(src),commit=plan["study"]["source"],proof=plan.get("proof",{}).get("sha256"),
             bus=base["dispatch"]["pci_bus_id"],n=len(base["samples"]),graph_replays=127,
             natural=base["natural"],summary={},comparisons={})
    h="output_hash" if base["natural"] else "output_token_sha256"
    if "projection_audit" in base: out["projection_audit"]=base["projection_audit"]
    if "ffn_graphs" in base: out["decode_capture"]=base["ffn_graphs"]
    if "single_copy" in base: out["single_copy"]=base["single_copy"]
    if plan.get("standalone"): out["standalone"]=True
    if "development_projections" in base:
        out["development_projections"]={key:entry["proof"] for key,entry in base["development_projections"].items()}
    for arm,r in runs.items():
        vals=r["samples"]
        a=out["summary"][arm]=dict(median=r["median"],mean={k:st.fmean(v[k] for v in vals) for k in T})
        if r["natural"]: a["hits"]=sum(v["score"]["correct"] for v in vals)
        if arm=="s296" or plan.get("standalone"): continue
        pairs=list(zip(base["samples"],vals))
        v=out["comparisons"][arm]=dict(identical_sequences=sum(a[h]==b[h] for a,b in pairs))
        pools=plan.get("pool_pairs",1)
        if pools>1:
            out["pool_sensitivity"]=[]
            for i in range(pools):
                chosen=[p for p in pairs if p[0]["pair"]//2%pools==i]
                means={a:{t:st.fmean(1000*p[j][t] for p in chosen) for t in T}
                       for j,a in enumerate(("s296",arm))}
                out["pool_sensitivity"].append(dict(pair=i,measured=len(chosen),
                    first_captured=arm if i%2 else "s296",means_ms=means,
                    saved_ms={t:means["s296"][t]-means[arm][t] for t in T}))
        for t in T:
            delta=[(a[t]-b[t])*1000 for a,b in pairs]
            v[t]=dict(mean_saved_ms=st.fmean(delta),median_saved_ms=st.median(delta),
                      wins=sum(x>0 for x in delta),pairs_ms=delta,
                      order_means_ms=[st.fmean(delta[i::2]) for i in (0,1) if delta[i::2]])
    return out


def panel(src,bf16,native,dest):
    assert not dest.exists()
    runs,plan=split(src)
    assert len(runs)==2 and len(runs["s296"]["samples"])==384
    arms={"bf16":stage.extract(bf16),"native":stage.extract(native)}
    for name,r in runs.items():
        one=stage.checked_arm(src,r)
        one["config"].update(moe=name,study=plan["study"]["source"],proof=plan["proof"]["sha256"])
        if name.endswith("+cross"):
            from system_study import mix_stamp
            mix_stamp(r,one["config"])
            recipe({k:v for k,v in one["config"].items() if k not in ("mix_reference","mix_norm")},"s296")
        else:
            recipe(one["config"],"s296")
        arms[name]=one
    res=stage.comparison(arms)
    assert res["n"]==384
    name=list(arms)[-1]
    rows=arms[name]["rows"]
    old=arms["s296"]["rows"]
    res["same_sequences"]=sum(a["response"]==b["response"] for a,b in zip(rows,old))
    res["shards_ms"]=[st.fmean((a["wall_s"]-b["wall_s"])*1000 for a,b in zip(old,rows)
                               if a["shard"]==s) for s in range(6)]
    speed=res["pairs"][name+"_vs_s296"]["speed"]["wall_s"]
    score=lambda ref:res["pairs"][name+"_vs_"+ref]["tasks"]["all"]
    res["engineering"]=dict(positive_paired=speed["saved_ci95_ms"][0]>0,
            positive_shards=min(res["shards_ms"])>0,
            native=score("native")["delta"]>=-.03 and score("native")["ci95"][1]>=0,
            s296=score("s296")["delta"]>=-.01 and score("s296")["ci95"][1]>=0,
            target=res["pairs"][name+"_vs_bf16"]["speed"]["wall_s"]["ratio"]>=2.1)
    dest.mkdir()
    for key,arm in arms.items():
        save(dest/(key+".json"),arm)
    save(dest/"screen.json",screen(src))
    save(dest/"summary.json",res)
    save(dest/"manifest.json",dict(study=plan["study"]["source"],case_set=arms["s296"]["config"]["case_set"],
        files={p.name:sha(p) for p in sorted(dest.glob("*.json"))}))


def save(path,x):
    with path.open("x") as fp: fp.write(json.dumps(x,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("src",type=Path,help="Group output directory")
    parser.add_argument("dest",type=Path)
    parser.add_argument("--reference",action="store_true")
    parser.add_argument("--panel",nargs=2,metavar=("BF16","NATIVE"),type=Path)
    a=parser.parse_args()
    f=a.src/"requests.json"
    if a.panel:
        panel(f,*(i/"requests.json" for i in a.panel),a.dest)
    elif a.reference:
        save(a.dest,fixed_receipt(read(f),f))
    else:
        save(a.dest,screen(f))
