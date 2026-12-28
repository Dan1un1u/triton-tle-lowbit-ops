"""Audit every replay and bootstrap by paired prompt, stratified by task.

Input is the compressed, text-free natural.py log for each arm. Timing deltas
are reference minus candidate in milliseconds; quality deltas are candidate
minus reference in percentage points. Confidence limits are percentile limits
over matched request indices. These limits are conditional on this physical
card and run, not on other boards, sessions, or datasets.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from audit import read

HERE=Path(__file__).parent
TIMES=("prefill","decode","wall")
COLUMNS=(*TIMES,"EM","token_F1","field_hit")
SIZES={"stage":{"hotpot":192,"squad":96,"lookup":96},"reserve":{"squad":32,"lookup":96},
       "extended44":{"hotpot":320,"squad":416,"lookup":96}}


def stat(value,samples):
    scalar,lo,hi=[np.asarray(x) for x in (value,*np.quantile(samples,[.025,.975],axis=0))]
    return dict(mean=scalar.tolist(),lo=lo.tolist(),hi=hi.tolist())


def validate(path,section):
    if not __debug__:
        raise RuntimeError("requires Python assertions")
    h,r=read(path)
    cfg=h["options"]
    assert not any(k in h for k in ("repeat_input","step_audit","retrieval57","joint56")), "diagnostic only"
    assert h["count"]==len(r) and not h.get("paired") and not h.get("scan")
    assert all(not h.get(k) for k in ("layer_audit","dev_scan","three_way"))
    assert cfg["dtype"]=="bfloat16" and cfg["enable_chunked_prefill"]
    assert cfg["async_scheduling"] and cfg["tokenizer"]=="/models/float"
    assert cfg["compilation_config"]["cudagraph_capture_sizes"]==[1]
    dispatch=h["dispatch"]
    assert dispatch["graph_classes"]==["MUSAGraph"] and dispatch["rank"]==0
    if h["arm"]=="bf16":
        assert cfg["model"]=="/models/float" and cfg["attention_config"]["backend"]=="FLASH_ATTN"
        assert dispatch["attention_impls"]=={"FlashAttentionImpl":48}
        assert dispatch["quant_methods"].get("MusaUnquantizedFusedMoEMethod")==48
        assert all("pv" not in x["worker"] and "portable_coverage" not in x["worker"] for x in r)
    else:
        assert h["arm"]=="portable" and cfg["model"]=="/models/int8"
        assert cfg["attention_config"]["backend"]=="TRITON_ATTN"
        assert dispatch["attention_impls"]=={"TritonAttentionImpl":48}
        assert dispatch["quant_methods"].get("SharedW8A8Int8MoEMethod")==48
    assert [x["index"] for x in r]==list(range(len(r)))
    assert len({x["mode"]for x in r})==1
    ids=[x["input_hash"]for x in r]
    if section in SIZES:
        key={"reserve":"unseen32.txt","extended44":"extended44.txt"}.get(section,"request_ids.txt")
        assert (section=="extended44")==bool(h.get("extended44"))
        assert ids==(HERE/key).read_text().splitlines()
        assert (section=="reserve")==bool(h.get("unseen32"))
        assert len(set(ids))==len(ids)
        for row in r:
            # response_tokens is the scored prefix before EOS. The engine always
            # generates 128 tokens; audit.read checks 127 graph replays per row.
            assert row["correct"] in (0,1) and 0<=row["response_tokens"]<=128
            assert len(row["output_hash"])==64
            if row["domain"]=="lookup":
                assert row["fields"] in {j/8 for j in range(9)}
            else:
                assert 0<=row["token_f1"]<=1
        for k,n in SIZES[section].items():
            assert sum(x["domain"]==k for x in r)==n
    else:
        assert section=="trajectory" and len(set(ids))==1 and all(x["domain"]=="trajectory" for x in r)
    rec=dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
             mode=r[0]["mode"],arm=h["arm"],gpu=h["gpu"],count=len(r),warmup=h["warmup"],
             crossover=h.get("crossover"),vllm=h["vllm"],torch=h["torch"],triton=h["triton"])
    if "frozen_slot" in h:
        slot=h["frozen_slot"]
        assert slot in (0,1) and rec["mode"]==("candidate","frozen")[slot]
        assert [x["pair_position"]for x in r]==[(i+slot)%2 for i in range(len(r))]
        rec.update(frozen_slot=slot)
    if h["arm"]=="portable" and rec["mode"]!="frozen":
        assert rec["mode"] in ("candidate","matched","previous")
        proof=h["dispatch"]["previous" if rec["mode"]=="previous" else "pv"]
        w=r[0]["worker"]
        guard=proof["guard"]
        assert guard["elements"]==33554432 and 0<=guard["pytorch_l2"]<.01
        if h.get("fp16_only"):
            assert rec["mode"]=="matched" and h["matched_only"] and not h.get("adaptive")
            assert h["protected"]==[] and proof==dict(variant="fp16-only",builds=[],guard=guard)
        else:
            assert proof["elements"]==33554432 and 0<=proof["pytorch_l2"]<.01
            assert h["protected"]==[4,14,45] and h["adaptive"]
        pv=w["pv"]
        rec.update(fp8_hashes=pv["hashes"],fp16_hashes=pv["fp_hashes"],
                   writer=w.get("ingress",{}).get("sha256"),active_fp8=sum(map(len,pv["used"].values())),
                   active_fp16=sum(map(len,pv["fp_used"].values())),cpu_error=proof.get("pytorch_l2"),
                   guard_error=guard["pytorch_l2"],variant=proof["variant"],guard=guard["variant"])
        assert rec["active_fp8"]==(0 if rec["mode"]=="matched" else 135)
        assert rec["active_fp8"]+rec["active_fp16"]==192
    elif h.get("frozen_slot")==1:
        assert h["arm"]=="portable" and rec["mode"]=="frozen"
        for row in r:
            w=row["worker"]
            pv=w["pv"]
            assert not pv["active"] and not pv["used"] and not pv["fp_used"] and not pv["calibrations"]
            assert not w["ingress"]["calls"]
    else:
        assert rec["mode"]=="frozen" and "pv" not in h["dispatch"]
    return rec,r


def bootstrap(data,groups,reps,seed):
    # One row in the returned summary is a resample across every arm, including
    # the same question and gold response, without treating fields as IID.
    rng=np.random.default_rng(seed)
    blocks=[]
    for active in groups.values():
        x=data[active]
        draws=[]
        for start in range(0,reps,256):
            ids=rng.integers(0,len(x),(min(256,reps-start),len(x)))
            draws.append(x[ids].mean(1))
        blocks.append(np.concatenate(draws))
    return np.array(blocks)


def analyze(files,section="stage",reps=20000,seed=261227):
    meta=[]
    rows=[]
    names=list(files)
    assert len(names)>=2
    for k,file in files.items():
        header,r=validate(file,section)
        # User-facing names are also used as column titles. A swapped file
        # must not invert a comparison, even when input IDs and GPU match.
        role=k.lower()
        modes={"bf16":"frozen","frozen":"frozen","candidate":"candidate",
               "previous":"previous","budget":"candidate","r44":"previous",
               "matched":"matched","double":"previous"}
        if role in modes:
            assert header["mode"]==modes[role], (role,header["mode"])
            assert (role=="bf16")==(header["arm"]=="bf16"), role
            if role in ("budget","candidate"):
                assert all(("budget_limit" in x["worker"]["pv"])==(role=="budget") for x in r),role
        if rows:
            for a,b in zip(rows[0],r,strict=True):
                assert a["domain"]==b["domain"] and a["input_hash"]==b["input_hash"]
                # answer_sha hashes the decoded prediction in qa.py. Independent
                # outputs may differ, prompts and their pinned scoring file may not.
            assert all(meta[0][key]==header[key] for key in ("gpu","torch","vllm"))
            # BF16 runs the unmodified MUSA image. The frozen and research
            # W8A8 arms share its FlagTree overlay.
            assert all(m["triton"]==header["triton"] for m in meta if m["arm"]==header["arm"])
        meta.append(header)
        rows.append(r)
    groups={k:np.array([x["domain"]==k for x in rows[0]]) for k in
            (SIZES[section] if section in SIZES else ["trajectory"])}
    freq=np.array([v.sum() for v in groups.values()],float)
    n=int(freq.sum())
    weights=freq/n
    tab=np.array([[[1000*x[y+"_s"] for y in TIMES]+
                   [100*float(x.get(y,0)) for y in ("correct","token_f1","fields")] for x in r]
                  for r in rows]).transpose(1,0,2)
    assert np.isfinite(tab).all() and (tab[:,:,:3]>0).all()
    assert (tab[:,:,2]>=tab[:,:,0]+tab[:,:,1]-.1).all()
    scores=np.array([tab[ids].mean(0) for ids in groups.values()])
    boot=bootstrap(tab,groups,reps,seed)
    joint=np.average(scores,weights=weights,axis=0)
    resamp=np.average(boot,weights=weights,axis=0)
    result=dict(n=n,groups={k:int(v.sum()) for k,v in groups.items()},seed=seed,reps=reps,section=section,
                metadata=dict(zip(names,meta)),arms={},comparisons={})
    for i,name in enumerate(names):
        v=tab[:,i,:3]
        result["arms"][name]=dict(ms={t:stat(joint[i,j],resamp[:,i,j]) for j,t in enumerate(TIMES)},
                                  p50_ms=np.median(v,0).tolist(),p95_ms=np.quantile(v,.95,axis=0).tolist())
        for a in range(i):
            denom=joint[i,:3]
            speed=stat(joint[a,:3]/denom,resamp[:,a,:3]/resamp[:,i,:3])
            saved=stat(joint[a,:3]-denom,resamp[:,a,:3]-resamp[:,i,:3])
            pair=dict(speedup=speed,saved_ms=saved,wins=(tab[:,a,:3]>v).sum(0).tolist(),
                      same_tokens=sum(x["output_hash"]==y["output_hash"]for x,y in zip(rows[a],rows[i])))
            if n%64==0:
                pair["shard_speedup"]=(tab[:,a,2].reshape(-1,64).mean(1)/v[:,2].reshape(-1,64).mean(1)).tolist()
            result["comparisons"][name+" vs "+names[a]]=pair
    if section!="trajectory":
        metrics={}
        for j,domain in enumerate(groups):
            for c in (3,5 if domain=="lookup" else 4):
                metrics[domain+"_"+COLUMNS[c]]=(scores[j,:,c],boot[j,:,:,c])
        metrics["domain_macro_EM"]=(scores[:,:,3].mean(0),boot[:,:,:,3].mean(0))
        for metric,(value,draw) in metrics.items():
            for i,name in enumerate(names):
                result["arms"][name].setdefault("quality",{})[metric]=stat(value[i],draw[:,i])
                for a in range(i):
                    d=result["comparisons"][name+" vs "+names[a]]
                    d.setdefault("quality_delta_pp",{})[metric]=stat(value[i]-value[a],draw[:,i]-draw[:,a])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("arms",nargs="+",help="label=path, reference(s) first")
    p.add_argument("--section",choices=("stage","reserve","extended44","trajectory"),default="stage")
    p.add_argument("--reps",type=int,default=20000)
    a=p.parse_args()
    z=analyze({k:Path(v) for k,v in (p.split("=",1)for p in a.arms)},a.section,a.reps)
    for key,v in z["arms"].items():
        print(key,"mean ms",*(round(t["mean"],3) for t in v["ms"].values()))
    for key,v in z["comparisons"].items():
        print(key,"wall",*[round(v["speedup"][op][-1],5)for op in ("mean","lo","hi")])
    a.output.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n")
