"""CPU reference on the *complete* captured tensors of long-context layers.

Run outside timings. One worker writes one output file. A partial result is
never accepted as a stack result by merge. A run may be resumed using the
same capture directory and identical policy, never with new replay tensors.
"""
import argparse
import json
import hashlib
from pathlib import Path


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def coverage(frame,idx):
    """Count executed valid integer pairs before and after each guarded row."""
    import pv_features as cfg
    ctx=frame["k"].shape[1]
    assert ctx==8192*(1+idx//48)
    repaired=set()
    for win,tiles in frame["repair_plan"]:
        assert win%512==0
        for head,part in tiles:
            assert 0<=head<32 and 0<=part<4
            key=(head,win//128+part)
            assert key not in repaired
            repaired.add(key)
    targeted=frame.get('target_rows')
    if targeted is not None:
        from collections import Counter
        counts=Counter((rid%32,rid//32//128) for rid in targeted.tolist())
        assert len(counts)==len(repaired) and set(counts)==repaired and max(counts.values())<=128
    all_pairs=32*8192*(2*ctx-8192+1)//2
    exposure=surviving=0
    if cfg.MODE==3 and ctx>=24576:
        caps=cfg.decoded_budgets(idx%48,ctx) if cfg.POLICY>=16 else cfg.decoded_budgets(idx%48)
        spans=cfg.intervals(idx%48,ctx) if cfg.POLICY>=16 else None
        for head in range(32):
            offset=spans[head//8][0] if spans else cfg.FIRST
            for group in range(64):
                n=ctx-8192+(group//4)*512
                end=(n+639)//640-cfg.SUFFIX
                if caps:
                    end=min(end,offset+caps[head])
                if cfg.COUNT:
                    end=min(end,offset+cfg.COUNT)
                if cfg.ADAPTIVE:
                    v=frame["factors"][4+head//8]
                    end=min(end,offset+(3 if v>=127 else 2 if v<12 else 4))
                count=128*max(0,min(n,end*640)-640*offset)
                exposure+=count
                if (head,group) not in repaired:
                    surviving+=count
                elif targeted is not None:
                    surviving+=(count//128)*(128-counts[(head,group)])
    report=dict(total=all_pairs,scheduled=exposure,surviving=surviving,repairs=len(repaired))
    if targeted is not None:
        report["actual_repairs"]=len(targeted)
    return report


def evaluate(args):
    import torch
    from validate_live import compare_compact
    import pv_features as cfg

    torch.set_num_threads(args.threads)
    series=args.series
    if series and (not series.replace("_","").isalnum() or len(series)>40):
        raise ValueError("Use a short alphanumeric series name")
    prefix=series+"-" if series else ""
    output=Path(f"{prefix}stack-{args.rank}-of-{args.workers}.json")
    res=dict(rank=args.rank,workers=args.workers,first=args.first,last=args.last,
        k640=digest(Path("long_variant/p800_history_640_depth3.xpubin")),
        early=digest(Path("p800_critical_early_kv.xpubin")),
        plan=digest(Path("p800_pv_config.hpp")), rows={})
    if series:
        res["series"]=series
    if output.exists():
        record=json.loads(output.read_bytes())
        assert {**record,"rows":{}}==res
        res=record
    for idx in range(args.first+args.rank,args.last,args.workers):
        name=args.input/f"tail-layer-{idx}.pt"
        fingerprint=digest(name)
        if str(idx) in res["rows"]:
            assert res["rows"][str(idx)]["source"]==fingerprint
            continue
        state=torch.load(name,map_location="cpu",weights_only=True)
        assert state.get("layer",idx%48)==idx%48
        state["layer"]=idx%48
        state.setdefault("key_tile",512 if idx>=96 else 384)
        assert state["q"].dtype==state["k"].dtype==torch.int8
        assert state["output"].dtype==state["v"].dtype==torch.bfloat16
        assert state["qs"].dtype==state["ks"].dtype==torch.float32
        assert torch.isfinite(state["output"]).all()
        info=coverage(state,idx)
        ref=compare_compact(state)
        assert ref["checked_values"]==32*8192*128
        if cfg.MODE==3 and idx>=96:
            if cfg.LOCAL:
                info["scheduled"]=round(info["total"]*ref["fraction_before_repairs"])
                info["surviving"]=round(info["total"]*ref["fraction_after_repairs"])
            if "fraction_after_repairs" in ref:
                assert abs(info["surviving"]/info["total"]-ref["fraction_after_repairs"])<1e-9
            assert abs(info["scheduled"]/info["total"]-ref["fraction_before_repairs"])<1e-9
        row=dict(source=fingerprint,**info,**ref)
        res["rows"][str(idx)]=row
        tmp=output.with_suffix(".tmp")
        tmp.write_text(json.dumps(res,allow_nan=False))
        tmp.replace(output)
        print("CHECK_STACK",idx,ref["l2"],ref["max_head_l2"],ref.get("algorithm_l2","floating"),flush=True)
        del state


def merge(files,output):
    parts=[json.loads(s.read_bytes()) for s in files]
    base=parts[0]
    assert set(d["rank"] for d in parts)==set(range(base["workers"]))
    assert len(parts)==base["workers"]
    same={k:v for k,v in base.items() if k not in ("rows","rank")}
    rows={}
    for d in parts:
        assert all(d[k]==v for k,v in same.items())
        assert {int(k) for k in d["rows"]}==set(range(base["first"]+d["rank"],base["last"],base["workers"]))
        rows.update(d["rows"])
    vals=list(rows.values())
    assert all(r["checked_values"]==33554432 for r in vals)
    per_block={}
    for ctx in range(1,5):
        batch=[item for key,item in rows.items() if int(key)//48+1==ctx]
        if not batch:
            continue
        n=sum(row["total"] for row in batch)
        per_block[8192*ctx]=dict(layers=len(batch),checked=sum(x["checked_values"] for x in batch),
            max_impl=max(x["l2"] for x in batch),worst_head=max(x["max_head_l2"] for x in batch),
            max_pv=max(x.get("algorithm_l2",0.) for x in batch),
            over1=[int(key)%48 for key,value in rows.items() if int(key)//48+1==ctx and value.get("algorithm_l2",0.)>=.01],
            before=sum(x["scheduled"] for x in batch)/n,after=sum(x["surviving"] for x in batch)/n,
            repaired_tiles=sum(x["repairs"] for x in batch))
    output.write_text(json.dumps(dict(**same,blocks=per_block,rows=rows),allow_nan=False,sort_keys=True))
    print(per_block)
    assert all(r["l2"]<.01 and r["max_head_l2"]<.01 for r in vals)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("live-tensors"))
    p.add_argument("--series",default="",help="separate non-scoring input family for resume and merge")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--rank",type=int,default=0)
    p.add_argument("--threads",type=int,default=6)
    p.add_argument("--first",type=int,default=96)
    p.add_argument("--last",type=int,default=192)
    p.add_argument("--merge",type=Path,nargs="+")
    p.add_argument("--out",type=Path,default=Path("stack.json"))
    args=p.parse_args()
    assert 0<=args.rank<args.workers and 0<=args.first<args.last<=192
    if args.merge:
        merge(args.merge,args.out)
    else:
        evaluate(args)
