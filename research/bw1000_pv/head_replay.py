"""Compare certified HIP variants on frozen Q and physical packed KV.
This diagnostic does not run the original projection or measure a full launch.
For every selected site it first reproduces the captured output bit for bit.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import pv_stage as stage
from operator_base import (distance, MatrixKeyPages, MatrixValuePages,
                           view_reserved_kv_page, complete_geometry)
from live_reference import unpack, digest
from pv_ref import reference, per_head


def load(path, layer, n, rows):
    buckets={k:[] for k in ("k","ks","v","vs")}
    for m in range(8192,n+1,8192):
        file=path/f"live-{layer}-{m}.pt"
        assert file.stat().st_size==rows[layer,m]["bytes"]
        saved=torch.load(file,weights_only=True,map_location="cpu")
        for key in buckets:
            buckets[key].append(saved[key])
    full={k:torch.cat(v).cuda() for k,v in buckets.items()}
    out=saved["output"].cuda()
    q=SimpleNamespace(codes=saved["query"].cuda(), scales=saved["scale"].cuda(),bits=8)
    pages=n//64
    table=torch.arange(pages-1,-1,-1,dtype=torch.int32,device="cuda")[None,:]
    length=table.new_tensor([n])
    offsets=table.new_tensor([0,8192])
    geo=complete_geometry(table,length,offsets,n,8192,64,pages)
    encoded=[(q.codes,q.scales)]
    caches=[]
    for name,cls in (("k",MatrixKeyPages),("v",MatrixValuePages)):
        slot=view_reserved_kv_page(torch.empty((pages,64,4,128),device="cuda",dtype=out.dtype),8)
        slot.codes.copy_(full[name].flip(0))
        slot.scales.copy_(full[name+"s"].view_as(slot.scales).flip(0))
        caches.append(cls(slot.codes,slot.scales,128,8,page_strided=True))
        encoded.append((unpack(full[name],name=="k"),full[name+"s"]))
    return out,encoded,(q,*caches,table,length,offsets,geo)


def run(api,v,n,output,encoded,args):
    q,k,val,table,length,offsets,geo=args
    meta=stage.fit(val,table,v,n)
    ops=stage.pack(q,k,val,table,length,n,256,meta,v)
    y=torch.empty_like(output)
    flags=api.flags(y.device)
    api.complete(geo,ops,y,flags,256,v,k,val,table,length,offsets)
    same=torch.equal(y,output)
    cuts=[]
    ref,control,physical,mixed,new,peak=reference(
        (output,None,None),128,256,stage.edge_width(v),stage.k_correction(v),stage.exp_mode(v),
        stage.p_levels(v),stage.centered_fit(v),stage.refit(v),stage.fp_control(v),
        stage.shift_limits(v,n),cuts,stage.aligned_v(v),stage.FRONT[v] if n==8192 else 0,
        stage.range_factor(v,n),None,variant=v,encoded=encoded)
    assert ops[-1][1028:1032].tolist()==cuts
    assert torch.isfinite(y).all() and torch.isfinite(ref).all()
    data=dict(variant=v,equal=same,flags=int(flags.count_nonzero()),elements=y.numel(),
              max_mass_log2=peak,shift=cuts)
    for key,x,t in (("same",y,ref),("pv",new,mixed),("actual",y,physical)):
        data[key+"_l2"]=distance(x,t)
        data["head_"+key+"_l2"]=per_head(x,t)
    assert data["same_l2"]<.01
    return data


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--variants",type=int,nargs="+",required=True)
    ap.add_argument("--layers",type=int,nargs="+",required=True)
    ap.add_argument("--keys",type=int,nargs="+",required=True)
    ap.add_argument("--cohort",action="store_true")
    a=ap.parse_args()
    proof=json.loads(Path("proof.json").read_bytes())
    assert proof["verified"] and proof["binary"]==digest("pv_wave.so")
    assert proof["stage"]==digest(stage.__file__)
    assert set(a.variants)<=set(proof["args"]["variants"])
    assert set(a.keys)<=set(proof["args"]["keys"]) and "bf16" in proof["args"]["dtypes"]
    root=Path("/cases")
    paths=sorted(root.glob("case-*")) if a.cohort else [root]
    assert paths
    api=stage.Native()
    report=dict(complete=False,binary=proof["binary"],stage=proof["stage"],cases=[],
                layers=a.layers,keys=a.keys,variants=a.variants)
    for path in paths:
        src=json.loads((path/"live.json").read_bytes())
        assert src["diagnostic"] and src["audit"]["graph_replays"]==127
        assert src["audit"]["pv"]["calls"]==192 and set(a.layers)<=set(src["layers"])
        if a.cohort:
            assert path.name==f"case-{src['case']}" and src["shard"]==0
        item=dict(prompt_digest=src["prompt_digest"],case=src["case"],snapshot=digest(path/"live.json"),
                  source_binary=src["binary"],rows=[])
        records={(r["layer"],r["keys"]):r for r in src["records"]}
        for layer in a.layers:
            for n in a.keys:
                row=records[layer,n]
                assert row["variant"] in a.variants
                output,encoded,case=load(path,layer,n,records)
                record=dict(layer=layer,keys=n,original=row["variant"],tests=[])
                for v in dict.fromkeys([row["variant"]]+a.variants):
                    result=run(api,v,n,output,encoded,case)
                    if v==row["variant"]:
                        assert result["equal"] and row["shift"]==result["shift"] and result["flags"]==row["flags"]
                    record["tests"].append(result)
                    print(src["case"],layer,n,v,*(round(100*max(result["head_"+key+"_l2"]),5)
                        for key in ("same","pv","actual")),flush=True)
                item["rows"].append(record)
        report["cases"].append(item)
    report["complete"]=True
    Path("head-replay.json").write_text(json.dumps(report,allow_nan=False)+"\n")


if __name__=="__main__":
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.no_grad():
        main()
