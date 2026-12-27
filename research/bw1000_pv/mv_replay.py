"""Controlled Decode GEMVs on captured W8A8 inputs, including all O encoding work."""
import argparse
import json
import os
from pathlib import Path

import torch
from backends.hygon_bw1000.decode_gemv import packed_decode_gemv
from backends.hygon_bw1000.row_quant import encode_o_projection
from bench_five import paired
from mv_device import launch, load

CASES=Path("/cases")


def read(item):
    layer=CASES/item["name"]
    data=torch.load(layer,map_location="cuda:0",weights_only=True)
    assert item["shapes"]=={k:list(t.shape) for k,t in data.items()}
    tag=item["tag"]
    if tag=="gate":
        ids=data["ids"].long()
        assert ids.min() >= 0 and ids.max() < 128 and ids.unique().numel()==8
        for field,shape in [("w",(128,1536,2048)),("ws",(128,1536))]:
            small=data[field].view(8,*shape[1:])
            full=torch.empty(shape,device="cuda",dtype=small.dtype)
            full.index_copy_(0,ids,small)
            data[field]=full
    data["cfg"]=item["config"]
    return data


def reference(data):
    w,scale=data["w"],data["ws"]
    n,k=w.shape[-2:]
    if "ids" in data:
        ids=data["ids"].reshape(-1).long()
        w=w.index_select(0,ids)
        scale=scale.index_select(0,ids)
    x=data["x"]
    if "raw" in data:
        src=data["raw"].float()
        peak=src.abs().amax(-1,keepdim=True)
        step=torch.where(peak==0,1.,peak*(1./127.))
        code=(src/step).round().clamp(-127,127).to(torch.int8)
        assert torch.equal(x,code) and torch.equal(data["xs"].reshape_as(step),step)
    acc=(w.reshape(-1,n,k).int()*x.reshape(-1,1,k).int()).sum(-1,dtype=torch.int32)
    val=(acc.float()*data["xs"].reshape(-1,1))*scale.view(-1,n)
    if "ids" in data:
        val=val.view(8,6,2,128).transpose(1,2).reshape(8,1536)
    ref=val.to(data["y"].dtype)
    assert torch.equal(ref,data["y"]), ("original replay",int((ref!=data["y"]).sum()))
    return ref


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rounds",type=int,default=27)
    p.add_argument("--burst",type=int,default=5)
    p.add_argument("--modes",type=int,nargs="+",default=[1,2,4,5])
    p.add_argument("--fused",type=int,nargs="*",default=[11,12,14])
    args=p.parse_args()
    torch.set_num_threads(4)
    feed=json.loads((CASES/"inputs.json").read_bytes())
    kernel,sha=load()
    assert feed["replays"]==127 and set(feed["counts"].values())=={48}
    report=dict(complete=False,library=sha,bus=int(os.environ["BW1000_EXPECTED_PCI_BUS"]),
                source=feed,tests={})
    results=Path("mv.json")
    for tag in ("qkv","gate","o"):
        items=[it for it in feed["items"] if it["tag"]==tag]
        assert [it["layer"] for it in items]==feed["layers"]
        cases=[read(it) for it in items]
        refs=[reference(data) for data in cases]
        for full in ([False,True] if tag=="o" else [False]):
            cut=tag+("_full" if full else "")
            modes=[0,*args.modes]+(args.fused if full else [])
            outputs={m:[torch.empty_like(r) for r in refs] for m in modes}
            def replay(m):
                for src,y in zip(cases,outputs[m],strict=True):
                    ids=src.get("ids")
                    if m>=10:
                        x,xs=src["raw"],None
                    elif full:
                        u=encode_o_projection(src["raw"],num_warps=feed["warps"])
                        x,xs=u.codes,u.scales
                    else:
                        x,xs=src["x"],src["xs"]
                    if m==0:
                        packed_decode_gemv(x,src["w"],xs,src["ws"],expert_ids=ids,output_dtype=y.dtype,
                                           out=y,**src["cfg"])
                    else:
                        launch(kernel,m,x,src["w"],xs,src["ws"],ids,y)
                return tuple(outputs[m])
            check={}
            for m in modes:
                ys=replay(m)
                exact=[int((y!=x).sum()) for y,x in zip(ys,refs,strict=True)]
                l2=[float(torch.linalg.vector_norm(y.float()-x.float())/
                          torch.linalg.vector_norm(x.float()).clamp_min(1e-20))
                    for y,x in zip(ys,refs,strict=True)]
                check[str(m)]=dict(changed=exact,l2=l2)
                print(cut,m,"changed",sum(exact),"worst",max(l2),flush=True)
            times,_=paired({str(m):lambda m=m:replay(m) for m in modes},rounds=args.rounds,burst=args.burst)
            print(cut,"us/layer",{k:round(u/len(items),4) for k,u in times["median_us"].items()},flush=True)
            report["tests"][cut]=dict(timing=times,check=check)
            results.write_text(json.dumps(report,allow_nan=False)+"\n")
        del cases, refs, outputs
    report["complete"]=True
    results.write_text(json.dumps(report,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
