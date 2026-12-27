"""Controlled Decode GEMVs on captured W8A8 inputs, including all O encoding work."""
import argparse
import ctypes as ct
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


def all_ratios():
    # Normal BF16 row maxima covering every mantissa and exponent 15..253.
    # Smaller magnitudes than -10 exponent bins always encode to zero.
    fn=ct.CDLL(str(Path("wave_mv.so").resolve(strict=True))).verify_round
    fn.argtypes=[ct.c_void_p]*3+[ct.c_int,ct.c_int,ct.c_void_p]
    fn.restype=ct.c_int
    dist=torch.arange(1280,device="cuda",dtype=torch.int32)
    changed=torch.zeros((),device="cuda",dtype=torch.int64)
    total=0
    for j in range(15,254,12):
        mx=torch.arange(j*128,min(j+12,254)*128,dtype=torch.int32,device="cuda")
        mag=mx[:,None]-dist[None,:]
        inp=torch.cat((mag,mag|32768),dim=-1).to(torch.int16).view(torch.bfloat16)
        step=mx.to(torch.int16).view(torch.bfloat16).float()*(1./127.)
        value=torch.empty_like(inp,dtype=torch.int8)
        rc=fn(inp.data_ptr(),step.data_ptr(),value.data_ptr(),value.numel(),value.size(1),
              torch.cuda.current_stream().cuda_stream)
        assert rc==0
        target=(inp.float()/step[:,None]).round_().clamp_(-127,127).to(torch.int8)
        changed+=(target!=value).sum()
        total+=value.numel()
    return dict(max_exponents=[15,253],mantissas=128,signs=2,terms=total,changed=int(changed))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rounds",type=int,default=27)
    p.add_argument("--burst",type=int,default=5)
    p.add_argument("--panels",type=int,nargs="*",default=[],
                   help="Prepack each selected Gate layout outside graph, verify inverse")
    p.add_argument("--modes",type=int,nargs="+",default=[1,2,4,5])
    p.add_argument("--fused",type=int,nargs="*",default=[11,12,14])
    p.add_argument("--rank-gate",action="store_true")
    args=p.parse_args()
    if args.rank_gate:
        from rank_gate_replay import run
        return run(read,reference,CASES,args)
    torch.set_num_threads(4)
    feed=json.loads((CASES/"inputs.json").read_bytes())
    kernel,sha=load()
    assert feed["replays"]==127 and set(feed["counts"].values())=={48}
    report=dict(complete=False,library=sha,bus=int(os.environ["BW1000_EXPECTED_PCI_BUS"]),
                source=feed,tests={})
    if any(m>=20 for m in args.fused):
        report["rounding"]=all_ratios()
        print("rounding",report["rounding"],flush=True)
    results=Path("mv.json")
    for tag in ("qkv","gate","o"):
        items=[it for it in feed["items"] if it["tag"]==tag]
        assert [it["layer"] for it in items]==feed["layers"]
        cases=[read(it) for it in items]
        refs=[reference(data) for data in cases]
        panels={}
        selected=args.panels if tag=="gate" else []
        if selected:
            from gate_panel import MV_MODE,LAYOUTS,weight,original
            assert set(selected) <= MV_MODE.keys()
            report["gate_layouts"]={}
            for mode in selected:
                name=MV_MODE[mode]
                spec=LAYOUTS[name]
                report["gate_layouts"][str(mode)]=dict(name=name,panel=spec)
                if name not in panels:
                    packed=[weight(src["w"],spec) for src in cases]
                    assert all(torch.equal(original(t,spec),src["w"]) for src,t in zip(cases,packed,strict=True))
                    panels[name]=packed
        for full in ([False,True] if tag=="o" else [False]):
            cut=tag+("_full" if full else "")
            modes=[0,*args.modes,*selected]+(args.fused if full else [])
            outputs={m:[torch.empty_like(r) for r in refs] for m in modes}
            def replay(m):
                for i,(src,y) in enumerate(zip(cases,outputs[m],strict=True)):
                    ids=src.get("ids")
                    if 10<=m<40:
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
                        w = panels[MV_MODE[m]][i] if m>=40 else src["w"]
                        launch(kernel,m,x,w,xs,src["ws"],ids,y)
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
        if selected:
            del packed, panels
    report["complete"]=True
    results.write_text(json.dumps(report,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
