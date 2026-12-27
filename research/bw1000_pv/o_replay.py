"""Test dynamic O input quantization against the on-device attention outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from backends.hygon_bw1000.row_quant import encode_o_projection, _encode_o_projection
from bench_five import paired
from o_rows import encode
from qkv_replay import isa


def fingerprint(k):
    obj=k.asm.get("hsaco")
    return dict(hash=hashlib.sha256(obj).hexdigest() if isinstance(obj,bytes) else k.hash,
                registers=k.n_regs, spills=k.n_spills, instructions=isa(k))


def replay(data, rounds, warps=4, stress=False):
    cfg={"base":(None,warps),"rcp":(False,warps),"bits":(True,warps),
         "bits2":(True,2),"bits8":(True,8),"cheap":(True,warps)}
    rows=data[0].shape[0]
    compilation={}
    def issue(x, name, proof=False):
        raw,w=cfg[name]
        if raw is None:
            result=encode_o_projection(x,num_warps=w)
            if proof:
                k=_encode_o_projection[(rows,)](x,result.codes,result.scales,4096,num_warps=w,enable_fp_fusion=False)
                compilation[name]=fingerprint(k)
            return result
        audit=(lambda h: compilation.update({name:fingerprint(h)})) if proof else None
        return encode(x,raw,w,_diagnostic=name=="cheap",_report=audit)
    def invoke(method):
        result=[]
        for x in data:
            out=issue(x,method)
            result.extend((out.codes,out.scales))
        return tuple(result)
    for name in cfg:
        issue(data[0],name,True)
    if stress:
        timing={}
        out={name:invoke(name) for name in cfg}
    else:
        timing,out=paired({key: lambda key=key:invoke(key) for key in cfg}, rounds=rounds,
                          burst=16 if rows==1 else 4)
    checks={}
    for name in cfg:
        delta=0
        for j,x in enumerate(data):
            c,s=out[name][2*j:2*j+2]
            ref=x.float()
            peak=ref.abs().amax(1)
            step=torch.where(peak>0,peak*(1.0/127.),torch.ones_like(peak))
            exact=(ref/step[:,None]).round().clamp(-127,127).to(torch.int8)
            assert torch.equal(step,s) and torch.equal(s,out["base"][2*j+1]),name
            assert torch.equal(exact,out["base"][2*j]),"torch codes"
            delta+=int((c!=exact).sum())
        checks[name]=delta
        if name!="cheap":
            assert delta==0,(name,delta)
    print(rows,len(data),checks,{k:round(t/len(data),3) for k,t in timing.get("median_us",{}).items()},flush=True)
    return dict(rows=rows,count=len(data),verified=True,changes=checks,compiled=compilation,timing=timing)


def difficult():
    # Two signs with a value either side of each possible half-code. Include
    # a row of zeros and two exponents which take the complete-division path.
    low=torch.arange(128,dtype=torch.float32,device="cuda")
    probe=(low+0.5).to(torch.bfloat16).view(torch.int16)
    a=probe[:,None]+torch.arange(-2,3,dtype=torch.int16,device="cuda")[None,:]
    flat=a.view(torch.bfloat16).float().flatten().clamp_max(127.)
    x=torch.zeros((5,4096),device="cuda",dtype=torch.bfloat16)
    y=torch.cat((flat,-flat,flat,flat))
    for i,m in enumerate([1.,2.**-119,2.**121,1.5]):
        x[i,:len(y)]=(y*m).to(torch.bfloat16)
    assert torch.isfinite(x).all()
    return x


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--rounds",type=int,default=27)
    ap.add_argument("--layers",nargs="+",type=int,default=[0,23,47])
    a=ap.parse_args()
    root=Path("/cases")
    result=dict(complete=False,tests=[],stress=replay([difficult()],a.rounds,stress=True))
    if (root/"live.json").exists():
        meta=json.loads((root/"live.json").read_bytes())
        result.update(kind="prefill",binary=meta["binary"],prompt_digest=meta["prompt_digest"])
        for layer in a.layers:
            record=next(r for r in meta["records"] if r["layer"]==layer and r["keys"]==32768)
            f=root/f"live-{layer}-32768.pt"
            assert f.stat().st_size==record["bytes"]
            x=torch.load(f,map_location="cpu",weights_only=True)["output"].cuda().reshape(8192,4096)
            result["tests"].append(dict(layer=layer,variant=record["variant"],**replay([x],a.rounds)))
    else:
        meta=json.loads((root/"inputs.json").read_bytes())
        assert meta["replays"]==127 and set(meta["counts"].values())=={48}
        items=[item for item in meta["items"] if item["tag"]=="o"]
        assert [it["layer"] for it in items]==meta["layers"]
        result.update(kind="decode",layers=meta["layers"])
        xs=[torch.load(root/it["name"],map_location="cpu",weights_only=True)["raw"].cuda() for it in items]
        assert all(v.shape==(1,4096) for v in xs)
        result["tests"].append(replay(xs,a.rounds,warps=meta["warps"]))
    result["complete"]=True
    Path("o-rows.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
