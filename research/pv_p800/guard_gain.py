"""Verify optional page-derived V gains against the full BF16 reduction."""
import json
from pathlib import Path

import torch
import vllm_xpu._C  # noqa
from backends.kunlun_p800.prefill_scale_guard import scale_guard_device
from quant_attention.tensors import quantize_rows
from pv_gain import estimate_gains
from check_mixed_stripes_k512 import measure


def verify(v,steps,bad=False):
    gold=(112./v.float()[:,256:8192].abs().amax((1,2)).clamp_min(1.e-5)).floor().clamp(1.,127.)
    v,steps=v.cuda(),steps.cuda()
    q=torch.full((32,8192),.001,dtype=torch.float32,device="cuda")
    k=torch.full_like(steps,.02)
    if bad:
        k[0,0]=torch.nan
    base=torch.full((8,),-1.,device="cuda",dtype=torch.float32)
    fused=base.clone()
    def reference():
        flag=scale_guard_device(q,k,steps)
        estimate_gains(v,base)
        return flag
    def candidate():
        return scale_guard_device(q,k,steps,values=v,prefix=fused)
    ref=reference().item()
    new=candidate().item()
    print("GAINS",gold.tolist(),base.cpu()[4:].tolist(),fused.cpu()[4:].tolist(),ref,new)
    assert int(ref)==int(new)
    assert torch.equal(gold,base.cpu()[4:]) and torch.equal(gold,fused.cpu()[4:])
    data=measure({"base":reference,"joined":candidate})
    assert torch.equal(gold,fused.cpu()[4:])
    return dict(ms=data,reference=gold.tolist(),flags=int(new))


if __name__=="__main__":
    torch.set_num_threads(4)
    trials={}
    with torch.cuda.stream(torch.cuda.Stream()):
        for ctx in (24576,32768):
            for layer in (0,47):
                path=Path(f"/pages/c{ctx}-l{layer}.pt")
                if not path.is_file():
                    continue
                raw=torch.load(path,map_location="cpu",weights_only=True)["logical_v"]
                enc=quantize_rows(raw.reshape(ctx,4,128).bfloat16())
                v=(enc.codes.float()*enc.scales[...,None]).bfloat16().transpose(0,1).contiguous()
                steps=enc.scales.T.contiguous()
                trials[f"{ctx}-{layer}"]=verify(v,steps)
                if layer==0:
                    v[0,:8192]=0
                    v[0,:256]=200
                    steps[0,:8192]=1.
                    steps[0,:256]=200./127
                    v[1,5500]=0
                    steps[1,5500]=1.
                    v[2,5000]=127.
                    steps[2,5000]=1.
                    v[3,8192:]=9.e3
                    steps[3,8192:]=9.e3/127.
                    trials[f"{ctx}-edge"]=verify(v,steps,bad=True)
    assert len(trials)>=4
    Path("guard-gain.json").write_text(json.dumps(trials,indent=2))
