"""U verification on all rows of the selected real fourth-chunk RMSNorm calls."""
import argparse
import math
from contextlib import ExitStack
from pathlib import Path

import torch
from aligned_norm import files
from components import MODEL
from experts import Matrix
from trajectory import open_trace, read, save


def away(x):
    assert x.dtype == torch.float32 and x.isfinite().all()
    return ((x.contiguous().view(torch.int32)+0x8000)&-65536).view(torch.float32)


def l2(a,b):
    assert a.size()==b.size() and a.isfinite().all() and b.isfinite().all()
    denom = a.float().square().sum(dtype=torch.float64)
    return math.sqrt(float((a.float()-b.float()).square().sum(dtype=torch.float64) / denom))


def check(anchor,live,weight,eps,key):
    h,r = ("hidden","residual") if key=="in" else ("mlp_value","mlp_residual")
    source = anchor[h].float() + anchor[r].float()
    y = live[key+"_live"]
    code = live[key+"_code"]
    scales = live[key+"_scale"].reshape(-1,1)
    residual = live["in_residual" if key=="in" else "residual"]
    assert source.shape==y.shape==code.shape==residual.shape==(8192,2048)
    assert y.dtype==torch.bfloat16 and code.dtype==torch.int8 and scales.size()==(8192,1)
    assert torch.isfinite(scales).all() and (scales>0).all()
    raw = away(source)
    assert torch.equal(raw,residual.float())
    gain = torch.rsqrt(source.square().mean(1,keepdim=True)+eps)
    ref = away((raw*gain)*weight.float())
    peak = ref.abs().amax(1,keepdim=True)
    assert (peak>0).all()
    scale = peak*(1./127)
    codes = (ref*(127./peak)).round().clamp(-127,127).to(torch.int8)
    restored = code.float()*scales
    expected = codes.float()*scale
    values = dict(elements=y.numel(),normalized_l2=l2(ref,y),residual_l2=l2(raw,residual),
                  code_l2=l2(codes,code),scale_l2=l2(scale,scales),restored_l2=l2(expected,restored),
                  norm_differ=int((ref!=y).sum()),code_differ=int((codes!=code).sum()))
    assert all(v<.01 for k,v in values.items() if k.endswith("_l2")),values
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","models","b","u"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    b,u = [read(folder/"results/study.json") for folder in (args.b,args.u)]
    cfg = read(args.u/"study.json")
    assert files(Path(__file__).resolve().parents[2],args.u,write=False)==cfg["aligned_norm"]
    assert b["arm"]=="B" and u["arm"]=="U" and u["device_uuid"]==b["device_uuid"]
    assert b["completed"] and u["completed"] and b["teacher_forced"] and u["teacher_forced"]
    state = {row["case"]:row for row in b["observations"]}
    proof = []
    with ExitStack() as stack:
        original=Matrix(args.models/MODEL,stack,False)
        m=Matrix(args.models/(MODEL+"-RedHatAI-W8A8"),stack,True)
        eps=read(args.models/MODEL/"config.json")["rms_norm_eps"]
        for obs in u["observations"]:
            assert obs["matched"] and not obs["cascade"] and obs["matrix"]["norm_calls"]==380
            i=obs["case"]
            for k in ("request","page","teacher_digest"):
                assert obs[k] == state[i][k]
            for layer in obs["layers"]:
                a=open_trace(args.b/"trace-private"/str(i)/f"layer{layer:02d}-block4.pt")
                live=open_trace(args.u/"trace-private"/str(i)/f"out-{layer:02d}-4.pt")
                for tag,weight in [("in","input_layernorm"),("post","post_attention_layernorm")]:
                    if tag=="in" and layer==0:
                        continue
                    name=f"model.layers.{layer}.{weight}.weight"
                    w=m.get(name)
                    # The activation smoothing gain travels with the QKV checkpoint.
                    assert torch.equal(w,original.get(name)) == (tag=="post")
                    rec=check(a,live,w,eps,tag)
                    proof.append(dict(case=i,layer=layer,norm=tag,**rec))
                    print("NORM",i,layer,tag,rec["normalized_l2"],rec["restored_l2"],flush=True)
    assert len(proof)==36
    save(args.out,dict(files=cfg["aligned_norm"],rows=proof))


if __name__=="__main__":
    main()
