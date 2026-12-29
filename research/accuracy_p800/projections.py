"""Separate activation rounding from checkpoint projection changes on matched inputs."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from components import MODEL
from experts import Matrix, mm8, nearest
from trajectory import open_trace, read, save, relative


def rms(x,g,eps):
    return x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+eps)*g.float()


def rotate(b,cs):
    c,s = cs
    x,y = b.chunk(2,dim=-1)
    return torch.cat((x*c-y*s,y*c+x*s),-1)


def projections(ref,candidate,model,compressed,cfg,layer):
    t = f"model.layers.{layer}."
    a = t+"self_attn."
    def combine(key,obs):
        rows = torch.cat([one["rows"][layer,j][key] for one in obs for j in range(1,5)])
        # Per-token scales can be a [tokens] view while codes have multiple axes.
        return rows.reshape(rows.size(0),-1)
    def r(key):
        return combine(key,ref)
    def z(key):
        return combine(key,candidate)
    hidden = z("hidden").float()
    assert torch.equal(r("hidden"),hidden)
    if layer:
        assert torch.equal(r("residual"),z("residual"))
        hidden = hidden+z("residual").float()
    # Use both checkpoint RMS gains. The two raw input norms are not interchangeable.
    g,h = [w.get(t+"input_layernorm.weight") for w in (model,compressed)]
    eps = cfg["rms_norm_eps"]
    src=rms(hidden,g,eps)
    comp=rms(hidden,h,eps)
    actual=z("in_code")
    steps=z("in_step")
    assert actual.dtype==torch.int8 and steps.size(1)==1
    score = {"input_normalized":relative(comp,z("input_norm")),
             "input_encoded":relative(comp,actual.float()*steps.float()),
             "input_B_to_custom":relative(r("input_norm"),z("input_norm")),
             "post_B_to_custom":relative(r("post_norm"),z("post_norm"))}
    # Hold the input of O fixed when comparing the two checkpoint weights.
    # z("context") need not match r("context") since Attention is intervened on.
    oc=z("context").float()
    stored=z("o_code")
    oscale=z("o_step")
    assert stored.dtype==torch.int8 and oscale.shape==(len(oc),1)
    oval=stored.float()*oscale.float()
    ow,step=compressed(a+"o")
    ofp=oc@model(a+"o").T
    ow8=oc@(ow.float()*step.T).T
    oq=mm8(stored,oscale,(ow,step))
    score["o"]=dict(weight_only=relative(ofp,ow8),activation_extra=relative(ow8,oq),
                    both=relative(ofp,oq),context_encoded=relative(oc,oval),
                    predicted_vs_device=relative(z("output_proj"),nearest(oq)),
                    B_to_custom_including_context=relative(r("output_proj"),z("output_proj")))
    true = dict(zip("qkv",r("qkv").split((4096,512,512),1)))
    final = dict(zip("qkv",z("qkv").split((4096,512,512),1)))
    slots = torch.tensor(ref[0]["positions"])[None,:] + torch.arange(4)[:,None]*8192
    inv = 1./(cfg["rope_theta"]**(torch.arange(0,128,2).float()/128))
    phase = slots.flatten().repeat(len(ref)).float()[:,None,None] * inv[None,None,:]
    assert not cfg["rope_scaling"] and cfg["head_dim"]==128
    cs = nearest(phase.cos()),nearest(phase.sin())
    for key,heads in zip("qkv",(32,4,4)):
        projection = a+key
        float_w = model(projection)
        w,step = compressed(projection)
        float_y = src@float_w.T
        weight_y = comp@(w.float()*step.T).T
        int_y = mm8(actual,steps,(w,step))
        v = dict(weight_plus_adjusted_norm=relative(float_y,weight_y),
                 A8_conditional=relative(weight_y,int_y),
                 W8A8_from_BF16=relative(float_y,int_y),
                 INT8_replay_vs_live=relative(final[key],int_y),
                 B_to_custom=relative(true[key],final[key]))
        if key in ("q","k"):
            gamma=compressed.get(projection+"_norm.weight")
            assert torch.equal(gamma,model.get(projection+"_norm.weight"))
            hy = rms(true[key].reshape(-1,heads,128),gamma,eps)
            norm_key=key+"_norm"
            rope_key="query" if key=="q" else "key"
            if norm_key in ref[0]["rows"][layer,1]:
                observed=r(norm_key).reshape_as(hy)
                v["norm_vs_observed"]=relative(hy,observed)
            else:
                observed=nearest(hy)
            # The matched arm's live query is overwritten after its own Norm and RoPE.
            tensor=rotate(observed,cs)
            v["rope_replay_vs_B"]=relative(r(rope_key),tensor.flatten(1))
            v["norm_form"]=relative(rms(float_y.reshape_as(hy),gamma,eps),rms(int_y.reshape_as(hy),gamma,eps))
            v["rope_form"]=relative(rotate(rms(float_y.reshape_as(hy),gamma,eps),cs),
                                    rotate(rms(int_y.reshape_as(hy),gamma,eps),cs))
        score[key]=v
    return score


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("out","models","b","custom"):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    b,c=[read(t/"results/study.json") for t in (args.b,args.custom)]
    assert b["teacher_forced"] and c["teacher_forced"] and b["completed"] and c["completed"]
    assert b["arm"]=="B" and c["arm"] in ("E","F","R") and b["device_uuid"]==c["device_uuid"]
    jobs = [s for s in c["observations"] if s["matched"] and not s["cascade"]]
    cases = [s["case"] for s in jobs]
    common = set.intersection(*(set(s["layers"]) for s in jobs))
    assert cases and common
    args.out.mkdir()
    r,t=([open_trace(folder/"trace-private"/str(i)/"observations.pt") for i in cases]
         for folder in (args.b,args.custom))
    with ExitStack() as stack:
        full=Matrix(args.models/MODEL,stack,False)
        comp=Matrix(args.models/(MODEL+"-RedHatAI-W8A8"),stack,True)
        cfg=read(args.models/MODEL/"config.json")
        for i in sorted(common):
            values=projections(r,t,full,comp,cfg,i)
            print("QKV",i,values["q"]["B_to_custom"],values["q"]["rope_replay_vs_B"],flush=True)
            save(args.out/f"layer-{i}.json",dict(cases=cases,layer=i,values=values))


if __name__=="__main__":
    main()
