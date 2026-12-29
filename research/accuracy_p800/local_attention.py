"""Inspect a real prefill using matched BF16 activations, actual cache rows and XPU outputs.

All dots on integer inputs in the reference use INT8 x INT8 to INT32.
Q-only, K-only and V-only counterfactuals are explicitly floating diagnostics.
"""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import sys

import torch
from trajectory import open_trace, read, relative, save

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"benchmarks/kunlun_p800/harness"),
                str(ROOT/"src/lowbit_ops/backends/kunlun_p800/prefill")]
import pv_features as pv
from pv_mixed_reference import mixed_reference
from pv_rounding import fast_weights

# Cover boundaries, uniformly across the tail and at the end of the prompt.
ROWS = sorted({0,1,127,128,255,256,511,512,2047,4095,6143,*range(8176,8192),
               *(j*128+(j*37+53)%128 for j in range(64))})


def sq(x):
    return float(x.float().square().sum(dtype=torch.float64))


def compare_cache(folder, measured, layer):
    states, anchor = [],[]
    for j in range(1,5):
        ref = open_trace(folder/f"layer{layer:02d}-block{j}.pt")
        x = open_trace(measured/f"cache-{layer}-{j}.pt")
        states.append(x)
        anchor.append(ref)
    slots = torch.cat([x["slots"] for x in states])
    assert slots.unique().numel()==32768 and torch.equal(slots%128,torch.arange(32768)%128)
    values = {}
    metrics = {}
    for label,key,n in (("q","query",32), ("k","key",4), ("v","value",4)):
        true = torch.cat([x[key].reshape(-1,n,128) for x in anchor])
        code = torch.cat([x[label+"_code"] for x in states]).reshape(-1,n,128)
        step = torch.cat([x[label+"_step"] for x in states]).reshape(-1,n)
        assert code.dtype==torch.int8 and step.isfinite().all() and (step>0).all()
        # Compare ideal per-token nearest rounding to the actual written codes.
        # This is diagnostic: one-ULP division/rounding differences are retained.
        diff = exact = energy = maxscale = projection = clipped = 0
        for offset in range(0,len(true),2048):
            sl = slice(offset,offset+2048)
            s, c, v = step[sl].float(),code[sl],true[sl].float()
            peak = v.abs().amax(-1)
            want = torch.where(peak>0,peak/127.,1.)
            maxscale = max(maxscale,float(((s-want)/want).abs().max()))
            direct = (v/s[...,None]).round().clamp(-127,127).to(torch.int8)
            diff += int((direct!=c).sum())
            clipped += int((c==-128).sum())
            exact = max(exact,int((direct.int()-c.int()).abs().max()))
            projection += sq(c.float()*s[...,None]-v)
            energy += sq(v)
        metrics[label] = dict(rows=step.numel(),values=code.numel(),max_scale_rel=maxscale,
                              other_nearest=diff,max_code_delta=exact,neg128=clipped,
                              algorithm_l2=math.sqrt(projection/energy))
        if label=="q":
            true,code,step = (a[-8192:] for a in (true,code,step))
        values[label] = (true.transpose(0,1).contiguous(),code.transpose(0,1).contiguous(),
                         step.T.contiguous())
    return values,metrics


def guard(st):
    mask = torch.zeros((8192,32),dtype=torch.bool)
    if st.get("target_rows") is not None:
        mask.view(-1)[st["target_rows"].long()] = True
    else:
        for start,pairs in st["repair_plan"]:
            for head,tile in pairs:
                mask[start+128*tile:start+128*(tile+1),head] = True
    return mask


def exponent_edges(raw,sx,sy,ctr,causal,gain,valid,stable,fast,keep,delta):
    """Change one operation at a time on the *same* non-repaired rows.

    With causal gain restored the arbitrary row anchor cancels in an exact
    normalization. Repeat the multiplication order of pv_rounding.fast_weights.
    Midpoints are analytical decompositions, not separately deployed kernels.
    """
    if not bool(keep.any()):
        return 0,0,0.
    rg=math.log(gain)
    scaled=(raw/160000.).half()
    scaled.mul_((sx*160000.).half()).mul_(sy.half())
    lower=torch.where(causal,(ctr+rg-20.8125).half(),(ctr-20.8125).half())
    coord=(scaled-lower).float()[keep]
    shift=torch.where(causal[keep],rg,0.)
    visible=valid[keep]
    assert torch.isfinite(coord[visible]).all()
    def normalize(z):
        return torch.softmax(z.masked_fill(~visible,-torch.inf),dim=-1)
    unscaled=stable[keep]
    with_scale=normalize(scaled.float()[keep])
    full=normalize(coord-20.8125+shift)
    bounded_arg=(coord.clamp(0.,1023/32.)-20.8125).clamp_max(math.log(65504.))
    bounded=normalize(bounded_arg+shift)
    delta("scale_chain_P",unscaled,with_scale)
    delta("coordinate_rounding_P",with_scale,full)
    delta("coordinate_limits_P",full,bounded)
    delta("table_rounding_P",bounded,fast)
    lo=visible&(coord<0)
    hi=visible&(coord>20.8125+math.log(65504.))
    return int(lo.sum()),int(hi.sum()),float(full[lo|hi].sum())


def compare_rows(cache,st):
    q,k,v,qs,ks = (st[n] for n in ("q","k","v","qs","ks"))
    q0,qc,sq0 = cache["q"]
    k0,kc,sk0 = cache["k"]
    v0,vc,sv0 = cache["v"]
    assert torch.equal(q,qc) and torch.equal(k,kc)
    assert torch.equal(ks,sk0) and relative(sq0.float()/math.sqrt(128),qs)<1e-6
    stepdiff = relative((vc.float()*sv0[...,None]).bfloat16(),v)
    assert stepdiff < .01
    stats = defaultdict(lambda:[0.,0.])
    def delta(key,ref,target):
        stats[key][0] += sq(target.float()-ref.float())
        stats[key][1] += sq(ref)
    n = 0
    clipped = 0
    missing = 0.
    low,high,lost_clip=0,0,0.
    repairs = guard(st)
    inverse = st["inverse"].long().view(512,512)
    centers = st["center"].float().flatten()
    for h in range(4):
        vv = v[h].half().float()
        vt = v0[h].float()
        kt = k0[h].float()
        kd = kc[h].float()*sk0[h,:,None]
        g = float(st["factors"][h])
        for a in range(0,len(ROWS),8):
            r = torch.tensor(ROWS[a:a+8]).repeat(8)
            head = (torch.arange(8)+h*8).repeat_interleave(len(r)//8)
            cols = torch.arange(32768)[None,:]
            valid = cols<=r[:,None]+24576
            causal = cols>=24576+(r//512*512)[:,None]
            group = ((r//512)*4+h)*8+(r%512)//64
            ix = inverse[group,head%8*64+r%64]
            ctr = centers[ix,None]
            # _int_mm has the real integer operands. Right-pad rows for its ABI.
            qpart = q[head,r].contiguous()
            slack = (-len(r))%32
            rr = torch.nn.functional.pad(qpart,(0,0,0,slack))
            raw_int = torch._int_mm(rr,k[h].T)
            assert raw_int.dtype==torch.int32
            raw = raw_int[:len(r)].float()
            sx,sy = qs[head,r][:,None].float(), ks[h][None,:].float()
            score = raw*sx*sy
            origq = q0[head,r].float()/math.sqrt(128)
            clean = origq@kt.T
            delta("scores",clean[valid],score[valid])
            delta("scores_Q_only",clean[valid],((qpart.float()*sx)@kt.T)[valid])
            delta("scores_K_only",clean[valid],(origq@kd.T)[valid])
            z = score.masked_fill(~valid,-torch.inf)
            s = torch.softmax(z,1)
            t = torch.softmax(clean.masked_fill(~valid,-torch.inf),1)
            delta("stable_probability_QK",t,s)
            y = t@vt
            yv = t@vv
            yk = s@vv
            delta("V_only",y,yv)
            delta("QK_only",y,s@vt)
            delta("QKV",y,yk)
            delta("QK_with_stored_V",yv,yk)
            # D's stable 256-column subblocks. It also rounds the P operand.
            group_score = z.reshape(len(r),-1,256)
            peaks = group_score.amax(-1)
            p = (group_score-peaks[...,None]).exp().masked_fill(~valid.view_as(group_score),0.)
            wt = (peaks-peaks.amax(1,keepdim=True)).exp()
            tiled = torch.einsum("ijk,jkd->ijd",p.half().float(),vv.view(-1,256,128))
            stable = (tiled*wt[...,None]).sum(1)/(p.sum(2)*wt).sum(1,keepdim=True)
            delta("stable_P_rounding",yk,stable)
            live = fast_weights(raw,sx,sy,ctr,causal,math.log(g),valid)
            clipped += int((live.amax(-1)>=64000.).sum())
            live *= torch.where(causal,g,1.)
            keep = ~repairs[r,head]
            denom = live.sum(1,keepdim=True)
            assert (denom[keep]>0.).all() and denom[keep].isfinite().all()
            fast = live[keep]/denom[keep]
            below,above,weight=exponent_edges(raw,sx,sy,ctr,causal,g,valid,s,fast,keep,delta)
            low+=below
            high+=above
            lost_clip+=weight
            missing += float(s[keep][fast==0].sum())
            n += int(keep.sum())
            delta("EW16_probability_unrepaired",s[keep],fast)
            delta("EW16_PV_unrepaired",yk[keep],fast@vv)
            actual = st["output"][r,head].float()
            delta("E_writeback_vs_normalized_fast_bf16",(fast@vv).bfloat16(),actual[keep])
            delta("E_vs_D_like_stable_bf16",stable.bfloat16(),actual)
            delta("E_vs_source_stable_bf16",y.bfloat16(),actual)
    return dict(cache_expand_l2=stepdiff,rows=32*len(ROWS),unrepaired=n,near_saturation=clipped,
                below_table=low,above_limit=high,bounded_mass=lost_clip/max(n,1),
                missed_mass=missing/max(n,1),l2={k: math.sqrt(a/b) if b else None for k,(a,b) in stats.items()})


def compare_layers(e,f,layer,cascade):
    chunks = {}
    observed = {}
    by = []
    for chunk in range(1,5):
        a,b = (open_trace(folder/f"out-{layer:02d}-{chunk}.pt") for folder in (e,f))
        fields = {}
        for key in ("context","output_proj","residual","mlp_out"):
            x,y = a[key].float(),b[key].float()
            assert x.shape==y.shape and x.isfinite().all() and y.isfinite().all()
            fields[key]=[sq(x-y),sq(x)]
            if chunk<=2 or (not cascade and key in ("mlp_out","residual")):
                assert torch.equal(x,y),(chunk,key,relative(x,y))
        m,n = (i["residual"].float()+i["mlp_out"].float() for i in (a,b))
        fields["layer_out"] = [sq(m-n),sq(m)]
        if chunk>=3:
            changed = (a["context"]!=b["context"]).view(8192,32,128).any(2)
            observed[chunk] = int(changed.sum())
        by.append(fields)
        chunks[chunk]={k: math.sqrt(n/d) if d else None for k,(n,d) in fields.items()}
    whole = {k:math.sqrt(sum(o[k][0] for o in by)/sum(o[k][1] for o in by)) for k in by[0]}
    return dict(chunks=chunks,whole=whole,changed_head_rows=observed)


def local(a,e,f,layer,cascade,oracle):
    observed = compare_layers(e,f,layer,cascade)
    s,t = (open_trace(folder/f"compact-{144+layer}.pt") for folder in (e,f))
    for k in ("q","k","v","qs","ks","center","inverse"):
        assert torch.equal(s[k],t[k]), (layer,k)
    assert torch.equal(s["factors"][:8],t["factors"][:8])
    mask,mask2 = guard(s),guard(t)
    # Flatten before equality to compare [Q,H,D] with the live [Q,H*D] view.
    # An FP32 vector_norm loses visible precision over 33,554,432 terms.
    for folder, state in ((e,s),(f,t)):
        y = open_trace(folder/f"out-{layer:02d}-4.pt")["context"]
        assert torch.equal(state["output"].reshape(-1), y.reshape(-1))
    effect = math.sqrt(sq(s["output"].float()-t["output"].float()) / sq(s["output"]))
    record = dict(layer=layer,cascade=cascade,pv_tail_vs_E=effect,
                  identical_qkv_and_center=True,guard=[int(mask.sum()),int(mask2.sum())],
                  guard_xor=int((mask!=mask2).sum()),device=observed)
    assert abs(effect-observed["chunks"][4]["context"]) < 1e-12
    if not cascade:
        cache,metrics = compare_cache(a,e,layer)
        record.update(cache=metrics,softmax=compare_rows(cache,s))
        del cache
    if oracle:
        ref = {}
        orig = pv.POLICY
        try:
            for name,policy,state in (("E",24,s),("F",29,t)):
                pv.POLICY=policy
                result = mixed_reference(state, integer_dots=True)
                assert result["checked_values"]==8192*32*128 and result["l2"]<.01
                ref[name] = {k:result[k] for k in ("l2","checked_values","max_head_l2","algorithm_l2",
                                                   "fraction_after_repairs","fraction_skipped")}
        finally:
            pv.POLICY=orig
        record["full_oracle"]=ref
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for label in ("out","anchor","e","f"):
        p.add_argument(label,type=Path)
    p.add_argument("--cases",nargs="+",type=int)
    p.add_argument("--layers",nargs="+",type=int)
    p.add_argument("--oracle",action="store_true")
    args=p.parse_args()
    args.out.mkdir()
    def records(path):
        x=read(path/"results/study.json")
        assert x["teacher_forced"] and x["completed"]
        return x,{r["case"]:r for r in x["observations"]}
    (a,aa),(b,bb),(c,cc)=(records(path) for path in (args.anchor,args.e,args.f))
    assert a["device_uuid"]==b["device_uuid"]==c["device_uuid"]
    assert (b["arm"],c["arm"])==("E","F")
    for case,meta in bb.items():
        if not meta["matched"] or (args.cases and case not in args.cases):
            continue
        assert cc[case]["matched"] and meta["cascade"]==cc[case]["cascade"]
        for k in ("page","request","teacher_digest"):
            assert meta[k]==aa[case][k]==cc[case][k]
        src=[d/"trace-private"/str(case) for d in (args.anchor,args.e,args.f)]
        for layer in meta["layers"]:
            if args.layers and layer not in args.layers:
                continue
            row=local(*src,layer,meta["cascade"],args.oracle)
            save(args.out/f"{case}-{layer}.json",dict(case=case,**row))
            print("LOCAL",case,layer,round(row["pv_tail_vs_E"],7),row["guard"],flush=True)
    assert list(args.out.glob("*.json"))


if __name__=="__main__":
    main()
