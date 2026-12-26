"""Independent Torch replay of the physical 64-row P panels.

The scheduling tile is 640 keys, while the causal tail starts on a 512-token
boundary. The SDNN matrix result is rescaled on accumulation. The last
column encodes ones with the same integer V gain as the 128 value columns.
"""
import math
import torch
import pv_features as cfg
from pv_rounding import fast_weights, wide_weights


def mixed_reference(state, *, integer_dots=False, observer=None):
    # Optional CPU diagnostics preserve the kernel contract. With them off
    # the normal capture audit takes the original exact-code reference.
    if observer is not None:
        assert integer_dots and cfg.DYNAMIC and not cfg.LOCAL
    if cfg.MODE != 3 or cfg.FIRST < 1:
        raise ValueError("Only pipeline with protected first tile is supported")
    lookup=fast_weights if cfg.HALF_LUT else wide_weights
    q,k,v,qs,ks=(state[key].cpu() for key in ("q","k","v","qs","ks"))
    out=state["output"].cpu().float()
    n,ctx=8192,k.shape[1]
    assert state["key_tile"]==512 and ctx in (24576,32768)
    center=state["center"].cpu().reshape(-1)
    inverse=state["inverse"].cpu().long().reshape(-1,512)
    factors=state["factors"].cpu()
    assert inverse.size(0)==512
    expected={w:set(tiles) for w,tiles in state["repair_plan"]}
    targeted=state.get("target_rows")
    if targeted is not None:
        ids=targeted.long()
        assert cfg.TARGETED and ids.ndim==1 and ids.numel()==ids.unique().numel()
        assert int(ids.min())>=0 and int(ids.max())<8192*32
        targeted=torch.zeros((8192*32,),dtype=torch.bool)
        targeted[ids]=True
        targeted=targeted.view(8192,32)
        # Independently recompute the compaction membership from the same
        # raw floating decisions. Do not accept a claimed subset of a flag.
        actual_mass=state["guard_mass"].float().reshape(512,512)
        actual_peak=state["guard_peak"].float().reshape(-1,1)
        minimum=.05*2.**(-state["guard_shift"])
        too_small=~(actual_mass>=minimum)
        outside=~((actual_peak>=0)&(actual_peak<64000))
        dangerous=too_small|~(actual_mass<1.e20)|(outside&(actual_mass>=64000))
        selected=targeted.reshape(16,8,64,4,8).permute(0,3,1,4,2).reshape(-1)
        assert torch.equal(dangerous.flatten()[inverse.flatten()],selected)
        observed={(int(t)//4*512,int(h),int(t)%4) for t,h in torch.nonzero(targeted.view(64,128,32).any(1))}
        assert observed=={(w,i,t) for w,pairs in expected.items() for i,t in pairs}
    cols=torch.arange(ctx)[None,:]
    loss=torch.zeros(32,dtype=torch.float64)
    norm=torch.zeros_like(loss)
    approx=torch.zeros_like(loss)
    base_norm=torch.zeros_like(loss)
    valid_pairs=quantized=surviving=skipped=0
    v_gains=[]
    caps=cfg.layer_budget(state.get("layer"))
    pair_map=cfg.pairing(state.get("layer"),ctx)
    limits=cfg.decoded_budgets(state.get("layer"),ctx) if caps else ()
    windows=cfg.intervals(state.get("layer"),ctx) if cfg.POLICY>=16 else None
    if caps:
        assert tuple(factors[8:].tolist())==caps
    if pair_map:
        assert cfg.DYNAMIC and not cfg.LOCAL
        ordinal=torch.tensor(pair_map[0]).argsort()
        # Independent mapping from logical head/time to transposed storage.
        space=torch.arange(262144).view(16,32,512)[:,ordinal]
        predicted=space.view(16,4,8,8,64).transpose(2,3).reshape(-1,512)
        assert torch.equal(inverse,predicted)
    for h in range(4):
        vv=v[h].half().float()
        if cfg.ADAPT_V:
            # Derive from original V, not from the on-device gain table.
            peak=float(vv[256:8192].abs().amax())
            vg=max(1,min(127,math.floor(112./max(peak,1.e-5))))
            assert vg==float(factors[4+h]),(h,vg,factors)
        else:
            vg=cfg.V_GAIN
        assert vg==round(vg) and vg<=127
        v_gains.append(vg)
        vc=(vv*vg).round().clamp(-128.,127.)
        g=float(factors[h])
        sl=slice(8*h,8*h+8)
        kt=k[h].float().T.contiguous() if not integer_dots else k[h].T
        if integer_dots:
            assert q.dtype==k.dtype==torch.int8
        for first in range(0,n,64):
            last=first+64
            slot=(first//512*4+h)*8+(first%512)//64
            idx=inverse[slot]
            if pair_map:
                # A bank retains the same 64 ordered rows even when other
                # banks sharing its V plane are from different time bands.
                order=undo=torch.arange(512)
            else:
                assert int(idx.min())==slot*512 and int(idx.max())==slot*512+511
                order=(idx-slot*512).argsort()
                undo=idx-slot*512
            positions=torch.arange(first,last).repeat(8)
            a=q[sl,first:last].reshape(512,128).float()
            ascale=qs[sl,first:last].reshape(-1,1)
            if integer_dots:
                raw_int=torch._int_mm(q[sl,first:last].reshape(512,128).contiguous(),kt)
                assert raw_int.dtype==torch.int32
                raw=raw_int.float()
            else:
                raw=a@kt
            # FP32 GEMM on these integer codes has exact INT32 dot products.
            limit=positions[:,None]+ctx-n
            visible=cols<=limit
            boundary=(ctx-n+first)//512*512
            causal=cols>=boundary
            p=lookup(raw,ascale,ks[h][None,:],center[idx,None],
                           causal,math.log(g),visible)
            p[:,boundary:]*=g
            head=slice(8*h,8*(h+1))
            offset=windows[h][0] if windows else cfg.FIRST
            lo=640*offset
            stop=(boundary+639)//640-cfg.SUFFIX
            if cfg.COUNT:
                stop=min(stop,offset+cfg.COUNT)
            if caps:
                stop=min(stop,offset+max(limits[sl]))
            if cfg.ADAPTIVE:
                stop=min(stop,offset+(3 if vg>=127 else (2 if vg<12 else 4)))
            hi=min(stop*640,boundary)
            assert hi>=lo
            valid_pairs+=int((limit+1).sum())
            exposure=torch.zeros(8,dtype=torch.int64)
            numerator=p[:,:lo]@vv[:lo]+p[:,hi:]@vv[hi:]
            mass=p[:,:lo].sum(1,keepdim=True)+p[:,hi:].sum(1,keepdim=True)
            f_num=numerator+p[:,lo:hi]@vv[lo:hi]
            f_mass=mass+p[:,lo:hi].sum(1,keepdim=True)
            f=f_num/f_mass.clamp_min(1.e-20)
            if observer is not None:
                assert not pair_map
                observer.begin(h,first)
                if hasattr(observer,"seed"):
                    observer.seed(numerator,mass)
            for start in range(lo,hi,640):
                end=min(hi,start+640)
                pv=p[:,start:end].index_select(0,order).view(8,64,-1)
                if cfg.DYNAMIC:
                    # Hardware EW reports the peak of each bank. Avoid zero gain.
                    gain=getattr(cfg,"P_TARGET",127.)/pv.amax((1,2),keepdim=True).clamp_min(1.e-7)
                else:
                    gain=torch.full((8,1,1),cfg.P_GAIN)
                pc=(pv*gain).round().clamp(0.,127.)
                coeff=(gain*vg).reciprocal()
                if integer_dots:
                    dots=torch._int_mm(pc.reshape(512,-1).to(torch.int8),vc[start:end].to(torch.int8))
                    assert dots.dtype==torch.int32
                    part=dots.view(8,64,128).float()*coeff
                else:
                    part=(pc@vc[start:end])*coeff
                if observer is not None:
                    observer.panel(pv,pc,gain,vv[start:end],vc[start:end],vg,undo)
                dm=(pc.sum(-1,keepdim=True)*vg)*coeff
                if pair_map:
                    use=torch.tensor(limits[sl])[:,None,None]>=(start//640+1-cfg.FIRST)
                    part=torch.where(use,part,pv@vv[start:end])
                    dm=torch.where(use,dm,pv.sum(-1,keepdim=True))
                    exposure+=use.flatten().long()*(end-start)
                elif cfg.LOCAL in (1,3):
                    peak=pv.amax((1,2),keepdim=True)
                    omitted=peak<=cfg.LOCAL_MIN
                    admit=(peak<=cfg.LOCAL_MAX)&(~omitted)&(cfg.LOCAL==1)
                    skip_count=int(omitted.sum())
                    skipped+=skip_count*64*(end-start)
                    part=torch.where(omitted,0.,torch.where(admit,part,pv@vv[start:end]))
                    dm=torch.where(omitted,0.,torch.where(admit,dm,pv.sum(-1,keepdim=True)))
                    exposure+=admit.flatten().long()*(end-start)
                else:
                    exposure+=end-start
                numerator+=part.reshape(512,128).index_select(0,undo)
                mass+=dm.reshape(512,1).index_select(0,undo)
            prediction=numerator/mass.clamp_min(1.e-20)
            pairs=exposure.repeat_interleave(64)[undo]
            quantized+=int(pairs.sum())
            if expected:
                window=first//512*512
                tile=first%512//128
                selected=torch.tensor([(i,tile) in expected.get(window,set()) for i in range(8*h,8*h+8)]).repeat_interleave(64)
                if targeted is not None:
                    chosen=targeted[first:last,8*h:8*h+8].T.reshape(-1)
                    assert (selected|~chosen).all()
                    selected=chosen
                pairs[selected]=0
                if selected.any():
                    s=raw[selected]*ascale[selected]*ks[h,None,:]
                    live=visible[selected]
                    s=s.masked_fill(~live,-1.e30).reshape(-1,ctx//256,256)
                    maxlog=s.amax(-1)
                    prob=(s-maxlog[:,:,None]).exp().masked_fill_(~live.view_as(s),0.)
                    weight=(maxlog-maxlog.amax(1,keepdim=True)).exp()
                    dot=torch.einsum("rsk,skd->rsd",prob.bfloat16().float(),vv.view(-1,256,128))
                    r=(dot*weight[:,:,None]).sum(1)/(prob.sum(2)*weight).sum(1)[:,None]
                    prediction[selected]=r
                    f[selected]=r
            if observer is not None:
                if hasattr(observer,"probabilities"):
                    observer.probabilities(raw,ascale,ks[h][None,:],center[idx,None],causal,
                                           g,visible,vv,selected if expected else None)
                observer.finish(f,prediction,mass,f_mass,pairs)
            surviving+=int(pairs.sum())
            pred=prediction.bfloat16().float().view(8,64,128)
            target=out[first:last,sl].transpose(0,1)
            def ss(x):
                return x.square().sum((1,2),dtype=torch.float64)
            loss[head]+=ss(pred-target)
            norm[head]+=ss(pred)
            approx[head]+=ss((prediction-f).view_as(pred))
            base_norm[head]+=ss(f.view_as(pred))
        print("P800_MIXED_REFERENCE_HEADS",8*(h+1), flush=True)
    per=(loss/norm).sqrt()
    alg=(approx/base_norm).sqrt()
    return dict(contract=("ew16" if cfg.HALF_LUT else "ew32")+"_interp_mixed_int8pv",l2=math.sqrt(float(loss.sum()/norm.sum())),
                checked_values=out.numel(), max_head_l2=float(per.max()),head_l2=per.tolist(),
                algorithm_l2=math.sqrt(float(approx.sum()/base_norm.sum())),
                algorithm_head_l2=alg.tolist(),fraction_skipped=skipped/valid_pairs,admission=cfg.LOCAL,
                fraction_after_repairs=surviving/valid_pairs,fraction_before_repairs=quantized/valid_pairs,v_gains=v_gains,budgets=caps,per_q_head=limits,head_layout=bool(pair_map))
