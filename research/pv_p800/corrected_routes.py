"""Offline A/B/C screen on matched physical P800 banks after loader correction.

The reference is the same INT8 QK, LUT and causal rule followed by FP16 PV.
Do not use the score model's outputs to choose masks. Use an independent
calibration prompt. Only the all-row, same-implementation replay is acceptance.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import math

import torch

from algorithm import KEY, VALUE, table
from pv_rounding import fast_weights


def measure(frame,layer,sk,sv,banks):
    q,k,v,qs,ks=(frame[key] for key in ("q","k","v","qs","ks"))
    assert q.dtype==k.dtype==torch.int8 and k.shape==(4,32768,128)
    index=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    order=index[torch.argsort(frame["inverse"].flatten().long())].view(-1,64)
    anchors=frame["center"].view(4096,64)
    assert (anchors==anchors[:,:1]).all()
    flags=torch.zeros((32,64),dtype=torch.bool)
    for window,tiles in frame["repair_plan"]:
        for h,t in tiles:
            flags[h,window//128+t]=True
    stats=defaultdict(lambda:[0.,0.,0.,0.,0.])
    heads=[]
    cols=torch.arange(32768)[None,:]
    nvalid=0
    actual=frame["output"].transpose(0,1).reshape(-1,128)
    for head in range(4):
        value=v[head].half().float()
        keys=k[head].float()
        orig=keys*ks[head,:,None]
        kstep=sk[layer,head]
        statk=(orig/kstep).round().clamp(-127,127)
        s=sv[layer,head]
        acode=(value/s).round().clamp(-127,127)
        ac=(acode[:8192].mean(0)*.9375).round()
        static=(acode-ac).clamp(-128,127)*s+ac*s
        prefix=value[256:8192]
        center=prefix.mean(0)
        step=(prefix-center).abs().amax(0).clamp_min(1.e-6)*(1.4/127.)
        channel=((value-center)/step).round().clamp(-128,127)*step+center
        head_gain=max(1,min(127,math.floor(112./float(prefix.abs().max().clamp_min(1.e-5)))))
        single=(value*head_gain).round().clamp(-128,127)/head_gain
        hg=112./float(prefix.abs().max().clamp_min(1.e-5))
        uncapped=(value*hg).round().clamp(-128,127)/hg
        heads.append(dict(head=head,vg=head_gain,unlimited=hg,pre_center=float(center.norm()),
                          v_static_clip=float((value.abs()>s*127).float().mean()),
                          k_static_clip=float((orig.abs()>kstep*127).float().mean()),
                          v_prefix_clip=float(((value-center).abs()>step*127).float().mean())))
        for b in range(banks):
            window=(13*b+3*head)%16
            segment=(5*b+2*head+b//16)%8
            bank=(b+3*head+b//8)%8
            j=(window*32+head*8+segment)*8+bank
            rows=order[j]
            assert (rows//65536==head).all()
            keep=~flags[rows//8192,rows%8192//128]
            pos=rows%8192+24576
            end=int(pos.min())//512*512
            live=cols<=pos[:,None]
            qc=q.reshape(-1,128)[rows].float()
            qstep=qs.reshape(-1,1)[rows]
            raw=qc@keys.T
            stable=torch.softmax((raw*qstep*ks[head,None,:]).masked_fill(~live,-torch.inf),1)@value
            output=actual[rows].float()
            tail=cols>=end
            factor=float(frame["factors"][head])
            p=fast_weights(raw,qstep,ks[head,None,:],anchors[j,0],tail,math.log(factor),live)
            p[:,end:]*=factor
            valid=p.sum(1)>0
            assert (valid|~keep).all()
            p[~keep]=0.
            den=p.sum(1,keepdim=True)
            den[~keep]=1.
            num=p@value
            fp=num/den
            fp[~keep]=stable[~keep]
            nvalid+=int(keep.sum())
            total=float((pos+1).sum())

            def record(name,y,truth,work):
                x=stats[name]
                err=float((y-truth).square().sum(dtype=torch.float64))
                norm=float(truth.square().sum(dtype=torch.float64))
                assert math.isfinite(err) and math.isfinite(norm)
                x[0]+=err
                x[1]+=norm
                x[2]+=float(work)
                x[3]+=total
                x[4]=max(x[4],math.sqrt(err/max(norm,1.e-20)))

            record("device_vs_stable",output,stable,0)
            record("actual_vs_fp",output,fp,0)
            # Static K must fold the channel scale into Q and requantize Q.
            # Never switch to floating QK. FP32 emulates the exact integer
            # dot product since 128*128*128 < 2**24.
            refold=qc*qstep*kstep
            qs2=refold.abs().amax(1,keepdim=True).clamp_min(1.e-8)/127
            sq=(refold/qs2).round().clamp(-127,127)
            alt=torch.softmax(((sq@statk.T)*qs2).masked_fill(~live,-torch.inf),1)@value
            record("A_static_k_from_w8_codes",alt,stable,total)
            # Protect the first bank of keys, incomplete panels and causal tail.
            n=end//640-1
            high=(n+1)*640
            work=n*640*int(keep.sum())
            x=p[:,640:high].reshape(64,n,640).transpose(0,1).contiguous()
            true=x@value[640:high].view(n,640,128)
            peak=x.amax((1,2),keepdim=True)
            mean=x.mean((1,2),keepdim=True).clamp_min(1.e-30)
            def encode(mx,levels=127,phase=0):
                scale=mx.clamp_min(1.e-7)/levels
                z=x/scale
                if phase:
                    z=z+(((torch.arange(640)*5)%16)+.5)/16-.5
                return z.round().clamp(0,levels)*scale
            w=encode(peak)

            def test(tag,codes,verts,offset=0.,both=True,policy=False):
                delta=codes@verts[640:high].view(n,640,128)-true
                dm=(codes-x).sum(2,keepdim=True)

                def deliver(name,mask,coverage):
                    err=delta if mask is None else delta*mask
                    diff=dm if mask is None else dm*mask
                    err=err.sum(0)
                    diff=diff.sum(0)
                    out=(num+err)/(den+diff).clamp_min(1.e-20)
                    out[~keep]=stable[~keep]
                    record(name+"/coded",out,fp,coverage)
                    if both:
                        # Exact denominator requires a reduction or an
                        # independent consumer. It is not free on P800.
                        out=fp+(err-diff*offset)/den
                        record(name+"/exact",out,fp,coverage)
                deliver(tag,None,work)
                if not policy:
                    return
                for cap in [1,2,3,4,6,8,12,16,24]:
                    active=torch.arange(n).view(-1,1,1)<cap
                    deliver(f"{tag}_first{cap}",active,work*float(active.sum())/n)
                for kind,masks in [
                    ("peak",[(i,peak<2.**i) for i in (-10,-8,-7,-6,-5,-4,-3,-2)]),
                    ("contrast",[(i,peak<mean*i) for i in (32,64,128,192,256,384)])]:
                    for v0,active in masks:
                        deliver(f"{tag}_{kind}{v0}",active,work*float(active.sum())/n)

            test("A_v",x,static,both=False)
            test("A_vp",w,static,ac*s)
            test("B_v",x,channel,both=False)
            test("B_vp",w,channel,center,policy=True)
            test("C_head",w,single,policy=True)
            test("C_uncapped",w,uncapped,policy=True)
            test("C_only_p",w,value,center)
            test("C_stratified",encode(peak,phase=1),channel,center)
            test("C_255",encode(peak,levels=255),channel,center)
            for grain in [1,8,32]:
                arr=x.view(n,64//grain,grain,640)
                step_g=arr.amax((2,3),keepdim=True).clamp_min(1.e-7)/127
                code=((arr/step_g).round().clamp(0.,127.)*step_g).view_as(x)
                test(f"C_querygroup{grain}",code,channel,center)
            for grain in [2,4,n]:
                length=((n+grain-1)//grain)*grain
                peaks=torch.nn.functional.pad(peak.flatten(),(0,length-n)).view(-1,grain)
                shared=peaks.amax(1,keepdim=True).expand_as(peaks).reshape(-1,1,1)[:n]
                test(f"C_shared{grain if grain<n else 'all'}",encode(shared),channel,center)
    return dict(nvalid=nvalid,nbank=banks*4,heads=heads,repaired_tiles=int(flags.sum()),metrics=dict(stats))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("live-tensors"))
    p.add_argument("--layers",type=int,nargs="+",default=list(range(48)))
    p.add_argument("--banks",type=int,default=4)
    p.add_argument("--output",type=Path,default=Path("abc.json"))
    args=p.parse_args()
    assert 1<=args.banks<=128
    sk=table("keyScale1/dev_k.json",KEY,"ranks","scale")
    sv=table("vcal1/dev_scale.json",VALUE,"rows","quantized")
    torch.set_num_threads(4)
    out={}
    for layer in args.layers:
        frame=torch.load(args.input/f"tail-layer-{144+layer}.pt",map_location="cpu",weights_only=True)
        summary=measure(frame,layer,sk,sv,args.banks)
        out[layer]=summary
        print("CAL_SCREEN",layer,summary["repaired_tiles"],summary["nvalid"],
              [round(math.sqrt(summary["metrics"][x][0]/max(summary["metrics"][x][1],1.e-20)),5)
               for x in ["device_vs_stable","A_vp/exact","B_vp/coded","C_head/coded"]])
        args.output.write_text(json.dumps(out,allow_nan=False))


if __name__=="__main__":
    main()
