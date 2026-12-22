"""Round-trip the page/channel V weights of proposed centered mixed PV on CPU."""
import torch
import estimate


@torch.inference_mode()
def centered(job):
    root, rank, layer, ctx, count = job
    path = root / f"pv-r{rank}"
    x = estimate.load(path/f"rows-{layer}-{ctx}.pt")
    kv = estimate.load(path/f"cache-{layer}.pt")
    step = 64 if ctx==16384 else 1024
    idx = torch.arange(count)*8191//(count-1)
    b = ctx//512
    page = torch.arange(b)[None,:]
    last = ((idx+ctx-8192)//512)[:,None]
    edge = ((page == 0)|(page >= last))[...,None]
    valid = torch.arange(ctx)[None,:] <= idx[:,None]+ctx-8192
    ref = x["bf"][idx].float()
    out = {}
    stat = {}
    for g in range(2):
        def unpack(name):
            return kv[name][:b,g].permute(0,2,1,3).contiguous().view(ctx,128).float()
        k=unpack("k")
        v=unpack("v").view(b,512,128)
        sv=kv["sv"][g].float()
        hist=v[:16]
        c=(hist.mean((0,1))*15/16).round()
        peak=(v-c).abs().amax(1)
        fold=torch.where(peak>127,2.,1.)
        quant=(peak/127).clamp_min(1)
        stat[g]=[int((peak>127).sum()),int((peak>127).numel())]
        options = {
            "r7": (0*c, v),
            "center":(c, v-c),
            "clamp":(c, (v-c).clamp(-127,127)),
            "split":(c, ((v-c)/fold[:,None,:]).round()*fold[:,None,:]),
            "adjust":(c, ((v-c)/quant[:,None,:]).round()*quant[:,None,:]),
        }
        # Constrain one center per channel using already completed prefix only.
        limited = torch.minimum(torch.maximum(c,hist.amax((0,1))-127),hist.amin((0,1))+128)
        options["limit"]=(limited,(v-limited).clamp(-128,127))
        for h in range(g*8,g*8+8):
            val=(x["qc"][idx,h].float() @ k.T)/step
            if step==1024:
                val=val.round().clamp(-128,127)
            s=(x["qs"][idx,h,None]*(step/(128**.5))).half()
            z=(val.half().float()*s.float()).masked_fill(~valid,-torch.inf).view(count,b,512)
            peak=z.half().amax(2,True).clamp_min(-80.)
            mult=peak.float().exp()
            for shift in (4.84375,5.53125):
                off=peak-shift
                e=torch.where(edge,z.half()-off,(z-off.float()).half()).float().exp().half().float()
                chunks=e.view(count,-1,4,128).half()
                s0=(chunks[:,:,0]+chunks[:,:,1])+(chunks[:,:,2]+chunks[:,:,3])
                den=((s0.float().sum(-1,True)*.5).half().float()*2*mult).sum(1)
                if shift>5:
                    delta=torch.where((page%2).bool(),-127.4375,-127.5).half()[...,None]
                    code=(e.half()+delta).floor().clamp(-128,127).float()+128.
                    versions=("split","clamp","limit")
                else:
                    code=e.round().clamp(0,127)
                    versions=tuple(options)
                for name in versions:
                    center, value=options[name]
                    label=("two_" if shift>5 else "")+name
                    p=torch.where(edge,e,code).transpose(0,1).contiguous()
                    part=torch.bmm(p,value).transpose(0,1)
                    if name not in ("r7","center"):
                        for col in (torch.zeros_like(last[:,0]),last[:,0]):
                            ix=torch.arange(count)
                            part[ix,col]=torch.bmm(e[ix,col,None,:],v[col]-center).squeeze(1)
                    merged=(((part/512).half().float()*mult).sum(1)*512/den + center)*sv
                    out.setdefault(label,[]).append(merged.bfloat16().float())
    return dict(rank=rank,layer=layer,ctx=ctx,rows=count,overflows=stat,
                l2={k:estimate.l2(torch.stack(y,1),ref) for k,y in out.items()})


if __name__=="__main__":
    estimate.case=centered
    estimate.main()
