"""Untimed Decode check on the last graph replay of real model requests.

References run on CPU and do not feed the model. Paged data, page tables,
logits and text remain private. Only numerical errors and shapes are returned.
"""
import json
from pathlib import Path
from hashlib import sha256
import sys
import shutil

LAYERS=(0,15,31,47)
_SNAPS={}


def snapshot(turn,q,k,v,score,coeff,weights,product,out,counts,ids,lengths,scale):
    # Record only fixed graph buffers, never consult a device value in capture.
    if turn%48 not in LAYERS:
        return
    data=(q.codes,q.scales,score,coeff,weights,product,out,counts,ids,lengths)
    _SNAPS[turn]=([t.clone() for t in data],(k,v),scale)


def exponent(x):
    # Both the pair bridge and normalize_sm8 use this same polynomial.
    import torch
    y=(x*1.4426950408889634).clamp_min(-126.)
    i=y.floor()
    f=y-i
    base=torch.ldexp(torch.ones_like(f),i.to(torch.int32))
    return base*(1+f*(.6931471806+f*(.2402265070+f*(.0555041087+
           f*(.0096181291+f*.0013333558)))))


def l2(a,b):
    import torch
    assert a.shape==b.shape
    assert torch.isfinite(a.float()).all() and torch.isfinite(b.float()).all()
    x=a.double()
    y=b.double()
    return float((x-y).norm()/y.norm().clamp_min(1.e-20))


def accumulate(t):
    import torch
    out=torch.zeros_like(t[...,0])
    for col in t.unbind(-1):
        out+=col
    return out


def check(item,n):
    import torch
    (q,qs,score,coeff,weights,got,out,counts,ids,length),kv,scale=item
    q,qs,score,coeff,weights,got,out,counts,ids,length=[
        z.detach().cpu().contiguous() for z in (q,qs,score,coeff,weights,got,out,counts,ids,length)]
    k,v=kv
    kk,ks,vv,vs=[z.detach().cpu().contiguous() for z in (k.codes,k.scales,v.codes,v.scales)]
    assert int(length.item())==n+127
    assert kk.shape==vv.shape==(260,128,4,128)
    assert q.dtype==kk.dtype==vv.dtype==torch.int8
    assert score.dtype==coeff.dtype==torch.float16 and out.dtype==torch.bfloat16
    assert weights.dtype==got.dtype==counts.dtype==torch.float32
    assert counts.shape==(260,128)
    counts_ref=torch.zeros_like(counts)
    for j in range((n+254)//128):
        pg=int(ids.view(-1)[j])
        assert 0<=pg<260
        counts_ref[pg,:min(128,n+127-128*j)]+=1
    assert torch.equal(counts,counts_ref)
    slots=counts[:,None,None,:]
    live=slots>0
    # An unvisited page may contain stale scores. Do not even include such
    # positions when comparing the score buffer.
    dot=torch.bmm(q.view(4,8,128).int(),kk.permute(2,3,0,1).reshape(4,128,-1).int())
    unit=dot.view(4,8,260,128).permute(2,0,1,3).float()
    ref=(unit/160000.).half().float()
    actual=score.view_as(ref).float()
    valid=live.expand_as(ref)
    sq=l2(actual[valid],ref[valid])
    # Restore QK units *after* rounding to FP16. Q scale is per query head,
    # K and V scales are indexed by physical page, slot and KV head.
    ks=ks.view(260,128,4).permute(0,2,1).unsqueeze(2)
    vs=vs.view(260,128,4).permute(0,2,1).unsqueeze(2)
    logits=(ref*160000.)*(qs.view(1,4,8,1)*scale)*ks
    logits=logits.masked_fill(~live,-65504.)
    top=logits.amax(-1)
    p=exponent(logits-top[...,None]).masked_fill(~live,0.)
    mass_lanes=torch.zeros((*p.shape[:-1],16))
    for offset in range(0,128,32):
        z=(p[...,offset:offset+32]*slots[...,offset:offset+32])
        mass_lanes+=z[...,:16]+z[...,16:]
    mass=accumulate(mass_lanes)
    raw=exponent(top-top.amax(0,keepdim=True))
    inner=raw*mass
    lanes=torch.zeros(4,8,16)
    for offset in range(0,260,16):
        w=inner[offset:offset+16].permute(1,2,0)
        lanes[...,:w.shape[-1]]+=w
    normalizer=accumulate(lanes).clamp_min(1.)
    page_weights=raw*(1./normalizer).unsqueeze(0)
    codes=(p.half().float()*slots).half()
    operand=(codes.float()*vs.masked_fill(~live,0.)).half()
    p16=coeff.view(4,8,260,128).permute(2,0,1,3)
    pw=weights.view(4,8,260).permute(2,0,1)
    # INT8 V codes convert exactly to FP16. The two FP16 operands expand
    # losslessly to float on CPU to accumulate the matrix product in FP32.
    value=vv.permute(0,2,1,3).half().float()
    def product(pages,w):
        products=(pages.float()@value)*w[...,None]
        partial=torch.zeros(33,4,8,128)
        for t in range(8):
            panel=products[t::8]
            partial[:len(panel)]+=panel
        result=torch.zeros(4,8,128)
        for part in partial:
            result+=part
        return partial.view(33,32,128).transpose(0,1),result.bfloat16()
    ref_parts,y=product(operand,page_weights)
    pv_only,y_pv=product(p16,pw)
    result=dict(token=int(length.item()),pages=int((counts[:,0]>0).sum()),
                words=out.numel(),qk_l2=sq,operand_l2=l2(p16,operand),weights_l2=l2(pw,page_weights),
                pv_l2=l2(got,pv_only),merged_pv_l2=l2(out.view_as(y_pv),y_pv),
                end_part_l2=l2(got,ref_parts),end_l2=l2(out.view_as(y),y),
                bf16_diffs=int((out.view_as(y)!=y).sum()))
    assert result["words"]==4096 and result["pages"]==n//128+1
    return result


def inspect(n):
    import torch
    old=torch.get_num_threads()
    try:
        torch.set_num_threads(min(old,4))
        torch.cuda.synchronize()
        chosen={turn%48:x for turn,x in _SNAPS.items()
                if int(x[0][-1].detach().cpu().item())==n+127}
        assert set(chosen)==set(LAYERS),(n,len(_SNAPS),len(chosen))
        return {str(idx):check(chosen[idx],n) for idx in LAYERS}
    finally:
        torch.set_num_threads(old)


def verify(engine,ask,rpc,report,args,prompt):
    from p800_portable_progress import publish
    from length_driver import ROOT,STEM,CONTEXTS,numbers
    assert args.arm=="portable" and report["effective_graph_mode"]=="FULL_DECODE_ONLY"
    key=sha256((ROOT/"long_variant"/(STEM+".xpubin")).read_bytes()).hexdigest()
    doc=dict(tag="untimed-decode",mode=report["effective_graph_mode"],k640=key,
             board=sha256(report["device_uuid"].encode()).hexdigest()[:12],done=False,
             live=report.get("live_decode_capture"),cases={})
    for idx,n in enumerate(CONTEXTS):
        row=ask(prompt[:n],idx,"candidate")
        proof=numbers(row,n,"candidate",key)
        (test,)=rpc(engine,"read_active_output",n)
        max_err=max(x["end_l2"] for x in test.values())
        print("PX_NUMERIC",n,max_err,max(x["pv_l2"] for x in test.values()),flush=True)
        doc["cases"][n]=dict(layers=test,graphs=proof["graphs"],forced=proof["forced"],
                            int8_qk=proof["int8_qk"])
        publish(args.output,doc)
    doc["done"]=True
    publish(args.output,doc)


def stage(trial,label):
    from stage_lengths import replace
    folder=trial/label
    worker=trial/"portable_timeline_worker.py"
    text=replace(worker.read_text(),"    def read_p800_qk_pipeline_capture(self):",
          '''    def read_active_output(self,n):
        import decode_verify
        return decode_verify.inspect(n)

    def read_p800_qk_pipeline_capture(self):''')
    model=folder/"model_timeline.py"
    src=replace(model.read_text(),"        lengths.measure(ask,report,args,prompt)",
        "        from decode_verify import verify\n        verify(engine,ask,rpc,report,args,prompt)")
    path=folder/"shared/quant_attention/kunlun_decode.py"
    native=replace(path.read_text(),"            _PV_SINGLE_CAPTURE_CALLS += int(unified)",
          '''            import decode_verify
            decode_verify.snapshot(_PV_SINGLE_CAPTURE_CALLS,q,k,v,score,p16,weights,product,
                                   out,counts,page_ids,lengths,scale)
            _PV_SINGLE_CAPTURE_CALLS += int(unified)''')
    for p,c in [(folder/worker.name,text),(model,src),(path,native)]:
        compile(c,str(p),"exec")
        p.write_text(c)
    shutil.copyfile(Path(__file__),folder/"decode_verify.py")


if __name__=="__main__":
    stage(Path(sys.argv[1]),sys.argv[2])
