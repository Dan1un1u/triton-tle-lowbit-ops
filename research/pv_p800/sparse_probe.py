"""Replay targeted 128-row repairs after grouping risky rows by shared KV head.

Research-only side probe. Timing excludes the host construction of indices,
but includes query gathering, all split matrices, final reduction and scatter.
The dense and sparse algorithms intentionally differ on otherwise safe rows.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os

import torch
import triton
import triton.language as tl

from probe_history import setup, full, SYMBOL, NATIVE, STEM, cal, SdnnKernel, _mixed_launch, measure
from compact_live import _select_repairs_vectorized
from pv_features import direct_heads, recent_layer, POLICY
from pv_repair import grouped
from pv_reduction import scatter
from bank_replay import delta


from triton.experimental import tle
import pv_sparse_raw as raw


@triton.jit
def gather_native(Q,QS,Pos,AQ,Steps,HS:tl.constexpr,TS:tl.constexpr):
    tle.raw.call(raw.pv_fetch_rows,(Q,QS,Pos,AQ,Steps,tl.full((),HS,tl.int32),
                                  tl.full((),TS,tl.int32),tl.program_id(0)))


@triton.jit
def write_native(Scratch,Pos,Counts,Out):
    tle.raw.call(raw.pv_store_rows,(Scratch,Pos,Counts,Out,tl.program_id(0)))


@triton.jit
def make_mask(Loc,Masks):
    tle.raw.call(raw.pv_build_mask,(Loc,Masks,tl.program_id(0)))


@triton.jit
def gather_rows(Q, QS, Packed, Scaled, Addresses, HEAD:tl.constexpr, TOKEN:tl.constexpr, G:tl.constexpr):
    j=tl.program_id(0)*G+tl.arange(0,G)
    d=tl.arange(0,128)
    loc=tl.load(Addresses+j)
    head=loc%32
    token=loc//32
    q=tl.load(Q+(head*HEAD+token*TOKEN)[:,None]+d[None,:])
    step=tl.load(QS+head*8192+token)
    tl.store(Packed+j[:,None]*128+d[None,:],q)
    tl.store(Scaled+j,step*160000.)


@triton.jit
def recompute(Q,K,V,QS,KS,Heads,Masks,Num,Peak,Mass,
              NK:tl.constexpr, SPLITS:tl.constexpr, BQ:tl.constexpr, BK:tl.constexpr):
    lane=tl.program_id(1)
    seg=tl.program_id(2)
    h=tl.load(Heads+lane).to(tl.int32)
    r=tl.arange(0,BQ)
    t=tl.arange(0,BK)
    d=tl.arange(0,128)
    base=(lane*SPLITS+seg)*BQ
    first=seg*BK
    a=tl.load(tl.make_block_ptr(Q+lane*BQ*128,(BQ,128),(128,1),(0,0),(BQ,128),(1,0)))
    x=tl.load(tl.make_block_ptr(K+h*NK*128,(NK,128),(128,1),(first,0),(BK,128),(1,0)))
    qs=tl.load(QS+lane*BQ+r)
    ks=tl.load(KS+h*NK+first+t)
    raw=tl.dot(x,tl.trans(a),out_dtype=tl.int32)
    scaled=(raw.to(tl.float32)*qs[None,:])*ks[:,None]
    m=tl.where(seg<SPLITS-32,0,lane*32+seg-SPLITS+33)
    live=tl.load(tl.make_block_ptr(Masks+m*BK*BQ,(BK,BQ),(BQ,1),(0,0),(BK,BQ),(1,0)))
    score=scaled+(live-1.)*10000.
    peak=tl.max(score,axis=0)
    p=tl.exp(score-peak[None,:])*live
    tl.store(Peak+base+r,peak)
    tl.store(Mass+base+r,tl.sum(p,axis=0))
    v=tl.load(tl.make_block_ptr(V+h*NK*128,(NK,128),(128,1),(first,0),(BK,128),(1,0)))
    mat=tl.dot(tl.trans(p.to(tl.bfloat16)),v,out_dtype=tl.float32)
    tl.store(tl.make_block_ptr(Num+base*128,(BQ,128),(128,1),(0,0),(BQ,128),(1,0)),mat)


@triton.jit
def unpack(Scratch, Loc, Valid, Out, G:tl.constexpr):
    j=tl.program_id(0)*G+tl.arange(0,G)
    d=tl.arange(0,128)
    count=tl.load(Valid+j//128)
    address=tl.load(Loc+j)
    index=(j%128)*32+j//128
    x=tl.load(Scratch+index[:,None]*128+d[None,:])
    allowed=j%128<count
    tl.store(Out+address[:,None]*128+d[None,:],x,allowed[:,None])


def plan_from_mask(mask):
    assert mask.shape==(8192,32)
    heads=[]
    chunks=[]
    valid=[]
    for h in range(4):
        points=torch.nonzero(mask[:,8*h:8*h+8],as_tuple=False)
        for batch in torch.split(points[:,0]*32+points[:,1]+h*8,128):
            n=batch.numel()
            if n:
                valid.append(n)
                heads.append(h)
                chunks.append(torch.cat([batch,batch[-1:].expand(128-n)]))
    assert len(heads)>0
    return torch.tensor(heads,dtype=torch.int32),torch.stack(chunks).int(),torch.tensor(valid,dtype=torch.int32)


def build(q,k,v,qs,ks,meta,out):
    heads,loc,valid=(m.cuda() for m in meta)
    lanes=heads.numel()
    assert 0<lanes<=32 and out.is_contiguous()
    nk=k.shape[1]
    assert nk in (24576,32768) and k.is_contiguous() and v.is_contiguous()
    positions=meta[1].view(lanes,1,128)//32
    mask=(torch.arange(8192).view(1,8192,1)<=positions).float()
    masks=torch.empty((1+lanes*32,256,128),device=q.device,dtype=torch.float32)
    masks[0].fill_(1.)
    split=nk//256
    staging=torch.empty_like(out)
    aq=torch.empty((lanes,128,128),device=q.device,dtype=torch.int8)
    steps=torch.empty((lanes,128),device=q.device,dtype=torch.float32)
    nums=torch.empty((lanes,split,128,128),device=q.device,dtype=torch.float32)
    peaks=torch.empty((lanes,split,128),device=q.device,dtype=torch.float32)
    masses=torch.empty_like(peaks)
    temp_heads=torch.arange(lanes,device=q.device,dtype=torch.int32)
    temp_tiles=torch.zeros_like(heads)
    opts=dict(enable_fp_fusion=False,num_stages=1)
    def prepare():
        gather_native[(lanes*4,)](q,qs,loc,aq,steps,*q.stride()[:2],**opts)
        if _check:
            torch.cuda.synchronize()
            print("OK GATHER",flush=True)
        make_mask[(lanes*128,)](loc,masks,**opts)
        if _check:
            torch.cuda.synchronize()
            print("OK MASK",flush=True)
    def compute():
        recompute[(1,lanes,split)](aq,k,v,steps,ks,heads,masks,nums,peaks,masses,nk,split,128,256,
                                   exp_range="-72:48",isCloseMemoryAsync=True,**opts)
    def combine():
        scatter(lanes,temp_heads,temp_tiles,nums,peaks,masses,staging,128,False,3)
    def restore():
        write_native[(lanes*4,)](staging,loc,valid,out,**opts)
    def run():
        prepare()
        compute()
        combine()
        if _check:
            torch.cuda.synchronize()
            print('OK SUM',flush=True)
        restore()
    _check=bool(os.environ.get("P800_BOUNDS_CHECK", "1")=="1")
    def inspect():
        nonlocal _check
        _check=False
        assert torch.equal(masks[1:].cpu().view_as(mask),mask)
        lookup=loc.cpu().flatten().long()
        qcpu=q.cpu()
        u=aq.cpu().view(-1,128)==qcpu[lookup%32,lookup//32]
        v=steps.cpu().flatten()==(qs.cpu().reshape(32,8192)[lookup%32,lookup//32]*160000.)
        target=staging.cpu()[:128,:lanes].permute(1,0,2)
        scratch=out.cpu().reshape(-1,128)[lookup].view(lanes,128,128)
        ok=torch.arange(128)[None,:]<valid.cpu()[:,None]
        for id in sorted(set((0,min(2,lanes-1),lanes-1))):
            target_loc=int(lookup[id*128])
            token=target_loc//32
            head=target_loc%32
            kv_head=head//8
            r=(k[kv_head].cpu().float()@qcpu[head,token].float())*qs[head,token].cpu()*ks[kv_head].cpu()
            r[token+nk-8192+1:]=-1.e30
            z=r.view(split,256)
            peak=z.amax(1)
            prob=(z-peak[:,None]).exp()
            prob[peak==-1.e30]=0.
            got=peaks[id,:,0].cpu()
            got=got.clone()
            got[got < -1.e3]=-1.e30
            good=(peak!=-1.e30)&(got!=-1.e30)
            print('PEAK',id,head,token,float(peak.max()),float(got.max()),int((~good).sum()),int(((peak==-1.e30)!=(got==-1.e30)).sum()),
                  float((got[good]-peak[good]).abs().max()),float((prob.sum(1)-masses[id,:,0].cpu()).abs().max()),flush=True)
        print('DETAIL',int((~u).sum()),int((~v).sum()),int((target[ok]!=scratch[ok]).sum()),
            torch.isfinite(nums).all().item(),float(peaks.min()),float(peaks.max()),float(masses.min()),float(masses.max()),flush=True)
    run.check=inspect
    run.stages=(prepare,compute,combine,restore)
    return run


def probe(file,index,op,breakdown=False):
    state=torch.load(file,map_location='cpu',weights_only=True)
    q,k,v,qs,ks=(state[key].cuda() for key in ('q','k','v','qs','ks'))
    ctx=k.shape[1]
    assert ctx==(1+index//48)*8192 and ctx>=24576 and POLICY==29
    y=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    layer=index%48
    cal.HEAD_ROWS=direct_heads(layer)
    original=full._native_kernel
    hook={}
    def select(symbol,device):
        if symbol!=NATIVE:
            return original(symbol,device)
        def call(*args,clusters,cores):
            assert args[12]==0
            hook['mass'],hook['peak']=args[7],args[9]
            op(*args,clusters=clusters,cores=cores)
        return _mixed_launch(call,device,ctx,224)
    full._native_kernel=select
    try:
        job=full.build_compact(q,k,v,qs,ks,y,flags,SYMBOL,layer=layer,
                               certified_v_gain=True,refine_peak=recent_layer(layer,ctx))
    finally:
        full._native_kernel=original
    job(True)
    plan=_select_repairs_vectorized(flags.cpu())
    if not plan:
        return dict(n=0)
    before=y.cpu()
    low=.05*2**(-job.p_shift)
    m=hook['mass'].cpu().view(512,512)
    peak=hook['peak'].cpu().view(-1,1)
    danger=~((m>=low)&(m>0)&(m<1.e20))|((~((peak>=0)&(peak<64000)))&(m>=64000))
    inv=job.shift_reference[1].cpu().long().flatten()
    mask=danger.flatten()[inv].view(16,4,8,8,64).permute(0,2,4,1,3).reshape(8192,32)
    full_plan=torch.zeros_like(mask)
    for start,tiles in plan:
        for h,t in tiles:
            full_plan[start+128*t:start+128*(t+1),h]=True
    assert torch.equal(full_plan.view(64,128,32).any(1),mask.view(64,128,32).any(1))
    metadata=plan_from_mask(mask)
    n=int(full_plan.sum())//128
    rows=int(mask.sum())
    lanes=metadata[0].numel()
    assert rows and sum(metadata[2].tolist())==rows
    if lanes>32:
        return dict(n=n,rows=rows,lanes=lanes)
    full_out=y.clone()
    small_out=y.clone()
    dense=grouped(q,k,v,qs,ks,plan,full_out,bucketed=True)
    compact=build(q,k,v,qs,ks,metadata,small_out)
    dense()
    compact()
    compact.check()
    ref=full_out.cpu()
    cur=small_out.cpu()
    assert torch.isfinite(ref).all() and torch.isfinite(cur).all()
    assert torch.equal(before[~mask],cur[~mask])
    for h in range(4):
        where=mask.clone()
        where[:,:8*h]=False
        where[:,8*h+8:]=False
        if where.any():
            print("LOCAL",h,int(where.sum()),delta(cur[where],ref[where]),flush=True)
    bad=delta(cur[mask],ref[mask])
    changes=int((cur[mask]!=ref[mask]).sum())
    cross=delta(cur,ref)
    calls={'dense':dense,'compact':compact}
    if breakdown:
        calls.update(dict(zip(('pack','qkpv','sum','write'),compact.stages)))
    times=measure(calls)
    full_out.copy_(y)
    small_out.copy_(y)
    dense()
    compact()
    check=small_out.cpu()
    if not (torch.equal(full_out.cpu(),ref) and torch.equal(check,cur)):
        print('REREAD',index,n,lanes,int((full_out.cpu()!=ref).sum()),int((check!=cur).sum()),
              int((check[~mask]!=cur[~mask]).sum()),int((~check.isfinite()).sum()),changes,bad,cross,flush=True)
        raise ValueError("unstable replay")
    print('TIMES',index,{k:round(v['ms'],4) for k,v in times.items()},flush=True)
    print("SPARSE",index,n,rows,lanes,changes,round((bad[0]/bad[1])**.5,6),round((cross[0]/cross[1])**.5,6),
        round(times['dense']['ms'],4),round(times['compact']['ms'],4),flush=True)
    return dict(n=n,rows=rows,lanes=lanes,different=changes,
                protected_l2=bad,delta=cross,times=times,other_unchanged=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ids',type=int,nargs='+',default=list(range(144,192)))
    p.add_argument('--breakdown',action='store_true')
    args=p.parse_args()
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    op=SdnnKernel(STEM,Path('long_variant')/(STEM+'.xpubin'))
    output=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                binary=sha256(op.blob).hexdigest(),policy=POLICY,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.ids:
            output['rows'][i]=probe(args.input/f'tail-layer-{i}.pt',i,op,args.breakdown)
            args.out.write_text(json.dumps(output,allow_nan=False))
