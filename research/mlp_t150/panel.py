"""Untimed all-layer audit on natural physical requests, retaining metrics only."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import mlp_reference as ref


out=Path("/reports")
prefill=[]
decode=[]
cache=[]
active=[]
snapshots=[]
pending=[]
rank=-1
checking=False


def begin(r,n):
    global rank,checking
    rank=r
    checking=n==2


def install():
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeSparseMoeBlock
    ctor=Qwen3MoeSparseMoeBlock.__init__
    def save(module,args,result):
        logits=result[0] if isinstance(result,tuple) else result
        if args[0].shape==(8192,2048) and checking:
            active.append(logits)
        elif args[0].shape==(1,2048) and torch.cuda.is_current_stream_capturing():
            pending.append(dict(logits=logits.clone(),x=args[0].clone(),w=module.weight))
    def init(self,*a,**kw):
        ctor(self,*a,**kw)
        self.gate.register_forward_hook(save)
    Qwen3MoeSparseMoeBlock.__init__=init


def bits(a,b):
    return int((a.contiguous().view(torch.uint8).flatten()!=b.contiguous().view(torch.uint8).flatten()).sum())


def compare_routes(logits,weights,ids,ixf):
    original,idx=ixf.moe_topk_softmax(logits.float(),8,renormalize=False)
    original=original/original.sum(-1,keepdim=True)
    prob=torch.softmax(logits.float(),dim=-1)
    order=torch.argsort(prob,dim=1,descending=True,stable=True)[:,:8]
    top=prob.gather(1,order)
    top=top/top.sum(-1,keepdim=True)
    return dict(frozen_ids=int((ids!=idx).sum()),frozen_weight_bytes=bits(weights,original),
                torch_ids=int((ids!=order).sum()),torch_weights_l2=ref.compare(weights,top))


def save_rows():
    target=out/f"panel-r{rank}.json"
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(rank=rank,pre=prefill,decode=decode,replays=len(snapshots)),allow_nan=False))
    tmp.replace(target)


def pre(args,outputs,weights,seq):
    """Reconstruct the original ordering separately for each real invocation."""
    from ixformer.inference import functions as ixf
    from qwen3_int8 import t150_moe as tm
    from qwen3_int8.int8_gemm import expert_row_tiles
    from portable.swiglu import swiglu_int8
    layer,codes,scales,ids,route_indices,dtype=args
    assert len(active)==1 and len(prefill)==seq
    route=compare_routes(active.pop(),weights,ids,ixf)
    inv,routes,cnt,x,xs,q,s,y=outputs
    inv=inv.flatten()
    _,ix,sizes,_=route_indices(ids,128)
    ix=ix.flatten().contiguous()
    pos=inv[ix.long()].long()
    assert torch.equal(cnt.flatten(),sizes.flatten())
    assert torch.equal(routes.long()[pos],ix.long())
    ec,es=tm.expand_expert_input(codes,scales,ix,8)
    g=tm.blocked_expert_gemm(ec,layer.w13_weight,es,layer.w13_weight_scale,
          expert_row_tiles(sizes,block_m=256),output_dtype=dtype,block_shape=tm.PREFILL_GATE_BLOCK_SHAPE,
          num_stages=tm.PREFILL_GATE_STAGES,num_warps=tm.PREFILL_GATE_WARPS,
          read_full_tiles=True,direct_tile_lookup=True,short_m=128)
    oq,os=swiglu_int8(g)
    old=tm.blocked_expert_gemm(oq,layer.w2_weight,os,layer.w2_weight_scale,
          expert_row_tiles(sizes,block_m=128),output_dtype=dtype,block_shape=tm.PREFILL_DOWN_BLOCK_SHAPE,
          num_stages=1,output_routes=ix,read_full_tiles=True)
    def reduce(v):
        return ixf.moe_output_reduce_sum(input=v.view(8192,8,2048),topk_weight=weights,scaling_factor=1.)
    result=reduce(y)
    sq,ss=q[pos],s[pos]
    diff=dict(x=bits(x[pos],ec),sx=bits(xs.flatten()[pos],es.flatten()),
              q=bits(sq,oq),s=bits(ss,os),down=bits(y,old),merged=bits(result,reduce(old)))
    c=SimpleNamespace(codes=codes,scales=scales,weights=weights,
        routes=ix,sizes=sizes.cpu(),g=g,w13_weight=layer.w13_weight,w13_weight_scale=layer.w13_weight_scale,
        w2_weight=layer.w2_weight,w2_weight_scale=layer.w2_weight_scale)
    tf32=torch.backends.cuda.matmul.allow_tf32
    try:
        stats=ref.verify(c,variant=(sq,ss,y,result),fail=False)
    finally:
        torch.backends.cuda.matmul.allow_tf32=tf32
    stats.pop("expert_l2")
    prefill.append(dict(chunk=seq//48,layer=seq%48,rows=65536,experts=int((sizes!=0).sum()),
                   diff_bytes=diff,routing=route,**stats))
    if seq%8==7 or seq==0:
        save_rows()
        print("MLP AUDIT",rank,len(prefill),max(stats['relative_l2'].values()),flush=True)


def remember(layer,x,s,ids,p):
    if torch.cuda.is_current_stream_capturing():
        assert len(pending)==1
        d=pending[0]
        d.update(layer=layer,codes=x.clone(),scales=s.clone(),ids=ids.clone(),p=p.clone())


def hidden(g,q,s):
    if torch.cuda.is_current_stream_capturing():
        pending[0].update(g=g.clone(),q=q.clone(),s=s.clone())


def ready(y,o):
    if torch.cuda.is_current_stream_capturing():
        d=pending.pop()
        d.update(y=y.clone(),o=o.clone())
        cache.append(d)


fields=("x","logits","codes","scales","ids","p","g","q","s","y","o")


def record():
    if not checking:
        return
    assert len(cache)==48 and len(snapshots)<127 and not pending
    # Executed on the same stream after replay, before any next overwrite.
    snapshots.append({k:torch.stack([d[k]for d in cache])for k in fields})


def original(x,w,s,sw,ids):
    from qwen3_int8 import t150_moe as tm
    op=getattr(tm._route_gemv_dot4,"original",tm._route_gemv_dot4)
    _,n,k=w.shape
    g=k==2048
    b,wps=(2,1)if g else (8,2)
    y=torch.empty((8,n),device=x.device,dtype=torch.bfloat16)
    op[(n//b*8,)](x,w,s,sw,ids,y,n,k,128,8,b,512 if g else 128,g,
                   num_warps=wps,enable_fp_fusion=False)
    return y


def projected(codes,weight,scales,sw,ids,broadcast):
    out=torch.empty((len(ids),weight.size(1)),dtype=torch.bfloat16,device=codes.device)
    for e in sorted(set(ids.cpu().tolist())):
        rows=(ids==e).nonzero().flatten()
        take=rows//8 if broadcast else rows
        out[rows]=ref.project(codes[take],weight[e],scales[take],sw[e])
    return out


def verify_decode(j,d,ixf):
    from portable.swiglu import swiglu_int8
    layer=cache[j]["layer"]
    w13,sw13=layer.w13_weight,layer.w13_weight_scale
    w2,sw2=layer.w2_weight,layer.w2_weight_scale
    logits=torch.cat([F.linear(xx,cache[j]["w"])for xx in d.x.split(1)])
    def one(x,s,p,idx):
        g=original(x,w13,s,sw13,idx)
        q,qs=swiglu_int8(g)
        y=original(q,w2,qs,sw2,idx)
        z=ixf.moe_output_reduce_sum(input=y.view(1,8,2048),topk_weight=p,scaling_factor=1.)
        return g,q,qs,y,z
    old=[torch.cat(o) for o in zip(*(one(x,s,p,i)for x,s,p,i in zip(
         d.codes.split(1),d.scales.split(1),d.p.split(1),d.ids.split(1))))]
    candidate=[d.g,d.q,d.s,d.y,d.o]
    ids=d.ids.flatten()
    gate=projected(d.codes,w13,d.scales,sw13,ids,True)
    q,s=ref.quant(ref.activate(gate))
    y=projected(q,w2,s,sw2,ids,False)
    ref_out=(y.float().reshape(127,8,2048)*d.p.float()[:,:,None]).sum(1).bfloat16()
    checks={}
    for name,a,b,t in zip(("g","q","s","down","merged"),candidate,old,(gate,q,s,y,ref_out)):
        a=a.reshape_as(t)
        err=(a.float()-t.float()).reshape(len(t),-1).norm(dim=1)
        norm=t.float().reshape(len(t),-1).norm(dim=1)
        per=err/norm.clamp_min(1e-30)
        checks[name]=dict(diff_bytes=bits(a,b),l2=ref.compare(a,t),worst=float(per.max()),
                          worst_row=int(per.argmax()))
    hidden=ref.compare(d.q.float()*d.s.reshape(-1,1),q.float()*s[:,None])
    return dict(layer=j,n=127,logits_bytes=bits(d.logits,logits),
                routing=compare_routes(logits,d.p,d.ids,ixf),checks=checks,restored_l2=hidden)


def finish():
    from ixformer.inference import functions as ixf
    if not checking:
        return
    assert len(prefill)==192 and not active and len(snapshots)==127
    for j in range(48):
        data=SimpleNamespace(**{k:torch.cat([s[k][j]for s in snapshots])for k in fields})
        decode.append(verify_decode(j,data,ixf))
        if j%4==3:
            save_rows()
            print("MLP AUDIT DECODE",rank,len(decode),flush=True)
    snapshots.clear()
    cache.clear()
