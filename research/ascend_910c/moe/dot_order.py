"""Diagnose BF16 router reduction order. Only emit aggregated mismatches.

Apply the same permutation of K to both operands on private replay inputs.
Each request is a single-row router matmul. None of these temporary copies
enter the model or the reported timing.
"""
import torch


def survey(method,x,w,ref,dot):
    assert method=="v2048" and x.shape[1]==2048
    device=x.device
    ar=torch.arange(2048,dtype=torch.int64)
    orders={"normal":ar,"reverse":ar.flip(0)}
    for stride in (16,32,64,128,256,512):
        orders[f"flip{stride}"]=ar.reshape(-1,stride).flip(0).flatten()
        orders[f"interleave{stride}"]=ar.reshape(2,-1,stride).transpose(0,1).flatten()
    for i in range(1,16):
        orders[f"start{i}"]=ar.roll(-128*i)
    result={}
    for name,index in orders.items():
        i=index.to(device)
        a=x.index_select(1,i).contiguous()
        b=w.index_select(1,i).contiguous()
        test=torch.cat([dot(method,row,b) for row in a.split(1)]).cpu()
        mismatch=(test.view(torch.int16)!=ref.view(torch.int16)).reshape(-1,8,16)
        result[name]=mismatch.sum((0,2)).tolist()
    rotations={}
    for step in range(16):
        rotations[step]=sum(result[f"start{k}" if k else "normal"][core]
                            for core in range(8) for k in [(step*core)%16])
    return dict(rows=len(x),by_block=result,rotation=rotations)

def diagnose(dot,device):
    """Distinguish accumulation orders with finite cancellation probes.

    Each column has two exactly cancelling BF16 terms separated by small
    values. Moving the first K block changes what survives a large partial
    sum. The two operand permutations are the same. x is all ones.
    The diagnostic is separate from the real inputs used for statistics.
    """
    gen=torch.Generator().manual_seed(2517)
    x=torch.ones(1,2048,dtype=torch.bfloat16,device=device)
    y=torch.randint(-32,33,(10,128,2048),generator=gen).bfloat16()
    keys=torch.randint(0,2048,(10,128),generator=gen)
    second=(keys+torch.randint(32,2016,(10,128),generator=gen))%2048
    y.scatter_(2,keys[:,:,None],2.**31)
    y.scatter_(2,second[:,:,None],-2.**31)
    assert (keys!=second).all()
    y=y.to(device)
    ref=torch.cat([dot("base",x,w) for w in y.unbind(0)])
    assert torch.equal(ref,torch.cat([dot("base",x,w) for w in y.unbind(0)]))
    ix=torch.arange(2048)
    rules={}
    for step in range(128):
        rules["rot"+str(step)]=ix.roll(-step*16)
    for size in (16,32,64,128,256,512):
        view=ix.reshape(-1,size)
        rules["reverse"+str(size)]=view.flip(0).reshape(-1)
        for chunks in (2,4,8,16):
            if 2048%(chunks*size):
                continue
            a=view.reshape(chunks,-1,size).transpose(0,1)
            rules[f"interleave-{chunks}-{size}"]=a.reshape(-1)
            rules[f"fold-{chunks}-{size}"]=a.flip(1).reshape(-1)
    from itertools import permutations
    for perm in permutations(range(4)):
        rules["k512-"+"".join(str(i) for i in perm)]=ix.reshape(4,512)[list(perm)].flatten()
    variants={}
    for name in ("vsnake","vweave"):
        current=torch.cat([dot(name,x,w) for w in y.unbind(0)])
        variants[name]=(current!=ref).reshape(10,8,16).sum((0,2)).tolist()
    mismatches=[]
    for rule in rules.values():
        wset=y.index_select(2,rule.to(device))
        out=torch.cat([dot("v2048",x,w) for w in wset.unbind(0)])
        mismatches.append((ref!=out).reshape(10,8,16).sum(0))
    errors=torch.stack(mismatches).cpu().int()
    totals=errors.sum(2)
    detail=[]
    for core in range(8):
        best=int(totals[:,core].min())
        names=[key for k,key in enumerate(rules) if totals[k,core].item()==best]
        detail.append(dict(minimum=best,best_rules=names[:12],ties=len(names),
                           normal=int(totals[0,core]),rot256=int(totals[core*16,core]),
                           any_exact_columns=int((errors[:,core].amin(0)==0).sum())))
    return dict(examples=10,entries_per_core=160,unit="16 K values",blocks=detail,variants=variants)
