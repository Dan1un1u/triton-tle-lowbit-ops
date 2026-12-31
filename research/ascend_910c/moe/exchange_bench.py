"""Replay the actual Down outputs with HCCL, device copy and two-target AIV store."""
from statistics import median
import torch
import torch.distributed as dist

import ordered_down
import route_fast
import moe_exchange
from moe_peer import M,Peer


def run(data, xs, layer, args, rank, measure, collect, same):
    local=data["partial"].to(xs[0].device)
    merged=data["output"].to(xs[0].device)
    assert torch.equal(ordered_down.run("scaled",*xs).view(torch.int16),local.view(torch.int16))
    fixed=moe_exchange.product(xs)
    same(route_fast.restore(4,*fixed),local,"baseline restore")
    same(moe_exchange.restore(*fixed),local,"new local restore")
    p=Peer(128*M)
    try:
        pipe={k:moe_exchange.Striped(p,int(k[4:]),k.startswith("sync"))
              for k in args.exchange if k.startswith(("pipe","sync"))}
        for name in args.exchange:
            if name.startswith("dist"):
                pipe[name]=lambda a,b,n=int(name[4:]):moe_exchange.distributed(a,b,n)
        def tx(key,m,check=False):
            buf=moe_exchange.product(xs) if args.whole else fixed
            if m and args.whole:
                m("project")
            if key in pipe:
                return pipe[key](*buf)
            if key=="hccl":
                out=route_fast.restore(4,*buf)
            else:
                out=moe_exchange.restore(*buf,p if key=="send" else None)
            if m:
                m("restore")
            if check:
                same(out,local,key+" before TP")
            if key in ("hccl","local-hccl"):
                dist.all_reduce(out)
                if m:
                    m("reduce")
                return out
            inbox=p.transmit(out) if key=="sdma" else p.publish()
            if m:
                m("exchange")
            ans=moe_exchange.combine(out,inbox)
            if m:
                m("add")
            return ans

        methods={}
        for name in ["hccl",*args.exchange]:
            same(tx(name,None,True),merged,name+" before")
            methods[name]=lambda m,k=name:tx(k,m)
            print("EXACT_TRANSPORT",rank,layer,name,flush=True)
        p.sync()
        # Stress both inbox slots with alternating signs without synchronizing
        # on the host on every message. Include a deliberately asymmetric rank.
        for key in ["sdma","send",*pipe]:
            if key not in methods:
                continue
            errors=[]
            acc,inv=fixed
            expected=[merged,-merged]
            for i in range(48):
                k=((i+1)//2)%2
                signed=-acc if k else acc
                if rank==0 and i%3==0:
                    signed=signed.clone()
                if key in pipe:
                    result=pipe[key](signed,inv)
                else:
                    val=moe_exchange.restore(signed,inv,p if key=="send" else None)
                    other=p.publish() if key=="send" else p.transmit(val)
                    result=moe_exchange.combine(val,other)
                # Negating a cancelling pair still produces +0, not sign-flipped zero.
                errors.append((result!=expected[k]).any())
            assert not torch.stack(errors).any().item(), "alternating peer stress"
        p.sync()
        rows=measure(methods,args.reps,args.inner)
        if args.trace:
            collect(methods,layer)
        for name,fn in methods.items():
            same(fn(None),merged,name+" after")
        summary={key:round(median(r["ms"]/r["inner"] for r in rows if r["name"]==key),6) for key in methods}
        print("EXCHANGE_MS",rank,layer,summary,flush=True)
        return dict(layer=layer,bitwise=True,whole=args.whole,stress=48,samples=rows,summarized=summary)
    finally:
        p.close()
