"""Compare D and E with precisely the same device Q, K, V and physical pages."""
from pathlib import Path

import torch
import pv_features

assert __debug__ and pv_features.POLICY==29
pv_features.POLICY=24
assert not any(any(group) for group in pv_features.budget_matrix(24))

import attention_boundary as boundary
from stable_full import build


def capture(ctx,layer):
    groups,audit,held,_,_,meta=boundary.prepare(ctx,layer)
    early=groups["custom"]
    early.with_host()
    audit()
    q,k,v,qs,ks=early.known["keep"]
    assert q.dtype==k.dtype==torch.int8 and v.dtype==torch.bfloat16
    assert qs.dtype==ks.dtype==torch.float32
    assert boundary.full.POLICY==24
    current=held[-1]
    data={key:t.cpu().clone() for key,t in dict(q=q,k=k,v=v,qs=qs,ks=ks,current=current).items()}
    plan=[(first,tuple(range(32))) for first in range(0,8192,512)]
    stable=torch.full_like(current,float("nan"))
    work=build(q,k,v.half().contiguous(),qs.contiguous(),ks.contiguous(),128,256,512,plan,stable)
    work()
    replay=stable.cpu()
    assert replay.dtype==torch.bfloat16 and replay.isfinite().all()
    # Drop stale writes and repeat once before accepting the observation.
    stable.fill_(float("nan"))
    work()
    assert torch.equal(replay,stable.cpu())
    for key,t in dict(q=q,k=k,v=v,qs=qs,ks=ks,current=current).items():
        assert torch.equal(t.cpu(),data[key]),key
    data.update(stable=replay,repairs=meta["repairs"],layer=layer,ctx=ctx)
    with Path(f"stable-{ctx}-{layer}.pt").open("xb") as stream:
        torch.save(data,stream)
    print("STABLE_DUMP",ctx,layer,meta["repairs"],flush=True)


if __name__=="__main__":
    owner=boundary.configure()
    with torch.cuda.stream(torch.cuda.Stream()):
        for length in boundary.CONTEXTS:
            capture(length,0)
        capture(32768,47)
