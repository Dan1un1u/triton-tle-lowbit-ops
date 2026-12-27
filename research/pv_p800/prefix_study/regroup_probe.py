"""Time row selection from identical data, including address casts and Q fetch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import os
import torch

from boundary import prepare,capture,configure
from block_times import replay
from prefix_cost import cells
from regroup_local import regroup


def gather(ctx):
    graphs,check,held,_,_,meta=prepare(ctx,0)
    task=graphs["custom"]
    task.with_host()
    check()
    ready=task.known["launch"].stages[0]
    raw=ready()
    f=cells(ready)["make"]
    state=cells(f)
    sample=cells(f.calibrate)
    assert state["vector_buckets"] and state["direct_query"]
    x=f.forward.int().contiguous()
    q=sample["source_q"]
    s=sample["source_s"]
    assert q.shape==(262144,128) and q.is_contiguous() and q.dtype==torch.int8
    addr=state["gather_index"]
    pos=state["positions"]
    bounds=sample["maxima"]+torch.log((sample["masses"]*.99).clamp_min(1.)/.055)
    assert torch.isfinite(s).all() and torch.isfinite(bounds).all()
    def ref():
        i=x.long()
        return (addr.index_select(0,i),s.index_select(0,i),
                bounds.flatten().index_select(0,i).view_as(bounds),pos.index_select(0,i))
    def local(work):
        a,b,c,d=regroup(x,s,bounds,work)
        return (a.long(),b,c,d)
    origin=cells(ready)["exponent_origin"]
    def consume(v):
        ids,steps,limit,p=v
        return (q.index_select(0,ids),steps.half(),limit.view(-1,64).amin(1)+origin,p.half())
    plans={"stock":ref}
    for work in (8,16,32,64,128):
        plans[str(work)]=lambda n=work:local(n)
    ids=torch.arange(262144,dtype=torch.int32)
    order=x.cpu()
    assert torch.equal(order.view(-1,512).sort(1).values.flatten(),ids)
    snapshots=[order,ids,ids.view(-1,512).flip(1).flatten()]
    expected=ref()
    assert all(torch.equal(t,u) for t,u in zip(consume(expected),(*raw[:3],raw[-1])))
    def compare(g,boxes,key,refs):
        for t in boxes[key]:
            t.fill_(-1 if not t.is_floating_point() else float("nan"))
        g[key].replay()
        assert len(refs)==len(boxes[key])==4
        for n,(v,b) in enumerate(zip(boxes[key],refs)):
            assert torch.equal(v,b),(ctx,key,n,torch.sum(v!=b).item())
    times={}
    for consume_q in (False,True):
        # Only use validated addresses in a full gather. Do not touch Q until
        # every integer address has been checked on all three permutations.
        x.copy_(order)
        boxes={}
        entries={}
        def stage(k):
            row=plans[k]()
            boxes[k]=consume(row) if consume_q else row
        for name in plans:
            entries[name]=capture(lambda k=name:stage(k))
        def verify_all():
            for orders in snapshots:
                x.copy_(orders)
                v=ref()
                gold=consume(v) if consume_q else v
                for key in plans:
                    compare(entries,boxes,key,gold)
            x.copy_(order)
        verify_all()
        times["full" if consume_q else "metadata"]=replay(entries)
        verify_all()
        print("REGROUP_GRAPH",ctx,consume_q,
              {k:round(t["ms"]*1000,2) for k,t in list(times.values())[-1].items()},flush=True)
    task.with_host()
    check()
    return dict(rows=x.numel(),q_elements=q.numel(),timing=times,exact=True,permutations=len(snapshots))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    assert __debug__ and not a.out.exists()
    worker=configure()
    doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
             source=sha256(Path("prefix_regroup.xpu").read_bytes()).hexdigest(),data={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for ctx in (8192,16384):
            doc["data"][ctx]=gather(ctx)
    a.out.write_text(json.dumps(doc,allow_nan=False)+"\n")
