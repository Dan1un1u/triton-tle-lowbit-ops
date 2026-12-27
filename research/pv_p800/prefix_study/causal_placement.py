"""Redistribute independent causal tasks. No numerical reordering within a task."""
from functools import lru_cache
import random


def token_cost(task):
    return 1+(task//32)*8+task%8


def placement(ctx,mode):
    assert ctx in (8192,16384)
    orig=sorted(range(512),key=token_cost,reverse=True)
    if mode=="base":
        return orig
    if mode=="flat":
        return list(range(512))
    if mode=="shuffle":
        rnd=random.Random(123)
        rnd.shuffle(orig)
        return orig
    if mode=="heavy":
        a,b,c=orig[:192],orig[192:384],orig[384:]
        return a+list(reversed(b))+c
    reverse=mode.startswith("rev")
    if reverse or mode.startswith("bal"):
        overhead=int(mode[3:])
        # The slot capacity of cluster c equals 1+(511-c)//192.
        # 64 with two slots, 128 with three. Each swap reduces
        # sum_j(time_j^2), keeping the capacity of every slot fixed.
        costs=[token_cost(i)+(ctx-8192)//64+overhead for i in range(512)]
        loads=[sum(costs[t] for t in orig[c::192]) for c in range(192)]
        for _ in range(3000):
            ranked=sorted(range(192),key=loads.__getitem__)
            lo,hi=ranked[0],ranked[-1]
            if loads[hi]-loads[lo]<2:
                break
            pick=None
            for j in range(191,0,-1):
                higher=ranked[j]
                for lower in ranked[:j]:
                    dif=loads[higher]-loads[lower]
                    if dif<2:
                        break
                    for si in range(higher,512,192):
                        for di in range(lower,512,192):
                            d=costs[orig[si]]-costs[orig[di]]
                            if 0<d<dif:
                                gain=d*(dif-d)
                                if not pick or gain>pick[0]:
                                    pick=(gain,si,di,d)
                    if pick: break
                if pick: break
            if not pick: break
            _,si,di,d=pick
            orig[si],orig[di]=orig[di],orig[si]
            loads[si%192]-=d
            loads[di%192]+=d
        # Schedule the heaviest chains first in each cardinality class.
        groups=[sorted(orig[i::192], key=token_cost,reverse=not reverse) for i in range(192)]
        order=sorted(range(128),key=loads.__getitem__,reverse=True)+sorted(range(128,192),key=loads.__getitem__,reverse=True)
        return [groups[j][r] for r in range(3) for j in order if r<len(groups[j])]
    if mode.startswith("str"):
        # Preserve descending first-wave assignment, but interleave physical key heads.
        group=int(mode[3:])
        assert 128%group==0
        return sorted(orig,key=lambda t:((token_cost(t)-1)//group, t//8%4,token_cost(t)),reverse=True)
    raise ValueError(mode)


@lru_cache(maxsize=16)
def device_placement(ctx,mode,device):
    import torch
    perm=placement(ctx,mode)
    assert sorted(perm)==list(range(512))
    return torch.tensor(perm,device=device,dtype=torch.int32)


def bench(ctx):
    from boundary import capture,prepare
    from block_times import replay
    import torch
    from prefix_cost import cells
    graphs,audit,held,owners,verify,meta=prepare(ctx,0)
    task=graphs["custom"]
    expected=held[-1].clone()
    ready,main=task.known["launch"].stages[:2]
    state=cells(main)
    order=state["order"]
    modes=("base","flat","shuffle","heavy","bal0","bal6","bal20","bal48","rev6","str2","str8","str32")
    variants={k:device_placement(ctx,k,order.device) for k in modes}
    old=order.clone()
    assert torch.equal(old,variants["base"])
    packet=ready()
    target=capture(lambda:main(packet))
    def snapshots():
        return {k:state[k].clone() for k in ("dummy","aug","upper")}
    ref=snapshots()
    assert all(torch.isfinite(t).all() for t in ref.values())
    data={}
    try:
        # Change the same device tensor, never bake a Python layout constant into the graph.
        for mode,val in variants.items():
            order.copy_(val)
            for k in ref:
                state[k].fill_(float("nan"))
            target.replay()
            diffs={k:int((t!=state[k]).sum()) for k,t in ref.items()}
            data[mode]=dict(diffs=diffs,median_ms=0,samples_ms=[])
            assert not any(diffs.values()),(ctx,mode,diffs)
            task.with_host()
            audit()
            assert torch.equal(expected,held[-1]),(ctx,mode)
        import statistics
        for i in range(9):
            shift=i%len(modes)
            for mode in modes[shift:]+modes[:shift]:
                order.copy_(variants[mode])
                s,e=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                s.record()
                target.replay()
                e.record()
                e.synchronize()
                data[mode]["samples_ms"].append(s.elapsed_time(e))
        for name,x in data.items():
            x["median_ms"]=statistics.median(x["samples_ms"])
        print("PX_BALANCE_US",ctx,{n:round(v["median_ms"]*1e3,2) for n,v in data.items()},flush=True)
        return data
    finally:
        order.copy_(old)


if __name__=="__main__":
    from boundary import configure
    from pathlib import Path
    import argparse,json,os,torch,hashlib
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    assert not args.output.exists()
    doc=dict(board=hashlib.sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
             binary=hashlib.sha256(Path("p800_critical_early_kv.xpubin").read_bytes()).hexdigest(),blocks={})
    worker=configure()
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (8192,16384):
            doc["blocks"][n]=bench(n)
            args.output.write_text(json.dumps(doc,allow_nan=False)+"\n")
