"""Predict eligibility for deterministic Down, before any performance claim.

For each 16-expert C8 SwiGLU completion, count tokens whose eight scales
are all available. A 128-row Down tile can finish on this schedule only
if all of its tokens are ready. Earlier standalone dot products are possible,
but would need a decoupled accumulator or delayed scaling.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
from panel_tiles import traffic


def schedule(ids, order, counts, experts, group=16, tile=128):
    total=len(counts)
    assert total%group==0 and sorted(experts)==list(range(total)) and tile>=1
    assert sum(counts)==len(order)==sum(map(len,ids)) and ids
    k=len(ids[0])
    assert k>0 and all(len(t)==k and len(set(t))==k for t in ids)
    when=[0]*total
    for index,e in enumerate(experts):
        when[e]=index//group+1
    ready=[max(when[e] for e in row) for row in ids]
    # Sort on the final band within an expert, keeping the last tile
    # partial. This may lose ready tail rows in exchange for full tiles.
    by_tile=[]
    ideal=[]
    rows_by_expert=[]
    offset=0
    for e,n in enumerate(counts):
        rows=order[offset:offset+n]
        offset+=n
        assert all(ids[j//k][j%k]==e for j in rows)
        release=[ready[j//k] for j in rows]
        rows_by_expert.append(release)
        for seq,out in ((release,by_tile),(sorted(release),ideal)):
            for j in range(0,n,tile):
                part=seq[j:j+tile]
                out.append((max(part),len(part)))
    def stage(t):
        # Maximum ready rows with arbitrary reordering at this one cutoff.
        # Keep the tail if the ready remainder can fill its full length.
        best=0
        for release in rows_by_expert:
            full,rem=divmod(sum(v<=t for v in release),tile)
            tail=len(release)%tile
            best+=full*tile+(tail if tail<=rem else 0)
        return dict(optimal_at_cut=best,completed_experts=group*t,
                    available_rows=sum(counts[e] for e in experts[:t*group]),
                    tokens=sum(x<=t for x in ready),
                    intact_tiles=sum(x<=t for x,_ in by_tile),
                    intact_rows=sum(n for x,n in by_tile if x<=t),
                    ordered_tiles=sum(x<=t for x,_ in ideal),
                    ordered_rows=sum(n for x,n in ideal if x<=t))
    result=[stage(i) for i in range(1,total//group+1)]
    for r in result:
        assert max(r["intact_rows"],r["ordered_rows"])<=r["optimal_at_cut"]<=k*r["tokens"]<=r["available_rows"]
    assert result[-1]["intact_rows"]==len(order)
    return result


def independent_batches(rows,experts,stages,tile=128):
    # Compute fragmentation if tokens rather than experts form the bands.
    # Only the private MoE work order changes. vLLM still sees the full 32K.
    assert len(rows)%stages==0
    length=len(rows)//stages
    counts=[[0]*experts for _ in range(stages)]
    for i,row in enumerate(rows):
        for eid in row:
            counts[i//length][eid]+=1
    tiles=[sum((n+tile-1)//tile for n in layer) for layer in counts]
    groups=[sum(n>0 for n in layer) for layer in counts]
    return dict(groups=sum(groups),tiles=sum(tiles),per_band_tiles=tiles)


def inspect(path):
    import torch
    d=torch.load(path,map_location="cpu",mmap=True,weights_only=True)
    ids=d["topk_ids"].long().reshape(32768,8)
    assert ids.min()>=0 and ids.max()<128
    order=d["sorted"].flatten().long()
    assert torch.equal(order.sort().values,torch.arange(32768*8))
    rows=order.tolist()
    counts=d["counts"].flatten().long().tolist()
    assert sorted(counts)[0]>=0 and len(counts)==128
    result=dict(bm=int(d["bm"]),rows=len(rows),counts=counts)
    for key,seq in (("current",list(range(128))),
                    ("busy_first",sorted(range(128),key=lambda e:-counts[e]))):
        result[key]=schedule(ids.tolist(),rows,counts,seq)
    assert result["bm"]==128
    result["independent"]={k:independent_batches(ids.tolist(),128,k) for k in (1,2,4,8)}
    assert result["independent"][1]["tiles"]==result["current"][-1]["intact_tiles"]
    result["traffic_512"]={f"{pair}_{bundle}":traffic(counts,bundle,pair)
                           for pair in ("off","rotate","reuse") for bundle in (16,32)}
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("routes",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--layers",nargs="+",type=int,default=[0,2,20,47])
    args=p.parse_args()
    records={}
    for layer in args.layers:
        pair=[inspect(args.routes/f"rank{rank}/layer{layer}.pt") for rank in range(2)]
        assert pair[0]==pair[1]
        records[layer]=pair[0]
    with args.output.open("x") as dest:
        print(json.dumps(dict(ranks=2,same_aggregate=True,records=records),separators=(",",":")),file=dest)
