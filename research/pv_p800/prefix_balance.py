"""Does balancing the 192 *logical* clusters speed up the two floating-PV chunks?

Only the order of disjoint tasks changes. A second probe launches independent
prefixes of the list once, for lane scaling only. Never use that partial-run
time as a result for Attention. All paths reuse the actual production binary.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
import random
from pathlib import Path
from statistics import median

KERNEL="p800_critical_early_kv"
LANES=192
TASKS=512
PREFIX=(8192,16384)


def visible(ctx,t):
    return ctx-8192+512*(t//32)+64*(1+t%8)


def cost(ctx,t,setup):
    return (visible(ctx,t)+383)//384+setup


def descriptors(ctx):
    assert ctx in PREFIX
    original=sorted(range(TASKS),key=lambda t:visible(ctx,t),reverse=True)
    yield "descending",original
    yield "rotated",original[64:192]+original[:64]+original[192:]
    yield "snake",original[:192]+original[192:384][::-1]+original[384:]
    setup=3
    lanes=[[] for _ in range(LANES)]
    load=[0]*LANES
    for t in original:
        candidates=[i for i in range(LANES) if len(lanes[i])<(3 if i<128 else 2)]
        i=min(candidates,key=lambda i:(load[i],-i))
        lanes[i].append(t)
        load[i]+=cost(ctx,t,setup)
    order=[group[j] for j in range(3) for group in lanes if j<len(group)]
    assert sorted(order)==list(range(TASKS))
    yield "greedy"+str(setup),order
    # Preserve each lane's load, but scramble neighbouring task addresses.
    rand=random.Random(800)
    left,right=lanes[:128],lanes[128:]
    rand.shuffle(left)
    rand.shuffle(right)
    yield "permuted",[g[j] for j in range(3) for g in left+right if j<len(g)]
    all_tasks=original.copy()
    rand.shuffle(all_tasks)
    yield "random",all_tasks
    # Pack the two-slot lanes with the longest and the 65th..128th
    # longest tasks, in opposite directions. Balance the remaining lanes.
    lanes=[[t] for t in original[128:256]]
    for block in (original[256:384],original[384:]):
        for lane,t in zip(sorted(lanes,key=lambda g:sum(visible(ctx,i) for i in g)),block):
            lane.append(t)
    both=lanes+[[t,u] for t,u in zip(original[:64],original[64:128][::-1])]
    yield "matched",[group[j] for j in range(3) for group in both if j<len(group)]


def load_model(ctx,order):
    assert sorted(order)==list(range(TASKS))
    work=[sum(cost(ctx,t,3) for t in order[c::LANES]) for c in range(LANES)]
    return max(work)


def test(idx,path,partial):
    import torch
    from boundary import full
    from block_times import replay
    from boundary import capture
    from probe_history import cal
    from pv_features import recent_layer,direct_heads
    frame=torch.load(path,weights_only=True,map_location="cpu")
    q,k,v,qs,ks=(frame[t].cuda().contiguous() for t in ("q","k","v","qs","ks"))
    ctx=k.shape[1]
    assert ctx in PREFIX and ctx==8192*(1+idx//48)
    q=q.transpose(0,1).contiguous().transpose(0,1)
    cal.HEAD_ROWS=direct_heads(idx%48)
    out=torch.empty((8192,32,128),dtype=torch.bfloat16,device=q.device)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    launch=full.build_compact(q,k,v,qs,ks,out,flags,"p800_compact_writeback_bank_anchor",
               certified_v_gain=True,layer=idx%48,refine_peak=recent_layer(idx%48,ctx))
    ready,mac,guard,_,norm=launch.stages
    args=ready(prepare=True)
    captured=[]
    old=full._native_kernel
    def bind(symbol,dev):
        assert symbol==KERNEL
        def collect(*operands,clusters,cores):
            assert len(operands)==21 and clusters==LANES and cores==8
            assert operands[12:15]==(0,512,0)
            captured.append(operands)
        return collect
    try:
        full._native_kernel=bind
        mac(args)
    finally:
        full._native_kernel=old
    values,=captured
    kernel=old(KERNEL,q.device)
    assert sha256(kernel.blob).hexdigest()==sha256(Path(KERNEL+".xpubin").read_bytes()).hexdigest()
    tables={}
    spans={}
    for name,order in descriptors(ctx):
        spans[name]=load_model(ctx,order)
        tables[name]=torch.tensor(order,device=q.device,dtype=torch.int32)
    assert torch.equal(values[11],tables["descending"])
    def run(name,limit=TASKS):
        kernel(*values[:11],tables[name],0,limit,*values[14:],clusters=min(LANES,limit),cores=8)

    raw=[values[i] for i in (6,7,9)]
    def snapshot(name):
        for x in raw:
            x.view(torch.int32).fill_(0x7fc15221)
        flags.fill_(-1)
        out.view(torch.int16).fill_(0x7f85)
        run(name)
        guard(args)
        norm(args)
        state=[x.cpu().view(torch.int32) for x in (*raw,flags,out)]
        assert all(not (x==0x7fc15221).any() for x in state[:3])
        assert not (state[-2]==-1).any() and not (state[-1].view(torch.int16)==0x7f85).any()
        return state
    base=snapshot("descending")
    for name in tables:
        assert all(torch.equal(x,y) for x,y in zip(base,snapshot(name)))
    keys=list(tables)
    j=idx%len(keys)
    graphs={name:capture(lambda k=name:run(k)) for name in keys[j:]+keys[:j]}
    clocks=replay(graphs)
    sweep={}
    if partial:
        sizes=(1,4,8,9,12,13,16,17,24,25,32,33,48,49,64,65,96,97,128,129,144,160,176,192)
        sweep=replay({str(n):capture(lambda m=n:run("descending",m)) for n in sizes})
    for name,g in graphs.items():
        g.replay()
        guard(args)
        norm(args)
        assert all(torch.equal(x,y.cpu().view(torch.int32)) for x,y in zip(base,(*raw,flags,out)))
    print("SHORT_WAVES",idx,{k:round(g["ms"],5) for k,g in clocks.items()},flush=True)
    return dict(index=idx,source=sha256(path.read_bytes()).hexdigest(),permutation=True,
                identical=True,slowest_cost=spans,clocks=clocks,widths=sweep)


def summarize(rows):
    report={}
    for ctx in PREFIX:
        group=[x for x in rows if 8192*(1+x["index"]//48)==ctx]
        if not group:
            continue
        model={name:load_model(ctx,order) for name,order in descriptors(ctx)}
        for row in group:
            assert row["identical"] and row["permutation"] and row["slowest_cost"]==model
            assert set(row["clocks"])==set(model)
            for entry in (*row["clocks"].values(),*row["widths"].values()):
                samples=entry["samples_ms"]
                assert len(samples)==11 and min(samples)>0 and median(samples)==entry["ms"]
        report[str(ctx)]={k:dict(slowest=v,ms=sum(x["clocks"][k]["ms"] for x in group)/len(group))
                          for k,v in model.items()}
    return report


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("--out",required=True,type=Path)
    a.add_argument("--slots",type=int,nargs="+",default=[0,2,4,10,14,18,30,47,48,50,52,58,62,66,78,95])
    a.add_argument("--score",type=Path)
    opt=a.parse_args()
    if opt.score:
        data=json.loads(opt.score.read_bytes())
        data["summary"]=summarize(data["rows"])
        print(data["summary"])
        opt.out.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
    else:
        import torch
        from boundary import configure
        assert not opt.out.exists()
        torch.set_num_threads(5)
        worker=configure()
        data=dict(binary=sha256(Path(KERNEL+".xpubin").read_bytes()).hexdigest(),
            board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],rows=[])
        with torch.cuda.stream(torch.cuda.Stream()):
            for idx in opt.slots:
                src=Path("/states")/f"tail-layer-{idx}.pt"
                data["rows"].append(test(idx,src,idx%48==0))
                opt.out.write_text(json.dumps(data,allow_nan=False))
