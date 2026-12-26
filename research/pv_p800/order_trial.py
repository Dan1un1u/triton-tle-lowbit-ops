"""Keep the 224 paired + 64 single tasks, vary lengths/order, never the math.

The emulator deliberately states when it assumes a refill discipline. Neither
the simulator nor the input type is evidence of the hardware scheduler.
"""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import os


def descriptor(desc):
    return (2*(~desc), 2) if desc < 0 else (desc, 1)


def cost(desc, context, words, credit):
    task, n = descriptor(desc)
    visible = context-8192 + (task//32)*512 + (task%8+n)*64
    fields = int(words[task//8%4]) >> (12 if context==32768 else 0)
    # Static estimated saving if the given integer panels are on the path
    return (1.88 if n==2 else 1.) * (visible - credit*640*(fields&63) + 800)


def snake(jobs):
    assert len(jobs)%12==0
    return [d for p in range(0,len(jobs),12) for d in
            (jobs[p:p+12] if p%24==0 else jobs[p:p+12][::-1])]


def scatter(jobs, score):
    # Reserve equal counts. Each stripe with a high predicted gain can
    # be routed to a queue with a heavy paired job if hardware uses lanes.
    assert len(jobs)%12==0
    lanes = [[] for _ in range(12)]
    n = len(jobs)//12
    w = [0.]*12
    for t in jobs:
        idx = min((w[j],j) for j in range(12) if len(lanes[j])<n)[1]
        lanes[idx].append(t)
        w[idx]+=score(t)
    return [d for row in zip(*lanes) for d in row]


def plans(base, ctx, words):
    assert len(base)==288 and sum(x<0 for x in base)==224 and len(words)==4
    a = {"current": base}
    for suffix, credit in (("length",0.), ("pv",.11)):
        score = lambda t:cost(t,ctx,words,credit)
        by_size = sorted(base,key=score,reverse=True)
        a["desc_"+suffix]=by_size
        a["snake_"+suffix]=snake(by_size)
        a["spread_"+suffix]=scatter(by_size[:192],score)+scatter(by_size[192:],score)
        if credit:
            # Blend both launches; retain all paired task identities.
            bulk = by_size[::3]
            rest = [d for j,d in enumerate(by_size) if j%3]
            a["blend"]=rest+bulk
            a["blend_snake"]=snake(rest)+snake(bulk)
    # Deliberately pour the longest jobs last, a sensitivity probe.
    a["reverse"]=base[::-1]
    assert all(sorted(x)==sorted(base) for x in a.values())
    return a


def describe(order, ctx, words):
    def wave_cost(sequence):
        u = [cost(t,ctx,words,.11) for t in sequence]
        dyn = [0.]*12
        for x in u:
            i = dyn.index(min(dyn))
            dyn[i]+=x
        return [sum(u)/12,max(sum(u[j::12]) for j in range(12)),
                sum(max(u[b:b+12]) for b in range(0,len(u),12)),max(dyn)]
    p,q=wave_cost(order[:192]),wave_cost(order[192:])
    return [x+y for x,y in zip(p,q)]


def run(args):
    import torch
    import release_test as core
    from mixed_stripe_grid import _task_order
    from pv_features import budget_matrix

    core.setup()
    core.full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    op=core.SdnnKernel(core.STEM,Path("long_variant",core.STEM+".xpubin"))
    result=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                binary=sha256(op.blob).hexdigest(),rows={})
    for i in args.indices:
        ctx=24576 if i<144 else 32768
        base=_task_order("cpu",ctx,224,512).tolist()
        words=list(budget_matrix(29)[i%48])
        orders=plans(base,ctx,words)
        with torch.cuda.stream(torch.cuda.Stream()):
            tensors={key:torch.tensor(a,dtype=torch.int32,device="cuda") for key,a in orders.items()}
            def hook(invoke,device,context,pair_count):
                assert context==ctx and pair_count==224
                def actual(*a,clusters,cores):
                    start=a[14]
                    assert start in (0,192,384)
                    if start==384:
                        return
                    invoke(*a,clusters=min(clusters,288-start),cores=cores)
                return actual
            core._mixed_launch=hook
            def swap(tag):
                def f(*a,clusters,cores):
                    op(*a[:11],tensors[tag],a[12],288,*a[14:],clusters=clusters,cores=cores)
                return f
            arms={"pinned" if k=="current" else k:swap(k) for k in orders}
            rec=core.check(i,args.input/f"tail-layer-{i}.pt",arms)
        assert list(map(int,rec["control"][:4]))==list(map(int,words))
        rec["costs"]={"pinned" if k=="current" else k:describe(v,ctx,words)
                      for k,v in orders.items()}
        result["rows"][i]=rec
        args.out.write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("order.json"))
    p.add_argument("--indices",nargs="+",type=int,
        default=[96,98,99,103,109,115,118,135,142,143,144,146,147,151,157,163,166,183,190,191])
    run(p.parse_args())
