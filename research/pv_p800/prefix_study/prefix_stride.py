"""One result per task. Change persistence, then the descriptor read.

All 512 early tasks are active on both launches. Scheduling fewer logical
clusters must leave each task id, its anchor and its exact results unchanged.
"""
from argparse import ArgumentParser
from pathlib import Path
from prefix_flow import STEM, once
import os
import json
from hashlib import sha256

WIDTHS=(96,48,24,12)
CASES={**{"n"+str(w):(w,False) for w in WIDTHS},
       **{"a"+str(w):(w,True) for w in (192,48,12)}}


def formula(position):
    # Symmetric heads are in ascending order for equal causal widths.
    r=127-position//4
    return r//8*32+(position%4)*8+r%8


def desc():
    return sorted(range(512),key=lambda t:(t//32,t%8),reverse=True)


def counts(ctx,w):
    assert ctx in (8192,16384) and w in (192,*WIDTHS)
    p=desc()
    assert p==[formula(i) for i in range(512)]
    lanes=[p[i::w] for i in range(w)]
    assert sorted(t for lane in lanes for t in lane)==list(range(512))
    active=[sum(1+(ctx-8192+t//32*512+t%8*64)//384 for t in lane) for lane in lanes]
    return dict(clusters=w,max_tasks=max(map(len,lanes)),tiles=sum(active),busiest=max(active))


def patch(base,w,static):
    assert w in (192,*WIDTHS)
    src=once(base,"role>=8 || cluster>=192","role>=8 || cluster>="+str(w))
    src=once(src,"position+=192","position+="+str(w))
    src=once(src,"position/192+first","position/"+str(w)+"+first")
    if static:
        src=once(src,"""        int task;
        GM2LM(task_order+position,&task,sizeof(int));
        mfence_lm();
        if(task<0) continue;""","""        const int r=127-position/4;
        const int task=(r/8)*32+(position%4)*8+r%8;""")
    # Event banks are still rotated in the same order. All epochs finish
    # only after role 0 has waited for the other seven roles and drained
    # the free slot permits. No storage or event identifiers are added.
    assert base[:base.index('extern "C" __global__')]==src[:src.index('extern "C" __global__')]
    return src


def generate(folder):
    base=(folder/(STEM+".xpu")).read_text()
    assert "bool have_mask=false;" in base and "extra DMA buffer" in base
    for name,params in CASES.items():
        sym="px_stride_"+name
        text=once(patch(base,*params),"void "+STEM+"(","void "+sym+"(")
        (folder/(sym+".xpu")).write_text(text)


def variant(native,symbol,w,order):
    def load(s,dev):
        assert s==STEM
        kernel=native(symbol,dev)
        def wrapped(*args,**opts):
            assert opts==dict(clusters=192,cores=8)
            assert args[11] is order and tuple(args[12:15])==(0,512,0)
            return kernel(*args,clusters=w,cores=8)
        return wrapped
    return load


if __name__=="__main__":
    p=ArgumentParser()
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate",type=Path)
    mode.add_argument("--output",type=Path)
    args=p.parse_args()
    assert __debug__
    if args.generate:
        generate(args.generate)
    else:
        import torch
        from boundary import configure
        from prefix_ring import bench
        assert not args.output.exists()
        worker=configure()
        summary=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],blocks={})
        with torch.cuda.stream(torch.cuda.Stream()):
            for n in (8192,16384):
                summary["blocks"][n]=bench(n,persistence=True)
                args.output.write_text(json.dumps(summary,allow_nan=False)+"\n")
