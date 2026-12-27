"""Offline enumeration only. The 96-cluster schedule did not complete.

The row permutation still covers every task but that says nothing about
reusing three event banks across more than three adjacent tasks. No device
builder, dispatcher or executable launch is provided. See experiment 144.
"""
from prefix_flow import once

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
    # The bank index now wraps for widths below 192. Liveness was not proven.
    assert base[:base.index('extern "C" __global__')]==src[:src.index('extern "C" __global__')]
    return src
