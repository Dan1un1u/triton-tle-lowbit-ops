"""M193. Overlap register-only MMAC work with the next group's LDS loads.

Limit the experiment to the two byte-identified full-size gfx936 inner
loops generated from our own W8A8 kernels. No hardware or runtime patches.
All schedules leave the original buffers, register assignment, reduction
order and lifetime fences intact. A single extra entry branch peels the
initial LDS reads. Only a copy of the pending tail is needed on exit.
"""
from collections import Counter
from ffn_hcu_banks import SIGNATURE,match
from ffn_hcu_issue import DOT,registers

# dots held until store phase, dots carried over the back edge, location
# of global loads, interleave reads with held dots.
CASES=dict(original=(0,0,8,False),local=(0,0,8,False),
           publish8=(8,0,8,False),publish16=(16,0,8,False),
           carry8=(8,8,8,False),carry16=(16,16,8,False),
           split8=(16,8,8,False),early8=(16,8,4,False),
           stride8=(16,8,8,True),stride16=(16,16,8,True))


def plan(ops,key):
    hold,cross,vm,weave=CASES[key]
    dots=[i for i,x in enumerate(ops) if x.startswith(DOT)]
    assert len(dots)==32 and 0<=cross<=hold<=16 and vm in (4,8)
    assert ops[4:6]==["s_waitcnt lgkmcnt(0)","s_barrier"]==ops[58:60]
    assert all(x.startswith("ds_read") for x in ops[8:16])
    mem=[0,1,2,3,6,7]
    reads=[8,9,10,11]
    last=dots[32-hold:]
    pending=last[len(last)-cross:]
    release=last[:len(last)-cross]
    # Late MMAC input and output registers must not even be named by the
    # stores, rollover accesses or address arithmetic. The first four
    # reads target ONLY the other half of the register tile.
    touched=lambda ids:set().union(*(registers(ops[i]) for i in ids))
    assert not touched(mem)&touched(range(8,16))
    assert not touched(last)&touched(range(58,len(ops)))
    assert not touched(pending)&touched(reads+mem)
    assert not touched(pending)&touched([4,5])
    assert not set(last)&set(range(38))
    assert not weave or (cross and vm==8)
    head=[4,5]+reads+(mem if vm==4 else [])
    steady=[]
    if weave:
        steady=[4,5]
        for n,j in enumerate(reads):
            steady.extend([j,*pending[n*cross//4:(n+1)*cross//4]])
    else:
        steady=head+pending
    body=list(range(12,16))+(mem if vm==8 else [])
    body.extend(i for i in range(16,60) if i not in last)
    n=0
    for i in range(60,len(ops)-1):
        body.append(i)
        if ops[i].startswith("ds_write"):
            body.extend(release[n*len(release)//4:(n+1)*len(release)//4])
            n+=1
    assert n==4
    body.append(len(ops)-1)
    assert Counter(head+body+pending)==Counter(range(len(ops)))
    assert Counter(steady)==Counter(head+pending)
    return head,steady,body,pending


def prove(ops,n,key,parts):
    """Expand all iterations, including first/last, with panel identities."""
    head,steady,body,pending=parts
    steps=[]
    for it in range(n-1):
        pre=steady if it else head
        steps.extend((it-int(i in pending),i) for i in pre)
        steps.extend((it,i) for i in body)
    steps.extend((n-2,i) for i in pending)
    src=[(it,j) for it in range(n-1) for j in range(len(ops))]
    assert Counter(steps)==Counter(src)
    for pred in (lambda s:s.startswith(DOT),lambda s:s.startswith(("s_barrier","ds_","s_waitcnt lgkmcnt")),
                 lambda s:s.startswith(("buffer_load","s_waitcnt vmcnt","ds_write")),
                 lambda s:s.startswith(("s_add","v_add","s_mov","s_cbranch","s_cmp"))):
        items=lambda seq:[(it,j) for it,j in seq if pred(ops[j])]
        assert items(steps)==items(src)
    # An LDS read consuming the previous high registers must only issue
    # after all previous dots have read them. Check every crossing.
    loc={v:j for j,v in enumerate(steps)}
    for it in range(n-2):
        assert all(loc[it,i]<loc[it+1,12] for i in pending)
    assert len(steps)==len(src)


def edit(text,name,key):
    sign,_,_,n=SIGNATURE[name]
    lines,i,end,label,ops=match(text,name)
    parts=plan(ops,key)
    prove(ops,n,key,parts)
    head,steady,body,pending=parts
    log=dict(loop=sign,panels=n,banks=1,loads=3*(n-1),distance=1,barrier_pairs=n-1,
             main_mmac=32*(n-1),extra_registers=0,schedule=CASES[key],
             rolled_mmac=len(pending)*(n-2),checked_expansion=True)
    if key=="original": return text,log
    def emit(ids):
        return ["\t"+ops[j]+"\n" for j in ids]
    if pending:
        join=".Lffn_first_full_"+name
        assert join not in text and text.count(label+":")==1
        # Steady carries dots with no addresses or scalar operands.
        # On exit perform the final pending dots before the stock drain.
        sub=(emit(head)+["\ts_branch "+join+"\n",lines[i]]+emit(steady)+
             [join+":\n"]+emit(body)+emit(pending))
    else:
        sub=[lines[i]]+emit(head+body)
    lines[i:end+1]=sub
    return "".join(lines),log
