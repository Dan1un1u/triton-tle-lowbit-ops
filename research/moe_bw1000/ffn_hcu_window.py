"""M223. Move the last K32 MMACs over the next LDS read cluster.

Separately control the number of in-flight global panels and the number
of LDS operand names. All variants start from the same fully expanded
M214 loops. No waits, barriers or accesses are dropped. gfx936 only.
"""
from collections import Counter,defaultdict
from ffn_hcu_banks import SIGNATURE,edit as schedule,match,allocate
from ffn_hcu_issue import DOT,registers
from ffn_hcu_number import change

CONTROLS=("original","publish8","delay4")
# MMACs, next-panel reads available for overlap, weave or append, rename
SHIFTS=dict(fold=(0,0,False,0), short4=(4,4,False,0),
            short8=(8,4,False,0), scatter8=(8,4,True,0),
            short16=(16,4,False,0), vacant=(0,0,False,1),
            mirror=(0,0,False,2), far8=(8,8,False,2),
            spread8=(8,8,True,2), far16=(16,8,False,2))
CASES=CONTROLS+tuple(SHIFTS)


def static_mmac(name,key):
    assert name in SIGNATURE and key in CASES
    if key in CONTROLS:
        return dict(original=112,publish8=176,delay4=304)[key]
    return 80+32*(SIGNATURE[name][-1]-1)


def transform(seq,free,extent,panels,key):
    count,reads,weave,mode=SHIFTS[key]
    assert panels>=3 and panels%2==1
    assert reads in (0,4,8) and count%max(1,reads)==0
    assert not (reads>4 and mode!=2)
    assert extent%4==free%4
    hi=set(range(free-16,free))
    remap={x:x-free+16+extent for x in hi}
    used=set(range(extent,extent+16))
    assert set(remap.values())==used
    renamed=list(seq)
    windows=[]
    lds=[];dots=[]
    for i,s in enumerate(seq):
        touched=registers(s)
        assert not (touched&used)
        if s.startswith("ds_read"):
            assert s.startswith("ds_read2st64_b64 ")
            lds.append(i)
        if s.startswith(DOT):
            dots.append(i)
        if not (s.startswith(DOT) or s.startswith("ds_read")):
            assert not (touched&hi)
        if len(dots)==32:
            assert len(lds)==8 and max(lds)<min(dots)
            assert all(not (registers(seq[q])&hi) for q in lds[:4]+dots[:16])
            assert all(registers(seq[q])&hi for q in lds[4:]+dots[16:])
            if mode==2 and len(windows)%2:
                for pos in lds[4:]+dots[16:]:
                    renamed[pos]=change(seq[pos],remap)
                    assert change(renamed[pos],{b:a for a,b in remap.items()})==seq[pos]
            windows.append((lds,dots))
            lds=[];dots=[]
    assert len(windows)==panels and not (lds or dots)
    pending=set()
    after=defaultdict(list)
    if count:
        for (_,x),(y,_) in zip(windows,windows[1:]):
            move=x[-count:]
            # Each dot only crosses disjoint memory operands, not another dot.
            for index in move:
                active=registers(renamed[index])
                for op in renamed[x[-1]+1:y[reads-1]+1]:
                    assert not op.startswith(DOT) and not (active&registers(op))
            pending.update(move)
            for i,index in enumerate(move):
                position=i*reads//count if weave else reads-1
                after[y[position]].append(index)
    order=[]
    for i in range(len(seq)):
        if i not in pending: order.append(i)
        order.extend(after[i])
    assert Counter(order)==Counter(range(len(seq)))
    for tag in (False,True):
        assert [i for i in order if seq[i].startswith(DOT)==tag]==[
            i for i,s in enumerate(seq) if s.startswith(DOT)==tag]
    return [renamed[i] for i in order]


def edit(text,name,key):
    assert key in CASES
    if key in CONTROLS:return schedule(text,name,key)
    base="offset2" if name=="gate" else "offset5"
    raw,info=schedule(text,name,base)
    if key=="fold":return raw,info
    control=SHIFTS[key]
    lines,i,end,_,_=match(text,name)
    free=SIGNATURE[name][2]
    extent=free+info["extra_registers"]
    marker=allocate(text,free,extent).splitlines(keepends=True)
    assert len(marker)==len(lines)
    left="".join(marker[:i+1])
    right="".join(marker[end+1:])
    assert raw.startswith(left) and raw.endswith(right) and right
    body=raw[len(left):-len(right)]
    seq=[t.strip() for t in body.splitlines()]
    new=transform(seq,free,extent,info["panels"]-1,key)
    assert body=="".join("\t"+s+"\n" for s in seq)
    asm=left+"".join("\t"+s+"\n" for s in new)+right
    if control[-1]:
        asm=allocate(asm,extent,extent+16)
        info["extra_registers"]+=16
    info.update(control=base,shift=list(control),
                moved_dots=(info["panels"]-2)*control[0])
    assert asm.count(DOT)==raw.count(DOT)==static_mmac(name,key)
    return asm,info
