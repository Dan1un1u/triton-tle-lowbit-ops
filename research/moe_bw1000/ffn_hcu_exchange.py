"""M237. Read X while publishing W, then read W while publishing the next X.

Split the 32 MMAC operations into two equal groups. In the overlapped
cases every dot gets its two operands from the previous pair of phases.
The LDS footprint stays at 24 KiB inside the existing 32 KiB reservation.
"""
from ffn_hcu_banks import SIGNATURE, match, move, allocate, edit as control
from ffn_hcu_uniform import CONTROLS, static_mmac as count
from ffn_hcu_issue import DOT, registers
from ffn_hcu_rotor import X, W, FENCE, check_address_program, remap, audit


# First operand read, when to send the outputs, how much of the second
# operand to read before the high half, global ring depth (0 = local).
VARIANTS={
    "xserial":("x","serial",4,0), "wserial":("w","serial",4,0),
    "xfront":("x","front",4,0),   "wfront":("w","front",4,0),
    "xeven":("x","split",4,0),    "weven":("w","split",4,0),
    "xlate":("x","late",4,0),     "wlate":("w","late",4,0),
    "xsmall":("x","split",2,0),   "wsmall":("w","split",2,0),
    "xflip":("x","split",2,4),    "wflip":("w","split",2,4),
}
CASES=CONTROLS+tuple(VARIANTS)


def setup(name,key):
    first,mode,prefix,d=VARIANTS[key]
    n=SIGNATURE[name][-1]
    if not d: d=2 if name=="gate" else 4
    elif name=="down": d=2
    turns=(n-1-d)//d*d
    assert turns>=d and turns<n-2
    return first,mode,prefix,d,n,turns


def static_mmac(name,key):
    if key in CONTROLS:return count(name,key)
    _,_,_,d,n,turns=setup(name,key)
    return 80+32*(n-1-turns+d)


def layout(n,first):
    """Derive ownership before assembly. A phase ends with one wait and barrier."""
    assert first in ("x","w") and n in (12,32)
    second="x" if first=="w" else "w"
    def loc(k,i):return {j:(k,i) for j in ((0,1) if k=="w" else (2,))}
    trace=[(loc(first,0),{})]
    for i in range(n-1):
        if i:trace.append((loc(first,i),loc(second,i)))
        trace.append((loc(second,i),loc(first,i+1) if i<n-2 else {}))
    trace.append(({},dict(loc("x",n-1))|loc("w",n-1)))
    assert len(trace)==2*n-1
    check(trace,n)
    return trace


def check(trace,n):
    memory={0:("w",0),1:("w",0),2:("x",0)}
    visited=[]
    for source,dest in trace:
        assert source.keys().isdisjoint(dest) and not dest.keys() & memory.keys()
        assert source.keys()|dest.keys()<=set(range(3))
        for addr,val in source.items():
            assert memory.get(addr)==val
            del memory[addr]
            visited.append((addr,*val))
        memory.update(dest)
    assert memory=={0:("w",n-1),1:("w",n-1),2:("x",n-1)}
    assert sorted(visited)==[(j,k,i) for j,k in enumerate(("w","w","x")) for i in range(n-1)]


def edit(text,name,key):
    if key in CONTROLS:return control(text,name,key)
    a,mode,prefix,d,n,turns=setup(name,key)
    b="w" if a=="x" else "x"
    sig,start,free,_=SIGNATURE[name]
    lines,begin,end,_,ops=match(text,name)
    prelude=check_address_program(lines[:begin],ops,name)
    trace=layout(n,a)
    first=free+(d-1)*12
    base=[x for x in ops if x.startswith(DOT)]
    read={"x":[ops[j] for j in X],"w":[ops[j] for j in W]}
    wr={"x":[x for x in ops[60:] if x.startswith("ds_write_b64 ")],
        "w":[x for x in ops[60:] if x.startswith("ds_write2st64_b64 ")]}
    assert len(base)==32 and len(wr[a])==len(wr[b])==2
    # In phase B the previous low 16 MMAC have all retired. Reuse the
    # low half of operand B immediately. The high half can either use
    # alternate VGPRs or issue its reads after the high 16 MMAC.
    swap=read[a]+read[b][2:prefix]
    regs=[v for op in swap for v in sorted(registers(op.split(",")[0]))]
    rename={src:j+first for j,src in enumerate(regs)}
    assert len(rename)==len(regs)==8+prefix*4 and max(regs)<free
    assert first+len(regs)<=192
    def tile(op,i):
        return remap(op,rename) if i&1 else op
    def readback(i,k):
        return [tile(op,i) for op in read[k]]
    def mac(i,half):
        return [tile(op,i) for op in base[half*16:half*16+16]]
    def packet(op,i):
        bank=(i-1)%d
        return move(op,start,start if bank==0 else free+12*(bank-1))
    last=0
    pending={}
    def fetch(i):
        nonlocal last
        if i>=n:return []
        assert last+1==i and (i-1)%d not in pending
        pending[(i-1)%d]={a:i,b:i}
        last=i
        indices=[0,1,2,3,6,7,16]+([36,37] if name=="gate" else [17,18])
        return [packet(ops[j],i) for j in indices]
    def put(i,k):
        idx=(i-1)%d
        assert pending[idx].get(k)==i
        del pending[idx][k]
        if not pending[idx]: del pending[idx]
        wait=3*(last-i)+(2 if k=="x" else 0)
        assert 0<=wait<15
        return [f"s_waitcnt vmcnt({wait})"]+[packet(x,i) for x in wr[k]]
    def stage(reads,st,dots):
        assert len(dots)==16
        if mode=="serial":return dots+reads+st
        if mode=="front":return reads+st+dots
        if mode=="late":return reads+dots+st
        assert mode=="split" and len(st) in (0,3)
        return reads[:2]+st[:2]+dots[:8]+reads[2:]+st[2:]+dots[8:]
    def pair(i):
        assert 0<i<=n-2
        body=FENCE+stage(readback(i,a),put(i,b),mac(i-1,0))
        next_read=readback(i,b)
        flush=fetch(i+d)
        nxt=put(i+1,a) if i<n-2 else []
        body+=FENCE+flush+stage(next_read[:prefix],nxt,mac(i-1,1))+next_read[prefix:]
        return body

    pre=sum((fetch(i) for i in range(1,d+1)),[])
    pre+=FENCE+readback(0,a)+FENCE+readback(0,b)+put(1,a)
    rings=[sum((pair(j+i) for i in range(d)),[]) for j in range(1,turns+1,d)]
    assert all(q==rings[0] for q in rings) and last==turns+d
    loop=rings[0]+["s_cmpk_lt_u32 s21, "+hex(64*(last-1)),ops[-1]]
    drain=sum((pair(j) for j in range(turns+1,n-1)),[])
    drain+=FENCE+put(n-1,"x")+mac(n-2,0)+put(n-1,"w")+mac(n-2,1)
    seq=pre+loop*len(rings)+drain
    assert not pending and last==n-1 and seq.count(ops[16])==n-1
    assert seq.count("s_barrier")==len(trace)
    assert sum(x.startswith("buffer_load_") for x in seq)==3*(n-1)
    assert [x for x in seq if x.startswith(DOT)]==sum((mac(i,0)+mac(i,1) for i in range(n-1)),[])
    assert audit(seq,ops,trace,rename,extra=8+4*prefix)==32*(n-1)
    lines[begin:end+1]=["\t"+x+"\n" for x in pre]+[lines[begin]]+["\t"+x+"\n" for x in loop+drain]
    updated=allocate("".join(lines),free,first+len(regs))
    assert updated.count(DOT)==static_mmac(name,key)
    return updated,dict(loop=sig,prelude=prelude,panels=n,banks=d,distance=d,exchange=key,
                        main_mmac=32*(n-1),loads=3*(n-1),published=2*(n-1),
                        fences=len(trace),extra_registers=first+len(regs)-free)
