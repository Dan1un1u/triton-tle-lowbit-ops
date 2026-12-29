"""M174. Move independent operations in the emitted gfx936 K64 loop.

This is an optional post-schedule on our own generated kernel. No toolchain
install, binary patching, register allocation, predication or math changes.
Require an exact structural match and preserve the order of every MMAC and
every memory, barrier and wait instruction (except W crossing the LDS wait).
"""
import hashlib
import re

# (W ahead of the publication barrier, how many MMACs to hold back, where)
ISSUE={"original":(False,0,"none"),"w_first":(True,0,"none"),
       "fence":(False,8,"barrier"),"after":(False,8,"after"),
       "stream":(False,8,"stream"),"w_stream":(True,8,"stream")}
DOT="v_mmac_i32_16x16x32_i8 "
BRANCH="s_cbranch_scc1 "
BARRIER="s_barrier"
ALLOWED={"gate":67,"down":66}


def order(name,key):
    """The final 8 MMACs use only VGPR operands from completed DS reads."""
    n=ALLOWED[name]
    pre,delay,point=ISSUE[key]
    rows=list(range(n))
    if pre:
        rows[4:8]=[6,7,4,5]
    if delay:
        # Leave Down's comparison among the other scalar instructions.
        last=58 if name=="gate" else 57
        tail=rows[last-delay:last]
        del rows[last-delay:last]
        if point=="stream":
            # After each DS write leave 2 MMACs before the next store.
            stores=[61,62,64,65] if name=="gate" else [61,62,63,64]
            for ii,target in enumerate(stores):
                idx=rows.index(target)+1
                rows[idx:idx]=tail[ii*2:ii*2+2]
        else:
            at=rows.index(59)+1 if point=="barrier" else n-1-delay
            rows[at:at]=tail
    if sorted(rows)!=list(range(n)) or rows[-1]!=n-1:
        raise ValueError("not a permutation")
    return rows


def registers(line):
    # All operands in the moved MMAC group are VGPRs.
    out=set(int(v) for v in re.findall(r"\bv(\d+)\b",line))
    for a,b in re.findall(r"\bv\[(\d+):(\d+)\]",line):
        out.update(range(int(a),int(b)+1))
    return out


def verify(name,ops,idx):
    """Reject compiler drift, preserving relative order of all dependencies."""
    assert len(ops)==ALLOWED[name]
    assert ops[4:6]==["s_waitcnt lgkmcnt(0)",BARRIER] and ops[58:60]==ops[4:6]
    assert [i for i,o in enumerate(ops) if o==BARRIER]==[5,59]
    assert [i for i,o in enumerate(ops) if o.startswith("buffer_load_dwordx4 ")]==[3,6,7]
    assert [i for i,o in enumerate(ops) if o.startswith("ds_read")]==list(range(8,16))
    assert all(t.startswith(("s_waitcnt vmcnt(","ds_write")) for t in ops[60:-1])
    assert sum(s.startswith("ds_write") for s in ops)==4
    assert ops[60].startswith("s_waitcnt vmcnt(")
    last=58 if name=="gate" else 57
    if last==57: assert ops[57].startswith("s_cmpk_lt_u32 ")
    assert ops[last-9]=="s_waitcnt lgkmcnt(0)"
    assert all(line.startswith(DOT) for line in ops[last-8:last])
    assert ops[-1].startswith(BRANCH)
    orig=[i for i,t in enumerate(ops) if t.startswith(DOT)]
    assert len(orig)==32 and [i for i in idx if i in orig]==orig
    # W loads use the same pointers and same pre-issue register values.
    # Their relative order with respect to all VMEM instructions is fixed.
    touched=set(range(last-8,last))|{6,7}
    assert [i for i in idx if i not in touched]==[i for i in range(len(idx)) if i not in touched]
    assert [i for i in idx if i in (3,6,7)]==[3,6,7]
    assert idx.index(6) in (4,6) and idx.index(7)==idx.index(6)+1
    # Every input to the delayed dots was read before lgkmcnt(0).
    # The LDS overwrite affects no source, destination or address register.
    dots=set.union(*(registers(o) for o in ops[last-8:last]))
    assert dots and dots.isdisjoint(set.union(*(registers(o) for o in ops[58:])))
    assert all(idx.index(last-9)<idx.index(i)<idx.index(len(ops)-1) for i in range(last-8,last))


def edit(text,name,key):
    lines=text.splitlines(keepends=True)
    loops=[]
    for start,line in enumerate(lines):
        if "Inner Loop Header" not in line: continue
        label=line.split(":")[0].strip()
        stop=next(i for i in range(start+1,len(lines)) if lines[i].strip()==BRANCH+label)
        if sum(l.strip().startswith(DOT) for l in lines[start:stop])==32:
            loops.append((start,stop))
    (start,stop),=loops
    pos=[]
    for i in range(start+1,stop+1):
        x=lines[i].strip()
        if not x or x.startswith((".loc",";")): continue
        if not x.startswith(("s_","v_","buffer_","ds_")):
            raise ValueError("unexpected interior label or instruction")
        pos.append(i)
    orig=[lines[i] for i in pos]
    ops=[x.strip() for x in orig]
    idx=order(name,key)
    verify(name,ops,idx)
    for i,src in zip(pos,idx): lines[i]=orig[src]
    normalized=lambda y:hashlib.sha256("\n".join(y).encode()).hexdigest()
    reordered=[ops[i] for i in idx]
    evidence=dict(base=normalized(ops),issue=normalized(reordered),
                  instructions=len(idx),moved=sum(i!=j for i,j in enumerate(idx)),
                  dots_after_publish=sum(x.startswith(DOT) for x in reordered[idx.index(59)+1:]),
                  dots_after_first_write=sum(x.startswith(DOT) for x in reordered[idx.index(61)+1:]),
                  loads_before_sync=sum(x.startswith("buffer_load") for x in reordered[:idx.index(5)]))
    return "".join(lines),evidence
