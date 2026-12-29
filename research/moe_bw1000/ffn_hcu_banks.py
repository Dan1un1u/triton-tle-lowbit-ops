"""M178. Isolate the lead distance of vector reads in two owned gfx936 loops.

Only used by the laboratory. Regenerate a source-level assembly schedule
before invoking the image's unmodified assembler. Refuse any instruction
or allocation drift in the source loops. Preserve all TTL and ABI settings.
"""
import hashlib
import re

from ffn_hcu_issue import BRANCH, DOT, registers, verify

SIGNATURE={
    "gate":("159dc7f0f4ef052d384ad4f43c48410b230e52edde3d8c66dae9d4dd396c15b6",90,137,32),
    "down":("0be872df3d9701a073508ddfb420493df3674c3d8c39c85514831842f08fd46d",75,123,12),
}
# bank count, load distance, next load location, hold back last eight MMAC
BANKS={"original":(1,1,0,False),"pair":(1,1,0,False),"rename":(2,1,0,False),
       "ahead":(2,2,0,False),"after_read":(2,2,10,False),
       "midway":(2,2,16,False),"overlap":(2,2,0,True)}

# M189. Compare the ordering of DS reads and next global reads separately
# from unrolling, extra registers, distance, and distribution of the final
# matrix instructions. Single-loop rows retain the compiler's one-K64 body.
PUBLISH={"original":BANKS["original"],"local":(1,1,10,False),
         "local_stream":(1,1,10,"stream8"),"pair_read":(1,1,10,False),
         "rename_read":(2,1,10,False),"ahead":BANKS["ahead"],
         "after_read":BANKS["after_read"],"publish8":(2,2,10,"stream8"),
         "publish16":(2,2,10,"stream16")}
SINGLE={"local","local_stream"}


def recipe(key):
    return PUBLISH[key] if key in PUBLISH else BANKS[key]


def postpone(ops,how):
    if not how: return []
    n=16 if how=="stream16" else 8
    delayed=[i for i,line in enumerate(ops) if line.startswith(DOT)][-n:]
    assert len(delayed)==n and ops[58:60]==["s_waitcnt lgkmcnt(0)","s_barrier"]
    # Each delayed dot uses only register operands, fully available at
    # lgkmcnt(0), disjoint from all four publication instructions.
    writes=set.union(*(registers(s) for s in ops[58:]))
    assert all(not (registers(ops[i]) & writes) for i in delayed)
    return delayed


def publish(body,stores,tail,stream):
    assert sum(s.startswith("ds_write") for s in stores)==4
    assert not tail or len(tail) in (8,16)
    k=0
    for s in stores:
        body.append(s)
        if stream and s.startswith("ds_write"):
            q=len(tail)//4
            body.extend(tail[k:k+q])
            k+=q
    if not stream: body.extend(tail)
    else: assert k==len(tail)
    assert all(x.startswith(DOT) for x in tail)


def single_order(ops,how):
    """Place all three VMEM requests after the eight DS reads, before wait."""
    delayed=postpone(ops,how)
    perm=[4,5,*range(8,16),0,1,2,3,6,7]
    assert not (set.union(*(registers(o) for o in ops[8:16])) &
                set.union(*(registers(ops[i]) for i in (0,1,2,3,6,7))))
    early=[ops[j] for j in perm]+[ops[i] for i in range(16,60) if i not in delayed]
    publish(early,ops[60:-1],[ops[j] for j in delayed],bool(how))
    result=early+[ops[-1]]
    assert sorted(result)==sorted(ops)
    assert [x for x in result if x.startswith(DOT)]==[x for x in ops if x.startswith(DOT)]
    return result


def schedule(n,key):
    """Symbolic proof of the temporal slot use, including the drain."""
    banks,distance,_,_=recipe(key)
    assert n>2 and n%2==0 and distance<=banks and 1<=distance<=2
    # x and both w vectors use one slot. VMEM issues complete in load
    # order. Each publication waits for all but the newer load triple.
    next_index=1
    staged=0
    pending=[]
    if distance==2:
        pending.append((1,0))
        next_index+=1
    stream=[]
    for j in range(n-1):
        if next_index<n:
            new=(next_index,(next_index-1)%banks)
            assert all(k!=new[1] for _,k in pending)
            pending.append(new)
            next_index+=1
        else:
            new=None
        assert staged==j
        issue,slot=pending.pop(0)
        assert issue==j+1 and slot==j%banks
        stream.append((j,new,slot,len(pending)*3))
        staged=issue
        if j==n-3:
            assert (next_index-2)*64==(n-4+distance)*64
    assert not pending and staged==n-1 and next_index==n
    return stream


def move(op,base,start):
    # Only loads, the Down X address and DS publication operations advance.
    # Every MMAC accumulator and LDS read keeps its original VGPR.
    def repl(match):
        lo,hi,scalar=match.groups()
        def t(idx):
            a=int(idx)
            return str(a-base+start if base<=a<base+12 else a)
        return "v"+t(scalar) if scalar else "v["+t(lo)+":"+t(hi)+"]"
    return re.sub(r"\bv\[(\d+):(\d+)\]|\bv(\d+)",repl,op)


def match(text,name):
    lines=text.splitlines(keepends=True)
    matches=[]
    for i,line in enumerate(lines):
        if "Inner Loop Header" not in line: continue
        label=line.split(":")[0].strip()
        end=next(k for k in range(i+1,len(lines)) if lines[k].strip()==BRANCH+label)
        ops=[s.strip() for s in lines[i+1:end+1] if s.strip() and not s.strip().startswith((".loc",";"))]
        if sum(x.startswith(DOT) for x in ops)==32:
            matches.append((i,end,label,ops))
    (i,end,label,ops),=matches
    verify(name,ops,list(range(len(ops))))
    assert hashlib.sha256("\n".join(ops).encode()).hexdigest()==SIGNATURE[name][0]
    assert sum(x.strip()=="s_movk_i32 s21, 0xffc0" for x in lines[:i])==1
    return lines,i,end,label,ops


def allocate(text,old,new):
    if old==new: return text
    for field,before,after in ((".amdhsa_next_free_vgpr",old,new),
                                (".vgpr_count:",old,new),("; NumVgprs:",old,new),
                                ("; VGPRBlocks:",(old-1)//4,(new-1)//4),
                                ("; NumVGPRsForWavesPerEU:",old,new)):
        text,count=re.subn("("+re.escape(field)+r"\s+)"+str(before)+r"\b",
                           lambda m:m.group(1)+str(after),text)
        assert count==1,field
    # The occupancy *comment* is now stale. Query the loaded code instead.
    return re.sub(r"(?m)^; Occupancy: .*$","; Query launch limits from HIP",text)


def edit(text,name,key):
    sig,first,free,n=SIGNATURE[name]
    banks,distance,place,overlap=recipe(key)
    lines,i,end,label,ops=match(text,name)
    stream=schedule(n,key)
    details=dict(loop=sig,panels=n,banks=banks,loads=3*(n-1),distance=distance,
                 barrier_pairs=n-1,main_mmac=32*(n-1),extra_registers=(banks-1)*12,
                 prefetch_after=place,overlap=overlap)
    if key=="original": return text,details
    if key in SINGLE:
        body=single_order(ops,overlap)
        lines[i+1:end+1]=["\t"+x+"\n" for x in body]
        return "".join(lines),details
    compare=38 if name=="gate" else 57
    bumps=[16,36,37] if name=="gate" else [16,17,18]
    sample=[0,1,2,3,6,7]+bumps
    inner=[x for x in range(60) if x not in sample and x!=compare]
    assert ops[compare]=="s_cmpk_lt_u32 s21, "+hex(64*(n-2))
    assert all(move(ops[j],first,free)==ops[j] for j in inner)
    def renamed(ix,b):
        return [move(ops[j],first,free if b else first) for j in ix]
    def block(index):
        _,new,slot,depth=stream[index]
        early=renamed(sample,new[1]) if new else []
        point=0 if place==0 else inner.index(15)+1 if place==10 else inner.index(35)+1
        delayed=postpone(ops,overlap)
        body=[ops[j] for j in inner if j not in delayed]
        body[point:point]=early
        stores=[]
        for x in renamed(range(60,len(ops)-1),slot):
            if x.startswith("s_waitcnt vmcnt("):
                prior=int(x.split("(")[1][:-1])
                assert prior in (0,2)
                x="s_waitcnt vmcnt("+str(prior+depth)+")"
            stores.append(x)
        publish(body,stores,[ops[j] for j in delayed],isinstance(overlap,str))
        assert [x for x in body if x.startswith(DOT)]==[x for x in ops if x.startswith(DOT)]
        assert sum(x.startswith(DOT) for x in body)==32
        assert body.count("s_barrier")==2
        return body
    # One prologue for K0 already emitted by the compiler. Two bodies run
    # (n-2)/2 times, then one drain. K(n-1) remains the original epilogue.
    pref=renamed(sample,0) if distance==2 else []
    cmp="s_cmpk_lt_u32 s21, "+hex((n-4+distance)*64)
    loop=block(0)+block(1)+[cmp,ops[-1]]
    assert all(block(j)==block(j%2) for j in range(n-2))
    drain=block(n-2)
    lines[i:end+1]=["\t"+x+"\n" for x in pref]+[lines[i]]+["\t"+x+"\n" for x in loop+drain]
    result=allocate("".join(lines),free,free+details["extra_registers"])
    assert result.count(DOT)==text.count(DOT)+64
    return result,details
