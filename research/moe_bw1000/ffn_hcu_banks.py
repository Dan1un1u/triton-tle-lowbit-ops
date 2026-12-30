"""M178. Isolate the lead distance of vector reads in two owned gfx936 loops.

Only used by the laboratory. Regenerate a source-level assembly schedule
before invoking the image's unmodified assembler. Refuse any instruction
or allocation drift in the source loops. Preserve all TTL and ABI settings.
"""
import hashlib
import re

from ffn_hcu_issue import BRANCH, DOT, registers, verify
from ffn_hcu_slice import KEYS as SLICE_KEYS, shifted
from ffn_hcu_pages import STUDIES as PAGE_KEYS, EXTENT, pages, relocate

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
SLICE={"original":BANKS["original"],"publish8":PUBLISH["publish8"],
       **dict.fromkeys(SLICE_KEYS,PUBLISH["publish8"])}
PAGES={"original":BANKS["original"],"publish8":PUBLISH["publish8"],
       **{k:PUBLISH["publish16" if v[-1]=="stream16" else "publish8"] for k,v in PAGE_KEYS.items()}}
DEPTH={"original":BANKS["original"],"publish8":PUBLISH["publish8"],
       "unroll4":PUBLISH["publish8"],"slots4":(4,2,10,"stream8"),
       "delay3":(4,3,10,"stream8"),"delay4":(4,4,10,"stream8"),
       "xfirst":(2,2,"xfirst","stream8"),"xmid":(2,2,"xmid","stream8")}
# M214. Fully unroll only the verified 12/32 panel loops. No larger than
# the five slots whose final wait still fits the low 4 bits of vmcnt.
FOLD={"linear2":(2,"plain"),"linear4":(4,"plain"),"linear5":(5,"plain"),
      "fuse_x2":(2,"x"),"fuse_x4":(4,"x"),"offset2":(2,"both"),
      "offset4":(4,"both"),"offset5":(5,"both")}
FLAT={**{k:DEPTH[k] for k in ("original","publish8","delay4")},
      **{k:(d,d,10,"stream8") for k,(d,_) in FOLD.items()}}


def unroll(key):
    return 4 if key in ("unroll4","slots4","delay3","delay4") else 2


def recipe(key):
    if key in FOLD: return FLAT[key]
    if key in PAGE_KEYS: return PAGES[key]
    if key in SLICE_KEYS: return SLICE[key]
    if key in DEPTH: return DEPTH[key]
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
    period=unroll(key)
    assert n>period and n%period==0
    if key in FOLD:
        assert 1<=distance==banks<=5
    else:
        assert period%banks==0 and 1<=distance<=banks<=4
    # x and both w vectors use one slot. VMEM issues complete in load
    # order. Each publication waits for all but the newer load triple.
    next_index=1
    staged=0
    pending=[]
    for slot in range(distance-1):
        pending.append((next_index,slot))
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
        if key not in FOLD and j==n-period-1:
            assert (next_index-2)*64==(n-period+distance-2)*64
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
    period=unroll(key)
    lines,i,end,label,ops=match(text,name)
    stream=schedule(n,key)
    details=dict(loop=sig,panels=n,banks=banks,loads=3*(n-1),distance=distance,
                 barrier_pairs=n-1,main_mmac=32*(n-1),extra_registers=(banks-1)*12,
                 prefetch_after=place,overlap=overlap)
    if key=="original": return text,details
    if key in SLICE_KEYS:
        details.update(x_schedule=key,x_pages=1 if key=="xorder" else 2)
    if key in PAGE_KEYS:
        from ffn_hcu_pages import check_address_program, coverage
        details["prelude"]=check_address_program(lines[:i],ops,name)
        details["address_ranges"]=coverage()
        count=sum(int(keep) for _,_,keep in pages(key,n))
        details.pop("barrier_pairs")
        details.update(page_schedule=key,required_lds=EXTENT,head_barriers=n-1,
                       overwrite_barriers=count,overlap=PAGE_KEYS[key][-1])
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
        assert 0<=b<banks
        base=first if b==0 else free+12*(b-1)
        return [move(ops[j],first,base) for j in ix]
    def block(index):
        _,new,slot,depth=stream[index]
        early=renamed(sample,new[1]) if new else []
        point=0 if place==0 else inner.index(35)+1 if place==16 else inner.index(15)+1
        delayed=postpone(ops,overlap)
        body=[ops[j] for j in inner if j not in delayed]
        if place in ("xfirst","xmid") and early:
            # The first vector load gathers X. Let only this request start
            # before (or halfway through) the current LDS read cluster.
            assert inner[:10]==[4,5,*range(8,16)] and early[3].startswith("buffer_load_")
            first_pos=2 if place=="xfirst" else 6
            assert not (set.union(*(registers(s) for s in early[:4])) &
                        set.union(*(registers(s) for s in body[first_pos:point])))
            body[point:point]=early[4:]
            body[first_pos:first_pos]=early[:4]
        else:
            body[point:point]=early
        stores=[]
        for x in renamed(range(60,len(ops)-1),slot):
            if x.startswith("s_waitcnt vmcnt("):
                prior=int(x.split("(")[1][:-1])
                assert prior in (0,2)
                x="s_waitcnt vmcnt("+str(prior+depth)+")"
            stores.append(x)
        publish(body,stores,[ops[j] for j in delayed],isinstance(overlap,str))
        if key in SLICE_KEYS:
            body=shifted(body,key,index,n,depth)
        if key in PAGE_KEYS:
            body=relocate(body,key,index,n)
        assert [x for x in body if x.startswith(DOT)]==[x for x in ops if x.startswith(DOT)]
        assert sum(x.startswith(DOT) for x in body)==32
        if key not in PAGE_KEYS: assert body.count("s_barrier")==2
        return body
    # The compiler emits K0. Preserve the original final panel epilogue.
    # s21 starts at -64, advancing once per triple, including the prologue.
    pref=[x for b in range(distance-1) for x in renamed(sample,b)]
    if key in FOLD:
        from ffn_flat_address import compact
        sequence=pref+[x for j in range(n-1) for x in block(j)]
        assert sequence.count(ops[16])==n-1 and sequence.count("s_barrier")==2*(n-1)
        assert max(int(x.split("(")[1][:-1]) for x in sequence if x.startswith("s_waitcnt vmcnt("))<15
        assert sum(q.startswith("buffer_load_dwordx4 ") for q in sequence)==3*(n-1)
        compacted,receipt=compact(sequence,ops,name,n,FOLD[key][1])
        details["offsets"]=receipt
        lines[i+1:end+1]=["\t"+x+"\n" for x in compacted+[ops[compare]]]
        result=allocate("".join(lines),free,free+details["extra_registers"])
        assert result.count(DOT)==text.count(DOT)+32*(n-2)
        return result,details
    cmp="s_cmpk_lt_u32 s21, "+hex((n-period+distance-2)*64)
    loop=[x for j in range(period) for x in block(j)]+[cmp,ops[-1]]
    assert all(block(j)==block(j%period) for j in range(n-period))
    drain=[x for j in range(n-period,n-1) for x in block(j)]
    expanded=pref+loop*((n-period)//period)+drain
    assert expanded.count(ops[16])==n-1
    assert sum(x.startswith("buffer_load_dwordx4") for x in expanded)==3*(n-1)
    assert sum(x.startswith(DOT) for x in expanded)==32*(n-1)
    assert expanded.count("s_barrier")==n-1+details.get("overwrite_barriers",n-1)
    assert expanded.count("s_waitcnt vmcnt(0)")>=1
    lines[i:end+1]=["\t"+x+"\n" for x in pref]+[lines[i]]+["\t"+x+"\n" for x in loop+drain]
    result=allocate("".join(lines),free,free+details["extra_registers"])
    assert result.count(DOT)==text.count(DOT)+64*(period-1)
    return result,details
