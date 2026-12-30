"""M230. Reuse otherwise dormant registers in the 32 and 64 row branches.

A 128-row group chooses the 32 KiB launch reservation, including the VGPR
budget. In the smaller arms v96 and above have no incoming data. Use a
separate prefetch ring in those arms. Do not change the 128-row arm,
the row split, workgroup grid, scales, MMAC or output order.
"""
from collections import Counter
from hashlib import sha256
from ffn_hcu_banks import SIGNATURE,edit as schedule
from ffn_hcu_number import change
from ffn_hcu_issue import DOT,BRANCH,registers

HOT={"gate":"publish8","down":"offset5"}
# digest of original instructions, first weight, activation, loop counter
DATA={
    ("gate",8):("83d577d5b1764c4fb4b75935b026c746657248db8d5669384b91e1f8f5a34f6b",33,58,3),
    ("gate",16):("64b88419b668f6ec433f8f6652f2bb0480b62aac645a4bec3de74f173b27d8a0",55,87,18),
    ("down",8):("f5121c1c242ac5bf32cd43e10d10253539f05310d8ad100ed47a1b13fb7acdde",37,61,1),
    ("down",16):("99be5fbe9395c13ac987d54dbe3b785e078e6b4252b0689c4afcf70f02bec59b",50,82,1),
}
ORIGINAL=("original","publish8","delay4","offset5")
# ring depth in 32/64 route rows, MMACs interleaved with the 3 LDS stores
VARIANTS=dict(late=(1,1,0),pair=(2,2,0),quad=(4,4,0),
              stream2=(2,2,4),stream4=(4,4,4),
              only32=(4,0,0),only64=(0,4,0))
CASES=ORIGINAL+tuple(VARIANTS)


def static_mmac(name,key):
    if key in ORIGINAL:
        return dict(original=112,publish8=176,delay4=304,
                    offset5=80+32*(SIGNATURE[name][-1]-1))[key]
    return static_mmac(name,HOT[name])+sum((max(1,d)-1)*2*k for k,d in zip((8,16),VARIANTS[key]))


def ring(n,d):
    assert d in (1,2,4) and n in (12,32) and n%d==0
    # Check every reused slot and every wait in dynamic execution order.
    state={p:p for p in range(d-1)}
    timeline=[]
    for j in range(n-1):
        new=j+d-1
        if new<n-1:
            assert new%d not in state
            state[new%d]=new
        else:
            new=None
        assert state.pop(j%d)==j
        ahead=len(state)*3
        assert 0<=ahead<=9
        timeline.append((new,j%d,ahead))
    assert not state
    return timeline


def remap(name,mac,slot):
    _,w,x,_=DATA[name,mac]
    if slot==0:return {}
    assert 1<=slot<4
    first=96+12*(slot-1)
    keys=list(range(w,w+8))+list(range(x,x+mac//8))
    assert len(set(keys))==len(keys)
    table={t:first+k for k,t in enumerate(keys)}
    assert set(table).isdisjoint(table.values()) and max(table.values())<132
    return table


def process(ops,name,mac,depth,scatter):
    digest,_,_,ctr=DATA[name,mac]
    assert sha256("\n".join(ops).encode()).hexdigest()==digest
    n=SIGNATURE[name][-1]
    counter=f"s_cmpk_lt_u32 s{ctr}, {hex((n-2)*64)}"
    assert ops.count(counter)==1 and ops[-1].startswith(BRANCH)
    start=next(j for j,s in enumerate(ops) if s.startswith("s_add_i32"))
    sample=[0,1,2,3,6,7,start,start+1,start+2]
    assert ops[start]==f"s_add_i32 s{ctr}, s{ctr}, 64"
    main=[s for j,s in enumerate(ops[:-1]) if j not in sample and s!=counter]
    assert main[0:2]==["s_waitcnt lgkmcnt(0)","s_barrier"]
    pub=main.index("s_waitcnt vmcnt(2)")
    assert main[pub-1]=="s_barrier" and main.count("s_barrier")==2
    assert sum(s.startswith(DOT) for s in main)==mac
    wait=next(j for j in range(2,pub) if not main[j].startswith("ds_read"))
    assert all(s.startswith("ds_read") for s in main[2:wait])
    assert sum(s.startswith("ds_write") for s in main[pub:])==3
    assert not {v for s in ops for v in registers(s) if v>=96}
    tables=[remap(name,mac,k) for k in range(depth)]
    active=set(remap(name,mac,1))
    assert all(not (registers(s)&active) for s in main if not s.startswith("ds_write"))
    def prefetch(idx):
        return [change(ops[x],tables[idx%depth]) for x in sample]
    blocks=[]
    for new,slot,ahead in ring(n,depth):
        prefix=main[:wait]+(prefetch(new) if new is not None else [])
        block=prefix+main[wait:pub]
        tail=[]
        for s in main[pub:]:
            if s.startswith("s_waitcnt vmcnt("):
                prior=int(s.split("(")[1][:-1])
                assert prior in (0,2)
                s=f"s_waitcnt vmcnt({prior+ahead})"
            if s.startswith("ds_write"):s=change(s,tables[slot])
            tail.append(s)
        if scatter:
            all_dots=[s for s in main if s.startswith(DOT)]
            held=all_dots[-scatter:]
            assert len(held)==4 and len(set(all_dots))==mac
            assert all(not (registers(s)&(active|set(tables[slot].values()))) for s in held)
            block=[s for s in block if s not in held]
            # Down32 originally emits all dots after the stores. Move its
            # prefix past the barrier but before the first VM wait. These
            # use completed LDS reads, never the next global-load registers.
            block.extend(s for s in tail if s.startswith(DOT) and s not in held)
            tail=[s for s in tail if not s.startswith(DOT)]
            for s in tail:
                block.append(s)
                if s.startswith("ds_write"):
                    block.append(held.pop(0))
            assert len(held)==1
            block.extend(held)
        else:
            block+=tail
        assert [s for s in block if s.startswith(DOT)]==[s for s in main if s.startswith(DOT)]
        assert [s for s in block if s.startswith("ds_read")]==main[2:wait]
        assert block.count("s_barrier")==2
        blocks.append(block)
    pre=[s for j in range(depth-1) for s in prefetch(j)]
    k=n-depth
    assert all(blocks[j]==blocks[j%depth] for j in range(k))
    loop=[s for b in blocks[:depth] for s in b]
    drain=[s for b in blocks[k:] for s in b]
    seq=pre+loop*(k//depth)+drain
    assert sum(s.startswith("buffer_load") for s in seq)==(n-1)*3
    assert seq.count(ops[start])==n-1
    assert [s for s in seq if s.startswith(DOT)]==[s for s in ops if s.startswith(DOT)]*(n-1)
    return pre,loop+[counter,ops[-1]]+drain


def edit(text,name,key):
    if key in ORIGINAL:return schedule(text,name,key)
    assert key in VARIANTS
    base,receipt=schedule(text,name,HOT[name])
    small=(".LBB0_12:" if name=="gate" else ".LBB0_14:")
    first,rest=base.split(small,1)
    assert max(registers(first))<96
    assert SIGNATURE[name][2]+receipt["extra_registers"]>=132
    vals=VARIANTS[key]
    lines=first.splitlines(keepends=True)
    found=Counter()
    for i in reversed(range(len(lines))):
        if "Inner Loop Header" not in lines[i]:continue
        label=lines[i].split(":")[0].strip()
        end=next(q for q in range(i+1,len(lines)) if lines[q].strip()==BRANCH+label)
        ops=[s.strip() for s in lines[i+1:end+1] if s.strip() and not s.strip().startswith((".loc",";"))]
        mac=sum(s.startswith(DOT) for s in ops)
        assert mac in (8,16)
        found[mac]+=1
        depth=vals[mac//8-1]
        if not depth:continue
        ctr=DATA[name,mac][-1]
        assert any(t.strip()==f"s_movk_i32 s{ctr}, 0xffc0" for t in lines[:i])
        pre,loop=process(ops,name,mac,depth,vals[2])
        lines[i:end+1]=["\t"+s+"\n" for s in pre]+[lines[i]]+["\t"+s+"\n" for s in loop]
    assert found=={8:1,16:1}
    result="".join(lines)+small+rest
    assert result.count(DOT)==static_mmac(name,key)
    receipt.update(tail=key,tail_depth=list(vals[:2]),tail_dots=vals[-1],full=HOT[name])
    return result,receipt
