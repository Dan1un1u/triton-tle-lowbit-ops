"""Exact indexing and compilation checks for the gfx936 wave-local Gate study."""
import hashlib
import re

# One bit per operand. Bit 0 is activation, bit 1 is expert weight.
CASES={"plain":(0,0),"x_load":(1,0),"x_keep":(1,1),"w_load":(2,0),"w_keep":(2,2),
       "both_load":(3,0),"both_x":(3,1),"both_w":(3,2),"both_keep":(3,3)}
PANELS={f"l{i}_{'keep' if j else 'read'}":(i,j) for i in range(4) for j in (0,2)}


def lane_addr(c,p):
    return c//16*64+p*16+c%4*4+(c%16)//4


def loc(r,p):
    return 4*r+(p^((r>>1)&3))


def validate(height,owner,passed,layout=None):
    """Trace a K64 iteration. The six column blocks differ by a common translation."""
    assert height in (32,64,128) and 0<=owner<=3 and 0<=passed<=3 and not passed&~owner
    if height<128:
        passed=0
        owner=0 if layout is None else 2
    if layout is not None: assert layout in range(4) and owner==2
    wloc=lane_addr if layout and layout&1 else loc
    count=height//32
    memory={}
    live={}
    for t in range(512):
        q=t//16%4
        m=t//64%2
        n=t//128
        r=(m*64+n*16+t%16) if owner&1 else t//4
        a=(t%4*4+t%16//4) if owner&2 else t//4%16
        px=q if owner&1 else t%4
        pw=q if owner&2 else t%4
        def send(i,key,src):
            assert i not in memory and 0<=i<1536
            memory[i]=live[t,key]=src
        if r<height:send(loc(r,px),"x",("x",r,px))
        for g in (0,1):
            send(512+wloc(n*64+m*16+a,pw)+g*128,g,("w",n*32+m*16+a+g*128,pw))
        if layout and layout&2:
            assert lane_addr(a,pw)==t%64
    assert len(memory)==(height+256)*4
    assert len(set(memory.values()))==len(memory)
    writes=set()
    reads=0
    for t in range(512):
        q=t//16%4
        m=t//64%2
        n=t//128
        wr=t%4*4+t%16//4
        for j in range(4):
            k=512+wloc(n*64+(j^m)*16+wr,q)
            b=memory[k]
            assert b==("w",n*32+((j%2)^m)*16+j//2*128+wr,q)
            if j%2==0 and passed&2: assert b==live[t,j//2]
            else: reads+=1
        for i in range(count):
            row=m*count*16+(i^(n&(count-1)))*16+t%16
            v=memory[loc(row,q)]
            assert v==("x",row,q)
            if i==0 and passed&1:assert v==live[t,"x"]
            else:reads+=1
            for j in range(2):
                col=n*32+(j^m)*16+q*4
                assert 0<=col<128 and 0<=row<height
                assert (row,col) not in writes
                writes.add((row,col))
    assert len(writes)==height*32
    assert reads==512*(count+4-passed)
    return dict(writes_B=len(memory)*16,reads_B=reads*16,output_B=len(writes)*8)


def emitted(code,lane=False):
    family=PANELS if lane else CASES
    symbol="lane_w" if lane else "retain"
    found=list(re.finditer(r"^_ZN8selfread6"+symbol+r"ILi(\d+)ELi(\d+)ELi(\d+)E\w+:",code,re.M))
    assert len(found)==len(family)
    out={}
    for ix,s in enumerate(found):
        i,own,passed=map(int,s.groups())
        key=list(family)[i]
        assert family[key]==(own,passed) and key not in out
        layout=own if lane else None
        if lane:own=2
        a=code[s.start():found[ix+1].start() if ix+1<len(found) else len(code)]
        body=a.split(".Lfunc_end")[0]
        fields={x:int(y) for x,y in re.findall(r"; (\w+): (\d+)",a)
                if x in ("NumVgprs","NumSgprs","ScratchSize","Occupancy")}
        ops={op:body.count(op) for op in ("ds_read_b128","ds_write_b128","s_barrier",
                    "v_mmac_i32_16x16x32_i8","buffer_load_dwordx4")}
        assert ops["v_mmac_i32_16x16x32_i8"]==112 and ops["ds_read_b128"]==38-2*passed
        assert ops["ds_write_b128"]==ops["buffer_load_dwordx4"]==18 and ops["s_barrier"]==9
        assert fields["ScratchSize"]==0
        out[key]=dict(case=i,owners=own,forwarded=passed,issued=ops,regs=fields,
                      assembly=hashlib.sha256(body.encode()).hexdigest(),
                      full_panel=validate(128,own,passed,layout))
        if lane:out[key]["layout"]=layout
    return out
