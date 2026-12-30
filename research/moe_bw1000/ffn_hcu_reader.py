"""M240. Make each matrix input pair contiguous within LDS.

Replace a noncontiguous DS_READ2ST64_B64 by one aligned DS_READ_B128
without moving an MMAC operand to a different wave, lane or register.
The two directions of transfer can prefer different bank permutations.
"""
from collections import Counter
import re

from ffn_hcu_banks import SIGNATURE, allocate, edit as base, match
from ffn_hcu_pages import check_address_program
from ffn_hcu_short import static_mmac as old_count

CONTROL=("original","publish8","delay4","offset5")
VARIANTS={"space":(False,False,False),"rx":(True,False,True),
          "rw":(False,True,True),"both":(True,True,True),"plain":(True,True,False)}
CASES=CONTROL+tuple(VARIANTS)
START={"gate":"publish8","down":"offset5"}


def static_mmac(name,key):
    return old_count(name,key if key in CONTROL else START[name])


def address(p,d,fold):
    """Exchange the pair-distance bit d with the unswizzled 8-byte bit."""
    return ((p & ~(8|(1<<d))) | (((p>>d)&1)<<3) |
            ((((p>>3)^(p>>7))&1)<<d)) ^ (((p>>2)&32) if fold else 0)


def verify(d,fold):
    assert d in (11,12)
    write,read=Counter(),Counter()
    width=1<<(d+2)
    last=width//2
    banks=[]
    for t in range(512):
        w=(t<<4)^(t&56)
        for off in range(0,width,8192):
            x=address(w+off,d,fold)
            assert not x&(1<<d) and x==address(w,d,fold)+off
            assert address((w^8)+off,d,fold)==x+(1<<d)
            write[x]+=1
            write[x+(1<<d)]+=1
        p=(((t<<2)&0x438)|((t&15)<<6)) if d==11 else (((t&192)<<4)|((t<<2)&56)|((t&15)<<6))
        p^=(t&48)>>1
        assert not p&(1<<d)
        b=address(p,d,fold)
        assert b%16==0 and b^32==address(p^32,d,fold)
        banks.append((b%128)//16)
        for j in (0,last):
            for h in (0,32):
                for low in (0,1):
                    dest=(b^h)+j+low*8
                    assert dest==address((p^h)+j+(low<<d),d,fold)
                    read[dest]+=1
    assert set(read)==set(write)==set(range(0,width,8))
    assert set(write.values())=={1} and set(read.values())=={32768//width}
    spans=[len(set(banks[k:k+8])) for k in range(0,512,8)]
    adjacent=[len({banks[k+j] for j in (0,1,2,3,20,21,22,23)}) for k in range(0,512,32)]
    return dict(qwords=len(write),reads=sum(read.values()),continuous8=min(spans),
                split8=min(adjacent))


def change(original,out,d,write,fold,tmp,other):
    # On the write path K3 is zero. On the read path the pair-distance
    # bit is zero. Each operation below has one vector destination.
    shift=d-3 if write else 4
    seq=[]
    if write:
        seq.append(f"v_lshrrev_b32_e32 {tmp}, {shift}, {original}")
    else:
        seq.extend([f"v_lshrrev_b32_e32 {tmp}, {shift}, {original}",
                    f"v_xor_b32_e32 {tmp}, {tmp}, {original}"])
    seq.append(f"v_and_b32_e32 {tmp}, 8, {tmp}")
    if not write:seq.append(f"v_lshlrev_b32_e32 {tmp}, {d-3}, {tmp}")
    seq.extend([f"v_and_b32_e32 {out}, {hex(0xffffffff^(8|(1<<d)))}, {original}",
                f"v_or_b32_e32 {out}, {out}, {tmp}"])
    if fold:
        seq.extend([f"v_lshrrev_b32_e32 {other}, 2, {original}",
                    f"v_and_b32_e32 {other}, 32, {other}",
                    f"v_xor_b32_e32 {out}, {out}, {other}"])
    return seq


def edit(text,name,key):
    if key in CONTROL:return base(text,name,key)
    x,w,fold=VARIANTS[key]
    orig,i,_,_,ops=match(text,name)
    prelude=check_address_program(orig[:i],ops,name)
    source,rec=base(text,name,START[name])
    start=SIGNATURE[name][2]+rec["extra_registers"]
    regs=(("v72","v75","v85","v108","v76","v77") if name=="gate" else
          ("v71","v72","v69","v70","v97","v98"))
    p,q,rx,hx,rw,hw=regs
    px,pw,lx,ux,lw,uw,t,u=("v"+str(start+j)for j in range(8))
    assert start+8<=192
    begin=i-(6 if name=="gate" else 52)
    lines=source.splitlines(keepends=True)
    assert orig[begin]==lines[begin]
    count=3 if name=="gate" else 11
    ws=[j for j in range(begin,len(lines)) if lines[j].strip().startswith("ds_write")][:4*(count+1)]
    assert ws[0]==begin and len(ws)==4*(count+1)
    rs=[j for j in range(begin,ws[-4]) if lines[j].strip().startswith("ds_read")]
    assert len(rs)==8*count
    init=[]
    reads={}
    info={}
    for active,d,out,r,h,y,z in ((x,11,px,rx,hx,lx,ux),(w,12,pw,rw,hw,lw,uw)):
        if not active:continue
        info[str(d)]=verify(d,fold)
        init+=change(p,out,d,True,fold,t,u)
        init+=change(r,y,d,False,fold,t,u)
        init.append(f"v_xor_b32_e32 {z}, 32, {y}")
        reads.update({r:y,h:z})
    for grp in range(count):
        rows=ws[4*grp:4*grp+4]
        if lines[rows[0]].strip().startswith("ds_write2"):rows=rows[2:]+rows[:2]
        v=int(re.search(r"v\[(\d+):",lines[rows[0]])[1])
        def vec(j):return f"v[{v+j}:{v+j+1}]"
        assert [lines[j].strip() for j in rows]==[
            f"ds_write_b64 {p}, {vec(0)} offset:16384",f"ds_write_b64 {q}, {vec(2)} offset:16384",
            f"ds_write2st64_b64 {p}, {vec(4)}, {vec(8)} offset1:16",
            f"ds_write2st64_b64 {q}, {vec(6)}, {vec(10)} offset1:16"]
        if x:
            lines[rows[0]]=f"\tds_write2st64_b64 {px}, {vec(0)}, {vec(2)} offset0:32 offset1:36\n"
            lines[rows[1]]=""
        if w:
            lines[rows[2]]=f"\tds_write2st64_b64 {pw}, {vec(4)}, {vec(6)} offset1:8\n"
            lines[rows[3]]=f"\tds_write2st64_b64 {pw}, {vec(8)}, {vec(10)} offset0:16 offset1:24\n"
    for index,j in enumerate(rs):
        src=lines[j].strip()
        assert src==ops[8+index%8]
        dest,old=re.match(r"ds_read2st64_b64 (v\[\d+:\d+\]), (v\d+) ",src).groups()
        if old not in reads:continue
        off=(16384,0,8192,20480)[index%4]
        suffix=f" offset:{off}" if off else ""
        lines[j]=f"\tds_read_b128 {dest}, {reads[old]}{suffix}\n"
    lines[begin:begin]=["\t"+s+"\n" for s in init]
    result=allocate("".join(lines),start,start+8)
    fixed=lambda s:[r.strip()for r in s.splitlines()if
                    r.strip().startswith(("s_","v_mmac","buffer_","global_"))]
    assert fixed(source)==fixed(result)
    assert result.count("ds_write")==source.count("ds_write")-count*int(x)
    assert result.count("ds_read_b128")==source.count("ds_read_b128")+4*count*(int(x)+int(w))
    assert result.count("v_mmac_i32")==static_mmac(name,key)
    rec["extra_registers"]+=8
    rec.update(pair_reader=key,prelude=prelude,coverage=info,init_ops=len(init),
               wide_reads=4*(int(x)+int(w))*(rec["panels"]-1))
    return result,rec
