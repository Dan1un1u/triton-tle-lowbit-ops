"""M216. Factor the K byte out of the LDS row swizzle.

The 64-bit halves of a 16-byte global load normally land at two different
addresses in the LDS bank permutation.  Put bit K3 in a different plane,
so they become a single DS_WRITE2ST64.  Keep reads, fences and MMAC order.
"""
from collections import Counter
import re

from ffn_hcu_banks import DEPTH, SIGNATURE, allocate, edit as base, match
from ffn_hcu_pages import check_address_program


VARIANTS={
    "regcopy": ("copy", False,False),
    "stripe": ("stripe",False,False),
    "twin": ("stripe",True,False),
    "twinw": ("stripe",True,True),
    "tight": ("tight",False,False),
    "wide": ("tight",True,False),
    "widexw": ("tight",True,True),
}
CASES={k:DEPTH[k] for k in ("original","publish8","delay4")}
CASES.update(VARIANTS)


def static_mmac(name,key):
    assert key in CASES and name in SIGNATURE
    if key=="original": return 112
    return 304 if (key=="delay4" or (key in VARIANTS and name=="down")) else 176


def coord(a,fmt):
    """Address transformation, independent of VGPR numbering."""
    if fmt=="copy": return a
    if fmt=="tight": return a^((a>>4)&8)
    assert fmt=="stripe"
    k=(a^(a>>4))&56
    return ((a&~896)^(k&8))|((k&48)<<3)|((k&8)<<6)


def certify(fmt):
    """Compare all six transfers with canonical, pre-swizzle (row,byte)."""
    reads,writes=Counter(),Counter()
    gap=512 if fmt=="stripe" else 8
    flip=288 if fmt=="stripe" else 32
    vectors=[]
    for lane in range(512):
        w0=(lane<<4)^(lane&56)
        addresses=[coord(w0^d,fmt) for d in (0,8)]
        if fmt!="copy": assert addresses[1]-addresses[0]==gap
        if fmt=="tight": assert addresses[0]%16==0
        vectors.append(addresses[0])
        for b in (0,8192,16384):
            for i,qword in enumerate(addresses):
                assert qword+b==coord((w0^(8*i))+b,fmt)
                writes[qword+b]+=1
        t=(lane&48)>>1
        x=(((lane<<2)&0x438)|((lane&15)<<6))^t
        w=((lane&192)<<4)|(((lane<<2)&56)^t)|((lane&15)<<6)
        for root,offsets in ((x,(32,36,40,44)),(w,(0,8,16,24))):
            assert coord(root^32,fmt)==coord(root,fmt)^flip
            for h in (0,32):
                for shift in offsets:
                    a=coord(root^h,fmt)+512*shift
                    assert a==coord((root^h)+512*shift,fmt)
                    reads[a]+=1
    assert set(writes)==set(reads)==set(range(0,24576,8))
    assert set(writes.values())=={1}
    assert all(n==(4 if a>=16384 else 2) for a,n in reads.items())
    return dict(words=len(writes),deliveries=sum(reads.values()),toggle=flip,
                separation=gap if fmt!="copy" else None,
                start_banks_16=min(len({(v%128)//8 for v in vectors[i:i+16]}) for i in range(0,512,16)))


def convert(fmt,a,b,t,u):
    """Registers a, b, t, u are pairwise different. No condition-code writes."""
    if fmt=="copy": return [f"v_mov_b32_e32 {b}, {a}"]
    if fmt=="tight":
        return [f"v_lshrrev_b32_e32 {t}, 4, {a}",f"v_and_b32_e32 {t}, 8, {t}",
                f"v_xor_b32_e32 {b}, {a}, {t}"]
    assert fmt=="stripe"
    return [f"v_lshrrev_b32_e32 {t}, 4, {a}",f"v_xor_b32_e32 {t}, {t}, {a}",
            f"v_and_b32_e32 {b}, 0xfffffc7f, {a}",f"v_and_b32_e32 {u}, 8, {t}",
            f"v_xor_b32_e32 {b}, {b}, {u}",f"v_lshlrev_b32_e32 {u}, 6, {u}",
            f"v_or_b32_e32 {b}, {b}, {u}",f"v_and_b32_e32 {t}, 48, {t}",
            f"v_lshlrev_b32_e32 {t}, 3, {t}",f"v_or_b32_e32 {b}, {t}, {b}"]


def registers(seq,fmt,regs,start):
    p,p1,x,x1,w,w1=regs
    t,u=("v"+str(start+i) for i in (6,7))
    src=(p,p1,x,x1,w,w1)
    mapping={a:"v"+str(start+i) for i,a in enumerate(src)}
    for a,b in ((p,p1),(x,x1),(w,w1)):
        seq.extend(convert(fmt,a,mapping[a],t,u))
        if fmt=="copy":
            seq.append(f"v_mov_b32_e32 {mapping[b]}, {b}")
        else:
            mask=(512 if a==p else 288) if fmt=="stripe" else (8 if a==p else 32)
            seq.append(f"v_xor_b32_e32 {mapping[b]}, {mask}, {mapping[a]}")
    return mapping


def writes(ops,fmt,xpair,wpair,mapping,regs):
    """Both W vectors are ready at the same wait. No earlier W use."""
    if ops[0].startswith("ds_write2st64"):
        assert ops[2].startswith("ds_write_b64")
        reordered=writes(ops[2:]+ops[:2],fmt,xpair,wpair,mapping,regs)
        return reordered[2:]+reordered[:2]
    p,q=regs[:2]
    head=mapping[p]
    v=int(re.search(r"v\[(\d+):",ops[0])[1])
    def r(i,n=2):
        return f"v[{v+i}:{v+i+n-1}]"
    old=[f"ds_write_b64 {p}, {r(0)} offset:16384",f"ds_write_b64 {q}, {r(2)} offset:16384",
         f"ds_write2st64_b64 {p}, {r(4)}, {r(8)} offset1:16",
         f"ds_write2st64_b64 {q}, {r(6)}, {r(10)} offset1:16"]
    assert ops==old,(ops,old)
    out=[a.replace(p+",",mapping[p]+",").replace(q+",",mapping[q]+",") for a in ops]
    def combined(i,offset):
        if fmt=="tight":
            d=f" offset:{offset*512}" if offset else ""
            return f"ds_write_b128 {head}, {r(i,4)}"+d
        assert fmt=="stripe"
        d=f" offset0:{offset}" if offset else ""
        return f"ds_write2st64_b64 {head}, {r(i)}, {r(i+2)}{d} offset1:{offset+1}"
    if xpair:out[:2]=[combined(0,32),""]
    if wpair:out[2:]=[combined(4,0),combined(8,16)]
    return out

def edit(text,name,key):
    if key not in VARIANTS:
        return base(text,name,key)
    control="publish8" if name=="gate" else "delay4"
    return apply_layout(text,name,key,control,*base(text,name,control))


def apply_layout(text,name,key,control,source,rec):
    assert control==("publish8" if name=="gate" else "delay4")
    assert rec["panels"]==SIGNATURE[name][-1] and rec["overlap"]=="stream8"
    fmt,xpair,wpair=VARIANTS[key]
    orig,i,_,_,ops=match(text,name)
    header=check_address_program(orig[:i],ops,name)
    extra=8
    start=SIGNATURE[name][2]+rec["extra_registers"]
    regs=(("v72","v75","v85","v108","v76","v77") if name=="gate" else
          ("v71","v72","v69","v70","v97","v98"))
    begin=i-(6 if name=="gate" else 52)
    assert all(s.startswith("ds_write") for s in (orig[begin].strip(),orig[begin+1].strip()))
    lines=source.splitlines(keepends=True)
    assert orig[begin]==lines[begin]
    # Rewrite K0 and the loop body. Leave the last four stores in the
    # drain intact, so the original epilogue sees the original encoding.
    count=3 if name=="gate" else 7
    ws=[j for j in range(begin,len(lines)) if lines[j].strip().startswith("ds_write")][:4*(count+1)]
    assert ws[0]==begin and len(ws)==4*(count+1)
    rs=[j for j in range(begin,ws[-4]) if lines[j].strip().startswith("ds_read")]
    assert len(rs)==8*count and all(j<ws[-4] for j in rs)
    init=[]
    mapping=registers(init,fmt,regs,start)
    for grp in range(count):
        rows=ws[4*grp:4*grp+4]
        replacements=writes([lines[j].strip() for j in rows],fmt,xpair,wpair,mapping,regs)
        for j,v in zip(rows,replacements):lines[j]="\t"+v+"\n" if v else ""
    for idx,j in enumerate(rs):
        line=lines[j].strip()
        assert line==ops[8+idx%8]
        a=re.search(r", (v\d+) offset",line)[1]
        assert a in regs[2:]
        lines[j]=lines[j].replace(", "+a+" ",", "+mapping[a]+" ")
    lines[begin:begin]=["\t"+v+"\n" for v in init]
    result=allocate("".join(lines),start,start+extra)
    fixed=lambda s:[r.strip() for r in s.splitlines() if
                    r.strip().startswith(("s_","v_mmac","buffer_","global_"))]
    assert fixed(source)==fixed(result)
    assert result.count("ds_write")==source.count("ds_write")-count*xpair
    assert result.count("ds_read")==source.count("ds_read")
    rec["extra_registers"]+=extra
    rec.update(variant=key,base=control,format=fmt,prelude=header,coverage=certify(fmt),
               live_pages=rec["panels"]-1,new_address_ops=len(init),xpair=xpair,wpair=wpair,
               saved_lds_writes=int(xpair)*(rec["panels"]-1))
    return result,rec
