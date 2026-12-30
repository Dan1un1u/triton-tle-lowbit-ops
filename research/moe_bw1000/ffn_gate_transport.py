"""M208. Hand the final Gate fragment to global memory without another CTA exchange.

For our emitted gfx936 MMAC, each lane owns eight channels separated in
the logical order. Reorder *only* incoming W and its per-column scales,
then reshape the product at the same physical owner. Recompute range and
bounds in the already verified distributed layout instead of exchanging
32 KiB through LDS. Refuse any unrecognised IR. CPU-verifiable mapping.
"""
import re


def column(c,scheme):
    assert scheme in range(4) and 0<=c<256
    if not scheme: return c
    half=c//128*128
    if scheme==1: return c//16*16+c%4*4+c//4%4
    wave=c//16%4
    lane=c%4
    if scheme==3: wave,lane=lane,wave
    return half+wave*32+lane*8+c//64%2*4+c//4%4


def fragment(scheme):
    # register, lane and wave bits of the 128x128 BF16 accumulator.
    def p(m,n):return [m,column(n,scheme)]
    return [[p(*a) for a in axes] for axes in (
        ((0,4),(0,8),(0,64),(32,0),(64,0)),
        ((1,0),(2,0),(4,0),(8,0),(0,1),(0,2)),
        ((0,16),(0,32),(16,0)))]


def direct(raw,scheme,width=128):
    """Specialize the final store of our own 128-row path. Keep W and the math intact."""
    tt=raw.splitlines()
    b=max(i for i,x in enumerate(tt) if "128x256xi32" in x and "tt.dot " in x)
    e=next(i for i in range(b,len(tt)) if "buffer_store" in tt[i])
    assert width in (128,256) and "%Y[" in tt[e]
    if width==128:
        assert e-b==(69,77,81,81)[scheme]
        f=e-15
        start=f+1
        row_index=e-11
        valid_index=e-2
        stride=768
        blocked="#blocked"
    else:
        assert scheme in (1,2,3) and e-b==(0,50,54,54)[scheme]
        f=e-1
        start=e-14
        row_index=e-12
        valid_index=e-3
        stride=2048
        blocked="#blocked2"
    ty=f"tensor<128x{width}xbf16, "
    stmt=re.match(r"\s*(%\w+) = ttg.convert_layout (%\w+) : "+ty+r"(#linear\d+)> -> "+ty+blocked+">",tt[f])
    assert stmt and tt[e].strip().startswith("hcug.buffer_store "+stmt[1]+",")
    target,source,layout=stmt.groups()
    reg,lane,warp=fragment(scheme)
    if width==256: reg.insert(3,[0,128])
    expected=layout+" = #ttg.linear<{register = "+str(reg)+", lane = "+str(lane)+", warp = "+str(warp)+", block = []}>"
    assert expected in tt
    def find(k,op):
        part,=[s for s in tt[:b] if s.strip().startswith(k+" = "+op)]
        assert blocked in part
        return part
    def operand(line):
        m=re.search(r"tt.expand_dims (%\w+) \{axis = 1",line)
        assert m
        return m[1]
    row=operand(tt[row_index])
    valid=operand(tt[valid_index])
    mask=find(valid,"arith.cmpi slt, "+row+", ")
    bound=re.search(r", (%\w+) : tensor",mask)[1]
    pitch=re.search(r"arith.muli %\w+, (%\w+)",tt[row_index+1])[1]
    helper=[find(pitch,f"arith.constant dense<{stride}>"),find(row,"tt.make_range {end = 128"),
            find(bound,"tt.splat"),mask]
    mapping={n:"%m208"+n[1:] for n in (pitch,row,bound,valid)}
    mapping[target]=source
    def rep(s):
        s=re.sub(r"%\w+",lambda x:mapping.get(x[0],x[0]),s)
        return s.replace(blocked,layout)
    tail=helper+[tt[x] for x in range(start,e+1) if x!=f]
    tt[min(start,f):e+1]=[rep(s) for s in tail]
    return "\n".join(tt)+"\n"


def lower(raw,backend,options,scheme,width=128):
    import tempfile
    from pathlib import Path
    from triton._C.libtriton import ir
    from triton.compiler.compiler import IRSource
    text=direct(raw,scheme,width)
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"direct.ttgir"
        path.write_text(text)
        ctx=ir.context()
        x=IRSource(str(path),ctx,backend)
        x.module.context=ctx
        info={}
        ll=backend.make_llir(x.module,info,options)
        asm=backend.make_amdgcn(ll,info,options)
        elf=backend.make_hsaco(asm,info,options)
    return text,ll,asm,elf,info
