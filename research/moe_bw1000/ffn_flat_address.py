"""M214. Fold pointer increments of an explicitly expanded K64 loop.

Only the already fingerprinted two buffer descriptors are supported.
Do not change a memory ordering edge, the final pointer or a source value.
"""
import re


def triplets(n):
    """Offsets in bytes, modelled independently of VGPR names."""
    assert n in (12,32)
    weight=0
    for j in range(1,n):
        immediate=(j-1)%4*1024
        assert weight+immediate==(j-1)*1024
        # The compiler starts X at -64 and initially adds an offset of 128.
        assert 64*j==-64+(j-1)*64+128
        inc=immediate+1024 if j==n-1 or immediate==3072 else 0
        yield 64*j,immediate,inc
        weight+=inc
    assert weight==(n-1)*1024


def compact(seq,ops,name,n,variant):
    assert variant in ("plain","x","both")
    if name=="gate":
        xr=70
        wr=(78,79)
        inc=(36,37)
        assert n==32
    else:
        xr=68
        wr=(73,74)
        inc=(17,18)
        assert name=="down" and n==12
    assert ops[0].endswith(f", s21, v{xr}") and ops[16]=="s_add_i32 s21, s21, 64"
    assert [ops[i] for i in inc]==[f"v_add_u32_e32 v{v}, 0x400, v{v}" for v in reversed(wr)]
    assert not any(t.startswith("s_cbranch") for t in seq)
    offsets=list(triplets(n))
    idx=0
    out=[]
    xmarkers=[]
    advances=[0,0]
    while idx<len(seq):
        t=seq[idx]
        if not (t.startswith("v_add_u32_e32 ") and t.endswith(f", s21, v{xr}")):
            out.append(t)
            idx+=1
            continue
        bundle=seq[idx:idx+9]
        idx+=9
        assert bundle[1:3]==ops[1:3]
        assert bundle[-3:]==[ops[16],ops[inc[0]],ops[inc[1]]]
        x,w0,w1=bundle[3:6]
        k=len(xmarkers)
        imm,step,bump=offsets[k]
        pattern=r"buffer_load_dwordx4 (v\[\d+:\d+\]), v(\d+), (s\[\d+:\d+\], 0 offen)"
        xm=re.fullmatch(pattern+r" offset:128",x)
        assert xm and t.split()[1]==f"v{xm[2]},"
        xmarkers.append(imm)
        if variant=="plain":
            out.extend(bundle)
            continue
        if not k:out.extend(ops[1:3])
        out.append(f"buffer_load_dwordx4 {xm[1]}, v{xr}, {xm[3]} offset:{imm}")
        for j,w in enumerate((w0,w1)):
            mm=re.fullmatch(pattern,w)
            assert mm and int(mm[2])==wr[j]
            part=step if variant=="both" else 0
            assert 0<=part<4096 and advances[j]+part==k*1024
            out.append(w+(f" offset:{part}" if part else ""))
        if k==n-2:
            out.append(f"s_add_i32 s21, s21, {64*(n-1)}")
        step=bump if variant=="both" else 1024
        if step:
            for j in (1,0):
                out.append(f"v_add_u32_e32 v{wr[j]}, {hex(step)}, v{wr[j]}")
                advances[j]+=step
    assert xmarkers==list(range(64,64*n,64))
    if variant!="plain":assert advances==[(n-1)*1024]*2
    assert [x for x in seq if x.startswith(("ds_","s_wait","s_bar","v_mmac"))]==[
            x for x in out if x.startswith(("ds_","s_wait","s_bar","v_mmac"))]
    assert len([t for t in out if t.startswith("buffer_load_dwordx4 ")])==3*(n-1)
    return out,dict(variant=variant,removed=len(seq)-len(out),groups=len(xmarkers),
                    max_load_offset=max(xmarkers+[3072 if variant=="both" else 0]))
