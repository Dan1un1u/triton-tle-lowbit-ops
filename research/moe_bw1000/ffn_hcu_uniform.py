"""M227. Factor K64 addressing over each complete prefetch cycle.

Keep the compact cyclic form of publish8/delay4. Only operates on the
two known hot-loop digests. All vector load destinations, DS operations,
MMACs, writebacks, and waits are inherited from the original schedule.
The final scalar and vector pointers match those of the incoming kernel.
"""
import re

from ffn_hcu_banks import SIGNATURE,match,allocate,edit as schedule

CONTROLS=("original","publish8","delay4","offset5")
# hoist invariant descriptors, then independently fold increments or
# replace vector indexing with uniform buffer offsets.
VARIANTS={"hoist":(False,False,False),
          "bias":(True,False,False),"uniform":(True,True,False),
          "both":(True,True,True),"weight":(True,False,True)}
CASES=CONTROLS+tuple(VARIANTS)


def static_mmac(name,key):
    n=SIGNATURE[name][-1]
    if key in CONTROLS:
        return dict(original=112,publish8=176,delay4=304,offset5=80+32*(n-1))[key]
    return 176 if name=="gate" else 304


def plan(n,d,uniform=False):
    # s21 carries x. A uniform offset must be nonnegative.
    assert n in (12,32) and d in (2,4) and not n%d
    x=0 if uniform else -64
    w=0
    trace=[]
    for r in (d-1,)+(d,)*(n//d-1):
        for i in range(r):
            xoff=(1 if uniform else 2)*64+i*64
            woff=i*1024
            assert 0<=xoff<=4095 and 0<=woff<=4095
            j=len(trace)
            assert x+xoff==(j+1)*64 and w+woff==j*1024
            trace.append((x+xoff,w+woff))
        x+=r*64
        w+=r*1024
    assert x-64*int(uniform)==(n-2)*64 and w==(n-1)*1024
    return trace


def reserve(text,r):
    # One new SGPR leaves both kernels in their old SGPR allocation block.
    assert (r+1)//8==(r+2)//8
    for tag,before in ((".amdhsa_next_free_sgpr",r),(".sgpr_count:",r+2),
                       ("; NumSgprs:",r+2),("; NumSGPRsForWavesPerEU:",r+2)):
        text,count=re.subn("("+re.escape(tag)+r"\s+)"+str(before)+r"\b",
                            lambda m:m.group(1)+str(before+1),text)
        assert count==1,(tag,before)
    return text


def edit(text,name,key):
    assert key in CASES
    if key in CONTROLS:return schedule(text,name,key)
    folded,ux,uw=VARIANTS[key]
    gate=name=="gate"
    d=2 if gate else 4
    xr=70 if gate else 68
    wr=(78,79) if gate else (73,74)
    sr=34 if gate else 29
    n=SIGNATURE[name][-1]
    _,_,free,_=SIGNATURE[name]
    ref,info=schedule(text,name,"publish8" if gate else "delay4")
    lines,i,end,label,ops=match(text,name)
    markers=allocate(text,free,free+info["extra_registers"]).splitlines(keepends=True)
    pre="".join(markers[:i])
    suf="".join(markers[end+1:])
    assert ref.startswith(pre) and ref.endswith(suf) and suf
    region=ref[len(pre):-len(suf)].splitlines(keepends=True)
    h=region.index(lines[i])
    assert h==9*(d-1)
    code=[t.strip() for t in region]
    branch=code.index(ops[-1])
    test=code[branch-1]
    assert test==f"s_cmpk_lt_u32 s21, {hex(64*(n-2))}"
    assert not any("s21" in x for x in code[branch+1:])
    assert code[branch+1:].count("s_barrier")==2*(d-1)
    assert code[h+1:branch-1].count("s_barrier")==2*d
    pattern=r"buffer_load_dwordx4 (v\[\d+:\d+\]), v(\d+), (s\[\d+:\d+\]), 0 offen"
    bump=[ops[16]]+[f"v_add_u32_e32 v{v}, 0x400, v{v}" for v in reversed(wr)]
    def group(block,r):
        j=0
        made=[]
        it=iter(block)
        for line in it:
            if not line.endswith(f", s21, v{xr}"):
                assert "s21" not in line and not line.startswith("buffer_load_")
                made.append(line)
                continue
            bundle=[line]+[next(it) for _ in range(8)]
            assert bundle[1:3]==ops[1:3] and bundle[6:]==bump
            if not folded:
                made.extend([line]+bundle[3:])
                j+=1
                continue
            x,w0,w1=bundle[3:6]
            a=re.fullmatch(pattern+r" offset:128",x)
            assert a and line==f"v_add_u32_e32 v{a[2]}, s21, v{xr}"
            if not ux: made.append(line)
            idx=xr if ux else int(a[2])
            base="s21" if ux else "0"
            imm=(1 if ux else 2)*64+j*64
            made.append(f"buffer_load_dwordx4 {a[1]}, v{idx}, {a[3]}, {base} offen offset:{imm}")
            for v,t in zip(wr,(w0,w1)):
                b=re.fullmatch(pattern,t)
                assert b and int(b[2])==v
                if uw:t=t.replace(", 0 offen",f", s{sr} offen")
                made.append(t+(f" offset:{1024*j}" if j else ""))
            j+=1
            if j==r:
                made.append(f"s_add_i32 s21, s21, {64*r}")
                if uw:
                    made.append(f"s_add_i32 s{sr}, s{sr}, {1024*r}")
                else:
                    for v in reversed(wr):
                        made.append(f"v_add_u32_e32 v{v}, {hex(1024*r)}, v{v}")
        assert j==r
        return made
    visited=plan(n,d,ux)
    init=list(ops[1:3])
    if ux:init.append("s_add_i32 s21, s21, 64")
    if uw:init.append(f"s_mov_b32 s{sr}, 0")
    load=group(code[:h],d-1)
    loop=group(code[h+1:branch-1],d)
    cond=f"s_cmpk_lt_u32 s21, {hex(64*(n-2+int(ux)))}"
    tail=code[branch+1:]
    if ux:tail.append("s_sub_i32 s21, s21, 64")
    if uw:
        for v in reversed(wr):
            tail.append(f"v_add_u32_e32 v{v}, s{sr}, v{v}")
    if ux or uw:tail.append(test)
    def render(v):
        return "".join("\t"+t+"\n" for t in v)
    out=pre+render(init+load)+lines[i]+render(loop+[cond,ops[-1]]+tail)+suf
    if uw:out=reserve(out,sr)
    for prefix in ("ds_","v_mmac","s_wait","s_barrier"):
        assert [q for q in out.splitlines() if q.strip().startswith(prefix)]==[
            q for q in ref.splitlines() if q.strip().startswith(prefix)]
    assert out.count("buffer_load_dwordx4 ")==ref.count("buffer_load_dwordx4 ")
    info.update(address=key,trips=len(visited),last_byte_offsets=visited[-1],
                extra_sgpr=int(uw),static_loop_size=len(loop)+2)
    return out,info
