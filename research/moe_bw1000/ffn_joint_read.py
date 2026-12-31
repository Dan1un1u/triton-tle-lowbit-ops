"""M259. Separate gathers, streaming reads and dispatch width at the merge.

Keep the exact math, the sparse route and the shared four-wave reduction.
Only edit the audited gfx936 assembly and never change the code used in vLLM.
"""
from hashlib import sha256
import re

MODES=("base","down_s","down_io","skip_s","order","weight","uniform","gamma","uniform_gamma")
ORDER="buffer_load_dwordx4 v[1:4], v42, s[0:3], 0 offen"
WEIGHT="buffer_load_dwordx4 v[34:37], v42, s[0:3], 0 offen"
RIGHT="buffer_load_dwordx4 v[10:13], v42, s[0:3], 0 offen offset:16"
RESIDUAL="buffer_load_dwordx4 v[4:7], v74, s[0:3], 0 offen"
GAMMA="buffer_load_dwordx4 v[12:15], v9, s[16:19], 0 offen"
SKIP="buffer_store_dwordx4 v[10:13], v74, s[0:3], 0 offen"
VM=(1,0,8,7,5,4,3,2,1,1,0,0)


def waits(weight,gamma):
    # Preserve completion of every still-required vector memory operation.
    # Replaced probability reads are the 8th and 10th loads after the order.
    new=list(VM)
    if weight:
        for j,n in enumerate((9,10,10,10,10,10,10,11),2):
            cnt=new[j]
            new[j]=cnt-sum(n-cnt<slot<=n for slot in (8,10))
    if gamma:
        new[9]+=1
        new[10]+=1
    return new


def change_meta(text,field,old,new):
    rx=r"(?m)^([ \t]*\."+field+r":?[ \t]+)"+str(old)+r"[ \t]*$"
    s,n=re.subn(rx,lambda m:m[1]+str(new),text)
    assert n==1,field
    return s


def edit(text,mode):
    assert mode in MODES
    assert text.count("buffer_load_dwordx4 ")==14 and text.count("s_endpgm")==1
    assert text.count("s_lshl_b32 s4, s6, 5")==1
    assert not re.search(r"\bs_(?:load|buffer_load)_dwordx8\b",text)
    assert re.findall(r"(?m)^\s*s_waitcnt vmcnt\((\d+)\)",text)==list(map(str,VM))
    order=mode in ("order","uniform","uniform_gamma")
    weight=mode in ("weight","uniform","uniform_gamma")
    gamma=mode in ("gamma","uniform_gamma")
    src=[s.strip() for s in text.splitlines()]
    loads=[s for s in src if s.startswith("buffer_load_dwordx4 ")]
    assert [loads[i] for i in (0,1,9,11,12,13)]==[
        ORDER,ORDER.replace("[1:4]","[5:8]")+" offset:16",WEIGHT,RIGHT,RESIDUAL,GAMMA]
    assert all("s[8:11]" in loads[t] for t in (2,3,4,5,6,7,8,10))
    assert src.count(SKIP)==1 and src.index(GAMMA)<src.index("v_mov_b32_e32 v9, 0")
    if mode=="base":return text
    out=[]
    cursor=0
    switched=[]
    vm=waits(weight,gamma)
    def add(s):out.append("\t"+s+"\n")
    for line in text.splitlines(keepends=True):
        s=line.strip()
        if s==ORDER:
            if order:add("s_load_dwordx8 s[24:31], s[12:13], s4")
            if weight:add("s_load_dwordx8 s[32:39], s[10:11], s4")
        if order and s in loads[:2]:continue
        if s.startswith("s_waitcnt vmcnt"):
            if cursor==0 and order:add("s_waitcnt lgkmcnt(0)")
            if cursor>=2 or not order:add(f"s_waitcnt vmcnt({vm[cursor]})")
            if cursor==11 and gamma:
                for k in range(4):add(f"v_mov_b32_e32 v{12+k}, v{76+k}")
            cursor+=1
            continue
        if order:
            h=re.fullmatch(r"v_lshl_or_b32 (v[15]), v([1-8]), 12, v9",s)
            if h:
                i=int(h[2])
                switched.append(i)
                add(f"v_lshl_or_b32 {h[1]}, s{23+i}, 12, v9")
                continue
        if weight and s in (WEIGHT,RIGHT):
            if s==WEIGHT and not order:add("s_waitcnt lgkmcnt(0)")
            x,y=(34,32) if s==WEIGHT else (10,36)
            for k in range(4):add(f"v_mov_b32_e32 v{x+k}, s{y+k}")
            continue
        if gamma and s==GAMMA:continue
        if mode in ("down_s","down_io") and s.startswith("buffer_load_dwordx4 ") and "s[8:11]" in s:
            add(s+(" slc" if mode=="down_s" else " glc slc"))
            continue
        if mode=="skip_s" and s==SKIP:
            add(s+" slc")
            continue
        out.append(line)
        if gamma and s==RESIDUAL:
            # v9 still contains the per-lane offset. The skip pointer is
            # live in s18:19, so reserve a new descriptor for gamma.
            add("s_mov_b32 s40, s16")
            add("s_and_b32 s41, s17, 0xffff")
            add("s_mov_b32 s42, 0x7ffffffe")
            add("s_mov_b32 s43, 0x27000")
            add("buffer_load_dwordx4 v[76:79], v9, s[40:43], 0 offen")
    assert cursor==len(VM) and sorted(switched)==(list(range(1,9)) if order else [])
    sgpr=44 if gamma else 40 if weight else 32 if order else 24
    vgpr=80 if gamma else 76
    obj="".join(out)
    for field,x,y in (("amdhsa_next_free_sgpr",24,sgpr),("sgpr_count",26,sgpr+2),
                      ("amdhsa_next_free_vgpr",76,vgpr),("vgpr_count",76,vgpr)):
        obj=change_meta(obj,field,x,y)
    assert obj.count("buffer_load_dwordx4 ")==14-2*(int(order)+int(weight))
    assert obj.count("s_barrier")==text.count("s_barrier")
    arithmetic=lambda t:[s.strip() for s in t.splitlines() if re.match(r"^\s*v_.*(?:f32|i16)",s)]
    assert arithmetic(text)==arithmetic(obj)
    assert sha256(text.encode()).digest()!=sha256(obj.encode()).digest()
    return obj
