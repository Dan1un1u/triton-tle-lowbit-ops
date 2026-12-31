"""M253. Probe memory transaction policies on the actual M243 projections.

Only modifiers on the gfx936 buffer instruction are changed. There is no
new fence, address computation, store, specialization or conversion.
"""
from hashlib import sha256
import re
import ffn_hcu_blend as joint

MODES={"write_g":("store","glc"),"write_s":("store","slc"),
       "write_gs":("store","glc slc"),"x_gs":("x","glc slc"),
       "weight_gs":("w","glc slc")}
CASES=joint.CONTROL+("both4",)+tuple(MODES)


def static_mmac(name,key):
    return joint.static_mmac(name,"both4" if key in MODES else key)


def edit(text,name,key):
    assert key in CASES
    if key not in MODES:return joint.edit(text,name,key)
    before,proof=joint.edit(text,name,"both4")
    # Main-loop loads always occur in X W W order, including the prologue.
    # Short-loop producers are unchanged; stores apply to all valid outputs.
    gate=name=="gate"
    main=before.index(".LBB0_12:" if gate else ".LBB0_14:")
    loads=list(re.finditer(r"(?m)^\tbuffer_load_dwordx4 [^\n]+",before[main:]))
    stores=list(re.finditer(r"(?m)^\tbuffer_store_dwordx[24] [^\n]+",before))
    assert len(loads)==(12 if gate else 36) and len(stores)==(5 if gate else 16)
    target,policy=MODES[key]
    desc=["s[16:19]","s[4:7]"] if gate else ["s[4:7]","s[16:19]"]
    selected=[]
    for i,h in enumerate(loads):
        w=i%3!=0
        if i>=3:assert desc[int(w)] in h.group()
        if target==("w" if w else "x"): selected.append(main+h.end())
    if target=="store":selected=[h.end() for h in stores]
    assert selected and all("offen" in h.group() and not set(h.group().split())&{"glc","slc"}
                            for h in loads+stores)
    asm=before
    for off in reversed(selected):
        asm=asm[:off]+" "+policy+asm[off:]
    proof.update(cache_policy=policy,modifies=target,sites=len(selected),
                 control_asm=sha256(before.encode()).hexdigest())
    return asm,proof
