"""M241. Test whether independent changes actually compose in the full loop.

The matrix core, postprocessing and sparse experts have disjoint edit sites.
Only the initial 32/64-row branches are spliced. No jump, register allocation
or source file is taken from a different compiler invocation.
"""
from hashlib import sha256

from ffn_hcu_banks import edit as regular
from ffn_hcu_uniform import edit as uniform
from ffn_hcu_stripes import apply_layout
from ffn_hcu_short import edit as short, static_mmac as count, HOT,VARIANTS
from ffn_hcu_signed import transform as signed

CONTROL=("original","publish8","delay4","offset5")
# key -> gate addressing, X publication, reciprocal, short gate, short down
BLENDS={
    "twin": (None,True,None,None,None),
    "weight": ("weight",False,None,None,None),
    "tweight": ("weight",True,None,None,None),
    "tuniform": ("uniform",True,None,None,None),
    "emitter": (None,True,"negative",None,None),
    "short2": (None,False,None,"stream2","stream4"),
    "window2": (None,True,None,"stream2","only64"),
    "both2": (None,True,"negative","stream2","stream4"),
    "both4": (None,True,"both","stream2","only64"),
    "mix2": ("weight",True,"negative","stream2","only64"),
}
CASES=CONTROL+tuple(BLENDS)


def static_mmac(name,key):
    assert key in CASES
    if key in CONTROL:return count(name,key)
    tail=BLENDS[key][3 if name=="gate" else 4]
    return count(name,tail or HOT[name])


def splice(source,peer,stock,label):
    prefix,suffix=source.split(label)
    patch,base=peer.split(label)
    original,expected=stock.split(label)
    assert base==expected and prefix==original
    assert original!=patch
    sig=lambda v:sha256(v.encode()).hexdigest()
    return patch+label+suffix,dict(prefix=sig(patch),base=sig(original),body=sig(suffix))


def edit(text,name,key):
    if key in CONTROL:return regular(text,name,key)
    tag,twin,sign,sg,sd=BLENDS[key]
    assert name in ("gate","down")
    sparse=sg if name=="gate" else sd
    base,manifest=regular(text,name,HOT[name])
    out=base
    if name=="gate":
        if tag:
            out,manifest=uniform(text,name,tag)
        if twin:
            out,manifest=apply_layout(text,name,"twin",HOT[name],out,manifest)
        if sign:
            out,manifest=signed(out,manifest,sign)
    if sparse:
        assert sparse in VARIANTS
        label=".LBB0_12:" if name=="gate" else ".LBB0_14:"
        peer,spec=short(text,name,sparse)
        assert spec["full"]==HOT[name] and spec["extra_registers"]<=manifest["extra_registers"]
        out,r=splice(out,peer,base,label)
        manifest.update(short_variant=sparse,short_proof=r)
    assert out.count("v_mmac_i32_16x16x32_i8 ")==static_mmac(name,key)
    manifest.update(joint_schedule=key)
    return out,manifest
