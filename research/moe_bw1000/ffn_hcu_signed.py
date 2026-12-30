"""M233. Give the reciprocal correction its natural signed multiplicand.

gfx936 accepts packed FP32 arithmetic but not neg_lo/neg_hi on the
packed FMA. Negate the exact power of two in the seed rescaling step
instead. The second FMA then produces minus the desired reciprocal.
maxNum(0, -z) fuses sign recovery with the infinite denominator guard.
"""
from hashlib import sha256
import re
from ffn_hcu_banks import edit as schedule,DEPTH
from ffn_hcu_short import static_mmac as baseline

SIGNATURE="aa5e44771b3f1dc21636639b5c4b5c320a8195b8d4f2185986de10e8f424f136"
CASES={k:DEPTH[k] for k in ("original","publish8","delay4")}
# maxNum in place of select, negative seed, packed denominator scaling
SWITCHES=dict(guard=(True,False,False),negative=(True,True,False),
              pairmul=(False,False,True),both=(True,True,True))
CASES.update(SWITCHES)


def static_mmac(name,key):
    return baseline(name,("publish8" if name=="gate" else "offset5") if key in SWITCHES else key)


def parsed(text):
    lines=text.splitlines(keepends=True)
    last=max(i for i,r in enumerate(lines) if r.strip().startswith("v_mmac"))
    at=[i for i in range(last+1,len(lines)) if lines[i].strip().startswith(
        ("v_","s_","ds_","buffer_","global_"))]
    ins=[lines[j].strip() for j in at]
    assert sha256("\n".join(ins).encode()).hexdigest()==SIGNATURE
    return lines,at,ins


def pair(lo):
    return f"v[{lo}:{lo+1}]"


def patch(ins,guard,signed,wide):
    assert guard or not signed
    result=list(ins)
    neg={}
    pending=None
    operations=dict(clean=0,fold=0,packs=0)
    size=len(ins)
    for i,s in enumerate(ins):
        if signed:
            if s=="s_mov_b32 s6, 0x1f800000":
                result[i]="s_mov_b32 s6, 0x9f800000"
            hit=re.fullmatch(r"v_sub_f32_e32 v(\d+), 0, v(\d+)",s)
            if hit:
                minus,src=map(int,hit.groups())
                assert minus not in neg
                neg[minus]=src
                result[i]=""
            if s.startswith("v_pk_fma_f32") and s.endswith(", v[49:50]"):
                dest,lhs,rhs,one=s.split(" ",1)[1].split(", ")
                old=int(lhs.split(":")[0][2:])
                assert lhs==pair(old) and rhs==dest
                seed=neg.pop(old)
                assert neg.pop(old+1)==seed+1
                result[i]=s.replace(", "+lhs+", ",", "+pair(seed)+", ")
                operations["fold"]+=1
        if guard:
            if s.startswith("v_cmp_neq_f32_e32 vcc, 0, v"):
                assert pending is None
                pending=i
                result[i]=""
            hit=re.fullmatch(r"v_cndmask_b32_e32 (v\d+), 0, \1, vcc",s)
            if hit:
                assert pending is not None and all("vcc" not in ss for ss in ins[pending+1:i])
                pending=None
                reg=hit.group(1)
                result[i]=f"v_max_f32_e64 {reg}, 0, -{reg}" if signed else f"v_max_f32_e32 {reg}, 0, {reg}"
                operations["clean"]+=1
        if wide:
            # Use two already reserved registers from the completed K prefetch.
            if s=="v_mov_b64_e32 v[51:52], s[6:7]":
                if signed:
                    result[i]=s+"\n\tv_mov_b32_e32 v138, 0x1f800000\n\tv_mov_b32_e32 v139, 0x1f800000"
            mul=re.fullmatch(r"v_mul_f32_e32 v(\d+), 0x1f800000, v(\d+)",s)
            if mul and result[i]:
                out,src=map(int,mul.groups())
                assert ins[i+1]==f"v_mul_f32_e32 v{out+1}, 0x1f800000, v{src+1}"
                assert not (set((out,out+1)) & {src,src+1})
                const=pair(138) if signed else pair(51)
                result[i]=f"v_pk_mul_f32 {pair(out)}, {pair(src)}, {const}"
                result[i+1]=""
                operations["packs"]+=1
    assert not neg and pending is None and len(result)==size
    assert operations==dict(clean=32*guard,fold=16*signed,packs=16*wide)
    return result,operations


def transform(source,receipt,key):
    lines,at,ins=parsed(source)
    flags=SWITCHES[key]
    assert "s_mov_b32 s7, s6" in ins and ins.count("s_mov_b32 s6, 0x1f800000")==1
    assert not any(re.search(r"\bv(?:13[89]|\[13[89]:)",s) for s in ins)
    assert ins.count("v_mov_b64_e32 v[51:52], s[6:7]")==1
    after,ops=patch(ins,*flags)
    for i,s in zip(at,after):
        lines[i]=("\t"+s+"\n") if s else ""
    result="".join(lines)
    keep=lambda txt:[s.strip() for s in txt.splitlines() if
         s.strip().startswith(("s_wait","s_barrier","buffer_","v_mmac","v_exp","v_rcp","ds_","global_"))]
    assert keep(source)==keep(result)
    diff=sum(1-len(r.splitlines()) for r in after)
    receipt.update(arithmetic=key,original_gate_tail=SIGNATURE,replaced=ops,removed=diff)
    return result,receipt


def edit(text,name,key):
    assert key in CASES
    if key not in SWITCHES: return schedule(text,name,key)
    if name=="down":
        # Repeated identical Down images measure the noise floor.
        return schedule(text,name,"offset5")
    assert name=="gate"
    return transform(*schedule(text,name,"publish8"),key)
