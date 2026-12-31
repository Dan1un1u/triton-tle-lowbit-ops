"""Development overlay from 857035f8. Replay the checked M189 two-stage Gate schedule through the JIT ABI.

Only the _wide Gate main loop emitted by our gfx936 backend is eligible.
The control object, JIT cache and installed compiler are never modified.
The lab builds the candidate. Each model worker checks and loads that ELF.
"""
from copy import copy
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import time

from ffn_compiler_ab import code_hash
from ffn_hcu_banks import edit
import ffn_dev_policy as dev

# Pin .text, not the compiler's file names or debug sections. These signatures
# are also in the M189 lab evidence. A new compiler needs a fresh proof.
CONTROL="16c227b6162c165fe75a20c2a00251f7e33aa52ccac6a0aebe9684b0de693be4"
TWO_SLOT="c49ba4e55bad1041d079867e9d60813de6fa0adbad68ed7929f4beea22f2f6ae"
IMAGE="gate-issue.hsaco"
GRID=(639*6,1,1)
OPTIONS=dict(num_warps=8,num_stages=2,num_ctas=1,kpack=1,sched_latency="none",enable_fp_fusion=False)


# A recipe identifies the measured instruction stream. Old objects have
# no recipe field and are interpreted only as the measured publish8 variant.
# The selected combination has two identities. The .text digest binds
# its instructions. The schedule digest binds the complete transformation
# record including all short-path and stripe coverage proofs.
JOINT={"write_s":("64e55f2414a595798671966a526b644ecd16001b58bd651486616b1c1a3b913e",
                  "0d553e003bd197c029253ebf6268afd2a9c88f792f62ef11c2bd2331e6b049df"),
       "both4":("69f4034ce2d4f0908993662191613bcbbd51448d1d5e89570abb65d689824351",
        "6ba6475439c7e7f355424f33bad43f9e1a5a84ca28f4c639bc004cae7bb71e54")}


JOINT.update({key: (None, None) for key in sorted(dev.POLICIES)})


def validate_rounding(r):
    dev.verify_report(r)
    key=identity(r["gate_issue"])
    if key not in JOINT:return
    from ffn_hcu_blend import BLENDS
    kind=BLENDS["both4"][2]
    q=r["signed_inverse"][kind]
    assert q==dict(tested=65280,first=[],mismatch=0,guard=True,signed=True,pair=kind=="both")


OPTIONS_BY_KEY={
    **{k:(v[0],157) for k,v in JOINT.items()},
    "publish8":(TWO_SLOT,149),
    "twin":("9d09fc9e53b60b227b0ba08e8eeac1c64753d37d6687cca6e39fe3550c965d3e",157),
}
_lab_key=None
_second=False


def select(key):
    global _lab_key
    assert key in OPTIONS_BY_KEY and _lab_key is None
    assert not compiled.cache_info().currsize
    _lab_key=key


def identity(proof):
    key=proof["schedule"].get("gate_recipe","publish8")
    assert key in OPTIONS_BY_KEY
    code,regs=OPTIONS_BY_KEY[key]
    assert proof["vgprs"]==regs
    if key not in dev.POLICIES:
        assert proof["code"]==code
    return key


def gate_asm(text,name,key):
    assert name=="gate" and key in OPTIONS_BY_KEY
    if key=="publish8":
        return edit(text,name,key)
    if key=="write_s" or key in dev.POLICIES:
        from ffn_hcu_hints import edit as hint
        asm,receipt=hint(text,name,key)
    elif key in JOINT:
        from ffn_hcu_blend import edit as blend
        asm,receipt=blend(text,name,key)
    else:
        assert key=="twin"
        from ffn_hcu_stripes import edit as stripe
        asm,receipt=stripe(text,name,key)
    receipt["gate_recipe"]=key
    # If a metadata value is a tuple on the compiler side, compare the
    # canonical representation also when the object is reloaded by vLLM.
    return asm,json.loads(json.dumps(receipt,allow_nan=False))


def digest(data):
    return sha256(data).hexdigest()


def validate(proof,binaries):
    before=binaries["p_top8"]
    after=binaries["p_issue"]
    assert before.keys()==after.keys()
    assert {k for k in before if before[k]!=after[k]}=={"gate"}
    assert proof["before"]==before["gate"]["sha256"] and proof["after"]==after["gate"]["sha256"]
    key=identity(proof)
    assert proof["input_code"]==CONTROL
    assert proof["lds"]==32768 and proof["wave"]==64 and after["gate"]["spills"]==0
    assert proof["vgprs"]==after["gate"]["vgprs"]
    assert len(proof["before"])==len(proof["after"])==64
    assert proof["before"]!=proof["after"]
    s=proof["schedule"]
    if key in JOINT:
        from ffn_hcu_blend import BLENDS
        parent="both4"
        assert s["joint_schedule"]==parent and s["arithmetic"]==BLENDS[parent][2]
        assert s.get("short_variant")==BLENDS[parent][3]
        if key in dev.POLICIES:
            dev.policy_schedule("gate", key, s, JOINT["write_s"][1])
        else:
            if key=="write_s":
                assert (s["cache_policy"],s["modifies"],s["sites"])==("slc","store",5)
            assert digest(json.dumps(s,sort_keys=True,separators=(",",":"),allow_nan=False).encode())==JOINT[key][1]
    if key=="twin" or key in JOINT:
        from ffn_hcu_stripes import certify
        assert s["base"]=="publish8" and s["variant"]=="twin"
        assert s["coverage"]==certify("stripe") and s["format"]=="stripe"
        assert s["xpair"] and not s["wpair"] and s["saved_lds_writes"]==31
        assert s["extra_registers"]==20 and s["barrier_pairs"]==31
    assert (s["banks"],s["distance"],s["panels"],s["loads"],s["overlap"])==(2,2,32,93,"stream8")


def assemble(base,folder,plan,*,operation,symbol,options,control,expected,transform,key,image_name):
    """Assemble only in the lab. The worker accepts the exact certified file."""
    from triton.compiler.compiler import make_backend
    m=base.metadata
    assert base.name==symbol and m.target.backend=="hip" and m.target.arch=="gfx936"
    assert m.target.warp_size==64 and m.shared==32768 and not getattr(m,"global_scratch_size",0)
    assert all(getattr(m,k)==value for k,value in options.items())
    before=base.asm["hsaco"]
    if code_hash(before)!=control:
        raise RuntimeError("Unrecognized "+operation+" ISA. Re-evaluate the issue study")
    asm,schedule=transform(base.asm["amdgcn"],operation,key)
    image=folder/image_name
    t=time.perf_counter()
    if plan["task"]=="lab":
        backend=make_backend(m.target)
        opt=backend.parse_options(options.copy())
        raw=backend.make_hsaco(asm,m._asdict(),opt)
        extra=dev.check_image(plan,operation,key,expected,code_hash(raw))
        if image.exists(): assert image.read_bytes()==raw
        else:
            with image.open("xb") as dst: dst.write(raw)
    else:
        selected=plan[operation+"_issue"]
        raw=image.read_bytes()
        assert digest(raw)==selected["after"] and digest(before)==selected["before"]
        assert schedule==selected["schedule"]
        extra=dev.check_image(plan,operation,key,expected,code_hash(raw))
        assert code_hash(raw)==selected["code"]
    k=copy(base)
    k.asm=dict(base.asm,amdgcn=asm,hsaco=raw)
    k.kernel=raw
    k.hash=digest(raw)
    k.metadata_group={image_name:str(image.resolve())}
    k.module=k.function=k._run=None
    assert k is not base and base.kernel==base.asm["hsaco"]==before
    meta=dict(before=digest(before),after=k.hash,code=code_hash(raw),input_code=code_hash(before),
              schedule=schedule,lds=m.shared,wave=m.target.warp_size,assemble_s=time.perf_counter()-t)
    meta.update(extra)
    return k,meta


def build(base,folder,plan):
    if plan["task"]=="lab":
        key=_lab_key or "publish8"
    else:
        assert _lab_key is None
        key=identity(plan["gate_issue"])
    return assemble(base,folder,plan,operation="gate",symbol="_wide",options=OPTIONS,
                    control=CONTROL,expected=OPTIONS_BY_KEY[key][0],transform=gate_asm,key=key,image_name=IMAGE)


@lru_cache(maxsize=2)
def compiled(base,second=False):
    import torch
    assert not torch.cuda.is_current_stream_capturing()
    from ffn_grid_compare import target
    plan,folder=target(json.loads(Path("ffn-plan.json").read_bytes()),second)
    k,rec=build(base,folder,plan)
    start=time.perf_counter()
    fn=k[GRID]
    rec.update(vgprs=k.n_regs,spills=k.n_spills,load_s=time.perf_counter()-start)
    assert k.n_spills==0
    identity(rec)
    if plan["task"]!="lab":
        assert rec["vgprs"]==plan["gate_issue"]["vgprs"]
    (folder/"ffn-issue-loaded.json").write_text(json.dumps(rec,allow_nan=False)+"\n")
    k.issue_record=rec
    return k,fn


def project(d,packet,store):
    import torch
    from ffn_width import _wide
    x=d["x"]
    assert x.stride()==(2112,1) and packet.numel()==639 and packet.is_contiguous()
    y=x.new_empty((65536,768),dtype=torch.bfloat16)
    # Match the positional default INV=8 too. Warmup obtains the exact same
    # specialization as an ordinary call, without a shadow launch.
    args=(x,d["w"],d["xs"],d["ws"],d["order"],packet,y,True,False,64,True,0)
    base=_wide.warmup(*args,grid=GRID,num_warps=8,num_stages=2,enable_fp_fusion=False)
    k,run=compiled(base,_second)
    run(*args,8)
    if store is not None: store["gate"]=k
    return y
