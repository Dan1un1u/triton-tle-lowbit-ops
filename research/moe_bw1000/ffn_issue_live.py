"""M197. Replay the checked M189 two-stage Gate schedule through the JIT ABI.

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

# Pin .text, not the compiler's file names or debug sections. These signatures
# are also in the M189 lab evidence. A new compiler needs a fresh proof.
CONTROL="16c227b6162c165fe75a20c2a00251f7e33aa52ccac6a0aebe9684b0de693be4"
TWO_SLOT="c49ba4e55bad1041d079867e9d60813de6fa0adbad68ed7929f4beea22f2f6ae"
IMAGE="gate-issue.hsaco"
GRID=(639*6,1,1)
OPTIONS=dict(num_warps=8,num_stages=2,num_ctas=1,kpack=1,sched_latency="none",enable_fp_fusion=False)


def digest(data):
    return sha256(data).hexdigest()


def validate(proof,binaries):
    before=binaries["p_top8"]
    after=binaries["p_issue"]
    assert before.keys()==after.keys()
    assert {k for k in before if before[k]!=after[k]}=={"gate"}
    assert proof["before"]==before["gate"]["sha256"] and proof["after"]==after["gate"]["sha256"]
    assert proof["code"]==TWO_SLOT and proof["input_code"]==CONTROL
    assert proof["lds"]==32768 and proof["wave"]==64 and after["gate"]["spills"]==0
    assert proof["vgprs"]==after["gate"]["vgprs"]
    assert len(proof["before"])==len(proof["after"])==64
    assert proof["before"]!=proof["after"]
    s=proof["schedule"]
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
        if code_hash(raw)!=expected:
            raise RuntimeError("The rebuilt "+operation+" does not match the measured instruction stream")
        if image.exists(): assert image.read_bytes()==raw
        else:
            with image.open("xb") as dst: dst.write(raw)
    else:
        selected=plan[operation+"_issue"]
        raw=image.read_bytes()
        assert digest(raw)==selected["after"] and digest(before)==selected["before"]
        assert schedule==selected["schedule"]
        assert code_hash(raw)==expected and selected["code"]==expected
    k=copy(base)
    k.asm=dict(base.asm,amdgcn=asm,hsaco=raw)
    k.kernel=raw
    k.hash=digest(raw)
    k.metadata_group={image_name:str(image.resolve())}
    k.module=k.function=k._run=None
    assert k is not base and base.kernel==base.asm["hsaco"]==before
    meta=dict(before=digest(before),after=k.hash,code=code_hash(raw),input_code=code_hash(before),
              schedule=schedule,lds=m.shared,wave=m.target.warp_size,assemble_s=time.perf_counter()-t)
    return k,meta


def build(base,folder,plan):
    return assemble(base,folder,plan,operation="gate",symbol="_wide",options=OPTIONS,
                    control=CONTROL,expected=TWO_SLOT,transform=edit,key="publish8",image_name=IMAGE)


@lru_cache(maxsize=1)
def compiled(base):
    import torch
    assert not torch.cuda.is_current_stream_capturing()
    plan=json.loads(Path("ffn-plan.json").read_bytes())
    k,rec=build(base,Path("."),plan)
    start=time.perf_counter()
    fn=k[GRID]
    rec.update(vgprs=k.n_regs,spills=k.n_spills,load_s=time.perf_counter()-start)
    assert k.n_spills==0 and k.n_regs>=149
    if plan["task"]!="lab":
        assert rec["vgprs"]==plan["gate_issue"]["vgprs"]
    Path("ffn-issue-loaded.json").write_text(json.dumps(rec,allow_nan=False)+"\n")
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
    k,run=compiled(base)
    run(*args,8)
    if store is not None: store["gate"]=k
    return y
