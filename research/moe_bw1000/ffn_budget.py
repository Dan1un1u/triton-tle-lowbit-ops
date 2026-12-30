"""M251. Per-launch resource limits without changing the program or the JIT cache.

For batch-one Prefill only. Both the counterfactual and the selected
configuration use the same launcher. Every launch submits the same HIP
function as the original, using an independent copy of its launch metadata.
"""
from functools import lru_cache
import json
from pathlib import Path

ARM="p_duet+cross"
POLICIES=("stock","joint4","norm4","norm4-code3")
ROLES=("joint","post","encode")
# Symbol, grid, dynamic LDS at baseline, baseline resident blocks, bytes, registers, ELF
PROGRAM={
    "joint":("_merged_norm",8192,16,8,11320,76,
             "fb00ee92c7c0a70197b9ed57d83fc586476b6d34b1130fc8f0ed50992e04a14c"),
    "post":("_rmsnorm_pitch",8192,16,8,9312,29,
            "85a465ee927b301c56a44692aabf315f251c170a5bf65c9113970167b81bb76d"),
    "encode":("_stored",4096,64,5,12360,145,
              "5ce50da8f9e41f69ad2d8b7eb710a1297c4d136a9e69adb5401bb9374f3634ba")}
VISITS={"joint":188,"post":192,"encode":192}
_override=None
_lab_post=None


def program(role):
    _,_,_,_,size,vgprs,sha=PROGRAM[role]
    return dict(sha256=sha,size=size,vgprs=vgprs,spills=0)


def request(mode,role):
    enabled=POLICIES.index(mode)>ROLES.index(role)
    _,_,shared,blocks,*_=PROGRAM[role]
    if enabled:shared,blocks=(20480,3) if role=="encode" else (16384,4)
    return dict(dynamic_lds=shared,blocks_per_cu=blocks,waves_per_cu=4*blocks)


def expected(mode):
    return dict(policy=mode,roles={r:dict(program=program(r),**request(mode,r)) for r in ROLES})


def prove(proof,bins,norm):
    assert proof["policy"] in POLICIES and proof==expected(proof["policy"])
    assert bins["rms"]==program("post") and bins["encode"]==program("encode")
    assert norm["rowparity"]==program("joint")


def require(proof,actual):
    if "wave_budget" not in proof:
        assert "wave_budget" not in actual
        return
    assert actual["arm"]==ARM
    prove(proof["wave_budget"],actual["binaries"],proof["norm"])
    assert actual["wave_budget"]==dict(**proof["wave_budget"],calls=VISITS)


def lab_request(entry):
    """Bind actual launch parameters as well as the ELF on a proof job."""
    if "wave_budget" not in entry:
        assert "wave_budget_calls" not in entry
        return None
    request=entry["wave_budget"]
    prove(request,entry["binaries"]["p_duet"],entry["norm"])
    visits=entry["wave_budget_calls"]
    assert set(visits)==set(ROLES)
    assert all(type(n) is int and n>0 for n in visits.values())
    return request


def check_copy(reference,other):
    # Rebuilding the same ELF with a different shared-memory argument changes
    # residency. Compare launch contracts even for two bitwise identical ELFs.
    assert reference.get("wave_budget")==other.get("wave_budget")
    assert reference.get("wave_budget_calls")==other.get("wave_budget_calls")
    assert reference.get("encoding")==other.get("encoding")


def verify_encoder_counters(op,measurement):
    """The counter job replays only the projection chain, not adjacent norms."""
    if "wave_budget" not in op:
        return
    proof=op["wave_budget"]
    prove(proof,op["binaries"]["p_duet"],{"rowparity":program("joint")})
    expected_row=proof["roles"]["encode"]
    cap=measurement["ceiling"]
    name,grid,*_=PROGRAM["encode"]
    assert cap["symbol"]==name and cap["groups"]==grid and cap["threads"]==256
    assert cap["program"]==measurement["sha256"]==expected_row["program"]["sha256"]
    assert cap["lds"]==expected_row["dynamic_lds"]
    for key in ("blocks_per_cu","waves_per_cu"):
        assert cap[key]==expected_row[key]


def allowed(plan):
    assert plan["budget_grid"] and plan["task"]=="natural" and plan["audit_dev"]
    assert plan["arms"]==["s296",ARM] and plan["packed_decode"]==164
    assert plan["proof"]["wave_budget"]==expected(POLICIES[-1])
    assert plan["decode_pair"]=="rgt" and plan["pool_pairs"]==1
    assert not any(plan.get(k) for k in ("comparison","issue_serving","panel","standalone","value_audit",
        "candidate_first","replica_checkout","device_crossover","selection_lock","factorial_product"))
    return tuple(range(len(POLICIES)))


def active(plan,index):
    assert type(index) is int and index in allowed(plan)
    return dict(plan,proof=dict(plan["proof"],wave_budget=expected(POLICIES[index])))


@lru_cache(maxsize=1)
def current():
    return json.loads(Path("ffn-plan.json").read_bytes())


def select(index):
    global _override
    import ffn_live
    assert ffn_live._ACTIVE is None
    plan=current()
    assert index in allowed(plan)
    _override=active(plan,index)["proof"]["wave_budget"]
    return _override["policy"]


@lru_cache(maxsize=32)
def retain(base,request,blocks):
    from copy import copy
    import torch
    from triton.compiler.compiler import make_backend
    assert not torch.cuda.is_current_stream_capturing()
    m=base.metadata
    assert m.target.arch=="gfx936" and m.target.warp_size==64 and m.num_warps==4 and m.num_ctas==1
    assert not getattr(m,"global_scratch_size",0)
    backend=make_backend(m.target)
    assert tuple(base.packed_metadata)==(4,1,m.shared)==backend.pack_metadata(m)
    k=copy(base)
    if request:
        assert m.shared<=request<=65536
        k.metadata=m._replace(shared=request)
        k.packed_metadata=backend.pack_metadata(k.metadata)
    assert k.packed_metadata==(4,1,request or m.shared)
    fn=k[(blocks,1,1)]
    assert base.metadata==m and base.packed_metadata==(4,1,m.shared)
    assert base.asm["hsaco"]==k.kernel and k.n_spills==0
    return k,fn


@lru_cache(maxsize=16)
def qualify(base,role,request_bytes):
    import torch
    from ffn_isa import occupancy
    from moe_next import binary_id
    assert not torch.cuda.is_current_stream_capturing()
    sym,blocks,normal,_,*_=PROGRAM[role]
    assert base.name==sym and base.metadata.shared==normal
    base[(blocks,1,1)]
    k,run=retain(base,request_bytes,blocks)
    assert k is not base and k.function==base.function and k.module==base.module
    assert k.asm["hsaco"]==base.asm["hsaco"]
    assert k.packed_metadata==(4,1,request_bytes) and base.packed_metadata==(4,1,normal)
    actual=dict(program=binary_id(k),dynamic_lds=k.packed_metadata[2],
                **occupancy(k,256,k.packed_metadata[2]))
    return k,run,actual


class Launch:
    def __init__(self,original,role,proof,keep_identity):
        self.original=original
        self.keep_identity=keep_identity
        self.constants={"joint":(1.,6,True),"post":(2048,1.e-6,2112),"encode":(16,True)}[role]
        self.role=role
        self.want=proof["roles"][role]
        self.num=PROGRAM[role][1]
        self.base=None
        self.calls=0

    def __getitem__(self,grid):
        assert grid==(self.num,)
        return self.submit

    def submit(self,*args,**options):
        assert args[-len(self.constants):]==self.constants
        if self.base is None:
            assert options["num_warps"]==4 and options["enable_fp_fusion"] is False
            self.options=options
            self.base=self.original.warmup(*args,grid=(self.num,1,1),**options)
            self.program,self.run,self.actual=qualify(self.base,self.role,self.want["dynamic_lds"])
            assert self.actual==self.want,(self.role,self.actual,self.want)
        assert options==self.options
        # The original handle still identifies the loaded HIP function.
        # The launch closure belongs to the copy. Do not mutate global metadata.
        assert self.program.function==self.base.function
        assert self.program.packed_metadata==(4,1,self.want["dynamic_lds"])
        self.run(*args)
        self.calls+=1
        # mix_live keeps a persistent pointer to the original function handle,
        # including during the pre-arm shadow check. The lab and the PMC loader
        # need the cloned handle with the actual dynamic allocation.
        return self.base if self.keep_identity else self.program


class Session:
    def __init__(self,proof,lab):
        import ffn_pitch
        import ffn_step_device
        global _lab_post
        self.lab=lab
        self.proof=proof
        self.switches={}
        if lab: import mix_norm as mix
        else: import mix_live as mix
        for role,owner in zip(ROLES,(mix,ffn_pitch,ffn_step_device),strict=True):
            attr=PROGRAM[role][0]
            old=getattr(owner,attr)
            assert not isinstance(old,Launch)
            call=Launch(old,role,proof,role=="joint" and not lab)
            self.switches[role]=(owner,attr,call)
            if lab and role=="post":
                assert _lab_post is None
                _lab_post=call
            else:
                setattr(owner,attr,call)

    def finish(self,record,pmc=False):
        global _lab_post
        counts={}
        for role,(owner,attr,call) in self.switches.items():
            if self.lab and role=="post":
                assert _lab_post is call
                _lab_post=None
            else:
                assert getattr(owner,attr) is call
                setattr(owner,attr,call.original)
            if pmc and call.calls==0:continue
            assert call.calls and call.actual==self.proof["roles"][role]
            counts[role]=call.calls
        if self.lab:
            if not pmc:
                prove(self.proof,record["binaries"]["p_duet"],record["norm"])
            record["wave_budget"]=self.proof
            record["wave_budget_calls"]=counts
        else:
            assert counts==VISITS
            record["wave_budget"]=dict(**self.proof,calls=counts)


def serving(arm):
    if arm!=ARM:return None
    plan=current()
    if "wave_budget" not in plan["proof"]:return None
    proof=_override if plan.get("budget_grid") and _override else plan["proof"]["wave_budget"]
    assert proof==expected(proof["policy"])
    return Session(proof,False)
