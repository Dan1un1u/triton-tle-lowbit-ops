"""M259. Complete the measured Down and merge with the actual inverse route."""
from copy import copy
from hashlib import sha256
from pathlib import Path
import json

import torch
from triton.compiler.compiler import make_backend
from bench_five import paired
from mix_norm import _merged_norm
from ffn_budget import retain,program
from ffn_isa import inspect
from ffn_joint_read import MODES,edit
from ffn_compiler_ab import code_hash
from ffn_candidate import mapped,restore
from ffn_dw_live import pack_checked
from ffn_duet_live import OPTIONS_BY_KEY
from moe_next import binary_id
import ffn_ops as ops


def variants(base):
    assert binary_id(base)==program("joint")
    m=base.metadata
    backend=make_backend(m.target)
    opt=backend.parse_options(m._asdict())
    result={}
    for mode in MODES:
        if mode=="base":k=base
        else:
            asm=edit(base.asm["amdgcn"],mode)
            raw=backend.make_hsaco(asm,m._asdict(),opt)
            k=copy(base)
            k.asm=dict(base.asm,amdgcn=asm,hsaco=raw)
            k.kernel=raw
            k.hash=sha256(raw).hexdigest()
            k.module=k.function=k._run=None
        h,f=retain(k,16384,8192)
        assert h.n_spills==0 and h.n_regs==(80 if "gamma" in mode else 76)
        result[mode]=(h,f)
    return result


def study(paths,r,args,load):
    assert args.down_schedule=="write_s" and args.burst==3 and r["rounds"]>=21
    r.update(stage="M259",diagnostic=True,down_schedule=args.down_schedule)
    fs=None
    for path in paths:
        d=load(path)
        if "next_gamma" not in d:
            assert d["call"]==191
            del d
            continue
        dw=pack_checked(d["dw"],60)
        seq=mapped(ops.maps(d["counts"]),"p_u1")
        ptr={}
        def project(store=None):
            return restore(d["mid"],d["scale"],dw,d["dws"],seq,"p_duet",store)
        h=project(ptr)
        assert torch.equal(h.view(torch.int16),d["down"].view(torch.int16))
        ident=ptr["down"].down_issue
        assert ident["code"]==OPTIONS_BY_KEY[args.down_schedule][0]
        assert r.setdefault("down",ident)==ident
        def allocate():
            return (torch.empty_like(d["skip"]),
                    torch.empty(8192,2048,device="cuda",dtype=torch.int8),
                    torch.empty(8192,device="cuda",dtype=torch.float32))
        def params(y,dst):
            return (y,d["weights"],d["inverse"],d["skip"],d["next_gamma"],*dst,
                    d["factor"],6,True)
        dst=allocate()
        stock=_merged_norm[(8192,)](*params(h,dst),num_warps=4,num_stages=1,enable_fp_fusion=False)
        assert binary_id(stock)==program("joint")
        if fs is None:
            fs=variants(stock)
            r["isa"]={k:dict(**inspect(kernel),code=code_hash(kernel.asm["hsaco"]))
                      for k,(kernel,_) in fs.items()}
            assert len({t["code"] for t in r["isa"].values()})==len(MODES)
        outputs=allocate()
        def run(k,with_down):
            fs[k][1](*params(project() if with_down else h,outputs))
            return outputs
        def check(values):
            for a,b in zip(values,dst,strict=True):
                assert torch.equal(a.view(torch.uint8),b.view(torch.uint8))
        def test(k,flag):
            for t in outputs:t.fill_(-128 if t.dtype==torch.int8 else float("nan"))
            check(run(k,flag))
        row=dict(site=d["call"])
        for part,flag in (("joint",False),("down_joint",True)):
            for k in MODES:test(k,flag)
            grid={k:lambda k=k:run(k,flag) for k in MODES}
            timing,obs=paired(grid,rounds=r["rounds"],burst=args.burst)
            check(outputs)
            for k in MODES:test(k,flag)
            row[part]=timing
            print("M259",row["site"],part,timing["median_us"],flush=True)
            del obs,grid
        r["tests"].append(dict(**row,exact=True,activation_checked=True))
        del h,d,dw,seq,outputs,ptr,dst
    r["verified"]=True
    with Path("ffn-merge-exit.json").open("x") as f:json.dump(r,f,allow_nan=False)
