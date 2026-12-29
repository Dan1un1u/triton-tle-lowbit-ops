"""M18. Replay the exact S296 ELF while perturbing only reserved LDS per workgroup."""
import ctypes as ct
import json
from pathlib import Path
import re

import torch
from bench_five import paired
import ffn_ops as ops
from moe_next import binary_id


P=ct.c_void_p


class Program:
    def __init__(self,k,n,meta,outputs):
        self.hip=ct.CDLL("/opt/dtk/lib/libamdhip64.so")
        assert not getattr(k.metadata,"global_scratch_size",0)
        self.module,self.fn=P(),P()
        self.call("hipModuleLoadData",ct.byref(self.module),ct.c_char_p(k.asm["hsaco"]))
        self.call("hipModuleGetFunction",ct.byref(self.fn),self.module,ct.c_char_p(k.name.encode()))
        self.handle=k
        self.limits={}
        self.n=n
        self.threads=k.metadata.num_warps*64
        self.inputs=meta
        self.outputs=outputs
        self.raw=next((k.asm[i] for i in ("amdgcn","asm","gcn") if i in k.asm),"")
        assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b",self.raw)
        assert re.search(r"\.amdhsa_group_segment_fixed_size\s+0\b",self.raw)
        # M178 removes the obsolete pre-transformation compiler estimate.
        # Never synthesize it from another kernel. launch() queries the final ELF.
        occupancy=re.search(r"Occupancy:\s*(\d+)",self.raw)
        self.v=int(occupancy[1]) if occupancy else None

    def call(self,name,*args):
        err=getattr(self.hip,name)(*args)
        if err: raise RuntimeError((name,int(err)))

    def launch(self,lds):
        v=ct.c_int()
        assert self.handle.metadata.shared<=lds<=65536
        self.call("hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",
                   ct.byref(v),self.fn,self.threads,ct.c_size_t(lds))
        assert v.value>0
        self.limits[str(lds)]=dict(blocks=v.value,waves=v.value*self.threads//64)
        def invoke():
            dst=tuple(torch.empty_like(y) for y in self.outputs)
            data=[P(x.data_ptr()) for x in (*self.inputs,*dst)]+[P(),P()]
            ptr=(P*len(data))(*(ct.addressof(q) for q in data))
            self.call("hipModuleLaunchKernel",self.fn,self.n,1,1,self.threads,1,1,lds,
                      P(torch.cuda.current_stream().cuda_stream),ptr,P())
            return dst
        return invoke

    def close(self):
        torch.cuda.synchronize()
        self.call("hipModuleUnload",self.module)


def once(k,n,inputs,outputs,limits,args,rounds):
    mod=Program(k,n,inputs,outputs)
    try:
        choices=list(dict.fromkeys([k.metadata.shared]+[i*1024 for i in limits]))
        methods={str(v):mod.launch(v) for v in choices}
        t,out=paired(methods,rounds=rounds,burst=args.burst)
        for tag,dst in out.items():
            assert all(torch.equal(a,b) for a,b in zip(dst,outputs,strict=True)),tag
        assert mod.v is not None
        return dict(**t,limits=mod.limits,occupancy_in_asm=mod.v,exact=True)
    finally:
        mod.close()


def trial(paths,r,args,load):
    r.update(diagnostic=True,meaning="additional unused dynamic LDS, identical S296 HSACO")
    for path in paths:
        d=load(path)
        k={}
        meta=ops.maps(d["counts"])
        h=ops.gate(d,meta,k)
        c,s=ops.encode(h,k)
        y=ops.down(c,s,d["dw"],d["dws"],meta,k)
        z=ops.merge(y,d["weights"],d["inverse"],d["factor"],k)
        assert all(torch.equal(t,d[j]) for j,t in zip(("mid","scale","down","out"),(c,s,y,z)))
        assert r["reference"]=={a:binary_id(q) for a,q in k.items()}
        blocks={
            "gate":(ops.TILES*12,[d["x"],d["w"],d["xs"],d["ws"],*meta,d["order"]],[h],[20,24,32,36,48]),
            "down":(ops.TILES*16,[c,d["dw"],s,d["dws"],*meta],[y],[36,48]),
            "encode":(4096,[h],[c,s],[16,20,24,36,48]),
            "mix":(65536,[y,d["weights"],d["inverse"]],[z],[4,8,16,32])
        }
        row={"site":d["call"]}
        for key,spec in blocks.items():
            rec=row[key]=once(k[key],*spec,args,r["rounds"])
            print("occupancy",key,d["call"],rec["median_us"],flush=True)
        r["tests"].append(row)
        Path("ffn-residency.json").write_text(json.dumps(r,allow_nan=False))
    r.update(verified=True)
    Path("ffn-residency.json").write_text(json.dumps(r,allow_nan=False))
