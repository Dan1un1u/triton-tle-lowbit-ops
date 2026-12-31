"""Traverse native per-layer expert banks instead of benchmarking one hot projection repeatedly."""
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from hashlib import sha256
import json

import torch
import torch_npu
from decode_stack import weights
from decode_reference import weight_reader
from decode_bench import measure_graph
from moe_bins import CACHE,invoke


def run(args,rank,measure,collect):
    dev=f"npu:{rank}"
    torch.npu.config.allow_internal_format=True
    obs=torch.load(Path("/decode")/f"rank{rank}.pt",map_location="cpu",weights_only=True)
    assert len(obs)==48
    pins=json.loads(Path("/read-proof/sim.json").read_bytes())["probes"]
    variants=args.read_depth
    assert len(set(variants))==len(variants)
    assert set(variants)<={"gate2","gate3","gate4","gate6","down2","down3","down5"}
    options={}
    for proj,ctl in (("gate","moe_gate_stream"),("down","moe_down_stripe160")):
        if any(k.startswith(proj) for k in variants):
            options[proj+":base"]=("moe_cube",ctl)
            for k in variants:
                if k.startswith(proj):
                    options[proj+":"+k]=("moe_read","moe_read_"+k)
    for obj,symbol in options.values():
        item=pins[symbol]
        if (item["sha256"]!=sha256((Path("/columns")/(obj+".o")).read_bytes()).hexdigest()
                or item["status"]!="correct" or item["symbol"]!=symbol):
            raise ValueError("not verified by simulator: "+symbol)
    banks={"gate":[],"down":[]}
    routes=[]
    with ExitStack() as files:
        get=weight_reader(Path("/model"),files)
        for i,row in enumerate(obs):
            w=weights(get,i,rank)
            ids=row["experts"].contiguous()
            assert ids.numel()==8 and ids.unique().numel()==8 and 0<=int(ids.min())<=int(ids.max())<128
            routes.append(ids.numpy().tobytes())
            ids=ids.to(dev)
            assert ids.dtype==torch.int32
            for proj in banks:
                if proj+":base" not in options:
                    continue
                if proj=="gate":
                    nd=w["gate_w"]
                    x=row["x"]
                else:
                    nd=w["down_packed"].permute(0,2,4,1,3).reshape(128,384,2048)
                    x=row["down_input"]
                inp=torch.empty(nd.shape,device=dev,dtype=torch.int8)
                inp.copy_(nd.contiguous())
                nz=torch_npu.npu_format_cast(inp,29)
                assert torch_npu.get_npu_format(nz)==29 and nz.untyped_storage().nbytes()==nd.numel()
                ref=row[proj+"_raw"].contiguous().to(dev)
                assert ref.dtype==torch.int32 and ref.shape==(8,nd.shape[-1])
                assert x.shape==(8,nd.shape[1]) and x.dtype==torch.int8
                banks[proj].append((x.contiguous().to(dev),nz,ids,ref))
            if i%8==7:
                print("NZ_BANKS",rank,i+1,torch.npu.memory_allocated(),flush=True)
    for rows in banks.values():
        if rows:
            assert len(rows)==len({b[1].data_ptr() for b in rows})==48
    def pack(key):
        proj=key.split(":")[0]
        obj,symbol=options[key]
        def call():
            outputs=[]
            for x,w,ids,ref in banks[proj]:
                y=torch.empty_like(ref)
                invoke(obj,symbol,24,x,w,ids,y)
                outputs.append(y)
            return outputs
        return call
    def check(key,ys):
        for i,(row,y) in enumerate(zip(banks[key.split(":")[0]],ys,strict=True)):
            if not torch.equal(row[-1],y):
                raise ValueError((key,i,rank,"INT32 projection mismatch"))
    methods={k:pack(k) for k in options}
    out=measure_graph(methods,args,measure,collect,"read48",check,rank,1)
    return dict(**out,bitwise=True,layout=29,from_step=127,
                banks={k:len(v) for k,v in banks.items()},
                visited={k:sum(8*r[1].shape[1]*r[1].shape[2] for r in v) for k,v in banks.items()},
                route_sha256=sha256(b"".join(routes)).hexdigest(),
                objects={k[1]:v[1] for k,v in CACHE.items()})
