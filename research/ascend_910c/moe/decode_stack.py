"""Cache-sensitivity control. A replay visits 48 distinct expert banks.

Each stage consumes the last decode step captured at its own real layer.
The standalone test holds one NZ copy of each checkpoint's weights per rank.
None of these extra FP16 weights are used inside the inference engine.
"""
from contextlib import ExitStack
from pathlib import Path

import torch

import decode_vendor
import decode_reference
import moe_bins
from decode_bench import measure_graph


def weights(get,i,rank):
    # prepare() uses the original INT8 shapes of the Prefill replay.
    name=f"model.layers.{i}.mlp.experts."
    def part(e,proj,scale=False):
        t=get(name+str(e)+"."+proj+"_proj."+("weight_scale" if scale else "weight"))
        if scale:
            assert t.dtype==torch.bfloat16
            t=t.view(-1)
            return t.float() if proj=="down" else t.chunk(2)[rank].float()
        assert t.dtype==torch.int8
        return t.chunk(2,dim=1 if proj=="down" else 0)[rank]
    def gate(e,scale):
        return torch.cat([part(e,g,scale) for g in ("gate","up")],dim=0)
    gate_w=torch.stack([gate(e,False).T for e in range(128)])
    gate_ws=torch.stack([gate(e,True) for e in range(128)])
    down_w=torch.stack([part(e,"down").T for e in range(128)])
    down_ws=torch.stack([part(e,"down",True) for e in range(128)])
    assert gate_w.shape==(128,2048,768) and gate_ws.shape==(128,768)
    assert down_w.shape==(128,384,2048) and down_ws.shape==(128,2048)
    return dict(gate_w=gate_w,gate_ws=gate_ws,down_ws=down_ws,
                down_packed=down_w.view(128,3,128,8,256).permute(0,3,1,4,2))


def run(args,rank,measure,collect):
    decode_vendor.configure()
    banks=[]
    with ExitStack() as files:
        get=decode_reference.weight_reader(Path("/model"),files)
        for i in range(48):
            item=decode_vendor.prepare(weights(get,i,rank),i,rank,"nz",gate_method=args.decode_gate)
            methods,check,_=item
            # Verify the projection layout and both independent weight loaders
            # before reserving an entire device for all layers.
            for key,fn in methods.items():
                check(key,fn())
            banks.append(item)
            if i%8==7:
                print("DECODE_BANKS",rank,len(banks),torch.npu.memory_allocated(),flush=True)
    torch.npu.synchronize()
    keys=list(banks[0][0])
    assert all(list(m)==keys for m,_,_ in banks)
    def pack(key):
        def run_all():
            return [m[key]() for m,_,_ in banks]
        return run_all
    def verify(key,ys):
        for (_,check,_),value in zip(banks,ys,strict=True):
            check(key,value)
    # No 20-fold replay of a single expert bank inside this graph.
    # One sample is the whole 48-layer traversal, measured in milliseconds.
    fns={key:pack(key) for key in keys}
    out=measure_graph(fns,args,measure,collect,"stack48",verify,rank,1)
    l2={k:max(a[k] for _,_,a in banks) for k in banks[0][2]}
    objects={key[1]:value[1] for key,value in moe_bins.CACHE.items()}
    return dict(**out,bitwise=True,distinct_layers=len(banks),layout="nz",
                from_step=127,fp16_l2=l2,objects=objects,
                local_boundary="logits+norm_output -> weighted_local",tp=False,
                expert_read_bytes=dict(int8=48*8*384*2048*3,fp16=48*8*384*2048*6),
                peak_allocated_bytes=int(torch.npu.max_memory_allocated()))
