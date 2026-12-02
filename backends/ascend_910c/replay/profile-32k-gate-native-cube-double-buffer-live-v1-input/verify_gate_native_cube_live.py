"""Verify that the device-written route and activations are seen by the raw Cube graph."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
import torch_npu

from bench_decode_gate_up import read_gate_up
from decode_gate_up import epilogue
from decode_single_route import split_route_indexed
from gate_native_cube_runner import NativeCube


@torch.inference_mode()
def replay(checkpoint, destination):
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    digest=sha256((Path("/result")/"gate_native_cube.o").read_bytes()).hexdigest()
    assert digest=="e57fb9429d6ae4edf5fe82008b98a8ab250cfd18a6d3e689d7e663f1ae2a4b54"
    fn=NativeCube("/result")
    seed=torch.Generator().manual_seed(1022)
    checks=[]
    for layer in (0,47):
        cpu,channels=read_gate_up(checkpoint,0,layer)
        torch.npu.config.allow_internal_format=True
        weight=torch_npu.npu_format_cast(cpu.npu(),29)
        torch.npu.config.allow_internal_format=False
        channel=channels.npu()
        hidden=torch.randn((1,2048),generator=seed,dtype=torch.bfloat16).npu()
        topk=torch.randperm(128,generator=seed)[:8].to(torch.int32).view(1,8).npu()

        def forward():
            (act,order,prefix,gains), experts=split_route_indexed(hidden,topk)
            out=fn("pipe",act,weight,experts)
            code,scale=epilogue(out,prefix,gains,channel)
            return act,experts,gains,out,code,scale

        forward()
        torch.npu.synchronize()
        graph=torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            live=forward()
        for attempt in range(16):
            live_input=torch.randn((1,2048),generator=seed,dtype=torch.bfloat16)
            ids=torch.randperm(128,generator=seed)[:8].to(torch.int32)
            hidden.copy_(live_input)
            topk.copy_(ids.view(1,8))
            graph.replay()
            torch.npu.synchronize()
            inp,sorted_ids,gain,raw,code,scale=(t.cpu() for t in live)
            chosen=ids.sort().values.long()
            assert sorted_ids.equal(chosen.int()), (layer,attempt,"routing")
            expected=torch.stack([inp[i].int() @ cpu[e].int() for i,e in enumerate(chosen.tolist())])
            assert raw.equal(expected), (layer,attempt,int((raw!=expected).sum()))
            gate,up=(expected.float()*gain[:,None]*channels.index_select(0,chosen)).chunk(2,dim=1)
            internal=torch.nn.functional.silu(gate)*up
            s=internal.abs().amax(dim=1)/127
            q=(internal/torch.where(s==0,1,s)[:,None]).round().clamp(-127,127)
            ref=q*s[:,None]
            got=code.float()*scale[:,None]
            l2=((got-ref).norm()/ref.norm().clamp_min(1e-12)).item()
            assert l2<.01, (layer,attempt,l2)
            checks.append(dict(layer=layer,replay=attempt,sorted_ids_exact=True,raw_int32_exact=True,l2=l2))
    report=dict(completed=True,graph=True,binary_sha256=digest,checks=checks)
    destination.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("FLAGOS_CUBE_GATE_LIVE_ROUTE_PASS",len(checks),max(r["l2"] for r in checks),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--checkpoint",type=Path,required=True)
    a=p.parse_args()
    replay(a.checkpoint,a.output)

