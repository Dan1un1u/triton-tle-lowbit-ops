"""Measure direct vendor-format expert down projection with the serving epilogue."""

import argparse
import ctypes as c
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu
from triton.backends.ascend.driver import NPUUtils

import bench_gemm_profile as graph_bench
from bench_decode_down import Fixture, capture, error, host_fixture, load_layer, trace, write
from decode_down import EXPERTS, K, N, SLOTS, tail


LAYERS = (0,12,24,47)
WIDTHS = (256,512)
CHECKPOINT = "0c0e67ed803356f7cdd910283dc33aa696ac9641ade1e66408cbc4d0e282af7a"


class NativeDown:
    def __init__(self, filename):
        self.binary = Path(filename).read_bytes()
        self.rt = c.CDLL("libruntime.so")
        ptr=c.c_void_p
        self.rt.rtKernelLaunch.argtypes=[ptr,c.c_uint32,ptr,c.c_uint32,ptr,ptr]
        self.rt.rtKernelLaunch.restype=c.c_int
        device=torch.npu.current_device()
        self.entry={}
        for width in WIDTHS:
            mod,fun,*_=NPUUtils().load_binary(f"flagos_down_native_{width}",self.binary,0,device,"aic")
            assert mod and fun,(width,mod,fun)
            self.entry[width]=mod,fun

    def raw(self,width,codes,weight,ids):
        assert codes.dtype==weight.dtype==torch.int8 and ids.dtype==torch.int32
        assert codes.shape==(SLOTS,K) and weight.shape==(EXPERTS,K,N) and ids.shape==(SLOTS,)
        out=torch.empty((SLOTS,N),device=codes.device,dtype=torch.int32)
        args=(c.c_void_p*4)(codes.data_ptr(),weight.data_ptr(),ids.data_ptr(),out.data_ptr())
        rc=self.rt.rtKernelLaunch(self.entry[width][1],SLOTS*(N//width),args,c.sizeof(args),None,
                                  torch.npu.current_stream().npu_stream)
        assert rc==0,(width,rc)
        return out


@dataclass
class Case:
    control: Fixture
    ids: torch.Tensor
    int32: torch.Tensor
    op: NativeDown

    def raw(self,width):
        return self.op.raw(width,self.control.inputs[0],self.control.weight,self.ids)

    def __call__(self,arm):
        if arm=="cann":
            return self.control("route_ids256")
        codes,prefix,order,row_scale,probs,experts=self.control.inputs
        raw=self.raw(int(arm.rsplit("_",1)[-1]))
        return tail(raw,prefix,order,row_scale,self.control.channels,probs,
                    raw=True,expert_ids=experts,tile=256)


def build(path,manifest,op):
    cases=[]
    rng=torch.Generator().manual_seed(20261130)
    for layer in LAYERS:
        weight,channels=load_layer(path,manifest,layer)
        torch.npu.config.allow_internal_format=True
        packed=torch_npu.npu_format_cast(weight.npu(),29)
        assert torch_npu.get_npu_format(packed)==29
        torch.npu.config.allow_internal_format=False
        scales=channels.npu()
        for _ in range(4):
            experts=torch.randperm(EXPERTS,generator=rng)[:SLOTS]
            inputs,reference=host_fixture(rng,experts,weight,channels)
            sorted_experts=experts.sort().values
            raw=torch.stack([inputs[0][r].int() @ weight[int(e)].int() for r,e in enumerate(sorted_experts)])
            cases.append(Case(Fixture(packed,scales,tuple(x.npu() for x in inputs),reference),
                              sorted_experts.int().npu(),raw,op))
    return cases


@torch.inference_mode()
def main(out, weights):
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    raw=(weights/"model.safetensors.index.json").read_bytes()
    assert sha256(raw).hexdigest()==CHECKPOINT
    native=NativeDown("/result/down_native_cube.o")
    cases=build(weights,json.loads(raw)["weight_map"],native)
    report=dict(completed=False,shape=[SLOTS,K,N],layers=LAYERS,physical_device=4,arms={},
                binary_sha256=sha256(native.binary).hexdigest(),checkpoint_sha256=CHECKPOINT,
                boundary="Group-ordered INT8 activation and selected experts to BF16 weighted sum")
    graphs={}
    graph_bench.CALLS_PER_GRAPH=len(cases)
    graph_bench.ROUNDS=40
    for arm in ("cann",*(f"native_{w}" for w in WIDTHS)):
        checks={}
        try:
            if arm!="cann":
                width=int(arm.rsplit("_",1)[-1])
                checks["exact_int32"]=[c.raw(width).cpu().equal(c.int32) for c in cases]
                assert all(checks["exact_int32"])
            graph, outputs=capture(cases,arm)
            checks["max_relative_l2"]=max(error(o,c.control.reference[1])["relative_l2"]
                                          for o,c in zip(outputs,cases,strict=True))
            assert checks["max_relative_l2"]<0.01
            graphs[arm]=graph,outputs
        except (ValueError,TypeError,AssertionError,RuntimeError) as exc:
            if arm=="cann":
                raise
            checks["failure"]=str(exc)[-1700:]
        report["arms"][arm]=checks
        print("FLAGOS_NATIVE_DOWN_CHECK",arm,checks,flush=True)
        write(out,report)
    for arm, series in graph_bench.interleaved(graphs).items():
        report["arms"][arm].update(median_us=median(series),samples_us=series)
    print("FLAGOS_NATIVE_DOWN_TIMING",{arm:d.get("median_us") for arm,d in report["arms"].items()},flush=True)
    for arm in graphs:
        report["arms"][arm]["profile"]=trace(out.parent/arm,graphs[arm][0],"PipeUtilization",len(cases))
    report["completed"]=True
    write(out,report)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("out",type=Path)
    cli.add_argument("--checkpoint",type=Path,required=True)
    args=cli.parse_args()
    main(args.out,args.checkpoint)
