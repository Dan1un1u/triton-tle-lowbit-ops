"""Paired graph validation through the shipped dense projection entry."""
import json
from pathlib import Path

from ixformer.inference import functions as ixf
import torch

from qwen3_int8.bench_t150_moe import graph_run
from qwen3_int8.int8_gemm import scaled_int8_gemm
from qwen3_int8._dense_baseline_test import scaled_int8_gemm as baseline
from quant_attention.benchmark import time_pair
from quant_attention.reference import relative_l2

def torch_reference(x, w, sa, sw):
    x_cpu, w_cpu = x.cpu().float(), w.cpu().float()
    accumulator = torch.zeros((x.size(0), w.size(0)), dtype=torch.int32)
    # Each chunk's absolute integer sum is bounded by 512 * 127**2.
    for a, b in zip(x_cpu.split(512, dim=1), w_cpu.split(512, dim=1)):
        accumulator.add_((a @ b.T).to(torch.int32))
    return (accumulator.float() * sa.cpu() * sw.cpu().T).bfloat16()



def compare(n, seed):
    torch.manual_seed(seed)
    m,k=8192,2048
    x=torch.randint(-128,128,(m,k),device="cuda",dtype=torch.int8)
    w=torch.randint(-128,128,(n,k),device="cuda",dtype=torch.int8)
    sa=torch.rand((m,1),device="cuda")*.004+.001
    sw=torch.rand((n,1),device="cuda")*.010+.001
    x[0].zero_()
    expected=torch_reference(x,w,sa,sw)
    dtype=torch.bfloat16
    y_out=torch.empty((m,n),device="cuda",dtype=dtype)
    old_out=torch.empty_like(y_out)
    def current():
        return scaled_int8_gemm(x,w,sa,sw,output_dtype=dtype,out=y_out)
    def old():
        return baseline(x,w,sa,sw,output_dtype=dtype,out=old_out)
    def vendor():
        return ixf.w8a8(x,w,sa,sw,bias=None,out_dtype=dtype,format="TN")
    b,bg,_=graph_run(old,15)
    c,cg,_=graph_run(current,15)
    v,vg,_=graph_run(vendor,15)
    l2=[relative_l2(z.cpu(),expected) for z in (b,c,v)]
    assert torch.equal(b,c) and max(l2)==0.0,(n,seed,l2)
    paired=[time_pair(torch.cuda,bg.replay,cg.replay,8,65) for _ in range(2)]
    against=[time_pair(torch.cuda,vg.replay,cg.replay,8,65) for _ in range(2)]
    x[:33].mul_(-1)
    sa[:33].mul_(1.25)
    bg.replay()
    cg.replay()
    vg.replay()
    torch.cuda.synchronize()
    expected_after=torch_reference(x,w,sa,sw)
    replay_l2=[relative_l2(z.cpu(),expected_after) for z in (b,c,v)]
    assert max(replay_l2)==0.0 and torch.equal(b,c),(n,seed,replay_l2)
    return {"paired_stock_us":[t["fp16"]*1000 for t in paired],
            "paired_candidate_us":[t["low_bit"]*1000 for t in paired],
            "native_us":[t["fp16"]*1000 for t in against],
            "versus_native_us":[t["low_bit"]*1000 for t in against],
            "l2":l2,"replay_l2":replay_l2,"exact":True}

torch.cuda.set_device(0)
torch.set_num_threads(8)
torch.set_float32_matmul_precision("highest")
report={}
for n,seed in ((2048,20261203),(2560,20261203),(2560,20261204)):
    case=compare(n,seed)
    report[f"{n}-{seed}"]=case
    Path("/reports/dense_runtime.json").write_text(json.dumps(report,indent=2))
    print(n,seed,case,flush=True)
