from pathlib import Path
import json

import torch
import triton
from ixformer.inference import functions as ixf

from qwen3_int8.bench_t150_moe import graph_run
from qwen3_int8.int8_gemm import _scaled_int8_gemv, scaled_int8_gemm
from quant_attention.benchmark import time_pair
from quant_attention.reference import relative_l2


def compare(n, k, banks, repeats):
    activation = torch.randint(-127, 128, (1, k), device="cuda", dtype=torch.int8)
    a_scale = torch.rand((1, 1), device="cuda") * 0.004 + 0.001
    weights = [torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8) for _ in range(banks)]
    scales = [torch.rand((n, 1), device="cuda") * 0.01 + 0.001 for _ in range(banks)]

    def reference():
        a = activation.cpu().int()
        return tuple(((a @ w.cpu().int().T).float() * a_scale.cpu() * s.cpu().T).bfloat16()
                     for w, s in zip(weights, scales))

    def check(actual, wanted):
        error = max(relative_l2(y.cpu(), expected) for y, expected in zip(actual, wanted))
        if not error < 0.01:
            raise AssertionError(f"reference mismatch for {n}/{banks}: {error}")
        return error

    def native():
        return tuple(ixf.w8a8(activation, w, a_scale, s, bias=None, out_dtype=torch.bfloat16, format="TN")
                     for w, s in zip(weights, scales))

    def current():
        return tuple(scaled_int8_gemm(activation, w, a_scale, s, output_dtype=torch.bfloat16)
                     for w, s in zip(weights, scales))

    def previous():
        outputs = []
        block_n, warps = (16, 4) if k == 384 else (2, 2 if n == 2048 else 1)
        for w,s in zip(weights,scales):
            y = torch.empty((1,n),device="cuda",dtype=torch.bfloat16)
            _scaled_int8_gemv[(triton.cdiv(n,block_n),)](
                activation, w, a_scale, s, y, n, k, block_n, triton.next_power_of_2(k), num_warps=warps,
            )
            outputs.append(y)
        return tuple(outputs)

    expected = reference()
    base, base_graph, _ = graph_run(current, repeats)
    vendor, vendor_graph, _ = graph_run(native, repeats)
    before, before_graph, _ = graph_run(previous, repeats)
    assert all(torch.equal(v,p) for v,p in zip(base,before))
    paired = time_pair(torch.cuda, vendor_graph.replay, base_graph.replay, 5, repeats)
    previous_pair = time_pair(torch.cuda, before_graph.replay, base_graph.replay, 5, repeats)
    result = {
        "vendor_us": paired["fp16"] * 1000 / banks,
        "current_us": paired["low_bit"] * 1000 / banks,
        "vendor_l2": check(vendor, expected),
        "current_l2": check(base, expected),
        "previous_l2": check(before, expected),
        "previous_pair_us": previous_pair["fp16"] * 1000 / banks,
        "current_previous_pair_us": previous_pair["low_bit"] * 1000 / banks,
        "exact": True,
        "variants": {},
    }
    if banks == 8:
        assert result["current_us"] <= result["vendor_us"], result
    return result


torch.cuda.set_device(0)
torch.set_num_threads(4)
torch.manual_seed(20261203)
out = Path("/reports/dense_dot4_production.json")
report = {}
for banks,n,k in ((1,2048,2048),(1,2560,2048),(8,2048,2048),(8,2560,2048),(1,2048,384)):
    name = f"m1n{n}k{k}-banks{banks}"
    report[name] = compare(n,k,banks,51)
    out.write_text(json.dumps(report,indent=2))
    print(name,report[name],flush=True)

edge_report={}
for n in (2048,2560):
    k=2048
    for offset in (0,1):
        for dtype in (torch.float16,torch.bfloat16):
            a=torch.empty(k+offset,device="cuda",dtype=torch.int8)[offset:].view(1,k)
            w=torch.empty(n*k+offset,device="cuda",dtype=torch.int8)[offset:].view(n,k)
            a.fill_(-128)
            a[:,::17]=127
            w.fill_(-128)
            w[1::2,::3]=127
            w[3::5,::11]=0
            sw=torch.linspace(.002,.007,n,device="cuda",dtype=torch.float16)
            sa=torch.tensor([.00325],device="cuda",dtype=torch.float32)
            y=torch.empty((1,n),device="cuda",dtype=dtype)
            expected=((a.cpu().int()@w.cpu().int().T).float()*sa.cpu()*sw.cpu().float()).to(dtype)
            def into_existing():
                return scaled_int8_gemm(a,w,sa,sw,output_dtype=dtype,out=y)
            returned, g, _ = graph_run(into_existing,9)
            assert returned.data_ptr() == y.data_ptr()
            assert torch.equal(returned.cpu(),expected),(n,offset,str(dtype),relative_l2(returned.cpu(),expected))
            edge_report[f"{n}-offset{offset}-{dtype}"]={"relative_l2":0.0,"exact":True}
    report["edges"]=edge_report
    out.write_text(json.dumps(report,indent=2))
print("EDGE_TESTS",len(edge_report),flush=True)
