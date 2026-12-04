"""Graph replay of Gate/Up with a single grid shared by full and short expert tiles."""
import json
import statistics
from pathlib import Path

from ixformer.inference import functions as ixf
import torch
import triton

from qwen3_int8.bench_t150_moe import graph_run
from qwen3_int8.int8_gemm import expert_row_tiles
from qwen3_int8.t150_moe import (PREFILL_GATE_BLOCK_SHAPE, PREFILL_GATE_STAGES,
                                PREFILL_GATE_WARPS, blocked_expert_gemm)
from qwen3_int8._gate_stock_audit import blocked_expert_gemm as stock_gate
from quant_attention.benchmark import time_pair
from quant_attention.reference import relative_l2

torch.cuda.set_device(0)
torch.set_num_threads(8)
torch.manual_seed(20261203)
rows,k,experts,n = 65536,2048,128,768
x = torch.randint(-127,128,(rows,k),device="cuda",dtype=torch.int8)
w = torch.randint(-127,128,(experts,n,k),device="cuda",dtype=torch.int8)
sx = torch.rand(rows,device="cuda")*.005+.001
sw = torch.rand((experts,n),device="cuda")*.01+.001
packed = w.transpose(-1,-2).contiguous()
counts = torch.full((experts,),rows//experts,dtype=torch.int32,device="cuda")
fixtures = Path(__file__).with_name("gate_tail_fixtures")
routes_by_rank = [json.loads((fixtures/f"rank{i}.json").read_text())["counts"] for i in (0,1)]
assert len(routes_by_rank[0]) == 192 and routes_by_rank[0] == routes_by_rank[1]
audit = json.loads((fixtures/"audit.json").read_text())["cases"]
assert len(audit) == 192
index_by_key = {(1 + i//48, i%48): count for i,count in enumerate(routes_by_rank[0])}
variants = ("production",)


def current():
    return stock_gate(
        x,w,sx,sw,expert_row_tiles(counts,block_m=256),output_dtype=torch.bfloat16,block_shape=(256,256,64),
        num_stages=2,num_warps=8,read_full_tiles=True,direct_tile_lookup=True,short_m=128,
    )


def build(label):
    stats = {}

    def invoke():
        return blocked_expert_gemm(
            x, w, sx, sw, expert_row_tiles(counts,block_m=PREFILL_GATE_BLOCK_SHAPE[0]),
            output_dtype=torch.bfloat16, block_shape=PREFILL_GATE_BLOCK_SHAPE,
            num_stages=PREFILL_GATE_STAGES, num_warps=PREFILL_GATE_WARPS,
            read_full_tiles=True, direct_tile_lookup=True, short_m=128, resources=stats,
        )

    return invoke, stats


def full_reference(case, outputs):
    """Exact INT8 products and INT32 accumulation via 512-wide exact FP32 partials."""
    a, b = x.cpu(), w.cpu()
    xs, ws = sx.cpu(), sw.cpu()
    results = [t.cpu() for t in outputs]
    error = [0.0] * len(outputs)
    norm = 0.0
    start = 0
    for expert, count in enumerate(case):
        end = start + count
        if not count:
            continue
        accum = torch.zeros((count, n), dtype=torch.int32)
        for c in range(0, k, 512):
            lhs = a[start:end, c:c+512].float()
            rhs = b[expert, :, c:c+512].float()
            accum += (lhs @ rhs.T).int()
        expected = (accum.float() * xs[start:end,None] * ws[expert]).bfloat16().float()
        norm += float(expected.square().sum(dtype=torch.float64))
        for i, result in enumerate(results):
            error[i] += float((result[start:end].float()-expected).square().sum(dtype=torch.float64))
        start = end
    return [(v/norm)**0.5 for v in error]


def references(case, outputs):
    limits = torch.tensor(case,dtype=torch.int32).cumsum(dim=0)
    sample_rows = torch.tensor([0,1917,10573,24483,33032,45331,rows-1])
    chosen = torch.searchsorted(limits,sample_rows,right=True).tolist()
    a=x[sample_rows.cuda()].cpu().int()
    scale=sx[sample_rows.cuda()].cpu()
    expected=torch.cat([((a[i:i+1]@w[e].cpu().int().T).float()*scale[i]*sw[e].cpu()).bfloat16()
                        for i,e in enumerate(chosen)])
    return [relative_l2(t[sample_rows.cuda()].cpu(),expected) for t in outputs]

def ordered_cases():
    for row in audit:
        _,chunk,layer=row["locations"][0]
        yield [chunk,layer],index_by_key[chunk,layer]
    yield ["uniform"],[rows//experts]*experts
    yield ["skew_with_empty"],[rows-63*600]+[600]*63+[0]*64

old,old_graph,_=graph_run(current,4)
bound={}
report={"completed":False,"cases":[],"resources":{}}
target=Path("/reports/gate_early_scale_audit.json")

def write_report():
    target.write_text(json.dumps(report,indent=2)+"\n")

for name in variants:
    trial,stats=build(name)
    try:
        output, graph, _ = graph_run(trial,4)
        bound[name] = (output,graph)
        report["resources"][name]=stats
    except Exception as exc:
        report["resources"][name]={"error":str(exc)[:2700]}
        write_report()
        raise
    write_report()

for label,case in ordered_cases():
    host=torch.tensor(case,dtype=torch.int32)
    assert len(case)==experts and sum(case)==rows and min(case)>=0
    counts.copy_(host)
    def native():
        return ixf.moe_w8a8_group_gemm(input=x,weight=packed,i_scales=sx,w_scales=sw,
                                       output_dtype=torch.bfloat16,tokens_per_experts=host,format="NN")
    vendor,vendor_graph,_=graph_run(native,4)
    old_graph.replay()
    errs=references(case,[old,vendor])
    assert max(errs)<.01
    lat=time_pair(torch.cuda,vendor_graph.replay,old_graph.replay,5,21)
    d={"case":label, "native_ms":lat["fp16"],"old_ms":lat["low_bit"],
       "relative_l2":errs,
       "small_tails":sum(0<n%256<=128 for n in case),"tensors":{}}
    for name,(out,g) in bound.items():
        g.replay()
        torch.cuda.synchronize()
        exact=torch.equal(out,old)
        d["tensors"][name]={"exact":exact}
        assert exact, (label, name)
        if label in ([3,1], ["uniform"]):
            full_errors = full_reference(case, [out,vendor])
            assert max(full_errors)<.01, (label, full_errors)
            d["full_relative_l2"] = full_errors
        if exact:
            m=time_pair(torch.cuda,old_graph.replay,g.replay,5,21)
            nval=time_pair(torch.cuda,vendor_graph.replay,g.replay,5,21)
            d["tensors"][name].update(old_ms=m["fp16"],candidate_ms=m["low_bit"],
                                      vendor_pair_ms=nval["fp16"],candidate_pair_ms=nval["low_bit"])
            if nval["fp16"]-nval["low_bit"] < 0.010:
                retry=time_pair(torch.cuda,vendor_graph.replay,g.replay,8,89)
                d["tensors"][name]["verification_pair_ms"]={
                    "vendor":retry["fp16"],"candidate":retry["low_bit"]}
    report["cases"].append(d)
    print("GATE_TAIL_CASE",label,flush=True)
    write_report()
    del vendor,vendor_graph
report["completed"]=True
write_report()
