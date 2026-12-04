"""Compare residual RMSNorm and W8A8 activation quantization in device graphs."""
import json
from pathlib import Path
from statistics import median

from ixformer.inference import functions as ixf
import torch
import triton
import triton.language as tl

from portable.rmsnorm import rmsnorm_bf16
from quant_attention.reference import relative_l2


def compare(rows):
    width=2048
    src=torch.randn((rows,width),device="cuda",dtype=torch.bfloat16)
    res=torch.randn_like(src)
    gamma=torch.randn((width,),device="cuda",dtype=torch.bfloat16)
    if rows>1: res[0].copy_(-src[0])
    x=src.clone()
    r=res.clone()
    native_codes=torch.empty_like(x,dtype=torch.int8)
    native_scale=torch.empty(rows,device=x.device)
    native_residual=torch.empty_like(r)
    residual=src.cpu().float()+res.cpu().float()
    normalized=((residual*(residual.square().mean(1,keepdim=True)+1e-6).rsqrt())
                .bfloat16().float()*gamma.cpu().float()).bfloat16()
    maxabs=normalized.float().abs().amax(1,keepdim=True)
    scale=maxabs/127.0
    q=(normalized.float()/torch.where(maxabs>0,scale,1.0)).round().clamp(-127,127)*scale

    def reset():
        x.copy_(src)
        r.copy_(res)

    def native():
        code, normalized_value, residual_value, scale_value = ixf.residual_rms_norm_with_quant(
            x, gamma, residual=r, eps=1e-6, output=native_codes,
            residual_output=native_residual, output_scales=native_scale, return_normed=True,
        )
        assert normalized_value.shape == x.shape and residual_value.data_ptr() == native_residual.data_ptr()
        return normalized_value,residual_value,(code,scale_value)

    def current():
        return rmsnorm_bf16(x,gamma,1e-6,residual=r,quantize=True)

    def capture(run):
        reset()
        run()
        torch.cuda.synchronize()
        reset()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            values=run()
        return values,graph

    def read(values,graph):
        reset()
        graph.replay()
        torch.cuda.synchronize()
        norm,r,(codes,scale)=values
        return norm.cpu(),r.cpu(),codes.cpu(),scale.cpu().reshape(-1)

    def measure(a,b):
        stats=[[],[]]
        for i in range(43):
            for j in (range(2) if i%2==0 else (1,0)):
                reset()
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                (a,b)[j].replay()
                end.record()
                end.synchronize()
                if i>=6: stats[j].append(start.elapsed_time(end)*1000)
        return [median(v) for v in stats]

    def metrics(result):
        norm,r,codes,scale=result
        return dict(normalized_l2=relative_l2(norm,normalized),
                    residual_l2=relative_l2(r,residual.bfloat16()),
                    quantized_l2=relative_l2(codes.float()*scale[:,None],q))

    n,ng=capture(native)
    c,cg=capture(current)
    control=read(c,cg)
    d=dict(native=metrics(read(n,ng)),current=metrics(control),variants={})
    d["native_us"],d["current_us"]=measure(ng,cg)
    assert max(d["current"].values()) < .01
    norm_n,r_n,code_n,scale_n=read(n,ng)
    rounded=residual.bfloat16().float()
    weighted=rounded*(rounded.square().mean(1,keepdim=True)+1e-6).rsqrt()*gamma.cpu().float()
    true_scale=weighted.abs().amax(1,keepdim=True)/127
    true_codes=(weighted/torch.where(true_scale>0,true_scale,1)).round().clamp(-127,127)*true_scale
    d["native"]=dict(normalized_l2=relative_l2(norm_n,weighted.bfloat16()),
                     residual_l2=relative_l2(r_n,residual.bfloat16()),
                     quantized_l2=relative_l2(code_n.float()*scale_n[:,None],true_codes))
    assert max(d["native"].values()) < .01
    for label in ("production",):
        with_y = True
        meta = {}

        def variant():
            return rmsnorm_bf16(x,gamma,1e-6,residual=r,quantize=True,pack_codes=True)

        try:
            out,g=capture(variant)
        except Exception as exc:
            d["variants"][label]={"error":str(exc)[:1800]}
            continue
        actual=read(out,g)
        if with_y:
            m=metrics(actual)
            m["exact"]=all(torch.equal(a,b) for a,b in zip(actual,control))
            m["codes_exact"]=torch.equal(actual[2],control[2])
            m["scales_exact"]=torch.equal(actual[3],control[3])
        else:
            m=dict(residual_l2=relative_l2(actual[1],residual.bfloat16()),
                   quantized_l2=relative_l2(actual[2].float()*actual[3][:,None],q),
                   exact=all(torch.equal(a,b) for a,b in zip(actual[1:],control[1:])),
                   diagnostic_only=True)
        m["resources"]=meta
        if max(v for name,v in m.items() if name.endswith("_l2"))<.01:
            m["current_us"],m["candidate_us"]=measure(cg,g)
            m["native_us"],m["same_board_candidate_us"]=measure(ng,g)
        d["variants"][label]=m
    return d


torch.cuda.set_device(0)
torch.set_num_threads(8)
report={}
for seed in (20261203,20261213,20261223):
    torch.manual_seed(seed)
    for rows in (8192,):
        key=f'{seed}-{rows}'
        report[key]=compare(rows)
        Path('/reports/rmsnorm_pack_prod.json').write_text(json.dumps(report,indent=2)+'\n')
        print(key,report[key],flush=True)
