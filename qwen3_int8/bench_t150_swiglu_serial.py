"""Validate the delivered SwiGLU entry in device graphs."""
import json
from pathlib import Path

from ixformer.inference import functions as ixf
import torch

from portable.swiglu import swiglu_int8
from portable._swiglu_stock import swiglu_int8 as stock
from qwen3_int8.bench_t150_moe import graph_run
from quant_attention.benchmark import time_pair
from quant_attention.reference import relative_l2


def reference(cpu_x):
    gate,up=cpu_x.float().chunk(2,dim=1)
    act=(torch.nn.functional.silu(gate)*up).to(cpu_x.dtype).float()
    scale=act.abs().amax(1,keepdim=True)/127
    safe=torch.where(scale>0,scale,1.0)
    return (act/safe).round().clamp(-127,127)*scale


def compare(seed):
    torch.manual_seed(seed)
    rows,width=65536,384
    x=torch.randn((rows,2*width),device="cuda",dtype=torch.bfloat16)
    x[0].zero_()
    x[-1].mul_(3.0)
    _,order,_,_=ixf.moe_compute_token_index(torch.zeros((rows,1),device=x.device,dtype=torch.int32),128)
    indices=torch.arange(rows,device=x.device,dtype=order.dtype).reshape(order.shape)
    expected=reference(x.cpu())
    def vendor():
        return ixf.activation_dynamic_scaled_int8(
            input=x,bias=None,smooth_scales=None,dst_to_src=indices,topk_ids=None,act_type="swiglu",
        )
    def l2(result,expected):
        return relative_l2(result[0].cpu().float()*result[1].cpu().reshape(-1,1),expected)
    control,cg,_=graph_run(lambda:stock(x),13)
    trial,tg,_=graph_run(lambda:swiglu_int8(x),13)
    native,ng,_=graph_run(vendor,13)
    exact=all(torch.equal(a,b) for a,b in zip(control,trial))
    errors=[l2(t,expected) for t in (control,trial,native)]
    assert exact and max(errors)<0.01,(seed,exact,errors)
    pairs=[time_pair(torch.cuda,cg.replay,tg.replay,8,75) for _ in range(2)]
    native_pairs=[time_pair(torch.cuda,ng.replay,tg.replay,8,75) for _ in range(2)]
    x[:37,:width].mul_(-1.25)
    cg.replay()
    tg.replay()
    ng.replay()
    torch.cuda.synchronize()
    exact_updated=all(torch.equal(a,b) for a,b in zip(control,trial))
    changed_expected=reference(x.cpu())
    changed_errors=[l2(t,changed_expected) for t in (control,trial,native)]
    assert exact_updated and max(changed_errors)<0.01,(seed,exact_updated,changed_errors)
    return dict(
        exact=exact,exact_changed=exact_updated,l2=errors,l2_changed=changed_errors,
        stock_us=[t["fp16"]*1000 for t in pairs],project_us=[t["low_bit"]*1000 for t in pairs],
        native_us=[t["fp16"]*1000 for t in native_pairs],versus_native_us=[t["low_bit"]*1000 for t in native_pairs],
    )


def check_fallbacks():
    m,h=65536,384
    x=torch.empty(m*2*h+1,dtype=torch.bfloat16,device="cuda")[1:].reshape(m,2*h)
    x.normal_()
    misaligned=torch.empty(m*h+1,dtype=torch.int8,device=x.device)[1:].reshape(m,h)
    sc=torch.empty(m,device=x.device,dtype=torch.float32)
    assert x.is_contiguous() and x.data_ptr()%4==2 and misaligned.data_ptr()%2==1
    fallback=[]
    for label,x0,out in (
        ("misaligned_bf16_input",x,None),
        ("misaligned_int8_out",x.clone(),(misaligned,sc)),
        ("fp16_and_small_batch",x[:8].half(),None),
        ("empty_rows",x[:0],None),
        ("aligned_user_out",x.clone(),(torch.empty_like(misaligned),sc)),
    ):
        old,_,_=graph_run(lambda:stock(x0),3)
        got,g,_=graph_run(lambda:swiglu_int8(x0,out=out),3)
        g.replay()
        torch.cuda.synchronize()
        exact=all(torch.equal(a,b) for a,b in zip(old,got))
        assert exact,label
        if out is not None:
            assert all(a is b for a,b in zip(got,out))
        fallback.append(dict(case=label,exact=exact))
    return fallback


torch.cuda.set_device(0)
torch.set_num_threads(8)
report={"cases":{}}
out=Path("/reports/swiglu_warp_entry.json")
for seed in (20261203,20261204):
    result=compare(seed)
    report["cases"][str(seed)]=result
    out.write_text(json.dumps(report,indent=2))
    print(seed,result,flush=True)
report["fallbacks"]=check_fallbacks()
report["completed"]=True
out.write_text(json.dumps(report,indent=2))
