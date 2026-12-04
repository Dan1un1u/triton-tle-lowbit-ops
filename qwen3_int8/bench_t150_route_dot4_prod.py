"""Paired graph replay of Decode expert projections with packed INT8 inputs."""

import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from ixformer.inference import functions as ixf

from qwen3_int8.bench_t150_moe import graph_run, torch_rows
from qwen3_int8.t150_moe import _route_gemv, route_gemv
from quant_attention.benchmark import time_pair
from quant_attention.reference import relative_l2



torch.cuda.set_device(0)
torch.set_num_threads(4)
torch.manual_seed(20261203)
dtype=torch.bfloat16
experts,routes,banks=128,8,4
repeats=45
target=Path("/reports/route_dot4_production.json")
report={}
for label,n,k in (("gate_up",768,2048),("down",2048,384)):
    broadcast=label=="gate_up"
    d={}
    report[label]=d
    w=torch.randint(-128,128,(experts,n,k),device="cuda",dtype=torch.int8)
    layout=w.transpose(-1,-2).contiguous()
    sw=torch.rand((experts,n),device="cuda")*.01+.001
    items=[]
    for b in range(banks):
        ids=((torch.arange(routes,device="cuda",dtype=torch.int32)*17 + b*7 + 3)%experts).view(1,routes)
        x=torch.randint(-128,128,(1 if broadcast else routes,k),device="cuda",dtype=torch.int8)
        sx=torch.rand((x.size(0),),device="cuda")*.005+.001
        inverse,index,counts,_=ixf.moe_compute_token_index(ids,experts)
        idx=index.reshape(-1).long()
        input_sorted=x.expand(routes,k).contiguous() if broadcast else x.index_select(0,idx)
        scale_sorted=sx.expand(routes).contiguous() if broadcast else sx.index_select(0,idx)
        rows=torch.zeros(routes,device="cuda",dtype=torch.long) if broadcast else torch.arange(routes,device="cuda")
        ref=torch_rows(x,w,sx,sw,rows,ids.flatten())
        items.append((ids,x,sx,inverse.reshape(-1).long(),index,counts,input_sorted,scale_sorted,ref,rows))

    def stock():
        outputs=[]
        bn=8 if k>=1024 else 16
        for ids,x,sx,*_ in items:
            y=torch.empty((routes,n),device="cuda",dtype=dtype)
            _route_gemv[(n//bn,routes)](x,w,sx,sw,ids,y,n,k,experts,bn,triton.next_power_of_2(k),
                                        broadcast,num_warps=4)
            outputs.append(y)
        return tuple(outputs)

    def native():
        return tuple(ixf.moe_w8a8_group_gemv(input=xs,weight=layout,i_scales=ss,w_scales=sw,
                     tokens_per_experts=counts,output_dtype=dtype,dst_to_src=(None if broadcast else index),format=0)
                     for _,_,_,_,index,counts,xs,ss,_,_ in items)

    old, old_graph,_=graph_run(stock,repeats)
    vendor, vendor_graph,_=graph_run(native,repeats)
    d["old_l2"]=max(relative_l2(val.cpu(),item[8]) for val,item in zip(old,items))
    d["vendor_l2"]=max(relative_l2((val[item[3]] if broadcast else val).cpu(),item[8])
                       for val,item in zip(vendor,items))
    assert max(d["old_l2"],d["vendor_l2"])<.01,d
    a=time_pair(torch.cuda,vendor_graph.replay,old_graph.replay,4,repeats)
    d.update(native_us=a["fp16"]*1000/banks,current_us=a["low_bit"]*1000/banks,variants={})
    def production():
        return tuple(route_gemv(x,w,sx,sw,ids,output_dtype=dtype,broadcast_input=broadcast)
                     for ids,x,sx,*_ in items)

    best,best_graph,_=graph_run(production,repeats)
    assert all(torch.equal(y,z) for y,z in zip(best,old))
    l2=max(relative_l2(y.cpu(),item[8]) for y,item in zip(best,items))
    a=time_pair(torch.cuda,old_graph.replay,best_graph.replay,4,repeats)
    p=time_pair(torch.cuda,vendor_graph.replay,best_graph.replay,4,repeats)
    d["production"]=dict(l2=l2,old_paired_us=a["fp16"]*1000/banks,new_old_paired_us=a["low_bit"]*1000/banks,
                         vendor_paired_us=p["fp16"]*1000/banks,new_vendor_paired_us=p["low_bit"]*1000/banks)
    assert l2<.01 and p["low_bit"] <= p["fp16"],d
    for ids,*_ in items:
        ids.add_(47).remainder_(experts)
        ids.reshape(-1)[2]=-1
        ids.reshape(-1)[-1]=experts
    best_graph.replay()
    old_graph.replay()
    torch.cuda.synchronize()
    assert all(torch.equal(x,y) for x,y in zip(best,old))
    for y,(ids,x,sx,_,_,_,_,_,_,rows) in zip(best,items):
        route_ids=ids.flatten()
        valid=(route_ids>=0)&(route_ids<experts)
        assert torch.equal(y[valid].cpu(),torch_rows(x,w,sx,sw,rows[valid],route_ids[valid]))
        assert torch.count_nonzero(y[~valid]).item()==0
    ids,x,sx,*_=items[0]
    flat=torch.empty((x.numel()+1,),device="cuda",dtype=torch.int8)
    misaligned=flat[1:].view_as(x)
    misaligned.copy_(x)
    fallback=route_gemv(misaligned,w,sx,sw,ids,output_dtype=dtype,broadcast_input=broadcast)
    assert torch.equal(fallback,old[0])
    d.update(changed_routes_and_invalid_exact=True,misaligned_exact=True)
    target.write_text(json.dumps(report,indent=2)+"\n")
