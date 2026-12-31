"""Real last-token CANN FP16 and W8A8 decode controls in captured graphs.

A local module ends at its eight-expert reduction. No inference of HCCL, AIV
exchange or end-to-end speed from these repeated, cache-warm device replays.
The separate full model trace includes all of those boundaries.
"""
import torch
import torch_npu

import moe_bins
import moe_decode
import vendor
from decode_bench import real, measure_graph
from decode_down import tail
from router_bench import original


def same(y,ref,key):
    assert y.shape==ref.shape and y.dtype==ref.dtype,(key,y.shape,ref.shape,y.dtype,ref.dtype)
    assert torch.equal(y.contiguous().view(torch.uint8),ref.contiguous().view(torch.uint8)),key


def spot_check(weight,x,ids):
    if torch_npu.get_npu_format(weight)==29:
        weight=torch_npu.npu_format_cast(weight,2)
    # Only the eight selected FP16 projection matrices are needed on CPU.
    bank=torch.stack([weight[int(e)].cpu() for e in ids.cpu()])
    return torch.bmm(x.cpu().float().unsqueeze(1),bank.float()).squeeze(1).half()


def configure():
    import vllm_ascend.utils as utilities
    utilities.bootstrap_custom_op_env(include_vendor_lib=True)
    assert utilities.enable_custom_op()
    torch.npu.config.allow_internal_format=True


def prepare(data,layer,rank,layout,*,gate_method="stream"):
    device=f"npu:{rank}"
    r=real(layer,rank,device)
    ids=r["experts"]
    assert ids.shape==(8,) and ids.unique().numel()==8
    gw,fw=vendor.load_shard(layer,rank,device,layout)
    x=r["input"].half()
    prob,active=original(r["logits"])
    same(active,r["ids"],"gate ids")
    same(prob,r["weights"],"gate probability")
    pf=prob.half()
    expanded,order,ends=vendor.routed(x,active)
    same(expanded,x.repeat(8,1),"rows")
    assert torch.equal(order.flatten().cpu(),r["order"].flatten().cpu())
    assert torch.equal(ends.flatten().cpu(),r["prefix"].flatten().cpu())
    h=vendor.gmm(expanded,gw,ends)
    z=vendor.swish(h)
    p=vendor.gmm(z,fw,ends)
    local=vendor.local_reduce(p,order,pf)
    assert local.shape==(1,2048)
    a,b=h.cpu().float().chunk(2,dim=1)
    merged=(p.cpu().float()[order.cpu().long().flatten()]*pf.cpu().reshape(-1,1).float()).sum(0,True)
    l2=dict(gate=vendor.relative(h.cpu(),spot_check(gw,expanded,ids)),
            act=vendor.relative(z.cpu(),(torch.nn.functional.silu(a)*b).half()),
            down=vendor.relative(p.cpu(),spot_check(fw,z,ids)),
            merge=vendor.relative(local.cpu(),merged.half()))
    assert all(0<=v<.01 for v in l2.values()),l2
    # Real INT8 projection weights. No scale or row re-quantization is
    # performed outside of the candidate when measuring the local path.
    iw=torch_npu.npu_format_cast(data["gate_w"].to(device),29)
    gs=data["gate_ws"].to(device)
    w=data["down_packed"].permute(0,2,4,1,3).reshape(128,384,2048).to(device)
    dw=torch_npu.npu_format_cast(w,29)
    ds=data["down_ws"].to(device)
    def i_act(gate,selected=ids,scale=r["rs"]):
        return moe_decode.act(gate,selected,scale,gs)
    def i_down(q,scale,selected=ids,limits=r["prefix"],idx=r["order"],
               weights=r["weights"],expert_ids=r["ids"]):
        projected=moe_decode.decode_down("stripe160",q,dw,selected)
        return tail(projected,limits,idx,scale,ds,weights,raw=True,expert_ids=expert_ids,tile=256)
    def i_gate():
        return moe_decode.decode_gate(r["x"],iw,ids,gate_method)
    def i_local():
        weights,expert_ids,rows,idx,limits,s,selected=moe_decode.pick("pair",r["input"],r["logits"])
        gate=moe_decode.decode_gate(rows,iw,selected,gate_method)
        q,scale=i_act(gate,selected,s)
        return i_down(q,scale,selected,limits,idx,weights,expert_ids)
    def f_local():
        weights,expert_ids=original(r["logits"])
        rows,idx,limits=vendor.routed(x,expert_ids)
        gate=vendor.gmm(rows,gw,limits)
        projected=vendor.gmm(vendor.swish(gate),fw,limits)
        return vendor.local_reduce(projected,idx,weights.half())
    def f_gate():
        return vendor.gmm(expanded,gw,ends)
    # TopK and dispatch are inside local. Router projection and TP are excluded.
    methods=dict(gate_fp16=f_gate,gate_int8=i_gate,
                 act_fp16=lambda:vendor.swish(h),act_int8=lambda:i_act(r["gate_raw"]),
                 chain_fp16=lambda:vendor.swish(f_gate()),chain_int8=lambda:i_act(i_gate()),
                 down_merge_fp16=lambda:vendor.local_reduce(vendor.gmm(z,fw,ends),order,pf),
                 down_merge_int8=lambda:i_down(r["gate_code"],r["gate_scale"]),
                 local_fp16=f_local,local_int8=i_local)
    expected=dict(gate_fp16=h,gate_int8=r["gate_raw"],act_fp16=z,
                  act_int8=(r["gate_code"],r["gate_scale"]),down_merge_int8=r["local"],
                  down_merge_fp16=local,local_int8=r["local"],local_fp16=local)
    expected.update(chain_fp16=z,chain_int8=expected["act_int8"])
    def check(key,y):
        ref=expected[key]
        if isinstance(ref,tuple):
            for a,b in zip(y,ref,strict=True):
                same(a,b,key)
        else:
            same(y,ref,key)
    return methods,check,l2


def replay(data,layer,args,rank,measure,collect):
    configure()
    methods,check,l2=prepare(data,layer,rank,args.decode_vendor,gate_method=args.decode_gate)
    out=measure_graph(methods,args,measure,collect,layer,check,rank,args.graph_steps)
    objects={key[1]:value[1] for key,value in moe_bins.CACHE.items()}
    return dict(**out,bitwise=True,layout=args.decode_vendor,from_step=127,fp16_l2=l2,
                objects=objects,local_boundary="logits+norm_output -> weighted_local",tp=False)
